"""Experimental frozen semantic annotation before ordinary relational pooling.

Every scalar string field and applicable path shares one external encoder.
No target values, chosen response fields, text-length rules, task names,
predictive teachers, offset rankers or fixed output blends are involved.
"""

from dataclasses import dataclass
import gc
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sqlite3

import numpy as np
from sklearn.decomposition import TruncatedSVD

from .path_payload_context import (
    PathPayloadBudget,
    PathPayloadContext,
    StringPayloadMap,
)
from .signal_challengers import ChallengerUnavailable


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class FrozenSentencePayload:
    """Content-addressed frozen vectors; no dataset-dependent model training."""

    def __init__(self, checkpoint, cache, *, device="cpu", batch_size=16, threads=4):
        self.checkpoint = Path(checkpoint)
        self.cache = Path(cache)
        if device not in {"cpu", "mps"} or batch_size < 1 or threads < 1:
            raise ValueError("Explicit bounded inference resources required")
        required = [
            "config.json",
            "tokenizer.json",
            "model.safetensors",
            "sentence_bert_config.json",
            "1_Pooling/config.json",
        ]
        if any(not (self.checkpoint / p).is_file() for p in required):
            raise ChallengerUnavailable(
                "Pinned local encoder weights/tokenizer/pooling metadata required"
            )
        files = required + [
            p
            for p in [
                "tokenizer_config.json",
                "special_tokens_map.json",
                "vocab.txt",
                "sentencepiece.bpe.model",
                "added_tokens.json",
                "modules.json",
            ]
            if (self.checkpoint / p).exists()
        ]
        self.width = int(
            json.loads((self.checkpoint / "config.json").read_text())["hidden_size"]
        )
        self.max_tokens = int(
            json.loads((self.checkpoint / "sentence_bert_config.json").read_text())[
                "max_seq_length"
            ]
        )
        pooling = json.loads((self.checkpoint / "1_Pooling/config.json").read_text())
        if not pooling.get("pooling_mode_mean_tokens") or any(
            pooling.get(k, False)
            for k in [
                "pooling_mode_cls_token",
                "pooling_mode_max_tokens",
                "pooling_mode_mean_sqrt_len_tokens",
            ]
        ):
            raise ValueError(
                "This backend implements the checkpoint-declared ordinary mean pooling only"
            )
        self.device, self.batch_size, self.threads = device, batch_size, threads
        try:
            libraries = {
                name: version(name)
                for name in ["torch", "transformers", "tokenizers", "numpy"]
            }
        except PackageNotFoundError as error:
            raise ChallengerUnavailable(
                "Optional frozen-encoder dependencies are unavailable"
            ) from error
        self.audit = dict(
            weights={p: digest(self.checkpoint / p) for p in sorted(files)},
            libraries=libraries,
            implementation_sha256=digest(__file__),
            floating_point="float32, highest matmul precision",
            device=device,
            batch_size=batch_size,
            threads=threads,
            maximum_tokens=self.max_tokens,
            pooling="Checkpoint-declared masked token mean, L2 normalized",
            frozen_weights=True,
            batching="Fixed batch size; content-addressed slots and per-document length buckets",
            labels_used=False,
        )
        self.identity = hashlib.sha256(
            json.dumps(self.audit, sort_keys=True).encode()
        ).hexdigest()

    def __getstate__(self):
        return {
            k: v
            for k, v in self.__dict__.items()
            if k not in {"_model", "_tokenizer", "_db"}
        }

    def close(self):
        if hasattr(self, "_db"):
            self._db.close()
            del self._db
        if hasattr(self, "_model"):
            del self._model, self._tokenizer
            gc.collect()
            if self.device == "mps":
                import torch

                torch.mps.empty_cache()

    def _database(self):
        if not hasattr(self, "_db"):
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(self.cache, timeout=60)
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS vectors (key TEXT PRIMARY KEY, vector BLOB NOT NULL, sha256 TEXT NOT NULL)"
            )
        return self._db

    def _encode(self, documents):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(self.threads)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        if not hasattr(self, "_model"):
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.checkpoint, local_files_only=True, trust_remote_code=False
            )
            self._model = (
                AutoModel.from_pretrained(
                    self.checkpoint,
                    local_files_only=True,
                    trust_remote_code=False,
                    use_safetensors=True,
                )
                .to(device=self.device, dtype=torch.float32)
                .eval()
            )
        tokens = self._tokenizer(
            documents, padding=False, truncation=True, max_length=self.max_tokens
        )
        lengths = [len(row) for row in tokens["input_ids"]]
        # Padding affects execution shape. Derive that shape from each
        # document alone, so cache warmth and other documents cannot choose it.
        buckets = []
        size = 32
        while size < self.max_tokens:
            buckets.append(size)
            size *= 2
        buckets.append(self.max_tokens)
        assignment = [
            next(size for size in buckets if size >= length) for length in lengths
        ]
        output = np.empty((len(documents), self.width), dtype=np.float32)
        for size in sorted(set(assignment)):
            positions = [i for i, s in enumerate(assignment) if s == size]
            slots = [[] for _ in range(self.batch_size)]
            for position in positions:
                slot = (
                    int(hashlib.sha256(documents[position].encode()).hexdigest(), 16)
                    % self.batch_size
                )
                slots[slot].append(position)
            for offset in range(max(map(len, slots))):
                selected = [
                    (slot, values[offset])
                    for slot, values in enumerate(slots)
                    if offset < len(values)
                ]
                encoded = [
                    self._tokenizer("", padding=False) for _ in range(self.batch_size)
                ]
                for slot, i in selected:
                    encoded[slot] = {name: tokens[name][i] for name in tokens}
                batch = self._tokenizer.pad(
                    encoded, padding="max_length", max_length=size, return_tensors="pt"
                ).to(self.device)
                with torch.inference_mode():
                    values = self._model(**batch).last_hidden_state
                    mask = batch["attention_mask"].unsqueeze(-1).to(values.dtype)
                    pooled = (values * mask).sum(1) / mask.sum(1).clamp(min=1.0)
                    pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                for slot, i in selected:
                    output[i] = pooled[slot].cpu().numpy().astype(np.float32)
        return output

    def encode(self, documents):
        documents = list(map(str, documents))
        unique = sorted(set(documents) - {""})
        found = {}
        keys = {
            text: hashlib.sha256((self.identity + "\0" + text).encode()).hexdigest()
            for text in unique
        }
        reverse = {value: key for key, value in keys.items()}
        db = self._database()
        for start in range(0, len(unique), 256):
            subset = [keys[d] for d in unique[start : start + 256]]
            for key, blob, wanted in db.execute(
                "SELECT key,vector,sha256 FROM vectors WHERE key IN ("
                + ",".join("?" for _ in subset)
                + ")",
                subset,
            ):
                if hashlib.sha256(blob).hexdigest() != wanted:
                    raise ValueError("Frozen semantic-vector cache changed")
                vector = np.frombuffer(blob, dtype="<f4")
                if len(vector) != self.width or not np.isfinite(vector).all():
                    raise ValueError("Invalid cached semantic vector")
                found[reverse[key]] = vector
        missing = [text for text in unique if text not in found]
        # Bound inference and temporary arrays, even for a full source table.
        for start in range(0, len(missing), 256):
            texts = missing[start : start + 256]
            vectors = self._encode(texts)
            if (
                vectors.shape != (len(texts), self.width)
                or not np.isfinite(vectors).all()
            ):
                raise ValueError("Invalid frozen encoder output")
            records = []
            for text, vector in zip(texts, vectors, strict=True):
                blob = np.asarray(vector, dtype="<f4").tobytes()
                found[text] = vector
                records.append((keys[text], blob, hashlib.sha256(blob).hexdigest()))
            with db:
                db.executemany("INSERT OR IGNORE INTO vectors VALUES (?,?,?)", records)
        found[""] = np.zeros(self.width, dtype=np.float32)
        return (
            np.asarray([found[text] for text in documents], dtype=np.float32)
            if documents
            else np.empty((0, self.width), dtype=np.float32)
        )


class SemanticPayloadMap:
    def __init__(self, encoder):
        self.encoder = encoder

    @staticmethod
    def documents(frame):
        return np.array(
            [s if s.strip() else "" for s in StringPayloadMap.documents(frame)]
        )

    def fit(self, frame, *, dimensions, vocabulary):
        self.columns = list(frame)
        documents = sorted(set(self.documents(frame)) - {""})
        if len(documents) < 2:
            raise ChallengerUnavailable(
                "Two distinct historical payloads required to identify a semantic projection"
            )
        vectors = self.encoder.encode(documents).astype(np.float64)
        self.mean = vectors.mean(axis=0)
        self.width = min(dimensions, len(documents) - 1, vectors.shape[1])
        svd = TruncatedSVD(n_components=self.width, random_state=0).fit(
            vectors - self.mean
        )
        self.basis = svd.components_
        for row in self.basis:
            if row[np.argmax(np.abs(row))] < 0:
                row *= -1
        self.audit = dict(
            encoder=self.encoder.audit,
            encoder_identity=self.encoder.identity,
            dimensions=self.width,
            source_rows=len(frame),
            distinct_historical_documents=len(documents),
            fields=len(self.columns),
            corpus_sha256=hashlib.sha256(
                json.dumps(documents, ensure_ascii=False).encode()
            ).hexdigest(),
            representation="Frozen semantic row annotation followed by source-only SVD",
            target_labels_used=False,
            text_length_or_cardinality_gate=False,
        )
        return self

    def transform(self, frame):
        if list(frame) != self.columns:
            raise ValueError("Frozen semantic payload schema changed")
        vectors = self.encoder.encode(self.documents(frame)).astype(np.float64)
        return ((vectors - self.mean) @ self.basis.T).astype(np.float32)


@dataclass(frozen=True)
class PathSemanticBudget(PathPayloadBudget):
    operation_seconds: float = 10_800.0


class PathSemanticContext(PathPayloadContext):
    def __init__(self, *, checkpoint=None, encoder=None, device="cpu", **kwargs):
        kwargs["budget"] = kwargs.get("budget") or PathSemanticBudget()
        super().__init__(**kwargs)
        if encoder is None:
            if checkpoint is None:
                raise ChallengerUnavailable(
                    "Explicit pinned local semantic checkpoint required"
                )
            encoder = FrozenSentencePayload(
                checkpoint,
                self.temporary.parent.parent / "semantic-vectors.sqlite",
                device=device,
            )
        self.encoder = encoder
        self.audit.update(
            strategy="frozen_semantic_relational_payload",
            encoder=encoder.audit,
            lexical_control="Identical scalar fields, source cohorts, paths, projection budget and relational readouts",
            teacher_or_offset_ranker=False,
        )

    def _make_mapper(self, index):
        return SemanticPayloadMap(self.encoder)

    def close(self):
        super().close()
        if hasattr(self, "encoder"):
            self.encoder.close()
