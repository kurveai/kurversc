"""Optional validation-selected additions for a masked, fixed-policy benchmark."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from kurversc import fast, learners
from kurversc.cohort_calibration import CohortCalibration
from kurversc import pooled_history


# Within a single task the support, pooled fallback, class sampling and offset
# decisions can each change the forecast. Each selector additionally corrects
# for its own paired contrasts. Dataset count never enters the policy.
INTERVENTIONS = ("support", "pooled", "sampling", "offset")


def comparison_alpha(alpha=0.05):
    if not 0 < alpha < 1:
        raise ValueError("Expected 0 < history_alpha < 1")
    return alpha / len(INTERVENTIONS)


def metadata(src, backend, history_dir):
    doc = json.loads((history_dir / (src.identity_digest + ".json")).read_text())
    if doc["backend"] != backend or doc["context"] != src.identity_digest:
        raise ValueError("Historical context or learner does not match this run")
    return doc


def history_file(history_dir, block):
    path = (history_dir / block["file"]).resolve()
    if (
        not path.is_relative_to(history_dir.resolve())
        or fast.digest(path) != block["digest"]
    ):
        raise ValueError("Invalid historical forecast file or digest")
    return path


def require_mature(src, data):
    date = pd.Timestamp(data["available"])
    if pd.isna(date) or date > pd.Timestamp(src.manifest["outer_cutoff"]):
        raise ValueError("Historical evidence is unavailable at this cutoff")


def supported(checks):
    return bool(checks) and all(
        v["status"] == "eligible"
        and v["lower"] > 0
        and len(v["gains"]) >= 2
        and min(v["gains"]) > 0
        for v in checks
    )


def sampled(src, model, recipe, history_dir):
    if history_dir is None or not recipe.regularized or learners.bounded(model):
        return False
    doc = metadata(src, model.name, history_dir)
    study = doc.get("sampling")
    if not study:
        return False
    require_mature(src, study)
    if doc["budget"]["seed"] != recipe.seed:
        raise ValueError("Historical sampling seed changed")
    if "seeds" in study:
        # Joint paired effect. Every seed must improve on every mature date.
        estimates = study["estimates"]
        if study["seeds"] != [recipe.seed, recipe.seed + 1] or len(estimates) != 1:
            return False
        cells = np.asarray(estimates[0].get("seed_gains"), dtype=float)
        return (
            cells.shape == (len(estimates[0]["gains"]), 2)
            and np.isfinite(cells).all()
            and bool((cells > 0).all())
            and np.allclose(cells.mean(axis=1), estimates[0]["gains"])
            and supported(estimates)
        )
    required = (
        len(study.get("controls", ())) or 4
    )  # legacy two-control, two-seed archives
    return (
        required >= 2
        and len(study["estimates"]) == required
        and supported(study["estimates"])
    )


def fallback(src, backend, arm, history_dir):
    if arm != "reference" or src.task.definition.kind != "classification":
        return None
    doc = metadata(src, backend, history_dir)
    if len(doc.get("pooled", [])) != 3:
        return None
    history = []
    for block in doc["pooled"]:
        f = history_file(history_dir, block)
        require_mature(src, block)
        v = pd.read_parquet(f)
        start = pd.Timestamp(block["origin"])
        end = pd.Timestamp(block["available"])
        if not v.origin.eq(start).all() or start + src.task.timedelta != end:
            raise ValueError("Invalid pooled forecast period")
        history.append(
            pooled_history.observe(
                learner=backend,
                origin=start,
                available=end,
                entities=v.entity,
                y=v.y,
                reference=v.ref,
                pooled=v.timed,
            )
        )
    return pooled_history.select(
        history,
        learner=backend,
        as_of=pd.Timestamp(src.manifest["outer_cutoff"]),
        primary_arm=arm,
        alpha=doc.get("alpha", comparison_alpha()),
    )


def offset_context(
    src, backend, frame, history_dir, *, baseline="adaptive_timing", primary=None
):
    doc = metadata(src, backend, history_dir)
    data = doc.get("offset")
    if not data:
        return None
    if data.get("baseline", "adaptive_timing") != baseline:
        return None
    if baseline == "issued_timing" and (
        not primary or primary != doc.get("issued_primary")
    ):
        raise ValueError(
            "Issued timing correction belongs to a different primary forecast"
        )
    require_mature(src, data)
    if not supported(list(data["evidence"].values())):
        raise ValueError("Insufficient evidence for historical offset")
    if any(name not in frame for name, _ in data["keys"]):
        return None
    return apply_offset(frame, data)


def apply_offset(frame, data):
    """Apply the same transforms at validation and deployment."""
    from .history_adjustments import _matrix

    if any(mode not in ("seen", "log") for _, mode in data["keys"]):
        raise ValueError("Unknown offset transform")
    x = _matrix(frame, data["keys"])
    return np.clip((x - data["center"]) / data["scale"], -3, 3) @ np.asarray(
        data["beta"]
    )


def update(p, offset):
    assert np.shape(p) == np.shape(offset) and np.isfinite(offset).all()
    return 0.5 * (p + expit(logit(np.clip(p, 1e-6, 1 - 1e-6)) + offset))


def cohort_diagnostic(src, out, settings, r):
    """Separate optional score for simultaneous batches. Never modify main output."""
    replay = settings.get("snapshot_replay") or {}
    t = src.task
    if (
        t.definition.kind != "regression"
        or t.label_available_at
        or not replay.get("accepted")
    ):
        return
    cut = pd.Timestamp(src.manifest["outer_cutoff"])
    q = pd.read_parquet(out / "predictions.parquet")
    if q[t.time_col].nunique() < 2 or q[t.time_col].min() < cut:
        return
    assert t.target_col not in q and not src.manifest["heldout_targets_present"]
    ledger = pd.concat(
        [
            pd.read_parquet(src.root / "outer" / f"{s}_table.parquet")
            for s in ["train", "val"]
        ],
        ignore_index=True,
    )
    tr = src.mature_labels(ledger, cut)
    if tr[t.time_col].nunique() < 2:
        return
    model = CohortCalibration.fit(
        tr[t.time_col], tr[t.target_col], boundary=cut, horizon=t.timedelta
    )
    values = model.predict(q[t.time_col], q.prediction, complete=True)
    assert np.isfinite(values).all() and len(values) == len(q)
    folder = out / "cohort"
    folder.mkdir()
    q.assign(prediction=values).to_parquet(folder / "predictions.parquet", index=False)
    record = dict(
        r,
        predictions_sha256=fast.digest(folder / "predictions.parquet"),
        main_sha256=r["predictions_sha256"],
        assumption="complete_same_origin_batches",
    )
    (folder / "portable-results.json").write_text(
        json.dumps(record, indent=2, allow_nan=False)
    )
