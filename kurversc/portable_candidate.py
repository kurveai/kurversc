"""One optional masked challenger per context. The graph worker owns the incumbent.
No task registry or historical result files are inputs to this module.
"""

import gc
import json
import sys
import time
import shutil
from pathlib import Path
from contextlib import contextmanager
from dataclasses import asdict
import numpy as np
import pandas as pd
from graphreduce import request_propagation as fast_propagation
from . import (
    fast,
    secondary_transfer as st,
    frozen_base,
    learners,
    recovery_graph as rg,
    recovery_context as rc,
    recovery_search as rs,
)
from . import (
    compact_history,
    extended_history,
    timed_history as th,
    task_source,
    fast_selection,
)


def read(p):
    return json.loads(p.read_text())


def save(p, value):
    p.write_text(json.dumps(value, indent=2, allow_nan=False, default=str))


def export_matrix(phase, columns, output, stage):
    phase.x.loc[:, columns].to_parquet(output / f"{stage}-matrix.parquet", index=False)
    phase.train.to_parquet(output / f"{stage}-train.parquet", index=False)


def export_inner(phase, selected, specs, output):
    """Persist only the selected inner predictions and the needed feature view."""
    if selected.get("snapshot_replay", {}).get("accepted") or selected.get(
        "text_ensemble", {}
    ).get("accepted"):
        return
    t = phase.source.task
    if t.label_available_at:
        return
    ev = phase.evaluation
    cached = phase.validation_forecasts
    values = {
        k: cached[c.name] if c.name in cached else phase.predict(c)
        for k, c in specs.items()
    }
    p = fast.blend(values, selected["weights"])
    actual = phase.source.metric(ev[t.target_col], p)
    if not np.isclose(actual, selected["blend_score"], atol=1e-8, rtol=0):
        raise ValueError("Incumbent validation reconstruction mismatch")
    path = output / "validation.parquet"
    ev[[t.entity_col, t.time_col, t.target_col]].assign(prediction=p).to_parquet(
        path, index=False
    )
    selected.update(
        validation_digest=fast.digest(path), projected=phase.graph.projected
    )
    if not phase.graph.projected:
        selected["companion_columns"] = phase.groups["joint"]
        export_matrix(phase, selected["companion_columns"], output, "inner")


def route(t, s):
    if s.get("snapshot_replay", {}).get("accepted") or s.get("text_ensemble", {}).get(
        "accepted"
    ):
        return "incumbent"
    views = s["columns"]
    specs = list(s["specs"].values())
    if t.definition.kind != "classification":
        if (
            len(specs) == 1
            and specs[0]["view"] == "ranked"
            and specs[0]["estimator"] == "zero_aware"
            and specs[0]["support"] != "two"
        ):
            return "distribution"
        return "incumbent"
    if not s.get("validation_digest") or t.label_available_at:
        return "incumbent"
    if s.get("companion_columns"):
        return "secondary"
    if not all(c["estimator"] == "native" for c in specs):
        return "incumbent"
    supports = {c["support"] for c in specs}
    if "ranked" in views or (supports == {"pool"} and "base" in views):
        return "long_history"
    if len(supports) == 1 and set(views) <= {
        "base",
        "events",
        "joint",
        "shared",
        "propagated",
    }:
        return "timing"
    return "incumbent"


def confirm(src, v, ref, pred):
    kind = src.task.definition.kind
    ids = v[src.task.entity_col].to_numpy()
    y = v[src.task.target_col].to_numpy(float)
    cal = fast_selection.calibration_mask(ids)
    evidence = {}
    for name, m in [("confirmation", ~cal), ("full", np.ones(len(y), bool))]:
        if not m.any():
            return dict(accepted=False, reason="empty confirmation")
        info = fast_selection.paired_evidence(kind, y[m], ref[m], pred[m], ids[m])
        evidence[name] = info
        if not info["passed"]:
            return dict(accepted=False, reason=name + " " + info["reason"], **evidence)
    return dict(accepted=True, reason="positive paired intervals", **evidence)


class Trial:
    def __init__(
        self,
        context,
        base,
        out,
        *,
        learner=None,
        history_dir=None,
        generate_history=None,
    ):
        self.history_dir = history_dir
        self.generate_history = generate_history
        self.src = src = task_source.ContextTaskSource(context)
        self.t = t = src.task
        self.keys = [t.entity_col, t.time_col]
        self.folder = base
        self.out = out
        self.s = s = read(base / "selection.json")
        r = read(base / "portable-results.json")
        assert (
            not src.manifest["heldout_targets_present"]
            and r["heldout_targets_used"] is False
        )
        assert r["context_sha256"] == src.identity_digest and r["stages"] == s
        assert fast.digest(base / "predictions.parquet") == r["predictions_sha256"]
        self.model = learners.resolve(
            s["learner"] if learner is None else learner, threads=2
        )
        if self.model.name != s["learner"]:
            raise ValueError("The challenger backend must match the primary search")
        if not learners.bounded(self.model):
            actual = learners.settings(self.model)
            for key, value in s.get("settings", {}).items():
                if key != "threads" and actual.get(key) != value:
                    raise ValueError(
                        "Pass the configured primary adapter to reproduce its settings"
                    )
        self.budget = rc.Budget(**s["budget"])
        self.specs = {k: rs.Candidate(**v) for k, v in s["specs"].items()}
        self.plan = dict(
            method="incumbent" if learners.bounded(self.model) else route(t, s),
            learner=self.model.name,
            primary=r["predictions_sha256"],
            context=src.identity_digest,
        )
        self.records = {}
        self.prop = fast_propagation.Propagation(
            **s.get("propagation", {}).get("budget", {})
        )
        self.ranked_plan = None
        self.v = None

    @contextmanager
    def graph(self, stage, *, support=None, columns=None, history=None):
        kwargs = dict(needed=support, budget=self.budget, threads=2, memory="3GiB")
        cls = rg.RecoveryGraph
        if columns:
            cls = frozen_base.FrozenBaseGraph
            kwargs.update(frozen_columns=columns, frozen_edges=self.s["edges"])
        g = cls(self.src, stage, self.out / "spill", history_support=history, **kwargs)
        try:
            yield g
        finally:
            g.con.close()
            g.backing.cleanup()
            gc.collect()

    def align(self, q, stage):
        ref = self.v if stage == "inner" else self.outer
        pd.testing.assert_frame_equal(
            q[self.keys].reset_index(drop=True),
            ref[self.keys].reset_index(drop=True),
            check_dtype=False,
        )
        if stage == "outer":
            assert self.t.target_col not in q
        else:
            np.testing.assert_array_equal(q[self.t.target_col], ref[self.t.target_col])

    def secondary(self, stage):
        s = self.s
        frame = self.v if stage == "inner" else self.outer
        q = frame[self.keys]
        if q[self.t.time_col].nunique() != 1:
            return None
        x = pd.read_parquet(self.folder / (stage + "-matrix.parquet"))
        tr = pd.read_parquet(self.folder / (stage + "-train.parquet"))
        assert list(x) == s["companion_columns"] and len(x) == len(tr) + len(q)
        if tr[self.t.target_col].nunique() != 2:
            return None
        cats = [i for i, c in enumerate(x) if c in s["categorical"]]
        if stage == "inner":
            self.plan.update(
                seeds=[37, 83, 173], replication=[223, 307, 419], columns=list(x)
            )

        def predict(seeds):
            return st.forecast(
                self.src,
                x,
                tr,
                q,
                frame,
                categorical=cats,
                primary=self.model,
                seeds=seeds,
            )

        p = predict(self.plan["seeds"])
        if stage == "inner":
            self.plan["replication_gate"] = confirm(
                self.src,
                self.v,
                self.v.prediction.to_numpy(),
                predict(self.plan["replication"]),
            )
        return p

    def timing(self, stage):
        s = self.s
        nomination = th.nominate(self.t, self.specs, s["columns"], self.model)
        if nomination is None:
            return None
        support, cols = nomination
        with self.graph(stage, support={support}) as g:
            x, tr, q, _ = g.features(
                self.prop, None if stage == "inner" else s["profile"], True
            )
            self.align(q, stage)
            assert s["edges"] == g.edges and s["categorical"] == g.categorical
            meta, blocks = th.blocks(g, frozen=self.plan.get("families"))
            if not {"wait", "tempo"} <= set(blocks):
                return None
            recipe = th.TimingPlan(support, cols, meta, self.budget.seed)
            if stage == "inner":
                self.plan.update(asdict(recipe))
            phase = rs.Phase(self.src, g, x, tr, q, s["columns"], self.model, 2, {})
            pred, self.records[stage] = th.predict(
                phase, self.specs, s["weights"], blocks, plan=recipe
            )
            if self.generate_history and stage == "inner":
                from . import history_adjustments

                # Reuse the issued forecast, including its original ensemble weights.
                z = pd.DataFrame(
                    dict(
                        entity=q[self.t.entity_col], y=q[self.t.target_col], issued=pred
                    )
                )
                self.timing_evidence = history_adjustments.summarize(
                    x.iloc[len(tr) :], g.categorical, z
                )
            elif stage == "outer" and self.history_dir is not None:
                from . import history_evidence

                shift = history_evidence.offset_context(
                    self.src,
                    self.model.name,
                    x.iloc[len(tr) :],
                    self.history_dir,
                    baseline="issued_timing",
                    primary=self.plan["primary"],
                )
                if shift is not None:
                    pred = history_evidence.update(pred, shift)
                    self.records[stage]["issued_offset"] = True
            return pred

    def rank(self):
        saved = self.s["columns"].get("ranked")
        if saved:
            return saved
        with self.graph("inner", support={"pool"}) as g:
            x, tr, q = g.materialize()
            names = [
                c
                for c in self.s["columns"]["base"]
                if c in x
                and c not in g.categorical
                and pd.api.types.is_numeric_dtype(x[c])
            ]
            if not names:
                return []
            return compact_history.select_numeric(
                self.t, x.iloc[: len(tr)][names], tr, learner=self.model, threads=2
            )

    def _ranked_matrix(self, g, columns):
        """Rebuild only the winning paths, with the original inner feature ids."""
        if not self.s.get("relational_search") or "ranked" not in self.s["columns"]:
            return g.materialize()
        if g.phase == "inner":
            from graphreduce.request_features import FeaturePlan

            plan = FeaturePlan.fit(g, self.prop)
            original = self.s["propagation"]
            if (
                json.loads(json.dumps(self.prop.describe()["routes"]))
                != original["routes"]
                or plan.describe() != self.s["feature_plan"]
            ):
                raise ValueError("Relational feature origins changed since ranking")
            plan = plan.restrict(columns)
            prop = self.prop.restrict(columns, plan, lineage=original["columns"])
            self.ranked_plan = (prop, plan, self.s["profile"])
        if self.ranked_plan is None:
            raise ValueError("An inner ranking is required before refit")
        return g.materialize(ranked=self.ranked_plan)

    def long_history(self, stage):
        inner = stage == "inner"
        cols = self.rank() if inner else self.plan["columns"]
        if not cols:
            return None
        if inner:
            tr = pd.read_parquet(self.src.root / "inner/train_table.parquet")
            tr = self.src.mature_labels(
                tr, pd.Timestamp(self.src.manifest["inner_cutoff"])
            )
            recipe = extended_history.plan(
                self.t, tr, cols, self.model, seed=self.budget.seed
            )
            if recipe is None:
                return None
            self.plan.update(asdict(recipe))
            cols = list(recipe.columns)
        else:
            recipe = extended_history.HistoryPlan(
                tuple(cols),
                self.plan["rows"],
                self.plan["middle"],
                self.plan["regularized"],
                self.plan["seed"],
            )

        def support(t, tr, *args, **kwargs):
            return extended_history.history_positions(t, tr, recipe)

        with self.graph(stage, columns=cols, history=support) as g:
            x, tr, q = self._ranked_matrix(g, cols)
            self.align(q, stage)
            if (
                inner
                and recipe.regularized
                and self.generate_history
                and g.available == len(tr)
            ):
                self.sampling_inputs = (x, tr, q, recipe)
            if not inner and recipe.regularized and self.history_dir is not None:
                from . import history_evidence, sampled_history

                if history_evidence.sampled(
                    self.src, self.model, recipe, self.history_dir
                ):
                    if g.available != len(tr):
                        raise ValueError(
                            "Full mature support required for class sampling"
                        )
                    result = sampled_history.predict(
                        self.src,
                        x,
                        tr,
                        recipe,
                        self.model,
                        as_of=pd.Timestamp(self.src.manifest["outer_cutoff"]),
                    )
                    if result is not None:
                        pred, self.records[stage] = result
                        print("using sampled history with prior correction", flush=True)
                        return pred
            pred, self.records[stage] = extended_history.predict(
                self.t, x, tr, recipe, self.model, positions=g.positions
            )
            return pred

    def distribution(self, stage):
        support = "two"
        spec = next(iter(self.specs.values()))
        needed = {support, spec.support} if stage == "inner" else {support}
        cols = self.s["columns"]["ranked"]
        with self.graph(stage, columns=cols, support=needed) as g:
            x, tr, q = self._ranked_matrix(g, cols)
            y = tr[self.t.target_col].iloc[g.positions[support]].to_numpy(float)
            if (
                not np.equal(np.floor(y), y).all()
                or (y == 0).sum() < 20
                or (y > 0).sum() < 20
            ):
                return None
            phase = rs.Phase(
                self.src, g, x, tr, q, self.s["columns"], self.model, 2, {}
            )
            if stage == "inner":
                ref = phase.predict(spec)
                self.v = q.assign(prediction=ref)
                self.plan.update(columns=cols, support=support)
            self.align(q, stage)
            pred = phase.predict(rs.Candidate("ranked", support, True, "zero_aware"))
            self.records[stage] = phase.audit
            return np.rint(pred)

    def run(self):
        method = self.plan["method"]
        if method == "incumbent":
            self.plan.update(accepted=False, reason="no compatible challenger")
        else:
            if method != "distribution":
                path = self.folder / "validation.parquet"
                assert fast.digest(path) == self.s["validation_digest"]
                self.v = pd.read_parquet(path)
            predict = getattr(self, method)
            p = predict("inner")
            if p is None:
                self.plan.update(accepted=False, reason="no eligible training support")
            else:
                ref = self.v.prediction.to_numpy()
                y = self.v[self.t.target_col]
                metric = float(self.src.metric(y, ref))
                self.plan.update(
                    control=metric, validation=float(self.src.metric(y, p))
                )
                if abs(metric - self.s["blend_score"]) > 1e-8:
                    self.plan.update(
                        accepted=False, reason="validation reconstruction mismatch"
                    )
                else:
                    self.plan.update(confirm(self.src, self.v, ref, p))
                    if not self.plan.get("replication_gate", {"accepted": True})[
                        "accepted"
                    ]:
                        self.plan.update(
                            accepted=False, reason="replication inconclusive"
                        )
        if self.generate_history:
            from .history_generation import generate

            generate(self, self.history_dir, **self.generate_history)
            self.sampling_inputs = None
            self.timing_evidence = None
        print("decision", self.plan["method"], self.plan["reason"], flush=True)
        save(self.out / "decision.json", self.plan)
        gc.collect()
        base = self.folder / "predictions.parquet"
        if self.plan["accepted"]:
            self.outer = pd.read_parquet(base)
            p = predict("outer")
            if p is None:
                raise ValueError("Frozen support unavailable")
            self.outer[self.keys].assign(prediction=p).to_parquet(
                self.out / "predictions.parquet", index=False
            )
        else:
            shutil.copyfile(base, self.out / "predictions.parquet")
        assert read(self.out / "decision.json") == json.loads(
            json.dumps(self.plan, default=str)
        )
        return self.plan


def run(context, base, out, *, learner=None, history_dir=None, generate_history=None):
    started = time.monotonic()
    out.mkdir(exist_ok=False, parents=True)
    trial = Trial(
        context,
        base,
        out,
        learner=learner,
        history_dir=history_dir,
        generate_history=generate_history,
    )
    print("candidate", trial.plan["method"], flush=True)
    decision = trial.run()
    receipt = dict(
        profile="portable-auto-v1",
        learner=trial.model.name,
        status="completed",
        heldout_targets_used=False,
        context_sha256=trial.src.identity_digest,
        predictions_sha256=fast.digest(out / "predictions.parquet"),
        elapsed_seconds=time.monotonic() - started,
        source_hashes={
            "portable_candidate.py": fast.digest(Path(__file__)),
            "decision.json": fast.digest(out / "decision.json"),
        },
        stages=dict(
            n_columns=len(decision.get("columns", [])) or trial.s["n_columns"],
            blend_score=decision["validation"]
            if decision["accepted"]
            else trial.s["blend_score"],
            accepted=decision["accepted"],
            method=decision["method"],
            reason=decision["reason"],
        ),
        records=trial.records,
    )
    save(out / "portable-results.json", receipt)
    return receipt


if __name__ == "__main__":
    run(*(Path(p) for p in sys.argv[1:]))
