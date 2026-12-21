"""Validation-only graph, temporal support and learner search on one feature matrix."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np

from . import fast, fast_selection, learners, ordered_regression
from .recovery_context import admit, subset


@dataclass(frozen=True)
class Candidate:
    view: str
    support: str
    labels: bool = True
    estimator: str = "native"

    @property
    def name(self):
        return "-".join(
            (
                self.view,
                self.support,
                "history" if self.labels else "signals",
                self.estimator,
            )
        )


def views(columns, propagated):
    """Independently search direct summaries, propagation, and richer event families."""
    with_rates = list(columns)
    columns = [k for k in with_rates if not k.startswith("labels_rate")]
    events = {k for k in columns if k.startswith("event")}
    ext = set(propagated)
    subsets = {
        "base": [k for k in columns if k not in ext and k not in events],
        "shared": [
            k for k in columns if not k.startswith("labels_peer") and k not in events
        ],
        "propagated": [k for k in columns if k not in events],
        "events": [k for k in columns if k not in ext],
        "joint": list(columns),
    }
    if len(with_rates) > len(columns):
        subsets["rates"] = with_rates
    return subsets


def fields(spec, groups):
    return tuple(
        k for k in groups[spec.view] if spec.labels or not k.startswith("labels_")
    )


def menu(kind, foundation, *, rates=False, ordered=True):
    candidates = []
    for view in ("base", "propagated", "events", "joint"):
        candidates.extend([Candidate(view, "pool"), Candidate(view, "recent", False)])
    candidates.extend(
        [
            Candidate("shared", "pool"),
            Candidate("base", "pool", False),
            Candidate("events", "three", False),
            Candidate("joint", "three"),
            Candidate("propagated", "two", False),
            Candidate("shared", "five"),
            Candidate("events", "two"),
            Candidate("base", "three"),
        ]
    )
    if kind == "regression" and rates:
        for support in ("pool", "three"):
            candidates.extend(
                [
                    Candidate("rates", support),
                    Candidate("rates", support, True, "relative"),
                ]
            )
    if kind == "regression" and not foundation and ordered:
        candidates.extend(
            Candidate(view, "ordered", False, "ordered")
            for view in ("propagated", "joint")
        )
    if foundation:
        candidates.extend(Candidate(view, "alternate") for view in ("base", "joint"))
    return candidates


def digest_rows(ids):
    return sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def unique(candidates, groups, supports):
    seen = set()
    for spec in candidates:
        cols = fields(spec, groups)
        ident = (cols, digest_rows(supports[spec.support]), spec.estimator)
        if cols and ident not in seen:
            seen.add(ident)
            yield spec


@dataclass
class Phase:
    source: object
    graph: object
    x: object
    train: object
    evaluation: object
    groups: dict
    learner: object
    threads: int
    audit: dict
    validation_forecasts: dict | None = None

    def predict(self, spec, *, screen=None, seed=None, native_screen=False):
        """Screen on calibration queries only. A final fit sees every query in order."""
        task = self.source.task
        kind = task.definition.kind
        binary = kind == "classification"
        light = screen is not None
        context = ("screen_" if light else "") + spec.support
        ids = self.graph.positions[context]
        cols = fields(spec, self.groups)
        if not cols or len(set(cols)) != len(cols) or task.target_col in cols:
            raise ValueError("Invalid feature list")
        if self.graph.foundation and len(ids) > 4000:
            raise ValueError("Foundation model context exceeded 4,000")
        start = perf_counter()
        y = self.train[task.target_col].iloc[ids].reset_index(drop=True)
        relative = spec.estimator == "relative"
        if relative:
            if kind != "regression" or spec.view != "rates":
                raise ValueError("Expected a regression rate candidate")
            y = y.copy()
            y.iloc[:] = self.graph.rate_scale.transform(y, self.graph.exposure[ids])
        indices = self.x.columns.get_indexer(cols)
        if np.min(indices) < 0:
            raise ValueError("Missing frozen columns")
        cats = [i for i, c in enumerate(cols) if c in self.graph.categorical]
        # Avoid a wide intermediate for large fits, or a long one for
        # bounded screens. Older pandas versions copy both projections.
        features = None
        if len(self.x) * len(indices) <= len(ids) * len(self.x.columns):
            features = self.x.iloc[:, indices]

        def select_rows(rows):
            part = (
                features.iloc[rows]
                if features is not None
                else self.x.iloc[rows].iloc[:, indices]
            )
            return part.reset_index(drop=True)

        train = select_rows(ids)
        if seed is None:
            seed = self.graph.budget.seed
        if spec.estimator == "context_median":
            from . import context_median

            if binary or not learners.can_order(self.learner):
                raise learners.UnsupportedObjective("Ordered regression required")
            queries = np.arange(len(self.evaluation)) if screen is None else screen
            parts = context_median.distributions(
                task,
                self.train.iloc[ids].reset_index(drop=True),
                train,
                select_rows(len(self.train) + queries),
                categorical=self.graph.categorical,
                seed=seed,
                threads=self.threads,
                max_rows=self.graph.budget.rows,
                learner=self.learner,
            )
            values = context_median.mixture_median([(v, p) for _, v, p in parts])
            self.audit[("screen/" if light else "fit/") + spec.name] = dict(
                rows=len(ids),
                columns=len(cols),
                queries=len(queries),
                learner=learners.name(self.learner),
                seconds=perf_counter() - start,
                rows_sha256=digest_rows(ids),
            )
            return values
        adapter = self.learner
        if isinstance(adapter, str):
            adapter = learners.resolve(adapter, threads=self.threads)
        if spec.estimator in {"zero_aware", "bounded"}:
            from . import median_challenger

            if binary:
                raise ValueError("Median challengers require a regression task")
            model = median_challenger.fit(
                train,
                y,
                categorical=cats,
                learner=adapter,
                seed=seed,
                threads=self.threads,
                expected=spec.estimator,
                screen=light,
            )
            fitted = model.predict
        elif spec.estimator == "ordered":
            if binary or not learners.can_order(adapter):
                raise learners.UnsupportedObjective(
                    "Ordered regression unsupported by this learner"
                )
            model = ordered_regression.OrderedTargetRegressor(
                learner=adapter,
                random_state=seed,
                bins=8 if light else 16,
                iterations=60 if light else 300,
                depth=5 if light else 6,
                thread_count=self.threads,
                l2_leaf_reg=10.0,
            )
            model.fit(train, y, cat_features=cats)
            fitted = model.predict
        else:
            fit = adapter.fit
            if light and not native_screen:
                fit = getattr(adapter, "fit_screen", fit)
            fitted = fit(train, y, kind=kind, categorical=cats, seed=seed)
        fit_time = perf_counter() - start
        n = len(self.train)
        count = len(screen) if light else len(self.evaluation)
        chunk = 128 if self.graph.foundation else 8192
        prediction = np.empty(count)
        for i in range(0, count, chunk):
            j = min(i + chunk, count)
            key = n + screen[i:j] if light else slice(n + i, n + j)
            batch = select_rows(key)
            p = np.asarray(fitted(batch), dtype=float)
            if relative:
                p = self.graph.rate_scale.inverse(p, self.graph.exposure[key])
            if (
                p.shape != (j - i,)
                or not np.isfinite(p).all()
                or (binary and ((p < 0) | (p > 1)).any())
            ):
                raise ValueError("Invalid learner predictions")
            prediction[i:j] = p
        elapsed = perf_counter() - start
        label = ("screen/" if light else "fit/") + spec.name
        if seed != self.graph.budget.seed:
            label += f"/seed-{seed}"
        self.audit[label] = dict(
            learner=getattr(adapter, "name", type(adapter).__name__),
            rows=len(ids),
            columns=len(cols),
            queries=count,
            fit=fit_time,
            predict=elapsed - fit_time,
            rows_sha256=digest_rows(self.graph.support[context]),
        )
        if spec.estimator in {"zero_aware", "bounded", "ordered"}:
            self.audit[label]["distribution"] = (
                model.audit if spec.estimator == "bounded" else model.fit_audit_
            )
        print(
            self.graph.phase, label, len(ids), len(cols), round(elapsed, 2), flush=True
        )
        if (
            self.validation_forecasts is not None
            and not light
            and seed == self.graph.budget.seed
        ):
            self.validation_forecasts[spec.name] = prediction
        return prediction


def control(phase, cal):
    """Re-fit both original candidates. Reserve a control fitted on calibration alone."""
    views = {}
    predictions = {}
    for branch, view in [("baseline", "base"), ("propagation", "propagated")]:
        views[branch] = {
            k: Candidate(view, "control_" + k, k == "pool") for k in ("pool", "recent")
        }
        predictions[branch] = {k: phase.predict(c) for k, c in views[branch].items()}
    plain, extra = predictions.values()
    decision = fast.compare_graphs(phase.source, phase.evaluation, plain, extra)
    winner = decision["chosen"]
    ref = (
        fast.compare_graphs(
            phase.source,
            phase.evaluation.loc[cal],
            subset(plain, cal),
            subset(extra, cal),
        )
        if cal.any()
        else decision
    )
    return (
        decision,
        views[winner],
        predictions[winner],
        predictions[ref["chosen"]],
        ref["chosen"],
    )


def choose(phase, *, alternatives=None, finalists=None):
    src = phase.source
    task = src.task
    ev = phase.evaluation
    budget = phase.graph.budget
    cal = fast_selection.calibration_mask(ev[task.entity_col].to_numpy())
    incumbent, old, preds, ref, ref_name = control(phase, cal)
    weights = incumbent[incumbent["chosen"]]["weights"]
    result = dict(
        control=incumbent,
        calibration_control=ref_name,
        chosen="control",
        blend_score=incumbent[incumbent["chosen"]]["blend_score"],
        weights=weights,
    )

    def freeze(specs):
        result["specs"] = {k: asdict(v) for k, v in specs.items()}
        result["columns"] = {s.view: phase.groups[s.view] for s in specs.values()}
        return result

    binary = task.definition.kind == "classification"
    screen = np.flatnonzero(cal)
    # Bound native in-context inference just like the adaptive feature challenge.
    screen_limit = (
        min(budget.screen_queries, 512)
        if phase.graph.foundation
        else budget.screen_queries
    )
    if len(screen) > screen_limit:
        rng = np.random.default_rng(budget.seed)
        screen = np.sort(rng.choice(screen, screen_limit, replace=False))
    target = ev[task.target_col].to_numpy(dtype=float)
    if len(screen) < 2 or (binary and len(np.unique(target[screen])) < 2):
        result["gate"] = dict(accepted=False, reason="insufficient_screen_support")
        return freeze(old)
    candidates = list(
        unique(
            menu(
                task.definition.kind,
                phase.graph.foundation,
                rates="rates" in phase.groups,
                ordered=not binary and learners.supports(phase.learner, "ordered"),
            ),
            phase.groups,
            phase.graph.support,
        )
    )
    scores = {}
    for spec in candidates:
        values = phase.predict(spec, screen=screen)
        scores[spec.name] = float(src.metric(target[screen], values))
    sign = -1 if binary else 1
    ranked = sorted(candidates, key=lambda c: sign * scores[c.name])
    # Broad pooled and recent fits always receive a second look at full fidelity.
    anchors = [Candidate("base", "pool"), Candidate("base", "recent", False)]
    shortlist = list(
        unique(anchors + ranked[: budget.finalists], phase.groups, phase.graph.support)
    )
    fit = {}
    for spec in shortlist:
        # Share exact repeats of control contexts and feature views.
        same = next(
            (
                k
                for k, c in old.items()
                if spec.estimator == c.estimator
                and fields(c, phase.groups) == fields(spec, phase.groups)
                and np.array_equal(
                    phase.graph.support[spec.support], phase.graph.support[c.support]
                )
            ),
            None,
        )
        fit[spec.name] = phase.predict(spec) if same is None else preds[same]
    calibrated = fast.select(src, ev.loc[cal], subset(fit, cal))
    order = sorted(shortlist, key=lambda c: sign * calibrated["validation"][c.name])
    top = {c.name: c for c in order[: budget.finalists]}
    # All search decisions, including the final shortlist, precede confirmation.
    proposal = {k: fit[k] for k in top}
    gate = admit(src, ev, preds, proposal, cal, reference_cal=ref)
    result.update(
        screen=scores,
        screen_rows=len(screen),
        finalists=calibrated["validation"],
        proposal=list(proposal),
        gate=gate,
    )
    if gate["accepted"]:
        accepted = gate["full_proposal"]
        result.update(
            chosen="proposal",
            weights=accepted["weights"],
            blend_score=accepted["blend_score"],
        )
    incumbent = top if gate["accepted"] else old
    if getattr(phase.graph, "feature_plan", None) is not None:
        from . import adaptive_search

        decision, challenger = adaptive_search.challenge(
            phase,
            cal,
            screen,
            ref,
            proposal,
            proposal if gate["accepted"] else preds,
            alternatives=alternatives,
            **({"finalists": finalists} if finalists is not None else {}),
        )
        result["adaptive"] = decision
        if challenger is not None:
            accepted = decision["gate"]["full_proposal"]
            result.update(
                chosen="adaptive",
                weights=accepted["weights"],
                blend_score=accepted["blend_score"],
            )
            return freeze(
                challenger
                if isinstance(challenger, dict)
                else {challenger.name: challenger}
            )
    return freeze(incumbent)
