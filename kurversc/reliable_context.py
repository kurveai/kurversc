"""Experimental source-estimated reliability for aligned numerical context.

For every numeric payload on every declared shared-object path, estimate an
exchangeable random-intercept variance decomposition from historical source
rows. The resulting n/(n + within/between) reliability replaces hand-chosen
pseudo-event strengths. No prediction target, response role, prior admission,
or business/schema name is consulted. Classification and regression share it.
"""

import copy

import numpy as np
import pandas as pd

from .context_residuals import ContextResiduals, STATISTICS
from .shared_context import _literal


def source_reliability(count, total, square):
    """Method-of-moments reliability from sufficient statistics of ALL objects.

    Variance of object means = between-object variance + within/n. The pooled
    within-object estimate uses its residual degrees of freedom. When either
    variance is unidentifiable, retain the unregularized observed mean; do not
    manufacture a prior strength. A zero between variance pools completely.
    """
    n, s, q = [np.asarray(a, dtype=float) for a in (count, total, square)]
    if not (n.shape == s.shape == q.shape) or n.ndim != 1:
        raise ValueError("Aligned object moments required")
    if (
        not all(np.isfinite(a).all() for a in [n, s, q])
        or (n < 0).any()
        or (n != np.floor(n)).any()
    ):
        raise ValueError("Finite nonnegative integer object counts required")
    keep = n > 0
    n, s, q = n[keep], s[keep], q[keep]
    if not len(n):
        return dict(available=False, reason="No observed numerical values")
    # Canonical order prevents source row/table order affecting FP reduction.
    order = np.lexsort((q, s, n))
    n, s, q = n[order], s[order], q[order]
    mu = float(s.sum() / n.sum())
    df = float((n - 1).sum())
    if len(n) < 2 or df <= 0:
        return dict(
            available=False,
            reason="Within/between variance not identifiable",
            mean=mu,
            objects=len(n),
        )
    within = float(np.maximum(q - s * s / n, 0).sum() / df)
    between = max(0.0, float(np.var(s / n, ddof=1) - within * np.mean(1 / n)))
    return dict(
        available=True,
        mean=mu,
        objects=len(n),
        observations=int(n.sum()),
        within_variance=within,
        between_variance=between,
        full_pooling=between == 0.0,
        strength=None if between == 0.0 else within / between,
        estimator="Source-only pooled within variance and de-noised variance of object means",
    )


class ReliableContext(ContextResiduals):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.plans = copy.deepcopy(self.plans)
        self.columns = []
        self.priors = {}
        for index, plan in enumerate(self.plans):
            plan["prefixes"] = {
                w: f"reliable_context_p{index:03d}_{w}" for w in plan["windows"]
            }
            plan["columns"] = [
                plan["prefixes"][w] + f"_v{j:03d}_" + stat
                for w in plan["windows"]
                for j in range(len(plan["numeric"]))
                for stat in STATISTICS
            ]
            self.columns.extend(plan["columns"])
        self.audit.update(
            strategy="source_estimated_aligned_context_reliability",
            plans=self.plans,
            feature_count=len(self.columns),
            fixed_pseudocounts=None,
            model_hyperparameters=None,
            reliability="n / (n + within_variance / between_variance)",
            prior_mean="Earliest training-cutoff source-only empirical mean",
            raw_peer_variance_retained=True,
            fit_maps={},
        )

    def fit(self, requests, *, phase_boundary):
        if (
            list(requests) != ["entity", "cutoff"]
            or requests.empty
            or requests.isna().any().any()
        ):
            raise ValueError("Complete initial source queries required")
        dates = pd.to_datetime(requests.cutoff)
        if dates.nunique() != 1 or dates.max() > pd.Timestamp(phase_boundary):
            raise ValueError("One initial historical cutoff required")
        self.fit_cutoff = pd.Timestamp(dates.iloc[0])
        self._connection()
        try:
            for index, plan in enumerate(self.plans):
                self._run(
                    "CREATE OR REPLACE TEMP TABLE context_base AS "
                    + self._base_sql(plan, self.fit_cutoff)
                )
                for window in plan["windows"]:
                    where = (
                        "TRUE"
                        if window == "all"
                        else "__clock>="
                        + f"TIMESTAMP {_literal(str(self.fit_cutoff - self.horizon))}"
                    )
                    fields = ["__object"]
                    for j in range(len(plan["numeric"])):
                        fields.extend(
                            [
                                f"COUNT(v{j}) AS n{j}",
                                f"SUM(v{j}) AS s{j}",
                                f"SUM(v{j}*v{j}) AS q{j}",
                            ]
                        )
                    moments = self._run(
                        "SELECT "
                        + ",".join(fields)
                        + " FROM context_base WHERE "
                        + where
                        + " GROUP BY __object ORDER BY __object",
                        frame=True,
                    )
                    for j in range(len(plan["numeric"])):
                        rows = moments.loc[moments[f"n{j}"].gt(0)]
                        prior = source_reliability(
                            rows[f"n{j}"], rows[f"s{j}"], rows[f"q{j}"]
                        )
                        self.priors[(index, window, j)] = prior
                        self.audit["fit_maps"][f"{index}/{window}/{j}"] = prior
                self._run("DROP TABLE context_base")
        finally:
            self.close()
        self.audit["fit_cutoff"] = str(self.fit_cutoff)
        return self

    def _readout_sql(self, plan, window, cutoff):
        # The parent query already subtracts the entire querying root and
        # preserves raw peer support/variance. Replace only its peer mean.
        sql, names = super()._readout_sql(plan, window, cutoff)
        index = next(i for i, p in enumerate(self.plans) if p is plan)
        for j in range(len(plan["numeric"])):
            prior = self.priors[(index, window, j)]
            if not prior["available"]:
                continue
            count = f"(COALESCE(g.n{j},0)-COALESCE(o.n{j},0))"
            total = f"(COALESCE(g.s{j},0)-COALESCE(o.s{j},0))"
            original = f"({total}/NULLIF({count},0))"
            # A real-valued prior is DOUBLE, not a fixed-precision SQL decimal.
            # E.g. 0.9473684210526315 * COUNT(*) can otherwise overflow a
            # DECIMAL(18,16) despite entirely ordinary probabilities/counts.
            if prior["full_pooling"]:
                replacement = f"CAST({float(prior['mean'])!r} AS DOUBLE)"
            else:
                strength = f"CAST({float(prior['strength'])!r} AS DOUBLE)"
                mean = f"CAST({float(prior['mean'])!r} AS DOUBLE)"
                replacement = (
                    f"(({total}+{strength}*{mean})/NULLIF({count}+{strength},0))"
                )
            # Keep zero current-peer support missing. Historical prior alone
            # must not invent a present-day shared peer observation.
            replacement = f"(CASE WHEN {count}>0 THEN {replacement} ELSE NULL END)"
            needle = original + f" AS expected{j}"
            if sql.count(needle) != 1:
                raise ValueError(
                    "Installed residual query changed; reliability rewrite not applicable"
                )
            sql = sql.replace(needle, replacement + f" AS expected{j}")
            own = f"(a.s{j}/NULLIF(a.n{j},0))"
            needle = own + "-" + original + f" AS residual{j}"
            if sql.count(needle) != 1:
                raise ValueError("Installed aligned residual query changed")
            sql = sql.replace(needle, own + "-" + replacement + f" AS residual{j}")
        return sql, names

    def transform(self, requests, *, phase_boundary):
        if not hasattr(self, "fit_cutoff"):
            raise ValueError("Fit source reliability before inference")
        if pd.Timestamp(phase_boundary) < self.fit_cutoff:
            raise ValueError("Source phase precedes fitted historical reliability")
        if pd.to_datetime(requests.cutoff).min() < self.fit_cutoff:
            raise ValueError("Query precedes fitted historical reliability")
        return super().transform(requests, phase_boundary=phase_boundary)
