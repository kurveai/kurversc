"""Experimental object-conditioned distribution comparisons before root pooling.

Every numeric payload on every declared shared path participates. If all
observed values fit the global bin capacity, preserve their identities;
otherwise use historical quantiles. Missingness is another observed state.
Compare complete own/leave-root-out peer histograms, rather than interpreting
any binary value as a response or treating a category code as an ordinal score.
"""

import copy
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd

from .shared_context import _literal, _quote
from .shared_numeric_context import SharedNumericContext


STATISTICS = (
    "own_events",
    "peer_support",
    "coverage",
    "agreement",
    "affinity",
    "total_variation",
    "jensen_shannon",
    "own_unseen_mass",
    "peer_entropy",
)
BIN_CAPACITY = 8  # Same bounded capacity as the existing seven-cutpoint base CDF.


def fit_numeric_bins(provider, *, table, columns):
    """Shared source-only bounded vocabulary; no labels or column-name roles."""
    quantiles = (
        "[" + ",".join(repr(i / BIN_CAPACITY) for i in range(1, BIN_CAPACITY)) + "]"
    )
    result = []
    for j in range(len(columns)):
        row = provider._run(
            f"SELECT COUNT(DISTINCT v{j}) AS levels,MAX(v{j}) AS maximum,QUANTILE_DISC(v{j},{quantiles}) AS cuts FROM "
            + _quote(table),
            frame=True,
        ).iloc[0]
        levels = int(row.levels)
        values = None
        if levels <= BIN_CAPACITY:
            values = provider._run(
                f"SELECT DISTINCT v{j} AS value FROM "
                + _quote(table)
                + f" WHERE v{j} IS NOT NULL ORDER BY v{j}",
                frame=True,
            ).value.to_numpy(dtype=float)
            cuts = values[:-1]
            strategy = "all_observed_levels"
        else:
            cuts = np.unique(np.asarray(row.cuts, dtype=float))
            cuts = cuts[cuts < float(row.maximum)]
            strategy = "historical_equal_probability_quantiles"
        result.append(
            (
                cuts.tolist(),
                None if values is None else values.tolist(),
                dict(
                    levels=levels,
                    cutpoints=cuts.tolist(),
                    strategy=strategy,
                    missing_state=-1,
                    unseen_state=-2,
                ),
            )
        )
    return result


class DistributionContext(SharedNumericContext):
    field_order = 1
    emit_bin_states = False

    def _groups(self, plan):
        return list(combinations(range(len(plan["numeric"])), self.field_order))

    @staticmethod
    def _group_name(group):
        return "_".join(f"v{j:03d}" for j in group)

    def _histogram_channels(self):
        own = [
            (-1, "own_missing_share"),
            (-2, "own_new_share"),
            *[(i, f"own_bin{i}_share") for i in range(BIN_CAPACITY)],
        ]
        residual = [(i, f"residual_bin{i}_share") for i in range(BIN_CAPACITY)]
        return own, residual

    def _statistics(self):
        if not self.emit_bin_states:
            return STATISTICS
        own, residual = self._histogram_channels()
        return (
            *STATISTICS,
            *[name for _, name in own],
            *[name for _, name in residual],
        )

    def __init__(self, *, maximum_output_columns=10_000, **kwargs):
        super().__init__(**kwargs)
        self.plans = copy.deepcopy(
            [p for p in self.plans if len(p["numeric"]) >= self.field_order]
        )
        self.columns = []
        self.cuts = {}
        self.levels = {}
        from .signal_challengers import ChallengerUnavailable

        if not self.plans:
            raise ChallengerUnavailable(
                f"No group of {self.field_order} numeric fields on a declared shared path"
            )
        if maximum_output_columns < 1:
            raise ValueError("Positive representation column budget required")
        width = sum(
            comb(len(p["numeric"]), self.field_order)
            * len(p["windows"])
            * len(self._statistics())
            for p in self.plans
        )
        if width > maximum_output_columns:
            raise ChallengerUnavailable(
                "All eligible field groups exceed the global representation column capacity; no field subset was chosen"
            )
        for i, plan in enumerate(self.plans):
            plan["prefixes"] = {
                w: f"distribution_context_p{i:03d}_{w}" for w in plan["windows"]
            }
            plan["columns"] = [
                plan["prefixes"][w] + "_" + self._group_name(group) + "_" + s
                for w in plan["windows"]
                for group in self._groups(plan)
                for s in self._statistics()
            ]
            self.columns.extend(plan["columns"])
        self.audit.update(
            strategy="aligned_own_peer_histogram_comparison",
            plans=self.plans,
            feature_count=len(self.columns),
            bin_capacity=BIN_CAPACITY,
            fit_bins={},
            maximum_output_columns=maximum_output_columns,
            field_order=self.field_order,
            all_eligible_field_combinations=True,
            retain_bounded_state_channels=self.emit_bin_states,
            bin_rule="All observed values if they fit, otherwise equal-probability quantiles; missingness separate",
            source_labels_used=False,
            selected_binary_or_response_field=None,
            fixed_pseudocounts=None,
            distribution_measures=list(STATISTICS),
            pooling="Own event count weights, separately for each field/path/window",
            zero_probability="Explicit unseen mass; Jensen-Shannon uses exact zero-mass limits",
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
            raise ValueError("One historical initial cutoff required")
        self.fit_cutoff = pd.Timestamp(dates.iloc[0])
        self._connection()
        try:
            for i, plan in enumerate(self.plans):
                self._run(
                    "CREATE OR REPLACE TEMP TABLE context_base AS "
                    + self._base_sql(plan, self.fit_cutoff)
                )
                for j, (cuts, values, audit) in enumerate(
                    fit_numeric_bins(
                        self, table="context_base", columns=plan["numeric"]
                    )
                ):
                    if values is not None:
                        self.levels[(i, j)] = values
                    self.cuts[(i, j)] = cuts
                    self.audit["fit_bins"][f"{i}/{j}"] = audit
                self._run("DROP TABLE context_base")
        finally:
            self.close()
        self.audit["fit_cutoff"] = str(self.fit_cutoff)
        return self

    def _bin(self, index, column):
        if (index, column) in self.levels:
            return (
                "(CASE WHEN v"
                + str(column)
                + " IS NULL THEN -1 "
                + "".join(
                    f"WHEN v{column}={float(value)!r} THEN {i} "
                    for i, value in enumerate(self.levels[(index, column)])
                )
                + "ELSE -2 END)"
            )
        cuts = self.cuts[(index, column)]
        return (
            "(CASE WHEN v"
            + str(column)
            + " IS NULL THEN -1 "
            + "".join(
                f"WHEN v{column}<={float(value)!r} THEN {i} "
                for i, value in enumerate(cuts)
            )
            + f"ELSE {len(cuts)} END)"
        )

    def _readout_sql(self, plan, window, cutoff):
        index = next(i for i, p in enumerate(self.plans) if p is plan)
        where = (
            "TRUE"
            if window == "all"
            else "__clock>="
            + f"TIMESTAMP {_literal(str(pd.Timestamp(cutoff) - self.horizon))}"
        )
        requested = "__owner IN (SELECT DISTINCT entity FROM context_queries)"
        outputs = []
        names = []
        zero = set()
        # Each field is processed symmetrically. There is no first/rarest
        # column, class value, cardinality applicability gate, or response role.
        groups = self._groups(plan)
        for group in groups:
            cell = (
                self._bin(index, group[0])
                if len(group) == 1
                else "("
                + "+".join(
                    f"({self._bin(index, j)}+2)*{(BIN_CAPACITY + 2) ** power}"
                    for power, j in enumerate(group)
                )
                + ")"
            )
            ctes = [
                f"binned AS (SELECT __owner,__object,__clock,{cell} AS bin FROM context_base)",
                f"own AS (SELECT __owner,__object,bin,COUNT(*) AS n FROM binned WHERE {requested} GROUP BY __owner,__object,bin)",
                "members AS (SELECT __owner,__object,SUM(n) AS own_n FROM own GROUP BY __owner,__object)",
                f"global_counts AS (SELECT __object,bin,COUNT(*) AS n FROM binned WHERE {where} GROUP BY __object,bin)",
                f"own_window AS (SELECT __owner,__object,bin,COUNT(*) AS n FROM binned WHERE {requested} AND {where} GROUP BY __owner,__object,bin)",
                "keys AS (SELECT __owner,__object,bin FROM own UNION SELECT m.__owner,m.__object,g.bin FROM members m JOIN global_counts g USING (__object))",
                "cells AS (SELECT k.__owner,k.__object,k.bin,COALESCE(o.n,0) AS own_bin,"
                "(COALESCE(g.n,0)-COALESCE(w.n,0)) AS peer_bin FROM keys k "
                "LEFT JOIN own o USING (__owner,__object,bin) LEFT JOIN global_counts g USING (__object,bin) "
                "LEFT JOIN own_window w USING (__owner,__object,bin))",
                "totals AS (SELECT *,SUM(own_bin) OVER(PARTITION BY __owner,__object) AS own_n,"
                "SUM(peer_bin) OVER(PARTITION BY __owner,__object) AS peer_n FROM cells)",
                "probability AS (SELECT *,own_bin*1.0/NULLIF(own_n,0) AS p,peer_bin*1.0/NULLIF(peer_n,0) AS q FROM totals)",
                "objects AS (SELECT __owner,__object,MAX(own_n) AS own_n,MAX(peer_n) AS peer_n,"
                "SUM(p*q) AS agreement,SUM(SQRT(p*q)) AS affinity,SUM(ABS(p-q))*.5 AS total_variation,"
                "SUM(CASE WHEN p>0 AND q IS NOT NULL THEN p*LN(2*p/(p+q)) ELSE 0 END"
                "+CASE WHEN q>0 THEN q*LN(2*q/(p+q)) ELSE 0 END)*.5 AS jensen_shannon,"
                "SUM(CASE WHEN q=0 THEN p ELSE 0 END) AS own_unseen_mass,"
                "SUM(CASE WHEN q>0 THEN -q*LN(q) ELSE 0 END) AS peer_entropy "
                "FROM probability GROUP BY __owner,__object)",
            ]
            if self.emit_bin_states:
                own_channels, residual_channels = self._histogram_channels()
                fields = [
                    f"SUM(CASE WHEN bin={state} THEN p ELSE 0 END) AS {_quote(name)}"
                    for state, name in own_channels
                ]
                fields.extend(
                    f"SUM(CASE WHEN bin={state} THEN p-q ELSE 0 END) AS {_quote(name)}"
                    for state, name in residual_channels
                )
                marker = "FROM probability GROUP BY __owner,__object)"
                if ctes[-1].count(marker) != 1:
                    raise ValueError("Distribution object reduction changed")
                ctes[-1] = ctes[-1].replace(
                    marker, "," + ",".join(fields) + " " + marker
                )
            matched = "CASE WHEN peer_n>0 THEN own_n ELSE 0 END"
            den = f"NULLIF(SUM({matched}),0)"
            expressions = [
                "SUM(own_n)",
                f"SUM(CASE WHEN peer_n>0 THEN own_n*peer_n ELSE 0 END)/{den}",
                f"SUM({matched})/NULLIF(SUM(own_n),0)",
                *[
                    f"SUM(CASE WHEN peer_n>0 THEN own_n*{s} ELSE 0 END)/{den}"
                    for s in STATISTICS[3:]
                ],
            ]
            if self.emit_bin_states:
                expressions.extend(
                    f"SUM(own_n*{s})/NULLIF(SUM(own_n),0)"
                    for s in self._statistics()[len(STATISTICS) :]
                    if s.startswith("own_")
                )
                expressions.extend(
                    f"SUM(CASE WHEN peer_n>0 THEN own_n*{_quote(name)} ELSE 0 END)/{den}"
                    for _, name in residual_channels
                )
            prefix = plan["prefixes"][window] + "_" + self._group_name(group) + "_"
            field_names = [prefix + s for s in self._statistics()]
            names.extend(field_names)
            zero.update([prefix + "own_events", prefix + "coverage"])
            ctes.append(
                "compressed AS (SELECT __owner,"
                + ",".join(
                    v + " AS " + _quote(n)
                    for v, n in zip(expressions, field_names, strict=True)
                )
                + " FROM objects GROUP BY __owner)"
            )
            outputs.append("WITH " + ",".join(ctes) + " SELECT * FROM compressed")
        # Keep the parent transform's one-row-per-request ordering and empty
        # roots. Each numeric input has eight fitted bins plus missing/unseen.
        ctes = [f"field{j} AS ({query})" for j, query in enumerate(outputs)]
        fields = []
        for j, group in enumerate(groups):
            for s in self._statistics():
                name = (
                    plan["prefixes"][window] + "_" + self._group_name(group) + "_" + s
                )
                value = "f" + str(j) + "." + _quote(name)
                fields.append(
                    (f"COALESCE({value},0)" if name in zero else value)
                    + " AS "
                    + _quote(name)
                )
        joins = "".join(
            f" LEFT JOIN field{j} f{j} ON q.entity=f{j}.__owner"
            for j in range(len(groups))
        )
        return "WITH " + ",".join(ctes) + ' SELECT q."row",' + ",".join(
            fields
        ) + " FROM context_queries q" + joins + ' ORDER BY q."row"', names

    def transform(self, requests, *, phase_boundary):
        if not hasattr(self, "fit_cutoff"):
            raise ValueError("Fit historical distribution bins first")
        if pd.Timestamp(phase_boundary) < self.fit_cutoff:
            raise ValueError("Source phase precedes the fitted historical bins")
        if pd.to_datetime(requests.cutoff).min() < self.fit_cutoff:
            raise ValueError("Query precedes the fitted historical bins")
        return super().transform(requests, phase_boundary=phase_boundary)


class PairDistributionContext(DistributionContext):
    """Every pair of payload fields, preserving joint events within objects.

    Joint histograms can distinguish equal marginal distributions with opposite
    dependence. Requiring two numeric inputs is an operator-arity requirement,
    without selecting a binary/response field or a conditioning-column role.
    """

    field_order = 2


class FullHistogramContext(DistributionContext):
    """Keep bounded own-state shares and signed peer contrasts alongside shape.

    Every fitted state is exposed, including both binary values. This preserves
    which states occurred without selecting a response value or guessing what
    a numeric code means. The per-field output remains below the existing
    32-function feature budget: nine shape/support summaries and 18 channels.
    """

    emit_bin_states = True


class JointHistogramContext(PairDistributionContext):
    """Retain every bounded state pair, not just its distribution's shape.

    The mixed-radix cells contain both fitted values and missing/new states
    for each operand. No pair, response field or cell polarity is preferred.
    The shared global column/cell limits bound the complete representation;
    exceeding them never selects a schema-specific subset of fields.
    """

    emit_bin_states = True

    def _histogram_channels(self):
        cells = (BIN_CAPACITY + 2) ** self.field_order
        return (
            [(i, f"own_cell{i}_share") for i in range(cells)],
            [(i, f"residual_cell{i}_share") for i in range(cells)],
        )
