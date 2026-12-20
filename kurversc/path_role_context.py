"""Experimental structural-role summaries on declared relational paths.

A foreign key back to the predictive entity identifies participation, without
guessing its business meaning. For every such key, distinguish the queried
entity, other participants, and unknown participants. Ordinary reductions can
otherwise mix activity produced by an entity with activity it received.
"""

from dataclasses import asdict

from .path_temporal_context import PathTemporalContext
from .shared_context import _literal, _quote
from .signal_challengers import ChallengerUnavailable

import pandas as pd


STATISTICS = ("events", "actors", "first_age", "last_age", "span", "mean_age", "share")
ROLES = ("self", "other", "unknown")


def declared_paths(metadata, root, budget):
    """Bounded FK paths, including lookup-then-expansion peer contexts.

    Reversing an aggregation with a lookup only returns its known parent.
    Reversing a lookup with aggregation reaches sibling rows and is useful.
    """
    adjacency = {name: [] for name in metadata}
    for child, meta in metadata.items():
        for foreign, parent in meta["foreign"].items():
            if parent not in metadata or not isinstance(metadata[parent]["pkey"], str):
                continue
            key = metadata[parent]["pkey"]
            token = (child, foreign, parent, key)
            adjacency[parent].append((parent, child, key, foreign, True, token))
            adjacency[child].append((child, parent, foreign, key, False, token))
    paths = []

    def visit(node, path, counts):
        if len(path) == budget.maximum_depth:
            return
        for edge in sorted(adjacency[node], key=str):
            if path and path[-1][4] and not edge[4] and edge[5] == path[-1][5]:
                continue
            target = edge[1]
            if counts.get(target, 0) >= budget.maximum_table_occurrences:
                continue
            candidate = (*path, edge)
            paths.append(tuple(e[:4] for e in candidate))
            visit(target, candidate, {**counts, target: counts.get(target, 0) + 1})

    visit(root, (), {root: 1})
    return paths


class PathRoleContext(PathTemporalContext):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        plans = []
        constant_roles = 0
        complete_motifs = []
        for path in sorted(
            declared_paths(self.metadata, self.root, self.budget),
            key=lambda p: (len(p), str(p)),
        ):
            # One component represents one interaction with a root-type peer.
            # Extending that already-complete interaction produces a different
            # higher-order component, rather than hundreds of redundant paths.
            if any(path[: len(prefix)] == prefix for prefix in complete_motifs):
                continue
            nodes = [self.root, *[edge[1] for edge in path]]
            if not any(
                self.metadata[name]["date"] or self.metadata[name]["available"]
                for name in nodes
            ):
                continue
            original = dict(path=path, nodes=nodes)
            # Inner-join equalities can prove a role constant. Excluding such
            # duplicates is structural algebra, not a cardinality/name guess.
            parents = {}

            def find(value):
                parents.setdefault(value, value)
                if parents[value] != value:
                    parents[value] = find(parents[value])
                return parents[value]

            for index, (_, _, left, right) in enumerate(original["path"], 1):
                parents[find((index, right))] = find((index - 1, left))
            owner = find((0, self.metadata[self.root]["pkey"]))
            endpoint_roles = 0
            for node, name in [(len(path), nodes[-1])]:
                keys = dict(self.metadata[name]["foreign"])
                if name == self.root:
                    keys[self.metadata[name]["pkey"]] = self.root
                for column, parent in sorted(keys.items()):
                    if parent != self.root:
                        continue
                    if find((node, column)) == owner:
                        constant_roles += 1
                        continue
                    prefix = f"path_role_p{len(plans):03d}"
                    columns = [
                        prefix + "_" + window + "_" + role + "_" + stat
                        for window in ["all", "recent"]
                        for role in ROLES
                        for stat in STATISTICS
                    ]
                    plans.append(
                        dict(
                            path=original["path"],
                            nodes=original["nodes"],
                            numeric=[],
                            actor_node=node,
                            actor_column=column,
                            prefix=prefix,
                            columns=columns,
                        )
                    )
                    endpoint_roles += 1
            if endpoint_roles:
                complete_motifs.append(path)
        if not plans:
            raise ChallengerUnavailable(
                "No declared participant foreign key back to the predictive entity"
            )
        self.plans = plans
        self.columns = [c for plan in plans for c in plan["columns"]]
        self.audit = dict(
            strategy="declared_path_participant_roles",
            budget=asdict(self.budget),
            plans=plans,
            feature_count=len(self.columns),
            all_matching_foreign_keys_considered=True,
            all_declared_bounded_paths_considered=True,
            lookup_then_sibling_expansion=True,
            minimal_root_type_interaction_motifs=True,
            role_definition="Declared root-type key equality to the queried root, inequality, or NULL",
            structurally_constant_role_keys_excluded=constant_roles,
            guessed_semantic_roles=False,
            source_sampling=False,
            target_labels_used=False,
            raw_routing_identifiers_emitted=False,
            windows=["all_known_history", "one_declared_prediction_horizon"],
        )

    def _base_sql(self, plan, boundary):
        base = super()._base_sql(plan, boundary)
        head, source = base.split(" FROM ", 1)
        actor = f"n{plan['actor_node']}.{_quote(plan['actor_column'])}"
        owner = "n0." + _quote(self.metadata[self.root]["pkey"])
        role = f"CASE WHEN {actor} IS NULL THEN 'unknown' WHEN {actor}={owner} THEN 'self' ELSE 'other' END"
        return head + "," + actor + " AS __actor," + role + " AS __role FROM " + source

    def _readout(self, plan, window, cutoff):
        clock = f"TIMESTAMP {_literal(str(pd.Timestamp(cutoff)))}"
        seconds = self.horizon.total_seconds()
        age = f"(EPOCH({clock}-__clock)/{seconds!r})"
        where = (
            "TRUE"
            if window == "all"
            else "__clock>="
            + f"TIMESTAMP {_literal(str(pd.Timestamp(cutoff) - self.horizon))}"
        )
        fields = []
        names = []
        counts = set()
        for role in ROLES:
            condition = "__role=" + _literal(role)
            prefix = plan["prefix"] + "_" + window + "_" + role + "_"
            expressions = [
                f"COUNT(*) FILTER(WHERE {condition})",
                f"COUNT(DISTINCT __actor) FILTER(WHERE {condition})",
                f"MAX({age}) FILTER(WHERE {condition})",
                f"MIN({age}) FILTER(WHERE {condition})",
                f"EPOCH(MAX(__clock) FILTER(WHERE {condition})-MIN(__clock) FILTER(WHERE {condition}))/{seconds!r}",
                f"AVG({age}) FILTER(WHERE {condition})",
                f"COUNT(*) FILTER(WHERE {condition})/CAST(COUNT(*) AS DOUBLE)",
            ]
            fields.extend(
                expression + " AS " + _quote(prefix + stat)
                for stat, expression in zip(STATISTICS, expressions, strict=True)
            )
            names.extend(prefix + stat for stat in STATISTICS)
            counts.update(prefix + stat for stat in ["events", "actors"])
        selected = [
            f"COALESCE(r.{_quote(name)},0) AS {_quote(name)}"
            if name in counts
            else "r." + _quote(name)
            for name in names
        ]
        sql = (
            "WITH compressed AS (SELECT __owner,"
            + ",".join(fields)
            + " FROM path_base WHERE "
            + where
            + " GROUP BY __owner) "
            'SELECT q."row",'
            + ",".join(selected)
            + ' FROM path_queries q LEFT JOIN compressed r ON q.entity=r.__owner ORDER BY q."row"'
        )
        return sql, names
