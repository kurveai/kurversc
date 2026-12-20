"""Bound every intermediate association frontier without choosing a path.

This experimental variant applies identical label-free bottom-hash sampling
after every aggregation hop. All declared paths and all foreign-key roles are
retained. No response field or alphabetically preferred path is inspected.
Its masses describe sampled bags; exact activity counts remain in base views.
"""

from dataclasses import dataclass

from .shared_context import (
    SharedContextBudget,
    SharedContextRepresentation,
    _literal,
    _quote,
)


@dataclass(frozen=True)
class BoundedSharedContextBudget(SharedContextBudget):
    memberships_per_query: int = 128


class BoundedSharedContextRepresentation(SharedContextRepresentation):
    """At most 8192 x 128 frontier records per path step by default.

    Sampling is deterministic by structural row identity, independent of
    query order, target values, response fields and physical source row order.
    Lookup hops remain exact. Small neighborhoods remain entirely exact.
    """

    def __init__(self, budget=None):
        super().__init__(budget or BoundedSharedContextBudget())

    def _columns(self, name):
        meta = self.metadata_[name]
        return sorted(
            set(
                [
                    *([meta["pkey"]] if isinstance(meta["pkey"], str) else []),
                    *meta["foreign"],
                ]
            )
        )

    def _clock(self, name, alias, cutoff):
        meta = self.metadata_[name]
        clauses = []
        if meta["date"]:
            op = {"strict": "<", "inclusive": "<=", "exact": "="}[meta["boundary"]]
            clauses.append(
                f"CAST({alias}.{_quote(meta['date'])} AS TIMESTAMP){op}{cutoff}"
            )
        if meta["available"]:
            clauses.append(
                f"CAST({alias}.{_quote(meta['available'])} AS TIMESTAMP)<={cutoff}"
            )
        return clauses

    def _identity(self, name, alias, parent_hash=None):
        meta = self.metadata_[name]
        # A declared primary key identifies the row. Otherwise structural
        # keys and clocks identify indistinguishable relationship records.
        names = [meta["pkey"]] if isinstance(meta["pkey"], str) else self._columns(name)
        names = sorted(set([*names, *([meta["date"]] if meta["date"] else [])]))
        values = [f"CAST({alias}.{_quote(col)} AS VARCHAR)" for col in names]
        if parent_hash:
            values.append(parent_hash)
        canonical = "list_sort(list_value(" + ",".join(values) + "))"
        return f"md5(to_json({canonical}))"

    def _source(self, path):
        root = self.root_
        meta = self.metadata_[root]
        columns = self._columns(root)
        project = ",".join(
            f'n.{_quote(col)} AS "__key_{i}"' for i, col in enumerate(columns)
        )
        initial = (
            f'SELECT q."row" AS "__row",q.entity AS "__entity",q.cutoff AS "__cutoff",'
            f'{self._identity(root, "n")} AS "__hash",{project} '
            f"FROM cooc_queries q JOIN read_parquet({_literal(self.database_ / (root + '.parquet'))}) n "
            f"ON n.{_quote(meta['pkey'])}=q.entity"
        )
        clocks = self._clock(root, "n", "q.cutoff")
        if clocks:
            initial += " WHERE " + " AND ".join(clocks)
        definitions = [f"frontier0 AS ({initial})"]
        for number, edge in enumerate(path, 1):
            _, target, left, right, aggregate, _ = edge
            previous_index = columns.index(left)
            columns = self._columns(target)
            project = ",".join(
                f'n.{_quote(col)} AS "__key_{i}"' for i, col in enumerate(columns)
            )
            identity = self._identity(target, "n", 'p."__hash"')
            current = (
                f'SELECT p."__row",p."__entity",p."__cutoff",{identity} AS "__hash",{project} '
                f"FROM frontier{number - 1} p JOIN read_parquet({_literal(self.database_ / (target + '.parquet'))}) n "
                f'ON p."__key_{previous_index}"=n.{_quote(right)}'
            )
            clocks = self._clock(target, "n", 'p."__cutoff"')
            if clocks:
                current += " WHERE " + " AND ".join(clocks)
            if aggregate:
                keys = ",".join(f'"__key_{i}"' for i in range(len(columns)))
                current = (
                    f'SELECT * EXCLUDE ("__rank") FROM (SELECT *,ROW_NUMBER() OVER '
                    f'(PARTITION BY "__row" ORDER BY "__hash",{keys}) AS "__rank" FROM ({current})) '
                    f'WHERE "__rank"<={self.budget.memberships_per_query}'
                )
            definitions.append(f"frontier{number} AS MATERIALIZED ({current})")
        key_index = columns.index(self.metadata_[path[-1][1]]["pkey"])
        object_key = f'"__key_{key_index}"'
        final = (
            f'SELECT "__row" AS "row",{object_key} AS object_id '
            f"FROM frontier{len(path)} WHERE {object_key} IS NOT NULL"
        )
        if path[-1][1] == root:
            final += f' AND {object_key}<>"__entity"'
        source = "(WITH " + ",".join(definitions) + " " + final + ") q"
        return source, "TRUE", "CAST(q.object_id AS VARCHAR)"

    def fit(self, *args, **kwargs):
        super().fit(*args, **kwargs)
        self.audit_.update(
            frontier_sampling="Bottom MD5 of structural row identity after every aggregation hop",
            maximum_frontier_records_per_step=self.budget.fit_examples
            * self.budget.memberships_per_query,
            sampled_mass_is_exact_activity_count=False,
            lookup_hops_exact=True,
            all_eligible_paths_retained=True,
            response_fields_used=False,
        )
        return self
