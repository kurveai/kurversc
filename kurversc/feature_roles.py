"""Role-derived model exclusions from a GraphReduce execution plan.

Grouping keys must remain in materialized relations for routing, but a raw
alias is not an ordered payload attribute. Aggregate counts/distinct counts
are retained. No values, targets, column-name heuristics or task names are used.
This experimental projection does not change the default procedure.
"""


def routing_aliases(execution_plan, columns):
    columns = set(columns)
    result = set()
    for record in execution_plan.get("records", []):
        key = record.get("reduce_key")
        if key is None:
            continue
        keys = (key,) if isinstance(key, str) else tuple(key)
        prefix = record["node_prefix"]
        result.update(
            f"{prefix}_{item}" for item in keys if f"{prefix}_{item}" in columns
        )
    return tuple(sorted(result))
