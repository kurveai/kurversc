"""Run an inductive forecast on synthetic data with only pip install kurversc."""

import numpy as np
import pandas as pd

from kurversc import PredictionTask, SourceTable, TaskContext, run_inductive_task


def example_context(kind="classification", count=80):
    day = pd.Timedelta(days=1)
    start = pd.Timestamp("2024-01-01")
    ids = np.arange(80)
    members = pd.DataFrame({"id": ids, "region": ids % 4})
    events = pd.concat(
        [
            pd.DataFrame(
                {
                    "member_id": ids,
                    "when": start + (i - 0.5) * day,
                    "value": (ids + i) % 11,
                }
            )
            for i in range(6)
        ],
        ignore_index=True,
    )

    def observed(i):
        return pd.DataFrame(
            {
                "member": ids,
                "asof": start + i * day,
                "outcome": (ids + i) % (2 if kind == "classification" else 5),
            }
        )

    requests = pd.DataFrame({"member": ids[::-1][:count], "asof": start + 5 * day})
    return TaskContext.from_tables(
        tables={
            "members": SourceTable(members, primary_key="id", timeless=True),
            "events": SourceTable(
                events, foreign_keys={"member_id": "members"}, timestamp="when"
            ),
        },
        task=PredictionTask("members", "member", "asof", "outcome", day, kind),
        training=pd.concat([observed(i) for i in range(4)], ignore_index=True),
        validation=observed(4),
        requests=requests,
        inner_cutoff=start + 4 * day,
        outer_cutoff=start + 5 * day,
    )


if __name__ == "__main__":
    context = example_context()
    predictions = run_inductive_task(context, threads=1, memory="1GiB")
    print(context.request_keys.assign(prediction=predictions).head())
