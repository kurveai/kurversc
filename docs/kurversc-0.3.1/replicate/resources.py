"""Use the public package interface with an explicit budget after an allocation failure."""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from kurversc import PredictionTask, TaskContext, run_inductive_task
from relarena.models.kurversc import KurveRSC20261226System
from relbench.base import TaskType


def with_budget(memory, threads, batch=40000, dated=False):
    if not dated and (memory, threads, batch) == ("20GiB", 4, 40000):
        return KurveRSC20261226System

    class ResourceRun(KurveRSC20261226System):
        name = f"local-resource-run-{memory}-{threads}-{batch}" + (
            "-dated" if dated else ""
        )

        def run(self, task, *, inner_split, outer_split, seed, time_limit=None):
            started = time.monotonic()
            if task.task_type not in self.supported_task_types:
                raise ValueError(task.task_type)
            context = TaskContext.from_protocol_splits(
                task=PredictionTask(
                    entity_table=task.entity_table,
                    entity_key=task.entity_col,
                    timestamp=task.time_col,
                    target=task.target_col,
                    horizon=task.timedelta,
                    kind="regression"
                    if task.task_type == TaskType.REGRESSION
                    else "classification",
                    label_available_at=getattr(task, "label_available_at", None),
                ),
                inner_split=inner_split,
                outer_split=outer_split,
            )
            if batch != 40000 or dated:
                assert seed == 0 and self.model_backend == "catboost"
                from kurversc import prepare_inductive_context
                from kurversc.forecast import _aligned_predictions

                prepared = prepare_inductive_context(context)
                with tempfile.TemporaryDirectory(
                    dir=os.environ.get("KURVERSC_SCRATCH_DIR")
                ) as tmp:
                    manifest = prepared.export(Path(tmp) / "input")
                    output = Path(tmp) / "output"
                    env = {
                        k: v
                        for k, v in os.environ.items()
                        if k != "PYTHONPATH" and not k.startswith("KURVERSC_")
                    }
                    env.update(
                        TMPDIR=tmp,
                        OMP_NUM_THREADS="1",
                        OPENBLAS_NUM_THREADS="1",
                        MKL_NUM_THREADS="1",
                        VECLIB_MAXIMUM_THREADS="1",
                    )
                    command = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        str(manifest),
                        str(output),
                        memory,
                        str(threads),
                        str(batch),
                        str(int(dated)),
                    ]
                    remaining = min(
                        23 * 3600, time_limit if time_limit is not None else 23 * 3600
                    ) - (time.monotonic() - started)
                    subprocess.run(command, env=env, timeout=remaining, check=True)
                    result = _aligned_predictions(
                        prepared.task, context.requests, output
                    )
                    target = Path(
                        tempfile.mkdtemp(
                            prefix="kurversc-", dir=os.environ["KURVERSC_AUDIT_DIR"]
                        )
                    )
                    for f in [
                        "portable-results.json",
                        "selection.json",
                        "predictions.parquet",
                    ]:
                        shutil.copyfile(output / f, target / f)
                    return result
            return run_inductive_task(
                context,
                model_backend=self.model_backend,
                seed=seed,
                time_limit=None
                if time_limit is None
                else time_limit - (time.monotonic() - started),
                memory=memory,
                threads=threads,
            )

    return ResourceRun


if __name__ == "__main__":
    # Separate, unregistered execution. Only shrink the working set of
    # independent per-request SQL reductions. Preserve all histories and labels.
    from graphreduce.request_graph import RequestGraph
    from kurversc.inductive import run

    manifest, output, memory, threads, batch, dated = sys.argv[1:]
    if int(dated):
        from graphreduce import request_rates

        assert request_rates.MAX_UNPARTITIONED_ROWS == 500_000
        request_rates.MAX_UNPARTITIONED_ROWS = 0
        print("Partition every peer rate join by date", flush=True)
    assert RequestGraph.request_batch_size == 40000
    RequestGraph.request_batch_size = int(batch)
    print("GraphReduce request batch size", RequestGraph.request_batch_size, flush=True)
    run(
        Path(manifest),
        Path(output),
        model_backend="catboost",
        threads=int(threads),
        memory=memory,
    )
