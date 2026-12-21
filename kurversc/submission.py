"""Versioned, masked KurveRSC candidate. The harness owns held-out scoring."""

import argparse
from importlib.util import find_spec
from pathlib import Path

from . import learners


PROFILE = "kurversc-0.3.0-rc1"


def require_engine():
    """Check the optimized GraphReduce API separately from the native fit API."""
    modules = (
        "activity_runs",
        "base_rates",
        "base_reliability",
        "event_tempo",
        "interaction_history",
        "recurrence",
        "relationship_state",
        "request_reduction",
        "request_time",
        "request_graph",
        "request_propagation",
        "request_events",
        "request_features",
        "request_payloads",
        "request_families",
        "request_rates",
        "request_relationships",
        "source_annotation",
    )
    missing = [name for name in modules if find_spec(f"graphreduce.{name}") is None]
    if missing:
        raise ImportError(
            "The optimized worker needs the GraphReduce research source described "
            "in docs/kurversc-0.3.0/README.md. Missing modules: " + ", ".join(missing)
        )


def run_bundle(
    context,
    output,
    *,
    seed=0,
    memory="12GiB",
    threads=4,
    model_backend=learners.DEFAULT_BACKEND,
    portable=False,
    text_ensemble=False,
    context_search=False,
    relational_search=None,
    portable_challengers=False,
    history_dir=None,
    auto_history=False,
    history_alpha=0.05,
):
    from .history_evidence import comparison_alpha

    alpha = comparison_alpha(history_alpha)
    if auto_history and (history_dir is not None or not portable_challengers):
        raise ValueError(
            "Automatic evidence requires --portable-challengers and no --history-dir"
        )
    if history_dir is not None:
        if not portable_challengers:
            raise ValueError("Historical selection requires --portable-challengers")
        history_dir = Path(history_dir)
        if not history_dir.is_dir():
            raise NotADirectoryError(history_dir)
    require_engine()
    from . import recovery, submission_policy
    from .recovery_context import Budget

    policy = submission_policy
    if relational_search and (not context_search or history_dir is not None):
        raise ValueError(
            "Relational search requires context search and fresh historical evidence"
        )
    if context_search:
        if not portable or not text_ensemble:
            raise ValueError(
                "Context search requires portable search and the text ensemble"
            )
        from .context_search import Policy

        policy = Policy(relational_search=relational_search)
    elif text_ensemble:
        if not portable:
            raise ValueError("The text ensemble requires portable search")
        from . import portable_text_policy

        policy = portable_text_policy
    elif portable:
        from . import portable_policy

        policy = portable_policy

    def primary(dest, adapter, **options):
        return recovery.run(
            Path(context),
            Path(dest),
            learner=adapter,
            threads=threads,
            memory=memory,
            budget=Budget(seed=seed),
            events=True,
            base_rate_features=True,
            adaptive_features=True,
            candidate_policy=policy,
            **options,
        )

    if not portable_challengers:
        return primary(output, model_backend)
    if not portable:
        raise ValueError("Portable challenger selection requires --portable")
    from tempfile import TemporaryDirectory
    import shutil
    from . import portable_candidate

    out = Path(output)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if auto_history:
        history_dir = out / "history"
    adapter = learners.resolve(model_backend, threads=threads)
    with TemporaryDirectory(dir=out.parent) as tmp:
        base = Path(tmp) / "primary"
        result = primary(base, adapter, export_challengers=True)
        receipt = portable_candidate.run(
            Path(context),
            base,
            out,
            learner=adapter,
            history_dir=history_dir,
            generate_history=dict(threads=threads, memory=memory, alpha=alpha)
            if auto_history
            else None,
        )
        audit = out / "primary"
        audit.mkdir()
        for key in (
            "selection.json",
            "portable-results.json",
            "predictions.parquet",
            "validation.parquet",
        ):
            if (base / key).exists():
                shutil.copyfile(base / key, audit / key)
        receipt["primary_seconds"] = result["elapsed_seconds"]
        receipt["elapsed_seconds"] += result["elapsed_seconds"]
        receipt["primary_source_hashes"] = result["source_hashes"]
        portable_candidate.save(out / "portable-results.json", receipt)
        if history_dir is not None:
            from . import history_worker

            return history_worker.finish(
                Path(context), out, threads, memory, history_dir, learner=adapter
            )
        return receipt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--context", required=True)
    p.add_argument("--output", required=True)
    learners.add_learner_arguments(p)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument(
        "--portable",
        action="store_true",
        help="Screen distribution strategies using the selected backend's native or binary objectives",
    )
    p.add_argument(
        "--text-ensemble",
        action="store_true",
        help="Validate a separate TF-IDF linear readout alongside the portable tabular backend",
    )
    p.add_argument(
        "--context-search",
        action="store_true",
        help="Validate mature history and relational payload candidates at full fidelity",
    )
    p.add_argument(
        "--relational-search",
        choices=("joint", "profiled", "change"),
        help="Experimental cumulative options: rank all families, then profile contested paths, then include external activity changes",
    )
    p.add_argument(
        "--portable-challengers",
        action="store_true",
        help="Use the same selected learner for paired, validation-gated challenger fits",
    )
    p.add_argument(
        "--history-dir",
        type=Path,
        help="Optional context-keyed validation forecasts for historical support selection",
    )
    p.add_argument(
        "--auto-history",
        action="store_true",
        help="Generate evidence from released inner periods for this context",
    )
    p.add_argument(
        "--history-alpha",
        type=float,
        default=0.05,
        help="Error budget across historical interventions within this task",
    )
    p.add_argument("--memory", default="12GiB")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    try:
        require_engine()
    except ImportError as exc:
        p.error(str(exc))
    from . import recovery

    run_bundle(
        args.context,
        args.output,
        history_dir=args.history_dir,
        auto_history=args.auto_history,
        history_alpha=args.history_alpha,
        seed=args.seed,
        threads=args.threads,
        memory=args.memory,
        portable=args.portable,
        text_ensemble=args.text_ensemble,
        context_search=args.context_search,
        relational_search=args.relational_search,
        portable_challengers=args.portable_challengers,
        model_backend=recovery.cli_learner(p, args),
    )


if __name__ == "__main__":
    main()
