"""Additional views compete on calibration entities only.

The ordinary search remains the fallback. Selection of the one new
challenger and its confirmation comparator does not consult confirmation
scores. No feature ranking is repeated on the outer snapshot.
"""

import numpy as np
import pandas as pd

from . import fast
from .recovery_context import admit, subset
from .recovery_search import Candidate


def rank_columns(x, y, ids, cols, seed):
    """Rank by agreement of binned target effects across two training halves.

    Work in narrow blocks so a wide memory-mapped matrix stays on disk.
    A column's identity, table order and validation labels are not inputs
    to its score. Missing values have their own bin.
    """
    rng = np.random.default_rng(seed)
    ids = np.asarray(ids)
    if (
        ids.ndim != 1
        or not np.issubdtype(ids.dtype, np.integer)
        or not len(ids)
        or ids.min() < 0
        or ids.max() >= len(y)
        or len(y) > len(x)
    ):
        raise ValueError("Ranking requires training positions only")
    indices = x.columns.get_indexer(cols)
    if (indices < 0).any() or len(set(cols)) != len(cols):
        raise ValueError("Ranking requires distinct known columns")
    if len(ids) > 4000:
        ids = np.sort(rng.choice(ids, 4000, replace=False))
    target = np.asarray(y.iloc[ids], dtype=float)
    z = (target - target.mean()) / max(target.std(), 1e-12)
    half = np.zeros(len(ids), dtype=bool)
    half[rng.permutation(len(ids))[: len(ids) // 2]] = True
    scores = {}
    for start in range(0, len(cols), 64):
        block = cols[start : start + 64]
        frame = x.iloc[ids, indices[start : start + len(block)]].copy()
        for c in frame:
            if not pd.api.types.is_numeric_dtype(frame[c]):
                codes = pd.factorize(frame[c])[0]
                frame[c] = np.where(codes < 0, np.nan, codes)
        bins = np.ceil(12 * frame.rank(pct=True).fillna(0).to_numpy()).astype(np.int32)
        bins += np.arange(len(block), dtype=np.int32) * 13
        size = 13 * len(block)

        def totals(mask):
            keys = bins[mask]
            return np.bincount(
                keys.ravel(),
                weights=np.broadcast_to(z[mask, None], keys.shape).ravel(),
                minlength=size,
            )

        count = np.bincount(bins.ravel(), minlength=size)
        agreement = (
            (totals(half) * totals(~half) / (count + 12)).reshape(-1, 13).sum(axis=1)
        )
        scores.update(zip(block, agreement, strict=True))
    return sorted(cols, key=lambda k: -scores[k])


def candidates(phase):
    graph = phase.graph
    extras = graph.varying_extras
    base = phase.groups["joint"]
    y = phase.train[phase.source.task.target_col]
    pool = base + extras + getattr(graph, "change_columns", [])
    budget = getattr(phase.learner, "adaptive_feature_budget", None)
    ranked = rank_columns(
        phase.x, y, graph.positions["screen_pool"], pool, graph.budget.seed
    )
    views = {}
    if graph.foundation:
        # Compare unpruned features on the same bounded context.
        views["native_joint"] = base
    for name, families in [
        ("time", {"clocks", "history"}),
        ("diverse", {"reductions"}),
        ("payload", {"payload"}),
    ]:
        add = [c for c in extras if graph.feature_plan.specs[c].family in families]
        if add:
            views[name] = base + add
    if len(ranked) > 128 or getattr(graph, "change_columns", None):
        views["compact"] = ranked[:128]
    seen = set()
    for name, cols in views.items():
        if budget and len(cols) > budget:
            allowed = set(cols)
            cols = [c for c in ranked if c in allowed][:budget]
        key = tuple(cols)
        if key and key not in seen:
            seen.add(key)
            phase.groups[name] = cols
            yield Candidate(name, "pool")


def challenge(
    phase,
    cal,
    screen,
    control,
    proposal,
    incumbent,
    *,
    alternatives=None,
    finalists=None,
):
    src, ev = phase.source, phase.evaluation
    target = ev[src.task.target_col].to_numpy(dtype=float)
    binary = src.task.definition.kind == "classification"
    sign = 1 if binary else -1
    native = phase.graph.foundation
    if native and len(screen) > 512:
        rng = np.random.default_rng(phase.graph.budget.seed)
        screen = np.sort(rng.choice(screen, 512, replace=False))
    info = dict(
        backend=phase.learner.name,
        feature_budget=getattr(phase.learner, "adaptive_feature_budget", None),
        native_screen=native,
        screen_rows=len(screen),
        screen={},
        widths={},
        accepted=False,
    )
    if not cal[screen].all():
        raise ValueError("Confirmation rows entered the adaptive screen")
    if binary and len(np.unique(target[screen])) < 2:
        return dict(info, reason="insufficient_screen_support"), None

    # Both references have been specified on calibration alone. Preselect
    # the stronger one for the held-back gate before comparing full fits.
    def score(values):
        return fast.select(src, ev.loc[cal], subset(values, cal))

    options = {"control": control, "proposal": proposal}
    results = {k: score(v) for k, v in options.items()}
    best = max(results, key=lambda k: sign * results[k]["blend_score"])
    ref = options[best]
    anchor = fast.blend(subset(ref, screen), results[best]["weights"])
    threshold = float(src.metric(target[screen], anchor))
    info.update(calibration_reference=best, reference_score=threshold)
    winner = None
    for spec in candidates(phase):
        pred = phase.predict(spec, screen=screen, native_screen=native)
        quality = float(src.metric(target[screen], pred))
        info["screen"][spec.name] = quality
        info["widths"][spec.name] = len(phase.groups[spec.view])
        if sign * (quality - threshold) > 0:
            winner, threshold = spec, quality
    if alternatives is not None:
        for name, specs in alternatives(phase, results[best]):
            predictions = {
                s.name: phase.predict(s, screen=screen, native_screen=native)
                for s in specs
            }
            quality = fast.select(src, ev.iloc[screen], predictions)["blend_score"]
            info["screen"][name] = quality
            if quality is not None and sign * (quality - threshold) > 0:
                winner, threshold = {s.name: s for s in specs}, quality
    pred = {}
    if winner is not None:
        chosen = winner if isinstance(winner, dict) else {winner.name: winner}
        pred = {name: phase.predict(spec) for name, spec in chosen.items()}
    if finalists is not None:
        # A small training subsample can change both the preferred window and
        # the estimated mass at zero. Rank these fits on calibration entities
        # at deployment fidelity. Only one contender sees confirmation labels.
        threshold = results[best]["blend_score"]
        info["full_calibration"] = {}
        if pred:
            quality = score(pred)["blend_score"]
            info["full_calibration"]["screen_winner"] = quality
            if sign * (quality - threshold) > 0:
                threshold = quality
            else:
                winner = None
        cache = dict(pred)
        for name, specs in finalists(phase, results[best]):
            candidates_by_name = {s.name: s for s in specs}
            if not candidates_by_name:
                continue
            for key, spec in candidates_by_name.items():
                if key not in cache:
                    cache[key] = phase.predict(spec)
            values = {k: cache[k] for k in candidates_by_name}
            quality = score(values)["blend_score"]
            info["full_calibration"][name] = quality
            if sign * (quality - threshold) > 0:
                winner, chosen, pred, threshold = (
                    candidates_by_name,
                    candidates_by_name,
                    values,
                    quality,
                )
    if winner is None:
        return dict(info, reason="no_screen_gain"), None
    gate = admit(src, ev, incumbent, pred, cal, reference_cal=ref)
    info.update(
        challenger="+".join(chosen),
        gate=gate,
        reason=gate["reason"],
        accepted=gate["accepted"],
    )
    return info, winner if gate["accepted"] else None
