"""Estimate optional forecast corrections from released, out-of-time predictions."""

from dataclasses import asdict, replace
import numpy as np
import pandas as pd

from . import extended_history, history_evidence, sampled_history, temporal_blend as tb


def summarize(frame, categorical, forecast, *, limit=32768):
    """Keep bounded numeric evidence. Hash the entity once across all windows."""
    if len(frame) != len(forecast):
        raise ValueError("Expected aligned history features and outcomes")
    tokens = pd.util.hash_pandas_object(forecast.entity, index=False).to_numpy()
    take = np.argsort(tokens, kind="stable")[:limit]
    fields = [
        name
        for i, name in enumerate(frame)
        if i not in categorical and pd.api.types.is_numeric_dtype(frame[name])
    ]
    # Store a narrow dtype and avoid a copy of the entire historical matrix.
    x = (
        frame.iloc[take, frame.columns.get_indexer(fields)]
        .reset_index(drop=True)
        .astype("float32", copy=False)
    )
    # Separate hashes so selecting the smallest hashes does not determine the fold.
    fit = tokens[take] % 3 == 0
    return x, forecast.iloc[take].reset_index(drop=True), fit


def _feature(x, key):
    name, mode = key
    v = x[name].to_numpy(dtype=float, na_value=np.nan)
    finite = np.isfinite(v)
    if mode == "seen":
        return finite.astype(float)
    clean = np.where(finite, v, 0.0)
    return np.sign(clean) * np.log1p(np.abs(clean))


def _matrix(x, keys):
    return np.column_stack([_feature(x, key) for key in keys])


def _timing(z):
    return (z.ref.to_numpy() + z.timed.to_numpy()) / 2


def _fit(blocks):
    """One regularized logistic score step, trained only on earlier calibration entities."""
    features = []
    scores = []
    targets = []
    for _, _, _, (x, z, mask) in blocks:
        if not mask.any() or z.y[mask].nunique() < 2:
            return None
        features.append(x.loc[mask])
        scores.append(_timing(z)[mask])
        targets.append(z.y.to_numpy()[mask])
    x = pd.concat(features, ignore_index=True, join="inner")
    p = np.clip(np.concatenate(scores), 1e-6, 1 - 1e-6)
    y = np.concatenate(targets)
    # Remove mean error within risk bands before ranking fields.
    bands = pd.qcut(p, 16, labels=False, duplicates="drop")
    if not np.isfinite(bands).all():
        return None
    groups = bands.astype(int)
    weight = np.maximum(np.bincount(groups), 1)

    def center(v):
        return v - (np.bincount(groups, weights=v) / weight)[groups]

    error = center(y - p)
    strength = {}
    for c in x:
        for mode in ("seen", "log"):
            v = center(_feature(x, (c, mode)))
            direction = v * error
            norm = np.linalg.norm(direction)
            if norm > 1e-8:
                strength[c, mode] = abs(direction.sum() / norm)
    keys = []
    directions = []
    for key in sorted(strength, key=strength.get, reverse=True)[:64]:
        a = _feature(x, key)
        a -= a.mean()
        norm = np.linalg.norm(a)
        if norm < 1e-8:
            continue
        a /= norm
        if any(abs(a @ b) > 0.85 for b in directions):
            continue
        keys.append(key)
        directions.append(a)
        if len(keys) == 8:
            break
    if not keys:
        return None
    matrix = _matrix(x, keys)
    mu = matrix.mean(axis=0)
    scale = matrix.std(axis=0)
    scale[scale < 1e-9] = 1
    a = np.clip((matrix - mu) / scale, -3, 3)
    beta = np.linalg.solve(
        (a.T * (p * (1 - p))) @ a + 100 * np.eye(len(keys)), a.T @ error
    )
    return dict(keys=keys, center=mu.tolist(), scale=scale.tolist(), beta=beta.tolist())


def offset(history, doc, alpha):
    """Validate two forward predictions on entities never used to train the offset."""
    paired = []
    for i in range(1, len(history)):
        cut, ready, _, (x, z, mask) = history[i]
        if history[i - 1][1] > cut:
            raise ValueError("Offset labels not released by forecast origin")
        fit = _fit(history[:i])
        if (
            not fit
            or any(c not in x for c, _ in fit["keys"])
            or z.y[~mask].nunique() < 2
        ):
            return
        ref = _timing(z)[~mask]
        pred = history_evidence.update(
            ref, history_evidence.apply_offset(x.loc[~mask], fit)
        )
        paired.append(
            tb.paired_period(
                cut, ready, z.entity[~mask], z.y[~mask], ref, {"offset": pred}, tb.auc
            )
        )
    result = tb.select(paired, history[-1][1], alpha=alpha)
    doc["offset_status"] = result.status
    if result.selected == "offset":
        fit = _fit(history[-2:])
        if fit:
            doc["offset"] = dict(
                **fit,
                available=str(history[-1][1]),
                evidence=asdict(result)["estimates"],
            )


def sampling(trial, doc, alpha):
    """Use the full mature matrix already materialized for the long-history fit."""
    x, tr, q, recipe = trial.sampling_inputs
    t = trial.t
    if not recipe.regularized or q[t.time_col].nunique() != 1 or t.label_available_at:
        return
    if (
        sampled_history.sample(
            tr[t.target_col], limit=trial.budget.rows, seed=recipe.seed
        )
        is None
    ):
        return
    cut = pd.Timestamp(trial.src.manifest["inner_cutoff"])
    if q[t.time_col].min() != cut:
        return
    # Include the current validation period. The outer evaluation is never used.
    ledger = pd.concat([tr, q], ignore_index=True)
    if len(ledger) != len(x):
        raise ValueError("Expected an unprojected mature matrix")
    pairs = []
    for origin in (cut - t.timedelta, cut):
        ready = origin + t.timedelta
        if ready > pd.Timestamp(trial.src.manifest["outer_cutoff"]):
            return
        rows = np.flatnonzero((ledger[t.time_col] + t.timedelta <= origin).to_numpy())
        test = np.flatnonzero((ledger[t.time_col] == origin).to_numpy())
        train = ledger.iloc[rows].reset_index(drop=True)
        valid = ledger.iloc[test]
        if train[t.target_col].nunique() != 2 or valid[t.target_col].nunique() != 2:
            return
        frame = x.iloc[np.r_[rows, test]].reset_index(drop=True)
        checks = {}
        for delta in (0, 1):
            plan = replace(recipe, seed=recipe.seed + delta)
            pred = sampled_history.predict(
                trial.src,
                frame,
                train,
                plan,
                trial.model,
                as_of=origin,
                limit=trial.budget.rows,
            )
            if pred is None:
                return
            ref, _ = extended_history.predict(t, frame, train, plan, trial.model)
            checks[f"seed_{delta}"] = tb.paired_period(
                origin,
                ready,
                valid[t.entity_col],
                valid[t.target_col],
                ref,
                {"sample": pred[0]},
                tb.auc,
            ).effects["sample"]
        pairs.append(tb.Period(origin, ready, valid[t.entity_col].to_numpy(), checks))
    result = tb.select(pairs, pairs[-1].available, alpha=alpha)
    doc["sampling"] = dict(
        available=str(pairs[-1].available),
        estimates=[asdict(v) for v in result.estimates.values()],
        controls=list(result.estimates),
    )
