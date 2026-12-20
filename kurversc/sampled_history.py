"""Optional binary history candidate. Call on complete mature history only.

One prevalence-adjusted fit replaces the ordinary pair of fits. The other
two fits use the adapter's existing regularized variant. Selection belongs
to the caller's out-of-time validation, and the default worker is unchanged.
"""

from dataclasses import replace

import numpy as np
from scipy.special import expit, logit

from . import extended_history, fast_search, learners


def sample(labels, *, limit, seed):
    """Return original row positions and the log prior-odds correction.

    Sample uniformly within each class without replacement. Each retained
    minority example has four majority examples. Preserve the population
    ratio for prediction by removing the shift in the training log odds.
    """
    y = np.asarray(labels, dtype=float)
    if y.ndim != 1 or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected a vector of binary outcomes")
    if not isinstance(limit, (int, np.integer)) or not 5 <= limit <= 250_000:
        raise ValueError("Invalid row budget for sampled history")
    counts = np.bincount(y.astype(int), minlength=2)
    rare = int(counts.argmin())
    if counts[rare] == 0 or counts[1 - rare] <= 4 * counts[rare]:
        return None
    n = min(limit // 5, int(counts[rare]))
    rng = np.random.default_rng(seed)
    ids = np.sort(
        np.concatenate(
            [
                rng.choice(np.flatnonzero(y == c), size=size, replace=False)
                for c, size in [(rare, n), (1 - rare, 4 * n)]
            ]
        )
    )
    return ids, float(logit(y.mean()) - logit(y[ids].mean()))


def predict(source, x, train, recipe, learner, *, as_of, threads=2, limit=250_000):
    """Produce the historical candidate or abstain before fitting.

    The graph must include every released training request followed by the
    queries. Running this on a preselected row sample would change the prior.
    """
    task = source.task
    if (
        recipe is None
        or not recipe.regularized
        or task.definition.kind != "classification"
    ):
        return None
    model = learners.resolve(learner, threads=threads)
    variant = getattr(model, "regularized_adapter", None)
    if learners.bounded(model) or not callable(variant):
        return None
    if len(source.mature_labels(train, as_of)) != len(train):
        raise ValueError("Training outcomes must all be released by the forecast")
    selection = sample(train[task.target_col], limit=limit, seed=recipe.seed)
    if selection is None:
        return None
    ids, shift = selection
    smooth, audit = extended_history.predict(
        task, x, train, replace(recipe, regularized=False), variant()
    )
    raw, cost = fast_search.predict(
        model,
        task,
        x,
        train,
        list(recipe.columns),
        (),
        ids,
        fast_search.Budget(limit, query_batch=8192, seed=recipe.seed),
    )
    adjusted = expit(logit(np.clip(raw, 1e-9, 1 - 1e-9)) + shift)
    return (smooth + adjusted) / 2, dict(
        regularized=audit, sampled=cost, log_odds_shift=shift
    )
