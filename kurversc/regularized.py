"""Opt-in CatBoost alternative for a frozen feature view and training support.

The decision uses paired validation records. No dataset, score target or
outer result is part of the eligibility rule. Keep the incumbent whenever
any of the matched or earlier comparisons is missing or inconclusive.
"""

import math
from .catboost_backend import SmoothedBoost as SmoothedBoost


def qualified(evidence, earlier):
    """Three matched confirmations and positive gains on two earlier dates."""
    if len(evidence) != 3 or len(earlier) != 2:
        return False
    for outcome in evidence:
        for k in ("all", "confirmation"):
            z = outcome[k]
            if not (
                z["passed"]
                and z["interval"]
                and math.isfinite(z["interval"][0])
                and z["interval"][0] > 0
                and math.isfinite(z["gain"])
                and z["gain"] > 0
            ):
                return False
    return all(
        math.isfinite(g["all"]["gain"]) and g["all"]["gain"] > 0 for g in earlier
    )


def choose(candidates):
    """Maximize the worst confirmation lower bound among qualified variants."""
    viable = {
        variant: min(z["confirmation"]["interval"][0] for z in matches)
        for variant, (matches, past) in candidates.items()
        if qualified(matches, past)
    }
    return max(sorted(viable), key=viable.get) if viable else None
