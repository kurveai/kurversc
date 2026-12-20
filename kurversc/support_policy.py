"""Research policy for one extra forecast on the nominated historical support."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from kurversc import learners
from kurversc.adaptive_support import Support
from kurversc import temporal_blend as tb
from kurversc.temporal_blend import auc


@dataclass(frozen=True)
class Observation:
    backend: str
    support: Support
    period: tb.Period


@dataclass(frozen=True)
class Choice:
    backend: str
    support: Support
    arm: str
    evidence: tb.Decision

    def apply(self, reference, *, learner, companion=None, support=None):
        """Abstentions require no extra prediction. Never change learner or window."""
        if learners.name(learner) != self.backend:
            raise ValueError("Learner changed")
        p = _probabilities(reference)
        if self.arm == "reference":
            if companion is not None:
                raise ValueError("No extra fit requested")
            return p
        if support != self.support or self.arm not in ("timing", "plain"):
            raise ValueError("Unexpected historical support or forecast")
        other = _probabilities(companion)
        if p.shape != other.shape:
            raise ValueError("Unaligned predictions")
        return (p + other) / 2


def _probabilities(values):
    a = np.asarray(values, dtype=float)
    if a.ndim != 1 or not a.size or not ((0 <= a) & (a <= 1)).all():
        raise ValueError("Expected finite probabilities")
    return a


def observe(
    support,
    *,
    learner,
    origin,
    available,
    entities,
    y,
    reference,
    timing,
    plain,
    timing_repeat=None,
    plain_repeat=None,
):
    """Two fixed comparisons and their paired contrast on released outcomes."""
    ref = _probabilities(reference)
    arms = {}
    if (timing_repeat is None) != (plain_repeat is None):
        raise ValueError("Expected both support arms for every seed")
    for name, values, repeat in (
        ("timing", timing, timing_repeat),
        ("plain", plain, plain_repeat),
    ):
        forecasts = [_probabilities(values)]
        if repeat is not None:
            forecasts.append(_probabilities(repeat))
        if any(p.shape != ref.shape for p in forecasts):
            raise ValueError("Unaligned predictions")
        arms[name] = (ref + np.stack(forecasts)) / 2
    period = tb.paired_period(origin, available, entities, y, ref, arms, auc)
    timed, control = period.effects["timing"], period.effects["plain"]
    effects = dict(period.effects)
    effects["increment"] = tb.Comparison(
        timed.gain - control.gain,
        timed.influence - control.influence,
        tuple(a - b for a, b in zip(timed.seed_gains, control.seed_gains, strict=True)),
    )
    return Observation(
        learners.name(learner),
        support,
        tb.Period(origin, available, period.entities, effects),
    )


def select(history, support, *, learner, as_of, alpha=0.05):
    """Use only completed forecasts of the same rule and configured backend.

    Support can change over time as the eligible population grows or shrinks.
    Correct simultaneously for both options and the costlier option's increment.
    """
    observations = tuple(history)
    backend = learners.name(learner)
    if pd.isna(as_of) or any(r.backend != backend for r in observations):
        raise ValueError("Expected a cutoff and matching historical learner")
    result = tb.select([r.period for r in observations], as_of, alpha=alpha)
    passing = {k for k, v in result.estimates.items() if v.status == "eligible"}
    arm = "reference"
    if "plain" in passing:
        arm = "plain"
    if "timing" in passing and ("plain" not in passing or "increment" in passing):
        arm = "timing"
    return Choice(backend, support, arm, result)
