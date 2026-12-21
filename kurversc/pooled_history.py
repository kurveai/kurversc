"""Optional fallback when historical support selection keeps the reference.

Use the last three completed single-origin periods from the same binary
task, primary recipe and learner. The caller supplies the existing capped
pool timing forecasts, aligned to the reference in each period. No graph
or estimator is built here. A half blend is a control only.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from kurversc import learners
from kurversc import temporal_blend as tb
from kurversc.support_policy import _probabilities
from kurversc.temporal_blend import auc


def _blends(reference, companion):
    p, q = _probabilities(reference), _probabilities(companion)
    if p.shape != q.shape:
        raise ValueError("Expected aligned probabilities")
    a, b = (logit(np.clip(x, 1e-9, 1 - 1e-9)) for x in (p, q))
    return dict(
        prob=0.75 * p + 0.25 * q, odds=expit(0.75 * a + 0.25 * b), half=(p + q) / 2
    )


@dataclass(frozen=True)
class Observation:
    backend: str
    period: tb.Period


def observe(*, learner, origin, available, entities, y, reference, pooled):
    """Compare a single forecast per entity against the unchanged primary."""
    if not pd.Index(entities).is_unique:
        raise ValueError("Expected a single origin with unique entities")
    period = tb.paired_period(
        origin, available, entities, y, reference, _blends(reference, pooled), auc
    )
    return Observation(learners.name(learner), period)


@dataclass(frozen=True)
class Decision:
    backend: str
    arm: str
    evidence: tb.Decision

    def apply(self, reference, *, learner, pooled=None):
        if learners.name(learner) != self.backend:
            raise ValueError("Learner changed")
        if self.arm == "reference":
            if pooled is not None:
                raise ValueError("No extra fit requested")
            return _probabilities(reference)
        if self.arm not in ("prob", "odds") or self.evidence.selected != self.arm:
            raise ValueError("Expected a supported quarter blend")
        return _blends(reference, pooled)[self.arm]


def select(history, *, learner, as_of, primary_arm, alpha):
    """Use a multiplicity-adjusted alpha across interventions. Retain prior decisions.

    A fallback requires a positive paired lower bound, a positive gain in
    each of three periods, and an unambiguous winner. The paired selector
    also adjusts for the three candidate comparisons.
    """
    name = learners.name(learner)
    observations = tuple(history)[-3:]
    if pd.isna(as_of) or any(o.backend != name for o in observations):
        raise ValueError("Expected a cutoff and matching historical learner")
    if primary_arm not in ("reference", "plain", "timing"):
        raise ValueError("Unknown primary decision")
    result = tb.select([o.period for o in observations], as_of, alpha=alpha)
    arm = "reference"
    if (
        primary_arm == "reference"
        and len(observations) == 3
        and result.selected in ("prob", "odds")
        and not learners.bounded(learner)
    ):
        arm = result.selected
    return Decision(name, arm, result)
