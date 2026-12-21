"""Elide fits that cannot affect a frozen historical replay decision."""

from dataclasses import dataclass

import numpy as np

from .replay_safeguards import GROUPS, Rule


@dataclass(frozen=True)
class ForecastPlan:
    ordinary: bool
    replay: bool


def required_forecasts(rule: Rule, *, lead_mixture: bool, groups=None) -> ForecastPlan:
    """Return required fits, conservatively assuming any group until coverage is known.

    A lead mixture consumes both forecasts wherever the ordinary arm is used.
    The planner never subsets requests within a fit. In particular, transductive
    backends receive their unchanged prediction batch. Use only for inference
    with a locked rule, not for selection or paired validation.
    """
    # Evaluate the actual decision on basis vectors. This keeps eligibility,
    # weights, and input validation in Rule.predict.
    coverage = GROUPS if groups is None else groups
    n = len(coverage)
    if n == 0:
        raise ValueError("Expected nonempty forecast coverage")
    weights = rule.predict(np.zeros(n), np.ones(n), coverage)
    ordinary = bool(np.any(weights != 1))
    replay = bool(np.any(weights != 0)) or (ordinary and bool(lead_mixture))
    return ForecastPlan(ordinary, replay)


def reuse_only(reference: Rule, proposal: Rule, *, lead_mixture: bool) -> Rule:
    """Veto a new path before graph construction, regardless of future coverage.

    Both rules operate on the same frozen models, cohort features and optional
    lead mixture. This is a fit-budget check only, after statistical validation.
    A proposal may instead skip a fit already needed by the reference.
    """
    if reference.kind != proposal.kind:
        raise ValueError("Incompatible replay outcomes")
    if reference == proposal:
        return reference
    # Compare one possible coverage class at a time. A single global comparison
    # could hide a new fit on a batch containing only one type of request.
    for group in GROUPS:
        a = required_forecasts(reference, lead_mixture=lead_mixture, groups=[group])
        b = required_forecasts(proposal, lead_mixture=lead_mixture, groups=[group])
        if (b.ordinary and not a.ordinary) or (b.replay and not a.replay):
            return reference
    return proposal
