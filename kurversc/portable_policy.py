"""Opt-in submission profile using the selected adapter for every supervised fit."""

from functools import partial
from pathlib import Path
from . import (
    bounded_atom_median,
    median_challenger,
    quantile_regression,
    recovery_search,
    submission_policy,
    zero_aware_regression,
)
from .submission_policy import (
    challenge as challenge,
    combine as combine,
    forecast as forecast,
)

PROFILE = "kurversc-0.3.0-portable"


def sources():
    return [
        *submission_policy.sources(),
        Path(__file__),
        *(
            Path(m.__file__)
            for m in (
                bounded_atom_median,
                median_challenger,
                quantile_regression,
                zero_aware_regression,
            )
        ),
    ]


def select(phase):
    return recovery_search.choose(
        phase, alternatives=partial(submission_policy._alternatives, portable=True)
    )
