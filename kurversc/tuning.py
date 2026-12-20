"""Declared, task-independent tuning presets for staged relational search.

Presets are opt-in experiments. They never inspect a dataset identity, schema
name, benchmark score, or held-out target. The existing learner remains the
control, and the shared temporal admission rule selects any replacement.
"""

from copy import deepcopy


TEMPORAL_CONSERVATIVE_V1 = "temporal-conservative-v1"
TEMPORAL_SELECTION_V1 = "temporal-selection-v1"
TUNING_PROFILES = (TEMPORAL_CONSERVATIVE_V1, TEMPORAL_SELECTION_V1)


def catboost_tuning_candidates(profile=None):
    if profile is None:
        return ()
    if profile not in TUNING_PROFILES:
        raise ValueError(f"Unknown tuning profile: {profile}")
    if profile == TEMPORAL_SELECTION_V1:
        return ()
    from .catboost_backend import TUNING_CANDIDATES

    return tuple((name, deepcopy(params)) for name, params in TUNING_CANDIDATES)


def graph_tuning_options(profile=None):
    """Do not spend current validation performance to simplify a graph.

    The recent full validation block is the primary deployment proxy. Older small
    folds and structural complexity cannot replace its leader with a worse recent
    score. Historical folds remain available for reporting and later admission.
    """
    if profile is None:
        return {}
    catboost_tuning_candidates(profile)  # Validate the declared profile.
    return dict(
        complexity_selector=False,
        rerank_nested_depth_safety=False,
        rerank_practical_recent_ties=True,
        rerank_complexity_classification_loss_cap=0.0,
        rerank_complexity_regression_relative_loss_cap=0.0,
    )


def tuning_contract(profile=None):
    if profile is None:
        return None
    return dict(
        profile=profile,
        graph_options=graph_tuning_options(profile),
        candidates=[
            dict(name=name, model_params=params)
            for name, params in catboost_tuning_candidates(profile)
        ],
        incumbent=(
            "explicitly configured learner and selected training-support policy"
            if profile == TEMPORAL_SELECTION_V1
            else "unchanged default CatBoost and selected training-support policy"
        ),
        same_graph_and_training_policy=True,
        per_fold_early_stopping=False,
        selection="shared optional-candidate temporal gate",
        require_recent_confidence_bound=True,
        eligibility_depends_on_previous_admissions=False,
        dataset_specific_choices=False,
        heldout_targets_used=False,
    )
