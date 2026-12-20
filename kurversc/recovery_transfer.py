"""Optional matched exposure challenger for an already selected graph recipe.

No new graph fields, scale discovery rules or estimators live here. Reuse
the same rows, features, backend, seed and blend for each matched pair.
"""

from dataclasses import replace
import numpy as np

from . import recovery_search, recovery_rates, fast_propagation


def attach_scale(graph, x, *, frozen=None):
    """Collect one aligned exposure without requesting additional peer features."""
    if graph.task.definition.kind != "regression":
        raise ValueError("An exposure readout requires regression")
    if graph.phase == "inner":
        if frozen is not None:
            raise ValueError("Fit the scale on the training snapshot")
        frozen = recovery_rates.discover(graph)
        if frozen is None:
            return None
    elif graph.phase != "outer" or frozen is None:
        raise ValueError("Outer predictions require a frozen scale")
    recovery_rates.augment(graph, x.iloc[:, :0], fast_propagation.Propagation(), frozen)
    return frozen


def relative_members(phase, specs):
    """Replay native regressors on the existing GraphReduce relative log scale.

    A separate single-view alias for each candidate preserves the exact feature
    order and label-history mask while using Phase's normal rate transform.
    Member names stay fixed so the incumbent blend can be applied unchanged.
    """
    if (
        phase.source.task.definition.kind != "regression"
        or not specs
        or any(spec.estimator != "native" for spec in specs.values())
    ):
        raise ValueError("Expected a nonempty set of native regression members")
    if getattr(phase.graph, "rate_scale", None) is None or np.shape(
        getattr(phase.graph, "exposure", None)
    ) != (len(phase.x),):
        raise ValueError("Missing or unaligned exposure")
    results = {}
    for key, spec in specs.items():
        columns = recovery_search.fields(spec, phase.groups)
        audit = {}
        view = replace(phase, groups={"rates": columns}, audit=audit)
        results[key] = view.predict(replace(spec, view="rates", estimator="relative"))
        phase.audit["relative/" + key] = audit
    return results
