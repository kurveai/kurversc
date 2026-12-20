"""Opt-in historical replay with many forecasts sharing one observed state."""

import pandas as pd
from .snapshot_replay import ReplayGraph


def shared_clocks(times, *, boundary, horizon, lags):
    """Stagger equal-width historical blocks ending at the observation boundary.

    The frozen maximum forecast lead plus one label horizon sets the span.
    Each phase uses one snapshot per block, at or before every row in it.
    The number of phases equals the original replay multiplicity.
    """
    limit = pd.Timestamp(boundary)
    unit = pd.Timedelta(horizon)
    if (
        not len(lags)
        or not len(times)
        or pd.isna(limit)
        or pd.isna(unit)
        or unit <= pd.Timedelta(0)
        or times.isna().any()
        or (times > limit).any()
        or min(lags) < 0
        or not max(lags) > 0
    ):
        raise ValueError("Expected historical dates and a delayed forecast schedule")
    span = unit * (1 + max(lags))
    clocks = []
    for j in range(len(lags)):
        anchor = limit - (span * j // len(lags))
        blocks = (times - anchor) // span
        observed = anchor + blocks * span
        if (observed > times).any() or ((times - observed) >= span).any():
            raise ValueError("Unaligned replay interval")
        clocks.append(observed)
    return clocks


class SharedCutoffGraph(ReplayGraph):
    """Only change the historical observation grid. Keep all graph reductions and query clocks."""

    def training_clocks(self, times):
        return shared_clocks(
            times, boundary=self.boundary, horizon=self.task.timedelta, lags=self.lags
        )
