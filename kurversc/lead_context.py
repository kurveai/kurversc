"""Match replay copies to the lead times of the masked validation schedule."""

import numpy as np
import pandas as pd
from graphreduce import base_reliability
from .snapshot_replay import ReplayGraph, ReplayUnavailable


def lead_medians(dates, *, boundary, horizon, copies):
    """Represent equal-mass strata by their medians. Retain repeated medians."""
    if not isinstance(copies, int) or not 1 <= copies <= 3:
        raise ValueError("Expected the existing bounded replay multiplicity")
    gaps = base_reliability.availability_gap(dates, boundary=boundary, horizon=horizon)
    if not len(gaps) or not gaps.max() > 0:
        raise ReplayUnavailable("Synchronized observation and forecast clocks")
    return tuple(
        map(
            float,
            np.quantile(
                gaps, (np.arange(copies) + 0.5) / copies, method="inverted_cdf"
            ),
        )
    )


class LeadReplayGraph(ReplayGraph):
    """Use existing replay with a different training clock, frozen for refits."""

    def training_clocks(self, times):
        if self.plan is None:
            if self.phase != "inner":
                raise ValueError("A masked refit needs a frozen lead schedule")
            name = self.task.time_col
            dates = pd.read_parquet(self.path / "eval_table.parquet", columns=[name])[
                name
            ]
            # ReplayGraph has already fixed its row cap, so keep the copy count.
            self.lags = lead_medians(
                dates,
                boundary=self.boundary,
                horizon=self.task.timedelta,
                copies=len(self.lags),
            )
        return super().training_clocks(times)
