"""Fit attribute weights from released peer behavior, independently of task outcomes.

The caller isolates each observation clock and holds out entire entities.
GraphReduce supplies one leave-self-out peer estimate per attribute and channel.
Learning over those sufficient statistics avoids explicit all-pairs links.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import nnls


def _array(peers):
    x = np.asarray(peers, dtype=np.float64)
    if x.ndim != 3 or not x.shape[1] or not x.shape[2] or np.isinf(x).any():
        raise ValueError("Expected rows by profile fields by behavior channels")
    return x


@dataclass(frozen=True)
class BehavioralPeerWeights:
    """Nonnegative pooled estimates with the unused weight on a population mean.

    For a given channel a peer that shares attribute j with the recipient
    gets weight w_j / n_j. Multiple matches contribute additively. A missing
    field contributes its weight to the population instead. No graph keys
    or downstream target values enter the learned parameters.
    """

    population: np.ndarray
    weights: np.ndarray

    def __post_init__(self):
        mu = np.array(self.population, dtype=float, copy=True)
        w = np.array(self.weights, dtype=float, copy=True)
        if (
            mu.ndim != 1
            or not mu.size
            or w.ndim != 2
            or not w.shape[0]
            or w.shape[1] != mu.size
            or not np.isfinite(mu).all()
            or not np.isfinite(w).all()
            or (w < 0).any()
            or (w.sum(axis=0) > 1 + 1e-12).any()
        ):
            raise ValueError("Expected finite convex peer weights and population means")
        mu.setflags(write=False)
        w.setflags(write=False)
        object.__setattr__(self, "population", mu)
        object.__setattr__(self, "weights", w)

    @classmethod
    def fit(cls, peer_means, behavior):
        """Fit each channel on other entities' leave-self-out estimates.

        Each coefficient has a ridge penalty of one observation at the
        channel's variance. Scale any total above one back to unit mass.
        A constant channel needs only its population mean.
        """
        x = _array(peer_means)
        n, p, d = x.shape
        y = np.asarray(behavior, dtype=np.float64)
        if n < 2 or y.shape != (n, d) or not np.isfinite(y).all():
            raise ValueError("Need aligned, finite, historical behavior")
        mu = y.mean(axis=0)
        std = y.std(axis=0)
        w = np.zeros((p, d))
        for channel in np.flatnonzero(std > 0):
            a = x[:, :, channel] - mu[channel]
            a[np.isnan(a)] = 0
            b = y[:, channel] - mu[channel]
            coef, _ = nnls(
                np.vstack([a, std[channel] * np.eye(p)]), np.r_[b, np.zeros(p)]
            )
            w[:, channel] = coef / max(1.0, coef.sum())
        return cls(mu, w)

    def predict(self, peer_means, *, weighting="learned"):
        """Return the learned mixture or a matched equal-weight comparison.

        The matched control keeps the same total peer weight in each
        channel, replacing only the relative importance of attributes.
        """
        x = _array(peer_means)
        if x.shape[1:] != self.weights.shape:
            raise ValueError("Profile or behavior shape changed")
        w = self.weights
        if weighting == "equal":
            w = np.full_like(w, 1 / len(w))
        elif weighting == "matched":
            w = np.broadcast_to(w.mean(axis=0), w.shape)
        elif weighting != "learned":
            raise ValueError("Unknown weighting rule")
        centered = x - self.population
        centered[np.isnan(centered)] = 0
        return self.population + np.einsum("npc,pc->nc", centered, w)
