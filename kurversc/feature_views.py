"""Training-only exact redundancy checks for experimental feature views."""

import hashlib

import numpy as np
import pandas as pd


def nonredundant_numeric_columns(base, addition, *, categorical=()):
    """Retain genuine extra columns rather than duplicated predictor copies.

    This examines feature values only, never labels or evaluation rows. Exact
    numeric equality includes missingness. Schema names/order do not determine
    whether an added column is redundant with the existing numeric payload.
    """
    if len(base) != len(addition):
        raise ValueError("Aligned training feature rows required")
    excluded = set(categorical)

    def signature(series):
        values = np.ascontiguousarray(
            series.to_numpy(dtype=np.float64, copy=True, na_value=np.nan)
        )
        values[np.isnan(values)] = np.nan
        values[values == 0] = 0.0  # Canonicalize signed zero as well as NaN payloads.
        return hashlib.sha256(memoryview(values)).hexdigest()

    known = {}
    for name in base:
        if name not in excluded and pd.api.types.is_numeric_dtype(base[name]):
            known.setdefault(signature(base[name]), name)
    keep, duplicates = [], {}
    for name in addition:
        if not pd.api.types.is_numeric_dtype(addition[name]):
            raise ValueError("Numeric added view required")
        key = signature(addition[name])
        if key in known:
            duplicates[name] = known[key]
        else:
            keep.append(name)
            known[key] = name
    return keep, dict(
        strategy="exact_training_numeric_content",
        kept=keep,
        duplicates=duplicates,
        evaluation_rows_used=False,
        target_association_used=False,
    )
