"""Shared machinery for card-history features.

Definition of "earlier": row j is history for row i when both belong to the same card and
``trans_time_j < trans_time_i`` (strictly). Rows with identical timestamps never count as history
for each other, so every feature is independent of how ties are ordered. Labels are never used.

All three splits are concatenated and processed in one chronological pass, so a validation or test
row sees the card's earlier transactions from earlier splits (as production would), never later ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

CARD = "cc_num"
TIME = "trans_time"
TXN = "trans_num"
MAX_WINDOW_S = 7 * 86_400


@dataclass(frozen=True)
class History:
    """Rows sorted by (card, time, trans_num) with index arrays for strictly-earlier lookups.

    Attributes:
        df: the sorted frame with a fresh RangeIndex.
        order: original row position of each sorted row (used by :meth:`to_original`).
        t: whole seconds since the earliest transaction.
        key: ``card_code * span + t``, ascending; lets one global ``searchsorted`` act per card.
        start: sorted index of each row's card's first row.
        hi: sorted index of the first row with the same card and time >= own time. Rows
            ``start..hi-1`` are exactly the strictly earlier rows of the same card.
    """

    df: pd.DataFrame
    order: np.ndarray
    t: np.ndarray
    key: np.ndarray
    start: np.ndarray
    hi: np.ndarray

    @property
    def n_prior(self) -> np.ndarray:
        """Number of strictly earlier transactions of the same card."""
        return self.hi - self.start

    def to_original(self, feats: pd.DataFrame) -> pd.DataFrame:
        """Reorder a frame aligned to the sorted rows back to the caller's original row order."""
        return feats.set_axis(self.order).sort_index().reset_index(drop=True)

    # --- fixed-length windows -------------------------------------------------------------
    def _window_start(self, seconds: int) -> np.ndarray:
        if not 0 < seconds <= MAX_WINDOW_S:
            raise ValueError(f"window must be in (0, {MAX_WINDOW_S}] seconds")
        return np.searchsorted(self.key, self.key - seconds, side="left")

    def count_in_window(self, seconds: int) -> np.ndarray:
        """Earlier same-card transactions with time in ``[t - seconds, t)``."""
        return self.hi - self._window_start(seconds)

    def sum_in_window(self, values: np.ndarray, seconds: int) -> np.ndarray:
        """Sum of ``values`` over the earlier same-card transactions in ``[t - seconds, t)``."""
        cs = np.concatenate([[0.0], np.cumsum(values, dtype="float64")])
        return cs[self.hi] - cs[self._window_start(seconds)]

    # --- expanding statistics -------------------------------------------------------------
    def prior_stat(self, values, stat: str) -> np.ndarray:
        """Expanding ``mean``/``std``/``median`` of ``values`` over strictly earlier card rows.

        NaN when there are no earlier rows (and for ``std`` with fewer than two).
        """
        s = pd.Series(np.asarray(values, dtype="float64"))
        after = s.groupby(self.df[CARD].to_numpy(), sort=False).transform(
            lambda x: getattr(x.expanding(), stat)()
        ).to_numpy()
        out = after[np.maximum(self.hi - 1, 0)]
        return np.where(self.n_prior > 0, out, np.nan)

    def at_previous(self, values) -> np.ndarray:
        """Value of the most recent strictly earlier same-card row (NaN for the card's first row).

        If several earlier rows share the latest timestamp, the last by ``trans_num`` is used.
        """
        v = np.asarray(values, dtype="float64")
        return np.where(self.n_prior > 0, v[np.maximum(self.hi - 1, 0)], np.nan)

    # --- grouped (e.g. card x category) counts and sums -----------------------------------
    def group_prior_count(self, keys: list[str]) -> np.ndarray:
        """Strictly earlier rows with the same values of ``keys`` (``keys`` must include the card)."""
        d = self.df
        earlier_in_order = d.groupby(keys, sort=False, observed=True).cumcount()
        same_time = d.groupby([*keys, TIME], sort=False, observed=True).cumcount()
        return (earlier_in_order - same_time).to_numpy()

    def group_prior_sum(self, keys: list[str], values) -> np.ndarray:
        """Sum of ``values`` over strictly earlier rows with the same values of ``keys``."""
        d = self.df
        v = pd.Series(np.asarray(values, dtype="float64"), index=d.index)
        by_keys = [d[k] for k in keys]
        earlier_in_order = v.groupby(by_keys, observed=True).cumsum() - v
        same_time = v.groupby([*by_keys, d[TIME]], observed=True).cumsum() - v
        return np.maximum((earlier_in_order - same_time).to_numpy(), 0.0)


def build_history(df: pd.DataFrame) -> History:
    """Sort ``df`` by (card, time, trans_num) and precompute the strictly-earlier index arrays.

    Args:
        df: frame with ``cc_num``, ``trans_time`` and ``trans_num`` and a default RangeIndex.

    Raises:
        ValueError: if timestamps have sub-second parts (the window arithmetic is in whole seconds).
    """
    if not df.index.equals(pd.RangeIndex(len(df))):
        raise ValueError("df must have a default RangeIndex")
    d = df.sort_values([CARD, TIME, TXN], kind="stable")
    order = d.index.to_numpy()
    d = d.reset_index(drop=True)
    for col in (CARD, "category", "merchant"):  # plain strings: stable group keys
        if col in d.columns:
            d[col] = d[col].astype(str)
    if (d[TIME] != d[TIME].dt.floor("s")).any():
        raise ValueError("trans_time must have whole-second resolution")
    t = ((d[TIME] - d[TIME].min()) // pd.Timedelta(seconds=1)).to_numpy("int64")
    span = int(t.max()) + MAX_WINDOW_S + 1
    code = pd.factorize(d[CARD])[0].astype("int64")
    key = code * span + t
    start = np.searchsorted(key, code * span, side="left")
    hi = np.searchsorted(key, key, side="left")
    return History(df=d, order=order, t=t, key=key, start=start, hi=hi)
