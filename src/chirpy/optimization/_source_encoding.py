"""Contiguous, disjoint Tx groups shared by first- and second-order TD runs."""
from __future__ import annotations

import numpy as np


class GroupedEncoding:
    """K realizations per group, stored sample-major: (k=0,g=0..G-1), ...

    Averaging all G*K rows gives the mean of the G group objectives, each
    averaged over K codes. BORN_K realizations are a prefix of G*BORN_K rows,
    so reducing Born sampling never silently drops a group.
    """

    def __init__(self, n_tx, n_groups=1, K=1):
        for name, value in (("n_tx", n_tx), ("N_GROUPS", n_groups), ("K", K)):
            if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if n_groups > n_tx:
            raise ValueError(f"N_GROUPS={n_groups} exceeds selected physical Tx count={n_tx}")
        self.n_tx, self.n_groups, self.K = int(n_tx), int(n_groups), int(K)
        self.groups = tuple(np.array_split(np.arange(self.n_tx), self.n_groups))
        self.tx_group_ids = np.empty(self.n_tx, dtype=np.int32)
        for g, ids in enumerate(self.groups):
            self.tx_group_ids[ids] = g
        self.row_group_ids = np.tile(np.arange(self.n_groups, dtype=np.int32), self.K)
        self.row_sample_ids = np.repeat(np.arange(self.K, dtype=np.int32), self.n_groups)

    @property
    def size(self):
        return self.n_groups * self.K

    def _mask(self, weights, delays, rows):
        active = self.row_group_ids[rows, None] == self.tx_group_ids[None, :]
        return np.where(active, weights, 0).astype(np.float32), np.where(active, delays, 0).astype(np.int32)

    def draw_one(self, rng, row, tau_step):
        # Preserve the legacy G=1 RNG ordering (signs then delays per row).
        weights = rng.choice([-1, 1], self.n_tx).astype(np.float32)
        delays = (rng.integers(0, tau_step + 1, self.n_tx, dtype=np.int32)
                  if tau_step else np.zeros(self.n_tx, np.int32))
        w, d = self._mask(weights[None, :], delays[None, :], np.array([row]))
        return w[0], d[0]

    def draw_batch(self, rng, tau_step):
        # Preserve the second-order G=1 RNG ordering used by the previous batch backend.
        weights = rng.choice([-1, 1], size=(self.size, self.n_tx)).astype(np.float32)
        delays = (rng.integers(0, tau_step + 1, size=weights.shape, dtype=np.int32)
                  if tau_step else np.zeros(weights.shape, np.int32))
        return self._mask(weights, delays, np.arange(self.size))

    def validate(self, weights, delays, rows=None):
        rows = np.arange(self.size) if rows is None else np.asarray(rows, dtype=int)
        if weights.shape != (len(rows), self.n_tx) or delays.shape != weights.shape:
            raise ValueError("Encoding dimensions differ from the Tx group layout")
        active = self.row_group_ids[rows, None] == self.tx_group_ids[None, :]
        if (not np.isin(weights[active], [-1, 1]).all() or
                np.any(weights[~active] != 0) or np.any(delays[~active] != 0)):
            raise ValueError("An encoded row must contain exactly its own Tx group")

    def metadata(self, tx_ids):
        tx_ids = np.asarray(tx_ids)
        if tx_ids.shape != (self.n_tx,):
            raise ValueError("Physical Tx IDs differ from the encoding layout")
        padded = np.full((self.n_groups, max(map(len, self.groups))), -1, dtype=np.int64)
        for g, ids in enumerate(self.groups):
            padded[g, :len(ids)] = tx_ids[ids]
        return dict(encoding_n_groups=np.array(self.n_groups), encoding_k_per_group=np.array(self.K),
                    encoding_tx_group_ids=self.tx_group_ids.copy(),
                    encoding_row_group_ids=self.row_group_ids.copy(),
                    encoding_row_sample_ids=self.row_sample_ids.copy(), group_tx_element_ids=padded)
