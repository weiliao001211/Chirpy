from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from chirpy.geometry.image_grid_2D import ImageGrid2D
from chirpy.geometry.transducer_array_2D import TransducerArray2D
from chirpy.geometry.element_grid_mapper_2D import (
    ElementGridMapper2D,
    ElementGridSupport2D,
)


class GeometryConfigurator:
    """
    Helper that centralises TX/RX geometry management for operators.

    Responsibilities
    ----------------
    - Map continuous transducer positions onto the discrete ImageGrid2D.
    - Track the full set of TX / RX elements and the current active subsets.
    - Build element-level TX×RX acceptance masks (optionally using external masks).
    - Provide grid / linear indices and k-Wave-style masks that can be reused
      by both time-domain and frequency-domain operators.

    Notes
    -----
    Original snapped-grid behavior is preserved.

    Off-grid support is controlled here, not in WaveOperator:

        use_offgrid=False  -> snapped source/sensor masks
        use_offgrid=True   -> off-grid interpolation helpers

    Important:
    The original snapped methods are not changed:

        build_src_mask_full()
        build_src_mask_for_tx()
        build_rx_mask_full()
        build_rx_mask_for_tx()

    For dispatch based on use_offgrid, use:

        build_src_mask_full_current()
        build_rx_mask_full_current()
        build_rx_mask_for_tx_current()

    Source signal construction and receiver interpolation still need explicit
    off-grid helpers, because off-grid source.p has different row count from
    snapped source.p.
    """

    def __init__(
        self,
        grid: ImageGrid2D,
        tx_array: TransducerArray2D,
        *,
        use_offgrid: bool = False,
        offgrid_mode: str = "bilinear",
    ) -> None:
        self.grid = grid
        self.tx_array = tx_array

        # off-grid configuration
        self.use_offgrid: bool = bool(use_offgrid)
        self.offgrid_mode: str = str(offgrid_mode).lower()

        if self.offgrid_mode != "bilinear":
            raise ValueError("Only offgrid_mode='bilinear' is currently supported.")

        # element-level metadata
        self.n_elem: int = 0
        self.elem_x_idx: np.ndarray
        self.elem_y_idx: np.ndarray
        self.elem_lin_idx: np.ndarray

        # off-grid mapper metadata
        self.elem_grid_mapper: ElementGridMapper2D
        self.elem_support_lin: np.ndarray
        self.elem_support_w: np.ndarray

        # full roles (element indices)
        self.tx_all: np.ndarray
        self.rx_all: np.ndarray

        # active subsets (element indices)
        self.tx_keep: np.ndarray
        self.rx_keep: np.ndarray

        # TX×RX acceptance mask (TX along rows, RX along columns)
        self.elem_mask: np.ndarray

        # linear grid indices for active RX, snapped path
        self.rx_lin_idx: np.ndarray

        # off-grid active source/receiver support linear indices
        self.tx_grid_lin_idx_offgrid: np.ndarray
        self.rx_grid_lin_idx_offgrid: np.ndarray

        # configuration for acceptance
        self.elem_mask_external: Optional[np.ndarray] = None
        self.delta: int = 0

        # element index → role index lookup
        self._tx_all_lookup: np.ndarray
        self._rx_all_lookup: np.ndarray

        # initialise internal state
        self._init_element_indices()
        self._init_offgrid_mapper()
        self._init_base_roles()
        self.tx_keep = self.tx_all.copy()
        self.rx_keep = self.rx_all.copy()
        self._rebuild_acceptance_mask()

    # ------------------------------------------------------------------
    # off-grid mode control
    # ------------------------------------------------------------------
    def set_offgrid(
        self,
        enabled: bool = True,
        *,
        mode: Optional[str] = None,
    ) -> None:
        """
        Enable or disable off-grid geometry interpretation.

        Parameters
        ----------
        enabled:
            If True, WaveOperator should use off-grid geometry helpers.
            If False, WaveOperator should use snapped-grid helpers.

        mode:
            Optional interpolation mode. Currently only "bilinear" is supported.
        """
        if mode is not None:
            mode = str(mode).lower()
            if mode != "bilinear":
                raise ValueError("Only offgrid_mode='bilinear' is currently supported.")

            if mode != self.offgrid_mode:
                self.offgrid_mode = mode
                self._init_offgrid_mapper()
                self._rebuild_acceptance_mask()

        self.use_offgrid = bool(enabled)

    def is_offgrid(self) -> bool:
        """Return whether off-grid geometry mode is enabled."""
        return bool(self.use_offgrid)

    def get_geometry_mode(self) -> str:
        """Return current geometry mode name."""
        return "offgrid" if self.use_offgrid else "snapped"

    # ------------------------------------------------------------------
    # initialisation helpers
    # ------------------------------------------------------------------
    def _init_element_indices(self) -> None:
        """Compute snapped grid indices and flattened indices for every element position."""
        positions = np.asarray(self.tx_array.positions, dtype=float)
        if positions.ndim != 2 or positions.shape[0] != 2:
            raise ValueError("transducer positions must have shape (2, N)")

        self.n_elem = positions.shape[1]
        x_idx = np.empty(self.n_elem, dtype=np.int64)
        y_idx = np.empty(self.n_elem, dtype=np.int64)

        for i, (x, y) in enumerate(positions.T):
            ix, iy = self.grid.coord2index(float(x), float(y))
            x_idx[i] = ix
            y_idx[i] = iy

        lin_idx = np.ravel_multi_index(
            (y_idx, x_idx), (self.grid.ny, self.grid.nx), order="F"
        ).astype(np.int64)

        self.elem_x_idx = x_idx
        self.elem_y_idx = y_idx
        self.elem_lin_idx = lin_idx

    def _init_offgrid_mapper(self) -> None:
        """
        Build off-grid interpolation mapper.

        This does not change snapped behavior. It only stores interpolation
        support information for later use by WaveOperator.
        """
        self.elem_grid_mapper = ElementGridMapper2D(
            grid=self.grid,
            positions=self.tx_array.positions,
            mode=self.offgrid_mode,
            normalize_weights=True,
            drop_zero_weight=True,
            boundary="error",
        )

        self.elem_support_lin, self.elem_support_w = (
            self.elem_grid_mapper.support_arrays()
        )

    def _init_base_roles(self) -> None:
        """Identify which element indices are TX/RX and build lookup tables."""
        tx_all = np.nonzero(self.tx_array.is_tx)[0].astype(np.int64)
        rx_all = np.nonzero(self.tx_array.is_rx)[0].astype(np.int64)

        if tx_all.size == 0:
            raise ValueError("transducer array does not define any transmitters")
        if rx_all.size == 0:
            raise ValueError("transducer array does not define any receivers")

        self.tx_all = tx_all
        self.rx_all = rx_all

        # element index → role index lookup
        self._tx_all_lookup = np.full(self.n_elem, -1, dtype=np.int64)
        self._tx_all_lookup[tx_all] = np.arange(tx_all.size, dtype=np.int64)

        self._rx_all_lookup = np.full(self.n_elem, -1, dtype=np.int64)
        self._rx_all_lookup[rx_all] = np.arange(rx_all.size, dtype=np.int64)

    # ------------------------------------------------------------------
    # acceptance mask (TX×RX)
    # ------------------------------------------------------------------
    def _rebuild_acceptance_mask(self) -> None:
        """Recompute TX×RX acceptance matrix after selection or configuration changes."""
        if self.tx_keep.size == 0:
            raise ValueError("at least one transmitter must remain active")
        if self.rx_keep.size == 0:
            raise ValueError("at least one receiver must remain active")

        # linear indices for active receivers, snapped path
        self.rx_lin_idx = self.elem_lin_idx[self.rx_keep]

        # off-grid active TX/RX support indices
        self.tx_grid_lin_idx_offgrid = self.elem_grid_mapper.build_union_lin(
            self.tx_keep
        )
        self.rx_grid_lin_idx_offgrid = self.elem_grid_mapper.build_union_lin(
            self.rx_keep
        )

        # external mask path
        if self.elem_mask_external is not None:
            mask_full = np.asarray(self.elem_mask_external, dtype=bool)
            if mask_full.ndim != 2:
                raise ValueError("external elem_mask must be 2-D")
            if mask_full.shape != (self.tx_all.size, self.rx_all.size):
                raise ValueError(
                    "external elem_mask must match (n_tx_all, n_rx_all) dimensions"
                )

            tx_idx = self._tx_all_lookup[self.tx_keep]
            rx_idx = self._rx_all_lookup[self.rx_keep]
            if np.any(tx_idx < 0) or np.any(rx_idx < 0):
                raise ValueError("indices provided to select_tx/select_rx are invalid")

            self.elem_mask = mask_full[np.ix_(tx_idx, rx_idx)]
            return

        # default circular-distance-based mask
        n_tx = self.tx_keep.size
        n_rx = self.rx_keep.size
        mask = np.ones((n_tx, n_rx), dtype=bool)

        if self.delta >= 0:
            total = self.n_elem
            for row, tx_elem in enumerate(self.tx_keep):
                for col, rx_elem in enumerate(self.rx_keep):
                    forward = (rx_elem - tx_elem) % total
                    backward = (tx_elem - rx_elem) % total
                    dist = int(min(forward, backward))
                    if dist <= self.delta:
                        mask[row, col] = False

        self.elem_mask = mask

    # ------------------------------------------------------------------
    # selection APIs
    # ------------------------------------------------------------------
    def select_tx(
        self,
        *,
        step: Optional[int] = None,
        indices: Optional[Sequence[int]] = None,
    ) -> None:
        """
        Activate a subset of transmitters by stride or explicit indices.

        Parameters
        ----------
        step : int, optional
            Keep every ``step``-th TX in element order (``1`` → no change).
        indices : sequence of int, optional
            Explicit element indices to keep. Must refer to TX-capable elements.
        """
        if indices is not None:
            arr = np.asarray(indices, dtype=np.int64).ravel()
            if arr.size == 0:
                raise ValueError("indices must contain at least one transmitter")
            if np.any(arr < 0) or np.any(arr >= self.n_elem):
                raise ValueError("transmitter indices out of range")
            if not np.all(np.isin(arr, self.tx_all)):
                raise ValueError("indices must refer to active transmitters")
            self.tx_keep = arr.astype(np.int64, copy=True)
        elif step is not None:
            step = int(step)
            if step <= 0:
                raise ValueError("step must be a positive integer")
            self.tx_keep = self.tx_all[::step]
        else:
            self.tx_keep = self.tx_all.copy()

        if self.tx_keep.size == 0:
            raise ValueError("no transmitters selected after apply step/indices")

        self._rebuild_acceptance_mask()

    def select_rx(
        self,
        *,
        step: Optional[int] = None,
        indices: Optional[Sequence[int]] = None,
    ) -> None:
        """
        Activate a subset of receivers by stride or explicit indices.

        Parameters
        ----------
        step : int, optional
            Keep every ``step``-th RX in element order (``1`` → no change).
        indices : sequence of int, optional
            Explicit element indices to keep. Must refer to RX-capable elements.
        """
        if indices is not None:
            arr = np.asarray(indices, dtype=np.int64).ravel()
            if arr.size == 0:
                raise ValueError("indices must contain at least one receiver")
            if np.any(arr < 0) or np.any(arr >= self.n_elem):
                raise ValueError("receiver indices out of range")
            if not np.all(np.isin(arr, self.rx_all)):
                raise ValueError("indices must refer to active receivers")
            self.rx_keep = arr.astype(np.int64, copy=True)
        elif step is not None:
            step = int(step)
            if step <= 0:
                raise ValueError("step must be a positive integer")
            self.rx_keep = self.rx_all[::step]
        else:
            self.rx_keep = self.rx_all.copy()

        if self.rx_keep.size == 0:
            raise ValueError("no receivers selected after applying step/indices")

        self._rebuild_acceptance_mask()

    def configure_acceptance(
        self,
        *,
        delta: int = 0,
        elem_mask_external: Optional[np.ndarray] = None,
    ) -> None:
        """
        Configure TX×RX acceptance.

        Parameters
        ----------
        delta : int
            Circular index radius. If >=0, receivers with circular distance
            <= delta from each TX are masked out (False).
        elem_mask_external : array_like, optional
            Full (n_tx_all, n_rx_all) boolean mask in element index space.
            If provided, overrides delta-based construction.
        """
        self.delta = int(delta)
        self.elem_mask_external = elem_mask_external
        self._rebuild_acceptance_mask()

    # ------------------------------------------------------------------
    # getters
    # ------------------------------------------------------------------
    def get_tx_elem_indices(self) -> np.ndarray:
        """Element indices for currently active transmitters."""
        return self.tx_keep

    def get_rx_elem_indices(self) -> np.ndarray:
        """Element indices for currently active receivers."""
        return self.rx_keep

    def get_tx_grid_indices(self) -> Tuple[np.ndarray, np.ndarray]:
        """Snapped grid (x_idx, y_idx) tuples for active transmitters."""
        x = self.elem_x_idx[self.tx_keep]
        y = self.elem_y_idx[self.tx_keep]
        return x, y

    def get_rx_grid_indices(self) -> Tuple[np.ndarray, np.ndarray]:
        """Snapped grid (x_idx, y_idx) tuples for active receivers."""
        x = self.elem_x_idx[self.rx_keep]
        y = self.elem_y_idx[self.rx_keep]
        return x, y

    def get_rx_lin_idx(self) -> np.ndarray:
        """Flat snapped grid indices (Fortran order) for active receivers."""
        return self.rx_lin_idx

    def get_elem_mask(self) -> np.ndarray:
        """TX×RX boolean acceptance mask (TX rows, RX columns)."""
        return self.elem_mask

    def get_tx_role_indices(self) -> np.ndarray:
        """Return Tx role indices (0..n_tx_all-1) for the currently kept Tx elements."""
        return self._tx_all_lookup[self.tx_keep]

    def get_rx_role_indices(self) -> np.ndarray:
        """Return Rx role indices (0..n_rx_all-1) for the currently kept Rx elements."""
        return self._rx_all_lookup[self.rx_keep]

    # ------------------------------------------------------------------
    # off-grid mapper getters
    # ------------------------------------------------------------------
    def get_element_grid_mapper(self) -> ElementGridMapper2D:
        """Return the off-grid element-grid mapper."""
        return self.elem_grid_mapper

    def get_elem_support(
        self,
        elem_index: int,
    ) -> ElementGridSupport2D:
        """Return interpolation support for one element."""
        return self.elem_grid_mapper.get_support(elem_index)

    def get_tx_supports(
        self,
        *,
        active_only: bool = True,
    ) -> list[ElementGridSupport2D]:
        """Return off-grid supports for transmitters."""
        indices = self.tx_keep if active_only else self.tx_all
        return self.elem_grid_mapper.get_supports(indices)

    def get_rx_supports(
        self,
        *,
        active_only: bool = True,
    ) -> list[ElementGridSupport2D]:
        """Return off-grid supports for receivers."""
        indices = self.rx_keep if active_only else self.rx_all
        return self.elem_grid_mapper.get_supports(indices)

    def get_tx_support_arrays(
        self,
        *,
        active_only: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return padded off-grid support arrays for transmitters."""
        indices = self.tx_keep if active_only else self.tx_all
        return self.elem_grid_mapper.support_arrays(indices)

    def get_rx_support_arrays(
        self,
        *,
        active_only: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return padded off-grid support arrays for receivers."""
        indices = self.rx_keep if active_only else self.rx_all
        return self.elem_grid_mapper.support_arrays(indices)

    def get_tx_grid_lin_idx_offgrid(self) -> np.ndarray:
        """
        Return union grid support linear indices for active transmitters.

        These are internal grid-source nodes for off-grid TX interpolation.
        """
        return self.tx_grid_lin_idx_offgrid

    def get_rx_grid_lin_idx_offgrid(self) -> np.ndarray:
        """
        Return union grid support linear indices for active receivers.

        These are internal grid-sensor nodes for off-grid RX interpolation.
        """
        return self.rx_grid_lin_idx_offgrid

    # ------------------------------------------------------------------
    # snapped grid masks, original behavior
    # ------------------------------------------------------------------
    def build_src_mask_full(self) -> np.ndarray:
        """
        Build a 2-D boolean grid mask with all active transmitters.

        Original snapped-grid behavior.
        """
        mask = np.zeros((self.grid.ny, self.grid.nx), dtype=bool)
        y_idx = self.elem_y_idx[self.tx_keep]
        x_idx = self.elem_x_idx[self.tx_keep]
        mask[y_idx, x_idx] = True
        return mask

    def build_src_mask_for_tx(self, tx_idx: int) -> np.ndarray:
        """
        Build a 2-D boolean grid mask for a single active transmitter.

        Original snapped-grid behavior.
        """
        if not (0 <= tx_idx < self.tx_keep.size):
            raise IndexError("tx_idx out of range")
        mask = np.zeros((self.grid.ny, self.grid.nx), dtype=bool)
        elem = self.tx_keep[tx_idx]
        mask[self.elem_y_idx[elem], self.elem_x_idx[elem]] = True
        return mask

    def build_rx_mask_full(self) -> np.ndarray:
        """
        Build a 2-D boolean grid mask with all active receivers.

        Original snapped-grid behavior.
        """
        mask = np.zeros((self.grid.ny, self.grid.nx), dtype=bool)
        y_idx = self.elem_y_idx[self.rx_keep]
        x_idx = self.elem_x_idx[self.rx_keep]
        mask[y_idx, x_idx] = True
        return mask

    def build_rx_mask_for_tx(self, tx_idx: int) -> np.ndarray:
        """
        Build a 2-D boolean grid mask for receivers accepted for a given TX
        according to the current elem_mask.

        Original snapped-grid behavior.
        """
        if not (0 <= tx_idx < self.tx_keep.size):
            raise IndexError("tx_idx out of range")

        mask = np.zeros((self.grid.ny, self.grid.nx), dtype=bool)
        allow = self.elem_mask[tx_idx]
        rx_subset = self.rx_keep[allow]
        if rx_subset.size:
            y_idx = self.elem_y_idx[rx_subset]
            x_idx = self.elem_x_idx[rx_subset]
            mask[y_idx, x_idx] = True
        return mask

    # ------------------------------------------------------------------
    # current-mode masks, dispatch only for masks
    # ------------------------------------------------------------------
    def build_src_mask_full_current(self) -> np.ndarray:
        """
        Build full TX mask using current geometry mode.

        Warning
        -------
        Off-grid source.p must be built using build_offgrid_source_* helpers.
        Do not combine this off-grid mask with old snapped source.p logic.
        """
        if self.use_offgrid:
            return self.build_src_mask_full_offgrid()
        return self.build_src_mask_full()

    def build_src_mask_for_tx_current(self, tx_idx: int) -> np.ndarray:
        """
        Build single-TX source mask using current geometry mode.

        Warning
        -------
        Off-grid source.p must be built using build_offgrid_source_for_tx().
        """
        if self.use_offgrid:
            return self.build_src_mask_for_tx_offgrid(tx_idx)
        return self.build_src_mask_for_tx(tx_idx)

    def build_rx_mask_full_current(self) -> np.ndarray:
        """Build full RX mask using current geometry mode."""
        if self.use_offgrid:
            return self.build_rx_mask_full_offgrid()
        return self.build_rx_mask_full()

    def build_rx_mask_for_tx_current(self, tx_idx: int) -> np.ndarray:
        """Build TX-specific RX mask using current geometry mode."""
        if self.use_offgrid:
            return self.build_rx_mask_for_tx_offgrid(tx_idx)
        return self.build_rx_mask_for_tx(tx_idx)

    # ------------------------------------------------------------------
    # off-grid grid masks
    # ------------------------------------------------------------------
    def build_src_mask_full_offgrid(self) -> np.ndarray:
        """
        Build a 2-D boolean grid mask with the union support of all active TX.

        Off-grid interpolation path.
        """
        return self.elem_grid_mapper.build_union_mask(self.tx_keep)

    def build_src_mask_for_tx_offgrid(self, tx_idx: int) -> np.ndarray:
        """
        Build a 2-D boolean grid mask with the support of one active TX.

        Off-grid interpolation path.
        """
        if not (0 <= tx_idx < self.tx_keep.size):
            raise IndexError("tx_idx out of range")
        elem = self.tx_keep[tx_idx]
        return self.elem_grid_mapper.build_union_mask([elem])

    def build_rx_mask_full_offgrid(self) -> np.ndarray:
        """
        Build a 2-D boolean grid mask with the union support of all active RX.

        Off-grid interpolation path.
        """
        return self.elem_grid_mapper.build_union_mask(self.rx_keep)

    def build_rx_mask_for_tx_offgrid(self, tx_idx: int) -> np.ndarray:
        """
        Build a 2-D boolean grid mask with the union support of accepted RX
        for a given TX.

        Off-grid interpolation path.
        """
        if not (0 <= tx_idx < self.tx_keep.size):
            raise IndexError("tx_idx out of range")

        allow = self.elem_mask[tx_idx]
        rx_subset = self.rx_keep[allow]
        if rx_subset.size == 0:
            return np.zeros((self.grid.ny, self.grid.nx), dtype=bool)

        return self.elem_grid_mapper.build_union_mask(rx_subset)

    # ------------------------------------------------------------------
    # off-grid source/sensor conversion helpers
    # ------------------------------------------------------------------
    def build_offgrid_source_for_tx(
        self,
        tx_idx: int,
        signal_t: np.ndarray,
        *,
        dtype=np.float32,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Build off-grid grid source for one active transmitter.

        Parameters
        ----------
        tx_idx:
            Active transmitter index, not global element index.

        signal_t:
            Time signal for this transmitter, shape (nt,).

        Returns
        -------
        mask:
            Boolean source mask, shape (ny, nx).

        source_p:
            Grid source signal matrix, shape (n_grid_source_nodes, nt).

        source_lin:
            k-Wave/Fortran linear indices corresponding to rows of source_p.
        """
        if not (0 <= tx_idx < self.tx_keep.size):
            raise IndexError("tx_idx out of range")

        elem = self.tx_keep[tx_idx]
        signal_t = np.asarray(signal_t, dtype=dtype).ravel()[None, :]

        return self.elem_grid_mapper.build_grid_source_mask_and_p(
            [elem],
            signal_t,
            dtype=dtype,
        )

    def build_offgrid_source_for_tx_elements(
        self,
        tx_elems: Sequence[int],
        elem_signals: np.ndarray,
        *,
        dtype=np.float32,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Build off-grid grid source for explicit transmitter element indices.

        This is useful for source encoding, where many TX element signals are
        summed into one distributed grid source.
        """
        tx_elems_arr = np.asarray(tx_elems, dtype=np.int64).ravel()
        return self.elem_grid_mapper.build_grid_source_mask_and_p(
            tx_elems_arr,
            elem_signals,
            dtype=dtype,
        )

    def grid_data_to_active_rx_element_data(
        self,
        grid_data: np.ndarray,
        grid_lin: np.ndarray,
        *,
        tx_idx: Optional[int] = None,
        dtype=np.float64,
    ) -> np.ndarray:
        """
        Convert grid receiver traces to active receiver element traces.

        Parameters
        ----------
        grid_data:
            Grid receiver traces, shape (n_grid_rx_nodes, nt).

        grid_lin:
            Linear indices corresponding to rows of grid_data.

        tx_idx:
            If provided, applies the acceptance mask for this active TX and
            returns only accepted receivers for that TX. If None, uses all
            active receivers.

        Returns
        -------
        elem_data:
            Element receiver traces.
        """
        if tx_idx is None:
            rx_subset = self.rx_keep
        else:
            if not (0 <= tx_idx < self.tx_keep.size):
                raise IndexError("tx_idx out of range")
            allow = self.elem_mask[tx_idx]
            rx_subset = self.rx_keep[allow]

        return self.elem_grid_mapper.grid_data_to_element_data(
            rx_subset,
            grid_data,
            grid_lin,
            dtype=dtype,
        )

    def active_rx_element_residual_to_grid_residual(
        self,
        elem_residual: np.ndarray,
        grid_lin: np.ndarray,
        *,
        tx_idx: Optional[int] = None,
        dtype=np.float64,
    ) -> np.ndarray:
        """
        Convert element receiver residuals to grid residuals using M_rx^T.

        Parameters
        ----------
        elem_residual:
            Receiver residual in element space.

        grid_lin:
            Target grid receiver support linear indices.

        tx_idx:
            If provided, applies the acceptance mask for this active TX.
            If None, uses all active receivers.

        Returns
        -------
        grid_residual:
            Grid residual traces, shape (n_grid_rx_nodes, nt).
        """
        if tx_idx is None:
            rx_subset = self.rx_keep
        else:
            if not (0 <= tx_idx < self.tx_keep.size):
                raise IndexError("tx_idx out of range")
            allow = self.elem_mask[tx_idx]
            rx_subset = self.rx_keep[allow]

        return self.elem_grid_mapper.element_residual_to_grid_residual(
            rx_subset,
            elem_residual,
            grid_lin,
            dtype=dtype,
        )

    def check_offgrid_rx_adjoint_consistency(
        self,
        *,
        tx_idx: Optional[int] = None,
        nt: int = 128,
        seed: int = 0,
    ) -> dict[str, float]:
        """
        Check <M p, r> = <p, M^T r> for active receivers.

        If tx_idx is provided, checks accepted receivers for that TX.
        """
        if tx_idx is None:
            rx_subset = self.rx_keep
        else:
            if not (0 <= tx_idx < self.tx_keep.size):
                raise IndexError("tx_idx out of range")
            allow = self.elem_mask[tx_idx]
            rx_subset = self.rx_keep[allow]

        return self.elem_grid_mapper.check_adjoint_consistency(
            rx_subset,
            nt=nt,
            seed=seed,
        )
