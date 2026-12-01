import numpy as np
from typing import List, Sequence, Optional, Tuple

from chirpy.geometry.base import Geometry
from chirpy.geometry.transducer import Transducer
from chirpy.geometry.image_grid_2D import ImageGrid2D
from chirpy.geometry.element_grid_mapper_2D import ElementGridMapper2D


class TransducerArray2D(Geometry):
    """
    Array of transducer elements, each of which may be TX, RX, or both.

    Construction options (mutually exclusive):
      - transducers : list[Transducer]
      - positions, is_tx, is_rx arrays

    Parameters
    ----------
    transducers : list of Transducer, optional
        Pre-built Transducer objects.
    positions : array_like, shape (2, N), optional
        Stack of (x, y) coordinates for each element.
    is_tx : sequence of bool, shape (N,), optional
        Flags indicating transmitter role (element-level boolean vector).
    is_rx : sequence of bool, shape (N,), optional
        Flags indicating receiver role (element-level boolean vector).

    Notes
    -----
    For multigrid/off-grid inversion, `positions` should remain physical
    element coordinates. Do not call attach_to_grid() unless you explicitly
    want snapped-grid geometry.

    The old snapped-mask methods are preserved:

        get_tx_mask()
        get_rx_mask()
        get_rx_mask_for_tx()
        attach_to_grid()

    New off-grid helper methods are added:

        build_element_grid_mapper()
        get_tx_mask_offgrid()
        get_rx_mask_offgrid()
        get_rx_mask_for_tx_offgrid()
        get_tx_support_arrays()
        get_rx_support_arrays()
    """

    def __init__(
        self,
        *,
        transducers: Optional[List[Transducer]] = None,
        positions: Optional[np.ndarray] = None,
        is_tx: Optional[Sequence[bool]] = None,
        is_rx: Optional[Sequence[bool]] = None,
    ):
        if transducers is not None:
            # Build from Transducer instances
            pts = np.stack([t.position for t in transducers], axis=1)
            tx_flags = [t.is_tx for t in transducers]
            rx_flags = [t.is_rx for t in transducers]
            self._transducer_objs: Optional[List[Transducer]] = list(transducers)
        else:
            if positions is None or is_tx is None or is_rx is None:
                raise ValueError(
                    "Either transducers or (positions,is_tx,is_rx) must be provided"
                )
            pts = np.asarray(positions, float)
            if pts.ndim != 2 or pts.shape[0] != 2:
                raise ValueError("positions must be shape (2, N)")
            tx_flags = np.asarray(is_tx, bool).ravel()
            rx_flags = np.asarray(is_rx, bool).ravel()
            if tx_flags.size != pts.shape[1] or rx_flags.size != pts.shape[1]:
                raise ValueError("is_tx/is_rx must have length N")
            self._transducer_objs = None  # constructed from arrays — create on demand

        # Store physical coordinates.
        #
        # Important:
        # These positions are intentionally not forced onto grid nodes.
        # Snapped-grid behavior is still available through attach_to_grid().
        self.positions = pts.astype(float, copy=True)  # shape (2, N)
        self.is_tx = np.asarray(tx_flags, bool)
        self.is_rx = np.asarray(rx_flags, bool)

        # Dynamic receive flags (element-level boolean vector, can be gated at runtime)
        self.rx_flags = self.is_rx.copy()

        # Base class: N elements
        super().__init__(shape=(pts.shape[1],), extent=None)

    # ------------------------------------------------------------------
    # Basic properties
    # ------------------------------------------------------------------
    @property
    def n_elements(self) -> int:
        """Total number of elements in the array."""
        return self.positions.shape[1]

    @property
    def n_tx(self) -> int:
        """Number of nominal transmitters."""
        return int(self.is_tx.sum())

    @property
    def n_rx(self) -> int:
        """Number of active receivers based on rx_flags."""
        return int(self.rx_flags.sum())

    @property
    def tx_positions(self) -> np.ndarray:
        """(2, n_tx) array of transmitter physical coordinates."""
        return self.positions[:, self.is_tx]

    @property
    def rx_positions(self) -> np.ndarray:
        """(2, n_rx) array of active receiver physical coordinates."""
        return self.positions[:, self.rx_flags]

    @property
    def nominal_rx_positions(self) -> np.ndarray:
        """(2, n_rx_nominal) array of nominal receiver physical coordinates."""
        return self.positions[:, self.is_rx]

    @property
    def physical_positions(self) -> np.ndarray:
        """
        Copy of all physical element coordinates.

        This is useful to make it explicit that positions are not necessarily
        snapped to the current simulation grid.
        """
        return self.positions.copy()

    @property
    def transducers(self) -> List[Transducer]:
        """
        Return a list of Transducer objects reflecting the current state.
        If constructed from arrays, these are created on demand.
        """
        if self._transducer_objs is None:
            self._transducer_objs = self.get_transducers(assign_ids=True)
        return self._transducer_objs

    def copy(self) -> "TransducerArray2D":
        """
        Return a copy preserving physical positions and TX/RX flags.

        The dynamic rx_flags are also preserved.
        """
        out = TransducerArray2D(
            positions=self.positions.copy(),
            is_tx=self.is_tx.copy(),
            is_rx=self.is_rx.copy(),
        )
        out.rx_flags = self.rx_flags.copy()
        return out

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(elements={self.n_elements}, "
            f"Tx={self.n_tx}, Rx={self.n_rx})"
        )

    # ------------------------------------------------------------------
    # Receiver flags
    # ------------------------------------------------------------------
    def set_rx_flags(self, flags: Sequence[bool]) -> None:
        """
        Update which elements are actively used as receivers.

        Only elements with is_rx=True can be turned on.
        """
        f = np.asarray(flags, bool).ravel()
        if f.size != self.n_elements:
            raise ValueError("flags length must equal number of elements")
        self.rx_flags = f & self.is_rx

    def _get_rx_flags(self) -> np.ndarray:
        """Return a copy of the current element-level active receiver flags."""
        return self.rx_flags.copy()

    def _get_rx_flags_for_tx(self, tx_idx: int, drop_self_rx: bool) -> np.ndarray:
        """
        Element-level boolean vector of receivers when element tx_idx fires.

        Parameters
        ----------
        tx_idx : int
            Element index of transmitting element.
        drop_self_rx : bool
            If True and that element is a receiver, its flag is set False.
        """
        if not (0 <= int(tx_idx) < self.n_elements):
            raise IndexError("tx_idx out of range")

        flags = self.rx_flags.copy()
        if drop_self_rx and self.is_rx[int(tx_idx)]:
            flags[int(tx_idx)] = False
        return flags

    # ------------------------------------------------------------------
    # Geometry diagnostics
    # ------------------------------------------------------------------
    def geometric_tofs(self, c0: float) -> np.ndarray:
        """
        Compute time-of-flight matrix between every TX and nominal RX pair.

        Returns
        -------
        tofs : ndarray, shape (n_rx_nominal, n_tx)
            tofs[i,j] = ||rx_i - tx_j|| / c0
        """
        tx = self.tx_positions
        rx = self.positions[:, self.is_rx]  # full-ring nominal receivers
        dx = rx[0, :, None] - tx[0, None, :]
        dy = rx[1, :, None] - tx[1, None, :]
        dist = np.sqrt(dx * dx + dy * dy)
        return dist / float(c0)

    def snap_offsets(self, img_grid: ImageGrid2D) -> np.ndarray:
        """
        Compute physical offsets from each element position to its snapped grid node.

        Returns
        -------
        offsets : ndarray, shape (2, n_elements)
            snapped_position - physical_position.
        """
        if not hasattr(img_grid, "index2coord"):
            raise NotImplementedError(
                "ImageGrid2D.index2coord(ix, iy) is required for snap_offsets."
            )

        offsets = np.zeros_like(self.positions, dtype=float)

        for i, (x, y) in enumerate(self.positions.T):
            ix, iy = img_grid.coord2index(float(x), float(y))
            if not (0 <= ix < img_grid.nx and 0 <= iy < img_grid.ny):
                raise ValueError("Element outside grid")
            xg, yg = img_grid.index2coord(ix, iy)
            offsets[:, i] = [float(xg) - float(x), float(yg) - float(y)]

        return offsets

    def max_snap_offset(self, img_grid: ImageGrid2D) -> float:
        """
        Maximum Euclidean snap offset on a target grid.
        """
        off = self.snap_offsets(img_grid)
        return float(np.max(np.sqrt(np.sum(off * off, axis=0))))

    # ------------------------------------------------------------------
    # Original snapped-grid masks
    # ------------------------------------------------------------------
    def get_rx_mask(self, img_grid: ImageGrid2D) -> np.ndarray:
        """
        Return a snapped binary mask for nominal receiver positions.

        Original behavior: each receiver is mapped to one nearest grid node.
        """
        mask = np.zeros((img_grid.ny, img_grid.nx), dtype=bool)  # (y, x)
        for (x, y), use in zip(self.positions.T, self.is_rx):
            if not use:
                continue
            ix, iy = img_grid.coord2index(float(x), float(y))
            if not (0 <= ix < img_grid.nx and 0 <= iy < img_grid.ny):
                raise ValueError("Receiver outside grid")
            mask[iy, ix] = True
        return mask

    def get_rx_mask_for_tx(
        self, img_grid: ImageGrid2D, tx_idx: int, drop: bool
    ) -> np.ndarray:
        """
        Return a snapped binary receiver mask for a given transmitter.

        Original behavior: each receiver is mapped to one nearest grid node.
        """
        mask = np.zeros((img_grid.ny, img_grid.nx), dtype=bool)  # (y, x)
        rx_flags = self._get_rx_flags_for_tx(tx_idx, drop)
        for (x, y), use in zip(self.positions.T, rx_flags):
            if not use:
                continue
            ix, iy = img_grid.coord2index(float(x), float(y))
            if not (0 <= ix < img_grid.nx and 0 <= iy < img_grid.ny):
                raise ValueError("Receiver outside grid")
            mask[iy, ix] = True
        return mask

    def get_tx_mask(self, img_grid: ImageGrid2D) -> np.ndarray:
        """
        Return a snapped binary mask for transmitter positions.

        Original behavior: each transmitter is mapped to one nearest grid node.
        """
        mask = np.zeros((img_grid.ny, img_grid.nx), dtype=bool)  # (y, x)
        for (x, y), use in zip(self.positions.T, self.is_tx):
            if not use:
                continue
            ix, iy = img_grid.coord2index(float(x), float(y))
            if not (0 <= ix < img_grid.nx and 0 <= iy < img_grid.ny):
                raise ValueError("Transmitter outside grid")
            mask[iy, ix] = True
        return mask

    # ------------------------------------------------------------------
    # Off-grid mapper helpers
    # ------------------------------------------------------------------
    def build_element_grid_mapper(
        self,
        img_grid: ImageGrid2D,
        *,
        mode: str = "bilinear",
        normalize_weights: bool = True,
        drop_zero_weight: bool = True,
        boundary: str = "error",
    ) -> ElementGridMapper2D:
        """
        Build an ElementGridMapper2D for this transducer array on img_grid.

        This does not modify self.positions.
        """
        return ElementGridMapper2D(
            grid=img_grid,
            positions=self.positions,
            mode=mode,
            normalize_weights=normalize_weights,
            drop_zero_weight=drop_zero_weight,
            boundary=boundary,
        )

    def get_tx_mask_offgrid(
        self,
        img_grid: ImageGrid2D,
        *,
        mode: str = "bilinear",
    ) -> np.ndarray:
        """
        Return a grid mask containing the interpolation support of all TX elements.

        Unlike get_tx_mask(), this does not snap each TX to a single node.
        """
        mapper = self.build_element_grid_mapper(img_grid, mode=mode)
        tx_elems = np.nonzero(self.is_tx)[0].astype(np.int64)
        return mapper.build_union_mask(tx_elems)

    def get_rx_mask_offgrid(
        self,
        img_grid: ImageGrid2D,
        *,
        active_only: bool = False,
        mode: str = "bilinear",
    ) -> np.ndarray:
        """
        Return a grid mask containing interpolation support of receiver elements.

        Parameters
        ----------
        active_only:
            If True, use rx_flags. If False, use nominal is_rx.
        """
        mapper = self.build_element_grid_mapper(img_grid, mode=mode)
        if active_only:
            rx_elems = np.nonzero(self.rx_flags)[0].astype(np.int64)
        else:
            rx_elems = np.nonzero(self.is_rx)[0].astype(np.int64)
        return mapper.build_union_mask(rx_elems)

    def get_rx_mask_for_tx_offgrid(
        self,
        img_grid: ImageGrid2D,
        tx_idx: int,
        drop: bool,
        *,
        mode: str = "bilinear",
    ) -> np.ndarray:
        """
        Return off-grid receiver support mask for a given transmitter.

        Uses the same receiver gating semantics as get_rx_mask_for_tx().
        """
        mapper = self.build_element_grid_mapper(img_grid, mode=mode)
        rx_flags = self._get_rx_flags_for_tx(tx_idx, drop)
        rx_elems = np.nonzero(rx_flags)[0].astype(np.int64)
        return mapper.build_union_mask(rx_elems)

    def get_tx_support_arrays(
        self,
        img_grid: ImageGrid2D,
        *,
        mode: str = "bilinear",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return padded TX support arrays on the target grid.

        Returns
        -------
        lin, weight:
            Arrays from ElementGridMapper2D.support_arrays().
        """
        mapper = self.build_element_grid_mapper(img_grid, mode=mode)
        tx_elems = np.nonzero(self.is_tx)[0].astype(np.int64)
        return mapper.support_arrays(tx_elems)

    def get_rx_support_arrays(
        self,
        img_grid: ImageGrid2D,
        *,
        active_only: bool = False,
        mode: str = "bilinear",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return padded RX support arrays on the target grid.

        Parameters
        ----------
        active_only:
            If True, use rx_flags. If False, use nominal is_rx.
        """
        mapper = self.build_element_grid_mapper(img_grid, mode=mode)
        if active_only:
            rx_elems = np.nonzero(self.rx_flags)[0].astype(np.int64)
        else:
            rx_elems = np.nonzero(self.is_rx)[0].astype(np.int64)
        return mapper.support_arrays(rx_elems)

    # ------------------------------------------------------------------
    # Mutation helpers
    # ------------------------------------------------------------------
    def append(self, transducer: Transducer) -> None:
        """
        Append a single Transducer to the current array.
        """
        if not isinstance(transducer, Transducer):
            raise TypeError("append_transducer expects a Transducer object")

        # Append position and flags
        new_pos = np.column_stack([self.positions, transducer.position])
        new_is_tx = np.r_[self.is_tx, transducer.is_tx]
        new_is_rx = np.r_[self.is_rx, transducer.is_rx]
        new_rx_flags = np.r_[self.rx_flags, transducer.is_rx]

        self.positions = new_pos.astype(float, copy=False)
        self.is_tx = new_is_tx.astype(bool, copy=False)
        self.is_rx = new_is_rx.astype(bool, copy=False)
        self.rx_flags = new_rx_flags.astype(bool, copy=False)

        # If we were in object mode, append to list; else keep None so it's regenerated on demand
        if self._transducer_objs is not None:
            self._transducer_objs.append(transducer)

        # Update base class shape
        self.shape = (self.positions.shape[1],)

    def edit(
        self,
        *,
        index: Optional[int] = None,
        id: Optional[object] = None,
        position: Optional[Sequence[float]] = None,
        is_tx: Optional[bool] = None,
        is_rx: Optional[bool] = None,
        new_id: Optional[object] = None,
    ) -> None:
        """
        Edit a transducer's attributes in-place.

        You can locate the target by either its index or its id.
        If both are given, index takes precedence.
        """
        # Find target index
        if index is not None:
            if not (0 <= index < self.n_elements):
                raise IndexError("index out of range")
            idx = int(index)
        elif id is not None:
            trans_list = self.transducers
            matches = [i for i, t in enumerate(trans_list) if t.id == id]
            if not matches:
                raise ValueError(f"No transducer found with id={id!r}")
            idx = int(matches[0])
        else:
            raise ValueError("Either index or id must be provided")

        pos_arr = None

        # Update positions and flags in array representation
        if position is not None:
            pos_arr = np.asarray(position, float).ravel()
            if pos_arr.size != 2:
                raise ValueError("position must be length-2")
            self.positions[:, idx] = pos_arr

        if is_tx is not None:
            self.is_tx[idx] = bool(is_tx)

        if is_rx is not None:
            self.is_rx[idx] = bool(is_rx)
            self.rx_flags[idx] = bool(is_rx)

        if new_id is not None and self._transducer_objs is not None:
            self._transducer_objs[idx].id = new_id

        # If we have an object list, update it too
        if self._transducer_objs is not None:
            t = self._transducer_objs[idx]
            if position is not None:
                t.position = pos_arr
            if is_tx is not None:
                t.is_tx = bool(is_tx)
            if is_rx is not None:
                t.is_rx = bool(is_rx)
            if new_id is not None:
                t.id = new_id

    # ------------------------------------------------------------------
    # Class constructors
    # ------------------------------------------------------------------
    @classmethod
    def from_ring_array_2D(
        cls,
        grid: ImageGrid2D,
        r: Optional[float] = None,
        n: int = 256,
        *,
        start_angle: float = 0.0,
        snap_to_grid: bool = False,
    ) -> "TransducerArray2D":
        """
        Build an equally spaced circular ring array centered at the grid origin.

        Parameters
        ----------
        grid:
            Image grid providing extent and spacing.
        r:
            Ring radius in meters. If None, use the largest inscribed radius.
        n:
            Number of transducer elements.
        start_angle:
            Starting angle in radians.
        snap_to_grid:
            If False, keep analytical physical ring positions.
            If True, snap returned positions to grid nodes using attach_to_grid().

        Notes
        -----
        For off-grid multigrid inversion, keep snap_to_grid=False and do not call
        attach_to_grid() afterward.
        """
        # Compute maximum inscribed radius from grid extent
        xmin, xmax, ymin, ymax = grid.extent
        width = float(xmax - xmin)
        height = float(ymax - ymin)

        # Small margin to keep indices inside bounds when mapping to grid
        try:
            dx = float(getattr(grid, "dx"))
            dy = float(getattr(grid, "dy"))
            margin = 0.5 * min(dx, dy)
        except Exception:
            spacing = getattr(grid, "spacing", None)
            if spacing is not None:
                margin = 0.5 * min(float(spacing[0]), float(spacing[1]))
            else:
                margin = 0.0

        r_max = 0.5 * min(width, height) - margin
        r_max = max(r_max, 0.0)

        # Determine radius
        if r is None:
            r = r_max
        else:
            r = float(r)
            if r <= 0:
                raise ValueError("radius must be positive")
            if r > r_max + 1e-12:
                raise ValueError(
                    f"radius={r:.6g} m exceeds grid limit r_max={r_max:.6g} m"
                )

        # Uniform angles and positions centered at (0, 0)
        theta = np.linspace(0.0, 2.0 * np.pi, int(n), endpoint=False) + float(start_angle)
        x = float(r) * np.cos(theta)
        y = float(r) * np.sin(theta)
        positions = np.vstack([x, y]).astype(np.float64)

        # All elements are both TX and RX
        flags = np.ones(int(n), dtype=bool)
        arr = cls(positions=positions, is_tx=flags, is_rx=flags)

        if snap_to_grid:
            return arr.attach_to_grid(grid)

        return arr

    # ------------------------------------------------------------------
    # Accessor: build Transducer objects from current arrays
    # ------------------------------------------------------------------
    def get_transducers(self, *, assign_ids: bool = True) -> List[Transducer]:
        """
        Return a list of Transducer objects reflecting the CURRENT state.
        """
        transducers: List[Transducer] = []
        N = self.n_elements
        for i in range(N):
            t = Transducer(
                self.positions[:, i],
                is_tx=bool(self.is_tx[i]),
                is_rx=bool(self.is_rx[i]),
                id=(i if assign_ids else None),
            )
            transducers.append(t)
        return transducers

    def print_transducers(self) -> None:
        """
        Print one line of information for each transducer element.
        """
        for i, t in enumerate(self.get_transducers(assign_ids=True)):
            print(f"[{i:03d}] {t}")

    def attach_to_grid(self, img_grid: ImageGrid2D) -> "TransducerArray2D":
        """
        Snap all transducer positions to nearest grid nodes and return a NEW array.

        This preserves old behavior.

        Important
        ---------
        For off-grid multigrid inversion, do not use this method on the coarse
        grid. It intentionally destroys physical off-grid positions.
        """
        if not hasattr(img_grid, "index2coord"):
            raise NotImplementedError(
                "ImageGrid2D.index2coord(ix, iy) is required for attach_to_grid "
                "to guarantee exact node coordinates consistent with mask generation."
            )

        snapped = np.zeros_like(self.positions, dtype=np.float32)  # (2, N)
        for i, (x, y) in enumerate(self.positions.T):
            ix, iy = img_grid.coord2index(float(x), float(y))
            if not (0 <= ix < img_grid.nx and 0 <= iy < img_grid.ny):
                raise ValueError("Element outside grid")
            xg, yg = img_grid.index2coord(ix, iy)  # exact node coordinate
            snapped[:, i] = (float(xg), float(yg))

        out = TransducerArray2D(
            positions=snapped,
            is_tx=self.is_tx.copy(),
            is_rx=self.is_rx.copy(),
        )
        out.rx_flags = self.rx_flags.copy()
        return out
