from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np

from chirpy.geometry.image_grid_2D import ImageGrid2D


@dataclass(frozen=True)
class ElementGridSupport2D:
    """
    Interpolation support of one element on a 2D Cartesian image grid.

    Attributes
    ----------
    lin:
        Linear grid indices in Fortran / k-Wave order:
            lin = iy + ix * ny

    weight:
        Interpolation weights corresponding to `lin`.

    ix, iy:
        Integer grid indices of the support nodes.

    x, y:
        Physical coordinates of the element.

    elem_index:
        Original element index.
    """

    lin: np.ndarray
    weight: np.ndarray
    ix: np.ndarray
    iy: np.ndarray
    x: float
    y: float
    elem_index: int

    @property
    def n_support(self) -> int:
        return int(self.lin.size)

    def as_dict(self) -> Dict[str, np.ndarray | float | int]:
        return {
            "lin": self.lin,
            "weight": self.weight,
            "ix": self.ix,
            "iy": self.iy,
            "x": self.x,
            "y": self.y,
            "elem_index": self.elem_index,
        }


class ElementGridMapper2D:
    """
    Map physical transducer elements to grid source/sensor support nodes.

    This class provides an internal element-space <-> grid-space mapping:

        element source signal  -> distributed grid source.p
        grid sensor traces     -> element receiver traces
        element residual       -> grid residual injection, i.e. transpose map

    It is intended to keep the external API element-based while allowing
    WaveOperator to use off-grid / interpolated source and receiver positions
    internally.

    Current interpolation mode
    --------------------------
    mode="bilinear":
        Each element is mapped to up to four surrounding grid nodes using
        bilinear interpolation weights.

    Notes
    -----
    k-Wave / MATLAB column-major linear indexing is used:

        lin = iy + ix * ny

    where arrays have shape (ny, nx).
    """

    def __init__(
        self,
        grid: ImageGrid2D,
        positions: np.ndarray,
        *,
        mode: str = "bilinear",
        normalize_weights: bool = True,
        drop_zero_weight: bool = True,
        boundary: str = "error",
    ) -> None:
        """
        Parameters
        ----------
        grid:
            ImageGrid2D object.

        positions:
            Physical element positions with shape (2, n_elem), where row 0 is x
            and row 1 is y.

        mode:
            Currently only "bilinear" is supported.

        normalize_weights:
            If True, normalize interpolation weights to sum to 1.

        drop_zero_weight:
            If True, remove exactly zero-weight support nodes. On-grid points
            then have one support node instead of four.

        boundary:
            How to handle support nodes outside the grid.

            - "error":
                Raise ValueError if any required support node is outside.
            - "clip":
                Clip support nodes to the valid grid range and combine duplicate
                nodes. Use with care; "error" is safer for inverse problems.
        """
        self.grid = grid
        self.positions = np.asarray(positions, dtype=float)

        if self.positions.ndim != 2 or self.positions.shape[0] != 2:
            raise ValueError(
                "positions must have shape (2, n_elem), "
                f"got {self.positions.shape}"
            )

        self.n_elem = int(self.positions.shape[1])

        self.mode = str(mode).lower()
        if self.mode != "bilinear":
            raise ValueError("Only mode='bilinear' is currently supported.")

        self.normalize_weights = bool(normalize_weights)
        self.drop_zero_weight = bool(drop_zero_weight)

        self.boundary = str(boundary).lower()
        if self.boundary not in ("error", "clip"):
            raise ValueError("boundary must be 'error' or 'clip'.")

        self.nx = int(grid.nx)
        self.ny = int(grid.ny)

        spacing = getattr(grid, "spacing", None)
        if spacing is None:
            self.dx = float(grid.dx)
            self.dy = float(grid.dy)
        else:
            self.dx = float(spacing[0])
            self.dy = float(spacing[1])

        self.x_min = float(grid.extent[0])
        self.x_max = float(grid.extent[1])
        self.y_min = float(grid.extent[2])
        self.y_max = float(grid.extent[3])

        self._supports: list[ElementGridSupport2D] = [
            self._build_support_for_element(i)
            for i in range(self.n_elem)
        ]

    # ------------------------------------------------------------------
    # Basic support construction
    # ------------------------------------------------------------------
    def _build_support_for_element(self, elem_index: int) -> ElementGridSupport2D:
        x = float(self.positions[0, elem_index])
        y = float(self.positions[1, elem_index])

        if self.mode == "bilinear":
            return self._build_bilinear_support(elem_index, x, y)

        raise RuntimeError(f"Unexpected interpolation mode: {self.mode}")

    def _build_bilinear_support(
        self,
        elem_index: int,
        x: float,
        y: float,
    ) -> ElementGridSupport2D:
        fx = (x - self.x_min) / self.dx
        fy = (y - self.y_min) / self.dy

        ix0 = int(np.floor(fx))
        iy0 = int(np.floor(fy))

        ax = float(fx - ix0)
        ay = float(fy - iy0)

        candidates = [
            (ix0,     iy0,     (1.0 - ax) * (1.0 - ay)),
            (ix0 + 1, iy0,     ax * (1.0 - ay)),
            (ix0,     iy0 + 1, (1.0 - ax) * ay),
            (ix0 + 1, iy0 + 1, ax * ay),
        ]

        ix_list: list[int] = []
        iy_list: list[int] = []
        w_list: list[float] = []

        for ix, iy, w in candidates:
            if self.drop_zero_weight and abs(float(w)) == 0.0:
                continue

            if self.boundary == "error":
                if not (0 <= ix < self.nx and 0 <= iy < self.ny):
                    raise ValueError(
                        "Element interpolation support is outside the grid: "
                        f"elem={elem_index}, pos=({x:.12e},{y:.12e}), "
                        f"node=({ix},{iy}), grid=(nx={self.nx}, ny={self.ny})."
                    )

                ix_use = ix
                iy_use = iy

            else:
                ix_use = int(np.clip(ix, 0, self.nx - 1))
                iy_use = int(np.clip(iy, 0, self.ny - 1))

            ix_list.append(ix_use)
            iy_list.append(iy_use)
            w_list.append(float(w))

        if len(ix_list) == 0:
            raise RuntimeError(
                f"No interpolation support produced for element {elem_index}."
            )

        ix_arr = np.asarray(ix_list, dtype=np.int64)
        iy_arr = np.asarray(iy_list, dtype=np.int64)
        w_arr = np.asarray(w_list, dtype=np.float32)

        # Combine duplicate nodes. This can happen in boundary='clip' mode.
        lin_arr = (iy_arr + ix_arr * self.ny).astype(np.int64)

        unique_lin, inverse = np.unique(lin_arr, return_inverse=True)
        if unique_lin.size != lin_arr.size:
            w_unique = np.zeros(unique_lin.size, dtype=np.float32)
            ix_unique = np.empty(unique_lin.size, dtype=np.int64)
            iy_unique = np.empty(unique_lin.size, dtype=np.int64)

            for old_i, new_i in enumerate(inverse):
                w_unique[new_i] += w_arr[old_i]
                ix_unique[new_i] = ix_arr[old_i]
                iy_unique[new_i] = iy_arr[old_i]

            lin_arr = unique_lin.astype(np.int64)
            ix_arr = ix_unique
            iy_arr = iy_unique
            w_arr = w_unique

        if self.normalize_weights:
            w_sum = float(np.sum(w_arr))
            if abs(w_sum) <= 1e-30:
                raise RuntimeError(
                    f"Interpolation weights sum to zero for element {elem_index}."
                )
            w_arr = (w_arr / w_sum).astype(np.float32)

        return ElementGridSupport2D(
            lin=lin_arr.astype(np.int64, copy=False),
            weight=w_arr.astype(np.float32, copy=False),
            ix=ix_arr.astype(np.int64, copy=False),
            iy=iy_arr.astype(np.int64, copy=False),
            x=x,
            y=y,
            elem_index=int(elem_index),
        )

    # ------------------------------------------------------------------
    # Public support access
    # ------------------------------------------------------------------
    def get_support(self, elem_index: int) -> ElementGridSupport2D:
        elem_index = int(elem_index)
        if elem_index < 0 or elem_index >= self.n_elem:
            raise IndexError(
                f"elem_index={elem_index} out of range [0, {self.n_elem})."
            )
        return self._supports[elem_index]

    def get_supports(
        self,
        elem_indices: Optional[Sequence[int]] = None,
    ) -> list[ElementGridSupport2D]:
        if elem_indices is None:
            return list(self._supports)

        idx = np.asarray(elem_indices, dtype=np.int64).ravel()
        return [self.get_support(int(i)) for i in idx]

    def support_arrays(
        self,
        elem_indices: Optional[Sequence[int]] = None,
        *,
        pad_value: int = -1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return padded support arrays.

        Returns
        -------
        lin:
            Shape (n_elem_selected, max_support).

        weight:
            Shape (n_elem_selected, max_support).

        Notes
        -----
        For bilinear interpolation with drop_zero_weight=True, on-grid elements
        may have fewer than four support nodes, so padded output is useful.
        """
        supports = self.get_supports(elem_indices)
        n = len(supports)
        max_q = max(s.n_support for s in supports)

        lin = np.full((n, max_q), int(pad_value), dtype=np.int64)
        weight = np.zeros((n, max_q), dtype=np.float32)

        for i, sup in enumerate(supports):
            q = sup.n_support
            lin[i, :q] = sup.lin
            weight[i, :q] = sup.weight

        return lin, weight

    # ------------------------------------------------------------------
    # Grid mask and row map
    # ------------------------------------------------------------------
    def build_union_mask(
        self,
        elem_indices: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """
        Build a boolean grid mask containing all support nodes of selected
        elements.

        Returns
        -------
        mask:
            Boolean array with shape (ny, nx).
        """
        mask = np.zeros((self.ny, self.nx), dtype=bool)

        for sup in self.get_supports(elem_indices):
            for ix, iy in zip(sup.ix, sup.iy):
                mask[int(iy), int(ix)] = True

        return mask

    def build_union_lin(
        self,
        elem_indices: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        """
        Return sorted unique k-Wave/Fortran linear indices of selected supports.
        """
        mask = self.build_union_mask(elem_indices)
        return np.flatnonzero(mask.flatten(order="F")).astype(np.int64)

    def build_row_map(
        self,
        elem_indices: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, Dict[int, int]]:
        """
        Return union linear indices and a linear-index -> row map.

        The row order matches k-Wave source/sensor mask order:
            np.flatnonzero(mask.flatten(order="F"))
        """
        lin = self.build_union_lin(elem_indices)
        row_map = {int(v): int(i) for i, v in enumerate(lin)}
        return lin, row_map

    # ------------------------------------------------------------------
    # Element source -> grid source
    # ------------------------------------------------------------------
    def element_signals_to_grid_source(
        self,
        elem_indices: Sequence[int],
        elem_signals: np.ndarray,
        *,
        union_lin: Optional[np.ndarray] = None,
        row_map: Optional[Dict[int, int]] = None,
        dtype=np.float32,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Map element source signals to grid source signals.

        Parameters
        ----------
        elem_indices:
            Element indices corresponding to rows of elem_signals.

        elem_signals:
            Array with shape (n_elem_active, nt). Each row is a time signal for
            one element.

        union_lin, row_map:
            Optional precomputed union grid support and row map. If omitted,
            they are built from elem_indices.

        dtype:
            Output dtype.

        Returns
        -------
        grid_source:
            Array with shape (n_grid_source_nodes, nt), suitable for kSource.p.

        union_lin:
            Grid linear indices corresponding to rows of grid_source.
        """
        elem_indices_arr = np.asarray(elem_indices, dtype=np.int64).ravel()
        signals = np.asarray(elem_signals, dtype=dtype)

        if signals.ndim != 2:
            raise ValueError(
                f"elem_signals must have shape (n_elem, nt), got {signals.shape}"
            )

        if signals.shape[0] != elem_indices_arr.size:
            raise ValueError(
                "elem_signals first dimension must match elem_indices length: "
                f"{signals.shape[0]} vs {elem_indices_arr.size}"
            )

        if union_lin is None or row_map is None:
            union_lin, row_map = self.build_row_map(elem_indices_arr)
        else:
            union_lin = np.asarray(union_lin, dtype=np.int64)

        nt = int(signals.shape[1])
        grid_source = np.zeros((union_lin.size, nt), dtype=dtype)

        for local_i, elem_i in enumerate(elem_indices_arr):
            sup = self.get_support(int(elem_i))
            sig = signals[local_i]

            for lin, w in zip(sup.lin, sup.weight):
                row = row_map[int(lin)]
                grid_source[row, :] += dtype(w) * sig

        return grid_source.astype(dtype, copy=False), union_lin

    def build_grid_source_mask_and_p(
        self,
        elem_indices: Sequence[int],
        elem_signals: np.ndarray,
        *,
        dtype=np.float32,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Convenience helper for k-Wave source construction.

        Returns
        -------
        mask:
            Boolean source mask, shape (ny, nx).

        p:
            Source signal matrix, shape (n_source_grid_nodes, nt).

        union_lin:
            Grid linear indices corresponding to rows of p.
        """
        elem_indices_arr = np.asarray(elem_indices, dtype=np.int64).ravel()
        mask = self.build_union_mask(elem_indices_arr)
        union_lin = np.flatnonzero(mask.flatten(order="F")).astype(np.int64)
        row_map = {int(v): int(i) for i, v in enumerate(union_lin)}

        p, union_lin = self.element_signals_to_grid_source(
            elem_indices_arr,
            elem_signals,
            union_lin=union_lin,
            row_map=row_map,
            dtype=dtype,
        )

        return mask, p, union_lin

    # ------------------------------------------------------------------
    # Grid receiver data -> element receiver data
    # ------------------------------------------------------------------
    def grid_data_to_element_data(
        self,
        elem_indices: Sequence[int],
        grid_data: np.ndarray,
        grid_lin: np.ndarray,
        *,
        dtype=np.float64,
    ) -> np.ndarray:
        """
        Map grid receiver traces to element receiver traces.

        Parameters
        ----------
        elem_indices:
            Receiver element indices to sample.

        grid_data:
            Grid receiver data with shape (n_grid_nodes, nt).

        grid_lin:
            Grid linear indices corresponding to rows of grid_data.

        Returns
        -------
        elem_data:
            Receiver data with shape (n_elem_rx, nt).
        """
        elem_indices_arr = np.asarray(elem_indices, dtype=np.int64).ravel()
        data = np.asarray(grid_data, dtype=dtype)
        grid_lin_arr = np.asarray(grid_lin, dtype=np.int64).ravel()

        if data.ndim != 2:
            raise ValueError(f"grid_data must be 2D, got {data.shape}")

        if data.shape[0] != grid_lin_arr.size:
            raise ValueError(
                "grid_data first dimension must match grid_lin length: "
                f"{data.shape[0]} vs {grid_lin_arr.size}"
            )

        row_map = {int(v): int(i) for i, v in enumerate(grid_lin_arr)}

        nt = int(data.shape[1])
        elem_data = np.zeros((elem_indices_arr.size, nt), dtype=dtype)

        for local_i, elem_i in enumerate(elem_indices_arr):
            sup = self.get_support(int(elem_i))

            for lin, w in zip(sup.lin, sup.weight):
                try:
                    row = row_map[int(lin)]
                except KeyError as exc:
                    raise KeyError(
                        f"Grid data does not contain support lin={int(lin)} "
                        f"for element {int(elem_i)}."
                    ) from exc

                elem_data[local_i, :] += dtype(w) * data[row, :]

        return elem_data.astype(dtype, copy=False)

    # ------------------------------------------------------------------
    # Element residual -> grid residual, transpose of sampling
    # ------------------------------------------------------------------
    def element_residual_to_grid_residual(
        self,
        elem_indices: Sequence[int],
        elem_residual: np.ndarray,
        grid_lin: np.ndarray,
        *,
        dtype=np.float64,
    ) -> np.ndarray:
        """
        Map element residuals to grid residuals using the transpose receiver map.

        This is the adjoint of grid_data_to_element_data:

            <M p, r> = <p, M^T r>

        Parameters
        ----------
        elem_indices:
            Receiver element indices corresponding to rows of elem_residual.

        elem_residual:
            Element residual array with shape (n_elem_rx, nt).

        grid_lin:
            Grid linear indices defining the output row order.

        Returns
        -------
        grid_residual:
            Grid residual array with shape (n_grid_nodes, nt).
        """
        elem_indices_arr = np.asarray(elem_indices, dtype=np.int64).ravel()
        residual = np.asarray(elem_residual, dtype=dtype)
        grid_lin_arr = np.asarray(grid_lin, dtype=np.int64).ravel()

        if residual.ndim != 2:
            raise ValueError(
                f"elem_residual must be 2D, got {residual.shape}"
            )

        if residual.shape[0] != elem_indices_arr.size:
            raise ValueError(
                "elem_residual first dimension must match elem_indices length: "
                f"{residual.shape[0]} vs {elem_indices_arr.size}"
            )

        row_map = {int(v): int(i) for i, v in enumerate(grid_lin_arr)}

        nt = int(residual.shape[1])
        grid_residual = np.zeros((grid_lin_arr.size, nt), dtype=dtype)

        for local_i, elem_i in enumerate(elem_indices_arr):
            sup = self.get_support(int(elem_i))
            r = residual[local_i]

            for lin, w in zip(sup.lin, sup.weight):
                try:
                    row = row_map[int(lin)]
                except KeyError as exc:
                    raise KeyError(
                        f"grid_lin does not contain support lin={int(lin)} "
                        f"for element {int(elem_i)}."
                    ) from exc

                grid_residual[row, :] += dtype(w) * r

        return grid_residual.astype(dtype, copy=False)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def check_adjoint_consistency(
        self,
        elem_indices: Sequence[int],
        *,
        nt: int = 128,
        seed: int = 0,
    ) -> Dict[str, float]:
        """
        Numerically check:

            <M p, r> = <p, M^T r>

        for selected elements.
        """
        elem_indices_arr = np.asarray(elem_indices, dtype=np.int64).ravel()
        grid_lin = self.build_union_lin(elem_indices_arr)

        rng = np.random.default_rng(seed)

        p_grid = rng.standard_normal((grid_lin.size, nt))
        r_elem = rng.standard_normal((elem_indices_arr.size, nt))

        Mp = self.grid_data_to_element_data(
            elem_indices_arr,
            p_grid,
            grid_lin,
            dtype=np.float64,
        )

        Mtr = self.element_residual_to_grid_residual(
            elem_indices_arr,
            r_elem,
            grid_lin,
            dtype=np.float64,
        )

        lhs = float(np.sum(Mp * r_elem))
        rhs = float(np.sum(p_grid * Mtr))

        abs_diff = abs(lhs - rhs)
        rel_diff = abs_diff / max(abs(lhs), abs(rhs), 1e-30)

        return {
            "lhs": lhs,
            "rhs": rhs,
            "abs_diff": abs_diff,
            "rel_diff": rel_diff,
            "n_elem": float(elem_indices_arr.size),
            "n_grid": float(grid_lin.size),
        }

    def describe_support(
        self,
        elem_index: int,
    ) -> str:
        sup = self.get_support(elem_index)
        return (
            f"ElementGridSupport2D(elem={elem_index}, "
            f"pos=({sup.x:.6e},{sup.y:.6e}), "
            f"lin={sup.lin.tolist()}, "
            f"ix={sup.ix.tolist()}, iy={sup.iy.tolist()}, "
            f"w={sup.weight.tolist()}, sum_w={float(np.sum(sup.weight)):.12e})"
        )
