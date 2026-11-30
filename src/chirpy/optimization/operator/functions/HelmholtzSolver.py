import numpy as np
import scipy.sparse.linalg as spla
from scipy.sparse import coo_matrix

try:
    import cupy as cp
    from .decompBlockLU import decompBlockLU
    from .applyBlockLU import applyBlockLU

    _GPU_AVAILABLE = True
except ImportError:
    cp = None
    _GPU_AVAILABLE = False

from .stencilOptParams import stencilOptParams


class HelmholtzSolver:
    """
    Solver for the Helmholtz equation with Perfectly Matched Layer (PML),
    using 9-point finite-difference and block-LU factorization on GPU (optional).

    Layout & Indexing Convention:
      - We keep shape=(Ny, Nx) in Python just as a labeling,
        but effectively we treat the flatten index as col-major:
        lin_idx(x, y) = y + Ny * x
        => 'x' is the outer loop, 'y' is the inner loop of the flatten array.
      - This matches the idea of Nx blocks, each block is (Ny x Ny).
      - In the final applyBlockLU, we also do
        row_idx = y_idx + Ny * x_idx + Nx*Ny * src_idx
        so that x increments in strides of Ny, y increments in stride=1,
        i.e. col-major.

    Attenuation model conventions
    -----------------------------
    HelmholtzSolver receives internal attenuation alpha0 only.

    attenuation_model='linear':
        This is the y=1 special case.
        The operator converts external alpha_coeff from dB/(MHz cm) to
        internal alpha0 with unit Np/(rad/s)/m, and the solver uses

            k = omega * (s + i*signConvention*alpha0).

    attenuation_model='power_law':
        The operator converts external alpha_coeff from dB/(MHz^y cm) to
        internal alpha0 with unit Np/(rad/s)^y/m. With B=D+i*signConvention,
        the complex wavenumber is

            k = omega*s + alpha0*B*omega^y.

        power_law_k2='full' (default) uses the complete square k2=k*k.
        power_law_k2='first_order' retains the legacy approximation:

            k2 = omega^2*s^2 + 2*alpha0*s*B*omega^(y+1).

        The full square additionally includes alpha0^2*B^2*omega^(2*y).

        where D=0 for alpha_mode='no_dispersion', otherwise
            D=tan(pi*y/2).

    Note
    ----
    solve() returns VSRC as the default *slowness* virtual source:
        VSRC = PML * (d k2 / d s) * wavefield.
    It is not a universal virtual source for every parameter. For alpha
    Born or gradients, build the parameter-specific kernel explicitly.
    """

    def __init__(
        self,
        x,
        y,
        vel,
        atten,
        f,
        signConvention,
        a0,
        L_PML,
        canUseGPU=False,
        progress_cb=None,
        attenuation_model: str = "linear",
        alpha_power: float = 1.0,
        alpha_mode: str | None = None,
        stencil_vmin: float | None = None,
        stencil_vmax: float | None = None,
        power_law_k2: str = "full",
    ):
        # Basic parameters
        self.x = x
        self.y = y
        self.vel = vel
        self.atten = atten
        self.f = f
        self.signConvention = signConvention
        self.a0 = a0
        self.L_PML = L_PML
        self.canUseGPU = bool(canUseGPU and _GPU_AVAILABLE)

        self.attenuation_model = str(attenuation_model).lower()
        self.alpha_power = float(alpha_power)
        self.alpha_mode = alpha_mode
        self.power_law_k2 = str(power_law_k2).strip().lower()
        self._stencil_vmin_input = stencil_vmin
        self._stencil_vmax_input = stencil_vmax

        if self.attenuation_model not in {"linear", "power_law"}:
            raise ValueError(
                "`attenuation_model` must be either 'linear' or 'power_law'."
            )

        if self.power_law_k2 not in {"full", "first_order"}:
            raise ValueError("`power_law_k2` must be 'full' or 'first_order'.")

        if self.alpha_mode not in {None, "no_dispersion"}:
            raise ValueError("`alpha_mode` must be None or 'no_dispersion'.")

        if (
            self.attenuation_model == "power_law"
            and self.alpha_mode != "no_dispersion"
            and np.isclose(self.alpha_power, 1.0)
        ):
            raise ValueError(
                "alpha_power y=1 is singular for the KK tan(pi*y/2) term. "
                "Use alpha_mode='no_dispersion' or implement the special y=1 KK relation."
            )

        if (
            self._stencil_vmin_input is not None
            and self._stencil_vmax_input is not None
            and float(self._stencil_vmin_input) > float(self._stencil_vmax_input)
        ):
            raise ValueError("stencil_vmin must be <= stencil_vmax.")

        # Grid size
        if x.ndim == 1:
            self.Nx = x.size
        else:
            self.Nx = x.shape[1]
        if y.ndim == 1:
            self.Ny = y.size
        else:
            self.Ny = y.shape[1]

        # Grid spacing
        self.h = float(np.mean(np.diff(x.ravel())))
        self.gh = float(np.mean(np.diff(y.ravel())))
        self.g = self.gh / self.h
        self.xmin, self.xmax = float(np.min(x)), float(np.max(x))
        self.ymin, self.ymax = float(np.min(y)), float(np.max(y))

        # Complex velocity and wavenumber
        omega = 2.0 * np.pi * f
        s = 1.0 / vel
        self.s = s
        self.omega = omega

        atten_sign = float(np.sign(signConvention))
        if atten_sign == 0.0:
            atten_sign = 1.0

        if self.attenuation_model == "linear":
            # atten is the positive internal attenuation alpha0,
            # unit Np/(rad/s)/m. The Fourier/sign convention only controls
            # the imaginary attenuation sign, matching the original linear
            # Helmholtz implementation.
            alpha0 = atten
            self.alpha_param = alpha0
            self.dispersion_factor = 0.0
            self.atten_sign = atten_sign

            z = s + 1j * atten_sign * alpha0
            self.V = 1.0 / z
            self.k = omega * z
            self.k2 = self.k ** 2

        elif self.attenuation_model == "power_law":
            # atten is the positive internal attenuation alpha0,
            # unit Np/(rad/s)^y/m. The dispersive real part is independent
            # of the Fourier sign convention; the imaginary attenuation part
            # follows signConvention.
            alpha0 = atten
            y_power = self.alpha_power
            self.alpha_param = alpha0
            self.atten_sign = atten_sign

            if self.alpha_mode == "no_dispersion":
                disp = 0.0
            else:
                disp = np.tan(np.pi * y_power / 2.0)

            self.dispersion_factor = disp
            B = disp + 1j * atten_sign

            # Paper Eq. (9): complex wavenumber. This definition itself is
            # a weak-attenuation approximation to the time-domain model.
            self.k = omega * s + alpha0 * B * (omega ** y_power)

            if self.power_law_k2 == "full":
                # Full square of Eq. (9), including the alpha0^2 term.
                self.k2 = self.k ** 2
            else:
                # Legacy first-order-in-alpha0 matrix coefficient.
                self.k2 = (omega ** 2) * (s ** 2) + 2.0 * alpha0 * s * B * (
                    omega ** (y_power + 1.0)
                )

            # Effective complex velocity used only as a diagnostic/convenience field.
            self.V = omega / self.k

        else:
            raise ValueError(f"Unknown attenuation_model: {self.attenuation_model}")

        # PML
        xe = np.linspace(self.xmin, self.xmax, 2 * (self.Nx - 1) + 1)
        ye = np.linspace(self.ymin, self.ymax, 2 * (self.Ny - 1) + 1)
        Xe, Ye = np.meshgrid(xe, ye, indexing="xy")
        xctr, xspan = 0.5 * (self.xmin + self.xmax), 0.5 * (self.xmax - self.xmin)
        yctr, yspan = 0.5 * (self.ymin + self.ymax), 0.5 * (self.ymax - self.ymin)
        sx = (
            2
            * np.pi
            * a0
            * f
            * (np.maximum(np.abs(Xe - xctr) - xspan + L_PML, 0) / L_PML) ** 2
        )
        sy = (
            2
            * np.pi
            * a0
            * f
            * (np.maximum(np.abs(Ye - yctr) - yspan + L_PML, 0) / L_PML) ** 2
        )
        ex = 1.0 + 1j * sx * np.sign(signConvention) / (2 * np.pi * f)
        ey = 1.0 + 1j * sy * np.sign(signConvention) / (2 * np.pi * f)
        bigA, bigB, bigC = ey / ex, ex / ey, ex * ey
        self.A = bigA[0::2, 1::2]
        self.B = bigB[1::2, 0::2]
        self.C = bigC[0::2, 0::2]

        # Stencil parameters.
        # By default this preserves the original behavior: vmin/vmax are taken
        # from the current model.  If stencil_vmin/stencil_vmax are provided,
        # they are fixed numerical-discretization parameters and do not vary
        # when the model is perturbed in finite-difference tests or inversion.
        self.stencil_vmin = (
            float(np.min(vel))
            if self._stencil_vmin_input is None
            else float(self._stencil_vmin_input)
        )
        self.stencil_vmax = (
            float(np.max(vel))
            if self._stencil_vmax_input is None
            else float(self._stencil_vmax_input)
        )

        if self.stencil_vmin <= 0.0 or self.stencil_vmax <= 0.0:
            raise ValueError("stencil_vmin/stencil_vmax must be positive.")
        if self.stencil_vmin > self.stencil_vmax:
            raise ValueError("stencil_vmin must be <= stencil_vmax.")

        self.b, self.d, self.e = stencilOptParams(
            self.stencil_vmin,
            self.stencil_vmax,
            f,
            self.h,
            self.g,
        )

        # Assemble the sparse matrix
        self._populate_sparse_matrix()
        self.PML = self.C

        # GPU block-LU path
        if self.canUseGPU:
            self._compute_block_lu_gpu(progress_cb=progress_cb)

    def _default_slowness_kernel(self):
        """
        Return PML * d(k^2)/d(s), where s=1/c.

        This is the default virtual-source kernel returned by solve(). It is
        intentionally slowness-specific; alpha kernels must be built
        explicitly by the gradient/Born code.
        """
        omega = self.omega

        if self.attenuation_model == "linear":
            z = self.s + 1j * self.atten_sign * self.alpha_param
            return self.PML * (2.0 * (omega ** 2) * z)

        if self.attenuation_model == "power_law":
            # Identical for full and first_order: the additional alpha0^2
            # term is independent of slowness s when alpha0 is held fixed.
            B = self.dispersion_factor + 1j * self.atten_sign
            return self.PML * (
                2.0 * (omega ** 2) * self.s
                + 2.0 * self.alpha_param * B * (omega ** (self.alpha_power + 1.0))
            )

        raise ValueError(f"Unknown attenuation_model: {self.attenuation_model}")

    def _populate_sparse_matrix(self):
        """Vectorized form of the reference nine-point, column-major stencil.

        Explicit zero stencil entries are retained so the CSC sparsity pattern
        is identical to the loop implementation, including identity boundaries.
        """
        Nx, Ny = self.Nx, self.Ny
        A, B, C, k2 = self.A, self.B, self.C, self.k2
        b, d, e = self.b, self.d, self.e
        g2, h2 = self.g**2, self.h**2
        half = (1 - b) / 2
        coefficients = [
            (1 - d - e) * C[1:-1, 1:-1] * k2[1:-1, 1:-1]
            - b * (A[1:-1, 1:] + A[1:-1, :-1]
                   + B[1:, 1:-1] / g2 + B[:-1, 1:-1] / g2) / h2,
            # left, right
            (b * A[1:-1, :-1] - half * (B[1:, :-2] / g2 + B[:-1, :-2] / g2)) / h2
            + (d / 4) * C[1:-1, :-2] * k2[1:-1, :-2],
            (b * A[1:-1, 1:] - half * (B[1:, 2:] / g2 + B[:-1, 2:] / g2)) / h2
            + (d / 4) * C[1:-1, 2:] * k2[1:-1, 2:],
            # down, up
            (b * B[:-1, 1:-1] / g2 - half * (A[:-2, 1:] + A[:-2, :-1])) / h2
            + (d / 4) * C[:-2, 1:-1] * k2[:-2, 1:-1],
            (b * B[1:, 1:-1] / g2 - half * (A[2:, 1:] + A[2:, :-1])) / h2
            + (d / 4) * C[2:, 1:-1] * k2[2:, 1:-1],
            # bottom-left, bottom-right, top-left, top-right
            half * (A[:-2, :-1] + B[:-1, :-2] / g2) / h2
            + (e / 4) * C[:-2, :-2] * k2[:-2, :-2],
            half * (A[:-2, 1:] + B[:-1, 2:] / g2) / h2
            + (e / 4) * C[:-2, 2:] * k2[:-2, 2:],
            half * (A[2:, :-1] + B[1:, :-2] / g2) / h2
            + (e / 4) * C[2:, :-2] * k2[2:, :-2],
            half * (A[2:, 1:] + B[1:, 2:] / g2) / h2
            + (e / 4) * C[2:, 2:] * k2[2:, 2:],
        ]
        indices = np.arange(Nx * Ny).reshape((Ny, Nx), order="F")
        interior = indices[1:-1, 1:-1].ravel(order="F")
        boundary_mask = np.ones((Ny, Nx), dtype=bool)
        boundary_mask[1:-1, 1:-1] = False
        boundary = np.flatnonzero(boundary_mask.ravel(order="F"))
        offsets = np.array([0, -Ny, Ny, -1, 1, -Ny - 1, Ny - 1, -Ny + 1, Ny + 1])
        rows = np.concatenate((np.tile(interior, 9), boundary))
        cols = np.concatenate(((interior[None, :] + offsets[:, None]).ravel(), boundary))
        vals = np.concatenate([coefficient.ravel(order="F") for coefficient in coefficients]
                              + [np.ones(boundary.size, dtype=np.complex128)])
        self.HelmholtzEqn = coo_matrix((vals, (rows, cols)), shape=(Nx * Ny, Nx * Ny)).tocsc()

    def _populate_sparse_matrix_loop(self):
        """
        Original scalar assembly, retained as a numerical reference.

        We use col-major flatten: lin_idx(x,y) = y + Ny*x
        => Nx blocks, each block is Ny x Ny
        => shape = Nx*Ny x Nx*Ny
        => row-major python view is irrelevant, but we physically store it in coo/csc.
        """
        Nx, Ny = self.Nx, self.Ny
        num_elements = 9 * (Nx - 2) * (Ny - 2) + (Nx * Ny - (Nx - 2) * (Ny - 2))
        rows = np.zeros(num_elements, dtype=np.float64)
        cols = np.zeros(num_elements, dtype=np.float64)
        vals = np.zeros(num_elements, dtype=np.complex128)

        def lin_idx(x, y):
            # col-major index
            return y + Ny * x

        val_idx = 0
        for x_idx in range(Nx):
            for y_idx in range(Ny):
                if x_idx == 0 or x_idx == Nx - 1 or y_idx == 0 or y_idx == Ny - 1:
                    # boundary
                    idx = lin_idx(x_idx, y_idx)
                    rows[val_idx] = idx
                    cols[val_idx] = idx
                    vals[val_idx] = 1.0
                    val_idx += 1
                else:
                    idxC = lin_idx(x_idx, y_idx)
                    # center
                    rows[val_idx] = idxC
                    cols[val_idx] = idxC
                    vals[val_idx] = (1 - self.d - self.e) * self.C[y_idx, x_idx] * (
                        self.k2[y_idx, x_idx]
                    ) - self.b * (
                        self.A[y_idx, x_idx]
                        + self.A[y_idx, x_idx - 1]
                        + self.B[y_idx, x_idx] / (self.g**2)
                        + self.B[y_idx - 1, x_idx] / (self.g**2)
                    ) / (self.h**2)
                    val_idx += 1
                    # left
                    rows[val_idx] = idxC
                    cols[val_idx] = lin_idx(x_idx - 1, y_idx)
                    vals[val_idx] = (
                        self.b * self.A[y_idx, x_idx - 1]
                        - ((1 - self.b) / 2)
                        * (
                            self.B[y_idx, x_idx - 1] / (self.g**2)
                            + self.B[y_idx - 1, x_idx - 1] / (self.g**2)
                        )
                    ) / (self.h**2) + (self.d / 4) * self.C[y_idx, x_idx - 1] * (
                        self.k2[y_idx, x_idx - 1]
                    )
                    val_idx += 1
                    # right
                    rows[val_idx] = idxC
                    cols[val_idx] = lin_idx(x_idx + 1, y_idx)
                    vals[val_idx] = (
                        self.b * self.A[y_idx, x_idx]
                        - ((1 - self.b) / 2)
                        * (
                            self.B[y_idx, x_idx + 1] / (self.g**2)
                            + self.B[y_idx - 1, x_idx + 1] / (self.g**2)
                        )
                    ) / (self.h**2) + (self.d / 4) * self.C[y_idx, x_idx + 1] * (
                        self.k2[y_idx, x_idx + 1]
                    )
                    val_idx += 1
                    # down
                    rows[val_idx] = idxC
                    cols[val_idx] = lin_idx(x_idx, y_idx - 1)
                    vals[val_idx] = (
                        self.b * self.B[y_idx - 1, x_idx] / (self.g**2)
                        - ((1 - self.b) / 2)
                        * (self.A[y_idx - 1, x_idx] + self.A[y_idx - 1, x_idx - 1])
                    ) / (self.h**2) + (self.d / 4) * self.C[y_idx - 1, x_idx] * (
                        self.k2[y_idx - 1, x_idx]
                    )
                    val_idx += 1
                    # up
                    rows[val_idx] = idxC
                    cols[val_idx] = lin_idx(x_idx, y_idx + 1)
                    vals[val_idx] = (
                        self.b * self.B[y_idx, x_idx] / (self.g**2)
                        - ((1 - self.b) / 2)
                        * (self.A[y_idx + 1, x_idx] + self.A[y_idx + 1, x_idx - 1])
                    ) / (self.h**2) + (self.d / 4) * self.C[y_idx + 1, x_idx] * (
                        self.k2[y_idx + 1, x_idx]
                    )
                    val_idx += 1
                    # bottom-left
                    rows[val_idx] = idxC
                    cols[val_idx] = lin_idx(x_idx - 1, y_idx - 1)
                    vals[val_idx] = ((1 - self.b) / 2) * (
                        self.A[y_idx - 1, x_idx - 1]
                        + self.B[y_idx - 1, x_idx - 1] / (self.g**2)
                    ) / (self.h**2) + (self.e / 4) * self.C[y_idx - 1, x_idx - 1] * (
                        self.k2[y_idx - 1, x_idx - 1]
                    )
                    val_idx += 1
                    # bottom-right
                    rows[val_idx] = idxC
                    cols[val_idx] = lin_idx(x_idx + 1, y_idx - 1)
                    vals[val_idx] = ((1 - self.b) / 2) * (
                        self.A[y_idx - 1, x_idx]
                        + self.B[y_idx - 1, x_idx + 1] / (self.g**2)
                    ) / (self.h**2) + (self.e / 4) * self.C[y_idx - 1, x_idx + 1] * (
                        self.k2[y_idx - 1, x_idx + 1]
                    )
                    val_idx += 1
                    # top-left
                    rows[val_idx] = idxC
                    cols[val_idx] = lin_idx(x_idx - 1, y_idx + 1)
                    vals[val_idx] = ((1 - self.b) / 2) * (
                        self.A[y_idx + 1, x_idx - 1]
                        + self.B[y_idx, x_idx - 1] / (self.g**2)
                    ) / (self.h**2) + (self.e / 4) * self.C[y_idx + 1, x_idx - 1] * (
                        self.k2[y_idx + 1, x_idx - 1]
                    )
                    val_idx += 1
                    # top-right
                    rows[val_idx] = idxC
                    cols[val_idx] = lin_idx(x_idx + 1, y_idx + 1)
                    vals[val_idx] = ((1 - self.b) / 2) * (
                        self.A[y_idx + 1, x_idx]
                        + self.B[y_idx, x_idx + 1] / (self.g**2)
                    ) / (self.h**2) + (self.e / 4) * self.C[y_idx + 1, x_idx + 1] * (
                        self.k2[y_idx + 1, x_idx + 1]
                    )
                    val_idx += 1

        coo = coo_matrix((vals, (rows, cols)), shape=(Nx * Ny, Nx * Ny))
        self.HelmholtzEqn = coo.tocsc()

    def _compute_block_lu_gpu(self, progress_cb=None):
        """
        In col-major flatten: offset = y + Ny*x
        We want Nx blocks, each block is (Ny x Ny).
        => block j => row range = [ j*Ny : (j+1)*Ny ], col range = [ j*Ny : (j+1)*Ny ]
        etc.
        """
        Nx, Ny = self.Nx, self.Ny

        # shapes
        Dd = cp.zeros((Ny, Nx), dtype=cp.complex64)
        Dl = cp.zeros((Ny - 1, Nx), dtype=cp.complex64)
        Du = cp.zeros((Ny - 1, Nx), dtype=cp.complex64)

        self.Ld = cp.zeros((Ny, Nx - 1), dtype=cp.complex64)
        self.Ll = cp.zeros((Ny - 1, Nx - 1), dtype=cp.complex64)
        self.Lu = cp.zeros((Ny - 1, Nx - 1), dtype=cp.complex64)

        self.Ud = cp.zeros((Ny, Nx - 1), dtype=cp.complex64)
        self.Ul = cp.zeros((Ny - 1, Nx - 1), dtype=cp.complex64)
        self.Uu = cp.zeros((Ny - 1, Nx - 1), dtype=cp.complex64)

        # flatten csc
        # col-major => block j => row_start=j*Ny, row_end=(j+1)*Ny
        # => get Nx blocks along the x direction
        for j in range(Nx - 1):
            row_start = j * Ny
            row_end = (j + 1) * Ny

            D_block = self.HelmholtzEqn[row_start:row_end, row_start:row_end]
            L_block = self.HelmholtzEqn[(j + 1) * Ny : (j + 2) * Ny, row_start:row_end]
            U_block = self.HelmholtzEqn[row_start:row_end, (j + 1) * Ny : (j + 2) * Ny]

            # diag of D => Dd[:,j], etc
            Dd[:, j] = cp.asarray(D_block.diagonal())
            Dl[:, j] = cp.asarray(D_block.diagonal(-1))
            Du[:, j] = cp.asarray(D_block.diagonal(1))

            self.Ld[:, j] = cp.asarray(L_block.diagonal())
            self.Ll[:, j] = cp.asarray(L_block.diagonal(-1))
            self.Lu[:, j] = cp.asarray(L_block.diagonal(1))

            self.Ud[:, j] = cp.asarray(U_block.diagonal())
            self.Ul[:, j] = cp.asarray(U_block.diagonal(-1))
            self.Uu[:, j] = cp.asarray(U_block.diagonal(1))

            if progress_cb is not None:
                try:
                    progress_cb(1)
                except Exception:
                    pass

        # last block j=Nx-1
        j = Nx - 1
        row_start = j * Ny
        row_end = (j + 1) * Ny
        D_block = self.HelmholtzEqn[row_start:row_end, row_start:row_end]
        Dd[:, j] = cp.asarray(D_block.diagonal())
        Dl[:, j] = cp.asarray(D_block.diagonal(-1))
        Du[:, j] = cp.asarray(D_block.diagonal(1))

        if progress_cb is not None:
            try:
                progress_cb(1)
            except Exception:
                pass

        self.invT = decompBlockLU(
            self.Ld, self.Ll, self.Lu, Dd, Dl, Du, self.Ud, self.Ul, self.Uu
        )

    def solve(self, src, adjoint=False, *, return_virt=True):
        """
        Solve with block-LU or fallback to spsolve if GPU is not used.

        src: shape=(Ny, Nx, K)
        BUT col-major kernel => row_idx = y_idx + Ny*x_idx + Nx*Ny*src_idx
        => x steps by +Ny, y steps by +1.

        Returns
        -------
        wv:
            Solved wavefield.
        virt:
            Default slowness virtual source, PML * d(k^2)/d(s) * wv.
            This is intentionally not an alpha virtual source.
            None when return_virt=False; its computation and transfer are skipped.
        """
        Ny, Nx, K = src.shape
        if (Nx, Ny) != (self.Nx, self.Ny):
            raise ValueError("Dimension mismatch")

        if self.canUseGPU:
            src_gpu = cp.asarray(src, dtype=cp.complex64)
            wv_gpu = applyBlockLU(
                src_gpu,
                self.Ld,
                self.Ll,
                self.Lu,
                self.Ud,
                self.Ul,
                self.Uu,
                self.invT,
                adjoint,
            )
            if not return_virt:
                return cp.asnumpy(wv_gpu), None
            mat_gpu = cp.asarray(self._default_slowness_kernel(), dtype=cp.complex64)
            virt_gpu = mat_gpu[..., None] * wv_gpu
            return cp.asnumpy(wv_gpu), cp.asnumpy(virt_gpu)

        else:
            # CPU path: one-time splu + repeated solve
            if not hasattr(self, "_cpu_lu"):
                self._cpu_lu = spla.splu(self.HelmholtzEqn)

            # Fortran-order flatten
            SRC = np.asarray(src, dtype=np.complex64, order="F")
            rhs = SRC.reshape(Ny * Nx, K, order="F")

            # trans='N' → solve A x = b; trans='H' → solve Aᴴ x=b
            trans_flag = "H" if adjoint else "N"
            sol = self._cpu_lu.solve(rhs, trans=trans_flag)

            # Restore shape
            wv = sol.reshape((Ny, Nx, K), order="F")

            if not return_virt:
                return wv, None

            # Default slowness virtual source.
            mat = self._default_slowness_kernel()
            virt = mat[..., None] * wv

            return wv, virt
