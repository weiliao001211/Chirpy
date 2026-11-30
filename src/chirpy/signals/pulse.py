from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional
import numpy as np
import scipy.signal as sg


class Pulse(ABC):
    """Abstract interface for continuous-time pulses.

    Operators call `sample(dt, nt)` to obtain a discretized waveform once
    the time step `dt` and number of samples `nt` are known.
    """

    @abstractmethod
    def sample(self, dt: float, nt: int) -> np.ndarray:
        """Return a 1-D float32 waveform of shape (nt,)."""
        raise NotImplementedError

    # Convenience hook for logging/querying (optional)
    def center_frequency(self) -> Optional[float]:
        return None


# ---------------------- 1) Gaussian-modulated pulse (with carrier) ---------------------- #
@dataclass
class GaussianModulatedPulse(Pulse):
    """
    Gaussian-modulated sinusoidal pulse (matches `scipy.signal.gausspulse` semantics):

    - f0: carrier frequency (Hz)
    - frac_bw: fractional bandwidth (default defined at −6 dB)
    - amp: amplitude
    - bwr: bandwidth reference level in dB (negative), default −6 dB
    - tpr: time-band truncation level in dB (negative), used to pick the time window
    """

    f0: float = 1.0e6
    frac_bw: float = 0.75
    amp: float = 1.0
    bwr: float = -6.0
    tpr: float = -80.0

    def sample(self, dt: float, nt: int) -> np.ndarray:
        if sg is None:
            raise RuntimeError("GaussianModulatedPulse requires scipy.signal.")

        # Use gausspulse's cutoff to estimate a symmetric time window length
        tc = sg.gausspulse(
            "cutoff", fc=self.f0, bw=self.frac_bw, bwr=self.bwr, tpr=self.tpr
        )
        n_half = int(np.ceil(tc / dt))
        t = (np.arange(-n_half, n_half + 1, dtype=np.float32)) * dt
        w = self.amp * sg.gausspulse(
            t, fc=self.f0, bw=self.frac_bw, bwr=self.bwr
        ).astype(np.float32)

        # Write into a length-nt array (place the pulse at the beginning so energy appears early)
        y = np.zeros(nt, dtype=np.float32)
        n = min(nt, w.size)
        y[:n] = w[:n]
        return y

    def center_frequency(self) -> float:
        return self.f0


# ---------------------- 2) Baseband Gaussian pulse (no carrier) ---------------------- #
@dataclass
class GaussianPulse(Pulse):
    """
    Pure Gaussian envelope (no carrier):

    - sigma: time-domain standard deviation (s)
    - or fwhm: full-width at half-maximum (s); provide exactly one of these.
      If neither is given, defaults to a narrow pulse tied to the step size.
    - amp: amplitude
    """

    sigma: Optional[float] = None
    fwhm: Optional[float] = None
    amp: float = 1.0

    def _sigma(self, dt: float) -> float:
        if self.sigma is not None:
            return float(self.sigma)
        if self.fwhm is not None:
            # FWHM = 2*sqrt(2*ln2)*sigma
            return float(self.fwhm) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        # If unspecified, choose a narrow pulse relative to the step
        return 6.0 * dt / 6.0  # equivalent to sigma ≈ dt

    def sample(self, dt: float, nt: int) -> np.ndarray:
        sig = self._sigma(dt)
        # Truncate to ±3σ
        T = 3.0 * sig
        t = np.arange(-T, T + dt, dt, dtype=np.float32)
        w = (self.amp * np.exp(-0.5 * (t / sig) ** 2)).astype(np.float32)

        y = np.zeros(nt, dtype=np.float32)
        n = min(nt, w.size)
        y[:n] = w[:n]
        return y




# ---------------------- 3) Band-limited Ricker pulse ---------------------- #
@dataclass
class BandLimitedRickerPulse(Pulse):
    """
    Band-limited Ricker / Mexican-hat pulse.

    This first generates a standard Ricker wavelet, then applies a Gaussian
    band-pass filter in the frequency domain.

    - f0: target center frequency (Hz)
    - frac_bw: approximate fractional bandwidth of the Gaussian band-pass
               at −6 dB. For example, frac_bw=0.5 roughly means
               [0.75*f0, 1.25*f0].
    - amp: amplitude
    - t0_cycles: delay of the main pulse peak in cycles of f0
    - filter_floor_db: frequency-domain floor below which the band-pass is set to zero
    """

    f0: float = 1.0e6
    frac_bw: float = 0.5
    amp: float = 1.0
    t0_cycles: float = 3.0
    filter_floor_db: float = -80.0
    zero_mean: bool = True

    @staticmethod
    def _normalize(y: np.ndarray, amp: float, zero_mean: bool = True) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)

        if zero_mean:
            y = y - np.mean(y)

        m = np.max(np.abs(y))
        if m > 0.0:
            y = amp * y / m

        return y.astype(np.float32)

    def _raw_ricker(self, dt: float, nt: int) -> np.ndarray:
        t = np.arange(nt, dtype=np.float64) * dt
        t0 = self.t0_cycles / self.f0

        tau = t - t0
        pf = np.pi * self.f0 * tau

        y = (1.0 - 2.0 * pf * pf) * np.exp(-pf * pf)

        return self._normalize(y, amp=1.0, zero_mean=True)

    def sample(self, dt: float, nt: int) -> np.ndarray:
        # Use a padded FFT to reduce circular wrap-around after filtering.
        nfft = int(2 ** np.ceil(np.log2(max(4 * nt, nt + 1))))

        raw = np.zeros(nfft, dtype=np.float64)
        raw[:nt] = self._raw_ricker(dt, nt).astype(np.float64)

        freq = np.fft.rfftfreq(nfft, d=dt)

        bw = self.frac_bw * self.f0
        sigma_f = bw / (2.0 * np.sqrt(2.0 * np.log(2.0)))

        band = np.exp(-0.5 * ((freq - self.f0) / sigma_f) ** 2)

        # Strongly remove DC component.
        band[0] = 0.0

        if self.filter_floor_db is not None:
            floor = 10.0 ** (float(self.filter_floor_db) / 20.0)
            band[band < floor] = 0.0

        raw_f = np.fft.rfft(raw)
        filt_f = raw_f * band

        y_long = np.fft.irfft(filt_f, n=nfft)
        y = y_long[:nt]

        return self._normalize(y, amp=self.amp, zero_mean=self.zero_mean)

    def center_frequency(self) -> float:
        return self.f0


# ---------------------- 4) Tone burst pulse ---------------------- #
@dataclass
class ToneBurstPulse(Pulse):
    """
    Finite-cycle tone burst.

    Default is 5 cycles, matching a common ultrasound excitation form.

    - f0: tone frequency (Hz)
    - num_cycles: number of sinusoidal cycles, default 5
    - amp: amplitude
    - window: currently supports 'hann' or 'rect'
    """

    f0: float = 1.0e6
    num_cycles: int = 5
    amp: float = 1.0
    window: str = "hann"
    zero_mean: bool = True

    @staticmethod
    def _normalize(y: np.ndarray, amp: float, zero_mean: bool = True) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)

        if zero_mean:
            y = y - np.mean(y)

        m = np.max(np.abs(y))
        if m > 0.0:
            y = amp * y / m

        return y.astype(np.float32)

    def sample(self, dt: float, nt: int) -> np.ndarray:
        y = np.zeros(nt, dtype=np.float64)

        n_active = int(np.round(float(self.num_cycles) / self.f0 / dt))
        n_active = max(n_active, 4)
        n_active = min(n_active, nt)

        t = np.arange(n_active, dtype=np.float64) * dt

        carrier = np.sin(2.0 * np.pi * self.f0 * t)

        window_name = str(self.window).lower()

        if window_name in ("hann", "hanning"):
            win = np.hanning(n_active)
        elif window_name in ("rect", "rectangle", "boxcar", "none"):
            win = np.ones(n_active, dtype=np.float64)
        else:
            raise ValueError(
                "ToneBurstPulse.window must be 'hann' or 'rect'. "
                f"Got {self.window!r}."
            )

        y[:n_active] = carrier * win

        return self._normalize(y, amp=self.amp, zero_mean=self.zero_mean)

    def center_frequency(self) -> float:
        return self.f0
