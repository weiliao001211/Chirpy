"""Single-Tx forward simulation through a Gaussian sound-speed blob.

Run: python examples/blob_forward_simulation.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from chirpy.geometry import ImageGrid2D, TransducerArray2D, GeometryConfigurator
from chirpy.optimization.operator import WaveOperator
from chirpy.signals import GaussianModulatedPulse
from chirpy.utils.progress import Progress


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs/blob_forward_simulation"
USE_GPU = False
N_GRID = 240
DX = 1e-3
N_RX = 256
TX_ID = 0


def main():
    grid = ImageGrid2D(nx=N_GRID, ny=N_GRID, dx=DX, dy=DX)
    X, Y = grid.meshgrid()
    c = 1500.0 + 100.0 * np.exp(-(X**2 + Y**2) / (2 * (20e-3)**2))

    array = TransducerArray2D.from_ring_array_2D(
        grid=grid, r=110e-3, n=N_RX, snap_to_grid=True,
    )
    array.is_tx[:] = False
    array.is_tx[TX_ID] = True
    geometry = GeometryConfigurator(grid, array)
    geometry.configure_acceptance(delta=-1)

    forward = WaveOperator(
        geom_config=geometry,
        pulse=GaussianModulatedPulse(f0=0.3e6, frac_bw=0.8, amp=1.0),
        medium_params=dict(sound_speed=c, sound_speed_ref=1500.0),
        record_time=260e-6, c_ref=1500.0, cfl=0.2,
        pml_size=12, pml_alpha=2.0,
        kwave_backend="python", use_gpu=USE_GPU,
        use_encoding=False, record_full_wf=False,
        progress=Progress(),
    )
    observations = forward.simulate()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    observations.save(OUTPUT_DIR / "data.npz")

    pulse = forward.pulse[0]
    shot = observations.array[0]
    t = observations.time * 1e6
    rx = (TX_ID + N_RX // 2) % N_RX
    vmax = np.percentile(np.abs(shot), 99)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    axes[0].plot(t, pulse)
    axes[0].set(title="Source pulse", xlabel="Time (µs)", ylabel="Amplitude")
    axes[0].set_xlim(0, 40)

    axes[1].imshow(
        shot.T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
        extent=[-.5, N_RX-.5, t[-1], t[0]],
    )
    axes[1].set(title=f"Tx {TX_ID}: received data", xlabel="Rx ID", ylabel="Time (µs)")

    axes[2].plot(t, shot[rx])
    axes[2].set(title=f"Tx {TX_ID} → Rx {rx}", xlabel="Time (µs)", ylabel="Pressure")
    axes[2].set_xlim(100, 200)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "forward.png", dpi=160)
    print(f"Saved data and plots to {OUTPUT_DIR}")
    plt.show()


if __name__ == "__main__":
    main()
