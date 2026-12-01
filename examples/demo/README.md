# Chirpy demos

Follow the [standard Chirpy and Jupyter installation](../../README.md#installation),
then launch JupyterLab from the repository root:

```bash
jupyter lab examples/demo
```

For CPU execution, set `USE_GPU = False`. In notebooks 02 and 03 also set
`DEVICE_IDS = (None,)`.

Run notebook 01 first, followed by either reconstruction notebook:

| Notebook | Task |
| --- | --- |
| [01_time_domain_acquisition.ipynb](01_time_domain_acquisition.ipynb) | Load Phantom C, create the ring array, simulate measurements, and save the acquisition. |
| [02_time_domain_inversion.ipynb](02_time_domain_inversion.ipynb) | Choose parallel streaming or grouped source encoding; run low-frequency initialization, sound-speed CG, then joint CG. |
| [03_frequency_domain_inversion.ipynb](03_frequency_domain_inversion.ipynb) | Transform measurements with DTFT; run sound-speed CG, then joint CG at offset frequencies, with common source estimation. |

Notebook paths are relative to `examples/demo`. Their configuration cells contain
the grid, execution, and iteration settings. The default acquisition uses a
240 × 240 grid and 256 transmitters and receivers. For a shorter live run,
reduce `N_TX` in notebook 01; the array and receiver count stay the same.
Notebook 02 defaults to three updates per stage. Notebook 03 uses three updates
per frequency, with 50 kHz spacing and a 25 kHz offset for the joint stage.

The acquisition stores its source and physics settings, which both inversion
notebooks reuse. No measured-data files, water calibration, or `examples/paper`,
`examples/real`, or `examples/td_atten` modules are required.

The notebooks define geometry, operator, gradient, objective, and optimizer
explicitly. `chirpy.experimental` contains the current parallel TD workers and
batched FD interfaces, built on Chirpy's wave solvers and optimization modules.
It remains a staging namespace for these higher-level interfaces.

The TD demos select the Python k-Wave backend. Chirpy applies its fixed-reference
speed adapter in both acquisition and inversion; upstream k-wave-python does
not need to be edited. Existing C++ backend selection and custom-binary support
remain available through `WaveOperator`.
