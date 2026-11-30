# Demo phantom

`phantom_c_0p5mm.npz` contains the sound-speed and attenuation maps used by the
three notebooks in `examples/demo`. Each notebook uses `ImageData.downsample_to`
to sample the maps onto its grid. The archive also contains the physical axes,
domain mask, attenuation exponent, and array-order metadata.

Source: Li et al., 2D acoustic numerical breast phantoms,
[doi:10.13012/B2IDB-5648161_V1](https://doi.org/10.13012/B2IDB-5648161_V1),
phantom `B535607801`, distributed under CC BY. Export details and attribution
are recorded in `phantom_c.json`. The fat sound speed has not been lowered.

Generated acquisitions and reconstruction records are written to
`data/pc_240_256tx/`, which is ignored by Git.
