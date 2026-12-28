# ARAGORN

**A**strophysical **R**adiative transfer for **A**rbitrary **G**eometries with **O**pacities and **R**adioactivity in **N**LTE

ARAGORN is a modular, hardware-portable, GPU-accelerated NLTE radiative transfer code for **kilonovae** and **supernovae**. I made it because I wanted to be able to toggle different physics modes and their influence on the spectra. I felt this was a great way of being able to attribute features to specific physical processes. Doing so can otherwise be difficult for expensive simulations. 

## Design Choices

- Most of ARAGORN will do deterministic ray tracing, which turns out to be computationally cheaper and eliminates Monte Carlo noise in 1D and 2D. The gamma-ray transport is deliberately kept Monte Carlo.
- GPU-parallelized using JAX, with the Monte Carlo gamma-ray transport written in C++20/Kokkos. This keeps the simplicity of Python (understood by most astronomers), and gives the hardware portability I wanted to preserve. Because XLA handles the backend translation, the same ARAGORN code can then run on LUMI (AMD GPUs) and DeiC Interactive HPC (Nvidia).
- Toggle physics
  - hard shell photosphere/inner boundary (`lightbulb` vs. `no-inner-boundary`)
  - prescribed $J_\nu$ as a dilute blackbody vs. self-consistent $J_\nu$ with accelerated lambda iteration.

## Features in development

- time-dependent, light-travel time effects with Milne retarded time geometry.
- gamma-ray transport
  - $^{56}$Ni and $^{56}$Co decay
  - r-process radioactivity

## Installation (Development)

I recommend creating a separate conda environment

```bash
conda create -n aragorn -c conda-forge python=3.13 numpy scipy h5py astropy pytest ruff
conda activate aragorn
pip install jax equinox
```
Installation for the development version can be done using
```bash
pip install -e ".[dev]" --no-build-isolation
pytest
```

## Contributors

- Aayush Arya (Niels Bohr Institute, University of Copenhagen)

Most of what I understand about radiative transfer, I learnt from Stuart Sim. There are several ideas I adopted from existing codes such as [ARTIS](https://github.com/artis-mcrt/artis) and the wisdom they acquired. Most of the atomic data for light elements is from the compilation from [carsus-data-cmfgen](https://github.com/tardis-sn/carsus-data-cmfgen).

Therefore, while it may give the impression that this code was the work of one person, I am indebted to those who compiled these atomic datasets and maintained the finest radiative transfer codes publicly.
 

## License
BSD 3-Clause License (see [LICENSE](LICENSE)).
