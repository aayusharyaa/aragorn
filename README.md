# ARAGORN

**A**strophysical **R**adiative transfer for **A**rbitrary **G**eometries with **O**pacities and **R**adioactivity in **N**LTE

ARAGORN is a modular, hardware-portable, GPU-accelerated NLTE radiative transfer code for **kilonovae** and **supernovae**. I made it because I wanted to be able to toggle different physics modes and see their influence on the spectra. I felt this was a great way of being able to attribute features to specific physical processes. Doing so can otherwise be difficult for expensive simulations. 

## Design Choices

- Most of ARAGORN will do deterministic ray tracing, which turns out to be computationally cheaper in 1D and 2D and eliminates Monte Carlo noise. The gamma-ray transport is deliberately kept Monte Carlo.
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
conda create -n aragorn -c conda-forge python=3.13 cmake ninja
conda activate aragorn
```
For Apple Silicon MacOS users, there is support for OpenMP CPU parallelization only (Apple Silicon GPUs lack `float64` hardware support), so please also add `llvm-openmp` to the conda installation.

Installation for the development version can be done using the following, which takes care of remaining dependencies
```bash
pip install -e ".[dev]"
pytest
```
Please do run the `pytest` because it will check if the build was successful for your hardware (and the numbers are correct within e.g. $10^{-12}$). If you are running on AMD GPUs, this will check if the JAX + ROCm versions mixed well, because some `jax` versions are known to have computational errors (e.g. see [this blog](https://epicure-hpc.eu/2026/07/09/getting-jax-on-amd-optimising-hybrid-md-simulations-lumi/) about JAX on LUMI).

- By default, `CMakeLists.txt` builds with the CPU `openmp` backend. On a GPU cluster (or when cross-compiling on a CPU login node), pass the backend and target GPU architecture via `CMAKE_ARGS`, e.g.

```bash
CMAKE_ARGS="-DARAGORN_BACKEND=cuda -DARAGORN_GPU_ARCH=BLACKWELL100" pip install -e ".[dev]"
```
- If you are trying to install this in a Singularity container which already has a `ROCm` jax installed with specific requirements for the hardware, add `--no-build-isolation --no-deps` to the `pip install -e` command to avoid conflicts, and make sure you have `scikit-build-core` and `nanobind` on the cluster environment.

## Contributors

- Aayush Arya (Niels Bohr Institute, University of Copenhagen)

Most of what I understand about radiative transfer, I learnt from Stuart Sim. There are several ideas I adopted from existing codes such as [ARTIS](https://github.com/artis-mcrt/artis) and the wisdom they acquired. Most of the atomic data for light elements is from [carsus-data-cmfgen](https://github.com/tardis-sn/carsus-data-cmfgen), which is a mirror of the CMFGEN atomic data [(Hillier 2011)](https://scixplorer.org/abs/2011Ap%26SS.336...87H/abstract) maintained by John on [his webpage](https://sites.pitt.edu/~hillier/web/CMFGEN.htm).

Therefore, while it may give the impression that this code was the work of one person, I am indebted to those who compiled these atomic datasets and maintained the finest radiative transfer codes publicly.

Mistakes should be blamed on Aayush, of course.

## License
BSD 3-Clause License (see [LICENSE](LICENSE)).
