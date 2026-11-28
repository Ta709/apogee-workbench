# Apogee Workbench

> **Independent project disclaimer:** Apogee Workbench is an independent open-source C++20 trajectory design and 3D orbital mechanics workbench inspired by NASA's Copernicus architecture. It is **not affiliated with, endorsed by, or sponsored by NASA**. NASA and Copernicus names are used only for descriptive, nominative reference.

Apogee Workbench is a native spacecraft trajectory workbench built with C++20, OpenGL 4.5, Dear ImGui, and ImPlot. It uses strict SI units internally (`m`, `kg`, `s`, `rad`, `N`) and converts to display units only at the UI boundary. Mission data is persisted as JSON.

## Features

- **Propagation & integrators**: Dormand–Prince 5(4) (`dopri54`) and Prince–Dormand 7(8) (`pd78`) adaptive integrators.
- **Physics models**: point-mass gravity, J2, zonal J2–J4, configurable gravity, exponential/US76 drag, cannonball SRP with cylindrical eclipse shadow, and Earth–Moon CR3BP dynamics.
- **Frames & ephemeris**: J2000/Earth-fixed transforms via IAU-76/FK5 precession+nutation engineering approximation; JPL approximate Kepler elements (1800–2050) for Sun/Earth/Moon/Mars/Venus/Jupiter.
- **Solvers**: Izzo-style Lambert solver, multi-rev porkchop grid evaluation, and differential-correction targeter with iteration history.
- **Workbench UI**: NASA Copernicus-inspired 4-pane Dear ImGui layout, OpenGL 4.5 reverse-Z 3D viewport with arcball camera, inertial/CR3BP display lock, trajectory markers, Δv vectors, async mission execution, clickable porkchop heatmap, and live targeter convergence plot.
- **Verification**: Catch2 tests run through CTest.

## Quick Start (Linux / WSL2)

### Dependencies (Ubuntu/Debian)

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build pkg-config \
  libglfw3-dev libgl1-mesa-dev libxrandr-dev libxinerama-dev libxcursor-dev libxi-dev
```

### Build and test

```bash
git clone https://github.com/<your-org>/Apogee-Workbench.git
cd Apogee-Workbench
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Run

```bash
./build/apps/workbench/workbench
```

On Windows/WSL2, run the binary from a WSL shell with WSLg or an X server available.

## Architecture Overview

```text
apps/workbench/     Native ImGui/OpenGL workbench
libs/astro_core/    Units, frames, dynamics, ephemeris, integrators, mission execution
libs/solvers/       Lambert, porkchop grid, differential corrector, shooting utilities
tests/verification/ Catch2 verification tests
docs/               User guide PDF
```

For engineering details, see [ARCHITECTURE.md](ARCHITECTURE.md).

## User Guide

See [`docs/Apogee_Workbench_User_Guide.pdf`](docs/Apogee_Workbench_User_Guide.pdf).

## Licensing & Attribution

- Apogee Workbench source is licensed under [Apache License 2.0](LICENSE).
- See [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for NASA GMAT attribution and third-party dependency licenses.
- NASA GMAT is Apache-2.0 software; GMAT license text used for attribution is included in [`LICENSES/GMAT-APACHE-2.0.txt`](LICENSES/GMAT-APACHE-2.0.txt).

## Scope / Limitations

- Ephemeris is JPL approximate Kepler elements (1800–2050), not VSOP87/DE.
- Earth orientation is an engineering approximation (no UT1-UTC/EOP/polar motion).
- Targeter is a bounded single-variable secant correction over the previous adjustable segment.
- This repository intentionally contains no GMAT binaries, no NASA Copernicus binaries/source/IDECK files, and no generated build artifacts.
