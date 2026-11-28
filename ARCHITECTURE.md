# MyCopernicus — Architecture and Build Plan

**Status:** Initial implementation architecture  
**Project root:** `C:\Users\comp\CODE\MyCopernicus`  
**Research/toolchain inspection:** 2026-11-28

## 1. Product intent and fidelity boundaries

MyCopernicus is a native C++20 engineering workbench inspired by the *workflow* of NASA's Copernicus: define a trajectory as an editable sequence of segments, propagate and target the resulting trajectory, inspect numerical convergence and telemetry, visualize the mission in 3D, and persist the mission as a portable JSON document. It is not NASA software, does not claim compatibility with Copernicus mission files, and must not imply NASA endorsement.

NASA's public overview describes Copernicus as a generalized spacecraft trajectory design and optimization system spanning planet/moon-centered, libration-point, planet-moon, interplanetary, asteroid, and comet missions. It explicitly mentions finite-burn modeling, CR3BP propagation, shadow/eclipse model upgrades, and reference-frame features in its release history. These are sound design cues for a general-purpose tool, not evidence that this independent application already implements equivalent fidelity. See [Research notes](#15-research-notes).

Numerical fidelity is a contract, not a marketing adjective. Each model/provider must declare its equations, constants/data source, supported epoch range, frame, time scale, assumptions, and validation tolerance. An analytical ephemeris or atmosphere model is labeled by its actual fidelity. Do not silently substitute a lower-fidelity model when a requested model/data set is unavailable. The UI and mission file must expose that choice.

No bundled mission, sample trajectory, or demo simulation is loaded at startup. The workspace opens blank and user-editable. Test fixtures belong only in `tests/verification` and are never linked into the workbench executable.

## 2. Environment discovery and selected toolchain

The project directory was empty at inspection. Non-destructive checks found:

| Capability | Finding |
|---|---|
| C++ compiler | MSYS2 UCRT64 `g++.exe`, GCC 15.2.0 (`C:\msys64\ucrt64\bin\g++.exe`) |
| C compiler | MSYS2 UCRT64 `gcc.exe`, GCC 15.2.0 (`C:\msys64\ucrt64\bin\gcc.exe`) |
| Build generator | Ninja 1.13.2 (`C:\Users\comp\AppData\Local\Microsoft\WinGet\Links\ninja.exe`) |
| CMake | 4.4.4 (`C:\Program Files\CMake\bin\cmake.exe`) |
| Other build tools | `mingw32-make` 4.4.1 is present; `msbuild` is not on PATH |
| MSVC / LLVM | `cl.exe`, `clang++`, and `vswhere.exe` were not found in the probed PATH/common install locations |
| Package managers | `vcpkg` and `conan` not found on PATH or in the probed locations |
| Local libraries | GLFW 3.4 is installed under `C:\msys64\ucrt64`; Eigen3, GLAD, Dear ImGui, ImPlot, nlohmann/json, and Catch2 were not found in the inspected package/cache locations |
| OpenGL/SDK | Windows SDK 10.0.18362.0 headers include `um\gl\GL.h` and x64 `OpenGL32.Lib`; MSYS2 UCRT64 has `GL/gl.h` and GLFW. The renderer still requires a modern OpenGL driver/context and runtime loader. |

**Selected configuration:** Ninja + MSYS2 UCRT64 GCC 15.2.0. This is the fastest already-installed path identified that has both a C++20 compiler and Ninja, and it matches the local GLFW binary. Do not mix MSVC and MinGW libraries. `vcvarsall.bat` initialization is not applicable to this selection.

Exact configure/build/test commands (run from project root in PowerShell):

```powershell
cmake -S . -B build -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_C_COMPILER=C:/msys64/ucrt64/bin/gcc.exe `
  -DCMAKE_CXX_COMPILER=C:/msys64/ucrt64/bin/g++.exe `
  -DCMAKE_PREFIX_PATH=C:/msys64/ucrt64
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

For debugging, use a separate `build-debug` directory and configure with `-DCMAKE_BUILD_TYPE=Debug`. Never reuse one CMake build directory with a different compiler/generator. If CMake cannot resolve the local GLFW config from `CMAKE_PREFIX_PATH`, diagnose the package config under `C:\msys64\ucrt64\lib\cmake\glfw3` before falling back to FetchContent.

## 3. Repository layout and CMake target graph

```text
MyCopernicus/
├── CMakeLists.txt                  # options, compiler policy, dependency setup, top-level graph
├── CMakePresets.json               # reproducible Ninja/UCRT64 release and debug presets
├── ARCHITECTURE.md
├── cmake/                          # warnings, dependency adapters, platform helpers
├── libs/
│   ├── astro_core/                 # units, constants, time, frames, ephemerides, force models,
│   │   ├── include/mycopernicus/astro/
│   │   ├── src/
│   │   └── CMakeLists.txt
│   └── solvers/                    # Lambert, shooting correction, porkchop evaluation
│       ├── include/mycopernicus/solvers/
│       ├── src/
│       └── CMakeLists.txt
├── apps/
│   └── workbench/                  # native GLFW/OpenGL + Dear ImGui/ImPlot app
│       ├── include/mycopernicus/ui/
│       ├── src/
│       └── CMakeLists.txt
└── tests/
    └── verification/               # Catch2-only backend verification targets/fixtures
        ├── data/                   # deterministic, documented test inputs; never app defaults
        └── CMakeLists.txt
```

Public target boundaries:

- `mycopernicus_astro_core`: Eigen3, no UI, no JSON/UI rendering assumptions.
- `mycopernicus_solvers`: depends on `astro_core` and Eigen3; does not depend on the workbench.
- `mycopernicus_workbench`: depends on core/solvers and presentation libraries; sole owner of display-unit conversion and rendering.
- `mycopernicus_verification`: Catch2 tests against core/solvers; Catch2 is not a dependency of the application target.

Use CMake target-scoped include paths, compile features (`cxx_std_20`), and dependencies. Keep third-party warnings out of project warning policy. Enable CTest and tests by default for developer builds, but support `-DMYCOPERNICUS_BUILD_TESTS=OFF` for an application-only package. The app must remain buildable without fetching test-only Catch2 when tests are disabled.

## 4. Dependency policy

Use discovered local dependencies first; otherwise fetch pinned, reviewed upstream tags/commits with CMake `FetchContent` and record their license notices. Avoid unpinned `main`/`master` dependencies in reproducible configurations.

| Dependency | Use | Resolution |
|---|---|---|
| Eigen3 | vectors, matrices, QR/SVD | local package if present, otherwise FetchContent tag `3.4.0` |
| GLFW | window/context/input | use local MSYS2 UCRT64 CMake package first (observed 3.4); FetchContent tag `3.4` fallback |
| GLAD | OpenGL function loading | FetchContent tag `v2.0.8`, generate OpenGL 4.5 core loader |
| Dear ImGui | native controls/docking | FetchContent pinned docking commit `144727fad6ded3055d388dadc4072c9c25ee1891`; compile GLFW/OpenGL3 backends into the app target |
| ImPlot | telemetry and convergence plots | FetchContent tag `v1.1` (compatible with Dear ImGui 1.93); compile into app only |
| nlohmann/json | mission-file persistence | local package if present, otherwise FetchContent tag `v3.12.0` |
| Catch2 | backend tests | test-only FetchContent tag `v3.16.1` |

`FetchContent` is a network dependency. A configure step that cannot reach the upstream source must fail clearly; it must not generate fake third-party headers or silently build reduced physics/UI. A later packaging/release plan should vendor an audited dependency lock/cache and include third-party licenses.

## 5. Numeric, unit, time, and state contracts

All physics, solver, propagation, and persistence values use SI internally: metres, kilograms, seconds, radians, newtons, and derived SI units. Provide distinct lightweight types (`Meters`, `Kilograms`, `Seconds`, `Radians`, `Newtons`, `MetersPerSecond`, `MetersPerSecondSquared`, `GravitationalParameter`) and explicit constructors/operators. Prevent accidental addition of unlike dimensions. Eigen vectors/matrices carry SI values but API names and signatures must make the dimensions clear. Display conversions (`km`, `deg`, `AU`, `days`) occur only in UI/view-model formatting and parsing.

Use a documented continuous time representation (TDB/ET for ephemerides and propagation inputs where required), with UTC/TT/TDB conversion isolated behind a time service. Do not represent an epoch as an ambiguous local timestamp. Each epoch identifies its time scale. Avoid loss of significant digits by storing epoch as integer/floating split or a high-precision day-plus-fraction representation; integration independent variable is elapsed SI seconds from a nearby reference epoch.

`CartesianState` includes epoch, origin/center, frame, position, velocity, and spacecraft mass. A state may only be combined with another state in a matching epoch/frame/origin unless an explicit transform is applied. Mass must remain positive. Define osculating-element singularity conventions (circular/equatorial cases) and report undefined elements explicitly rather than emitting NaNs.

Centralize body constants (GM, mean/equatorial radii, J2/J3/J4 where defined, rotation parameters, mass ratios) in a versioned catalog. Record source/version per body. Constants are not copied ad hoc into UI or solver code.

## 6. Coordinate frames and ephemeris interfaces

Represent a transform as a time-tagged rigid transform with rotation and (where needed) origin position/velocity. Document direction conventions in type names (`fromFrame`, `toFrame`) and test round trips and orthogonality. Implement frame services for J2000/ICRF-compatible inertial, Earth-fixed (with stated Earth orientation model), RTN/LVLH, heliocentric ecliptic, and Earth-Moon rotating synodic coordinates. RTN construction handles radial/angular-momentum degeneracy explicitly. Frame names must not imply a higher IAU model than actually implemented.

Ephemerides are provider interfaces returning body state in a declared origin, frame, and time scale. The built-in analytic model must identify its reference and valid date range and be labelled low precision; a future SPICE/kernel provider can be added without changing integrator contracts. Do not label a truncated analytic model “JPL high precision.” Keep planetary and lunar position/velocity consistent at one epoch and make out-of-range behavior explicit.

## 7. Propagation and force-model architecture

A propagation request is immutable and includes the initial state, start/end epoch, dynamics configuration, integrator settings, output sampling policy, and termination events. The derivative function composes selectable force models over the same state and epoch. Initial supported force models are central point mass, configured third-body point masses, supported zonal gravity in a declared body-fixed frame, atmosphere/drag models with provenance and validity limits, cannonball SRP with specified shadow geometry, and finite thrust with mass flow. Unsupported combinations/inputs must be rejected during validation.

Use embedded adaptive Runge–Kutta methods (Dormand–Prince 5(4) and an explicitly documented 7/8 pair). Define local error norm/scaling, absolute/relative tolerances, min/max steps, rejection limits, dense output, FSAL reuse rules, and singularity/step-underflow handling. Do not equate a tolerance setting with guaranteed global error. Event functions are bracketed on accepted dense-output intervals and located with a robust bracketed root finder; event direction, hysteresis, and coincident-event ordering are part of the API. Include periapsis/apoapsis, altitude, SOI, and eclipse events only with the required body/ephemeris and shadow-model inputs.

Propagation results include accepted/rejected step statistics, tolerances/model identifiers, event records, warnings, and sampled state data. Rendering decimation is separate from integration output and never feeds back into the solution.

## 8. Mission data model and JSON persistence

A `Mission` has a schema version, metadata, model/data references, spacecraft/propulsion definitions, and a validated directed acyclic segment graph. Nodes use stable IDs and typed payloads: initial state; propagation; impulsive maneuver (frame and component convention explicit, with rocket-equation mass depletion); finite burn (thrust magnitude/direction law, engine Isp, start/stop conditions, and integrated mass flow); and targeting/solver configuration. A graph may branch; topological evaluation resolves parent results deterministically. Detect cycles, missing parents, ambiguous state inheritance, invalid frames, invalid mass, and unknown segment types before computation.

Persist user inputs and solver/model configuration, not transient viewport state unless explicitly marked as UI preferences. Add schema migrations, strict validation, actionable JSON parse errors with path/line/column, atomic save (temporary sibling then replace), and clear dirty-state semantics for `New`, `Open`, `Save`, and `Save As`. Unknown future schema versions are rejected without destructive rewrite. No implicit default trajectory is serialized on a new mission.

## 9. Solver interfaces

The Lambert API takes endpoint position vectors, flight time, central-body GM, direction/branch, and revolution count. Results identify the solution branch, endpoint velocities, convergence status, and residual. Validate zero- and multi-revolution behavior and singular/near-collinear inputs. Porkchop calculations are pure evaluations over explicit departure/arrival grids and ephemeris model settings. Parallelize independent cells using a bounded worker pool; cancellation and deterministic cell indexing must be supported.

The differential corrector operates over an explicit decision vector and residual/constraint vector. Provide scaling, bounds, finite-difference perturbation policy, QR/SVD linear solve, trust/step control, iteration cap, convergence criteria, rank/conditioning diagnostics, cancellation, and a complete per-iteration history. Shooting targets are adapters over the propagation/segment evaluator; no hidden model changes between residual samples. An unsuccessful solve returns the best-known iterate and diagnostics, never a success-shaped placeholder.

## 10. Background work and concurrency

The UI thread owns mutable editor/view state. Long propagation, porkchop grids, and correction solves run on background workers (`std::jthread`) consuming a thread-safe queue. A job has a monotonic ID, mission revision, kind, immutable input snapshot, `std::stop_source`/`std::stop_token`, and progress/result/error channel. Cancellation is cooperative at integration steps, solver iterations, and grid-cell boundaries. Shutdown requests stop and joins workers before destroying shared data or the GL context.

Worker messages are value types: `SubmitJob`, `CancelJob`, `JobProgress`, `JobCompleted`, `JobFailed`, and `JobCancelled`. Every update carries job ID and input revision. The UI discards stale results, bounds/coalesces progress updates, and never accesses ImGui/OpenGL objects from a worker. Queue operations and result ownership are documented; no callbacks retain references to editor-owned memory.

## 11. Native UI and rendering

Use GLFW, OpenGL core profile, GLAD, Dear ImGui docking, and ImPlot; no HTML, JavaScript, or WebView. Require a modern context and fail with a visible diagnostic if the driver cannot provide it. Reverse-Z needs a floating-point depth buffer, reversed projection, `glClearDepth(0)`, `GL_GREATER`, and supported clip-control semantics; verify `GL_ARB_clip_control`/OpenGL 4.5 at runtime. Reverse-Z is not a substitute for coordinate rebasing: keep simulation positions in double precision, subtract a camera-relative origin on CPU, and send bounded local coordinates to the GPU.

The workspace layout is a clean blank mission editor with a file/menu toolbar, segment sequence/tree editor, 3D viewport, timeline/playback controls, telemetry/state inspector, solver/convergence pane, and porkchop/plot pane. Provide keyboard navigation, visible focus/selection, labelled controls, non-color-only status cues, units on axes/values, hover details, and empty/error/loading states. Use a restrained dark palette (base `#0B0F19`, semantic cyan/amber/magenta), readable monospace/tabular numeric telemetry, and semantic colors that remain distinguishable without color alone.

The 3D view supports inertial/rotating frame selection, orbital polyline display, body/vehicle markers, maneuver vectors, apsides, and eclipse visualization where corresponding solution data exists. Scene geometry is view-only and must not be used as the source of physical state. Timeline time-warp and scrubbing interpolate or select already-computed output samples; they do not numerically step the physics on the render thread. Target less than 16.7 ms per frame on declared reference hardware, with expensive calculations outside the UI thread and plot/trajectory decimation where needed.

## 12. Verification strategy and acceptance gates

Use Catch2 tests only in `tests/verification`. Every case names its model assumptions, epoch/time scale, units, expected value/reference, and error metric. Keep deterministic fixtures and benchmark inputs there; they must never appear as an application default or be linked into the app.

Required verification layers:

1. **Types/constants/time:** unit conversion round trips, dimensional API compile checks, constant source checks, time-scale conversions and epoch arithmetic.
2. **Frames:** orthogonality/determinant, inverse round trips, RTN geometry and singularity reporting, rotating-frame state transformation including transport velocity.
3. **Ephemerides:** documented reference epochs/vectors and provider date-range behavior; model label and units are asserted.
4. **Integrator:** method convergence order; tolerance tightening; forward/backward reversibility where applicable; step rejection/FSAL rules; event-time convergence against analytic Kepler cases.
5. **Two-body propagation:** compare with universal-variable/Kepler reference; measure specific-energy and angular-momentum relative drift over 50 orbits at stated settings. The `<1e-12` target is a test acceptance target for a selected double-precision two-body setup, not an unconditional promise for all force models/events.
6. **Forces/segments:** central gravity, third-body acceleration, zonal acceleration, drag/SRP configuration, shadow continuity, impulse frame transforms and Tsiolkovsky mass ratio, finite-burn mass integration, event crossing, DAG validation/branch inheritance.
7. **Solvers:** circular-Hohmann Δv against closed form, Lambert endpoint position/velocity residuals and known two-body transfer benchmark, multi-revolution branch classification, finite-difference sensitivity checks, differential-correction residual convergence and non-convergence reporting.
8. **Persistence/concurrency:** JSON round trip and schema failures; atomic save error behavior; cancellation and stale-revision result rejection; deterministic result ordering for parallel porkchop evaluation.
9. **UI smoke checks:** clean startup contains no mission nodes or synthetic trajectory; menu commands and panel empty states work; viewport handles missing GL features gracefully. UI tests do not masquerade as physics verification.

A test suite passing means the assertions and model conditions listed by the tests passed; it does not certify flight-worthiness or JPL/SPICE-level accuracy. Record known limitations and numerical baseline changes in test output/release notes.

## 13. Implementation sequencing

1. Freeze this architecture and confirm the detected toolchain.
2. Establish root CMake/dependency policy and the stable core types/API contracts.
3. Implement `astro_core` and its analytic verification tests.
4. Implement Lambert and correction/optimization using the core contracts.
5. Implement the native blank-slate UI against real mission/solver APIs; keep rendering independent from physics internals.
6. Integrate, configure with the exact command above, build Release, run CTest, and fix failures. Report any dependency/network or driver limitation rather than claiming success.

## 14. Risks and explicit caveats

- This is a substantial engineering application. “Production-grade” requires domain review, validated reference data, platform/hardware coverage, packaging, diagnostics, and long-duration regression beyond a successful local compile.
- User-specified `<1e-12` relative conservation over 50 orbits is sensitive to integrator, tolerances, state scale, event handling, and error metric; make it a named benchmark with a documented setup, not a universal numerical guarantee.
- Precession/nutation, drag, SRP eclipses, and analytic planetary/lunar ephemerides have model/data fidelity limits. Keep these limits visible and support a future higher-fidelity provider rather than overstate accuracy.
- OpenGL 4.5/clip-control support depends on the system GPU driver. Windows' system OpenGL import library alone does not provide modern functions; GLAD loads them at runtime.
- FetchContent needs network access on first configure unless dependencies are already cached. Dependency pinning and license inclusion are release requirements.

## 15. Research notes

Research question: identify the public scope and design cues for a Copernicus-inspired independent workbench without claiming access to NASA's private code or user guide. The NASA public product page says Copernicus is a generalized trajectory design/optimization tool for planet/moon-centered, libration-point, planet-moon, interplanetary, asteroid/comet work; its release history references finite burns, CR3BP, eclipses, rotating frames, GUI improvements, and Python API work. The product page's “latest news” and “current version” sections report inconsistent version numbers at retrieval, so this architecture does not repeat a current release claim.

| Source | Used for | Retrieved |
|---|---|---|
| [NASA — Copernicus Trajectory Design and Optimization System](https://www.nasa.gov/general/copernicus/) | Publicly stated problem scope, selected feature/history cues, project references | 2026-11-28 |
| [NASA Software Catalog — Copernicus request page](https://software.nasa.gov/software/MSC-26673-1) | Official distribution/request route; not used to infer implementation internals | 2026-11-28 |

The available web-search integration returned HTTP 402 for general searches during this research pass. The NASA page was directly retrievable and is the primary source used here; detailed internal UI behavior or numerical implementation choices are treated as independent product requirements, not verified claims about Copernicus internals.

## 16. Current implementation status and native WSL2 build

**Verified environment:** Ubuntu 24.04 WSL2 with WSLg (`DISPLAY=:0`, `WAYLAND_DISPLAY=wayland-0`), GCC 13.3.0, CMake 3.28.3, Ninja 1.11.1, system GLFW 3.3.10, Mesa/OpenGL development libraries, and Python GLAD dependencies. The Linux build uses native ext4 at `~/projects/MyCopernicus`; Windows-generated `build/` and `CMakeFiles/` are excluded from source sync.

Linux configure/build/test commands:

```bash
cd ~/projects/MyCopernicus
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

The `linux-release` CMake preset provides the same configuration. `glfw3` and OpenGL are resolved from Ubuntu system packages; Eigen, nlohmann/json, GLAD, Dear ImGui docking, ImPlot, and Catch2 use pinned FetchContent sources when no system package is found.

This revision is an explicitly scoped first implementation, not the full feature set in the original specification:

- **Core implemented:** SI-tagged scalar types/state contracts; a narrow validated subset of requested transforms; a circular-orbit analytic ephemeris for Earth/Moon only; central point-mass, fixed third-body, J2, and constant inertial thrust models; adaptive Dormand–Prince 5(4) with FSAL/event root refinement; initial/propagate/impulse JSON DAG types and atomic persistence.
- **Core not implemented:** RK78, dense output, time-scale conversion service, planetary VSOP87/JPL ephemerides, precession/nutation, US76/drag, SRP/eclipses, J3/J4, CR3BP dynamics, finite-burn mission segments, graph evaluator, schema migration.
- **Solvers implemented:** point-mass Izzo/Lancaster–Blanchard Lambert roots including multi-revolution branches, bounded/cancellable porkchop evaluation, and scaled finite-difference shooting/correction primitives. Mission-linked targeting objectives are not wired into the workbench.
- **Workbench implemented:** blank native GLFW/OpenGL + Dear ImGui/ImPlot shell, JSON mission operations, editable sequence/inspector, and background real DP5(4) point-mass propagation. Its current trajectory view is a 2D XY projection, not the specified interactive 3D viewport; impulse/finite-burn/targeter execution, porkchop UI, camera/frame-lock, timeline playback, and production-grade job cancellation are not complete. 60 fps has not been measured on reference hardware.
- **Verification:** backend Catch2 checks exercise only implemented equations and declared tolerances. The integrated Ubuntu 24.04 WSL2 Release build completed with GCC 13.3.0 and Ninja 1.11.1. CTest passed 13/13, including the 50-orbit energy and angular-momentum relative-error assertions `<1e-12`, closed-form Hohmann values, circular Lambert closure, corrector convergence, and workbench mission JSON round-trip.
- **WSLg smoke test:** a visible 1440×920 window titled `MyCopernicus Workbench` was observed under Mesa OpenGL 4.5 (llvmpipe software rendering). No shader/runtime diagnostic was printed during startup; app-owned `Ctrl+Q` closed the final run cleanly with exit status 0. An earlier direct X11 window-close test triggered a `BadDrawable` MIT-SHM teardown error, so use the application-owned exit path for smoke testing. This software-rendered result says nothing about GPU frame rate.

Treat every omitted item above as a capability gap, not an implicit approximation. The executable is an engineering prototype with a real numerical core and honest model constraints; it is not flight-certified and must not be used as a substitute for validated mission-analysis software.

## 17. Read-only GMAT reference mining

The installed GMAT runtime is at `/mnt/c/Users/comp/Software/gmat-win-R2025a/GMAT_R2025a`. Its `src/base/propagator`, `forcemodel`, `coordsystem`, `solver`, and `util` source directories are not included in that Windows distribution. The installation does contain the Apache-2.0 `License.txt`, `data/gravity/earth/JGM3.cof`, `data/gravity/earth/EGM96.cof`, `data/atmosphere/earth/EarthExponentialAtmosphereData.txt`, and Mars exponential-atmosphere data. These were inspected read-only. The portfolio directory also contains user-owned `.script` content; no GMAT script was opened or executed.

For algorithm study only, a sparse upstream source snapshot was fetched read-only to `/home/nate/projects/.gmat-reference` at commit `b8aec552a8f34a9212063adc3f249bd2315397a3`. Reviewed references include `PrinceDormand78.cpp` (13-stage Prince–Dormand 7(8) tableau), `RungeKutta.cpp` adaptive exponent/error flow, `DragForce.cpp` relative-velocity drag equation, `SolarRadiationPressure.cpp` inverse-square pressure/shadow-state structure, `HarmonicField.cpp`, `TransformUtil.cpp`, and `DifferentialCorrector.cpp`/`Jacobian.cpp`. The sparse checkout has no `src/base/util` directory at that revision. The adapted tableau is attributed in source; the local GMAT Apache-2.0 license text is carried at `LICENSES/GMAT-APACHE-2.0.txt`, with provenance in `THIRD_PARTY_NOTICES.md`. No GMAT binary, `.script`, installed source, or reference snapshot was executed or modified.


## Phase 2 Upgrade (2026-11)

### Core physics/frame
- IAU-76/FK5 precession+nutation engineering approximation added for J2000<->EarthFixed (rames.cpp), with round-trip Catch2 coverage.
- MissionRunOptions supports per-segment propagation config, drag/SRP/atmosphere/spacecraft env, and targeter history capture.
- Mission::execute honors per-segment integrator/env config, supports CR3BP synodic propagation (cr3bp_earth_moon), and records segment end/CR3BP events. Targeter uses bounded secant correction with iteration history; trial evaluations disable recursive targeter solving.

### Workbench
- Dear ImGui + ImPlot docking 4-pane layout inspired by NASA Copernicus: Iterations Control/Function Values, Segments/Plots, 3D Graphics, Console/Porkchop/Convergence, Mission Config/Inspector, top command/time zoom bar.
- OpenGL 4.5 core reverse-Z viewport (glClipControl, GL_ZERO_TO_ONE) with arcball camera, inertial/CR3BP display lock, planetary sphere/graticules, axial tilt, eclipse shadow cone, trajectory arc, apsis/endpoint markers, and Δv vectors.
- Async mission execution and async porkchop solver; UI remains responsive. Porkchop heatmap is clickable and applies Lambert departure velocity to a transfer Impulse segment. Targeter convergence tab plots |residual| by iteration.

### Verification
- CTest 22/22 passing in Release build on WSL2. Xvfb :99 smoke test used for GUI screenshot audit and clean Ctrl+Q exit.
- Limits: ephemeris is JPL approximate Kepler elements 1800-2050 (not VSOP87/DE); Earth orientation omits UT1-UTC/EOP/polar motion; targeter is single-variable secant over previous adjustable segment.
