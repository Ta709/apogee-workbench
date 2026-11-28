# `mycopernicus_astro_core`

This C++20 library is the backend numerical/data contract shared by the workbench and solvers. Public headers live in `include/mycopernicus/astro/`; include `mycopernicus/astro/astro.hpp` for the aggregate API. The target is `mycopernicus_astro_core` (alias `mycopernicus::astro_core`) and publicly links Eigen 3 and nlohmann/json.

## State and units

`Epoch::tdb_seconds` is continuous TDB seconds from J2000.0. Integration advances a nearby elapsed-seconds independent variable. `CartesianState` vectors use SI metres and metres/second, mass uses kilograms, and `center` is the coordinate origin's body identifier. Direct operations require matching frame, center, and epoch unless an explicit transform is applied. Mass is required to be finite and positive. The `Quantity<Tag>` aliases (`Meters`, `Seconds`, `Radians`, `Newtons`, `Kilograms`, `MetersPerSecond`, `MetersPerSecondSquared`, `GravitationalParameter`) prevent implicit conversion between dimensions; vectors remain Eigen vectors with SI-signature names.

## Frame contract

`FrameTransform` maps source coordinates to destination coordinates. Position is `R*r + origin_position`; velocity additionally includes origin velocity and the documented coordinate transport correction. Rotation matrices are checked for proper orthogonality and epoch/source compatibility is checked on application. Available constructors:

- `inertial_transform`: J2000 to/from EarthFixed or HeliocentricEcliptic. EarthFixed is constant-rate Earth rotation with a J2000 angle anchored to a TDB approximation; it does not include UT1, polar motion, precession, or nutation. HeliocentricEcliptic uses a fixed mean obliquity and no origin translation.
- `rtn_transform`: axes are radial, along-track, and orbit-normal, with a two-body/osculating angular-rate transport correction. Degenerate angular momentum is rejected; perturbation-driven out-of-plane frame-rate terms are omitted.
- `earth_moon_synodic_transform`: barycentric origin and instantaneous Earth-Moon rotating axes from explicit same-epoch reference states. It does not impose CR3BP dynamics.

Unsupported direct transforms throw `FrameError`; transforms are not silently approximated.

## Models and propagation

`BodyCatalog` centralizes the current Sun/Earth/Moon/Mars constants and attaches a source note to each entry. It is a conventional low-degree catalog, not an IAU orientation service. `LowPrecisionAnalyticEphemeris` returns consistent position/velocity states for its supported body-center pairs using circular orbits, fixed mean phases, and a fixed obliquity. It is labelled low precision and limited to +/-100 Julian years from J2000 TDB; it is not suitable for precision navigation, close-approach targeting, or a claim of JPL/SPICE accuracy.

`DynamicsModel` composes `ForceModel`s over `[position_m, velocity_mps, mass_kg]`. Implemented forces are central point-mass gravity, fixed-position differential third-body gravity, equatorial body-fixed J2, and constant-direction inertial thrust with `-T/(Isp*g0)` mass flow. Central/third-body gravity and thrust require an inertial coordinate frame; J2 requires body-fixed equatorial coordinates and a matching body center. The third-body source is currently a fixed position, not an ephemeris callback. Atmosphere/drag, SRP/shadowing, higher zonals, finite-burn pointing laws/windows, and relativistic forces are not implemented.

`propagate_dopri54` implements the seven-stage Dormand-Prince 5(4) embedded pair, RMS-scaled local error control, adaptive rejection/step bounds, and FSAL reuse on accepted steps. The error norm is `RMS(error_i / (atol_i + rtol*max(|y_i|,|y_next_i|)))`; the position, velocity, and mass components use their respective absolute tolerances. It returns accepted endpoints and diagnostics. Event functions are checked across accepted steps and roots are refined by reintegrating from the step start; event functions must be continuous. This is not a dense-output extension and no DP7/8 method is included.

## Mission persistence

Schema version 1 serializes metadata and typed initial-state, propagation, and impulsive-maneuver nodes in a validated DAG. IDs and parent links are checked, topological evaluation order is deterministic, and cycles/unknown types/invalid data are rejected. `apply_impulsive_maneuver` transforms declared Δv components into the state frame and applies ideal Tsiolkovsky mass depletion; unsupported frame pairs are rejected. `save_mission_atomic` writes a sibling temporary and replaces the destination; `load_mission` reports JSON syntax location and structural errors. There are no schema migrations yet. A full graph evaluator, finite-burn segment payload, targeting payload, automatic branch/state inheritance, and transient result storage are outside this core revision.

## Verification

`tests/verification` contains deterministic Catch2 backend tests for SI typing/constants, frames and transport velocity, ephemeris range/consistency, equatorial J2, two-body invariant drift and tolerance tightening, event roots/rejection, Hohmann closed-form values, and mission DAG/JSON round trips. These tests validate only the explicitly stated models and do not certify flight-worthiness.
