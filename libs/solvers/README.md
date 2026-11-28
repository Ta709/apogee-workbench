# Trajectory solvers

`mycopernicus_solvers` is a C++20 library with public headers in
`include/mycopernicus/solvers/`. It links publicly to `mycopernicus_astro_core`
and `Eigen3::Eigen`, and consumes the agreed core state header
`<mycopernicus/astro/state.hpp>`.

## Lambert transfer

`solve_lambert_izzo` implements the Izzo/Lancaster-Blanchard scalar time-of-flight
formulation. It supports the zero-revolution elliptic/parabolic-limit/hyperbolic
root and both roots for any requested nonnegative multi-revolution count when
the requested flight time is at or above the computed minimum. `lower_path`
selects the smaller-x root and `upper_path` the larger-x root. Direction is
relative to `reference_normal`; outputs are inertial endpoint velocities in SI.
Each accepted result is independently checked by universal-variable two-body
propagation and carries a position-closure and time residual.

Coincident, collinear, or reference-plane-ambiguous endpoint geometry is
rejected, not assigned an invented transfer plane. Non-positive flight time or
GM, unsupported negative revolution counts, invalid geometry, unbracketable
roots, failed propagation closure, and non-finite inputs all return a diagnostic.
This is a point-mass two-body transfer model; it does not model perturbations,
finite burns, body radii, or a gravity-assist sequence. A requested
multi-revolution branch below its time-of-flight minimum is rejected explicitly.

## Porkchop grid

`evaluate_porkchop` accepts real endpoint-state providers and explicit epoch
grids. Providers are evaluated once per grid epoch, then independent Lambert
cells run on a bounded number of `std::jthread` workers. Results stay in stable
row-major grid order; cancellation stops new cell work while retaining completed
cells. A valid cell reports departure/arrival hyperbolic excess delta-v, their
sum, and departure C3. Endpoint states must share a frame and central-body
center; the ephemeris provider's accuracy, frame realization, and valid range
remain its caller's responsibility. The returned C3/delta-v are impulsive
patched-conic screening metrics, not a finite-burn or powered-flyby solution.

## Differential correction and shooting

`correct_differentially` solves a caller-supplied nonlinear residual using
bound-aware finite differences, variable/residual scaling, pivoted QR or an SVD
pseudoinverse, trust-radius control, and backtracking. The complete iteration
history includes accepted/rejected steps, scaled norms, numerical rank, and a
singular-value condition estimate. Failure, cancellation, rank deficiency,
and iteration exhaustion return the best-known iterate rather than a
success-shaped result.

`solve_shooting` constructs position and/or velocity residuals from a terminal
state evaluator and a target state, then delegates to the same corrector. The
caller supplies the propagation/segment evaluator and must keep its dynamics
configuration fixed across every finite-difference and trial evaluation. There
is intentionally no local substitute propagator or hidden change of force
model in this library. Mass is validated as part of the state contract but is
not a target residual; callers needing mass targeting should use the general
residual corrector or add an explicit mass-target adapter.
