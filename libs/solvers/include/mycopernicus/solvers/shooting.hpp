// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MyCopernicus Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#pragma once

#include <mycopernicus/astro/state.hpp>
#include <mycopernicus/solvers/differential_corrector.hpp>

#include <array>
#include <functional>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

namespace mycopernicus::solvers {

struct TerminalStateEvaluation {
    std::optional<mycopernicus::astro::CartesianState> terminal_state;
    std::string diagnostic;
};

// Adapter seam for a propagation/segment evaluator. The callable receives the
// full decision vector and must use one fixed dynamics/model configuration for
// all residual samples in a solve. Decision variables may represent impulses,
// burn parameters, or other explicitly modeled controls.
using TerminalStateEvaluator =
    std::function<TerminalStateEvaluation(std::span<const double>)>;

struct ShootingTarget {
    mycopernicus::astro::CartesianState terminal_state;
    std::array<bool, 3> constrain_position{true, true, true};
    std::array<bool, 3> constrain_velocity{false, false, false};
};

struct ShootingProblem {
    std::vector<double> initial_decision;
    TerminalStateEvaluator evaluate_terminal_state;
    ShootingTarget target;
    // Used only when correction.residual_scales is empty. These normalize
    // position [m] and velocity [m/s] components before the scaled norm test.
    std::array<double, 3> position_residual_scales_m{1.0, 1.0, 1.0};
    std::array<double, 3> velocity_residual_scales_mps{1.0, 1.0, 1.0};
    double epoch_tolerance_s{1.0e-6};
    DifferentialCorrectorOptions correction;
};

struct ShootingResult {
    DifferentialCorrectorResult correction;
    std::optional<mycopernicus::astro::CartesianState> achieved_terminal_state;
    std::string diagnostic;

    [[nodiscard]] bool converged() const noexcept { return correction.converged(); }
};

// Multivariable shooting over a propagation adapter. Position/velocity
// residuals are formed in SI and scaled by correction.residual_scales (or
// per-component target tolerances supplied as scales by the caller).
[[nodiscard]] ShootingResult solve_shooting(
    const ShootingProblem& problem,
    std::stop_token stop_token = {});

} // namespace mycopernicus::solvers

