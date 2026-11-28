// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MyCopernicus Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#include <mycopernicus/solvers/shooting.hpp>

#include <algorithm>
#include <cmath>
#include <exception>
#include <utility>

namespace mycopernicus::solvers {
namespace {

bool any_component(const std::array<bool, 3>& components) {
    return std::any_of(components.begin(), components.end(), [](bool value) { return value; });
}

bool finite_state(const mycopernicus::astro::CartesianState& state) {
    return std::isfinite(state.epoch.tdb_seconds) && state.position_m.allFinite() &&
           state.velocity_mps.allFinite() && std::isfinite(state.mass_kg) && state.mass_kg > 0.0;
}

} // namespace

ShootingResult solve_shooting(const ShootingProblem& problem, std::stop_token stop_token) {
    ShootingResult result;
    if (!problem.evaluate_terminal_state) {
        result.correction.status = CorrectionStatus::invalid_problem;
        result.diagnostic = "Terminal-state evaluator is empty.";
        result.correction.diagnostic = result.diagnostic;
        return result;
    }
    if (problem.initial_decision.empty() ||
        (!any_component(problem.target.constrain_position) && !any_component(problem.target.constrain_velocity))) {
        result.correction.status = CorrectionStatus::invalid_problem;
        result.diagnostic = "Shooting requires decision variables and at least one constrained terminal component.";
        result.correction.diagnostic = result.diagnostic;
        return result;
    }
    if (!finite_state(problem.target.terminal_state) || !std::isfinite(problem.epoch_tolerance_s) ||
        problem.epoch_tolerance_s < 0.0) {
        result.correction.status = CorrectionStatus::invalid_problem;
        result.diagnostic = "Target state or epoch tolerance is invalid.";
        result.correction.diagnostic = result.diagnostic;
        return result;
    }

    std::vector<std::pair<bool, std::size_t>> components;
    std::vector<double> default_scales;
    for (std::size_t component = 0; component < 3; ++component) {
        if (problem.target.constrain_position[component]) {
            const double scale = problem.position_residual_scales_m[component];
            if (!std::isfinite(scale) || scale <= 0.0) {
                result.correction.status = CorrectionStatus::invalid_problem;
                result.diagnostic = "Position residual scales must be positive and finite.";
                result.correction.diagnostic = result.diagnostic;
                return result;
            }
            components.emplace_back(true, component);
            default_scales.push_back(scale);
        }
    }
    for (std::size_t component = 0; component < 3; ++component) {
        if (problem.target.constrain_velocity[component]) {
            const double scale = problem.velocity_residual_scales_mps[component];
            if (!std::isfinite(scale) || scale <= 0.0) {
                result.correction.status = CorrectionStatus::invalid_problem;
                result.diagnostic = "Velocity residual scales must be positive and finite.";
                result.correction.diagnostic = result.diagnostic;
                return result;
            }
            components.emplace_back(false, component);
            default_scales.push_back(scale);
        }
    }

    DifferentialCorrectorOptions correction_options = problem.correction;
    if (correction_options.residual_scales.empty()) {
        correction_options.residual_scales = default_scales;
    } else if (correction_options.residual_scales.size() != components.size()) {
        result.correction.status = CorrectionStatus::invalid_problem;
        result.diagnostic = "Explicit correction residual scales must match the selected shooting components.";
        result.correction.diagnostic = result.diagnostic;
        return result;
    }

    const auto target = problem.target.terminal_state;
    const auto evaluator = problem.evaluate_terminal_state;
    const double epoch_tolerance = problem.epoch_tolerance_s;
    ResidualFunction residual_function = [target, components, evaluator, epoch_tolerance](const std::vector<double>& decision) {
        TerminalStateEvaluation evaluated;
        try {
            evaluated = evaluator(std::span<const double>(decision.data(), decision.size()));
        } catch (const std::exception& error) {
            return CorrectionEvaluation{false, {}, std::string("Terminal-state evaluator threw: ") + error.what()};
        } catch (...) {
            return CorrectionEvaluation{false, {}, "Terminal-state evaluator threw an unknown exception."};
        }
        if (!evaluated.terminal_state.has_value()) {
            return CorrectionEvaluation{false, {}, evaluated.diagnostic.empty()
                                                        ? "Terminal-state evaluator returned no state."
                                                        : evaluated.diagnostic};
        }
        const auto& terminal = *evaluated.terminal_state;
        if (!finite_state(terminal)) {
            return CorrectionEvaluation{false, {}, "Terminal state contains non-finite data or non-positive mass."};
        }
        if (terminal.frame != target.frame || terminal.center != target.center) {
            return CorrectionEvaluation{false, {}, "Terminal and target states must use the same frame and center."};
        }
        if (std::abs(terminal.epoch.tdb_seconds - target.epoch.tdb_seconds) > epoch_tolerance) {
            return CorrectionEvaluation{false, {}, "Terminal state epoch does not match the target epoch within tolerance."};
        }
        std::vector<double> residuals;
        residuals.reserve(components.size());
        for (const auto& [position, component] : components) {
            const auto eigen_component = static_cast<Eigen::Index>(component);
            residuals.push_back(position
                                    ? terminal.position_m[eigen_component] - target.position_m[eigen_component]
                                    : terminal.velocity_mps[eigen_component] - target.velocity_mps[eigen_component]);
        }
        return CorrectionEvaluation{true, std::move(residuals), {}};
    };

    result.correction = correct_differentially(problem.initial_decision, residual_function, correction_options, stop_token);
    if (!result.correction.best_variables.empty()) {
        try {
            const TerminalStateEvaluation achieved = problem.evaluate_terminal_state(
                std::span<const double>(result.correction.best_variables.data(), result.correction.best_variables.size()));
            result.achieved_terminal_state = achieved.terminal_state;
        } catch (...) {
            // Preserve the corrector result; terminal reevaluation is diagnostic only.
        }
    }
    result.diagnostic = result.correction.diagnostic;
    return result;
}

} // namespace mycopernicus::solvers

