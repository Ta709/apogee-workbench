// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MyCopernicus Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#pragma once

#include <Eigen/Core>

#include <cstddef>
#include <functional>
#include <limits>
#include <stop_token>
#include <string>
#include <vector>

namespace mycopernicus::solvers {

enum class LinearSolveMethod {
    automatic,
    pivoted_qr,
    svd_pseudoinverse
};

enum class CorrectionStatus {
    converged,
    iteration_limit,
    cancelled,
    invalid_problem,
    evaluation_failed,
    rank_deficient,
    stalled
};

struct DifferentialCorrectorOptions {
    std::vector<double> variable_scales;
    std::vector<double> residual_scales;
    std::vector<double> lower_bounds;
    std::vector<double> upper_bounds;
    double finite_difference_relative_step{1.0e-6};
    double finite_difference_absolute_step{1.0e-8};
    double residual_tolerance{1.0e-8};
    double gradient_tolerance{1.0e-10};
    double initial_trust_radius{1.0};
    double minimum_trust_radius{1.0e-9};
    double maximum_trust_radius{100.0};
    double acceptance_ratio{1.0e-4};
    double rank_tolerance{1.0e-12};
    std::size_t max_iterations{50};
    std::size_t max_backtracking_steps{14};
    LinearSolveMethod linear_solve{LinearSolveMethod::automatic};
};

struct CorrectionEvaluation {
    bool success{false};
    std::vector<double> residuals;
    std::string diagnostic;
};

using ResidualFunction = std::function<CorrectionEvaluation(const std::vector<double>&)>;

struct CorrectionIteration {
    std::size_t iteration{0};
    std::vector<double> variables;
    std::vector<double> residuals;
    double scaled_residual_norm{0.0};
    double scaled_cost{0.0};
    double scaled_gradient_norm{0.0};
    double scaled_step_norm{0.0};
    double trust_radius{0.0};
    double condition_estimate{std::numeric_limits<double>::infinity()};
    std::size_t numerical_rank{0};
    bool step_accepted{false};
    std::string diagnostic;
};

struct DifferentialCorrectorResult {
    CorrectionStatus status{CorrectionStatus::invalid_problem};
    std::vector<double> best_variables;
    std::vector<double> best_residuals;
    double scaled_residual_norm{std::numeric_limits<double>::infinity()};
    std::size_t function_evaluations{0};
    std::vector<CorrectionIteration> history;
    std::string diagnostic;

    [[nodiscard]] bool converged() const noexcept {
        return status == CorrectionStatus::converged;
    }
};

// Scaled bounded nonlinear least-squares correction. The Jacobian is computed
// with bound-aware central finite differences (one-sided at active bounds),
// and each step is solved with pivoted QR or an SVD pseudoinverse. A trust
// radius plus backtracking protects against unproductive linearized steps.
[[nodiscard]] DifferentialCorrectorResult correct_differentially(
    const std::vector<double>& initial_variables,
    const ResidualFunction& residual_function,
    const DifferentialCorrectorOptions& options,
    std::stop_token stop_token = {});

} // namespace mycopernicus::solvers

