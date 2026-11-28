// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MyCopernicus Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#include <mycopernicus/solvers/differential_corrector.hpp>

#include <Eigen/QR>
#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <exception>
#include <utility>

namespace mycopernicus::solvers {
namespace {

struct Evaluated {
    bool success{false};
    Eigen::VectorXd residual;
    std::string diagnostic;
};

bool finite_vector(const std::vector<double>& values) {
    return std::all_of(values.begin(), values.end(), [](double value) { return std::isfinite(value); });
}

Eigen::VectorXd to_eigen(const std::vector<double>& values) {
    Eigen::VectorXd vector(static_cast<Eigen::Index>(values.size()));
    for (Eigen::Index i = 0; i < vector.size(); ++i) {
        vector[i] = values[static_cast<std::size_t>(i)];
    }
    return vector;
}

std::vector<double> to_std(const Eigen::VectorXd& values) {
    std::vector<double> vector(static_cast<std::size_t>(values.size()));
    for (Eigen::Index i = 0; i < values.size(); ++i) {
        vector[static_cast<std::size_t>(i)] = values[i];
    }
    return vector;
}

bool validate_options(
    const std::vector<double>& initial,
    const DifferentialCorrectorOptions& options,
    std::string& diagnostic) {
    const std::size_t n = initial.size();
    if (n == 0 || !finite_vector(initial)) {
        diagnostic = "Initial decision vector must be nonempty and finite.";
        return false;
    }
    if ((!options.variable_scales.empty() && options.variable_scales.size() != n) ||
        (!options.lower_bounds.empty() && options.lower_bounds.size() != n) ||
        (!options.upper_bounds.empty() && options.upper_bounds.size() != n)) {
        diagnostic = "Variable scales and bound vectors must be empty or match decision dimension.";
        return false;
    }
    for (std::size_t i = 0; i < n; ++i) {
        const double scale = options.variable_scales.empty() ? 1.0 : options.variable_scales[i];
        const double lower = options.lower_bounds.empty() ? -std::numeric_limits<double>::infinity() : options.lower_bounds[i];
        const double upper = options.upper_bounds.empty() ? std::numeric_limits<double>::infinity() : options.upper_bounds[i];
        if (!std::isfinite(scale) || scale <= 0.0 || std::isnan(lower) || std::isnan(upper) || lower > upper ||
            initial[i] < lower || initial[i] > upper) {
            diagnostic = "Variable scale/bounds are invalid or the initial vector lies outside the bounds.";
            return false;
        }
    }
    if (options.max_iterations == 0 || options.max_backtracking_steps == 0 ||
        options.finite_difference_relative_step <= 0.0 || options.finite_difference_absolute_step <= 0.0 ||
        options.residual_tolerance < 0.0 || options.gradient_tolerance < 0.0 ||
        options.initial_trust_radius <= 0.0 || options.minimum_trust_radius <= 0.0 ||
        options.maximum_trust_radius < options.initial_trust_radius ||
        options.minimum_trust_radius > options.initial_trust_radius || options.acceptance_ratio < 0.0 ||
        options.rank_tolerance <= 0.0) {
        diagnostic = "One or more corrector tolerances, radii, or iteration limits are invalid.";
        return false;
    }
    return true;
}

} // namespace

DifferentialCorrectorResult correct_differentially(
    const std::vector<double>& initial_variables,
    const ResidualFunction& residual_function,
    const DifferentialCorrectorOptions& options,
    std::stop_token stop_token) {
    DifferentialCorrectorResult result;
    std::string validation;
    if (!residual_function || !validate_options(initial_variables, options, validation)) {
        result.status = CorrectionStatus::invalid_problem;
        result.diagnostic = residual_function ? validation : "Residual function is empty.";
        return result;
    }

    const std::size_t n = initial_variables.size();
    std::vector<double> variables = initial_variables;
    std::vector<double> scales = options.variable_scales.empty() ? std::vector<double>(n, 1.0) : options.variable_scales;
    double trust_radius = options.initial_trust_radius;
    std::size_t residual_count = 0;

    auto evaluate = [&](const std::vector<double>& candidate) -> Evaluated {
        ++result.function_evaluations;
        CorrectionEvaluation raw;
        try {
            raw = residual_function(candidate);
        } catch (const std::exception& error) {
            return {false, {}, std::string("Residual function threw: ") + error.what()};
        } catch (...) {
            return {false, {}, "Residual function threw an unknown exception."};
        }
        if (!raw.success) {
            return {false, {}, raw.diagnostic.empty() ? "Residual evaluation failed." : raw.diagnostic};
        }
        if (raw.residuals.empty() || !finite_vector(raw.residuals)) {
            return {false, {}, "Residual function returned an empty or non-finite vector."};
        }
        if (residual_count == 0) {
            residual_count = raw.residuals.size();
            if (!options.residual_scales.empty() && options.residual_scales.size() != residual_count) {
                return {false, {}, "Residual scales must match the residual dimension."};
            }
        } else if (raw.residuals.size() != residual_count) {
            return {false, {}, "Residual dimension changed between evaluations."};
        }
        Eigen::VectorXd scaled = to_eigen(raw.residuals);
        if (!options.residual_scales.empty()) {
            for (Eigen::Index i = 0; i < scaled.size(); ++i) {
                const double scale = options.residual_scales[static_cast<std::size_t>(i)];
                if (!std::isfinite(scale) || scale <= 0.0) {
                    return {false, {}, "Residual scales must be positive and finite."};
                }
                scaled[i] /= scale;
            }
        }
        return {true, std::move(scaled), {}};
    };

    Evaluated current = evaluate(variables);
    if (!current.success) {
        result.status = CorrectionStatus::evaluation_failed;
        result.diagnostic = "Initial residual evaluation failed: " + current.diagnostic;
        result.best_variables = variables;
        return result;
    }
    Eigen::VectorXd raw_initial = current.residual;
    if (!options.residual_scales.empty()) {
        for (Eigen::Index i = 0; i < raw_initial.size(); ++i) {
            raw_initial[i] *= options.residual_scales[static_cast<std::size_t>(i)];
        }
    }
    result.best_variables = variables;
    result.best_residuals = to_std(raw_initial);
    result.scaled_residual_norm = current.residual.norm();
    const double initial_cost = 0.5 * current.residual.squaredNorm();
    result.history.push_back({0, variables, result.best_residuals, current.residual.norm(), initial_cost,
                              0.0, 0.0, trust_radius, std::numeric_limits<double>::infinity(), 0,
                              false, "Initial residual evaluation."});
    if (current.residual.norm() <= options.residual_tolerance) {
        result.status = CorrectionStatus::converged;
        result.diagnostic = "Initial decision vector already satisfies the scaled residual tolerance.";
        return result;
    }

    for (std::size_t iteration = 0; iteration < options.max_iterations; ++iteration) {
        if (stop_token.stop_requested()) {
            result.status = CorrectionStatus::cancelled;
            result.diagnostic = "Correction cancelled; best-known iterate and history are retained.";
            return result;
        }

        const Eigen::Index m = current.residual.size();
        const Eigen::Index dimension = static_cast<Eigen::Index>(n);
        Eigen::MatrixXd jacobian(m, dimension);
        bool jacobian_valid = true;
        std::string jacobian_diagnostic;
        for (std::size_t column = 0; column < n; ++column) {
            const double scale = scales[column];
            const double x = variables[column];
            const double fd_step = std::max(options.finite_difference_absolute_step,
                                            options.finite_difference_relative_step * std::max(std::abs(x), scale));
            const double lower = options.lower_bounds.empty() ? -std::numeric_limits<double>::infinity()
                                                               : options.lower_bounds[column];
            const double upper = options.upper_bounds.empty() ? std::numeric_limits<double>::infinity()
                                                               : options.upper_bounds[column];
            const double plus_x = std::min(x + fd_step, upper);
            const double minus_x = std::max(x - fd_step, lower);
            const double plus_delta_scaled = (plus_x - x) / scale;
            const double minus_delta_scaled = (x - minus_x) / scale;
            std::vector<double> plus = variables;
            std::vector<double> minus = variables;
            Evaluated plus_eval;
            Evaluated minus_eval;
            if (plus_delta_scaled > 0.0) {
                plus[column] = plus_x;
                plus_eval = evaluate(plus);
                if (!plus_eval.success) {
                    jacobian_valid = false;
                    jacobian_diagnostic = "Positive finite-difference sample failed: " + plus_eval.diagnostic;
                    break;
                }
            }
            if (minus_delta_scaled > 0.0) {
                minus[column] = minus_x;
                minus_eval = evaluate(minus);
                if (!minus_eval.success) {
                    jacobian_valid = false;
                    jacobian_diagnostic = "Negative finite-difference sample failed: " + minus_eval.diagnostic;
                    break;
                }
            }
            if (plus_delta_scaled > 0.0 && minus_delta_scaled > 0.0) {
                jacobian.col(static_cast<Eigen::Index>(column)) =
                    (plus_eval.residual - minus_eval.residual) / (plus_delta_scaled + minus_delta_scaled);
            } else if (plus_delta_scaled > 0.0) {
                jacobian.col(static_cast<Eigen::Index>(column)) =
                    (plus_eval.residual - current.residual) / plus_delta_scaled;
            } else if (minus_delta_scaled > 0.0) {
                jacobian.col(static_cast<Eigen::Index>(column)) =
                    (current.residual - minus_eval.residual) / minus_delta_scaled;
            } else {
                jacobian.col(static_cast<Eigen::Index>(column)).setZero();
            }
        }
        if (!jacobian_valid || !jacobian.allFinite()) {
            result.status = CorrectionStatus::evaluation_failed;
            result.diagnostic = jacobian_diagnostic.empty() ? "Finite-difference Jacobian is non-finite." : jacobian_diagnostic;
            return result;
        }

        Eigen::JacobiSVD<Eigen::MatrixXd> svd(jacobian, Eigen::ComputeThinU | Eigen::ComputeThinV);
        const Eigen::VectorXd singular_values = svd.singularValues();
        const double largest = singular_values.size() == 0 ? 0.0 : singular_values[0];
        const double threshold = options.rank_tolerance *
                                 static_cast<double>(std::max(jacobian.rows(), jacobian.cols())) * largest;
        std::size_t rank = 0;
        double smallest_retained = std::numeric_limits<double>::infinity();
        for (Eigen::Index i = 0; i < singular_values.size(); ++i) {
            if (singular_values[i] > threshold && singular_values[i] > 0.0) {
                ++rank;
                smallest_retained = singular_values[i];
            }
        }
        const std::size_t max_rank = static_cast<std::size_t>(std::min(jacobian.rows(), jacobian.cols()));
        const bool rank_deficient = rank < max_rank;
        const double condition = rank == 0 ? std::numeric_limits<double>::infinity() : largest / smallest_retained;
        const Eigen::VectorXd gradient = jacobian.transpose() * current.residual;
        const double gradient_norm = gradient.lpNorm<Eigen::Infinity>();
        if (gradient_norm <= options.gradient_tolerance) {
            CorrectionIteration stationary;
            stationary.iteration = iteration + 1;
            stationary.variables = variables;
            stationary.residuals = result.best_residuals;
            stationary.scaled_residual_norm = current.residual.norm();
            stationary.scaled_cost = 0.5 * current.residual.squaredNorm();
            stationary.scaled_gradient_norm = gradient_norm;
            stationary.trust_radius = trust_radius;
            stationary.condition_estimate = condition;
            stationary.numerical_rank = rank;
            stationary.diagnostic = rank_deficient
                                        ? "Stationary scaled gradient; Jacobian is rank deficient and residual is nonzero."
                                        : "Stationary scaled gradient; residual tolerance is not met.";
            result.history.push_back(std::move(stationary));
            result.status = rank_deficient ? CorrectionStatus::rank_deficient : CorrectionStatus::stalled;
            result.diagnostic = rank_deficient
                                   ? "Scaled gradient is stationary but the finite-difference Jacobian is rank deficient; residual remains nonzero."
                                   : "Scaled gradient is stationary but the requested residual tolerance is not met.";
            return result;
        }

        Eigen::VectorXd scaled_step;
        const bool use_qr = options.linear_solve == LinearSolveMethod::pivoted_qr ||
                            (options.linear_solve == LinearSolveMethod::automatic && !rank_deficient && m >= dimension);
        if (use_qr) {
            Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr(jacobian);
            qr.setThreshold(options.rank_tolerance);
            if (static_cast<std::size_t>(qr.rank()) < max_rank) {
                scaled_step = svd.solve(-current.residual);
            } else {
                scaled_step = qr.solve(-current.residual);
            }
        } else {
            scaled_step = svd.solve(-current.residual);
        }
        if (!scaled_step.allFinite()) {
            result.status = CorrectionStatus::rank_deficient;
            result.diagnostic = "QR/SVD correction step is non-finite; Jacobian is singular or ill-conditioned.";
            return result;
        }
        const double unconstrained_norm = scaled_step.norm();
        if (unconstrained_norm > trust_radius) {
            scaled_step *= trust_radius / unconstrained_norm;
        }

        const double current_cost = 0.5 * current.residual.squaredNorm();
        bool accepted = false;
        std::vector<double> accepted_variables = variables;
        Evaluated accepted_evaluation;
        double accepted_step_norm = 0.0;
        double accepted_ratio = -std::numeric_limits<double>::infinity();
        double alpha = 1.0;
        std::string step_diagnostic = "No backtracking trial reduced the scaled least-squares cost.";
        for (std::size_t trial = 0; trial < options.max_backtracking_steps; ++trial, alpha *= 0.5) {
            std::vector<double> candidate = variables;
            Eigen::VectorXd actual_scaled_step(dimension);
            for (std::size_t i = 0; i < n; ++i) {
                const double lower = options.lower_bounds.empty() ? -std::numeric_limits<double>::infinity()
                                                                   : options.lower_bounds[i];
                const double upper = options.upper_bounds.empty() ? std::numeric_limits<double>::infinity()
                                                                   : options.upper_bounds[i];
                candidate[i] = std::clamp(variables[i] + alpha * scales[i] * scaled_step[static_cast<Eigen::Index>(i)], lower, upper);
                actual_scaled_step[static_cast<Eigen::Index>(i)] = (candidate[i] - variables[i]) / scales[i];
            }
            const double step_norm = actual_scaled_step.norm();
            if (step_norm <= options.minimum_trust_radius * 1.0e-3) {
                step_diagnostic = "Bounds or trust control reduced the trial step to numerical zero.";
                continue;
            }
            Evaluated candidate_evaluation = evaluate(candidate);
            if (!candidate_evaluation.success) {
                step_diagnostic = "Trial residual evaluation failed: " + candidate_evaluation.diagnostic;
                continue;
            }
            const double candidate_cost = 0.5 * candidate_evaluation.residual.squaredNorm();
            const Eigen::VectorXd predicted_residual = current.residual + jacobian * actual_scaled_step;
            const double predicted_cost = 0.5 * predicted_residual.squaredNorm();
            const double predicted_reduction = current_cost - predicted_cost;
            const double actual_reduction = current_cost - candidate_cost;
            const double ratio = predicted_reduction > 0.0 ? actual_reduction / predicted_reduction : -1.0;
            if (actual_reduction > 0.0 && ratio >= options.acceptance_ratio) {
                accepted = true;
                accepted_variables = std::move(candidate);
                accepted_evaluation = std::move(candidate_evaluation);
                accepted_step_norm = step_norm;
                accepted_ratio = ratio;
                step_diagnostic = "Accepted safeguarded correction step.";
                break;
            }
            step_diagnostic = "Backtracking rejected a step with inadequate actual/predicted reduction.";
        }

        CorrectionIteration history_entry;
        history_entry.iteration = iteration + 1;
        history_entry.variables = accepted ? accepted_variables : variables;
        Eigen::VectorXd history_residual = accepted ? accepted_evaluation.residual : current.residual;
        if (!options.residual_scales.empty()) {
            for (Eigen::Index i = 0; i < history_residual.size(); ++i) {
                history_residual[i] *= options.residual_scales[static_cast<std::size_t>(i)];
            }
        }
        history_entry.residuals = to_std(history_residual);
        history_entry.scaled_residual_norm = (accepted ? accepted_evaluation.residual : current.residual).norm();
        history_entry.scaled_cost = 0.5 * (accepted ? accepted_evaluation.residual : current.residual).squaredNorm();
        history_entry.scaled_gradient_norm = gradient_norm;
        history_entry.scaled_step_norm = accepted ? accepted_step_norm : 0.0;
        history_entry.trust_radius = trust_radius;
        history_entry.condition_estimate = condition;
        history_entry.numerical_rank = rank;
        history_entry.step_accepted = accepted;
        history_entry.diagnostic = step_diagnostic;

        if (!accepted) {
            trust_radius *= 0.25;
            history_entry.trust_radius = trust_radius;
            result.history.push_back(std::move(history_entry));
            if (trust_radius < options.minimum_trust_radius) {
                result.status = rank_deficient ? CorrectionStatus::rank_deficient : CorrectionStatus::stalled;
                result.diagnostic = rank_deficient
                                       ? "Trust region collapsed without convergence; Jacobian is rank deficient."
                                       : "Trust region collapsed without a productive step.";
                return result;
            }
            continue;
        }

        variables = std::move(accepted_variables);
        current = std::move(accepted_evaluation);
        result.best_variables = variables;
        Eigen::VectorXd raw_residual = current.residual;
        if (!options.residual_scales.empty()) {
            for (Eigen::Index i = 0; i < raw_residual.size(); ++i) {
                raw_residual[i] *= options.residual_scales[static_cast<std::size_t>(i)];
            }
        }
        result.best_residuals = to_std(raw_residual);
        result.scaled_residual_norm = current.residual.norm();
        if (accepted_ratio < 0.25) {
            trust_radius = std::max(options.minimum_trust_radius, 0.5 * trust_radius);
        } else if (accepted_ratio > 0.75 && accepted_step_norm >= 0.8 * trust_radius) {
            trust_radius = std::min(options.maximum_trust_radius, 2.0 * trust_radius);
        }
        history_entry.trust_radius = trust_radius;
        result.history.push_back(std::move(history_entry));

        if (current.residual.norm() <= options.residual_tolerance) {
            result.status = CorrectionStatus::converged;
            result.diagnostic = "Scaled residual norm met the requested tolerance.";
            return result;
        }
        if (accepted_step_norm <= options.minimum_trust_radius && gradient_norm <= 10.0 * options.gradient_tolerance) {
            result.status = rank_deficient ? CorrectionStatus::rank_deficient : CorrectionStatus::stalled;
            result.diagnostic = "Accepted step became negligible before satisfying the residual tolerance.";
            return result;
        }
    }

    result.status = CorrectionStatus::iteration_limit;
    result.diagnostic = "Maximum correction iterations reached; best-known iterate and full history are returned.";
    return result;
}

} // namespace mycopernicus::solvers

