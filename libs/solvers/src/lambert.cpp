// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MyCopernicus Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#include <mycopernicus/solvers/lambert.hpp>

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <utility>

namespace mycopernicus::solvers {
namespace {

constexpr double kTiny = 64.0 * std::numeric_limits<double>::epsilon();

struct Geometry {
    double r1{0.0};
    double r2{0.0};
    double chord{0.0};
    double semiperimeter{0.0};
    double lambda{0.0};
    double rho{0.0};
    double sigma{0.0};
    Eigen::Vector3d radial1{Eigen::Vector3d::Zero()};
    Eigen::Vector3d radial2{Eigen::Vector3d::Zero()};
    Eigen::Vector3d transverse1{Eigen::Vector3d::Zero()};
    Eigen::Vector3d transverse2{Eigen::Vector3d::Zero()};
};

struct TimeValue {
    double time{0.0};
    bool valid{false};
};

TimeValue nondimensional_time(double x, double lambda, int revolutions) {
    if (!std::isfinite(x) || !std::isfinite(lambda) || revolutions < 0) {
        return {};
    }
    const double x2 = x * x;
    const double one_minus_x2 = 1.0 - x2;
    const double y2 = 1.0 - lambda * lambda * one_minus_x2;
    if (y2 < -1.0e-12) {
        return {};
    }
    const double y = std::sqrt(std::max(0.0, y2));
    if (std::abs(one_minus_x2) < 1.0e-10) {
        if (revolutions != 0 || x < 0.0) {
            return {};
        }
        return {2.0 * (1.0 - lambda * lambda * lambda) / 3.0, true};
    }

    double psi = 0.0;
    if (x < 1.0) {
        const double argument = std::clamp(x * y + lambda * one_minus_x2, -1.0, 1.0);
        psi = std::acos(argument);
    } else {
        const double argument = (y - x * lambda) * std::sqrt(std::max(0.0, x2 - 1.0));
        psi = std::asinh(argument);
    }
    const double numerator = (psi + static_cast<double>(revolutions) * std::numbers::pi) /
                                 std::sqrt(std::abs(one_minus_x2)) - x + lambda * y;
    const double tof = numerator / one_minus_x2;
    return {tof, std::isfinite(tof) && tof > 0.0};
}

std::pair<double, std::size_t> bisect_root(
    double left,
    double right,
    double target,
    double lambda,
    int revolutions,
    bool decreasing,
    std::size_t max_iterations) {
    std::size_t iterations = 0;
    for (; iterations < max_iterations; ++iterations) {
        const double middle = std::midpoint(left, right);
        const TimeValue value = nondimensional_time(middle, lambda, revolutions);
        if (!value.valid) {
            break;
        }
        const double error = value.time - target;
        if (std::abs(error) <= 8.0e-14 * std::max(1.0, target) ||
            (right - left) <= 8.0 * std::numeric_limits<double>::epsilon() *
                                   std::max(1.0, std::abs(middle))) {
            return {middle, iterations + 1};
        }
        if ((error > 0.0) == decreasing) {
            left = middle;
        } else {
            right = middle;
        }
    }
    return {std::midpoint(left, right), iterations};
}

std::pair<double, double> stumpff(double z) {
    if (z > 1.0e-8) {
        const double root = std::sqrt(z);
        return {(1.0 - std::cos(root)) / z, (root - std::sin(root)) / (root * root * root)};
    }
    if (z < -1.0e-8) {
        const double root = std::sqrt(-z);
        if (root > 700.0) {
            return {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
        }
        return {(std::cosh(root) - 1.0) / (-z), (std::sinh(root) - root) / (root * root * root)};
    }
    const double z2 = z * z;
    const double z3 = z2 * z;
    return {0.5 - z / 24.0 + z2 / 720.0 - z3 / 40320.0,
            1.0 / 6.0 - z / 120.0 + z2 / 5040.0 - z3 / 362880.0};
}

bool propagate_two_body_position(
    const Eigen::Vector3d& r0,
    const Eigen::Vector3d& v0,
    double dt,
    double mu,
    Eigen::Vector3d& r_out) {
    const double r0_norm = r0.norm();
    const double sqrt_mu = std::sqrt(mu);
    const double radial_velocity = r0.dot(v0) / r0_norm;
    const double alpha = 2.0 / r0_norm - v0.squaredNorm() / mu;
    double chi = std::abs(alpha) > 1.0e-12
                     ? sqrt_mu * std::abs(alpha) * dt
                     : sqrt_mu * dt / r0_norm;
    if (alpha < 0.0) {
        const double denominator = radial_velocity + std::copysign(std::sqrt(-mu / alpha) * (1.0 - r0_norm * alpha), dt);
        const double argument = -2.0 * mu * alpha * dt / denominator;
        if (argument > 0.0 && std::isfinite(argument)) {
            chi = std::copysign(std::sqrt(-1.0 / alpha) * std::log(argument), dt);
        }
    }
    if (!std::isfinite(chi)) {
        chi = sqrt_mu * dt / r0_norm;
    }

    bool converged = false;
    for (std::size_t i = 0; i < 100; ++i) {
        const double z = alpha * chi * chi;
        const auto [c, s] = stumpff(z);
        if (!std::isfinite(c) || !std::isfinite(s)) {
            return false;
        }
        const double f = r0_norm * radial_velocity / sqrt_mu * chi * chi * c +
                         (1.0 - alpha * r0_norm) * chi * chi * chi * s +
                         r0_norm * chi - sqrt_mu * dt;
        const double derivative = r0_norm * radial_velocity / sqrt_mu * chi * (1.0 - z * s) +
                                  (1.0 - alpha * r0_norm) * chi * chi * c + r0_norm;
        if (!std::isfinite(f) || !std::isfinite(derivative) || std::abs(derivative) < kTiny) {
            return false;
        }
        const double delta = f / derivative;
        chi -= delta;
        if (std::abs(delta) <= 2.0e-13 * std::max(1.0, std::abs(chi))) {
            converged = true;
            break;
        }
    }
    if (!converged) {
        return false;
    }
    const double z = alpha * chi * chi;
    const auto [c, s] = stumpff(z);
    const double f = 1.0 - chi * chi / r0_norm * c;
    const double g = dt - chi * chi * chi / sqrt_mu * s;
    r_out = f * r0 + g * v0;
    return r_out.allFinite();
}

} // namespace

LambertResult solve_lambert_izzo(
    const Eigen::Vector3d& departure_position_m,
    const Eigen::Vector3d& arrival_position_m,
    double time_of_flight_s,
    double gravitational_parameter_m3_s2,
    const LambertOptions& options) {
    LambertResult result;
    auto fail = [&result](std::string message) {
        result.success = false;
        result.diagnostic = std::move(message);
        return result;
    };

    if (!departure_position_m.allFinite() || !arrival_position_m.allFinite() ||
        !options.reference_normal.allFinite() || !std::isfinite(time_of_flight_s) ||
        !std::isfinite(gravitational_parameter_m3_s2)) {
        return fail("Lambert inputs must be finite.");
    }
    if (time_of_flight_s <= 0.0 || gravitational_parameter_m3_s2 <= 0.0 ||
        options.position_tolerance_m <= 0.0 || options.max_iterations == 0 ||
        options.max_iterations > 1000000) {
        return fail("Flight time, gravitational parameter, tolerance, and iteration limit must be positive and within supported bounds.");
    }
    if (options.revolutions < 0) {
        return fail("Negative revolution counts are unsupported.");
    }
    if (options.revolutions > 10000) {
        return fail("Requested revolution count exceeds the supported numerical range.");
    }
    if (options.reference_normal.norm() <= kTiny) {
        return fail("The reference normal must be nonzero.");
    }

    Geometry geometry;
    geometry.r1 = departure_position_m.norm();
    geometry.r2 = arrival_position_m.norm();
    if (geometry.r1 <= kTiny || geometry.r2 <= kTiny) {
        return fail("Endpoint position vectors must have nonzero magnitude.");
    }
    geometry.chord = (arrival_position_m - departure_position_m).norm();
    geometry.semiperimeter = 0.5 * (geometry.r1 + geometry.r2 + geometry.chord);
    if (geometry.chord <= 1.0e-12 * geometry.semiperimeter) {
        return fail("Coincident endpoints are singular for this Lambert formulation.");
    }

    const Eigen::Vector3d normal = options.reference_normal.normalized();
    const Eigen::Vector3d cross = departure_position_m.cross(arrival_position_m);
    const double orientation = cross.dot(normal);
    const double plane_scale = geometry.r1 * geometry.r2;
    if (std::abs(orientation) <= 1.0e-12 * plane_scale) {
        return fail("Collinear or reference-plane-ambiguous endpoints do not define a transfer plane.");
    }
    const bool prograde_geometry = orientation > 0.0;
    const bool requested_prograde = options.direction == TransferDirection::prograde;
    const double direction_sign = prograde_geometry == requested_prograde ? 1.0 : -1.0;
    const double lambda_magnitude = std::sqrt(std::max(0.0, 1.0 - geometry.chord / geometry.semiperimeter));
    geometry.lambda = direction_sign * lambda_magnitude;
    geometry.rho = (geometry.r1 - geometry.r2) / geometry.chord;
    geometry.sigma = std::sqrt(std::max(0.0, 1.0 - geometry.rho * geometry.rho));
    geometry.radial1 = departure_position_m / geometry.r1;
    geometry.radial2 = arrival_position_m / geometry.r2;
    const Eigen::Vector3d h_direction = (cross / cross.norm()) * direction_sign;
    geometry.transverse1 = h_direction.cross(geometry.radial1).normalized();
    geometry.transverse2 = h_direction.cross(geometry.radial2).normalized();

    const double scale = std::sqrt(2.0 * gravitational_parameter_m3_s2 /
                                   (geometry.semiperimeter * geometry.semiperimeter * geometry.semiperimeter));
    const double target_t = time_of_flight_s * scale;
    if (!std::isfinite(target_t) || target_t <= 0.0) {
        return fail("Nondimensional flight time is outside the representable range.");
    }

    double x = 0.0;
    std::size_t iterations = 0;
    const double edge = 1.0e-8;
    if (options.revolutions == 0) {
        double left = -1.0 + edge;
        double right = 1.0;
        TimeValue right_value = nondimensional_time(right, geometry.lambda, 0);
        if (!right_value.valid) {
            return fail("Could not evaluate the parabolic time-of-flight limit.");
        }
        if (target_t < right_value.time) {
            right = 2.0;
            right_value = nondimensional_time(right, geometry.lambda, 0);
            while (right_value.valid && right_value.time > target_t && right < 1.0e8) {
                right *= 2.0;
                right_value = nondimensional_time(right, geometry.lambda, 0);
            }
        }
        const TimeValue left_value = nondimensional_time(left, geometry.lambda, 0);
        if (!left_value.valid || !right_value.valid || left_value.time < target_t || right_value.time > target_t) {
            return fail("Unable to bracket the zero-revolution Lambert root for this flight time.");
        }
        const auto root = bisect_root(left, right, target_t, geometry.lambda, 0, true, options.max_iterations);
        x = root.first;
        iterations = root.second;
    } else {
        double minimum_left = -1.0 + edge;
        double minimum_right = 1.0 - edge;
        // Golden-section minimization of T(x) locates the two-root boundary.
        constexpr double inv_phi = 0.6180339887498948482;
        double a = minimum_left;
        double b = minimum_right;
        double c = b - inv_phi * (b - a);
        double d = a + inv_phi * (b - a);
        TimeValue fc = nondimensional_time(c, geometry.lambda, options.revolutions);
        TimeValue fd = nondimensional_time(d, geometry.lambda, options.revolutions);
        if (!fc.valid || !fd.valid) {
            return fail("Unable to evaluate multi-revolution time-of-flight minimum.");
        }
        std::size_t minimum_iterations = 0;
        for (; minimum_iterations < options.max_iterations * 4 && (b - a) > 1.0e-12; ++minimum_iterations) {
            if (fc.time < fd.time) {
                b = d;
                d = c;
                fd = fc;
                c = b - inv_phi * (b - a);
                fc = nondimensional_time(c, geometry.lambda, options.revolutions);
                if (!fc.valid) return fail("Multi-revolution minimum search left the valid domain.");
            } else {
                a = c;
                c = d;
                fc = fd;
                d = a + inv_phi * (b - a);
                fd = nondimensional_time(d, geometry.lambda, options.revolutions);
                if (!fd.valid) return fail("Multi-revolution minimum search left the valid domain.");
            }
        }
        const double minimum_x = std::midpoint(a, b);
        const TimeValue minimum_t = nondimensional_time(minimum_x, geometry.lambda, options.revolutions);
        if (!minimum_t.valid || target_t < minimum_t.time * (1.0 - 2.0e-13)) {
            return fail("No multi-revolution solution exists: requested flight time is below the branch minimum.");
        }
        if (std::abs(target_t - minimum_t.time) <= 2.0e-13 * std::max(1.0, minimum_t.time)) {
            x = minimum_x;
            iterations = minimum_iterations;
        } else {
            const bool lower = options.multi_revolution_branch == MultiRevolutionBranch::lower_path;
            const double left = lower ? minimum_left : minimum_x;
            const double right = lower ? minimum_x : minimum_right;
            const TimeValue left_value = nondimensional_time(left, geometry.lambda, options.revolutions);
            const TimeValue right_value = nondimensional_time(right, geometry.lambda, options.revolutions);
            const bool branch_is_bracketed = lower
                                                 ? left_value.valid && right_value.valid &&
                                                       left_value.time >= target_t && right_value.time <= target_t
                                                 : left_value.valid && right_value.valid &&
                                                       left_value.time <= target_t && right_value.time >= target_t;
            if (!branch_is_bracketed) {
                return fail("Could not bracket the requested multi-revolution branch.");
            }
            const auto root = bisect_root(left, right, target_t, geometry.lambda, options.revolutions,
                                          lower, options.max_iterations);
            x = root.first;
            iterations = minimum_iterations + root.second;
        }
    }

    const TimeValue final_t = nondimensional_time(x, geometry.lambda, options.revolutions);
    if (!final_t.valid) {
        return fail("Lambert root was non-finite after iteration.");
    }
    const double y_squared = 1.0 - geometry.lambda * geometry.lambda * (1.0 - x * x);
    if (y_squared < -1.0e-12) {
        return fail("Lambert root produced an invalid y parameter.");
    }
    const double y = std::sqrt(std::max(0.0, y_squared));
    const double gamma = std::sqrt(gravitational_parameter_m3_s2 * geometry.semiperimeter / 2.0);
    const double common = geometry.lambda * y + x;
    const double radial_common = geometry.lambda * y - x;
    const double vr1 = gamma * (radial_common - geometry.rho * common) / geometry.r1;
    const double vr2 = -gamma * (radial_common + geometry.rho * common) / geometry.r2;
    const double vt1 = gamma * geometry.sigma * (y + geometry.lambda * x) / geometry.r1;
    const double vt2 = gamma * geometry.sigma * (y + geometry.lambda * x) / geometry.r2;
    const Eigen::Vector3d v1 = vr1 * geometry.radial1 + vt1 * geometry.transverse1;
    const Eigen::Vector3d v2 = vr2 * geometry.radial2 + vt2 * geometry.transverse2;
    if (!v1.allFinite() || !v2.allFinite()) {
        return fail("Computed Lambert endpoint velocities are non-finite.");
    }

    Eigen::Vector3d propagated_position;
    if (!propagate_two_body_position(departure_position_m, v1, time_of_flight_s,
                                     gravitational_parameter_m3_s2, propagated_position)) {
        return fail("Universal-variable endpoint validation did not converge.");
    }
    const double position_residual = (propagated_position - arrival_position_m).norm();
    const double tof_residual = (final_t.time - target_t) / scale;
    if (!std::isfinite(position_residual) || !std::isfinite(tof_residual)) {
        return fail("Lambert residual validation produced a non-finite value.");
    }
    result.solution.departure_velocity_mps = v1;
    result.solution.arrival_velocity_mps = v2;
    result.solution.revolutions = options.revolutions;
    result.solution.branch = options.multi_revolution_branch;
    result.solution.position_residual_m = position_residual;
    result.solution.time_of_flight_residual_s = tof_residual;
    result.solution.iterations = iterations;
    if (position_residual > options.position_tolerance_m) {
        return fail("Computed solution failed endpoint closure tolerance (residual " +
                    std::to_string(position_residual) + " m).");
    }
    result.success = true;
    result.diagnostic = "Converged; endpoint closure verified with universal-variable two-body propagation.";
    return result;
}

} // namespace mycopernicus::solvers

