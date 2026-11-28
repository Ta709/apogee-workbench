// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MyCopernicus Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#pragma once

#include <Eigen/Core>

#include <cstddef>
#include <string>

namespace mycopernicus::solvers {

enum class TransferDirection {
    prograde,
    retrograde
};

// For M > 0 the two solutions straddle the TOF minimum in x; lower_path is
// the smaller-x root and upper_path is the larger-x root.
enum class MultiRevolutionBranch {
    lower_path,
    upper_path
};

struct LambertOptions {
    TransferDirection direction{TransferDirection::prograde};
    int revolutions{0};
    MultiRevolutionBranch multi_revolution_branch{MultiRevolutionBranch::lower_path};
    Eigen::Vector3d reference_normal{Eigen::Vector3d::UnitZ()};
    double position_tolerance_m{1.0e-3};
    std::size_t max_iterations{100};
};

struct LambertSolution {
    Eigen::Vector3d departure_velocity_mps{Eigen::Vector3d::Zero()};
    Eigen::Vector3d arrival_velocity_mps{Eigen::Vector3d::Zero()};
    int revolutions{0};
    MultiRevolutionBranch branch{MultiRevolutionBranch::lower_path};
    double position_residual_m{0.0};
    double time_of_flight_residual_s{0.0};
    std::size_t iterations{0};
};

struct LambertResult {
    bool success{false};
    LambertSolution solution{};
    std::string diagnostic;
};

// Izzo/Lancaster-Blanchard x-parameter solution for elliptic and hyperbolic
// transfers. For M > 0, both roots around the time-of-flight minimum exist;
// the requested branch selects one. Inputs and outputs are SI.
[[nodiscard]] LambertResult solve_lambert_izzo(
    const Eigen::Vector3d& departure_position_m,
    const Eigen::Vector3d& arrival_position_m,
    double time_of_flight_s,
    double gravitational_parameter_m3_s2,
    const LambertOptions& options = {});

} // namespace mycopernicus::solvers

