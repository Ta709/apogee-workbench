// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MyCopernicus Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#pragma once

#include "mycopernicus/astro/state.hpp"

#include <Eigen/Geometry>

#include <optional>
#include <stdexcept>

namespace mycopernicus::astro {

class FrameError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct FrameTransform final {
    Epoch epoch{};
    ReferenceFrame from_frame{ReferenceFrame::J2000};
    ReferenceFrame to_frame{ReferenceFrame::J2000};
    std::string from_center;
    std::string to_center;
    Eigen::Matrix3d rotation{Eigen::Matrix3d::Identity()};
    Eigen::Vector3d origin_position_m{Eigen::Vector3d::Zero()};
    Eigen::Vector3d origin_velocity_mps{Eigen::Vector3d::Zero()};
    Eigen::Vector3d omega_correction_radps{Eigen::Vector3d::Zero()};

    void validate(double orthogonality_tolerance = 1e-10) const;
    [[nodiscard]] CartesianState apply(const CartesianState& state) const;
    [[nodiscard]] FrameTransform inverse() const;
};

// IAU-76/FK5 precession (Lieske 1979) + IAU 1980 nutation truncated series.
// Engineering approximation: no UT1-UTC/EOP/polar motion/full IERS tables.
struct EarthOrientation final {
    double julian_centuries_tt{0.0};
    double precession_zeta_rad{0.0};
    double precession_theta_rad{0.0};
    double precession_z_rad{0.0};
    double mean_obliquity_rad{0.0};
    double nutation_longitude_rad{0.0};
    double nutation_obliquity_rad{0.0};
    double equation_of_equinoxes_rad{0.0};
    double gmst_rad{0.0};
    double gast_rad{0.0};
    Eigen::Matrix3d precession{Eigen::Matrix3d::Identity()};
    Eigen::Matrix3d nutation{Eigen::Matrix3d::Identity()};
    Eigen::Matrix3d earth_rotation{Eigen::Matrix3d::Identity()};
};

[[nodiscard]] EarthOrientation earth_orientation(Epoch epoch);

[[nodiscard]] FrameTransform inertial_transform(ReferenceFrame from_frame,
                                                ReferenceFrame to_frame,
                                                Epoch epoch,
                                                const std::string& center);
[[nodiscard]] FrameTransform rtn_transform(const CartesianState& reference_state);
[[nodiscard]] FrameTransform earth_moon_synodic_transform(
    Epoch epoch, const CartesianState& earth_state, const CartesianState& moon_state);

} // namespace mycopernicus::astro

