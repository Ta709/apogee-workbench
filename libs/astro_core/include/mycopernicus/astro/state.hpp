// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MyCopernicus Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#pragma once

#include <Eigen/Core>

#include <cmath>
#include <stdexcept>
#include <string>

namespace mycopernicus::astro {

struct Epoch final {
    // Seconds past J2000.0 on the TDB time scale (continuous SI seconds).
    // Propagation uses elapsed seconds near this reference to limit precision loss.
    double tdb_seconds{0.0};
};

enum class ReferenceFrame {
    J2000,
    EarthFixed,
    RTN,
    HeliocentricEcliptic,
    EarthMoonSynodic
};

[[nodiscard]] const char* to_string(ReferenceFrame frame) noexcept;
[[nodiscard]] ReferenceFrame reference_frame_from_string(const std::string& value);

// State vectors are SI. `center` is the origin/body identifier (e.g. "Earth",
// "Sun"); frame and center are independent and must match for direct operations.
struct CartesianState final {
    Epoch epoch{};
    ReferenceFrame frame{ReferenceFrame::J2000};
    std::string center{"Earth"};
    Eigen::Vector3d position_m{Eigen::Vector3d::Zero()};
    Eigen::Vector3d velocity_mps{Eigen::Vector3d::Zero()};
    double mass_kg{1.0};

    void validate() const;
};

[[nodiscard]] bool same_state_domain(const CartesianState& lhs, const CartesianState& rhs,
                                     double epoch_tolerance_seconds = 0.0) noexcept;

} // namespace mycopernicus::astro

