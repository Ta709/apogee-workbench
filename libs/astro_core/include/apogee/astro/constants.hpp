// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Apogee Workbench Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#pragma once

#include "apogee/astro/units.hpp"

#include <string>
#include <unordered_map>

namespace apogee::astro {

inline constexpr double astronomical_unit_m = 149597870700.0;
inline constexpr double solar_irradiance_at_1au_wm2 = 1361.0;
inline constexpr double speed_of_light_mps = 299792458.0;
inline constexpr double standard_gravity_mps2 = 9.80665;

struct BodyConstants final {
    std::string name;
    GravitationalParameter gm_m3ps2{1.0};
    Meters mean_radius_m{1.0};
    Meters equatorial_radius_m{1.0};
    double j2{0.0};
    double j3{0.0};
    double j4{0.0};
    double rotation_rate_radps{0.0};
    double axial_tilt_rad{0.0};
    std::string source;
};

// Values are conventional low-order reference constants; sources/versions are
// attached per entry and are not a claim of a dynamically updated geophysical model.
class BodyCatalog final {
public:
    [[nodiscard]] static const BodyConstants& get(const std::string& body_name);
    [[nodiscard]] static const std::unordered_map<std::string, BodyConstants>& all();
};

} // namespace apogee::astro

