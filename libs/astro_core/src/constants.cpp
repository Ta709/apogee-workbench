// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Apogee Workbench Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#include "apogee/astro/constants.hpp"
#include "apogee/astro/state.hpp"

#include <cmath>
#include <stdexcept>
#include <unordered_map>

namespace apogee::astro {
namespace {
const std::unordered_map<std::string, BodyConstants>& catalog_data() {
    static const std::unordered_map<std::string, BodyConstants> bodies{
        {"Sun", {"Sun", GravitationalParameter(1.32712440018e20), Meters(695700000.0),
                 Meters(695700000.0), 0.0, 0.0, 0.0, 2.86533e-6, 0.1265364,
                 "IAU 2015 nominal solar/planetary values; GM from DE430-era constants"}},
        {"Mercury", {"Mercury", GravitationalParameter(2.2032e13), Meters(2439700.0),
                     Meters(2439700.0), 5.03e-5, 0.0, 0.0, 1.24001e-6, 0.0005934,
                     "NASA/JPL planetary constants; low-degree gravity"}},
        {"Venus", {"Venus", GravitationalParameter(3.24858599e14), Meters(6051800.0),
                    Meters(6051800.0), 4.458e-6, 0.0, 0.0, -2.9924e-7, 3.096e-3,
                    "NASA/JPL planetary fact sheet values; low-degree Venus gravity"}},
        {"Earth", {"Earth", GravitationalParameter(3.986004418e14), Meters(6371008.4),
                   Meters(6378136.6), 1.08262668e-3, -2.5324105e-6, -1.6198976e-6,
                   7.2921150e-5, 0.4090926, "WGS-84/EGM2008 conventional constants; low-degree zonals"}},
        {"Moon", {"Moon", GravitationalParameter(4.9048695e12), Meters(1737400.0),
                   Meters(1738100.0), 2.03263e-4, 0.0, 0.0, 2.6617e-6, 0.026920,
                   "DE430-era lunar GM and mean/equatorial radii; low-degree J2"}},
        {"Mars", {"Mars", GravitationalParameter(4.282837e13), Meters(3389500.0),
                   Meters(3396190.0), 1.96045e-3, 0.0, 0.0, 7.0882181e-5, 0.439648,
                   "MRO/IAU conventional Mars reference constants; low-degree J2"}},
        {"Jupiter", {"Jupiter", GravitationalParameter(1.26686534e17), Meters(69911000.0),
                      Meters(71492000.0), 1.4696572e-2, 0.0, -5.8714e-4, 1.7585e-4, 0.054628,
                      "NASA/JPL planetary constants; low-degree zonal terms"}},
        {"Saturn", {"Saturn", GravitationalParameter(3.7931187e16), Meters(58232000.0),
                     Meters(60268000.0), 1.6298e-2, 0.0, -9.15e-4, 1.63788e-4, 0.466526,
                     "NASA/JPL planetary constants; low-degree zonal terms"}},
    };
    return bodies;
}
} // namespace

const BodyConstants& BodyCatalog::get(const std::string& body_name) {
    const auto& data = catalog_data();
    const auto it = data.find(body_name);
    if (it == data.end()) throw std::out_of_range("unknown body constants: " + body_name);
    return it->second;
}

const std::unordered_map<std::string, BodyConstants>& BodyCatalog::all() { return catalog_data(); }

const char* to_string(ReferenceFrame frame) noexcept {
    switch (frame) {
    case ReferenceFrame::J2000: return "J2000";
    case ReferenceFrame::EarthFixed: return "EarthFixed";
    case ReferenceFrame::RTN: return "RTN";
    case ReferenceFrame::HeliocentricEcliptic: return "HeliocentricEcliptic";
    case ReferenceFrame::EarthMoonSynodic: return "EarthMoonSynodic";
    }
    return "Unknown";
}

ReferenceFrame reference_frame_from_string(const std::string& value) {
    for (const auto frame : {ReferenceFrame::J2000, ReferenceFrame::EarthFixed,
                             ReferenceFrame::RTN, ReferenceFrame::HeliocentricEcliptic,
                             ReferenceFrame::EarthMoonSynodic}) {
        if (value == to_string(frame)) return frame;
    }
    throw std::invalid_argument("unknown reference frame: " + value);
}

void CartesianState::validate() const {
    if (!std::isfinite(epoch.tdb_seconds)) throw std::invalid_argument("state epoch must be finite TDB seconds");
    if (center.empty()) throw std::invalid_argument("state center must not be empty");
    if (std::string(to_string(frame)) == "Unknown") throw std::invalid_argument("state reference frame is invalid");
    if (!position_m.allFinite() || !velocity_mps.allFinite())
        throw std::invalid_argument("state vectors must contain finite SI values");
    if (!(std::isfinite(mass_kg) && mass_kg > 0.0))
        throw std::invalid_argument("spacecraft mass must be finite and positive");
}

bool same_state_domain(const CartesianState& lhs, const CartesianState& rhs,
                       double epoch_tolerance_seconds) noexcept {
    return lhs.frame == rhs.frame && lhs.center == rhs.center &&
           std::isfinite(epoch_tolerance_seconds) && epoch_tolerance_seconds >= 0.0 &&
           std::abs(lhs.epoch.tdb_seconds - rhs.epoch.tdb_seconds) <= epoch_tolerance_seconds;
}

} // namespace apogee::astro


