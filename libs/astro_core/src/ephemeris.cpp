// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Apogee Workbench Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#include "apogee/astro/ephemeris.hpp"

#include "apogee/astro/constants.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <string_view>
#include <utility>

namespace apogee::astro {
namespace {
constexpr double seconds_per_day = 86400.0;
constexpr double seconds_per_century = 36525.0 * seconds_per_day;
constexpr double min_epoch_seconds = -200.0 * 365.25 * seconds_per_day;
constexpr double max_epoch_seconds = 50.0 * 365.25 * seconds_per_day;
constexpr double degrees_to_radians = std::numbers::pi / 180.0;
constexpr double obliquity_j2000_rad = 23.43928 * degrees_to_radians;

struct JplPlanetElements final {
    std::string_view name;
    double a_au;
    double a_rate_au_per_century;
    double eccentricity;
    double eccentricity_rate_per_century;
    double inclination_deg;
    double inclination_rate_deg_per_century;
    double mean_longitude_deg;
    double mean_longitude_rate_deg_per_century;
    double perihelion_longitude_deg;
    double perihelion_rate_deg_per_century;
    double node_longitude_deg;
    double node_rate_deg_per_century;
    double long_period_b_deg{0.0};
    double long_period_c_deg{0.0};
    double long_period_s_deg{0.0};
    double long_period_f_deg{0.0};
};

// NASA/JPL approximate planetary elements, Table 1 (valid 1800--2050 AD).
// Provenance and accuracy limits are recorded in ARCHITECTURE.md and THIRD_PARTY_NOTICES.md.
constexpr std::array<JplPlanetElements, 8> jpl_elements{{
    {"Mercury", 0.38709927, 0.00000037, 0.20563593, 0.00001906,
     7.00497902, -0.00594749, 252.25032350, 149472.67411175,
     77.45779628, 0.16047689, 48.33076593, -0.12534081},
    {"Venus",   0.72333566, 0.00000390, 0.00677672, -0.00004107,
     3.39467605, -0.00078890, 181.97909950, 58517.81538729,
     131.60246718, 0.00268329, 76.67984255, -0.27769418},
    {"Earth",   1.00000261, 0.00000562, 0.01671123, -0.00004392,
     -0.00001531, -0.01294668, 100.46457166, 35999.37244981,
     102.93768193, 0.32327364, 0.0, 0.0},
    {"Mars",    1.52371034, 0.00001847, 0.09339410, 0.00007882,
     1.84969142, -0.00813131, -4.55343205, 19140.30268499,
     -23.94362959, 0.44441088, 49.55953891, -0.29257343},
    {"Jupiter", 5.20288700, -0.00011607, 0.04838624, -0.00013253,
     1.30439695, -0.00183714, 34.39644051, 3034.74612775,
     14.72847983, 0.21252668, 100.47390909, 0.20469106,
     -0.00012452, 0.06064060, -0.35635438, 38.35125000},
    {"Saturn",  9.53667594, -0.00125060, 0.05386179, -0.00050991,
     2.48599187, 0.00193609, 49.95424423, 1222.49362201,
     92.59887831, -0.41897216, 113.66242448, -0.28867794},
}};

Eigen::Matrix3d rotation_x(double angle) {
    return Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitX()).toRotationMatrix();
}
Eigen::Matrix3d rotation_z(double angle) {
    return Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitZ()).toRotationMatrix();
}

std::pair<Eigen::Vector3d, Eigen::Vector3d> keplerian_heliocentric(
    const JplPlanetElements& base, double t_centuries) {
    const double a = (base.a_au + base.a_rate_au_per_century * t_centuries) * astronomical_unit_m;
    const double e = base.eccentricity + base.eccentricity_rate_per_century * t_centuries;
    const double inclination = (base.inclination_deg + base.inclination_rate_deg_per_century * t_centuries) * degrees_to_radians;
    const double longitude = base.mean_longitude_deg + base.mean_longitude_rate_deg_per_century * t_centuries;
    const double perihelion = base.perihelion_longitude_deg + base.perihelion_rate_deg_per_century * t_centuries;
    const double node = base.node_longitude_deg + base.node_rate_deg_per_century * t_centuries;
    double mean_anomaly = longitude - perihelion +
        base.long_period_b_deg * t_centuries * t_centuries +
        base.long_period_c_deg * std::cos(base.long_period_f_deg * t_centuries * degrees_to_radians) +
        base.long_period_s_deg * std::sin(base.long_period_f_deg * t_centuries * degrees_to_radians);
    mean_anomaly = std::remainder(mean_anomaly * degrees_to_radians, 2.0 * std::numbers::pi);
    if (!(a > 0.0) || !(e >= 0.0 && e < 1.0))
        throw EphemerisError("JPL approximate elements produced invalid a/e for " + std::string(base.name));

    double eccentric_anomaly = mean_anomaly + e * std::sin(mean_anomaly);
    for (int iteration = 0; iteration < 20; ++iteration) {
        const double residual = eccentric_anomaly - e * std::sin(eccentric_anomaly) - mean_anomaly;
        const double correction = residual / (1.0 - e * std::cos(eccentric_anomaly));
        eccentric_anomaly -= correction;
        if (std::abs(correction) < 2.0e-15) break;
        if (iteration == 19) throw EphemerisError("Kepler equation failed to converge for " + std::string(base.name));
    }

    const double cos_e = std::cos(eccentric_anomaly);
    const double sin_e = std::sin(eccentric_anomaly);
    const double beta = std::sqrt(1.0 - e * e);
    const double mean_motion = std::sqrt(BodyCatalog::get("Sun").gm_m3ps2.value() / (a * a * a));
    const double denominator = 1.0 - e * cos_e;
    const Eigen::Vector3d position_perifocal(a * (cos_e - e), a * beta * sin_e, 0.0);
    const Eigen::Vector3d velocity_perifocal(-a * mean_motion * sin_e / denominator,
                                               a * mean_motion * beta * cos_e / denominator, 0.0);
    const double argument_perihelion = (perihelion - node) * degrees_to_radians;
    const Eigen::Matrix3d perifocal_to_ecliptic = rotation_z(node * degrees_to_radians) *
        rotation_x(inclination) * rotation_z(argument_perihelion);
    const Eigen::Matrix3d ecliptic_to_equatorial = rotation_x(obliquity_j2000_rad);
    const Eigen::Matrix3d transform = ecliptic_to_equatorial * perifocal_to_ecliptic;
    return {transform * position_perifocal, transform * velocity_perifocal};
}

std::pair<Eigen::Vector3d, Eigen::Vector3d> moon_geocentric(double epoch_seconds) {
    // Low-precision elliptic lunar orbit; the mean longitude, perigee, and node
    // rates include the dominant secular motion but omit lunar perturbations.
    constexpr double semimajor_axis_m = 384400000.0;
    constexpr double eccentricity = 0.0549;
    constexpr double inclination_deg = 5.145;
    constexpr double mean_longitude_j2000_deg = 218.316;
    constexpr double mean_longitude_rate_deg_day = 13.176396;
    constexpr double perigee_j2000_deg = 83.353;
    constexpr double perigee_rate_deg_day = 0.111404;
    constexpr double node_j2000_deg = 125.045;
    constexpr double node_rate_deg_day = -0.0529538;
    const double days = epoch_seconds / seconds_per_day;
    const double longitude = mean_longitude_j2000_deg + mean_longitude_rate_deg_day * days;
    const double perigee = perigee_j2000_deg + perigee_rate_deg_day * days;
    const double node = node_j2000_deg + node_rate_deg_day * days;
    const double mean_anomaly = std::remainder((longitude - perigee) * degrees_to_radians,
                                                2.0 * std::numbers::pi);
    const double mean_motion = (mean_longitude_rate_deg_day - perigee_rate_deg_day) *
                               degrees_to_radians / seconds_per_day;
    double eccentric_anomaly = mean_anomaly + eccentricity * std::sin(mean_anomaly);
    for (int iteration = 0; iteration < 20; ++iteration) {
        const double residual = eccentric_anomaly - eccentricity * std::sin(eccentric_anomaly) - mean_anomaly;
        const double correction = residual / (1.0 - eccentricity * std::cos(eccentric_anomaly));
        eccentric_anomaly -= correction;
        if (std::abs(correction) < 2.0e-15) break;
    }
    const double e = eccentricity;
    const double beta = std::sqrt(1.0 - e * e);
    const double cos_e = std::cos(eccentric_anomaly);
    const double sin_e = std::sin(eccentric_anomaly);
    const double denominator = 1.0 - e * cos_e;
    const Eigen::Vector3d position_perifocal(semimajor_axis_m * (cos_e - e),
        semimajor_axis_m * beta * sin_e, 0.0);
    const Eigen::Vector3d velocity_perifocal(-semimajor_axis_m * mean_motion * sin_e / denominator,
        semimajor_axis_m * mean_motion * beta * cos_e / denominator, 0.0);
    const double argument_perigee = (perigee - node) * degrees_to_radians;
    const Eigen::Matrix3d perifocal_to_ecliptic = rotation_z(node * degrees_to_radians) *
        rotation_x(inclination_deg * degrees_to_radians) * rotation_z(argument_perigee);
    const Eigen::Matrix3d ecliptic_to_equatorial = rotation_x(obliquity_j2000_rad);
    const Eigen::Matrix3d transform = ecliptic_to_equatorial * perifocal_to_ecliptic;
    return {transform * position_perifocal, transform * velocity_perifocal};
}

std::pair<Eigen::Vector3d, Eigen::Vector3d> heliocentric_state(const std::string& body, double epoch_seconds) {
    if (body == "Sun") return {Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero()};
    const double t_centuries = epoch_seconds / seconds_per_century;
    if (body == "Moon") {
        const auto earth = keplerian_heliocentric(jpl_elements[0], t_centuries);
        const auto moon_relative = moon_geocentric(epoch_seconds);
        const double lunar_mass_fraction = BodyCatalog::get("Moon").gm_m3ps2.value() /
            (BodyCatalog::get("Earth").gm_m3ps2.value() + BodyCatalog::get("Moon").gm_m3ps2.value());
        // JPL elements describe the Earth-Moon barycenter, so recover Earth and Moon
        // centers from the barycenter and the geocentric relative vector.
        return {earth.first + (1.0 - lunar_mass_fraction) * moon_relative.first,
                earth.second + (1.0 - lunar_mass_fraction) * moon_relative.second};
    }
    for (const auto& elements : jpl_elements) {
        if (body == elements.name) {
            auto state = keplerian_heliocentric(elements, t_centuries);
            if (body == "Earth") {
                const auto moon_relative = moon_geocentric(epoch_seconds);
                const double lunar_mass_fraction = BodyCatalog::get("Moon").gm_m3ps2.value() /
                    (BodyCatalog::get("Earth").gm_m3ps2.value() + BodyCatalog::get("Moon").gm_m3ps2.value());
                state.first -= lunar_mass_fraction * moon_relative.first;
                state.second -= lunar_mass_fraction * moon_relative.second;
            }
            return state;
        }
    }
    throw EphemerisError("unsupported JPL approximate body: " + body);
}

CartesianState make_state(Epoch epoch, const std::string& center,
                          const Eigen::Vector3d& position, const Eigen::Vector3d& velocity) {
    CartesianState result;
    result.epoch = epoch;
    result.frame = ReferenceFrame::J2000;
    result.center = center;
    result.position_m = position;
    result.velocity_mps = velocity;
    result.mass_kg = 1.0;
    result.validate();
    return result;
}
} // namespace

std::string LowPrecisionAnalyticEphemeris::id() const { return "jpl-approximate-kepler-elements-1800-2050-v1"; }
std::string LowPrecisionAnalyticEphemeris::fidelity_statement() const {
    return "Low precision JPL approximate Keplerian planetary elements (1800-2050) plus a secular elliptic lunar orbit; "
           "not VSOP87, not a numerically integrated DE ephemeris, and unsuitable for precision navigation or close approaches.";
}

EphemerisState LowPrecisionAnalyticEphemeris::state(const std::string& body,
                                                      const std::string& center,
                                                      Epoch epoch) const {
    if (!std::isfinite(epoch.tdb_seconds) || epoch.tdb_seconds < min_epoch_seconds || epoch.tdb_seconds > max_epoch_seconds)
        throw EphemerisError("JPL approximate elements are supported only from 1800-01-01 through 2050-12-31 TDB");
    auto supported = [](const std::string& n){ return n=="Sun"||n=="Mercury"||n=="Venus"||n=="Earth"||n=="Moon"||n=="Mars"||n=="Jupiter"||n=="Saturn"; };
    if (!supported(body)) throw EphemerisError("unsupported analytic body: " + body);
    if (!supported(center)) throw EphemerisError("unsupported analytic center: " + center);
    const auto body_state = heliocentric_state(body, epoch.tdb_seconds);
    const auto center_state = heliocentric_state(center, epoch.tdb_seconds);
    return {body, make_state(epoch, center, body_state.first - center_state.first,
                             body_state.second - center_state.second), id(), fidelity_statement()};
}

} // namespace apogee::astro


