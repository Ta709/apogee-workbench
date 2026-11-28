// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MyCopernicus Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#include "mycopernicus/astro/frames.hpp"

#include "mycopernicus/astro/constants.hpp"

#include <cmath>
#include <numbers>
#include <sstream>

namespace mycopernicus::astro {
namespace {
constexpr double arcsec_to_rad = std::numbers::pi / (180.0 * 3600.0);
constexpr double deg_to_rad = std::numbers::pi / 180.0;
constexpr double j2000_jd = 2451545.0;
constexpr double jd_per_century = 36525.0;
constexpr double seconds_per_day = 86400.0;

Eigen::Matrix3d rotation_x(double angle) {
    return Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitX()).toRotationMatrix();
}
Eigen::Matrix3d rotation_y(double angle) {
    return Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitY()).toRotationMatrix();
}
Eigen::Matrix3d rotation_z(double angle) {
    return Eigen::AngleAxisd(angle, Eigen::Vector3d::UnitZ()).toRotationMatrix();
}
double wrap_2pi(double angle) {
    constexpr double two_pi = 2.0 * std::numbers::pi;
    angle = std::fmod(angle, two_pi);
    if (angle < 0.0) angle += two_pi;
    return angle;
}
void require_finite_epoch(Epoch epoch) {
    if (!std::isfinite(epoch.tdb_seconds)) throw FrameError("frame transform epoch must be finite TDB seconds");
}

// IAU 1980 nutation truncated to dominant terms (arcseconds). This provides
// the requested precession/nutation structure without full IERS tables.
struct NutationTerm { int D; int M; int Mp; int F; int Om; double sin_psi; double t_sin_psi; double cos_eps; double t_cos_eps; };
constexpr NutationTerm nutation_terms[] = {
    {0,0,0,0,1,-171996,-174.2,92025,8.9},
    {-2,0,0,2,2,-13187,-1.6,5736,-3.1},
    {0,0,0,2,2,-2274,-0.2,977,-0.5},
    {0,0,0,0,2,2062,0.2,-895,0.5},
    {0,1,0,0,0,1426,-3.4,54,-0.1},
    {0,0,1,0,0,712,0.1,-7,0.0},
    {-2,1,0,2,2,-517,1.2,224,-0.6},
    {0,0,0,2,1,-386,-0.4,200,0.0},
    {0,0,1,2,2,-301,0.0,129,-0.1},
    {-2,-1,0,2,2,217,-0.5,-95,0.3},
    {-2,0,1,0,0,-158,0.0,0,0.0},
    {-2,0,0,2,1,129,0.1,-70,0.0},
    {0,0,-1,2,2,123,0.0,-53,0.0},
    {2,0,0,0,0,63,0.0,0,0.0},
    {0,0,1,0,1,63,0.1,-33,0.0},
    {2,0,-1,2,2,-59,0.0,26,0.0},
    {0,0,-1,0,1,-58,-0.1,32,0.0},
    {0,0,1,2,1,-51,0.0,27,0.0},
    {-2,0,2,0,0,48,0.0,0,0.0},
    {0,0,-2,2,1,46,0.0,-24,0.0},
    {2,0,0,2,2,-38,0.0,16,0.0},
    {0,0,2,2,2,-31,0.0,13,0.0},
    {0,0,2,0,0,29,0.0,0,0.0},
    {-2,0,1,2,2,29,0.0,-12,0.0},
    {0,0,0,2,0,26,0.0,0,0.0},
    {-2,0,0,2,0,-22,0.0,0,0.0},
    {0,0,-1,2,1,21,0.0,-10,0.0},
    {0,2,0,0,0,17,-0.1,0,0.0},
    {2,0,-1,0,1,16,0.0,-8,0.0},
    {-2,2,0,2,2,-16,0.1,7,0.0}
};
} // namespace

EarthOrientation earth_orientation(Epoch epoch) {
    require_finite_epoch(epoch);
    // Treat TDB seconds as TT for this engineering IAU-76/FK5 model.
    const double t = epoch.tdb_seconds / (jd_per_century * seconds_per_day);
    const double t2 = t * t;
    const double t3 = t2 * t;
    EarthOrientation out;
    out.julian_centuries_tt = t;

    // Lieske 1979 precession angles, arcseconds.
    const double zeta = (2306.2181 * t + 0.30188 * t2 + 0.017998 * t3) * arcsec_to_rad;
    const double theta = (2004.3109 * t - 0.42665 * t2 - 0.041833 * t3) * arcsec_to_rad;
    const double z = (2306.2181 * t + 1.09468 * t2 + 0.018203 * t3) * arcsec_to_rad;
    out.precession_zeta_rad = zeta;
    out.precession_theta_rad = theta;
    out.precession_z_rad = z;
    out.precession = rotation_z(-zeta) * rotation_y(theta) * rotation_z(-z);

    // IAU 1980 mean obliquity of date (arcseconds).
    out.mean_obliquity_rad = (84381.448 - 46.8150 * t - 0.00059 * t2 + 0.001813 * t3) * arcsec_to_rad;

    // Fundamental arguments (degrees -> rad), IAU 1980.
    const double l = deg_to_rad * std::fmod(485866.733 + (1325.0 * 1296000.0 + 715922.633) * t + 31.310 * t2 + 0.064 * t3, 1296000.0) / 3600.0;
    const double lp = deg_to_rad * std::fmod(1287099.804 + (99.0 * 1296000.0 + 1292581.224) * t - 0.577 * t2 - 0.012 * t3, 1296000.0) / 3600.0;
    const double f = deg_to_rad * std::fmod(335778.877 + (1342.0 * 1296000.0 + 295263.137) * t - 13.257 * t2 + 0.011 * t3, 1296000.0) / 3600.0;
    const double d = deg_to_rad * std::fmod(1072261.307 + (1236.0 * 1296000.0 + 1105601.328) * t - 6.891 * t2 + 0.019 * t3, 1296000.0) / 3600.0;
    const double om = deg_to_rad * std::fmod(450160.280 + (-5.0 * 1296000.0 - 482890.539) * t + 7.455 * t2 + 0.008 * t3, 1296000.0) / 3600.0;

    double dpsi_0_1mas = 0.0;
    double deps_0_1mas = 0.0;
    for (const auto& term : nutation_terms) {
        const double arg = term.D * d + term.M * l + term.Mp * lp + term.F * f + term.Om * om;
        dpsi_0_1mas += (term.sin_psi + term.t_sin_psi * t) * std::sin(arg);
        deps_0_1mas += (term.cos_eps + term.t_cos_eps * t) * std::cos(arg);
    }
    out.nutation_longitude_rad = dpsi_0_1mas * 1.0e-4 * arcsec_to_rad;
    out.nutation_obliquity_rad = deps_0_1mas * 1.0e-4 * arcsec_to_rad;

    const double eps_a = out.mean_obliquity_rad;
    const double eps = eps_a + out.nutation_obliquity_rad;
    out.nutation = rotation_x(eps_a).transpose() * rotation_z(out.nutation_longitude_rad) * rotation_x(eps);

    // GMST approximation (IAU 1982-like) using JD(TT) as proxy for UT1.
    const double jd = j2000_jd + epoch.tdb_seconds / seconds_per_day;
    const double du = jd - j2000_jd;
    const double gmst_deg = 280.46061837 + 360.98564736629 * du + 0.000387933 * t2 - t3 / 38710000.0;
    out.gmst_rad = wrap_2pi(gmst_deg * deg_to_rad);
    out.equation_of_equinoxes_rad = out.nutation_longitude_rad * std::cos(eps_a);
    out.gast_rad = wrap_2pi(out.gmst_rad + out.equation_of_equinoxes_rad);
    out.earth_rotation = rotation_z(out.gast_rad);
    return out;
}

void FrameTransform::validate(double orthogonality_tolerance) const {
    require_finite_epoch(epoch);
    if (from_center.empty() || to_center.empty()) throw FrameError("frame transform centers must not be empty");
    if (std::string(to_string(from_frame)) == "Unknown" || std::string(to_string(to_frame)) == "Unknown")
        throw FrameError("frame transform contains an invalid frame identifier");
    if (!rotation.allFinite() || !origin_position_m.allFinite() || !origin_velocity_mps.allFinite() ||
        !omega_correction_radps.allFinite()) throw FrameError("frame transform contains non-finite values");
    if (!(orthogonality_tolerance > 0.0 && std::isfinite(orthogonality_tolerance)))
        throw FrameError("orthogonality tolerance must be finite and positive");
    const Eigen::Matrix3d defect = rotation.transpose() * rotation - Eigen::Matrix3d::Identity();
    if (defect.norm() > orthogonality_tolerance || std::abs(rotation.determinant() - 1.0) > orthogonality_tolerance)
        throw FrameError("frame transform rotation must be a proper orthogonal matrix");
}

CartesianState FrameTransform::apply(const CartesianState& state) const {
    validate();
    state.validate();
    if (state.frame != from_frame || state.center != from_center)
        throw FrameError("state frame/center does not match transform source");
    if (std::abs(state.epoch.tdb_seconds - epoch.tdb_seconds) > 1e-8)
        throw FrameError("state epoch does not match time-tagged frame transform");
    const Eigen::Vector3d rotated_position = rotation * state.position_m;
    CartesianState result = state;
    result.frame = to_frame;
    result.center = to_center;
    result.position_m = rotated_position + origin_position_m;
    result.velocity_mps = rotation * state.velocity_mps + origin_velocity_mps +
                          omega_correction_radps.cross(rotated_position);
    result.validate();
    return result;
}

FrameTransform FrameTransform::inverse() const {
    validate();
    FrameTransform result;
    result.epoch = epoch;
    result.from_frame = to_frame;
    result.to_frame = from_frame;
    result.from_center = to_center;
    result.to_center = from_center;
    result.rotation = rotation.transpose();
    result.origin_position_m = -result.rotation * origin_position_m;
    result.omega_correction_radps = -result.rotation * omega_correction_radps;
    result.origin_velocity_mps = -result.rotation * origin_velocity_mps +
        result.rotation * omega_correction_radps.cross(origin_position_m);
    result.validate();
    return result;
}

FrameTransform inertial_transform(ReferenceFrame from_frame, ReferenceFrame to_frame,
                                  Epoch epoch, const std::string& center) {
    require_finite_epoch(epoch);
    if (center.empty()) throw FrameError("center must not be empty");
    FrameTransform transform;
    transform.epoch = epoch;
    transform.from_frame = from_frame;
    transform.to_frame = to_frame;
    transform.from_center = center;
    transform.to_center = center;
    if (from_frame == to_frame) return transform;

    if ((from_frame == ReferenceFrame::J2000 && to_frame == ReferenceFrame::EarthFixed) ||
        (from_frame == ReferenceFrame::EarthFixed && to_frame == ReferenceFrame::J2000)) {
        if (center != "Earth") throw FrameError("EarthFixed transforms require the Earth center");
        const EarthOrientation orientation = earth_orientation(epoch);
        const Eigen::Matrix3d np = orientation.nutation * orientation.precession;
        const Eigen::Matrix3d j2000_to_fixed = orientation.earth_rotation * np;
        if (from_frame == ReferenceFrame::J2000) {
            transform.rotation = j2000_to_fixed;
            transform.omega_correction_radps = Eigen::Vector3d(0.0, 0.0, -BodyCatalog::get("Earth").rotation_rate_radps);
        } else {
            transform.rotation = j2000_to_fixed.transpose();
            transform.omega_correction_radps = transform.rotation * Eigen::Vector3d(0.0, 0.0, BodyCatalog::get("Earth").rotation_rate_radps);
        }
        transform.validate();
        return transform;
    }

    if ((from_frame == ReferenceFrame::J2000 && to_frame == ReferenceFrame::HeliocentricEcliptic) ||
        (from_frame == ReferenceFrame::HeliocentricEcliptic && to_frame == ReferenceFrame::J2000)) {
        if (center != "Sun") throw FrameError("HeliocentricEcliptic transforms require the Sun center");
        constexpr double mean_obliquity_rad = 23.43928 * std::numbers::pi / 180.0;
        const Eigen::Matrix3d ecliptic_to_equatorial = rotation_x(mean_obliquity_rad);
        transform.rotation = from_frame == ReferenceFrame::J2000
            ? ecliptic_to_equatorial.transpose() : ecliptic_to_equatorial;
        transform.validate();
        return transform;
    }

    std::ostringstream message;
    message << "unsupported direct frame transform " << to_string(from_frame) << " -> " << to_string(to_frame)
            << "; use an explicit reference state for RTN/synodic frames";
    throw FrameError(message.str());
}

FrameTransform rtn_transform(const CartesianState& reference_state) {
    reference_state.validate();
    const double radius = reference_state.position_m.norm();
    const Eigen::Vector3d angular_momentum = reference_state.position_m.cross(reference_state.velocity_mps);
    const double h = angular_momentum.norm();
    if (!(radius > 0.0) || !(h > 1e-12)) throw FrameError("RTN undefined for zero radius or degenerate angular momentum");
    const Eigen::Vector3d r_hat = reference_state.position_m / radius;
    const Eigen::Vector3d n_hat = angular_momentum / h;
    const Eigen::Vector3d t_hat = n_hat.cross(r_hat);
    FrameTransform transform;
    transform.epoch = reference_state.epoch;
    transform.from_frame = reference_state.frame;
    transform.to_frame = ReferenceFrame::RTN;
    transform.from_center = reference_state.center;
    transform.to_center = reference_state.center;
    transform.rotation.row(0) = r_hat.transpose();
    transform.rotation.row(1) = t_hat.transpose();
    transform.rotation.row(2) = n_hat.transpose();
    transform.omega_correction_radps = Eigen::Vector3d(0.0, 0.0, -h / (radius * radius));
    transform.validate();
    return transform;
}

FrameTransform earth_moon_synodic_transform(Epoch epoch, const CartesianState& earth_state,
                                             const CartesianState& moon_state) {
    earth_state.validate();
    moon_state.validate();
    if (std::abs(earth_state.epoch.tdb_seconds - epoch.tdb_seconds) > 1e-8 ||
        std::abs(moon_state.epoch.tdb_seconds - epoch.tdb_seconds) > 1e-8 ||
        earth_state.frame != moon_state.frame || earth_state.center != moon_state.center)
        throw FrameError("Earth and Moon reference states must share requested epoch, frame, and origin");
    if (earth_state.frame == ReferenceFrame::EarthMoonSynodic)
        throw FrameError("synodic reference states must be expressed in a non-synodic frame");
    const Eigen::Vector3d separation = moon_state.position_m - earth_state.position_m;
    const Eigen::Vector3d relative_velocity = moon_state.velocity_mps - earth_state.velocity_mps;
    const double distance = separation.norm();
    const Eigen::Vector3d angular_momentum = separation.cross(relative_velocity);
    const double h = angular_momentum.norm();
    if (!(distance > 0.0) || !(h > 1e-12)) throw FrameError("Earth-Moon synodic axes are degenerate");
    const Eigen::Vector3d x_hat = separation / distance;
    const Eigen::Vector3d z_hat = angular_momentum / h;
    const Eigen::Vector3d y_hat = z_hat.cross(x_hat);
    const auto earth = BodyCatalog::get("Earth");
    const auto moon = BodyCatalog::get("Moon");
    const double earth_mass = earth.gm_m3ps2.value();
    const double moon_mass = moon.gm_m3ps2.value();
    const double moon_fraction = moon_mass / (earth_mass + moon_mass);
    const Eigen::Vector3d barycenter_position = earth_state.position_m + moon_fraction * separation;
    const Eigen::Vector3d barycenter_velocity = earth_state.velocity_mps + moon_fraction * relative_velocity;
    FrameTransform transform;
    transform.epoch = epoch;
    transform.from_frame = earth_state.frame;
    transform.to_frame = ReferenceFrame::EarthMoonSynodic;
    transform.from_center = earth_state.center;
    transform.to_center = "EarthMoonBarycenter";
    transform.rotation.row(0) = x_hat.transpose();
    transform.rotation.row(1) = y_hat.transpose();
    transform.rotation.row(2) = z_hat.transpose();
    transform.origin_position_m = -transform.rotation * barycenter_position;
    transform.origin_velocity_mps = -transform.rotation * barycenter_velocity;
    transform.omega_correction_radps = -transform.rotation * (angular_momentum / (distance * distance));
    transform.validate();
    return transform;
}

} // namespace mycopernicus::astro


