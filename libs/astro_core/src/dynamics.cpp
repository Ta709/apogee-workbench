// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MyCopernicus Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#include "mycopernicus/astro/dynamics.hpp"

#include <Eigen/Geometry>

#include <array>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace mycopernicus::astro {
namespace {
void require_inertial(const ForceContext& context, const std::string& model) {
    if (context.frame != ReferenceFrame::J2000 && context.frame != ReferenceFrame::HeliocentricEcliptic)
        throw std::invalid_argument(model + " requires an inertial frame; received " + to_string(context.frame));
}

Eigen::Vector3d zonal_acceleration(const BodyConstants& body, const Eigen::Vector3d& position_m) {
    const double r = position_m.norm();
    if (!(r > 0.0)) throw std::domain_error("zonal gravity is singular at the body center");
    const double s = position_m.z() / r;
    const double c = std::hypot(position_m.x(), position_m.y()) / r;
    const double s2 = s * s;
    const double s3 = s2 * s;
    const double s4 = s2 * s2;
    const std::array<double, 3> legendre{
        0.5 * (3.0 * s2 - 1.0),
        0.5 * (5.0 * s3 - 3.0 * s),
        0.125 * (35.0 * s4 - 30.0 * s2 + 3.0)};
    const std::array<double, 3> legendre_derivative{
        3.0 * s,
        0.5 * (15.0 * s2 - 3.0),
        0.5 * (35.0 * s3 - 15.0 * s)};
    const std::array<double, 3> coefficients{body.j2, body.j3, body.j4};
    const double radius_ratio = body.equatorial_radius_m.value() / r;
    double radial_factor = 1.0;
    double latitude_acceleration = 0.0;
    double radius_power = radius_ratio * radius_ratio;
    for (std::size_t index = 0; index < coefficients.size(); ++index) {
        const double degree = static_cast<double>(index + 2);
        const double term = coefficients[index] * radius_power;
        radial_factor -= (degree + 1.0) * term * legendre[index];
        latitude_acceleration -= term * legendre_derivative[index] * c;
        radius_power *= radius_ratio;
    }
    const Eigen::Vector3d radial = position_m / r;
    const double horizontal = std::hypot(position_m.x(), position_m.y());
    Eigen::Vector3d north = Eigen::Vector3d::Zero();
    if (horizontal > 0.0)
        north = Eigen::Vector3d(-s * position_m.x() / horizontal,
                                -s * position_m.y() / horizontal,
                                c);
    const double gm_over_r2 = body.gm_m3ps2.value() / (r * r);
    return (-gm_over_r2 * radial_factor) * radial + (gm_over_r2 * latitude_acceleration) * north;
}
}

IntegratedState pack_state(const CartesianState& state) {
    state.validate();
    IntegratedState result;
    result << state.position_m, state.velocity_mps, state.mass_kg;
    return result;
}

CartesianState unpack_state(const IntegratedState& vector, Epoch epoch,
                            ReferenceFrame frame, const std::string& center) {
    if (!vector.allFinite() || !(vector[6] > 0.0))
        throw std::invalid_argument("integrated state must be finite with positive mass");
    CartesianState result;
    result.epoch = epoch; result.frame = frame; result.center = center;
    result.position_m = vector.template segment<3>(0);
    result.velocity_mps = vector.template segment<3>(3);
    result.mass_kg = vector[6];
    result.validate();
    return result;
}

PointMassGravity::PointMassGravity(GravitationalParameter gm) : gm_(gm) {
    if (!(gm.value() > 0.0)) throw std::invalid_argument("point-mass GM must be positive");
}
Eigen::Vector3d PointMassGravity::acceleration_mps2(const CartesianState& state,
                                                     const ForceContext& context) const {
    state.validate();
    require_inertial(context, "point-mass gravity");
    const double r = state.position_m.norm();
    if (!(r > 0.0)) throw std::domain_error("point-mass gravity is singular at the center");
    return -gm_.value() * state.position_m / (r * r * r);
}
std::string PointMassGravity::id() const { return "point-mass"; }

J2Gravity::J2Gravity(BodyConstants body) : body_(std::move(body)) {
    if (!(body_.gm_m3ps2.value() > 0.0) || !(body_.equatorial_radius_m.value() > 0.0) ||
        !std::isfinite(body_.j2)) throw std::invalid_argument("invalid constants for J2 gravity");
}
Eigen::Vector3d J2Gravity::acceleration_mps2(const CartesianState& state,
                                              const ForceContext& context) const {
    state.validate();
    if (context.frame != ReferenceFrame::EarthFixed)
        throw std::invalid_argument("J2 gravity requires body-fixed equatorial coordinates");
    if (context.center != body_.name)
        throw std::invalid_argument("J2 gravity body does not match the state center");
    const Eigen::Vector3d& rvec = state.position_m;
    const double r2 = rvec.squaredNorm();
    const double r = std::sqrt(r2);
    if (!(r > 0.0)) throw std::domain_error("J2 gravity is singular at the body center");
    const double z2_r2 = rvec.z() * rvec.z() / r2;
    const double factor = 1.5 * body_.j2 * body_.gm_m3ps2.value() *
                          std::pow(body_.equatorial_radius_m.value(), 2) / std::pow(r, 5);
    return factor * Eigen::Vector3d(rvec.x() * (5.0 * z2_r2 - 1.0),
                                    rvec.y() * (5.0 * z2_r2 - 1.0),
                                    rvec.z() * (5.0 * z2_r2 - 3.0));
}
std::string J2Gravity::id() const { return body_.name + "-J2"; }

ZonalGravity::ZonalGravity(BodyConstants body) : body_(std::move(body)) {
    if (!(body_.gm_m3ps2.value() > 0.0) || !(body_.equatorial_radius_m.value() > 0.0) ||
        !std::isfinite(body_.j2) || !std::isfinite(body_.j3) || !std::isfinite(body_.j4))
        throw std::invalid_argument("invalid constants for zonal gravity");
}
Eigen::Vector3d ZonalGravity::acceleration_mps2(const CartesianState& state,
                                                 const ForceContext& context) const {
    state.validate();
    if (context.frame != ReferenceFrame::EarthFixed)
        throw std::invalid_argument("zonal gravity through J4 requires body-fixed equatorial coordinates");
    if (context.center != body_.name)
        throw std::invalid_argument("zonal gravity body does not match the state center");
    return zonal_acceleration(body_, state.position_m);
}
std::string ZonalGravity::id() const { return body_.name + "-zonal-J2-J4"; }

AtmosphericDrag::AtmosphericDrag(BodyConstants body, double drag_coefficient, double reference_area_m2,
                                 AtmosphereModelKind model)
    : body_(std::move(body)), drag_coefficient_(drag_coefficient), reference_area_m2_(reference_area_m2),
      model_(model) {
    if (!(body_.gm_m3ps2.value() > 0.0) || !(body_.equatorial_radius_m.value() > 0.0) ||
        !std::isfinite(body_.rotation_rate_radps) || !std::isfinite(drag_coefficient_) ||
        drag_coefficient_ < 0.0 || !std::isfinite(reference_area_m2_) || reference_area_m2_ < 0.0)
        throw std::invalid_argument("invalid atmosphere body, drag coefficient, or reference area");
}

double AtmosphericDrag::density_kgm3(double altitude_m, AtmosphereModelKind model) {
    if (!std::isfinite(altitude_m)) throw std::invalid_argument("atmosphere altitude must be finite metres");
    const double h = std::max(0.0, altitude_m);
    struct ExponentialDatum { double altitude_m; double density_kgm3; double scale_height_m; };
    // Values transcribed from the user's installed GMAT R2025a EarthExponentialAtmosphereData.txt.
    // See THIRD_PARTY_NOTICES.md; this is a low-fidelity exponential density table, not NRLMSISE.
    static constexpr std::array<ExponentialDatum, 28> earth_data{{
        {0.0,1.225,7249.0},{25000.0,3.899e-2,6349.0},{30000.0,1.774e-2,6682.0},
        {40000.0,3.972e-3,7554.0},{50000.0,1.057e-3,8382.0},{60000.0,3.206e-4,7714.0},
        {70000.0,8.770e-5,6549.0},{80000.0,1.905e-5,5799.0},{90000.0,3.396e-6,5382.0},
        {100000.0,5.297e-7,5877.0},{110000.0,9.661e-8,7263.0},{120000.0,2.438e-8,9473.0},
        {130000.0,8.484e-9,12636.0},{140000.0,3.845e-9,16149.0},{150000.0,2.070e-9,22523.0},
        {180000.0,5.464e-10,29740.0},{200000.0,2.789e-10,37105.0},{250000.0,7.248e-11,45546.0},
        {300000.0,2.418e-11,53628.0},{350000.0,9.518e-12,53298.0},{400000.0,3.725e-12,58515.0},
        {450000.0,1.585e-12,60828.0},{500000.0,6.967e-13,63822.0},{600000.0,1.454e-13,71835.0},
        {700000.0,3.614e-14,88667.0},{800000.0,1.170e-14,124640.0},{900000.0,5.245e-15,181050.0},
        {1000000.0,3.019e-15,268000.0}}};

    if (model == AtmosphereModelKind::ExponentialReference) {
        std::size_t index = 0;
        while (index + 1 < earth_data.size() && h >= earth_data[index + 1].altitude_m) ++index;
        return earth_data[index].density_kgm3 *
               std::exp(-(h - earth_data[index].altitude_m) / earth_data[index].scale_height_m);
    }

    // US Standard Atmosphere 1976 geopotential layers through 86 km. The higher
    // thermosphere is continued with the cited exponential reference table.
    constexpr double gas_constant_air = 287.05287;
    constexpr double g0 = standard_gravity_mps2;
    struct Layer { double base_altitude_m; double base_temperature_k; double base_pressure_pa; double lapse_kpm; };
    static constexpr std::array<Layer, 8> layers{{
        {0.0,288.15,101325.0,-0.0065}, {11000.0,216.65,22632.06,0.0},
        {20000.0,216.65,5474.889,0.0010}, {32000.0,228.65,868.0187,0.0028},
        {47000.0,270.65,110.9063,0.0}, {51000.0,270.65,66.93887,-0.0028},
        {71000.0,214.65,3.956420,-0.0020}, {84852.0,186.946,0.3734,0.0}}};
    if (h >= 86000.0) {
        std::size_t index = 0;
        while (index + 1 < earth_data.size() && h >= earth_data[index + 1].altitude_m) ++index;
        return earth_data[index].density_kgm3 *
               std::exp(-(h - earth_data[index].altitude_m) / earth_data[index].scale_height_m);
    }
    std::size_t index = 0;
    while (index + 1 < layers.size() && h >= layers[index + 1].base_altitude_m) ++index;
    const auto& layer = layers[index];
    const double delta_h = h - layer.base_altitude_m;
    const double temperature = layer.base_temperature_k + layer.lapse_kpm * delta_h;
    const double pressure = layer.lapse_kpm == 0.0
        ? layer.base_pressure_pa * std::exp(-g0 * delta_h / (gas_constant_air * layer.base_temperature_k))
        : layer.base_pressure_pa * std::pow(temperature / layer.base_temperature_k,
                                            -g0 / (layer.lapse_kpm * gas_constant_air));
    return pressure / (gas_constant_air * temperature);
}

Eigen::Vector3d AtmosphericDrag::acceleration_mps2(const CartesianState& state,
                                                    const ForceContext& context) const {
    state.validate();
    if (context.center != body_.name)
        throw std::invalid_argument("atmospheric drag body does not match the state center");
    if (context.frame != ReferenceFrame::J2000 && context.frame != ReferenceFrame::EarthFixed)
        throw std::invalid_argument("atmospheric drag requires J2000 or the body's EarthFixed frame");
    Eigen::Vector3d relative_velocity = state.velocity_mps;
    if (context.frame == ReferenceFrame::J2000) {
        const Eigen::Vector3d angular_velocity(0.0, 0.0, body_.rotation_rate_radps);
        relative_velocity -= angular_velocity.cross(state.position_m);
    }
    const double speed = relative_velocity.norm();
    if (speed == 0.0 || drag_coefficient_ == 0.0 || reference_area_m2_ == 0.0)
        return Eigen::Vector3d::Zero();
    const double altitude = state.position_m.norm() - body_.equatorial_radius_m.value();
    const double density = density_kgm3(altitude, model_);
    return (-0.5 * drag_coefficient_ * reference_area_m2_ * density * speed / state.mass_kg) * relative_velocity;
}
std::string AtmosphericDrag::id() const { return body_.name + "-drag"; }

SolarRadiationPressure::SolarRadiationPressure(double reflectivity_coefficient, double reference_area_m2,
                                               Meters occulting_body_radius_m, SunPositionProvider sun_position)
    : reflectivity_coefficient_(reflectivity_coefficient), reference_area_m2_(reference_area_m2),
      occulting_body_radius_m_(occulting_body_radius_m), sun_position_(std::move(sun_position)) {
    if (!std::isfinite(reflectivity_coefficient_) || reflectivity_coefficient_ < 0.0 ||
        !std::isfinite(reference_area_m2_) || reference_area_m2_ < 0.0 ||
        !(occulting_body_radius_m_.value() >= 0.0) || !sun_position_)
        throw std::invalid_argument("invalid SRP coefficient, area, occulting radius, or Sun provider");
}

double SolarRadiationPressure::shadow_margin_m(const CartesianState& state, const ForceContext& context) const {
    const Eigen::Vector3d sun = sun_position_(context.epoch);
    if (!sun.allFinite() || !(sun.norm() > 0.0)) throw std::domain_error("SRP Sun provider returned an invalid position");
    const Eigen::Vector3d sun_axis = sun.normalized();
    const double axial = state.position_m.dot(sun_axis);
    const Eigen::Vector3d perpendicular = state.position_m - axial * sun_axis;
    return std::max(axial, perpendicular.norm() - occulting_body_radius_m_.value());
}

bool SolarRadiationPressure::is_eclipsed(const CartesianState& state, const ForceContext& context) const {
    return occulting_body_radius_m_.value() > 0.0 && shadow_margin_m(state, context) < 0.0;
}

Eigen::Vector3d SolarRadiationPressure::acceleration_mps2(const CartesianState& state,
                                                           const ForceContext& context) const {
    state.validate();
    require_inertial(context, "solar radiation pressure");
    if (reference_area_m2_ == 0.0 || reflectivity_coefficient_ == 0.0 || is_eclipsed(state, context))
        return Eigen::Vector3d::Zero();
    const Eigen::Vector3d sun_to_spacecraft = state.position_m - sun_position_(context.epoch);
    const double distance = sun_to_spacecraft.norm();
    if (!(distance > 0.0)) throw std::domain_error("SRP spacecraft is at the Sun position");
    constexpr double pressure_at_1au = solar_irradiance_at_1au_wm2 / speed_of_light_mps;
    const double pressure = pressure_at_1au * std::pow(astronomical_unit_m / distance, 2);
    return (pressure * reflectivity_coefficient_ * reference_area_m2_ / state.mass_kg) *
           sun_to_spacecraft.normalized();
}
std::string SolarRadiationPressure::id() const { return "cannonball-srp-cylindrical-shadow"; }

EarthMoonCR3BP::EarthMoonCR3BP(GravitationalParameter earth_gm, GravitationalParameter moon_gm,
                               Meters separation_m)
    : earth_gm_(earth_gm), moon_gm_(moon_gm), separation_m_(separation_m) {
    const double total_gm = earth_gm_.value() + moon_gm_.value();
    if (!(earth_gm_.value() > 0.0) || !(moon_gm_.value() > 0.0) || !(separation_m_.value() > 0.0) ||
        !std::isfinite(total_gm))
        throw std::invalid_argument("CR3BP masses and separation must be positive and finite");
    mass_parameter_ = moon_gm_.value() / total_gm;
    angular_rate_radps_ = std::sqrt(total_gm / std::pow(separation_m_.value(), 3));
}
Eigen::Vector3d EarthMoonCR3BP::acceleration_mps2(const CartesianState& state,
                                                  const ForceContext& context) const {
    state.validate();
    if (context.frame != ReferenceFrame::EarthMoonSynodic)
        throw std::invalid_argument("Earth-Moon CR3BP dynamics require the EarthMoonSynodic frame");
    if (context.center != "EarthMoonBarycenter")
        throw std::invalid_argument("Earth-Moon CR3BP state origin must be EarthMoonBarycenter");
    const double distance = separation_m_.value();
    const Eigen::Vector3d earth_position(-mass_parameter_ * distance, 0.0, 0.0);
    const Eigen::Vector3d moon_position((1.0 - mass_parameter_) * distance, 0.0, 0.0);
    const Eigen::Vector3d relative_earth = state.position_m - earth_position;
    const Eigen::Vector3d relative_moon = state.position_m - moon_position;
    const double earth_range = relative_earth.norm();
    const double moon_range = relative_moon.norm();
    if (!(earth_range > 0.0) || !(moon_range > 0.0))
        throw std::domain_error("CR3BP gravity is singular at a primary center");
    const Eigen::Vector3d omega(0.0, 0.0, angular_rate_radps_);
    const Eigen::Vector3d gravity = -earth_gm_.value() * relative_earth / std::pow(earth_range, 3) -
                                   moon_gm_.value() * relative_moon / std::pow(moon_range, 3);
    return gravity - 2.0 * omega.cross(state.velocity_mps) - omega.cross(omega.cross(state.position_m));
}
std::string EarthMoonCR3BP::id() const { return "earth-moon-cr3bp-rotating"; }

ThirdBodyGravity::ThirdBodyGravity(GravitationalParameter gm, Eigen::Vector3d body_position_m)
    : gm_(gm), body_position_m_(std::move(body_position_m)) {
    if (!(gm.value() > 0.0) || !body_position_m_.allFinite() || !(body_position_m_.norm() > 0.0))
        throw std::invalid_argument("third-body GM and fixed inertial position must be valid");
}
Eigen::Vector3d ThirdBodyGravity::acceleration_mps2(const CartesianState& state,
                                                    const ForceContext& context) const {
    state.validate();
    require_inertial(context, "third-body gravity");
    const Eigen::Vector3d relative = body_position_m_ - state.position_m;
    const double d = relative.norm();
    const double rb = body_position_m_.norm();
    if (!(d > 0.0)) throw std::domain_error("third-body gravity is singular at third-body position");
    return gm_.value() * (relative / (d * d * d) - body_position_m_ / (rb * rb * rb));
}
std::string ThirdBodyGravity::id() const { return "third-body-point-mass"; }

ConstantThrust::ConstantThrust(Newtons thrust, Eigen::Vector3d direction_inertial,
                               Seconds specific_impulse_seconds)
    : thrust_(thrust), direction_(std::move(direction_inertial)), isp_(specific_impulse_seconds) {
    if (thrust.value() < 0.0 || !(isp_.value() > 0.0) || !direction_.allFinite() ||
        std::abs(direction_.norm() - 1.0) > 1e-10)
        throw std::invalid_argument("constant thrust requires nonnegative thrust, positive Isp, unit direction");
}
Eigen::Vector3d ConstantThrust::acceleration_mps2(const CartesianState& state,
                                                  const ForceContext& context) const {
    state.validate();
    require_inertial(context, "constant thrust");
    if (!(state.mass_kg > 0.0)) throw std::domain_error("thrust requires positive spacecraft mass");
    return (thrust_.value() / state.mass_kg) * direction_;
}
double ConstantThrust::mass_rate_kgps(const CartesianState&, const ForceContext&) const {
    return -thrust_.value() / (isp_.value() * standard_gravity_mps2);
}
std::string ConstantThrust::id() const { return "constant-thrust"; }

DynamicsModel::DynamicsModel(std::vector<std::shared_ptr<const ForceModel>> force_models)
    : force_models_(std::move(force_models)) {
    if (force_models_.empty()) throw std::invalid_argument("dynamics model requires at least one force model");
    for (const auto& model : force_models_)
        if (!model) throw std::invalid_argument("dynamics model contains a null force model");
}

IntegratedState DynamicsModel::derivative(Epoch epoch, const IntegratedState& vector,
                                          ReferenceFrame frame, const std::string& center) const {
    if (!vector.allFinite() || !(vector[6] > 0.0))
        throw std::domain_error("dynamics state is non-finite or has nonpositive mass");
    const CartesianState state = unpack_state(vector, epoch, frame, center);
    const ForceContext context{epoch, frame, center};
    Eigen::Vector3d acceleration = Eigen::Vector3d::Zero();
    double mass_rate = 0.0;
    for (const auto& model : force_models_) {
        acceleration += model->acceleration_mps2(state, context);
        mass_rate += model->mass_rate_kgps(state, context);
    }
    if (!acceleration.allFinite() || !std::isfinite(mass_rate))
        throw std::domain_error("force model produced a non-finite derivative");
    IntegratedState result;
    result << state.velocity_mps, acceleration, mass_rate;
    return result;
}
const std::vector<std::shared_ptr<const ForceModel>>& DynamicsModel::force_models() const noexcept {
    return force_models_;
}

} // namespace mycopernicus::astro


