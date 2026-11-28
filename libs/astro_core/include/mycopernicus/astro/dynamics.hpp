// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MyCopernicus Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#pragma once

#include "mycopernicus/astro/constants.hpp"
#include "mycopernicus/astro/ephemeris.hpp"
#include "mycopernicus/astro/state.hpp"

#include <Eigen/Core>

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace mycopernicus::astro {

using IntegratedState = Eigen::Matrix<double, 7, 1>; // [r(m), v(m/s), mass(kg)]

[[nodiscard]] IntegratedState pack_state(const CartesianState& state);
[[nodiscard]] CartesianState unpack_state(const IntegratedState& vector, Epoch epoch,
                                          ReferenceFrame frame, const std::string& center);

struct ForceContext final {
    Epoch epoch{};
    ReferenceFrame frame{ReferenceFrame::J2000};
    std::string center;
};

class ForceModel {
public:
    virtual ~ForceModel() = default;
    [[nodiscard]] virtual Eigen::Vector3d acceleration_mps2(
        const CartesianState& state, const ForceContext& context) const = 0;
    [[nodiscard]] virtual double mass_rate_kgps(const CartesianState&,
                                                const ForceContext&) const { return 0.0; }
    [[nodiscard]] virtual std::string id() const = 0;
};

class PointMassGravity final : public ForceModel {
public:
    explicit PointMassGravity(GravitationalParameter gm);
    [[nodiscard]] Eigen::Vector3d acceleration_mps2(const CartesianState&, const ForceContext&) const override;
    [[nodiscard]] std::string id() const override;
private:
    GravitationalParameter gm_;
};

// Earth-style J2 acceleration. State must be expressed in the body's equatorial
// body-fixed axes, and position is relative to that body's center.
class J2Gravity final : public ForceModel {
public:
    explicit J2Gravity(BodyConstants body);
    [[nodiscard]] Eigen::Vector3d acceleration_mps2(const CartesianState&, const ForceContext&) const override;
    [[nodiscard]] std::string id() const override;
private:
    BodyConstants body_;
};

// Zonal gravity through degree/order 4 in body-fixed equatorial coordinates.
// Coefficients use the geodesy convention U = GM/r * (1 - sum J_n(R/r)^n P_n(sin(phi))).
class ZonalGravity final : public ForceModel {
public:
    explicit ZonalGravity(BodyConstants body);
    [[nodiscard]] Eigen::Vector3d acceleration_mps2(const CartesianState&, const ForceContext&) const override;
    [[nodiscard]] std::string id() const override;
private:
    BodyConstants body_;
};

enum class AtmosphereModelKind { ExponentialReference, USStandard1976 };

// Co-rotating-atmosphere drag. The reference table is a piecewise-exponential
// model sampled from the installed GMAT Earth atmosphere data; US76 uses the
// standard lower-atmosphere layers and a documented exponential upper tail.
class AtmosphericDrag final : public ForceModel {
public:
    AtmosphericDrag(BodyConstants body, double drag_coefficient, double reference_area_m2,
                    AtmosphereModelKind model = AtmosphereModelKind::USStandard1976);
    [[nodiscard]] Eigen::Vector3d acceleration_mps2(const CartesianState&, const ForceContext&) const override;
    [[nodiscard]] std::string id() const override;
    [[nodiscard]] static double density_kgm3(double altitude_m, AtmosphereModelKind model);
private:
    BodyConstants body_;
    double drag_coefficient_;
    double reference_area_m2_;
    AtmosphereModelKind model_;
};

// Cannonball SRP with a caller-provided Sun ephemeris in the spacecraft center
// frame. Eclipse geometry is an explicit cylindrical occulter model.
class SolarRadiationPressure final : public ForceModel {
public:
    using SunPositionProvider = std::function<Eigen::Vector3d(Epoch)>;
    SolarRadiationPressure(double reflectivity_coefficient, double reference_area_m2,
                           Meters occulting_body_radius_m, SunPositionProvider sun_position);
    [[nodiscard]] Eigen::Vector3d acceleration_mps2(const CartesianState&, const ForceContext&) const override;
    [[nodiscard]] std::string id() const override;
    [[nodiscard]] double shadow_margin_m(const CartesianState&, const ForceContext&) const;
    [[nodiscard]] bool is_eclipsed(const CartesianState&, const ForceContext&) const;
private:
    double reflectivity_coefficient_;
    double reference_area_m2_;
    Meters occulting_body_radius_m_;
    SunPositionProvider sun_position_;
};

// Physical-units Earth-Moon circular restricted three-body dynamics in the
// rotating barycentric synodic frame. No nondimensionalization is implicit.
class EarthMoonCR3BP final : public ForceModel {
public:
    EarthMoonCR3BP(GravitationalParameter earth_gm, GravitationalParameter moon_gm,
                   Meters separation_m);
    [[nodiscard]] Eigen::Vector3d acceleration_mps2(const CartesianState&, const ForceContext&) const override;
    [[nodiscard]] std::string id() const override;
    [[nodiscard]] double angular_rate_radps() const noexcept { return angular_rate_radps_; }
    [[nodiscard]] double mass_parameter() const noexcept { return mass_parameter_; }
private:
    GravitationalParameter earth_gm_;
    GravitationalParameter moon_gm_;
    Meters separation_m_;
    double angular_rate_radps_{};
    double mass_parameter_{};
};

// Differential third-body acceleration in a center-relative inertial frame.
class ThirdBodyGravity final : public ForceModel {
public:
    ThirdBodyGravity(GravitationalParameter gm, Eigen::Vector3d body_position_m);
    [[nodiscard]] Eigen::Vector3d acceleration_mps2(const CartesianState&, const ForceContext&) const override;
    [[nodiscard]] std::string id() const override;
private:
    GravitationalParameter gm_;
    Eigen::Vector3d body_position_m_;
};

// Constant inertial thrust direction/magnitude; mass flow is -T/(Isp*g0).
// The force is disabled only by zero thrust; burn windows are handled by callers.
class ConstantThrust final : public ForceModel {
public:
    ConstantThrust(Newtons thrust, Eigen::Vector3d direction_inertial,
                   Seconds specific_impulse_seconds);
    [[nodiscard]] Eigen::Vector3d acceleration_mps2(const CartesianState&, const ForceContext&) const override;
    [[nodiscard]] double mass_rate_kgps(const CartesianState&, const ForceContext&) const override;
    [[nodiscard]] std::string id() const override;
private:
    Newtons thrust_;
    Eigen::Vector3d direction_;
    Seconds isp_;
};

class DynamicsModel final {
public:
    explicit DynamicsModel(std::vector<std::shared_ptr<const ForceModel>> force_models);
    [[nodiscard]] IntegratedState derivative(Epoch epoch, const IntegratedState& state,
                                             ReferenceFrame frame, const std::string& center) const;
    [[nodiscard]] const std::vector<std::shared_ptr<const ForceModel>>& force_models() const noexcept;
private:
    std::vector<std::shared_ptr<const ForceModel>> force_models_;
};

} // namespace mycopernicus::astro

