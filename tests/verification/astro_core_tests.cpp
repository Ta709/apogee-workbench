#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "mycopernicus/astro/astro.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <type_traits>

using namespace mycopernicus::astro;

namespace {
CartesianState circular_earth_orbit() {
    const double radius = 7.0e6;
    const double speed = std::sqrt(BodyCatalog::get("Earth").gm_m3ps2.value() / radius);
    CartesianState state;
    state.epoch = Epoch{0.0};
    state.frame = ReferenceFrame::J2000;
    state.center = "Earth";
    state.position_m = Eigen::Vector3d(radius, 0.0, 0.0);
    state.velocity_mps = Eigen::Vector3d(0.0, speed, 0.0);
    state.mass_kg = 1200.0;
    return state;
}
}

TEST_CASE("strong SI quantities and catalog values remain dimensioned", "[astro][units]") {
    STATIC_REQUIRE(!std::is_convertible_v<double, Meters>);
    STATIC_REQUIRE(!std::is_same_v<Meters, Seconds>);
    const Meters distance(1200.0);
    const Meters doubled = distance * 2.0;
    REQUIRE(doubled.value() == Catch::Approx(2400.0));
    REQUIRE(BodyCatalog::get("Earth").gm_m3ps2.value() == Catch::Approx(3.986004418e14));
    REQUIRE_THROWS_AS(BodyCatalog::get("Krypton"), std::out_of_range);
}

TEST_CASE("Earth-fixed frame transforms preserve rotating-frame transport velocity", "[astro][frames]") {
    CartesianState inertial = circular_earth_orbit();
    const auto to_fixed = inertial_transform(ReferenceFrame::J2000, ReferenceFrame::EarthFixed,
                                              inertial.epoch, inertial.center);
    to_fixed.validate();
    REQUIRE((to_fixed.rotation.transpose() * to_fixed.rotation - Eigen::Matrix3d::Identity()).norm() < 1e-12);
    const CartesianState fixed = to_fixed.apply(inertial);
    const CartesianState round_trip = to_fixed.inverse().apply(fixed);
    REQUIRE((round_trip.position_m - inertial.position_m).norm() < 1e-8);
    REQUIRE((round_trip.velocity_mps - inertial.velocity_mps).norm() < 1e-10);
    REQUIRE((fixed.velocity_mps - to_fixed.rotation * inertial.velocity_mps).norm() > 100.0);
    REQUIRE_THROWS_AS(inertial_transform(ReferenceFrame::RTN, ReferenceFrame::EarthFixed,
                                         inertial.epoch, inertial.center), FrameError);
}

TEST_CASE("IAU-76/FK5 Earth orientation produces finite precession-nutation and round-trip", "[astro][frames][iau76]") {
    const auto eo = earth_orientation(Epoch{86400.0 * 365.25 * 20.0});
    REQUIRE(std::isfinite(eo.mean_obliquity_rad));
    REQUIRE(std::isfinite(eo.nutation_longitude_rad));
    REQUIRE(std::isfinite(eo.gast_rad));
    REQUIRE((eo.precession.transpose()*eo.precession - Eigen::Matrix3d::Identity()).norm() < 1e-12);
    REQUIRE((eo.nutation.transpose()*eo.nutation - Eigen::Matrix3d::Identity()).norm() < 1e-12);
    CartesianState inertial = circular_earth_orbit();
    inertial.epoch.tdb_seconds = 86400.0*1000.0;
    const auto tf = inertial_transform(ReferenceFrame::J2000, ReferenceFrame::EarthFixed, inertial.epoch, "Earth");
    const auto fixed = tf.apply(inertial);
    const auto back = tf.inverse().apply(fixed);
    REQUIRE((back.position_m - inertial.position_m).norm() < 1e-6);
    REQUIRE((back.velocity_mps - inertial.velocity_mps).norm() < 1e-8);
}

TEST_CASE("J2-J4 zonal acceleration matches the gradient of its declared potential", "[astro][forces][zonal]") {
    const BodyConstants earth = BodyCatalog::get("Earth");
    CartesianState state = circular_earth_orbit();
    state.position_m = Eigen::Vector3d(4.2e6, -3.1e6, 5.7e6);
    state.frame = ReferenceFrame::EarthFixed;
    const ZonalGravity zonal(earth);
    const Eigen::Vector3d acceleration = zonal.acceleration_mps2(
        state, ForceContext{state.epoch, state.frame, state.center});
    const auto potential = [&earth](const Eigen::Vector3d& position) {
        const double radius = position.norm();
        const double sine_latitude = position.z() / radius;
        const double s2 = sine_latitude * sine_latitude;
        const double p2 = 0.5 * (3.0 * s2 - 1.0);
        const double p3 = 0.5 * (5.0 * s2 * sine_latitude - 3.0 * sine_latitude);
        const double p4 = 0.125 * (35.0 * s2 * s2 - 30.0 * s2 + 3.0);
        const double ratio = earth.equatorial_radius_m.value() / radius;
        const double harmonics = earth.j2 * ratio * ratio * p2 +
            earth.j3 * ratio * ratio * ratio * p3 +
            earth.j4 * std::pow(ratio, 4) * p4;
        return earth.gm_m3ps2.value() / radius * (1.0 - harmonics);
    };
    Eigen::Vector3d numerical = Eigen::Vector3d::Zero();
    constexpr double delta_m = 2.0;
    for (Eigen::Index axis = 0; axis < 3; ++axis) {
        Eigen::Vector3d plus = state.position_m;
        Eigen::Vector3d minus = state.position_m;
        plus[axis] += delta_m;
        minus[axis] -= delta_m;
        numerical[axis] = (potential(plus) - potential(minus)) / (2.0 * delta_m);
    }
    CHECK((acceleration - numerical).norm() < 2.0e-8);
    REQUIRE((acceleration - J2Gravity(earth).acceleration_mps2(
        state, ForceContext{state.epoch, state.frame, state.center})).norm() > 1.0e-9);
}

TEST_CASE("GMAT-referenced exponential atmosphere and US76 density produce dissipative drag", "[astro][forces][drag]") {
    const BodyConstants earth = BodyCatalog::get("Earth");
    CHECK(AtmosphericDrag::density_kgm3(0.0, AtmosphereModelKind::ExponentialReference) == Catch::Approx(1.225));
    CHECK(AtmosphericDrag::density_kgm3(0.0, AtmosphereModelKind::USStandard1976) == Catch::Approx(1.225).margin(0.002));
    CHECK(AtmosphericDrag::density_kgm3(200'000.0, AtmosphereModelKind::ExponentialReference) == Catch::Approx(2.789e-10).epsilon(0.01));

    CartesianState state = circular_earth_orbit();
    state.position_m = Eigen::Vector3d(earth.equatorial_radius_m.value() + 200'000.0, 0.0, 0.0);
    state.velocity_mps = Eigen::Vector3d(0.0, 7'700.0, 0.0);
    state.frame = ReferenceFrame::J2000;
    const AtmosphericDrag drag(earth, 2.2, 20.0, AtmosphereModelKind::ExponentialReference);
    const Eigen::Vector3d acceleration = drag.acceleration_mps2(
        state, ForceContext{state.epoch, state.frame, state.center});
    CHECK(acceleration.dot(state.velocity_mps - Eigen::Vector3d(0.0, earth.rotation_rate_radps * state.position_m.x(), 0.0)) < 0.0);
    CHECK(acceleration.norm() > 0.0);
}

TEST_CASE("cylindrical eclipse entry and exit are root-located and suppress SRP", "[astro][forces][srp][events]") {
    const BodyConstants earth = BodyCatalog::get("Earth");
    const Eigen::Vector3d sun_position(astronomical_unit_m, 0.0, 0.0);
    const SolarRadiationPressure srp(1.3, 12.0, earth.equatorial_radius_m,
        [sun_position](Epoch) { return sun_position; });
    CartesianState initial;
    initial.epoch = Epoch{0.0};
    initial.frame = ReferenceFrame::J2000;
    initial.center = "Earth";
    initial.position_m = Eigen::Vector3d(-2.0 * earth.equatorial_radius_m.value(),
                                          2.0 * earth.equatorial_radius_m.value(), 0.0);
    initial.velocity_mps = Eigen::Vector3d(0.0, -100.0, 0.0);
    initial.mass_kg = 500.0;
    REQUIRE_FALSE(srp.is_eclipsed(initial, ForceContext{initial.epoch, initial.frame, initial.center}));
    CartesianState eclipsed = initial;
    eclipsed.position_m.y() = 0.0;
    REQUIRE(srp.is_eclipsed(eclipsed, ForceContext{eclipsed.epoch, eclipsed.frame, eclipsed.center}));
    CHECK(srp.acceleration_mps2(eclipsed, ForceContext{eclipsed.epoch, eclipsed.frame, eclipsed.center}).norm() == 0.0);

    const DynamicsModel kinematics({std::make_shared<ConstantThrust>(Newtons(0.0),
        Eigen::Vector3d::UnitX(), Seconds(1000.0))});
    IntegratorSettings settings;
    settings.relative_tolerance = 1.0e-12;
    settings.initial_step_seconds = 100'000.0;
    settings.maximum_step_seconds = 100'000.0;
    const auto entry = PropagationEvent{"eclipse-entry", [&srp](const CartesianState& state) {
        return srp.shadow_margin_m(state, ForceContext{state.epoch, state.frame, state.center});
    }, EventDirection::Falling, false};
    const auto exit = PropagationEvent{"eclipse-exit", [&srp](const CartesianState& state) {
        return srp.shadow_margin_m(state, ForceContext{state.epoch, state.frame, state.center});
    }, EventDirection::Rising, false};
    const auto result = propagate_dopri54(initial, Epoch{300'000.0}, kinematics, settings, {entry, exit});
    REQUIRE(result.events.size() == 2);
    CHECK(result.events[0].name == "eclipse-entry");
    CHECK(result.events[1].name == "eclipse-exit");
    CHECK(result.events[0].epoch.tdb_seconds < result.events[1].epoch.tdb_seconds);
}

TEST_CASE("continuous thrust integrates ideal propellant mass flow", "[astro][forces][burn]") {
    CartesianState initial;
    initial.epoch = Epoch{0.0};
    initial.frame = ReferenceFrame::J2000;
    initial.center = "Earth";
    initial.position_m = Eigen::Vector3d(7.0e6, 0.0, 0.0);
    initial.velocity_mps = Eigen::Vector3d::Zero();
    initial.mass_kg = 100.0;
    const double thrust_n = 1.0;
    const double isp_s = 100.0;
    const double duration_s = 100.0;
    const DynamicsModel burn({std::make_shared<ConstantThrust>(
        Newtons(thrust_n), Eigen::Vector3d::UnitX(), Seconds(isp_s))});
    IntegratorSettings settings;
    settings.relative_tolerance = 1.0e-12;
    settings.absolute_mass_tolerance_kg = 1.0e-12;
    settings.maximum_step_seconds = 10.0;
    const auto result = propagate_dopri54(initial, Epoch{duration_s}, burn, settings);
    const double expected_mass = initial.mass_kg - thrust_n * duration_s / (isp_s * standard_gravity_mps2);
    CHECK(result.samples.back().mass_kg == Catch::Approx(expected_mass).margin(1.0e-10));
}

TEST_CASE("Earth-Moon CR3BP rotating dynamics have the expected L4 equilibrium", "[astro][forces][cr3bp]") {
    const auto earth = BodyCatalog::get("Earth");
    const auto moon = BodyCatalog::get("Moon");
    constexpr double separation_m = 384'400'000.0;
    const EarthMoonCR3BP cr3bp(earth.gm_m3ps2, moon.gm_m3ps2, Meters(separation_m));
    CartesianState l4;
    l4.frame = ReferenceFrame::EarthMoonSynodic;
    l4.center = "EarthMoonBarycenter";
    l4.position_m = Eigen::Vector3d((0.5 - cr3bp.mass_parameter()) * separation_m,
                                    std::sqrt(3.0) * 0.5 * separation_m, 0.0);
    l4.velocity_mps = Eigen::Vector3d::Zero();
    const Eigen::Vector3d acceleration = cr3bp.acceleration_mps2(
        l4, ForceContext{l4.epoch, l4.frame, l4.center});
    CHECK(acceleration.norm() < 1.0e-9);
    CHECK(cr3bp.angular_rate_radps() > 0.0);
}

TEST_CASE("RTN transform is orthogonal and rejects degenerate geometry", "[astro][frames]") {
    const CartesianState state = circular_earth_orbit();
    const auto rtn = rtn_transform(state);
    const auto local = rtn.apply(state);
    REQUIRE(local.position_m.x() == Catch::Approx(state.position_m.norm()).margin(1e-8));
    REQUIRE(local.position_m.y() == Catch::Approx(0.0).margin(1e-8));
    REQUIRE(local.velocity_mps.x() == Catch::Approx(0.0).margin(1e-8));
    CartesianState degenerate = state;
    degenerate.velocity_mps = degenerate.position_m;
    REQUIRE_THROWS_AS(rtn_transform(degenerate), FrameError);
}

TEST_CASE("low precision ephemeris declares its limits and returns consistent relative states", "[astro][ephemeris]") {
    const LowPrecisionAnalyticEphemeris ephemeris;
    const Epoch epoch{123456.0};
    const auto earth = ephemeris.state("Earth", "Sun", epoch);
    const auto moon = ephemeris.state("Moon", "Sun", epoch);
    const auto moon_geocentric = ephemeris.state("Moon", "Earth", epoch);
    REQUIRE(earth.provider_id == "jpl-approximate-kepler-elements-1800-2050-v1");
    REQUIRE(earth.fidelity.find("Low precision") != std::string::npos);
    REQUIRE((moon.state.position_m - earth.state.position_m - moon_geocentric.state.position_m).norm() < 2e-5);
    const auto mars = ephemeris.state("Mars", "Sun", epoch);
    const auto venus = ephemeris.state("Venus", "Sun", epoch);
    const auto jupiter = ephemeris.state("Jupiter", "Sun", epoch);
    REQUIRE(mars.state.position_m.norm() > 1.0e11);
    REQUIRE(venus.state.position_m.norm() > 1.0e10);
    REQUIRE(jupiter.state.position_m.norm() > 7.0e11);
    REQUIRE_THROWS_AS(ephemeris.state("Pluto", "Sun", Epoch{0.0}), EphemerisError);
    REQUIRE_THROWS_AS(ephemeris.state("Earth", "Sun", Epoch{300.0 * 365.25 * 86400.0}), EphemerisError);
}

TEST_CASE("J2 equatorial acceleration matches the first-order closed form", "[astro][forces]") {
    const auto earth = BodyCatalog::get("Earth");
    CartesianState state = circular_earth_orbit();
    state.frame = ReferenceFrame::EarthFixed;
    const J2Gravity j2(earth);
    const Eigen::Vector3d acceleration = j2.acceleration_mps2(state,
        ForceContext{state.epoch, state.frame, state.center});
    const double expected = -1.5 * earth.j2 * earth.gm_m3ps2.value() *
        std::pow(earth.equatorial_radius_m.value(), 2) / std::pow(state.position_m.norm(), 4);
    REQUIRE(acceleration.x() == Catch::Approx(expected).epsilon(1e-12));
    REQUIRE(acceleration.y() == Catch::Approx(0.0).margin(1e-15));
    REQUIRE(acceleration.z() == Catch::Approx(0.0).margin(1e-15));
    REQUIRE_THROWS_AS(j2.acceleration_mps2(state, ForceContext{state.epoch, ReferenceFrame::J2000, state.center}),
                      std::invalid_argument);
}

TEST_CASE("Dormand-Prince propagation conserves two-body invariants and tightens with tolerance", "[astro][integrator]") {
    const CartesianState initial = circular_earth_orbit();
    const double gm = BodyCatalog::get("Earth").gm_m3ps2.value();
    const double period = 2.0 * pi * std::sqrt(std::pow(initial.position_m.norm(), 3) / gm);
    const DynamicsModel gravity({std::make_shared<PointMassGravity>(GravitationalParameter(gm))});
    IntegratorSettings loose;
    loose.relative_tolerance = 1e-8;
    loose.absolute_position_tolerance_m = 1e-2;
    loose.absolute_velocity_tolerance_mps = 1e-5;
    loose.initial_step_seconds = 60.0;
    loose.maximum_step_seconds = 300.0;
    constexpr double orbit_count = 50.0;
    const double verification_end = orbit_count * period;
    const auto loose_result = propagate_dopri54(initial, Epoch{verification_end}, gravity, loose);
    IntegratorSettings tight = loose;
    tight.relative_tolerance = 1e-15;
    tight.absolute_position_tolerance_m = 1e-8;
    tight.absolute_velocity_tolerance_mps = 1e-11;
    const auto tight_result = propagate_dopri54(initial, Epoch{verification_end}, gravity, tight);

    const auto invariant_error = [gm, &initial](const PropagationResult& result) {
        const auto& final = result.samples.back();
        const double e0 = 0.5 * initial.velocity_mps.squaredNorm() - gm / initial.position_m.norm();
        const double ef = 0.5 * final.velocity_mps.squaredNorm() - gm / final.position_m.norm();
        const double h0 = initial.position_m.cross(initial.velocity_mps).norm();
        const double hf = final.position_m.cross(final.velocity_mps).norm();
        return std::pair{std::abs((ef - e0) / e0), std::abs((hf - h0) / h0)};
    };
    const auto [loose_energy, loose_momentum] = invariant_error(loose_result);
    const auto [tight_energy, tight_momentum] = invariant_error(tight_result);
    REQUIRE(loose_result.statistics.accepted_steps > 0);
    REQUIRE(tight_result.statistics.derivative_evaluations > 0);
    REQUIRE(tight_energy <= loose_energy + 1e-14);
    REQUIRE(tight_momentum <= loose_momentum + 1e-14);
    REQUIRE(tight_energy < 1e-12);
    REQUIRE(tight_momentum < 1e-12);
    REQUIRE((tight_result.samples.back().position_m - initial.position_m).norm() < 1.0);
}

TEST_CASE("Prince-Dormand 7(8) propagation conserves two-body invariants over 50 orbits", "[astro][integrator][rk78]") {
    const CartesianState initial = circular_earth_orbit();
    const double gm = BodyCatalog::get("Earth").gm_m3ps2.value();
    const double period = 2.0 * pi * std::sqrt(std::pow(initial.position_m.norm(), 3) / gm);
    const DynamicsModel gravity({std::make_shared<PointMassGravity>(GravitationalParameter(gm))});
    IntegratorSettings settings;
    settings.relative_tolerance = 1.0e-12;
    settings.absolute_position_tolerance_m = 1.0e-5;
    settings.absolute_velocity_tolerance_mps = 1.0e-8;
    settings.absolute_mass_tolerance_kg = 1.0e-10;
    settings.initial_step_seconds = 15.0;
    settings.maximum_step_seconds = 30.0;
    settings.maximum_steps = 1'000'000;

    const auto result = propagate_prince_dormand78(initial, Epoch{50.0 * period}, gravity, settings);
    REQUIRE(result.method == IntegratorMethod::PrinceDormand78);
    REQUIRE(result.statistics.accepted_steps > 0);
    REQUIRE(result.statistics.derivative_evaluations > 0);
    const auto& final = result.samples.back();
    const double initial_energy = 0.5 * initial.velocity_mps.squaredNorm() - gm / initial.position_m.norm();
    const double final_energy = 0.5 * final.velocity_mps.squaredNorm() - gm / final.position_m.norm();
    const double initial_momentum = initial.position_m.cross(initial.velocity_mps).norm();
    const double final_momentum = final.position_m.cross(final.velocity_mps).norm();
    CHECK(std::abs((final_energy - initial_energy) / initial_energy) < 1.0e-12);
    CHECK(std::abs((final_momentum - initial_momentum) / initial_momentum) < 1.0e-12);
}

TEST_CASE("adaptive method rejects an oversized trial and locates a terminal event", "[astro][integrator][events]") {
    CartesianState initial = circular_earth_orbit();
    const double gm = BodyCatalog::get("Earth").gm_m3ps2.value();
    const DynamicsModel gravity({std::make_shared<PointMassGravity>(GravitationalParameter(gm))});
    IntegratorSettings settings;
    settings.relative_tolerance = 1e-12;
    settings.absolute_position_tolerance_m = 1e-7;
    settings.absolute_velocity_tolerance_mps = 1e-10;
    settings.initial_step_seconds = 2000.0;
    settings.maximum_step_seconds = 2000.0;
    const PropagationEvent event{"northing-100km", [](const CartesianState& state) {
        return state.position_m.y() - 100000.0;
    }, EventDirection::Rising, true};
    const auto result = propagate_dopri54(initial, Epoch{3000.0}, gravity, settings, {event});
    REQUIRE(result.statistics.rejected_steps > 0);
    REQUIRE(result.terminated_by_event);
    REQUIRE(result.events.size() == 1);
    REQUIRE(std::abs(result.events.front().residual) < 1e-4);
    REQUIRE(result.samples.back().epoch.tdb_seconds == Catch::Approx(result.events.front().epoch.tdb_seconds).margin(1e-8));
}

TEST_CASE("impulsive maneuver rotates RTN components and applies the rocket equation", "[astro][mission][segments]") {
    const CartesianState initial = circular_earth_orbit();
    const ImpulsiveManeuverSegment maneuver{Eigen::Vector3d(0.0, 10.0, 0.0), ReferenceFrame::RTN, 300.0};
    const CartesianState after = apply_impulsive_maneuver(initial, maneuver);
    REQUIRE((after.velocity_mps - initial.velocity_mps - Eigen::Vector3d(0.0, 10.0, 0.0)).norm() < 1e-10);
    REQUIRE(after.position_m == initial.position_m);
    REQUIRE(after.mass_kg == Catch::Approx(initial.mass_kg * std::exp(-10.0 / (300.0 * 9.80665))).epsilon(1e-14));
    REQUIRE_THROWS_AS(apply_impulsive_maneuver(initial,
        ImpulsiveManeuverSegment{Eigen::Vector3d::Zero(), ReferenceFrame::J2000, 0.0}), std::invalid_argument);
}

TEST_CASE("mission JSON round-trips typed payloads and validates DAGs", "[astro][mission][persistence]") {
    Mission mission;
    mission.name = "verification fixture";
    mission.description = "explicitly test-only";
    mission.segments.push_back({"initial", "Initial state", {}, InitialStateSegment{circular_earth_orbit()}});
    mission.segments.push_back({"coast", "Coast", {"initial"}, PropagationSegment{120.0, "earth-two-body"}});
    mission.segments.push_back({"burn", "Impulse", {"coast"},
        ImpulsiveManeuverSegment{Eigen::Vector3d(0.0, 5.0, 0.0), ReferenceFrame::J2000, 300.0}});
    const auto json = mission_to_json(mission);
    const Mission decoded = mission_from_json(json);
    REQUIRE(decoded.name == mission.name);
    REQUIRE(decoded.segments.size() == 3);
    REQUIRE(decoded.topological_order() == std::vector<std::string>{"initial", "coast", "burn"});
    REQUIRE(std::get<InitialStateSegment>(decoded.segments.front().payload).state.mass_kg == 1200.0);
    auto cycle = mission;
    cycle.segments[0].parents = {"burn"};
    REQUIRE_THROWS_AS(cycle.validate(), std::invalid_argument);
    auto unsupported = json;
    unsupported["schema_version"] = 999;
    REQUIRE_THROWS_AS(mission_from_json(unsupported), std::invalid_argument);

    const auto path = std::filesystem::temp_directory_path() / "mycopernicus_astro_mission_test.json";
    save_mission_atomic(mission, path);
    const Mission loaded = load_mission(path);
    REQUIRE(loaded.name == mission.name);
    std::filesystem::remove(path);

    const auto invalid_path = std::filesystem::temp_directory_path() / "mycopernicus_astro_mission_invalid_test.json";
    { std::ofstream invalid(invalid_path); invalid << "{\n  \"metadata\": }\n"; }
    std::string diagnostic;
    try { (void)load_mission(invalid_path); }
    catch (const std::exception& error) { diagnostic = error.what(); }
    REQUIRE(diagnostic.find("line 2") != std::string::npos);
    std::filesystem::remove(invalid_path);
}

TEST_CASE("closed-form circular Hohmann transfer relation is internally consistent", "[astro][analytic]") {
    const double mu = BodyCatalog::get("Earth").gm_m3ps2.value();
    const double r1 = 7000e3;
    const double r2 = 12000e3;
    const double transfer_a = 0.5 * (r1 + r2);
    const double dv1 = std::sqrt(mu / r1) * (std::sqrt(2.0 * r2 / (r1 + r2)) - 1.0);
    const double dv2 = std::sqrt(mu / r2) * (1.0 - std::sqrt(2.0 * r1 / (r1 + r2)));
    const double expected_time = pi * std::sqrt(std::pow(transfer_a, 3) / mu);
    REQUIRE(dv1 > 0.0);
    REQUIRE(dv2 > 0.0);
    REQUIRE(expected_time == Catch::Approx(4607.5111).margin(0.01));
    REQUIRE(dv1 == Catch::Approx(934.9784).margin(0.01));
    REQUIRE(dv2 == Catch::Approx(816.1249).margin(0.01));
}

TEST_CASE("Mission executes CR3BP synodic propagation and records events", "[astro][mission][cr3bp]") {
    Mission mission;
    mission.schema_version = 1;
    mission.name = "CR3BP";
    CartesianState l4;
    l4.epoch = Epoch{0.0};
    l4.frame = ReferenceFrame::EarthMoonSynodic;
    l4.center = "EarthMoonBarycenter";
    const double sep = 384400000.0;
    l4.position_m = Eigen::Vector3d((0.5 - 0.012150585609624) * sep, std::sqrt(3.0)*0.5*sep, 0.0);
    l4.velocity_mps = Eigen::Vector3d::Zero();
    l4.mass_kg = 1000.0;
    mission.segments.push_back({"init","Init",{},InitialStateSegment{l4}});
    mission.segments.push_back({"prop","Prop",{"init"},PropagationSegment{3600.0, "cr3bp_earth_moon"}});
    mission.validate();
    auto result = mission.execute();
    REQUIRE(!result.samples.empty());
    REQUIRE(result.samples.back().frame == ReferenceFrame::EarthMoonSynodic);
    bool sawEnd = false, sawCr3bp = false;
    for (const auto& e : result.events) { sawEnd |= e.name.find("prop:end")!=std::string::npos; sawCr3bp |= e.name.find("cr3bp_synodic")!=std::string::npos; }
    REQUIRE(sawEnd);
    REQUIRE(sawCr3bp);
}

TEST_CASE("Mission per-segment propagation config and targeter history are honored", "[astro][mission][targeter]") {
    Mission mission;
    mission.schema_version = 1;
    mission.name = "Target";
    CartesianState s = circular_earth_orbit();
    mission.segments.push_back({"init","Init",{},InitialStateSegment{s}});
    mission.segments.push_back({"coast","Coast",{"init"},PropagationSegment{600.0, "point_mass/Earth"}});
    mission.segments.push_back({"dv","DV",{"coast"},ImpulsiveManeuverSegment{{10.0,0.0,0.0}, ReferenceFrame::J2000, 300.0}});
    mission.segments.push_back({"tgt","Target",{"dv"},TargeterSegment{"radius_m","dvx_mps", s.position_m.norm(), 1.0e3, 10, 0.1}});
    mission.validate();
    MissionRunOptions opts;
    opts.propagation_config = [](const std::string&, const PropagationSegment&){ PropagationConfig c; c.method=IntegratorMethod::DormandPrince54; c.integrator.maximum_step_seconds=60.0; return c; };
    auto res = mission.execute(opts);
    REQUIRE(!res.targeter_history.empty());
    REQUIRE(res.targeter_diagnostics.count("tgt") == 1);
}
