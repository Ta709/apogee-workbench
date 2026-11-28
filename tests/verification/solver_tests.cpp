#include <apogee/solvers/differential_corrector.hpp>
#include <apogee/solvers/lambert.hpp>
#include <apogee/solvers/porkchop.hpp>
#include <apogee/astro/ephemeris.hpp>
#include <apogee/astro/constants.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <numbers>
#include <vector>

using namespace apogee::solvers;

TEST_CASE("Lambert zero-revolution circular quarter-orbit matches the analytical solution", "[solvers][lambert]") {
    constexpr double radius_m = 7'000'000.0;
    constexpr double mu_m3_s2 = 3.986004418e14;
    const double mean_motion_rad_s = std::sqrt(mu_m3_s2 / (radius_m * radius_m * radius_m));
    const double time_of_flight_s = std::numbers::pi / (2.0 * mean_motion_rad_s);
    const double circular_speed_mps = std::sqrt(mu_m3_s2 / radius_m);
    const Eigen::Vector3d departure_position(radius_m, 0.0, 0.0);
    const Eigen::Vector3d arrival_position(0.0, radius_m, 0.0);

    LambertOptions options;
    options.direction = TransferDirection::prograde;
    options.reference_normal = Eigen::Vector3d::UnitZ();
    options.position_tolerance_m = 1.0e-2;

    const LambertResult result = solve_lambert_izzo(
        departure_position, arrival_position, time_of_flight_s, mu_m3_s2, options);
    REQUIRE(result.success);
    CHECK(result.solution.departure_velocity_mps.x() == Catch::Approx(0.0).margin(1.0e-5));
    CHECK(result.solution.departure_velocity_mps.y() == Catch::Approx(circular_speed_mps).margin(1.0e-5));
    CHECK(result.solution.departure_velocity_mps.z() == Catch::Approx(0.0).margin(1.0e-5));
    CHECK(result.solution.arrival_velocity_mps.x() == Catch::Approx(-circular_speed_mps).margin(1.0e-5));
    CHECK(result.solution.arrival_velocity_mps.y() == Catch::Approx(0.0).margin(1.0e-5));
    CHECK(result.solution.arrival_velocity_mps.z() == Catch::Approx(0.0).margin(1.0e-5));
    CHECK(result.solution.position_residual_m < options.position_tolerance_m);
    CHECK(result.solution.time_of_flight_residual_s == Catch::Approx(0.0).margin(1.0e-8));
}

TEST_CASE("Differential corrector converges to a bounded nonlinear root", "[solvers][targeting]") {
    DifferentialCorrectorOptions options;
    options.variable_scales = {1.0};
    options.residual_scales = {1.0};
    options.lower_bounds = {0.0};
    options.upper_bounds = {5.0};
    options.residual_tolerance = 1.0e-10;
    options.max_iterations = 30;

    const auto residual = [](const std::vector<double>& x) {
        if (x.size() != 1) return CorrectionEvaluation{false, {}, "Expected one decision variable."};
        return CorrectionEvaluation{true, {x[0] * x[0] - 4.0}, {}};
    };
    const auto result = correct_differentially({1.0}, residual, options);
    REQUIRE(result.converged());
    REQUIRE(result.best_variables.size() == 1);
    CHECK(result.best_variables.front() == Catch::Approx(2.0).margin(1.0e-9));
    CHECK(result.scaled_residual_norm <= options.residual_tolerance);
    CHECK(result.history.size() >= 2);
}


TEST_CASE("porkchop grid handles degenerate/near-180 cases without crash", "[solvers][porkchop]") {
    using namespace apogee;
    solvers::PorkchopRequest req;
    req.central_body_mu_m3_s2 = astro::BodyCatalog::get("Sun").gm_m3ps2.value();
    astro::LowPrecisionAnalyticEphemeris eph;
    req.departure_body = {"Earth", [eph](const astro::Epoch& e)->solvers::BodyStateEvaluation{
        try{ return {eph.state("Earth","Sun",e).state,{}}; } catch(const std::exception& ex){ return {std::nullopt, ex.what()}; }
    }};
    req.arrival_body = {"Mars", [eph](const astro::Epoch& e)->solvers::BodyStateEvaluation{
        try{ return {eph.state("Mars","Sun",e).state,{}}; } catch(const std::exception& ex){ return {std::nullopt, ex.what()}; }
    }};
    for(int i=0;i<12;++i) req.departure_epochs.push_back(astro::Epoch{(double)i*86400.0*20.0});
    for(int j=0;j<12;++j) req.arrival_epochs.push_back(astro::Epoch{(100.0 + j*20.0)*86400.0}); // includes short/awkward TOFs
    auto res = solvers::evaluate_porkchop(req);
    CHECK(res.cells.size() == 144);
    for(const auto& c : res.cells){
        CHECK(std::isfinite(c.time_of_flight_s));
        if(c.success){
            CHECK(std::isfinite(c.total_delta_v_mps));
            CHECK(std::isfinite(c.departure_c3_m2_s2));
            CHECK(c.total_delta_v_mps >= 0.0);
        }
    }
}
