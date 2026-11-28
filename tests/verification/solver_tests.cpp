#include <mycopernicus/solvers/differential_corrector.hpp>
#include <mycopernicus/solvers/lambert.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <numbers>
#include <vector>

using namespace mycopernicus::solvers;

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
