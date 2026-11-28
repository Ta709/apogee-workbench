#include <apogee/ui/mission.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <string>

using namespace apogee::ui;

TEST_CASE("workbench JSON round-trip preserves integrator controls and extension segments", "[workbench][mission][json]") {
    Mission mission;
    mission.name = "Persistence verification";
    mission.description = "Typed mission values survive save and reopen.";

    InitialState initial;
    initial.epochTdbSeconds = 12'345.0;
    initial.center = "Earth";
    initial.frame = "J2000";
    initial.xMeters = 7'000'000.0;
    initial.vyMetersPerSecond = 7'546.0532901;
    initial.massKilograms = 850.0;
    mission.segments.push_back(makeSegment(initial, 1));

    Propagate propagation;
    propagation.durationSeconds = 5'432.0;
    propagation.dynamicsId = "point_mass/Earth";
    propagation.relativeTolerance = 7.5e-12;
    propagation.absolutePositionToleranceMeters = 2.5e-5;
    propagation.absoluteVelocityToleranceMetersPerSecond = 3.5e-8;
    propagation.absoluteMassToleranceKilograms = 4.5e-10;
    propagation.initialStepSeconds = 2.0;
    propagation.minimumStepSeconds = 1.0e-7;
    propagation.maximumStepSeconds = 240.0;
    propagation.maximumSteps = 75'000;
    mission.segments.push_back(makeSegment(propagation, 2));

    FiniteBurn burn;
    burn.thrustNewtons = 0.42;
    burn.specificImpulseSeconds = 2100.0;
    burn.durationSeconds = 360.0;
    burn.frame = "J2000";
    burn.directionX = 0.0; burn.directionY = 1.0; burn.directionZ = 0.0;
    mission.segments.push_back(makeSegment(burn, 3));
    Targeter tgt;
    tgt.objective = "radius_m"; tgt.variable = "dvx_mps"; tgt.targetValue = 6'800'000.0; tgt.tolerance = 0.25; tgt.maximumIterations = 16; tgt.perturbation = 0.1;
    mission.segments.push_back(makeSegment(tgt, 4));

    const auto path = std::filesystem::temp_directory_path() / "apogee_workbench_roundtrip.json";
    saveMissionJson(mission, path);
    const Mission loaded = loadMissionJson(path);
    std::error_code ignored;
    std::filesystem::remove(path, ignored);

    REQUIRE(loaded.name == mission.name);
    REQUIRE(loaded.description == mission.description);
    REQUIRE(loaded.segments.size() == mission.segments.size());
    const auto& loadedPropagation = std::get<Propagate>(loaded.segments[1].payload);
    CHECK(loadedPropagation.durationSeconds == Catch::Approx(propagation.durationSeconds));
    CHECK(loadedPropagation.relativeTolerance == Catch::Approx(propagation.relativeTolerance));
    CHECK(loadedPropagation.absolutePositionToleranceMeters == Catch::Approx(propagation.absolutePositionToleranceMeters));
    CHECK(loadedPropagation.absoluteVelocityToleranceMetersPerSecond == Catch::Approx(propagation.absoluteVelocityToleranceMetersPerSecond));
    CHECK(loadedPropagation.absoluteMassToleranceKilograms == Catch::Approx(propagation.absoluteMassToleranceKilograms));
    CHECK(loadedPropagation.initialStepSeconds == Catch::Approx(propagation.initialStepSeconds));
    CHECK(loadedPropagation.minimumStepSeconds == Catch::Approx(propagation.minimumStepSeconds));
    CHECK(loadedPropagation.maximumStepSeconds == Catch::Approx(propagation.maximumStepSeconds));
    CHECK(loadedPropagation.maximumSteps == propagation.maximumSteps);
    CHECK(std::get<FiniteBurn>(loaded.segments[2].payload).thrustNewtons == Catch::Approx(0.42));
    CHECK(std::get<Targeter>(loaded.segments[3].payload).objective == "radius_m");
    CHECK(std::get<Targeter>(loaded.segments[3].payload).variable == "dvx_mps");
    CHECK(std::get<Targeter>(loaded.segments[3].payload).maximumIterations == 16);
}

TEST_CASE("repository sample missions load, validate, and execute cleanly", "[workbench][samples]") {
    namespace fs = std::filesystem;
    fs::path samplesDir = fs::path(__FILE__).parent_path().parent_path().parent_path() / "samples";
    REQUIRE(fs::exists(samplesDir));
    std::vector<fs::path> files;
    for (const auto& e : fs::directory_iterator(samplesDir)) {
        if (e.is_regular_file() && e.path().extension() == ".json") files.push_back(e.path());
    }
    std::sort(files.begin(), files.end());
    REQUIRE(files.size() >= 5);

    for (const auto& file : files) {
        INFO("Sample: " << file.string());
        Mission mission = loadMissionJson(file);
        const auto issues = validateMission(mission);
        CHECK(issues.empty());
        CHECK(missionHasRunnablePropagation(mission));
        auto result = executeMission(mission);
        CHECK(!result.samples.empty());
        CHECK(std::isfinite(result.samples.back().position_m.norm()));
        CHECK(std::isfinite(result.samples.back().velocity_mps.norm()));
        CHECK(result.samples.back().mass_kg > 0.0);
    }
}
