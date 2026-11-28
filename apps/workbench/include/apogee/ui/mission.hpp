#pragma once

#include "apogee/astro/mission.hpp"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace apogee::ui {

struct InitialState {
    double epochTdbSeconds{};
    std::string center{"Earth"};
    std::string frame{"J2000"};
    double xMeters{};
    double yMeters{};
    double zMeters{};
    double vxMetersPerSecond{};
    double vyMetersPerSecond{};
    double vzMetersPerSecond{};
    double massKilograms{1.0};
};

struct Propagate {
    double durationSeconds{3600.0};
    std::string dynamicsId{"point_mass/Earth"};
    std::string integrator{"dopri54"};
    double relativeTolerance{1.0e-10};
    double absolutePositionToleranceMeters{1.0e-3};
    double absoluteVelocityToleranceMetersPerSecond{1.0e-6};
    double absoluteMassToleranceKilograms{1.0e-9};
    double initialStepSeconds{1.0};
    double minimumStepSeconds{1.0e-8};
    double maximumStepSeconds{3600.0};
    int maximumSteps{100000};
    bool dragEnabled{false};
    bool srpEnabled{false};
    double spacecraftCd{2.2};
    double spacecraftCr{1.3};
    double dragAreaM2{10.0};
    double srpAreaM2{10.0};
    std::string atmosphereModel{"us76"};
};

struct Impulse {
    std::string frame{"J2000"};
    double dvxMetersPerSecond{};
    double dvyMetersPerSecond{};
    double dvzMetersPerSecond{};
    double specificImpulseSeconds{300.0};
};

struct FiniteBurn {
    double thrustNewtons{100.0};
    double specificImpulseSeconds{300.0};
    double durationSeconds{60.0};
    std::string frame{"J2000"};
    double directionX{1.0};
    double directionY{0.0};
    double directionZ{0.0};
};

struct Targeter {
    std::string objective{"radius_m"};
    std::string variable{"dvx_mps"};
    double targetValue{};
    double tolerance{1.0e-6};
    int maximumIterations{30};
    double perturbation{1.0e-4};
};

using SegmentPayload = std::variant<InitialState, Propagate, Impulse, FiniteBurn, Targeter>;

struct Segment {
    std::string id;
    std::string name;
    SegmentPayload payload;
};

struct Mission {
    std::string name{"Untitled mission"};
    std::string description;
    std::vector<Segment> segments;
};

struct ValidationIssue {
    std::string segmentId;
    std::string message;
};

struct TargeterIterationRecord {
    std::string segmentId;
    int iteration{0};
    double variableValue{0.0};
    double residual{0.0};
};

struct SegmentSampleRange {
    std::string segmentId;
    std::size_t firstSample{0};
    std::size_t sampleCount{0};
};

struct MissionRunResult {
    std::vector<apogee::astro::CartesianState> samples;
    std::vector<apogee::astro::EventRecord> events;
    apogee::astro::IntegratorStatistics statistics;
    std::vector<std::string> trace;
    std::string targeterDiagnostics;
    std::vector<TargeterIterationRecord> targeterHistory;
    std::vector<SegmentSampleRange> segmentRanges;
};

[[nodiscard]] Segment makeSegment(SegmentPayload payload, std::size_t ordinal);
[[nodiscard]] std::string segmentType(const SegmentPayload& payload);
[[nodiscard]] std::vector<ValidationIssue> validateMission(const Mission& mission);
[[nodiscard]] bool missionHasRunnablePropagation(const Mission& mission);
[[nodiscard]] apogee::astro::Mission toAstroMission(const Mission& mission);
[[nodiscard]] MissionRunResult executeMission(const Mission& mission);

[[nodiscard]] Mission loadMissionJson(const std::filesystem::path& path);
void saveMissionJson(const Mission& mission, const std::filesystem::path& path);

} // namespace apogee::ui
