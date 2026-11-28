// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Apogee Workbench Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#pragma once

#include "apogee/astro/dynamics.hpp"
#include "apogee/astro/integrator.hpp"
#include "apogee/astro/state.hpp"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace apogee::astro {

struct InitialStateSegment final { CartesianState state; };
struct PropagationSegment final {
    double duration_seconds{0.0};
    std::string dynamics_id;
};
struct ImpulsiveManeuverSegment final {
    Eigen::Vector3d delta_v_mps{Eigen::Vector3d::Zero()};
    ReferenceFrame delta_v_frame{ReferenceFrame::J2000};
    double specific_impulse_seconds{0.0};
};
struct FiniteBurnSegment final {
    Newtons thrust{0.0};
    Seconds specific_impulse{0.0};
    Seconds duration{0.0};
    Eigen::Vector3d direction_body_unit{Eigen::Vector3d::UnitX()};
    ReferenceFrame thrust_frame{ReferenceFrame::J2000};
};
struct TargeterSegment final {
    std::string objective;
    std::string variable;
    double target_value{0.0};
    double tolerance{1.0e-6};
    int maximum_iterations{30};
    double perturbation{1.0e-4};
};
using SegmentPayload = std::variant<InitialStateSegment, PropagationSegment,
                                    ImpulsiveManeuverSegment, FiniteBurnSegment,
                                    TargeterSegment>;

struct MissionSegment final {
    std::string id;
    std::string name;
    std::vector<std::string> parents;
    SegmentPayload payload;
};
// Applies a maneuver's instantaneous delta-v using its declared component frame
// and the ideal rocket equation. RTN components require the pre-impulse state in
// an inertial frame; unsupported frame pairs are rejected.
[[nodiscard]] CartesianState apply_impulsive_maneuver(
    const CartesianState& state, const ImpulsiveManeuverSegment& maneuver);

struct PropagationConfig final {
    IntegratorSettings integrator{};
    IntegratorMethod method{IntegratorMethod::DormandPrince54};
    bool enable_drag{false};
    bool enable_srp{false};
    double spacecraft_cd{2.2};
    double spacecraft_cr{1.3};
    double drag_area_m2{10.0};
    double srp_area_m2{10.0};
    AtmosphereModelKind atmosphere_model{AtmosphereModelKind::USStandard1976};
};

struct MissionRunOptions final {
    IntegratorSettings integrator{};
    IntegratorMethod method{IntegratorMethod::DormandPrince54};
    std::function<DynamicsModel(const std::string& dynamics_id, const CartesianState& state)> dynamics_factory;
    std::function<PropagationConfig(const std::string& segment_id, const PropagationSegment& segment)> propagation_config;
    bool stop_on_targeter{true};
    bool solve_targeters{true};
    bool enable_drag{false};
    bool enable_srp{false};
    double spacecraft_cd{2.2};
    double spacecraft_cr{1.3};
    double drag_area_m2{10.0};
    double srp_area_m2{10.0};
    AtmosphereModelKind atmosphere_model{AtmosphereModelKind::USStandard1976};
};

struct TargeterIterationRecord final {
    std::string segment_id;
    int iteration{0};
    double variable_value{0.0};
    double residual{0.0};
};

struct SegmentSampleRange final {
    std::string segment_id;
    std::size_t first_sample{0};
    std::size_t sample_count{0};
};

struct MissionExecutionResult final {
    std::vector<CartesianState> samples;
    std::vector<EventRecord> events;
    IntegratorStatistics statistics;
    std::vector<std::string> segment_trace;
    std::map<std::string, std::string> targeter_diagnostics;
    std::vector<TargeterIterationRecord> targeter_history;
    std::vector<SegmentSampleRange> segment_sample_ranges;
};

struct Mission final {
    int schema_version{1};
    std::string name;
    std::string description;
    std::vector<MissionSegment> segments;

    // Checks unique/nonempty IDs, known parents, DAG acyclicity, and payload
    // ranges. Parent ordering need not match storage ordering.
    void validate() const;
    [[nodiscard]] std::vector<std::string> topological_order() const;
    [[nodiscard]] MissionExecutionResult execute(const MissionRunOptions& options = {}) const;
};

[[nodiscard]] nlohmann::json mission_to_json(const Mission& mission);
[[nodiscard]] Mission mission_from_json(const nlohmann::json& document);
void save_mission_atomic(const Mission& mission, const std::filesystem::path& path);
[[nodiscard]] Mission load_mission(const std::filesystem::path& path);

} // namespace apogee::astro

