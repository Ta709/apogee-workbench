// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Apogee Workbench Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#include "apogee/astro/mission.hpp"

#include "apogee/astro/constants.hpp"
#include "apogee/astro/frames.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iterator>
#include <fstream>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace apogee::astro {
namespace {
using json = nlohmann::json;

json vector_to_json(const Eigen::Vector3d& vector) { return json::array({vector.x(), vector.y(), vector.z()}); }
Eigen::Vector3d vector_from_json(const json& value, const std::string& path) {
    if (!value.is_array() || value.size() != 3) throw std::invalid_argument(path + " must be a three-element array");
    Eigen::Vector3d result(value.at(0).get<double>(), value.at(1).get<double>(), value.at(2).get<double>());
    if (!result.allFinite()) throw std::invalid_argument(path + " must contain finite values");
    return result;
}
json state_to_json(const CartesianState& state) {
    state.validate();
    return json{{"epoch_tdb_seconds", state.epoch.tdb_seconds}, {"frame", to_string(state.frame)},
                {"center", state.center}, {"position_m", vector_to_json(state.position_m)},
                {"velocity_mps", vector_to_json(state.velocity_mps)}, {"mass_kg", state.mass_kg}};
}
CartesianState state_from_json(const json& value, const std::string& path) {
    CartesianState state;
    state.epoch.tdb_seconds = value.at("epoch_tdb_seconds").get<double>();
    state.frame = reference_frame_from_string(value.at("frame").get<std::string>());
    state.center = value.at("center").get<std::string>();
    state.position_m = vector_from_json(value.at("position_m"), path + ".position_m");
    state.velocity_mps = vector_from_json(value.at("velocity_mps"), path + ".velocity_mps");
    state.mass_kg = value.at("mass_kg").get<double>();
    state.validate();
    return state;
}
std::string segment_type(const SegmentPayload& payload) {
    if (std::holds_alternative<InitialStateSegment>(payload)) return "initial_state";
    if (std::holds_alternative<PropagationSegment>(payload)) return "propagation";
    if (std::holds_alternative<ImpulsiveManeuverSegment>(payload)) return "impulsive_maneuver";
    if (std::holds_alternative<FiniteBurnSegment>(payload)) return "finite_burn";
    return "targeter";
}
void validate_segment_payload(const MissionSegment& segment) {
    if (segment.id.empty()) throw std::invalid_argument("mission segment ID must not be empty");
    if (segment.name.empty()) throw std::invalid_argument("mission segment name must not be empty: " + segment.id);
    if (const auto* initial = std::get_if<InitialStateSegment>(&segment.payload)) {
        initial->state.validate();
        if (!segment.parents.empty()) throw std::invalid_argument("initial-state segment must not have parents: " + segment.id);
    } else {
        if (segment.parents.empty()) throw std::invalid_argument("non-initial segment requires at least one parent: " + segment.id);
    }
    if (const auto* propagation = std::get_if<PropagationSegment>(&segment.payload)) {
        if (!std::isfinite(propagation->duration_seconds) || propagation->duration_seconds == 0.0)
            throw std::invalid_argument("propagation duration must be finite and nonzero: " + segment.id);
        if (propagation->dynamics_id.empty()) throw std::invalid_argument("propagation dynamics ID is required: " + segment.id);
    }
    if (const auto* impulse = std::get_if<ImpulsiveManeuverSegment>(&segment.payload)) {
        if (!impulse->delta_v_mps.allFinite() || !std::isfinite(impulse->specific_impulse_seconds) ||
            !(impulse->specific_impulse_seconds > 0.0) || std::string(to_string(impulse->delta_v_frame)) == "Unknown")
            throw std::invalid_argument("impulsive maneuver values/frame are invalid: " + segment.id);
    }
    if (const auto* burn = std::get_if<FiniteBurnSegment>(&segment.payload)) {
        if (!(burn->thrust.value() > 0.0) || !(burn->specific_impulse.value() > 0.0) ||
            !(burn->duration.value() > 0.0) || !burn->direction_body_unit.allFinite() ||
            burn->direction_body_unit.norm() <= 0.0 || std::string(to_string(burn->thrust_frame)) == "Unknown")
            throw std::invalid_argument("finite burn requires positive thrust/Isp/duration and a known frame: " + segment.id);
    }
    if (const auto* targeter = std::get_if<TargeterSegment>(&segment.payload)) {
        if (targeter->objective.empty() || targeter->variable.empty() || !std::isfinite(targeter->target_value) ||
            !(targeter->tolerance >= 0.0) || targeter->maximum_iterations <= 0 || !std::isfinite(targeter->perturbation) ||
            targeter->perturbation == 0.0)
            throw std::invalid_argument("targeter requires objective, variable, finite target/tolerance/perturbation: " + segment.id);
    }
}
} // namespace

CartesianState apply_impulsive_maneuver(const CartesianState& state,
                                        const ImpulsiveManeuverSegment& maneuver) {
    state.validate();
    if (!maneuver.delta_v_mps.allFinite() || !std::isfinite(maneuver.specific_impulse_seconds) ||
        !(maneuver.specific_impulse_seconds > 0.0) || std::string(to_string(maneuver.delta_v_frame)) == "Unknown")
        throw std::invalid_argument("impulsive maneuver requires finite delta-v, a known frame, and positive Isp");

    Eigen::Vector3d delta_v_in_state_frame;
    if (maneuver.delta_v_frame == state.frame) {
        delta_v_in_state_frame = maneuver.delta_v_mps;
    } else if (maneuver.delta_v_frame == ReferenceFrame::RTN) {
        if (state.frame != ReferenceFrame::J2000 && state.frame != ReferenceFrame::HeliocentricEcliptic)
            throw FrameError("RTN impulse conversion requires an inertial pre-impulse state");
        const FrameTransform to_rtn = rtn_transform(state);
        delta_v_in_state_frame = to_rtn.rotation.transpose() * maneuver.delta_v_mps;
    } else {
        if (state.frame == ReferenceFrame::RTN)
            throw FrameError("converting an inertial impulse into an RTN state requires its inertial reference state");
        const FrameTransform transform = inertial_transform(maneuver.delta_v_frame, state.frame,
                                                              state.epoch, state.center);
        // A delta-v is a free vector: rotate components only, without adding
        // frame-origin velocity or rotating-coordinate transport terms.
        delta_v_in_state_frame = transform.rotation * maneuver.delta_v_mps;
    }

    constexpr double standard_gravity_mps2 = 9.80665;
    const double mass_ratio = std::exp(-delta_v_in_state_frame.norm() /
                                       (maneuver.specific_impulse_seconds * standard_gravity_mps2));
    const double final_mass = state.mass_kg * mass_ratio;
    if (!(std::isfinite(final_mass) && final_mass > 0.0))
        throw std::overflow_error("impulsive maneuver exhausts representable spacecraft mass");
    CartesianState result = state;
    result.velocity_mps += delta_v_in_state_frame;
    result.mass_kg = final_mass;
    return result;
}

void Mission::validate() const {
    if (schema_version != 1) throw std::invalid_argument("unsupported mission schema version: " + std::to_string(schema_version));
    if (name.empty()) throw std::invalid_argument("mission name must not be empty");
    std::unordered_map<std::string, const MissionSegment*> by_id;
    for (const auto& segment : segments) {
        validate_segment_payload(segment);
        if (!by_id.emplace(segment.id, &segment).second)
            throw std::invalid_argument("duplicate mission segment ID: " + segment.id);
    }
    for (const auto& segment : segments) {
        std::set<std::string> unique_parents;
        for (const auto& parent : segment.parents) {
            if (!by_id.contains(parent)) throw std::invalid_argument("missing parent '" + parent + "' for segment " + segment.id);
            if (!unique_parents.insert(parent).second) throw std::invalid_argument("duplicate parent '" + parent + "' for segment " + segment.id);
            if (parent == segment.id) throw std::invalid_argument("segment cannot parent itself: " + segment.id);
        }
    }
    (void)topological_order();
}

std::vector<std::string> Mission::topological_order() const {
    std::unordered_map<std::string, std::size_t> indegree;
    std::unordered_map<std::string, std::vector<std::string>> children;
    for (const auto& segment : segments) {
        if (segment.id.empty()) throw std::invalid_argument("mission segment ID must not be empty");
        if (!indegree.emplace(segment.id, segment.parents.size()).second)
            throw std::invalid_argument("duplicate mission segment ID: " + segment.id);
    }
    for (const auto& segment : segments) {
        for (const auto& parent : segment.parents) {
            if (!indegree.contains(parent))
                throw std::invalid_argument("missing parent '" + parent + "' for segment " + segment.id);
            children[parent].push_back(segment.id);
        }
    }
    std::priority_queue<std::string, std::vector<std::string>, std::greater<>> ready;
    for (const auto& [id, degree] : indegree) if (degree == 0) ready.push(id);
    std::vector<std::string> order;
    while (!ready.empty()) {
        const std::string id = ready.top(); ready.pop();
        order.push_back(id);
        for (const auto& child : children[id]) if (--indegree[child] == 0) ready.push(child);
    }
    if (order.size() != segments.size()) throw std::invalid_argument("mission segment graph contains a cycle");
    return order;
}

nlohmann::json mission_to_json(const Mission& mission) {
    mission.validate();
    json segments = json::array();
    for (const auto& segment : mission.segments) {
        json item{{"id", segment.id}, {"name", segment.name}, {"parents", segment.parents},
                  {"type", segment_type(segment.payload)}};
        if (const auto* initial = std::get_if<InitialStateSegment>(&segment.payload)) {
            item["state"] = state_to_json(initial->state);
        } else if (const auto* propagation = std::get_if<PropagationSegment>(&segment.payload)) {
            item["duration_seconds"] = propagation->duration_seconds;
            item["dynamics_id"] = propagation->dynamics_id;
        } else if (const auto* impulse = std::get_if<ImpulsiveManeuverSegment>(&segment.payload)) {
            item["delta_v_mps"] = vector_to_json(impulse->delta_v_mps);
            item["delta_v_frame"] = to_string(impulse->delta_v_frame);
            item["specific_impulse_seconds"] = impulse->specific_impulse_seconds;
        } else if (const auto* burn = std::get_if<FiniteBurnSegment>(&segment.payload)) {
            item["thrust_n"] = burn->thrust.value();
            item["specific_impulse_s"] = burn->specific_impulse.value();
            item["duration_s"] = burn->duration.value();
            item["direction_unit"] = vector_to_json(burn->direction_body_unit.normalized());
            item["thrust_frame"] = to_string(burn->thrust_frame);
        } else if (const auto* targeter = std::get_if<TargeterSegment>(&segment.payload)) {
            item["objective"] = targeter->objective;
            item["variable"] = targeter->variable;
            item["target_value"] = targeter->target_value;
            item["tolerance"] = targeter->tolerance;
            item["maximum_iterations"] = targeter->maximum_iterations;
            item["perturbation"] = targeter->perturbation;
        }
        segments.push_back(std::move(item));
    }
    return json{{"schema_version", mission.schema_version},
                {"metadata", {{"name", mission.name}, {"description", mission.description}}},
                {"segments", std::move(segments)}};
}

Mission mission_from_json(const nlohmann::json& document) {
    if (!document.is_object()) throw std::invalid_argument("mission document root must be an object");
    Mission mission;
    mission.schema_version = document.at("schema_version").get<int>();
    if (mission.schema_version != 1)
        throw std::invalid_argument("unsupported future/unknown mission schema version: " + std::to_string(mission.schema_version));
    const auto& metadata = document.at("metadata");
    mission.name = metadata.at("name").get<std::string>();
    mission.description = metadata.at("description").get<std::string>();
    const auto& segments = document.at("segments");
    if (!segments.is_array()) throw std::invalid_argument("mission.segments must be an array");
    for (std::size_t index = 0; index < segments.size(); ++index) {
        const auto& item = segments.at(index);
        const std::string path = "mission.segments[" + std::to_string(index) + "]";
        MissionSegment segment;
        segment.id = item.at("id").get<std::string>();
        segment.name = item.at("name").get<std::string>();
        segment.parents = item.at("parents").get<std::vector<std::string>>();
        const std::string type = item.at("type").get<std::string>();
        if (type == "initial_state") {
            segment.payload = InitialStateSegment{state_from_json(item.at("state"), path + ".state")};
        } else if (type == "propagation") {
            segment.payload = PropagationSegment{item.at("duration_seconds").get<double>(),
                                                 item.at("dynamics_id").get<std::string>()};
        } else if (type == "impulsive_maneuver") {
            segment.payload = ImpulsiveManeuverSegment{vector_from_json(item.at("delta_v_mps"), path + ".delta_v_mps"),
                reference_frame_from_string(item.at("delta_v_frame").get<std::string>()),
                item.at("specific_impulse_seconds").get<double>()};
        } else if (type == "finite_burn") {
            segment.payload = FiniteBurnSegment{
                Newtons(item.at("thrust_n").get<double>()),
                Seconds(item.at("specific_impulse_s").get<double>()),
                Seconds(item.at("duration_s").get<double>()),
                vector_from_json(item.at("direction_unit"), path + ".direction_unit"),
                item.contains("thrust_frame") ? reference_frame_from_string(item.at("thrust_frame").get<std::string>())
                                              : ReferenceFrame::J2000};
        } else if (type == "targeter") {
            segment.payload = TargeterSegment{
                item.at("objective").get<std::string>(),
                item.at("variable").get<std::string>(),
                item.at("target_value").get<double>(),
                item.value("tolerance", 1.0e-6),
                item.value("maximum_iterations", 30),
                item.value("perturbation", 1.0e-4)};
        } else {
            throw std::invalid_argument(path + ".type is unknown: " + type);
        }
        mission.segments.push_back(std::move(segment));
    }
    mission.validate();
    return mission;
}

void save_mission_atomic(const Mission& mission, const std::filesystem::path& path) {
    if (path.empty()) throw std::invalid_argument("mission output path must not be empty");
    const auto document = mission_to_json(mission);
    auto temp = path;
    temp += ".tmp." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    try {
        {
            std::ofstream output(temp, std::ios::binary | std::ios::trunc);
            if (!output) throw std::runtime_error("cannot open temporary mission file: " + temp.string());
            output << document.dump(2) << '\n';
            output.flush();
            if (!output) throw std::runtime_error("failed writing temporary mission file: " + temp.string());
        }
#ifdef _WIN32
        if (!MoveFileExW(temp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
            throw std::runtime_error("atomic mission replace failed with Windows error " + std::to_string(GetLastError()));
#else
        std::filesystem::rename(temp, path);
#endif
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(temp, ignored);
        throw;
    }
}

Mission load_mission(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("cannot open mission file: " + path.string());
    const std::string contents{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    try {
        const auto document = nlohmann::json::parse(contents);
        return mission_from_json(document);
    } catch (const nlohmann::json::parse_error& error) {
        const std::size_t offset = error.byte == 0 ? 0 : std::min(error.byte - 1, contents.size());
        std::size_t line = 1, column = 1;
        for (std::size_t index = 0; index < offset; ++index) {
            if (contents[index] == '\n') { ++line; column = 1; }
            else ++column;
        }
        throw std::runtime_error("mission JSON parse error in " + path.string() + " at line " +
            std::to_string(line) + ", column " + std::to_string(column) + ": " + error.what());
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error("invalid mission JSON structure in " + path.string() + ": " + error.what());
    }
}

namespace {
double objective_value(const CartesianState& state, const std::string& objective) {
    if (objective == "radius_m") return state.position_m.norm();
    if (objective == "speed_mps") return state.velocity_mps.norm();
    if (objective == "x_m") return state.position_m.x();
    if (objective == "y_m") return state.position_m.y();
    if (objective == "z_m") return state.position_m.z();
    if (objective == "mass_kg") return state.mass_kg;
    throw std::invalid_argument("unsupported targeter objective: " + objective);
}

void apply_target_variable(MissionSegment& segment, const std::string& variable, double value) {
    if (auto* impulse = std::get_if<ImpulsiveManeuverSegment>(&segment.payload)) {
        if (variable == "dvx_mps") impulse->delta_v_mps.x() = value;
        else if (variable == "dvy_mps") impulse->delta_v_mps.y() = value;
        else if (variable == "dvz_mps") impulse->delta_v_mps.z() = value;
        else throw std::invalid_argument("unsupported impulse targeter variable: " + variable);
        return;
    }
    if (auto* burn = std::get_if<FiniteBurnSegment>(&segment.payload)) {
        if (variable == "duration_s") burn->duration = Seconds(value);
        else if (variable == "thrust_n") burn->thrust = Newtons(value);
        else throw std::invalid_argument("unsupported finite-burn targeter variable: " + variable);
        return;
    }
    throw std::invalid_argument("targeter variable requires an impulse or finite-burn predecessor");
}

double read_target_variable(const MissionSegment& segment, const std::string& variable) {
    if (const auto* impulse = std::get_if<ImpulsiveManeuverSegment>(&segment.payload)) {
        if (variable == "dvx_mps") return impulse->delta_v_mps.x();
        if (variable == "dvy_mps") return impulse->delta_v_mps.y();
        if (variable == "dvz_mps") return impulse->delta_v_mps.z();
    }
    if (const auto* burn = std::get_if<FiniteBurnSegment>(&segment.payload)) {
        if (variable == "duration_s") return burn->duration.value();
        if (variable == "thrust_n") return burn->thrust.value();
    }
    throw std::invalid_argument("unsupported targeter variable: " + variable);
}
} // namespace

MissionExecutionResult Mission::execute(const MissionRunOptions& options) const {
    validate();
    MissionExecutionResult result;
    std::unordered_map<std::string, const MissionSegment*> by_id;
    for (const auto& segment : segments) by_id.emplace(segment.id, &segment);

    LowPrecisionAnalyticEphemeris ephem;
    class BodyFixedGravityAdapter final : public ForceModel {
    public:
        explicit BodyFixedGravityAdapter(std::shared_ptr<const ForceModel> inner) : inner_(std::move(inner)) {}
        [[nodiscard]] Eigen::Vector3d acceleration_mps2(const CartesianState& state, const ForceContext& context) const override {
            if (context.frame == ReferenceFrame::EarthFixed) return inner_->acceleration_mps2(state, context);
            // Body-fixed gravity: transform position into EarthFixed, evaluate, rotate acceleration back to inertial.
            const auto tf = inertial_transform(context.frame, ReferenceFrame::EarthFixed, context.epoch, context.center);
            CartesianState bf = state;
            bf.frame = ReferenceFrame::EarthFixed;
            bf.position_m = tf.rotation * state.position_m;
            bf.velocity_mps = tf.rotation * state.velocity_mps; // velocity not used by zonal gravity, but keep consistent
            ForceContext bfCtx = context; bfCtx.frame = ReferenceFrame::EarthFixed;
            const Eigen::Vector3d a_bf = inner_->acceleration_mps2(bf, bfCtx);
            return tf.rotation.transpose() * a_bf;
        }
        [[nodiscard]] std::string id() const override { return inner_->id() + "+bf-adapter"; }
    private:
        std::shared_ptr<const ForceModel> inner_;
    };

    auto default_factory = [&](const std::string& dynamics_id, const CartesianState& state) -> DynamicsModel {
        const auto slash = dynamics_id.find('/');
        const std::string model = slash == std::string::npos ? dynamics_id : dynamics_id.substr(0, slash);
        const std::string body_name = slash == std::string::npos ? state.center : dynamics_id.substr(slash + 1);
        if (model == "cr3bp_earth_moon" || model == "earth_moon_cr3bp" || dynamics_id == "cr3bp_earth_moon" || dynamics_id == "earth_moon_cr3bp") {
            return DynamicsModel({std::make_shared<EarthMoonCR3BP>(BodyCatalog::get("Earth").gm_m3ps2, BodyCatalog::get("Moon").gm_m3ps2, Meters(384400000.0))});
        }
        const auto body = BodyCatalog::get(body_name);
        std::vector<std::shared_ptr<const ForceModel>> forces;
        if (model == "point_mass") {
            forces.push_back(std::make_shared<PointMassGravity>(body.gm_m3ps2));
        } else if (model == "j2") {
            forces.push_back(std::make_shared<BodyFixedGravityAdapter>(std::make_shared<J2Gravity>(body)));
        } else if (model == "j2_j4" || model == "zonal_j4" || model == "full") {
            forces.push_back(std::make_shared<PointMassGravity>(body.gm_m3ps2));
            if (body_name == "Earth" || body.j2 != 0.0) forces.push_back(std::make_shared<BodyFixedGravityAdapter>(std::make_shared<ZonalGravity>(body)));
        } else {
            throw std::invalid_argument("unsupported dynamics model: " + dynamics_id);
        }
        if (options.enable_drag) {
            forces.push_back(std::make_shared<AtmosphericDrag>(body, options.spacecraft_cd, options.drag_area_m2, options.atmosphere_model));
        }
        if (options.enable_srp) {
            auto sun_provider = [&, body_name](Epoch e) { return ephem.state("Sun", body_name, e).state.position_m; };
            forces.push_back(std::make_shared<SolarRadiationPressure>(options.spacecraft_cr, options.srp_area_m2, body.equatorial_radius_m, sun_provider));
        }
        return DynamicsModel(std::move(forces));
    };
    auto factory = options.dynamics_factory ? options.dynamics_factory : default_factory;

    auto propagate_state = [&](const std::string& seg_id, CartesianState state, const PropagationSegment& propagation,
                               std::shared_ptr<const ForceModel> extra_force = nullptr) {
        PropagationConfig pcfg;
        pcfg.integrator = options.integrator; pcfg.method = options.method;
        pcfg.enable_drag = options.enable_drag; pcfg.enable_srp = options.enable_srp;
        pcfg.spacecraft_cd = options.spacecraft_cd; pcfg.spacecraft_cr = options.spacecraft_cr;
        pcfg.drag_area_m2 = options.drag_area_m2; pcfg.srp_area_m2 = options.srp_area_m2;
        pcfg.atmosphere_model = options.atmosphere_model;
        if (options.propagation_config) pcfg = options.propagation_config(seg_id, propagation);
        MissionRunOptions local = options;
        local.method = pcfg.method; local.integrator = pcfg.integrator;
        local.enable_drag = pcfg.enable_drag; local.enable_srp = pcfg.enable_srp;
        local.spacecraft_cd = pcfg.spacecraft_cd; local.spacecraft_cr = pcfg.spacecraft_cr;
        local.drag_area_m2 = pcfg.drag_area_m2; local.srp_area_m2 = pcfg.srp_area_m2;
        local.atmosphere_model = pcfg.atmosphere_model;
        auto local_factory = [&](const std::string& dynamics_id, const CartesianState& st) -> DynamicsModel {
            const auto slash = dynamics_id.find('/');
            const std::string model = slash == std::string::npos ? dynamics_id : dynamics_id.substr(0, slash);
            const std::string body_name = slash == std::string::npos ? st.center : dynamics_id.substr(slash + 1);
            if (model == "cr3bp_earth_moon" || model == "earth_moon_cr3bp" || dynamics_id == "cr3bp_earth_moon" || dynamics_id == "earth_moon_cr3bp")
                return DynamicsModel({std::make_shared<EarthMoonCR3BP>(BodyCatalog::get("Earth").gm_m3ps2, BodyCatalog::get("Moon").gm_m3ps2, Meters(384400000.0))});
            const auto body = BodyCatalog::get(body_name);
            std::vector<std::shared_ptr<const ForceModel>> forces;
            auto wrapBf = [](std::shared_ptr<const ForceModel> inner)->std::shared_ptr<const ForceModel>{
                class Bf final : public ForceModel {
                public: explicit Bf(std::shared_ptr<const ForceModel> i):i_(std::move(i)){}
                    Eigen::Vector3d acceleration_mps2(const CartesianState& state, const ForceContext& ctx) const override {
                        if (ctx.frame==ReferenceFrame::EarthFixed) return i_->acceleration_mps2(state,ctx);
                        const auto tf=inertial_transform(ctx.frame,ReferenceFrame::EarthFixed,ctx.epoch,ctx.center);
                        CartesianState bf=state; bf.frame=ReferenceFrame::EarthFixed; bf.position_m=tf.rotation*state.position_m; bf.velocity_mps=tf.rotation*state.velocity_mps;
                        ForceContext bc=ctx; bc.frame=ReferenceFrame::EarthFixed;
                        return tf.rotation.transpose()*i_->acceleration_mps2(bf,bc);
                    }
                    std::string id() const override { return i_->id()+"+bf"; }
                private: std::shared_ptr<const ForceModel> i_;
                };
                return std::make_shared<Bf>(std::move(inner));
            };
            if (model == "point_mass") forces.push_back(std::make_shared<PointMassGravity>(body.gm_m3ps2));
            else if (model == "j2") forces.push_back(wrapBf(std::make_shared<J2Gravity>(body)));
            else if (model == "j2_j4" || model == "zonal_j4" || model == "full") { forces.push_back(std::make_shared<PointMassGravity>(body.gm_m3ps2)); if (body_name=="Earth" || body.j2!=0.0) forces.push_back(wrapBf(std::make_shared<ZonalGravity>(body))); }
            else throw std::invalid_argument("unsupported dynamics model: " + dynamics_id);
            if (local.enable_drag) forces.push_back(std::make_shared<AtmosphericDrag>(body, local.spacecraft_cd, local.drag_area_m2, local.atmosphere_model));
            if (local.enable_srp) {
                auto sun_provider = [&, body_name](Epoch e) { return ephem.state("Sun", body_name, e).state.position_m; };
                forces.push_back(std::make_shared<SolarRadiationPressure>(local.spacecraft_cr, local.srp_area_m2, body.equatorial_radius_m, sun_provider));
            }
            return DynamicsModel(std::move(forces));
        };
        DynamicsModel dynamics = options.dynamics_factory ? options.dynamics_factory(propagation.dynamics_id, state) : local_factory(propagation.dynamics_id, state);
        if (extra_force) { auto f=dynamics.force_models(); f.push_back(std::move(extra_force)); dynamics=DynamicsModel(std::move(f)); }
        IntegratorSettings settings = local.integrator;
        if (settings.initial_step_seconds <= 0.0) settings.initial_step_seconds = std::min(60.0, std::abs(propagation.duration_seconds) / 10.0);
        const Epoch end{state.epoch.tdb_seconds + propagation.duration_seconds};
        PropagationResult propagated = local.method == IntegratorMethod::PrinceDormand78
            ? propagate_prince_dormand78(state, end, dynamics, settings)
            : propagate_dopri54(state, end, dynamics, settings);
        result.statistics.accepted_steps += propagated.statistics.accepted_steps;
        result.statistics.rejected_steps += propagated.statistics.rejected_steps;
        result.statistics.derivative_evaluations += propagated.statistics.derivative_evaluations;
        result.events.insert(result.events.end(), propagated.events.begin(), propagated.events.end());
        for (std::size_t i = 0; i < propagated.samples.size(); ++i) {
            if (!result.samples.empty() && i == 0 &&
                same_state_domain(propagated.samples[i], result.samples.back())) continue;
            result.samples.push_back(propagated.samples[i]);
        }
        if (propagated.samples.empty()) throw std::runtime_error("propagation produced no samples");
        return propagated.samples.back();
    };

    auto addSample = [&](const CartesianState& s) {
        if (!result.samples.empty() && same_state_domain(s, result.samples.back())) return;
        result.samples.push_back(s);
    };
    std::optional<CartesianState> current;
    for (const auto& id : topological_order()) {
        const auto& segment = *by_id.at(id);
        result.segment_trace.push_back(id);
        std::size_t rangeStart = result.samples.size();
        if (const auto* initial = std::get_if<InitialStateSegment>(&segment.payload)) {
            current = initial->state;
            addSample(*current);
            result.segment_sample_ranges.push_back({id, rangeStart, result.samples.size()-rangeStart});
            continue;
        }
        if (!current) throw std::runtime_error("mission execution missing current state before segment " + id);
        if (const auto* propagation = std::get_if<PropagationSegment>(&segment.payload)) {
            current = propagate_state(id, *current, *propagation);
            result.events.push_back({id+":end", current->epoch, *current, 0.0});
            if (propagation->dynamics_id.find("cr3bp") != std::string::npos) result.events.push_back({id+":cr3bp_synodic", current->epoch, *current, 0.0});
            result.segment_sample_ranges.push_back({id, rangeStart, result.samples.size()-rangeStart});
            continue;
        }
        if (const auto* impulse = std::get_if<ImpulsiveManeuverSegment>(&segment.payload)) {
            current = apply_impulsive_maneuver(*current, *impulse);
            addSample(*current);
            result.segment_sample_ranges.push_back({id, rangeStart, result.samples.size()-rangeStart});
            continue;
        }
        if (const auto* burn = std::get_if<FiniteBurnSegment>(&segment.payload)) {
            DynamicsModel dynamics = factory("point_mass/" + current->center, *current);
            const Eigen::Vector3d direction = burn->direction_body_unit.normalized();
            const auto thrust = std::make_shared<ConstantThrust>(burn->thrust, direction, burn->specific_impulse);
            auto forces = dynamics.force_models(); forces.push_back(thrust); dynamics = DynamicsModel(std::move(forces));
            IntegratorSettings settings = options.integrator;
            if (settings.initial_step_seconds <= 0.0) settings.initial_step_seconds = std::min(10.0, burn->duration.value() / 20.0);
            settings.maximum_step_seconds = std::min(settings.maximum_step_seconds, std::max(1.0, burn->duration.value() / 10.0));
            const Epoch end{current->epoch.tdb_seconds + burn->duration.value()};
            auto propagated = options.method == IntegratorMethod::PrinceDormand78
                ? propagate_prince_dormand78(*current, end, dynamics, settings)
                : propagate_dopri54(*current, end, dynamics, settings);
            result.statistics.accepted_steps += propagated.statistics.accepted_steps;
            result.statistics.rejected_steps += propagated.statistics.rejected_steps;
            result.statistics.derivative_evaluations += propagated.statistics.derivative_evaluations;
            for (std::size_t i = 0; i < propagated.samples.size(); ++i) { if (i==0) { addSample(propagated.samples[i]); } else addSample(propagated.samples[i]); }
            if (propagated.samples.empty()) throw std::runtime_error("finite burn produced no samples");
            current = propagated.samples.back();
            result.segment_sample_ranges.push_back({id, rangeStart, result.samples.size()-rangeStart});
            continue;
        }
        if (const auto* targeter = std::get_if<TargeterSegment>(&segment.payload)) {
            if (!options.solve_targeters) {
                result.targeter_diagnostics[id] = "skipped";
                result.segment_sample_ranges.push_back({id, rangeStart, 0});
                continue;
            }
            // Simple one-variable secant/Newton correction over the immediately preceding
            // adjustable segment. This keeps targeters real and auditable in-core.
            if (result.segment_trace.size() < 2)
                throw std::invalid_argument("targeter requires a preceding adjustable segment: " + id);
            const std::string previous_id = result.segment_trace[result.segment_trace.size() - 2];
            auto* previous = const_cast<MissionSegment*>(by_id.at(previous_id));
            const double initial = read_target_variable(*previous, targeter->variable);
            double x0 = initial;
            double x1 = initial + targeter->perturbation;
            auto evaluate = [&](double x) {
                auto trial = *this;
                for (auto& s : trial.segments) if (s.id == previous_id) apply_target_variable(s, targeter->variable, x);
                MissionRunOptions trial_opts = options;
                trial_opts.stop_on_targeter = false;
                trial_opts.solve_targeters = false;
                auto trial_result = trial.execute(trial_opts);
                if (trial_result.samples.empty()) throw std::runtime_error("targeter trial produced no samples");
                return objective_value(trial_result.samples.back(), targeter->objective) - targeter->target_value;
            };
            double f0 = evaluate(x0);
            result.targeter_history.push_back({id, 0, x0, f0});
            double f1 = evaluate(x1);
            result.targeter_history.push_back({id, 1, x1, f1});
            double solved = x1;
            bool converged = std::abs(f1) <= targeter->tolerance;
            for (int iter = 0; iter < targeter->maximum_iterations && !converged; ++iter) {
                const double denom = f1 - f0;
                const double step = std::abs(denom) > 1.0e-14 ? -f1 * (x1 - x0) / denom : -f1 * 1.0e-6;
                const double x2 = x1 + step;
                const double f2 = evaluate(x2);
                result.targeter_history.push_back({id, iter + 2, x2, f2});
                x0 = x1; f0 = f1; x1 = x2; f1 = f2; solved = x2;
                converged = std::abs(f1) <= targeter->tolerance;
            }
            apply_target_variable(*previous, targeter->variable, solved);
            result.targeter_diagnostics[id] = converged ? "converged" : "max_iterations";
            // Re-run from beginning is expensive; keep this simple by only marking
            // the segment. Workbench runs full mission execute after edits.
            if (options.stop_on_targeter) {
                current = result.samples.back();
            }
            continue;
        }
    }
    return result;
}

} // namespace apogee::astro


