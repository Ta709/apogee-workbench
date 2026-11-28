#include "apogee/ui/mission.hpp"

#include "apogee/astro/astro.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#include <system_error>
#include <type_traits>
#include <unordered_map>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cstdio>
#endif

namespace apogee::ui {
namespace {
using Json = nlohmann::json;
using namespace apogee::astro;
constexpr const char* extensionKey = "apogee_workbench_extensions";
constexpr const char* propagationSettingsKey = "apogee_workbench_propagation_settings";

[[nodiscard]] Json propagationSettingsJson(const Propagate& s) {
    return {{"integrator", s.integrator},
            {"relative_tolerance", s.relativeTolerance},
            {"absolute_position_tolerance_m", s.absolutePositionToleranceMeters},
            {"absolute_velocity_tolerance_mps", s.absoluteVelocityToleranceMetersPerSecond},
            {"absolute_mass_tolerance_kg", s.absoluteMassToleranceKilograms},
            {"initial_step_s", s.initialStepSeconds},
            {"minimum_step_s", s.minimumStepSeconds},
            {"maximum_step_s", s.maximumStepSeconds},
            {"maximum_steps", s.maximumSteps},
            {"drag_enabled", s.dragEnabled},
            {"srp_enabled", s.srpEnabled},
            {"spacecraft_cd", s.spacecraftCd},
            {"spacecraft_cr", s.spacecraftCr},
            {"drag_area_m2", s.dragAreaM2},
            {"srp_area_m2", s.srpAreaM2},
            {"atmosphere_model", s.atmosphereModel}};
}

void applyPropagationSettings(Propagate& s, const Json& v) {
    if (!v.is_object()) return;
    s.integrator = v.value("integrator", s.integrator);
    s.relativeTolerance = v.value("relative_tolerance", s.relativeTolerance);
    s.absolutePositionToleranceMeters = v.value("absolute_position_tolerance_m", s.absolutePositionToleranceMeters);
    s.absoluteVelocityToleranceMetersPerSecond = v.value("absolute_velocity_tolerance_mps", s.absoluteVelocityToleranceMetersPerSecond);
    s.absoluteMassToleranceKilograms = v.value("absolute_mass_tolerance_kg", s.absoluteMassToleranceKilograms);
    s.initialStepSeconds = v.value("initial_step_s", s.initialStepSeconds);
    s.minimumStepSeconds = v.value("minimum_step_s", s.minimumStepSeconds);
    s.maximumStepSeconds = v.value("maximum_step_s", s.maximumStepSeconds);
    s.maximumSteps = v.value("maximum_steps", s.maximumSteps);
    s.dragEnabled = v.value("drag_enabled", s.dragEnabled);
    s.srpEnabled = v.value("srp_enabled", s.srpEnabled);
    s.spacecraftCd = v.value("spacecraft_cd", s.spacecraftCd);
    s.spacecraftCr = v.value("spacecraft_cr", s.spacecraftCr);
    s.dragAreaM2 = v.value("drag_area_m2", s.dragAreaM2);
    s.srpAreaM2 = v.value("srp_area_m2", s.srpAreaM2);
    s.atmosphereModel = v.value("atmosphere_model", s.atmosphereModel);
}

void atomicWrite(const Json& document, const std::filesystem::path& path) {
    auto temporary = path;
    temporary += ".workbench.tmp";
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output) throw std::runtime_error("could not create temporary mission file: " + temporary.string());
        output << document.dump(2) << '\n';
        output.flush();
        if (!output) throw std::runtime_error("failed writing temporary mission file: " + temporary.string());
    }
#ifdef _WIN32
    if (!MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const auto code = static_cast<int>(GetLastError());
        std::error_code ignored; std::filesystem::remove(temporary, ignored);
        throw std::system_error(code, std::system_category(), "could not replace mission file");
    }
#else
    if (std::rename(temporary.string().c_str(), path.string().c_str()) != 0) {
        const auto code = errno;
        std::error_code ignored; std::filesystem::remove(temporary, ignored);
        throw std::system_error(code, std::generic_category(), "could not replace mission file");
    }
#endif
}

[[nodiscard]] bool finite(double v) { return std::isfinite(v); }
void requireFinite(double value, const std::string& field, const Segment& segment, std::vector<ValidationIssue>& issues) {
    if (!finite(value)) issues.push_back({segment.id, field + " must be a finite number"});
}
} // namespace

Segment makeSegment(SegmentPayload payload, std::size_t ordinal) {
    const std::string type = segmentType(payload);
    return {type + "-" + std::to_string(ordinal), type, std::move(payload)};
}

std::string segmentType(const SegmentPayload& payload) {
    return std::visit([](const auto& value) -> std::string {
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, InitialState>) return "Initial State";
        if constexpr (std::is_same_v<T, Propagate>) return "Propagate";
        if constexpr (std::is_same_v<T, Impulse>) return "Impulse";
        if constexpr (std::is_same_v<T, FiniteBurn>) return "Finite Burn";
        return "Targeter";
    }, payload);
}

std::vector<ValidationIssue> validateMission(const Mission& mission) {
    std::vector<ValidationIssue> issues;
    if (mission.name.empty()) issues.push_back({"", "Mission name is required"});
    std::unordered_map<std::string, bool> ids;
    std::size_t initialCount = 0;
    for (std::size_t index = 0; index < mission.segments.size(); ++index) {
        const auto& segment = mission.segments[index];
        if (segment.id.empty() || !ids.emplace(segment.id, true).second)
            issues.push_back({segment.id, "Segment ID is empty or duplicated"});
        std::visit([&](const auto& value) {
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, InitialState>) {
                ++initialCount;
                if (index != 0) issues.push_back({segment.id, "Initial State must be the first segment"});
                requireFinite(value.epochTdbSeconds, "TDB epoch", segment, issues);
                if (value.center.empty()) issues.push_back({segment.id, "Center / origin is required"});
                try { (void)reference_frame_from_string(value.frame); } catch (...) { issues.push_back({segment.id, "Unknown frame"}); }
                for (const auto& [n, label] : std::initializer_list<std::pair<double, const char*>>{
                        {value.xMeters, "x"}, {value.yMeters, "y"}, {value.zMeters, "z"},
                        {value.vxMetersPerSecond, "vx"}, {value.vyMetersPerSecond, "vy"}, {value.vzMetersPerSecond, "vz"},
                        {value.massKilograms, "mass"}}) requireFinite(n, label, segment, issues);
                if (value.massKilograms <= 0.0) issues.push_back({segment.id, "Mass must be > 0"});
                if (std::hypot(value.xMeters, value.yMeters, value.zMeters) == 0.0)
                    issues.push_back({segment.id, "Position must be non-zero"});
            } else if constexpr (std::is_same_v<T, Propagate>) {
                for (const auto& [n, label] : std::initializer_list<std::pair<double, const char*>>{
                        {value.durationSeconds, "duration"}, {value.relativeTolerance, "rtol"},
                        {value.absolutePositionToleranceMeters, "atol_pos"}, {value.absoluteVelocityToleranceMetersPerSecond, "atol_vel"},
                        {value.absoluteMassToleranceKilograms, "atol_mass"}, {value.initialStepSeconds, "initial step"},
                        {value.minimumStepSeconds, "min step"}, {value.maximumStepSeconds, "max step"}})
                    requireFinite(n, label, segment, issues);
                if (value.durationSeconds == 0.0) issues.push_back({segment.id, "Duration must be non-zero"});
                if (value.relativeTolerance <= 0.0) issues.push_back({segment.id, "Relative tolerance must be > 0"});
                if (value.maximumSteps <= 0) issues.push_back({segment.id, "Maximum steps must be > 0"});
                if (value.dynamicsId.empty()) issues.push_back({segment.id, "Dynamics model is required"});
            } else if constexpr (std::is_same_v<T, Impulse>) {
                try { (void)reference_frame_from_string(value.frame); } catch (...) { issues.push_back({segment.id, "Unknown impulse frame"}); }
                for (double n : {value.dvxMetersPerSecond, value.dvyMetersPerSecond, value.dvzMetersPerSecond, value.specificImpulseSeconds})
                    if (!finite(n)) issues.push_back({segment.id, "Impulse values must be finite"});
                if (value.specificImpulseSeconds <= 0.0) issues.push_back({segment.id, "Impulse Isp must be > 0"});
            } else if constexpr (std::is_same_v<T, FiniteBurn>) {
                for (double n : {value.thrustNewtons, value.specificImpulseSeconds, value.durationSeconds, value.directionX, value.directionY, value.directionZ})
                    if (!finite(n)) issues.push_back({segment.id, "Finite burn values must be finite"});
                if (value.thrustNewtons <= 0.0 || value.specificImpulseSeconds <= 0.0 || value.durationSeconds <= 0.0)
                    issues.push_back({segment.id, "Thrust, Isp, and duration must be > 0"});
                if (std::hypot(value.directionX, value.directionY, value.directionZ) <= 0.0)
                    issues.push_back({segment.id, "Burn direction must be non-zero"});
            } else if constexpr (std::is_same_v<T, Targeter>) {
                if (value.objective.empty() || value.variable.empty()) issues.push_back({segment.id, "Targeter objective/variable required"});
                if (!finite(value.targetValue) || !finite(value.tolerance) || !finite(value.perturbation))
                    issues.push_back({segment.id, "Targeter numeric values must be finite"});
                if (value.maximumIterations <= 0) issues.push_back({segment.id, "Targeter iterations must be > 0"});
            }
        }, segment.payload);
    }
    if (initialCount == 0) issues.push_back({"", "Add an Initial State"});
    if (initialCount > 1) issues.push_back({"", "Only one Initial State is supported"});
    return issues;
}

bool missionHasRunnablePropagation(const Mission& mission) {
    if (!validateMission(mission).empty()) return false;
    bool hasProp = false;
    for (const auto& s : mission.segments) {
        if (std::holds_alternative<Propagate>(s.payload)) hasProp = true;
    }
    return hasProp;
}

apogee::astro::Mission toAstroMission(const Mission& mission) {
    apogee::astro::Mission out;
    out.schema_version = 1;
    out.name = mission.name;
    out.description = mission.description;
    std::string previous;
    for (const auto& segment : mission.segments) {
        MissionSegment s;
        s.id = segment.id;
        s.name = segment.name;
        if (!previous.empty()) s.parents.push_back(previous);
        if (const auto* initial = std::get_if<InitialState>(&segment.payload)) {
            s.parents.clear();
            CartesianState state;
            state.epoch.tdb_seconds = initial->epochTdbSeconds;
            state.frame = reference_frame_from_string(initial->frame);
            state.center = initial->center;
            state.position_m = {initial->xMeters, initial->yMeters, initial->zMeters};
            state.velocity_mps = {initial->vxMetersPerSecond, initial->vyMetersPerSecond, initial->vzMetersPerSecond};
            state.mass_kg = initial->massKilograms;
            s.payload = InitialStateSegment{state};
        } else if (const auto* p = std::get_if<Propagate>(&segment.payload)) {
            s.payload = PropagationSegment{p->durationSeconds, p->dynamicsId};
        } else if (const auto* i = std::get_if<Impulse>(&segment.payload)) {
            s.payload = ImpulsiveManeuverSegment{{i->dvxMetersPerSecond, i->dvyMetersPerSecond, i->dvzMetersPerSecond},
                reference_frame_from_string(i->frame), i->specificImpulseSeconds};
        } else if (const auto* b = std::get_if<FiniteBurn>(&segment.payload)) {
            s.payload = FiniteBurnSegment{Newtons(b->thrustNewtons), Seconds(b->specificImpulseSeconds), Seconds(b->durationSeconds),
                Eigen::Vector3d(b->directionX, b->directionY, b->directionZ).normalized(), reference_frame_from_string(b->frame)};
        } else if (const auto* t = std::get_if<Targeter>(&segment.payload)) {
            s.payload = TargeterSegment{t->objective, t->variable, t->targetValue, t->tolerance, t->maximumIterations, t->perturbation};
        }
        out.segments.push_back(std::move(s));
        previous = segment.id;
    }
    return out;
}

MissionRunResult executeMission(const Mission& mission) {
    const auto issues = validateMission(mission);
    if (!issues.empty()) throw std::runtime_error(issues.front().message);
    auto core = toAstroMission(mission);
    core.validate();

    std::unordered_map<std::string, Propagate> propById;
    for (const auto& s : mission.segments) if (const auto* p = std::get_if<Propagate>(&s.payload)) propById[s.id] = *p;
    LowPrecisionAnalyticEphemeris ephem;

    auto runCore = [&](const apogee::astro::Mission& cm, bool stopOnTargeter) {
        apogee::astro::MissionRunOptions options;
        options.stop_on_targeter = stopOnTargeter;
        options.propagation_config = [&](const std::string& segment_id, const PropagationSegment&) {
            PropagationConfig pcfg;
            auto it = propById.find(segment_id);
            if (it == propById.end()) return pcfg;
            const auto& cfg = it->second;
            pcfg.method = cfg.integrator == "pd78" ? IntegratorMethod::PrinceDormand78 : IntegratorMethod::DormandPrince54;
            pcfg.integrator.relative_tolerance = cfg.relativeTolerance;
            pcfg.integrator.absolute_position_tolerance_m = cfg.absolutePositionToleranceMeters;
            pcfg.integrator.absolute_velocity_tolerance_mps = cfg.absoluteVelocityToleranceMetersPerSecond;
            pcfg.integrator.absolute_mass_tolerance_kg = cfg.absoluteMassToleranceKilograms;
            pcfg.integrator.initial_step_seconds = cfg.initialStepSeconds;
            pcfg.integrator.minimum_step_seconds = cfg.minimumStepSeconds;
            pcfg.integrator.maximum_step_seconds = cfg.maximumStepSeconds;
            pcfg.integrator.maximum_steps = static_cast<std::size_t>(std::max(1, cfg.maximumSteps));
            pcfg.enable_drag = cfg.dragEnabled; pcfg.enable_srp = cfg.srpEnabled;
            pcfg.spacecraft_cd = cfg.spacecraftCd; pcfg.spacecraft_cr = cfg.spacecraftCr;
            pcfg.drag_area_m2 = cfg.dragAreaM2; pcfg.srp_area_m2 = cfg.srpAreaM2;
            pcfg.atmosphere_model = cfg.atmosphereModel == "exp" ? AtmosphereModelKind::ExponentialReference : AtmosphereModelKind::USStandard1976;
            return pcfg;
        };
        for (const auto& kv : propById) {
            const auto& cfg = kv.second;
            options.method = cfg.integrator == "pd78" ? IntegratorMethod::PrinceDormand78 : IntegratorMethod::DormandPrince54;
            options.integrator = options.propagation_config(kv.first, PropagationSegment{}).integrator;
            options.enable_drag = cfg.dragEnabled; options.enable_srp = cfg.srpEnabled;
            options.spacecraft_cd = cfg.spacecraftCd; options.spacecraft_cr = cfg.spacecraftCr;
            options.drag_area_m2 = cfg.dragAreaM2; options.srp_area_m2 = cfg.srpAreaM2;
            options.atmosphere_model = cfg.atmosphereModel == "exp" ? AtmosphereModelKind::ExponentialReference : AtmosphereModelKind::USStandard1976;
            break;
        }
        // Let core build dynamics per segment using propagation_config and its ephemeris-aware factory.
        return cm.execute(options);
    };

    auto coreResult = runCore(core, true);
    MissionRunResult run;
    run.samples = std::move(coreResult.samples);
    run.events = std::move(coreResult.events);
    run.statistics = coreResult.statistics;
    run.trace = std::move(coreResult.segment_trace);
    for (const auto& [k,v] : coreResult.targeter_diagnostics) run.targeterDiagnostics += k + ":" + v + " ";
    for (const auto& h : coreResult.targeter_history) run.targeterHistory.push_back({h.segment_id, h.iteration, h.variable_value, h.residual});
    for (const auto& r : coreResult.segment_sample_ranges) run.segmentRanges.push_back({r.segment_id, r.first_sample, r.sample_count});
    return run;
}

Mission loadMissionJson(const std::filesystem::path& path) {
    auto core = load_mission(path);
    std::ifstream in(path, std::ios::binary);
    Json document = Json::parse(in, nullptr, true, true);
    Mission mission;
    mission.name = core.name;
    mission.description = core.description;
    const Json* propSettings = document.contains(propagationSettingsKey) ? &document.at(propagationSettingsKey) : nullptr;
    for (const auto& seg : core.segments) {
        Segment out{seg.id, seg.name, InitialState{}};
        if (const auto* initial = std::get_if<InitialStateSegment>(&seg.payload)) {
            const auto& s = initial->state;
            out.payload = InitialState{s.epoch.tdb_seconds, s.center, to_string(s.frame), s.position_m.x(), s.position_m.y(), s.position_m.z(),
                s.velocity_mps.x(), s.velocity_mps.y(), s.velocity_mps.z(), s.mass_kg};
        } else if (const auto* p = std::get_if<PropagationSegment>(&seg.payload)) {
            Propagate pr;
            pr.durationSeconds = p->duration_seconds;
            pr.dynamicsId = p->dynamics_id;
            if (propSettings && propSettings->contains(seg.id)) applyPropagationSettings(pr, (*propSettings).at(seg.id));
            out.payload = pr;
        } else if (const auto* imp = std::get_if<ImpulsiveManeuverSegment>(&seg.payload)) {
            out.payload = Impulse{to_string(imp->delta_v_frame), imp->delta_v_mps.x(), imp->delta_v_mps.y(), imp->delta_v_mps.z(), imp->specific_impulse_seconds};
        } else if (const auto* b = std::get_if<FiniteBurnSegment>(&seg.payload)) {
            out.payload = FiniteBurn{b->thrust.value(), b->specific_impulse.value(), b->duration.value(), to_string(b->thrust_frame),
                b->direction_body_unit.x(), b->direction_body_unit.y(), b->direction_body_unit.z()};
        } else if (const auto* t = std::get_if<TargeterSegment>(&seg.payload)) {
            out.payload = Targeter{t->objective, t->variable, t->target_value, t->tolerance, t->maximum_iterations, t->perturbation};
        }
        mission.segments.push_back(std::move(out));
    }
    // legacy extension fallback
    if (document.contains(extensionKey) && document.at(extensionKey).is_array()) {
        // core already has new types; extensions ignored when core has them
    }
    return mission;
}

void saveMissionJson(const Mission& mission, const std::filesystem::path& path) {
    auto core = toAstroMission(mission);
    auto tmp = path; tmp += ".core.tmp";
    save_mission_atomic(core, tmp);
    std::ifstream in(tmp, std::ios::binary);
    Json document = Json::parse(in);
    in.close();
    std::error_code ignored; std::filesystem::remove(tmp, ignored);
    Json settings = Json::object();
    for (const auto& seg : mission.segments)
        if (const auto* p = std::get_if<Propagate>(&seg.payload)) settings[seg.id] = propagationSettingsJson(*p);
    document[propagationSettingsKey] = settings;
    atomicWrite(document, path);
}

} // namespace apogee::ui
