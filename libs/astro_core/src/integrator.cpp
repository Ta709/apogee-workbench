// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MyCopernicus Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#include "mycopernicus/astro/integrator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <stdexcept>

namespace mycopernicus::astro {
namespace {
using Derivative = std::function<IntegratedState(double, const IntegratedState&)>;
struct StepResult final {
    IntegratedState candidate;
    IntegratedState error;
    std::optional<IntegratedState> fsal_last;
};
using Stepper = std::function<StepResult(double, const IntegratedState&, double, const Derivative&,
                                         const std::optional<IntegratedState>&)>;

StepResult dopri_step(double t, const IntegratedState& y, double h, const Derivative& f,
                      const std::optional<IntegratedState>& cached_first) {
    const IntegratedState k1 = cached_first ? *cached_first : f(t, y);
    const IntegratedState k2 = f(t + h * (1.0 / 5.0), y + h * (1.0 / 5.0) * k1);
    const IntegratedState k3 = f(t + h * (3.0 / 10.0), y + h * ((3.0 / 40.0) * k1 + (9.0 / 40.0) * k2));
    const IntegratedState k4 = f(t + h * (4.0 / 5.0), y + h * ((44.0 / 45.0) * k1 - (56.0 / 15.0) * k2 + (32.0 / 9.0) * k3));
    const IntegratedState k5 = f(t + h * (8.0 / 9.0), y + h * ((19372.0 / 6561.0) * k1 - (25360.0 / 2187.0) * k2 + (64448.0 / 6561.0) * k3 - (212.0 / 729.0) * k4));
    const IntegratedState k6 = f(t + h, y + h * ((9017.0 / 3168.0) * k1 - (355.0 / 33.0) * k2 + (46732.0 / 5247.0) * k3 + (49.0 / 176.0) * k4 - (5103.0 / 18656.0) * k5));
    const IntegratedState high = y + h * ((35.0 / 384.0) * k1 + (500.0 / 1113.0) * k3 +
        (125.0 / 192.0) * k4 - (2187.0 / 6784.0) * k5 + (11.0 / 84.0) * k6);
    const IntegratedState k7 = f(t + h, high);
    const IntegratedState low = y + h * ((5179.0 / 57600.0) * k1 + (7571.0 / 16695.0) * k3 +
        (393.0 / 640.0) * k4 - (92097.0 / 339200.0) * k5 + (187.0 / 2100.0) * k6 + (1.0 / 40.0) * k7);
    return {high, high - low, k7};
}

// Coefficient tableau adapted from NASA GMAT's PrinceDormand78.cpp at
// https://github.com/nasa/GMAT (commit b8aec552a8f34a9212063adc3f249bd2315397a3).
// Original GMAT file attributes the table to Prince & Dormand (1981) and notes
// GSFC supplied the coefficients. Adaptation is limited to the tableau and the
// surrounding SI/Eigen stepping interface; see THIRD_PARTY_NOTICES.md.
StepResult prince_dormand78_step(double t, const IntegratedState& y, double h, const Derivative& f,
                                 const std::optional<IntegratedState>&) {
    constexpr std::array<double, 13> c{
        0.0, 1.0 / 18.0, 1.0 / 12.0, 1.0 / 8.0, 5.0 / 16.0, 3.0 / 8.0,
        59.0 / 400.0, 93.0 / 200.0, 5490023248.0 / 9719169821.0, 13.0 / 20.0,
        1201146811.0 / 1299019798.0, 1.0, 1.0};
    constexpr std::array<std::array<double, 13>, 13> a{{
        {{0.0}},
        {{1.0 / 18.0}},
        {{1.0 / 48.0, 1.0 / 16.0}},
        {{1.0 / 32.0, 0.0, 3.0 / 32.0}},
        {{5.0 / 16.0, 0.0, -75.0 / 64.0, 75.0 / 64.0}},
        {{3.0 / 80.0, 0.0, 0.0, 3.0 / 16.0, 3.0 / 20.0}},
        {{29443841.0 / 614563906.0, 0.0, 0.0, 77736538.0 / 692538347.0,
          -28693883.0 / 1125000000.0, 23124283.0 / 1800000000.0}},
        {{16016141.0 / 946692911.0, 0.0, 0.0, 61564180.0 / 158732637.0,
          22789713.0 / 633445777.0, 545815736.0 / 2771057229.0,
          -180193667.0 / 1043307555.0}},
        {{39632708.0 / 573591083.0, 0.0, 0.0, -433636366.0 / 683701615.0,
          -421739975.0 / 2616292301.0, 100302831.0 / 723423059.0,
          790204164.0 / 839813087.0, 800635310.0 / 3783071287.0}},
        {{246121993.0 / 1340847787.0, 0.0, 0.0, -37695042795.0 / 15268766246.0,
          -309121744.0 / 1061227803.0, -12992083.0 / 490766935.0,
          6005943493.0 / 2108947869.0, 393006217.0 / 1396673457.0,
          123872331.0 / 1001029789.0}},
        {{-1028468189.0 / 846180014.0, 0.0, 0.0, 8478235783.0 / 508512852.0,
          1311729495.0 / 1432422823.0, -10304129995.0 / 1701304382.0,
          -48777925059.0 / 3047939560.0, 15336726248.0 / 1032824649.0,
          -45442868181.0 / 3398467696.0, 3065993473.0 / 597172653.0}},
        {{185892177.0 / 718116043.0, 0.0, 0.0, -3185094517.0 / 667107341.0,
          -477755414.0 / 1098053517.0, -703635378.0 / 230739211.0,
          5731566787.0 / 1027545527.0, 5232866602.0 / 850066563.0,
          -4093664535.0 / 808688257.0, 3962137247.0 / 1805957418.0,
          65686358.0 / 487910083.0}},
        {{403863854.0 / 491063109.0, 0.0, 0.0, -5068492393.0 / 434740067.0,
          -411421997.0 / 543043805.0, 652783627.0 / 914296604.0,
          11173962825.0 / 925320556.0, -13158990841.0 / 6184727034.0,
          3936647629.0 / 1978049680.0, -160528059.0 / 685178525.0,
          248638103.0 / 1413531060.0, 0.0}}
    }};
    constexpr std::array<double, 13> high_weights{
        14005451.0 / 335480064.0, 0.0, 0.0, 0.0, 0.0,
        -59238493.0 / 1068277825.0, 181606767.0 / 758867731.0,
        561292985.0 / 797845732.0, -1041891430.0 / 1371343529.0,
        760417239.0 / 1151165299.0, 118820643.0 / 751138087.0,
        -528747749.0 / 2220607170.0, 0.25};
    constexpr std::array<double, 13> low_weights{
        13451932.0 / 455176623.0, 0.0, 0.0, 0.0, 0.0,
        -808719846.0 / 976000145.0, 1757004468.0 / 5645159321.0,
        656045339.0 / 265891186.0, -3867574721.0 / 1518517206.0,
        465885868.0 / 322736535.0, 53011238.0 / 667516719.0,
        2.0 / 45.0, 0.0};

    std::array<IntegratedState, 13> k;
    for (std::size_t stage = 0; stage < k.size(); ++stage) {
        IntegratedState stage_state = y;
        for (std::size_t previous = 0; previous < stage; ++previous)
            stage_state += h * a[stage][previous] * k[previous];
        k[stage] = f(t + c[stage] * h, stage_state);
    }

    IntegratedState high = y;
    IntegratedState low = y;
    for (std::size_t stage = 0; stage < k.size(); ++stage) {
        high += h * high_weights[stage] * k[stage];
        low += h * low_weights[stage] * k[stage];
    }
    return {high, high - low, std::nullopt};
}

double scaled_error(const IntegratedState& error, const IntegratedState& old_state,
                    const IntegratedState& new_state, const IntegratorSettings& settings) {
    double sum = 0.0;
    for (Eigen::Index i = 0; i < error.size(); ++i) {
        double atol = settings.absolute_mass_tolerance_kg;
        if (i < 3) atol = settings.absolute_position_tolerance_m;
        else if (i < 6) atol = settings.absolute_velocity_tolerance_mps;
        const double scale = atol + settings.relative_tolerance * std::max(std::abs(old_state[i]), std::abs(new_state[i]));
        const double normalized = error[i] / scale;
        sum += normalized * normalized;
    }
    return std::sqrt(sum / static_cast<double>(error.size()));
}

bool crosses(double a, double b, EventDirection direction) {
    if (!std::isfinite(a) || !std::isfinite(b)) throw IntegrationError("event function returned a non-finite value");
    if (a == 0.0) return false;
    switch (direction) {
    case EventDirection::Rising: return a < 0.0 && b >= 0.0;
    case EventDirection::Falling: return a > 0.0 && b <= 0.0;
    case EventDirection::Any: return (a < 0.0 && b >= 0.0) || (a > 0.0 && b <= 0.0);
    }
    return false;
}

PropagationResult propagate_adaptive(const CartesianState& initial_state, Epoch end_epoch,
                                     const DynamicsModel& dynamics, const IntegratorSettings& settings,
                                     const std::vector<PropagationEvent>& events, IntegratorMethod method,
                                     const Stepper& stepper, double accepted_error_power,
                                     double rejected_error_power) {
    initial_state.validate();
    if (!std::isfinite(end_epoch.tdb_seconds)) throw IntegrationError("end epoch must be finite TDB seconds");
    if (!(std::isfinite(settings.relative_tolerance) && settings.relative_tolerance > 0.0) ||
        !(std::isfinite(settings.absolute_position_tolerance_m) && settings.absolute_position_tolerance_m > 0.0) ||
        !(std::isfinite(settings.absolute_velocity_tolerance_mps) && settings.absolute_velocity_tolerance_mps > 0.0) ||
        !(std::isfinite(settings.absolute_mass_tolerance_kg) && settings.absolute_mass_tolerance_kg > 0.0) ||
        !(std::isfinite(settings.minimum_step_seconds) && settings.minimum_step_seconds > 0.0) ||
        !(std::isfinite(settings.maximum_step_seconds) && settings.maximum_step_seconds >= settings.minimum_step_seconds) ||
        !(std::isfinite(settings.initial_step_seconds) && settings.initial_step_seconds > 0.0) ||
        settings.maximum_steps == 0 || settings.maximum_rejections == 0)
        throw IntegrationError("invalid adaptive integrator settings (finite positive tolerances/step bounds required)");
    for (const auto& event : events) if (event.name.empty() || !event.value)
        throw IntegrationError("every propagation event requires a name and value function");

    PropagationResult result;
    result.settings = settings;
    result.method = method;
    for (const auto& force : dynamics.force_models()) result.force_model_ids.push_back(force->id());
    result.samples.push_back(initial_state);
    double t = initial_state.epoch.tdb_seconds;
    const double end = end_epoch.tdb_seconds;
    const double direction = end >= t ? 1.0 : -1.0;
    if (end == t) return result;
    double h = direction * std::clamp(settings.initial_step_seconds,
                                      settings.minimum_step_seconds, settings.maximum_step_seconds);
    IntegratedState y = pack_state(initial_state);
    std::vector<double> event_values;
    event_values.reserve(events.size());
    for (const auto& event : events) {
        const double value = event.value(initial_state);
        if (!std::isfinite(value)) throw IntegrationError("event function '" + event.name + "' returned a non-finite initial value");
        event_values.push_back(value);
    }
    std::optional<IntegratedState> fsal_first;
    std::size_t consecutive_rejections = 0;
    std::size_t attempts = 0;

    const auto derivative = [&](double elapsed, const IntegratedState& value) {
        ++result.statistics.derivative_evaluations;
        return dynamics.derivative(Epoch{initial_state.epoch.tdb_seconds + elapsed}, value,
                                   initial_state.frame, initial_state.center);
    };

    while (direction * (end - t) > 0.0) {
        if (++attempts > settings.maximum_steps) throw IntegrationError("maximum integration step count exceeded");
        const double remaining = end - t;
        if (direction * h > direction * remaining) h = remaining;
        if (std::abs(h) < settings.minimum_step_seconds && std::abs(remaining) > settings.minimum_step_seconds)
            throw IntegrationError("adaptive step underflow below configured minimum step");
        const StepResult step = stepper(t, y, h, derivative, fsal_first);
        const double error = scaled_error(step.error, y, step.candidate, settings);
        if (!std::isfinite(error)) throw IntegrationError("non-finite embedded error estimate");
        if (error <= 1.0) {
            ++result.statistics.accepted_steps;
            consecutive_rejections = 0;
            const double next_t = t + h;
            const double absolute_event_tolerance = std::max(1e-9, 8.0 * std::numeric_limits<double>::epsilon() * std::abs(next_t));
            bool terminal = false;
            IntegratedState terminal_state = step.candidate;
            double terminal_t = next_t;
            const CartesianState start_state = unpack_state(y, Epoch{initial_state.epoch.tdb_seconds + t},
                                                            initial_state.frame, initial_state.center);
            const CartesianState end_state = unpack_state(step.candidate,
                Epoch{initial_state.epoch.tdb_seconds + next_t}, initial_state.frame, initial_state.center);
            for (std::size_t index = 0; index < events.size(); ++index) {
                const auto& event = events[index];
                const double start_value = event_values[index];
                const double end_value = event.value(end_state);
                if (crosses(start_value, end_value, event.direction)) {
                    double low = 0.0, high = 1.0;
                    double low_value = start_value;
                    for (int iteration = 0; iteration < 80 && std::abs(h) * (high - low) > absolute_event_tolerance; ++iteration) {
                        const double mid = 0.5 * (low + high);
                        const StepResult mid_step = stepper(t, y, h * mid, derivative, std::nullopt);
                        const CartesianState mid_state = unpack_state(mid_step.candidate,
                            Epoch{initial_state.epoch.tdb_seconds + t + h * mid}, initial_state.frame, initial_state.center);
                        const double mid_value = event.value(mid_state);
                        const bool left_crosses = event.direction == EventDirection::Rising
                            ? low_value < 0.0 && mid_value >= 0.0
                            : event.direction == EventDirection::Falling
                                ? low_value > 0.0 && mid_value <= 0.0
                                : (low_value < 0.0 && mid_value >= 0.0) || (low_value > 0.0 && mid_value <= 0.0);
                        if (left_crosses) high = mid;
                        else { low = mid; low_value = mid_value; }
                    }
                    const double root_fraction = 0.5 * (low + high);
                    const double root_t = t + h * root_fraction;
                    const StepResult root_step = stepper(t, y, h * root_fraction, derivative, std::nullopt);
                    const CartesianState root_state = unpack_state(root_step.candidate,
                        Epoch{initial_state.epoch.tdb_seconds + root_t}, initial_state.frame, initial_state.center);
                    const double residual = event.value(root_state);
                    result.events.push_back({event.name, root_state.epoch, root_state, residual});
                    if (event.terminal && (!terminal || direction * (root_t - terminal_t) < 0.0)) {
                        terminal = true;
                        terminal_t = root_t;
                        terminal_state = root_step.candidate;
                    }
                }
                event_values[index] = end_value;
            }
            (void)start_state;
            if (terminal) {
                result.terminated_by_event = true;
                result.samples.push_back(unpack_state(terminal_state,
                    Epoch{initial_state.epoch.tdb_seconds + terminal_t}, initial_state.frame, initial_state.center));
                break;
            }
            t = next_t;
            y = step.candidate;
            result.samples.push_back(unpack_state(y, Epoch{initial_state.epoch.tdb_seconds + t},
                                                  initial_state.frame, initial_state.center));
            fsal_first = step.fsal_last;
            const double factor = error == 0.0 ? 5.0 : std::clamp(0.9 * std::pow(error, -accepted_error_power), 0.2, 5.0);
            h = direction * std::clamp(std::abs(h) * factor, settings.minimum_step_seconds,
                                       settings.maximum_step_seconds);
        } else {
            ++result.statistics.rejected_steps;
            ++consecutive_rejections;
            fsal_first.reset();
            if (consecutive_rejections > settings.maximum_rejections)
                throw IntegrationError("maximum consecutive rejected steps exceeded");
            const double factor = std::clamp(0.9 * std::pow(error, -rejected_error_power), 0.1, 0.5);
            h *= factor;
        }
    }
    return result;
}
} // namespace

PropagationResult propagate_dopri54(const CartesianState& initial_state, Epoch end_epoch,
                                    const DynamicsModel& dynamics, const IntegratorSettings& settings,
                                    const std::vector<PropagationEvent>& events) {
    const Stepper stepper = [](double t, const IntegratedState& y, double h, const Derivative& derivative,
                               const std::optional<IntegratedState>& cached) {
        return dopri_step(t, y, h, derivative, cached);
    };
    return propagate_adaptive(initial_state, end_epoch, dynamics, settings, events,
                              IntegratorMethod::DormandPrince54, stepper, 0.2, 0.2);
}

PropagationResult propagate_prince_dormand78(const CartesianState& initial_state, Epoch end_epoch,
                                             const DynamicsModel& dynamics, const IntegratorSettings& settings,
                                             const std::vector<PropagationEvent>& events) {
    const Stepper stepper = [](double t, const IntegratedState& y, double h, const Derivative& derivative,
                               const std::optional<IntegratedState>& cached) {
        return prince_dormand78_step(t, y, h, derivative, cached);
    };
    // GMAT's PD7/8 controller uses 1/8 after acceptance and 1/7 on rejection.
    return propagate_adaptive(initial_state, end_epoch, dynamics, settings, events,
                              IntegratorMethod::PrinceDormand78, stepper, 1.0 / 8.0, 1.0 / 7.0);
}

} // namespace mycopernicus::astro

