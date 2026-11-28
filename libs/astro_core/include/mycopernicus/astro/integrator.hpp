// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MyCopernicus Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#pragma once

#include "mycopernicus/astro/dynamics.hpp"

#include <functional>
#include <string>
#include <vector>

namespace mycopernicus::astro {

enum class EventDirection { Any, Rising, Falling };
enum class IntegratorMethod { DormandPrince54, PrinceDormand78 };
struct PropagationEvent final {
    std::string name;
    std::function<double(const CartesianState&)> value;
    EventDirection direction{EventDirection::Any};
    bool terminal{false};
};
struct EventRecord final {
    std::string name;
    Epoch epoch{};
    CartesianState state;
    double residual{0.0};
};

struct IntegratorSettings final {
    double relative_tolerance{1e-10};
    double absolute_position_tolerance_m{1e-3};
    double absolute_velocity_tolerance_mps{1e-6};
    double absolute_mass_tolerance_kg{1e-9};
    double initial_step_seconds{1.0};
    double minimum_step_seconds{1e-8};
    double maximum_step_seconds{3600.0};
    std::size_t maximum_steps{1'000'000};
    std::size_t maximum_rejections{100};
};

struct IntegratorStatistics final {
    std::size_t accepted_steps{0};
    std::size_t rejected_steps{0};
    std::size_t derivative_evaluations{0};
};
struct PropagationResult final {
    std::vector<CartesianState> samples;
    std::vector<EventRecord> events;
    IntegratorStatistics statistics;
    IntegratorSettings settings;
    IntegratorMethod method{IntegratorMethod::DormandPrince54};
    std::vector<std::string> force_model_ids;
    bool terminated_by_event{false};
};

class IntegrationError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Dormand-Prince 5(4), 7-stage embedded pair with adaptive step control. Error
// norm is the RMS over component errors scaled by atol + rtol*max(|y_n|,|y_n+1|).
// Accepted endpoints are emitted. Event roots are bracketed on accepted steps
// and located by repeatedly reintegrating from the step start with DP5; this
// avoids linear-state interpolation, though event functions must be continuous.
[[nodiscard]] PropagationResult propagate_dopri54(
    const CartesianState& initial_state, Epoch end_epoch, const DynamicsModel& dynamics,
    const IntegratorSettings& settings = {},
    const std::vector<PropagationEvent>& events = {});

// 13-stage embedded Prince-Dormand 8(7) pair. Coefficients are adapted from
// NASA GMAT's PrinceDormand78 implementation (Apache-2.0); see THIRD_PARTY_NOTICES.md.
[[nodiscard]] PropagationResult propagate_prince_dormand78(
    const CartesianState& initial_state, Epoch end_epoch, const DynamicsModel& dynamics,
    const IntegratorSettings& settings = {},
    const std::vector<PropagationEvent>& events = {});

} // namespace mycopernicus::astro

