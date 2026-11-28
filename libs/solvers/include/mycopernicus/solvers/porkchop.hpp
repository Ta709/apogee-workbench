// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MyCopernicus Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#pragma once

#include <mycopernicus/astro/state.hpp>
#include <mycopernicus/solvers/lambert.hpp>

#include <stop_token>
#include <string>
#include <vector>
#include <functional>
#include <optional>
#include <cstddef>

namespace mycopernicus::solvers {

struct BodyStateEvaluation {
    std::optional<mycopernicus::astro::CartesianState> state;
    std::string diagnostic;
};

// A real endpoint source: the callback must return this body's state relative
// to the same central body, in a consistent inertial frame, at the requested
// TDB epoch. The provider/data fidelity remains the caller's responsibility.
struct BodyEndpoint {
    std::string name;
    std::function<BodyStateEvaluation(const mycopernicus::astro::Epoch&)> state_at;
};

struct PorkchopRequest {
    BodyEndpoint departure_body;
    BodyEndpoint arrival_body;
    std::vector<mycopernicus::astro::Epoch> departure_epochs;
    std::vector<mycopernicus::astro::Epoch> arrival_epochs;
    double central_body_mu_m3_s2{0.0};
    LambertOptions lambert{};
    std::size_t max_workers{0}; // zero selects a bounded hardware-concurrency count
};

struct PorkchopCell {
    std::size_t departure_index{0};
    std::size_t arrival_index{0};
    bool success{false};
    double time_of_flight_s{0.0};
    double departure_delta_v_mps{0.0};
    double arrival_delta_v_mps{0.0};
    double total_delta_v_mps{0.0};
    double departure_c3_m2_s2{0.0};
    LambertSolution transfer{};
    std::string diagnostic;
};

struct PorkchopResult {
    bool cancelled{false};
    std::size_t completed_cells{0};
    std::size_t departure_count{0};
    std::size_t arrival_count{0};
    // Row-major with index departure_index * arrival_count + arrival_index.
    // Unstarted cells remain unsuccessful with diagnostic "not evaluated".
    std::vector<PorkchopCell> cells;
    std::string diagnostic;
};

// Independent grid cells are assigned through an atomic work index. The number
// of workers is bounded by max_workers (or hardware concurrency when zero),
// cell positions are deterministic, and cancellation is cooperative between
// cells. Endpoint providers are evaluated once per grid epoch before workers
// start, so they need not be thread-safe.
[[nodiscard]] PorkchopResult evaluate_porkchop(
    const PorkchopRequest& request,
    std::stop_token stop_token = {});

} // namespace mycopernicus::solvers

