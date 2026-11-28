// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Apogee Workbench Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#include <apogee/solvers/porkchop.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <limits>
#include <thread>

namespace apogee::solvers {
namespace {

struct CachedEndpoint {
    bool success{false};
    apogee::astro::CartesianState state{};
    std::string diagnostic;
};

CachedEndpoint evaluate_endpoint(
    const BodyEndpoint& endpoint,
    const apogee::astro::Epoch& epoch) {
    try {
        BodyStateEvaluation evaluated = endpoint.state_at(epoch);
        if (!evaluated.state.has_value()) {
            return {false, {}, evaluated.diagnostic.empty() ? "Endpoint provider returned no state." : evaluated.diagnostic};
        }
        const auto& state = *evaluated.state;
        if (!std::isfinite(state.epoch.tdb_seconds) ||
            !state.position_m.allFinite() || !state.velocity_mps.allFinite() ||
            !std::isfinite(state.mass_kg) || state.mass_kg <= 0.0) {
            return {false, {}, "Endpoint provider returned a non-finite state or non-positive mass."};
        }
        if (std::abs(state.epoch.tdb_seconds - epoch.tdb_seconds) > 1.0e-6) {
            return {false, {}, "Endpoint provider returned a state at the wrong TDB epoch."};
        }
        return {true, state, {}};
    } catch (const std::exception& error) {
        return {false, {}, std::string("Endpoint provider threw: ") + error.what()};
    } catch (...) {
        return {false, {}, "Endpoint provider threw an unknown exception."};
    }
}

} // namespace

PorkchopResult evaluate_porkchop(const PorkchopRequest& request, std::stop_token stop_token) {
    PorkchopResult result;
    result.departure_count = request.departure_epochs.size();
    result.arrival_count = request.arrival_epochs.size();
    if (!request.departure_body.state_at || !request.arrival_body.state_at) {
        result.diagnostic = "Both departure and arrival body state providers are required.";
        return result;
    }
    if (!std::isfinite(request.central_body_mu_m3_s2) || request.central_body_mu_m3_s2 <= 0.0) {
        result.diagnostic = "Central-body gravitational parameter must be positive and finite.";
        return result;
    }
    if (request.departure_epochs.empty() || request.arrival_epochs.empty()) {
        result.diagnostic = "Departure and arrival epoch grids must both be nonempty.";
        return result;
    }
    if (request.departure_epochs.size() > std::numeric_limits<std::size_t>::max() / request.arrival_epochs.size()) {
        result.diagnostic = "Porkchop grid dimensions overflow addressable storage.";
        return result;
    }
    const std::size_t cell_count = request.departure_epochs.size() * request.arrival_epochs.size();
    result.cells.resize(cell_count);
    for (std::size_t departure_index = 0; departure_index < request.departure_epochs.size(); ++departure_index) {
        for (std::size_t arrival_index = 0; arrival_index < request.arrival_epochs.size(); ++arrival_index) {
            const std::size_t index = departure_index * request.arrival_epochs.size() + arrival_index;
            result.cells[index].departure_index = departure_index;
            result.cells[index].arrival_index = arrival_index;
            result.cells[index].diagnostic = "not evaluated";
        }
    }
    if (stop_token.stop_requested()) {
        result.cancelled = true;
        result.diagnostic = "Porkchop evaluation cancelled before endpoint evaluation.";
        return result;
    }

    std::vector<CachedEndpoint> departures(request.departure_epochs.size());
    std::vector<CachedEndpoint> arrivals(request.arrival_epochs.size());
    for (std::size_t i = 0; i < departures.size(); ++i) {
        if (stop_token.stop_requested()) {
            result.cancelled = true;
            result.diagnostic = "Porkchop evaluation cancelled while evaluating departure ephemerides.";
            return result;
        }
        departures[i] = evaluate_endpoint(request.departure_body, request.departure_epochs[i]);
    }
    for (std::size_t i = 0; i < arrivals.size(); ++i) {
        if (stop_token.stop_requested()) {
            result.cancelled = true;
            result.diagnostic = "Porkchop evaluation cancelled while evaluating arrival ephemerides.";
            return result;
        }
        arrivals[i] = evaluate_endpoint(request.arrival_body, request.arrival_epochs[i]);
    }

    std::atomic<std::size_t> next_cell{0};
    std::atomic<std::size_t> completed{0};
    const std::size_t configured_workers = request.max_workers == 0
                                               ? std::max(1U, std::thread::hardware_concurrency())
                                               : request.max_workers;
    const std::size_t worker_count = std::max<std::size_t>(1, std::min(configured_workers, cell_count));
    auto worker = [&]() {
        while (!stop_token.stop_requested()) {
            const std::size_t index = next_cell.fetch_add(1, std::memory_order_relaxed);
            if (index >= cell_count) {
                return;
            }
            PorkchopCell& cell = result.cells[index];
            const std::size_t departure_index = cell.departure_index;
            const std::size_t arrival_index = cell.arrival_index;
            const CachedEndpoint& departure = departures[departure_index];
            const CachedEndpoint& arrival = arrivals[arrival_index];
            if (!departure.success || !arrival.success) {
                cell.diagnostic = !departure.success
                                      ? "Departure endpoint '" + request.departure_body.name + "': " + departure.diagnostic
                                      : "Arrival endpoint '" + request.arrival_body.name + "': " + arrival.diagnostic;
                completed.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            if (departure.state.frame != arrival.state.frame) {
                cell.diagnostic = "Endpoint states use different reference frames.";
                completed.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            if (departure.state.center != arrival.state.center) {
                cell.diagnostic = "Endpoint states must be expressed relative to the same central-body center.";
                completed.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            const double flight_time = request.arrival_epochs[arrival_index].tdb_seconds -
                                       request.departure_epochs[departure_index].tdb_seconds;
            cell.time_of_flight_s = flight_time;
            if (!std::isfinite(flight_time) || flight_time <= 1.0) {
                cell.diagnostic = "Arrival epoch must be later than departure epoch.";
                completed.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            // guard degenerate transfer geometry
            const double r1n = departure.state.position_m.norm();
            const double r2n = arrival.state.position_m.norm();
            if (!(r1n > 0.0) || !(r2n > 0.0)) { cell.diagnostic="Degenerate endpoint radius."; completed.fetch_add(1,std::memory_order_relaxed); continue; }
            double cosTA = departure.state.position_m.dot(arrival.state.position_m) / (r1n*r2n);
            cosTA = std::clamp(cosTA, -1.0, 1.0);
            const double ta = std::acos(cosTA);
            if (!std::isfinite(ta) || ta < 1.0e-5 || std::abs(ta - M_PI) < 1.0e-5) {
                cell.diagnostic = "Degenerate transfer angle (near 0 or 180 deg).";
                completed.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            LambertResult transfer;
            try {
                transfer = solve_lambert_izzo(
                    departure.state.position_m, arrival.state.position_m, flight_time,
                    request.central_body_mu_m3_s2, request.lambert);
            } catch (const std::exception& error) {
                cell.diagnostic = std::string("Lambert solve threw: ") + error.what();
                completed.fetch_add(1, std::memory_order_relaxed);
                continue;
            } catch (...) {
                cell.diagnostic = "Lambert solve threw an unknown exception.";
                completed.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            if (!transfer.success) {
                cell.diagnostic = "Lambert solve failed: " + transfer.diagnostic;
                completed.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            const Eigen::Vector3d departure_excess =
                transfer.solution.departure_velocity_mps - departure.state.velocity_mps;
            const Eigen::Vector3d arrival_excess =
                arrival.state.velocity_mps - transfer.solution.arrival_velocity_mps;
            cell.departure_delta_v_mps = departure_excess.norm();
            cell.arrival_delta_v_mps = arrival_excess.norm();
            cell.total_delta_v_mps = cell.departure_delta_v_mps + cell.arrival_delta_v_mps;
            cell.departure_c3_m2_s2 = departure_excess.squaredNorm();
            cell.transfer = transfer.solution;
            if (!std::isfinite(cell.total_delta_v_mps) || !std::isfinite(cell.departure_c3_m2_s2) ||
                !std::isfinite(cell.departure_delta_v_mps) || !std::isfinite(cell.arrival_delta_v_mps)) {
                cell.diagnostic = "Computed porkchop metrics are non-finite.";
                cell.success=false;
                completed.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            cell.success = true;
            cell.diagnostic = "Converged.";
            completed.fetch_add(1, std::memory_order_relaxed);
        }
    };

    std::vector<std::jthread> workers;
    workers.reserve(worker_count);
    for (std::size_t i = 0; i < worker_count; ++i) {
        workers.emplace_back(worker);
    }
    for (auto& worker_thread : workers) {
        worker_thread.join();
    }
    workers.clear();
    result.completed_cells = completed.load(std::memory_order_relaxed);
    result.cancelled = stop_token.stop_requested();
    result.diagnostic = result.cancelled ? "Porkchop evaluation cancelled; completed cells are retained."
                                         : "Porkchop grid evaluation completed.";
    return result;
}

} // namespace apogee::solvers

