// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MyCopernicus Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#pragma once

#include "mycopernicus/astro/state.hpp"

#include <stdexcept>
#include <string>
#include <vector>

namespace mycopernicus::astro {

class EphemerisError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct EphemerisState final {
    std::string body;
    CartesianState state;
    std::string provider_id;
    std::string fidelity;
};

class EphemerisProvider {
public:
    virtual ~EphemerisProvider() = default;
    [[nodiscard]] virtual EphemerisState state(const std::string& body,
                                                const std::string& center,
                                                Epoch epoch) const = 0;
    [[nodiscard]] virtual std::string id() const = 0;
    [[nodiscard]] virtual std::string fidelity_statement() const = 0;
};

// Low-precision JPL approximate elements for Earth-Moon barycenter and planets.
// and Moon relative to Sun, and Moon relative to Earth. Valid only within
// +/- 100 Julian years of J2000; no perturbations, eccentricity, light-time,
// libration, precession/nutation, or planetary barycentre corrections.
class LowPrecisionAnalyticEphemeris final : public EphemerisProvider {
public:
    [[nodiscard]] EphemerisState state(const std::string& body,
                                        const std::string& center,
                                        Epoch epoch) const override;
    [[nodiscard]] std::string id() const override;
    [[nodiscard]] std::string fidelity_statement() const override;
};

} // namespace mycopernicus::astro

