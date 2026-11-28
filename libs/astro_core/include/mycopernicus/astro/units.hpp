// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 MyCopernicus Contributors
// Licensed under the Apache License, Version 2.0.
// See LICENSE in the repository root for full license text.
#pragma once

#include <cmath>
#include <stdexcept>
#include <string_view>

namespace mycopernicus::astro {

// Lightweight SI quantities. Construction from a raw value is explicit; only
// quantities with the same dimension can be added or compared.
template <typename Tag>
class Quantity final {
public:
    constexpr explicit Quantity(double value) : value_(value) {
        if (!std::isfinite(value)) {
            throw std::invalid_argument("SI quantity must be finite");
        }
    }

    [[nodiscard]] constexpr double value() const noexcept { return value_; }
    Quantity& operator+=(Quantity rhs) { value_ = Quantity(value_ + rhs.value_).value_; return *this; }
    Quantity& operator-=(Quantity rhs) { value_ = Quantity(value_ - rhs.value_).value_; return *this; }
    friend Quantity operator+(Quantity lhs, Quantity rhs) { return Quantity(lhs.value_ + rhs.value_); }
    friend Quantity operator-(Quantity lhs, Quantity rhs) { return Quantity(lhs.value_ - rhs.value_); }
    friend Quantity operator*(Quantity lhs, double scalar) { return Quantity(lhs.value_ * scalar); }
    friend Quantity operator*(double scalar, Quantity rhs) { return rhs * scalar; }
    friend Quantity operator/(Quantity lhs, double scalar) { return Quantity(lhs.value_ / scalar); }
    friend constexpr bool operator==(Quantity, Quantity) noexcept = default;
    friend constexpr auto operator<=>(Quantity, Quantity) noexcept = default;

private:
    double value_;
};

struct MetersTag {};
struct KilogramsTag {};
struct SecondsTag {};
struct RadiansTag {};
struct NewtonsTag {};
struct MetersPerSecondTag {};
struct MetersPerSecondSquaredTag {};
struct GravitationalParameterTag {};

using Meters = Quantity<MetersTag>;
using Kilograms = Quantity<KilogramsTag>;
using Seconds = Quantity<SecondsTag>;
using Radians = Quantity<RadiansTag>;
using Newtons = Quantity<NewtonsTag>;
using MetersPerSecond = Quantity<MetersPerSecondTag>;
using MetersPerSecondSquared = Quantity<MetersPerSecondSquaredTag>;
using GravitationalParameter = Quantity<GravitationalParameterTag>;

inline constexpr double pi = 3.141592653589793238462643383279502884;

} // namespace mycopernicus::astro

