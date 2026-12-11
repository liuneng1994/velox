/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace facebook::velox::parquet::alp {

/// A view of the value section of a Parquet ALP page. Vector metadata is
/// validated when the vector is decoded, so skipped vectors need no decoding.
class Page {
 public:
  Page(std::span<const uint8_t> data, int32_t nonNullCount);

  size_t valueCount() const {
    return valueCount_;
  }

  size_t vectorSize() const {
    return vectorSize_;
  }

  /// Decode one vector into output and return its number of values.
  template <typename T>
  size_t decodeVector(size_t index, std::span<T> output) const;

 private:
  std::span<const uint8_t> body_;
  size_t valueCount_;
  size_t vectorSize_;
};

/// Capacity sufficient to encode count values in one page.
template <typename T>
size_t maxEncodedSize(size_t count);

struct Parameters {
  uint8_t exponent;
  uint8_t factor;

  bool operator==(const Parameters&) const = default;
};

/// Encode one column chunk, retaining candidates learned from its first
/// nonempty page across subsequent pages.
template <typename T>
class Encoder {
 public:
  /// Serialize the values (without nulls) and return the actual size.
  size_t encode(std::span<const T> values, std::span<uint8_t> output);

 private:
  std::array<Parameters, 5> candidates_{};
  size_t numCandidates_{0};
};

/// Serialize a standalone page with a fresh candidate directory.
template <typename T>
size_t encode(std::span<const T> values, std::span<uint8_t> output);

} // namespace facebook::velox::parquet::alp
