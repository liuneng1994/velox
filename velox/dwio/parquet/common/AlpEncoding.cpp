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

#include "velox/dwio/parquet/common/AlpEncoding.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::parquet::alp {
namespace {

constexpr uint8_t kAlpCompressionMode = 0;
constexpr uint8_t kForBitPacking = 0;
constexpr size_t kPageHeaderSize = 7;
constexpr size_t kLogVectorSize = 10;
constexpr size_t kVectorSize = 1 << kLogVectorSize;
constexpr size_t kSampleSize = 32;

template <typename T>
using UInt = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;

template <typename T>
using Int = std::make_signed_t<UInt<T>>;

template <typename T>
constexpr int kMaxExponent = sizeof(T) == 4 ? 10 : 18;

template <typename T>
constexpr size_t kVectorHeaderSize = 5 + sizeof(T);

template <typename T>
constexpr size_t kExceptionSize = sizeof(uint16_t) + sizeof(T);

template <typename T>
struct PowersOfTen;

template <>
struct PowersOfTen<float> {
  static constexpr float positive[] =
      {1e0f, 1e1f, 1e2f, 1e3f, 1e4f, 1e5f, 1e6f, 1e7f, 1e8f, 1e9f, 1e10f};
  static constexpr float negative[] = {
      1e0f,
      1e-1f,
      1e-2f,
      1e-3f,
      1e-4f,
      1e-5f,
      1e-6f,
      1e-7f,
      1e-8f,
      1e-9f,
      1e-10f};
};

template <>
struct PowersOfTen<double> {
  static constexpr double positive[] = {
      1e0,
      1e1,
      1e2,
      1e3,
      1e4,
      1e5,
      1e6,
      1e7,
      1e8,
      1e9,
      1e10,
      1e11,
      1e12,
      1e13,
      1e14,
      1e15,
      1e16,
      1e17,
      1e18};
  static constexpr double negative[] = {
      1e0,
      1e-1,
      1e-2,
      1e-3,
      1e-4,
      1e-5,
      1e-6,
      1e-7,
      1e-8,
      1e-9,
      1e-10,
      1e-11,
      1e-12,
      1e-13,
      1e-14,
      1e-15,
      1e-16,
      1e-17,
      1e-18};
};

template <typename U>
U readLittle(const uint8_t* data, size_t size = sizeof(U)) {
  std::array<uint8_t, sizeof(U)> bytes{};
  std::memcpy(bytes.data(), data, size);
  if constexpr (std::endian::native == std::endian::big) {
    std::reverse(bytes.begin(), bytes.end());
  }
  return std::bit_cast<U>(bytes);
}

template <typename U>
void writeLittle(uint8_t* data, U value) {
  auto bytes = std::bit_cast<std::array<uint8_t, sizeof(U)>>(value);
  if constexpr (std::endian::native == std::endian::big) {
    std::reverse(bytes.begin(), bytes.end());
  }
  std::memcpy(data, bytes.data(), bytes.size());
}

size_t divideRoundUp(size_t count, size_t divisor) {
  return count / divisor + (count % divisor != 0);
}

struct Parameters {
  uint8_t exponent;
  uint8_t factor;
};

template <typename T>
struct Scale {
  explicit Scale(Parameters parameters)
      : encodeExponent(PowersOfTen<T>::positive[parameters.exponent]),
        encodeFactor(PowersOfTen<T>::negative[parameters.factor]),
        decodeFactor(PowersOfTen<T>::positive[parameters.factor]),
        decodeExponent(PowersOfTen<T>::negative[parameters.exponent]) {}

  T decode(Int<T> value) const {
    // Each multiplication must round to FLOAT or DOUBLE per parquet-format
    // 2.14.0. This translation unit is built with fast math disabled.
    const T scaled = static_cast<T>(value) * decodeFactor;
    return scaled * decodeExponent;
  }

  bool tryEncode(T value, Int<T>& encoded) const {
    if (!std::isfinite(value)) {
      return false;
    }
    const T scaled = value * encodeExponent;
    const T rounded = std::nearbyint(scaled * encodeFactor);
    // The upper bound is exclusive because converting INT_MAX to T may round
    // up to a value beyond the range of Int<T>.
    constexpr T kLimit = sizeof(T) == 4 ? T{0x1p31} : T{0x1p63};
    if (!(rounded >= -kLimit && rounded < kLimit)) {
      return false;
    }
    encoded = static_cast<Int<T>>(rounded);
    return std::bit_cast<UInt<T>>(decode(encoded)) ==
        std::bit_cast<UInt<T>>(value);
  }

  T encodeExponent;
  T encodeFactor;
  T decodeFactor;
  T decodeExponent;
};

template <typename T>
struct VectorEncoding {
  uint8_t bitWidth{0};
  uint16_t exceptions{0};
  UInt<T> frame{0};

  size_t dataSize(size_t count) const {
    return divideRoundUp(count * bitWidth, 8) + exceptions * kExceptionSize<T>;
  }
};

template <typename T>
VectorEncoding<T> evaluate(std::span<const T> values, const Scale<T>& scale) {
  Int<T> min = std::numeric_limits<Int<T>>::max();
  Int<T> max = std::numeric_limits<Int<T>>::min();
  VectorEncoding<T> result;
  for (T value : values) {
    Int<T> encoded;
    if (scale.tryEncode(value, encoded)) {
      min = std::min(min, encoded);
      max = std::max(max, encoded);
    } else {
      ++result.exceptions;
    }
  }
  if (min <= max) {
    result.frame = static_cast<UInt<T>>(min);
    result.bitWidth = std::bit_width(static_cast<UInt<T>>(max) - result.frame);
  }
  return result;
}

template <typename T>
size_t
scoreSample(std::span<const T> sample, const Scale<T>& scale, size_t bestSize) {
  constexpr size_t kScoreBatchSize = 4;
  Int<T> min = std::numeric_limits<Int<T>>::max();
  Int<T> max = std::numeric_limits<Int<T>>::min();
  VectorEncoding<T> score;
  size_t size = 0;
  for (size_t start = 0; start < sample.size(); start += kScoreBatchSize) {
    const auto end = std::min(start + kScoreBatchSize, sample.size());
    for (size_t i = start; i < end; ++i) {
      Int<T> encoded;
      if (scale.tryEncode(sample[i], encoded)) {
        min = std::min(min, encoded);
        max = std::max(max, encoded);
      } else {
        ++score.exceptions;
      }
    }
    if (min <= max) {
      score.bitWidth =
          std::bit_width(static_cast<UInt<T>>(max) - static_cast<UInt<T>>(min));
    }
    size = score.dataSize(sample.size());
    // More samples can only widen the range or add exceptions. An equal
    // score keeps the earlier candidate.
    if (size >= bestSize) {
      break;
    }
  }
  return size;
}

template <typename T>
Parameters chooseParameters(std::span<const T> values) {
  std::array<T, kSampleSize> sample;
  const auto count = std::min(values.size(), sample.size());
  for (size_t i = 0; i < count; ++i) {
    sample[i] = values[i * values.size() / count];
  }
  const auto sampled = std::span<const T>(sample.data(), count);
  Parameters best{};
  auto bestSize = evaluate(sampled, Scale<T>(best)).dataSize(count);
  for (uint8_t e = 1; e <= kMaxExponent<T> && bestSize != 0; ++e) {
    for (uint8_t f = 0; f <= e && bestSize != 0; ++f) {
      const Parameters candidate{e, f};
      const auto size = scoreSample(sampled, Scale<T>(candidate), bestSize);
      if (size < bestSize) {
        best = candidate;
        bestSize = size;
      }
    }
  }
  return best;
}

template <typename U>
void pack(U delta, size_t bitOffset, int width, uint8_t* data) {
  const auto shift = bitOffset % 8;
  auto* byte = data + bitOffset / 8;
  *byte |= static_cast<uint8_t>(delta << shift);
  int consumed = 8 - shift;
  for (int bits = width - consumed; bits > 0; bits -= 8) {
    delta >>= consumed;
    *++byte = static_cast<uint8_t>(delta);
    consumed = 8;
  }
}

uint64_t unpack(
    std::span<const uint8_t> data,
    size_t bitOffset,
    uint8_t width,
    uint64_t mask) {
  const auto start = bitOffset / 8;
  const auto shift = bitOffset % 8;
  auto value = readLittle<uint64_t>(
                   data.data() + start,
                   std::min(sizeof(uint64_t), data.size() - start)) >>
      shift;
  if (width + shift > 64) {
    value |= static_cast<uint64_t>(data[start + 8]) << (64 - shift);
  }
  return value & mask;
}

template <typename T>
size_t encodeVector(std::span<const T> values, uint8_t* output) {
  const auto parameters = chooseParameters(values);
  const Scale<T> scale(parameters);
  auto encoding = evaluate(values, scale);
  const bool allExceptions =
      encoding.dataSize(values.size()) > values.size() * kExceptionSize<T>;
  if (allExceptions) {
    encoding = {0, static_cast<uint16_t>(values.size()), 0};
  }

  output[0] = parameters.exponent;
  output[1] = parameters.factor;
  writeLittle(output + 2, encoding.exceptions);
  writeLittle(output + 4, encoding.frame);
  output[4 + sizeof(T)] = encoding.bitWidth;
  auto* packed = output + kVectorHeaderSize<T>;
  auto* positions =
      packed + divideRoundUp(values.size() * encoding.bitWidth, 8);
  auto* exceptions = positions + encoding.exceptions * sizeof(uint16_t);
  std::fill(packed, positions, uint8_t{0});
  for (size_t i = 0; i < values.size(); ++i) {
    Int<T> encoded;
    if (allExceptions || !scale.tryEncode(values[i], encoded)) {
      writeLittle(positions, static_cast<uint16_t>(i));
      positions += sizeof(uint16_t);
      writeLittle(exceptions, std::bit_cast<UInt<T>>(values[i]));
      exceptions += sizeof(T);
    } else if (encoding.bitWidth != 0) {
      pack(
          static_cast<UInt<T>>(encoded) - encoding.frame,
          i * encoding.bitWidth,
          encoding.bitWidth,
          packed);
    }
  }
  return kVectorHeaderSize<T> + encoding.dataSize(values.size());
}

} // namespace

Page::Page(std::span<const uint8_t> data, int32_t nonNullCount) {
  VELOX_CHECK_GE(data.size(), kPageHeaderSize, "Truncated ALP page header");
  VELOX_CHECK_EQ(
      data[0], kAlpCompressionMode, "Unsupported ALP compression mode");
  VELOX_CHECK_EQ(data[1], kForBitPacking, "Unsupported ALP integer encoding");
  const auto logVectorSize = data[2];
  VELOX_CHECK_GE(logVectorSize, 3, "Invalid ALP vector size");
  VELOX_CHECK_LE(logVectorSize, 15, "Invalid ALP vector size");
  vectorSize_ = size_t{1} << logVectorSize;
  valueCount_ = readLittle<uint32_t>(data.data() + 3);
  VELOX_CHECK_GE(nonNullCount, 0, "Negative Parquet non-null count");
  VELOX_CHECK_EQ(
      valueCount_,
      static_cast<size_t>(nonNullCount),
      "Invalid ALP value count");
  body_ = data.subspan(kPageHeaderSize);
  const auto offsetsSize =
      divideRoundUp(valueCount_, vectorSize_) * sizeof(uint32_t);
  VELOX_CHECK_GE(body_.size(), offsetsSize, "Truncated ALP offset array");
  if (offsetsSize != 0) {
    VELOX_CHECK_EQ(
        readLittle<uint32_t>(body_.data()),
        offsetsSize,
        "Invalid first ALP offset");
  } else {
    VELOX_CHECK(body_.empty(), "Trailing bytes after empty ALP page");
  }
}

template <typename T>
size_t Page::decodeVector(size_t index, std::span<T> output) const {
  const auto numVectors = divideRoundUp(valueCount_, vectorSize_);
  VELOX_CHECK_LT(index, numVectors);
  const auto count = std::min(vectorSize_, valueCount_ - index * vectorSize_);
  VELOX_CHECK_GE(output.size(), count);
  const auto start =
      readLittle<uint32_t>(body_.data() + index * sizeof(uint32_t));
  const auto end = index + 1 == numVectors
      ? body_.size()
      : readLittle<uint32_t>(body_.data() + (index + 1) * sizeof(uint32_t));
  VELOX_CHECK_GE(start, numVectors * sizeof(uint32_t), "Invalid ALP offset");
  VELOX_CHECK_LE(start, end, "Invalid ALP offsets");
  VELOX_CHECK_LE(end, body_.size(), "ALP offset exceeds page size");
  const auto bytes = body_.subspan(start, end - start);
  VELOX_CHECK_GE(
      bytes.size(), kVectorHeaderSize<T>, "Truncated ALP vector header");

  const Parameters parameters{bytes[0], bytes[1]};
  VELOX_CHECK_LE(parameters.exponent, kMaxExponent<T>, "Invalid ALP exponent");
  VELOX_CHECK_LE(parameters.factor, parameters.exponent, "Invalid ALP factor");
  const auto exceptions = readLittle<uint16_t>(bytes.data() + 2);
  VELOX_CHECK_LE(exceptions, count, "Invalid ALP exception count");
  const auto frame = readLittle<UInt<T>>(bytes.data() + 4);
  const auto width = bytes[4 + sizeof(T)];
  VELOX_CHECK_LE(width, sizeof(T) * 8, "Invalid ALP bit width");
  const auto packedSize = divideRoundUp(count * width, 8);
  VELOX_CHECK_EQ(
      bytes.size(),
      kVectorHeaderSize<T> + packedSize + exceptions * kExceptionSize<T>,
      "Invalid ALP vector length");
  const auto packed = bytes.subspan(kVectorHeaderSize<T>, packedSize);
  const auto tailBits = count * width % 8;
  if (tailBits != 0) {
    VELOX_CHECK_EQ(packed.back() >> tailBits, 0, "Nonzero ALP padding bits");
  }

  const Scale<T> scale(parameters);
  if (width == 0) {
    std::fill_n(
        output.data(), count, scale.decode(std::bit_cast<Int<T>>(frame)));
  } else {
    const auto mask = std::numeric_limits<uint64_t>::max() >> (64 - width);
    for (size_t i = 0; i < count; ++i) {
      const auto delta =
          static_cast<UInt<T>>(unpack(packed, i * width, width, mask));
      output[i] = scale.decode(std::bit_cast<Int<T>>(frame + delta));
    }
  }

  const auto* positions = bytes.data() + kVectorHeaderSize<T> + packedSize;
  const auto* exceptionValues = positions + exceptions * sizeof(uint16_t);
  for (size_t i = 0; i < exceptions; ++i) {
    const auto pos = readLittle<uint16_t>(positions + i * sizeof(uint16_t));
    VELOX_CHECK_LT(pos, count, "Invalid ALP exception position");
    output[pos] =
        std::bit_cast<T>(readLittle<UInt<T>>(exceptionValues + i * sizeof(T)));
  }
  return count;
}

template <typename T>
size_t maxEncodedSize(size_t count) {
  VELOX_CHECK_LE(
      count, std::numeric_limits<int32_t>::max(), "ALP page too large");
  const auto size = kPageHeaderSize +
      divideRoundUp(count, kVectorSize) *
          (sizeof(uint32_t) + kVectorHeaderSize<T>)+count *
          uint64_t{kExceptionSize<T>};
  VELOX_CHECK_LE(
      size, std::numeric_limits<int32_t>::max(), "ALP page too large");
  return size;
}

template <typename T>
size_t encode(std::span<const T> values, std::span<uint8_t> output) {
  VELOX_CHECK_GE(output.size(), maxEncodedSize<T>(values.size()));
  output[0] = kAlpCompressionMode;
  output[1] = kForBitPacking;
  output[2] = kLogVectorSize;
  writeLittle(output.data() + 3, static_cast<uint32_t>(values.size()));

  const auto numVectors = divideRoundUp(values.size(), kVectorSize);
  auto* body = output.data() + kPageHeaderSize;
  size_t offset = numVectors * sizeof(uint32_t);
  for (size_t i = 0; i < numVectors; ++i) {
    const auto start = i * kVectorSize;
    writeLittle(body + i * sizeof(uint32_t), static_cast<uint32_t>(offset));
    offset += encodeVector(
        values.subspan(start, std::min(kVectorSize, values.size() - start)),
        body + offset);
  }
  return kPageHeaderSize + offset;
}

template size_t Page::decodeVector<float>(size_t, std::span<float>) const;
template size_t Page::decodeVector<double>(size_t, std::span<double>) const;
template size_t maxEncodedSize<float>(size_t);
template size_t maxEncodedSize<double>(size_t);
template size_t encode<float>(std::span<const float>, std::span<uint8_t>);
template size_t encode<double>(std::span<const double>, std::span<uint8_t>);

} // namespace facebook::velox::parquet::alp
