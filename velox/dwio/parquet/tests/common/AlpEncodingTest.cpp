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
#include <vector>

#include <gtest/gtest.h>

#include "velox/common/base/Exceptions.h"

namespace facebook::velox::parquet::alp {
namespace {

// Four floats with exponent 8, factor 4, FOR 80605, and deltas 0..3.
// Exceptions at offsets 3 and 1 are -0 and a NaN with a payload.
constexpr std::array<uint8_t, 33> kFloatPage{
    0x00, 0x00, 0x03, 0x04, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x08, 0x04, 0x02, 0x00, 0xdd, 0x3a, 0x01, 0x00, 0x02, 0xe4, 0x03,
    0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x80, 0x12, 0x00, 0xc0, 0x7f};

TEST(AlpEncodingTest, floatPage) {
  const Page page(kFloatPage, 4);
  std::array<float, 4> values;
  ASSERT_EQ(page.decodeVector<float>(0, values), 4);
  EXPECT_EQ(
      (std::bit_cast<std::array<uint32_t, 4>>(values)),
      (std::array<uint32_t, 4>{
          0x4100f7cf, 0x7fc00012, 0x4100f8a1, 0x80000000}));
}

TEST(AlpEncodingTest, fullWidthDoublePage) {
  // Frame INT64_MIN, width 64, deltas 0 and UINT64_MAX. The integer sum
  // wraps in unsigned arithmetic before it is interpreted as signed.
  constexpr std::array<uint8_t, 40> kPage{
      0, 0, 3, 2, 0,    0,    0,    4,    0,    0,    0,    0,   0, 0,
      0, 0, 0, 0, 0,    0,    0,    0,    0x80, 64,   0,    0,   0, 0,
      0, 0, 0, 0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff};
  const Page page(kPage, 2);
  std::array<double, 2> values;
  ASSERT_EQ(page.decodeVector<double>(0, values), 2);
  EXPECT_EQ(values[0], -0x1p63);
  EXPECT_EQ(values[1], 0x1p63);
}

TEST(AlpEncodingTest, largestVectorAndTail) {
  constexpr std::array<uint8_t, 34> kPage{
      0, 0, 15, 1, 0x80, 0, 0, 8, 0, 0, 0, 17, 0, 0, 0, 0, 0,
      0, 0, 1,  0, 0,    0, 0, 0, 0, 0, 0, 2,  0, 0, 0, 1, 0};
  const Page page(kPage, 32769);
  std::vector<float> values(32768);
  ASSERT_EQ(page.decodeVector<float>(0, values), 32768);
  EXPECT_EQ(std::count(values.begin(), values.end(), 1.0f), values.size());
  ASSERT_EQ(page.decodeVector<float>(1, values), 1);
  EXPECT_EQ(values.front(), 2.0f);

  auto badPage = kPage;
  badPage.back() = 0x80;
  EXPECT_THROW(
      Page(badPage, 32769).decodeVector<float>(1, values), VeloxException);
  badPage = kPage;
  badPage[11] = 7;
  EXPECT_THROW(
      Page(badPage, 32769).decodeVector<float>(0, values), VeloxException);
}

TEST(AlpEncodingTest, rejectsMalformedPages) {
  std::array<float, 4> values;
  for (size_t size = 0; size < kFloatPage.size(); ++size) {
    SCOPED_TRACE(size);
    EXPECT_THROW(
        Page(std::span(kFloatPage).first(size), 4)
            .decodeVector<float>(0, values),
        VeloxException);
  }
  EXPECT_THROW(Page(kFloatPage, 3), VeloxException);

  for (const auto& [offset, byte] : std::array<std::pair<size_t, uint8_t>, 8>{
           {{0, 1},
            {1, 1},
            {2, 16},
            {7, 3},
            {11, 11},
            {12, 9},
            {19, 33},
            {21, 4}}}) {
    SCOPED_TRACE(offset);
    auto badPage = kFloatPage;
    badPage[offset] = byte;
    EXPECT_THROW(
        Page(badPage, 4).decodeVector<float>(0, values), VeloxException);
  }
}

} // namespace
} // namespace facebook::velox::parquet::alp
