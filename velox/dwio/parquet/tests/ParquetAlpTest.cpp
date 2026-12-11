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

#include <algorithm>
#include <bit>
#include <optional>
#include <vector>

#include "velox/dwio/common/BufferedInput.h"
#include "velox/dwio/parquet/common/AlpEncoding.h"
#include "velox/dwio/parquet/reader/ParquetReader.h"
#include "velox/dwio/parquet/writer/Writer.h"
#include "velox/dwio/parquet/writer/arrow/Encoding.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

namespace facebook::velox::parquet {
namespace {

using dwio::common::RowReaderOptions;

class ParquetAlpTest : public testing::Test, public test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  std::unique_ptr<ParquetReader> createReader(
      const std::shared_ptr<ReadFile>& file) {
    return std::make_unique<ParquetReader>(
        std::make_unique<dwio::common::BufferedInput>(
            file, FileIoContext{.pool = pool()}),
        dwio::common::ReaderOptions(pool()));
  }

  RowReaderOptions rowOptions(const RowTypePtr& schema) {
    RowReaderOptions options;
    auto scanSpec = std::make_shared<common::ScanSpec>("");
    scanSpec->addAllChildFields(*schema);
    options.setScanSpec(std::move(scanSpec));
    return options;
  }

  template <typename T, typename U>
  void assertBits(
      const VectorPtr& vector,
      vector_size_t offset,
      const std::vector<std::optional<U>>& expected) {
    const auto* values = vector->loadedVector()->template as<SimpleVector<T>>();
    ASSERT_NE(values, nullptr);
    for (vector_size_t i = 0; i < values->size(); ++i) {
      SCOPED_TRACE(offset + i);
      const auto& want = expected.at(offset + i);
      ASSERT_EQ(values->isNullAt(i), !want.has_value());
      if (want) {
        EXPECT_EQ(std::bit_cast<U>(values->valueAt(i)), *want);
      }
    }
  }
};

TEST_F(ParquetAlpTest, candidateDirectorySurvivesPageFlush) {
  auto encoder =
      arrow::makeTypedEncoder<arrow::FloatType>(arrow::Encoding::kAlp);
  EXPECT_EQ(encoder->flushValues()->size(), 7);
  const std::vector<float> coarse(1024, 10000000);
  encoder->put(coarse);
  const auto first = encoder->flushValues();
  const std::vector<float> fine(1024, 1.2501);
  encoder->put(fine);
  const auto next = encoder->flushValues();
  EXPECT_EQ(first->data()[11], next->data()[11]);
  EXPECT_EQ(first->data()[12], next->data()[12]);
  alp::Page page(
      {next->data(), static_cast<size_t>(next->size())}, fine.size());
  std::array<float, 1024> decoded;
  ASSERT_EQ(page.decodeVector<float>(0, decoded), fine.size());
  for (size_t i = 0; i < fine.size(); ++i) {
    EXPECT_EQ(
        std::bit_cast<uint32_t>(decoded[i]), std::bit_cast<uint32_t>(fine[i]));
  }
  auto newChunk =
      arrow::makeTypedEncoder<arrow::FloatType>(arrow::Encoding::kAlp);
  newChunk->put(fine);
  EXPECT_LT(newChunk->flushValues()->size(), next->size());
}

TEST_F(ParquetAlpTest, roundTrip) {
  constexpr int kRows = 5211;
  std::vector<std::optional<uint32_t>> floatBits(kRows);
  std::vector<std::optional<uint64_t>> doubleBits(kRows);
  for (int i = 0; i < kRows; ++i) {
    if (i % 17 != 0) {
      floatBits[i] = std::bit_cast<uint32_t>((i % 1024 - 512) / 16.0f);
      doubleBits[i] = std::bit_cast<uint64_t>((i % 1024 - 512) / 8.0);
    }
  }
  floatBits[11] = 0x80000000;
  floatBits[1100] = 0x7fc00017;
  floatBits[2200] = 0xff800000;
  doubleBits[11] = 0x8000000000000000;
  doubleBits[1100] = 0x7ff8000000000042;
  doubleBits[2200] = 0x7ff0000000000000;
  doubleBits[4700] = 0x7fefffffffffffff;

  const auto floats = makeFlatVector<float>(
      kRows,
      [&](auto i) { return std::bit_cast<float>(floatBits[i].value_or(0)); },
      [&](auto i) { return !floatBits[i]; });
  const auto doubles = makeFlatVector<double>(
      kRows,
      [&](auto i) { return std::bit_cast<double>(doubleBits[i].value_or(0)); },
      [&](auto i) { return !doubleBits[i]; });
  const auto arrays = makeArrayVector<double>(
      kRows,
      [](auto i) { return i % 4; },
      [](auto i) { return i / 8.0; },
      [](auto i) { return i % 19 == 0; },
      [](auto i) { return i % 5 == 0; });
  const auto data = makeRowVector(
      {"id", "f", "d", "a", "n"},
      {makeFlatVector<int64_t>(kRows, [](auto i) { return i; }),
       floats,
       doubles,
       arrays,
       BaseVector::createNullConstant(REAL(), kRows, pool())});
  const auto schema = data->rowType();
  const std::vector<int64_t> selected{0, 11, 1023, 1100, 2200, 4700, 5210};

  for (bool v2 : {false, true}) {
    SCOPED_TRACE(v2);
    auto sink = std::make_unique<dwio::common::MemorySink>(
        1024 * 1024, dwio::common::FileSink::Options{.pool = pool()});
    auto* buffer = sink.get();
    dwio::common::WriterOptions options;
    options.memoryPool = rootPool_.get();
    options.compressionKind =
        v2 ? common::CompressionKind_ZSTD : common::CompressionKind_NONE;
    auto parquetOptions = std::make_shared<ParquetWriterOptions>();
    parquetOptions->encoding = arrow::Encoding::kAlp;
    parquetOptions->enableDictionary = true;
    parquetOptions->batchSize = 256;
    parquetOptions->dataPageSize = 15 * 1024;
    parquetOptions->useParquetDataPageV2 = v2;
    options.formatSpecificOptions = parquetOptions;
    Writer writer(std::move(sink), options, schema);
    writer.write(data);
    writer.close();

    auto file = std::make_shared<InMemoryReadFile>(
        std::string(buffer->data(), buffer->size()));
    auto reader = createReader(file);
    ASSERT_EQ(reader->numberOfRows(), kRows);
    const auto group = reader->fileMetaData().rowGroup(0);
    EXPECT_TRUE(group.columnChunk(0).hasDictionaryPageOffset());
    for (int column = 1; column < 5; ++column) {
      const auto chunk = group.columnChunk(column);
      const auto encodings = chunk.encodings();
      EXPECT_FALSE(chunk.hasDictionaryPageOffset());
      EXPECT_NE(
          std::find(encodings.begin(), encodings.end(), thrift::Encoding::ALP),
          encodings.end());
    }

    auto rows = reader->createRowReader(rowOptions(schema));
    auto result = BaseVector::create(schema, 0, pool());
    vector_size_t offset = 0;
    while (auto count = rows->next(733, result)) {
      const auto* batch = result->as<RowVector>();
      ASSERT_EQ(batch->size(), count);
      assertBits<float>(batch->childAt(1), offset, floatBits);
      assertBits<double>(batch->childAt(2), offset, doubleBits);
      const auto* actual = batch->childAt(3)->loadedVector();
      const auto* nulls = batch->childAt(4)->loadedVector();
      for (vector_size_t i = 0; i < batch->size(); ++i) {
        EXPECT_TRUE(arrays->equalValueAt(actual, offset + i, i));
        EXPECT_TRUE(nulls->isNullAt(i));
      }
      offset += count;
    }
    EXPECT_EQ(offset, kRows);

    auto filtered = rowOptions(schema);
    filtered.scanSpec()
        ->getOrCreateChild(common::Subfield("id"))
        ->setFilter(common::createBigintValues(selected, false));
    reader = createReader(file);
    rows = reader->createRowReader(filtered);
    ASSERT_EQ(rows->next(kRows, result), kRows);
    const auto* batch = result->as<RowVector>();
    ASSERT_EQ(batch->size(), selected.size());
    const auto* ids =
        batch->childAt(0)->loadedVector()->as<SimpleVector<int64_t>>();
    const auto* actual = batch->childAt(3)->loadedVector();
    std::vector<std::optional<uint32_t>> selectedFloatBits;
    std::vector<std::optional<uint64_t>> selectedDoubleBits;
    for (vector_size_t i = 0; i < batch->size(); ++i) {
      EXPECT_EQ(ids->valueAt(i), selected[i]);
      EXPECT_TRUE(arrays->equalValueAt(actual, selected[i], i));
      selectedFloatBits.push_back(floatBits[selected[i]]);
      selectedDoubleBits.push_back(doubleBits[selected[i]]);
    }
    assertBits<float>(batch->childAt(1), 0, selectedFloatBits);
    assertBits<double>(batch->childAt(2), 0, selectedDoubleBits);
    EXPECT_EQ(rows->next(kRows, result), 0);

    auto range = rowOptions(schema);
    range.scanSpec()
        ->getOrCreateChild(common::Subfield("d"))
        ->setFilter(
            std::make_unique<common::DoubleRange>(
                -1, false, false, 1, false, false, false));
    reader = createReader(file);
    rows = reader->createRowReader(range);
    ASSERT_EQ(rows->next(kRows, result), kRows);
    const auto* rangeResult = result->as<RowVector>();
    const auto* rangeIds =
        rangeResult->childAt(0)->loadedVector()->as<SimpleVector<int64_t>>();
    std::vector<std::optional<uint64_t>> rangeBits;
    for (vector_size_t i = 0; i < kRows; ++i) {
      if (doubleBits[i]) {
        const auto value = std::bit_cast<double>(*doubleBits[i]);
        if (value >= -1 && value <= 1) {
          ASSERT_LT(rangeBits.size(), rangeIds->size());
          EXPECT_EQ(rangeIds->valueAt(rangeBits.size()), i);
          rangeBits.push_back(doubleBits[i]);
        }
      }
    }
    ASSERT_EQ(rangeIds->size(), rangeBits.size());
    assertBits<double>(rangeResult->childAt(2), 0, rangeBits);
  }
}

TEST_F(ParquetAlpTest, readsRustParquetFiles) {
  constexpr int kRows = 4300;
  std::vector<std::optional<uint32_t>> floatBits(kRows);
  std::vector<std::optional<uint64_t>> doubleBits(kRows);
  for (int i = 0; i < kRows; ++i) {
    if (i >= 1500 && i < 3000) {
      continue;
    }
    uint32_t f = std::bit_cast<uint32_t>((i % 79 - 39) * 0.25f);
    uint64_t d = std::bit_cast<uint64_t>((i % 97 - 48) * 0.125);
    switch (i % 257) {
      case 1:
        f = 0x80000000;
        d = 0x8000000000000000;
        break;
      case 2:
        f = 0x7fc01234;
        d = 0x7ff8000000001234;
        break;
      case 3:
        f = 0x7f800000;
        d = 0x7ff0000000000000;
        break;
      case 4:
        f = 0xff800000;
        d = 0xfff0000000000000;
        break;
    }
    if (i % 17 != 0) {
      floatBits[i] = f;
    }
    if (i % 19 != 0) {
      doubleBits[i] = d;
    }
  }

  for (const auto* path :
       {"examples/alp_rust_v1.parquet", "examples/alp_rust_v2.parquet"}) {
    SCOPED_TRACE(path);
    auto reader = createReader(std::make_shared<LocalReadFile>(path));
    ASSERT_EQ(reader->numberOfRows(), kRows);
    const auto schema = reader->rowType();
    auto rows = reader->createRowReader(rowOptions(schema));
    auto result = BaseVector::create(schema, 0, pool());
    vector_size_t offset = 0;
    while (auto count = rows->next(717, result)) {
      const auto* batch = result->as<RowVector>();
      ASSERT_EQ(batch->size(), count);
      assertBits<float>(batch->childAt(0), offset, floatBits);
      assertBits<double>(batch->childAt(1), offset, doubleBits);
      offset += count;
    }
    EXPECT_EQ(offset, kRows);
  }
}

} // namespace
} // namespace facebook::velox::parquet
