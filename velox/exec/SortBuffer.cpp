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

#include "SortBuffer.h"
#include <folly/container/F14Set.h>
#include "velox/common/base/AsyncSource.h"
#include "velox/common/base/RuntimeMetrics.h"
#include "velox/exec/MemoryReclaimer.h"
#include "velox/exec/Spiller.h"

namespace facebook::velox::exec {

SortBuffer::SortBuffer(
    const RowTypePtr& input,
    const std::vector<column_index_t>& sortColumnIndices,
    const std::vector<CompareFlags>& sortCompareFlags,
    velox::memory::MemoryPool* pool,
    tsan_atomic<bool>* nonReclaimableSection,
    common::PrefixSortConfig prefixSortConfig,
    const common::SpillConfig* spillConfig,
    exec::SpillStats* spillStats)
    : input_(input),
      sortCompareFlags_(sortCompareFlags),
      pool_(pool),
      nonReclaimableSection_(nonReclaimableSection),
      prefixSortConfig_(prefixSortConfig),
      spillConfig_(spillConfig),
      spillStats_(spillStats),
      sortedRows_(0, memory::StlAllocator<char*>(*pool)) {
  VELOX_CHECK_GE(input_->children().size(), sortCompareFlags_.size());
  VELOX_CHECK_GT(sortCompareFlags_.size(), 0);
  VELOX_CHECK_EQ(sortColumnIndices.size(), sortCompareFlags_.size());
  VELOX_CHECK_NOT_NULL(nonReclaimableSection_);

  std::vector<TypePtr> sortedColumnTypes;
  std::vector<TypePtr> nonSortedColumnTypes;
  std::vector<std::string> sortedSpillColumnNames;
  std::vector<TypePtr> sortedSpillColumnTypes;
  sortedColumnTypes.reserve(sortColumnIndices.size());
  nonSortedColumnTypes.reserve(input->size() - sortColumnIndices.size());
  sortedSpillColumnNames.reserve(input->size());
  sortedSpillColumnTypes.reserve(input->size());
  std::unordered_set<column_index_t> sortedChannelSet;
  // Sorted key columns.
  for (column_index_t i = 0; i < sortColumnIndices.size(); ++i) {
    columnMap_.emplace_back(IdentityProjection(i, sortColumnIndices.at(i)));
    sortedColumnTypes.emplace_back(input_->childAt(sortColumnIndices.at(i)));
    sortedSpillColumnTypes.emplace_back(
        input_->childAt(sortColumnIndices.at(i)));
    sortedSpillColumnNames.emplace_back(input->nameOf(sortColumnIndices.at(i)));
    sortedChannelSet.emplace(sortColumnIndices.at(i));
  }
  // Non-sorted key columns.
  for (column_index_t i = 0, nonSortedIndex = sortCompareFlags_.size();
       i < input_->size();
       ++i) {
    if (sortedChannelSet.count(i) != 0) {
      continue;
    }
    columnMap_.emplace_back(nonSortedIndex++, i);
    nonSortedColumnTypes.emplace_back(input_->childAt(i));
    sortedSpillColumnTypes.emplace_back(input_->childAt(i));
    sortedSpillColumnNames.emplace_back(input->nameOf(i));
  }

  // Flat scalar gatherCopy (including VARCHAR/VARBINARY, which shares existing
  // stringBuffers_ via refcount in acquireSharedStringBuffers) runs without
  // allocating from pool_ on worker threads once target buffers are sized.
  // Complex types (ARRAY/MAP/ROW) have variable inner child lengths and
  // allocate dynamically during copy(), which could deadlock against
  // Task::requestPause() if run on a worker thread while getOutput() waits.
  for (uint32_t i{0}; i < input_->size(); ++i) {
    if (!input_->childAt(i)->isPrimitiveType() ||
        input_->childAt(i)->kind() == TypeKind::UNKNOWN) {
      allScalarColumns_ = false;
      break;
    }
  }

  // NOTE: do not enable 'useListRowIndex' here. It makes RowContainer::newRow()
  // eagerly push each row pointer into a pool-backed 'rowPointers_' vector,
  // which grows by doubling reallocation during input accumulation. Under
  // memory pressure (e.g. a large/skewed OrderBy), that reallocation goes
  // through memory arbitration (growCapacity) and can OOM in addInput -- the
  // sort cannot spill its way out because the index is not spillable. The
  // listRowsFast speedup is not worth this failure mode; listRows() falls back
  // to scanning when the index is absent.
  data_ = std::make_unique<RowContainer>(
      sortedColumnTypes, nonSortedColumnTypes, pool_);
  spillerStoreType_ =
      ROW(std::move(sortedSpillColumnNames), std::move(sortedSpillColumnTypes));
}

SortBuffer::~SortBuffer() {
  drainPendingGatherTasks();
  pool_->release();
}

void SortBuffer::addInput(const VectorPtr& input) {
  velox::common::testutil::TestValue::adjust(
      "facebook::velox::exec::SortBuffer::addInput", this);

  VELOX_CHECK(!noMoreInput_);
  ensureInputFits(input);

  const SelectivityVector allRows(input->size());
  std::vector<char*> rows(input->size());
  for (int row = 0; row < input->size(); ++row) {
    rows[row] = data_->newRow();
  }
  const auto* inputRow = input->as<RowVector>();
  for (const auto& columnProjection : columnMap_) {
    DecodedVector decoded(
        *inputRow->childAt(columnProjection.outputChannel), allRows);
    data_->store(
        decoded,
        folly::Range(rows.data(), input->size()),
        columnProjection.inputChannel);
  }
  numInputRows_ += allRows.size();
}

namespace {
// Returns true if 'rows' are in the order of 'compareFlags'. Ties may be in any
// order.
bool isSorted(
    const RowContainer& data,
    const std::vector<CompareFlags>& compareFlags,
    std::span<char* const> rows) {
  // Compares rows spread across 'rows' before comparing every neighbor, so
  // that most input that is not in order is rejected after a few comparisons.
  // Any small number works. 10 costs 9 comparisons, which is little next to a
  // sort or a full scan.
  constexpr size_t kNumSamples{10};
  if (rows.size() > kNumSamples) {
    for (size_t i = 1; i < kNumSamples; ++i) {
      if (data.compareRows(
              rows[rows.size() * (i - 1) / kNumSamples],
              rows[rows.size() * i / kNumSamples],
              compareFlags) > 0) {
        return false;
      }
    }
  }
  for (size_t i = 1; i < rows.size(); ++i) {
    if (data.compareRows(rows[i - 1], rows[i], compareFlags) > 0) {
      return false;
    }
  }
  return true;
}
} // namespace

void SortBuffer::noMoreInput() {
  velox::common::testutil::TestValue::adjust(
      "facebook::velox::exec::SortBuffer::noMoreInput", this);
  VELOX_CHECK(!noMoreInput_);
  VELOX_CHECK_NULL(outputSpiller_);

  // It may trigger spill, make sure it's triggered before noMoreInput_ is set.
  ensureSortFits();

  noMoreInput_ = true;

  // No data.
  if (numInputRows_ == 0) {
    return;
  }

  if (inputSpiller_ == nullptr) {
    VELOX_CHECK_EQ(numInputRows_, data_->numRows());
    updateEstimatedOutputRowSize();
    // Sort the pointers to the rows in RowContainer (data_) instead of sorting
    // the rows.
    // TODO: Reuse 'RowContainer::rowPointers_'.
    sortedRows_.resize(numInputRows_);
    RowContainerIterator iter;
    // Rows are listed in input order, since none were erased.
    data_->listRows(&iter, std::span(sortedRows_.data(), numInputRows_));
    if (isSorted(*data_, sortCompareFlags_, sortedRows_)) {
      addThreadLocalRuntimeStat(
          kNumPresortedRows,
          RuntimeCounter(numInputRows_, RuntimeCounter::Unit::kNone));
    } else {
      PrefixSort::sort(
          data_.get(),
          sortCompareFlags_,
          prefixSortConfig_,
          pool_,
          sortedRows_);
    }
  } else {
    // Spill the remaining in-memory state to disk if spilling has been
    // triggered on this sort buffer. This is to simplify query OOM prevention
    // when producing output as we don't support to spill during that stage as
    // for now.
    spill();

    finishSpill();
  }

  // Releases the unused memory reservation after procesing input.
  pool_->release();
}

RowVectorPtr SortBuffer::getOutput(vector_size_t maxOutputRows) {
  SCOPE_EXIT {
    pool_->release();
  };

  VELOX_CHECK(noMoreInput_);

  if (numOutputRows_ == numInputRows_) {
    releaseRows();
    return nullptr;
  }
  VELOX_CHECK_GT(maxOutputRows, 0);
  VELOX_CHECK_GT(numInputRows_, numOutputRows_);

  if (hasSpilled()) {
    prepareOutputWithSpill();
    if (pendingOutput_ != nullptr || !pendingGatherTasks_.empty() ||
        canParallelGatherMerge()) {
      const vector_size_t targetRows = static_cast<vector_size_t>(
          std::min<uint64_t>(numInputRows_ - numOutputRows_, maxOutputRows));
      while (numDispatchedOutputRows_ < numInputRows_) {
        if (!canPrefetchNextGatherBatch()) {
          break;
        }
        const vector_size_t nextBatchRows =
            static_cast<vector_size_t>(std::min<uint64_t>(
                numInputRows_ - numDispatchedOutputRows_, maxOutputRows));
        scheduleParallelGatherBatch(nextBatchRows);
      }
      return popNextParallelGatherBatch(targetRows);
    }
  }

  const vector_size_t batchSize =
      std::min<uint64_t>(numInputRows_ - numOutputRows_, maxOutputRows);
  ensureOutputFits(batchSize);
  prepareOutput(batchSize);
  if (hasSpilled()) {
    getOutputWithSpill();
  } else {
    getOutputWithoutSpill();
  }
  return std::move(output_);
}

void SortBuffer::releaseRows() {
  recordParallelGatherStats();
  drainPendingGatherTasks();
  data_->clear();
  sortedRows_.clear();
  sortedRows_.shrink_to_fit();
}

bool SortBuffer::hasSpilled() const {
  if (inputSpiller_ != nullptr) {
    VELOX_CHECK_NULL(outputSpiller_);
    return true;
  }
  return outputSpiller_ != nullptr;
}

void SortBuffer::spill() {
  VELOX_CHECK_NOT_NULL(
      spillConfig_, "spill config is null when SortBuffer spill is called");

  // During output merge, wait for any in-flight parallel gather tasks and
  // release their pinned source batches on this thread before pool_->release().
  if (!pendingGatherTasks_.empty()) {
    reclaimPendingGatherMemory();
  }

  // Check if sort buffer is empty or not, and skip spill if it is empty.
  if (data_->numRows() == 0) {
    return;
  }
  updateEstimatedOutputRowSize();

  if (sortedRows_.empty()) {
    spillInput();
  } else {
    spillOutput();
  }
}

std::optional<uint64_t> SortBuffer::estimateOutputRowSize() const {
  return estimatedOutputRowSize_;
}

void SortBuffer::ensureInputFits(const VectorPtr& input) {
  // Check if spilling is enabled or not.
  if (spillConfig_ == nullptr) {
    return;
  }

  const int64_t numRows = data_->numRows();
  if (numRows == 0) {
    // 'data_' is empty. Nothing to spill.
    return;
  }

  const auto outOfLineBytes = data_->usedVariableWidthBytes();
  const int64_t flatInputBytes = input->estimateFlatSize();

  // Test-only spill path.
  if (numRows > 0 && testingTriggerSpill(pool_->name())) {
    spill();
    return;
  }

  const auto currentMemoryUsage = pool_->usedBytes();
  const auto minReservationBytes =
      currentMemoryUsage * spillConfig_->minSpillableReservationPct / 100;
  const auto availableReservationBytes = pool_->availableReservation();
  const int64_t estimatedIncrementalBytes =
      data_->maxGrowthBytes(input->size(), outOfLineBytes ? flatInputBytes : 0);
  if (availableReservationBytes > minReservationBytes) {
    // If we have enough free rows for input rows and enough variable length
    // free space for the vector's flat size, no need for spilling.
    if (estimatedIncrementalBytes == 0) {
      return;
    }

    // If the current available reservation in memory pool is 2X the
    // estimatedIncrementalBytes, no need to spill.
    if (availableReservationBytes > 2 * estimatedIncrementalBytes) {
      return;
    }
  }

  // Try reserving targetIncrementBytes more in memory pool, if succeed, no
  // need to spill.
  const auto targetIncrementBytes = std::max<int64_t>(
      estimatedIncrementalBytes * 2,
      currentMemoryUsage * spillConfig_->spillableReservationGrowthPct / 100);
  {
    memory::ReclaimableSectionGuard guard(nonReclaimableSection_);
    if (pool_->maybeReserve(targetIncrementBytes)) {
      return;
    }
  }
  LOG(WARNING) << "Failed to reserve " << succinctBytes(targetIncrementBytes)
               << " for memory pool " << pool()->name()
               << ", root pool: " << pool()->root()->name()
               << ", used: " << succinctBytes(pool()->usedBytes())
               << ", reservation: " << succinctBytes(pool()->reservedBytes())
               << ", root pool reservation: "
               << succinctBytes(pool()->root()->reservedBytes());
}

void SortBuffer::ensureOutputFits(vector_size_t batchSize) {
  VELOX_CHECK_GT(batchSize, 0);
  // Check if spilling is enabled or not.
  if (spillConfig_ == nullptr) {
    return;
  }

  // Test-only spill path.
  if (testingTriggerSpill(pool_->name())) {
    spill();
    return;
  }

  if (!estimatedOutputRowSize_.has_value() || hasSpilled()) {
    return;
  }

  const uint64_t outputBufferSizeToReserve =
      estimatedOutputRowSize_.value() * batchSize * 1.2;
  {
    memory::ReclaimableSectionGuard guard(nonReclaimableSection_);
    if (pool_->maybeReserve(outputBufferSizeToReserve)) {
      return;
    }
  }
  LOG(WARNING) << "Failed to reserve "
               << succinctBytes(outputBufferSizeToReserve)
               << " for memory pool " << pool_->name()
               << ", root pool: " << pool_->root()->name()
               << ", used: " << succinctBytes(pool_->usedBytes())
               << ", reservation: " << succinctBytes(pool_->reservedBytes())
               << ", root pool reservation: "
               << succinctBytes(pool_->root()->reservedBytes());
}

void SortBuffer::ensureSortFits() {
  // Check if spilling is enabled or not.
  if (spillConfig_ == nullptr) {
    return;
  }

  // Test-only spill path.
  if (testingTriggerSpill(pool_->name())) {
    spill();
    return;
  }

  if (numInputRows_ == 0 || inputSpiller_ != nullptr) {
    return;
  }

  // The memory for std::vector sorted rows and prefix sort required buffer.
  const auto sortBufferToReserve =
      numInputRows_ * sizeof(char*) +
      PrefixSort::maxRequiredBytes(
          data_.get(), sortCompareFlags_, prefixSortConfig_, pool_);
  {
    memory::ReclaimableSectionGuard guard(nonReclaimableSection_);
    if (pool_->maybeReserve(sortBufferToReserve)) {
      return;
    }
  }

  LOG(WARNING) << fmt::format(
      "Failed to reserve {} for memory pool {}, usage: {}, reservation: {}",
      succinctBytes(sortBufferToReserve),
      pool_->name(),
      succinctBytes(pool_->usedBytes()),
      succinctBytes(pool_->reservedBytes()));
}

void SortBuffer::updateEstimatedOutputRowSize() {
  const auto optionalRowSize = data_->estimateRowSize();
  if (!optionalRowSize.has_value() || optionalRowSize.value() == 0) {
    return;
  }

  const auto rowSize = optionalRowSize.value();
  if (!estimatedOutputRowSize_.has_value()) {
    estimatedOutputRowSize_ = rowSize;
  } else if (rowSize > estimatedOutputRowSize_.value()) {
    estimatedOutputRowSize_ = rowSize;
  }
}

void SortBuffer::spillInput() {
  if (inputSpiller_ == nullptr) {
    VELOX_CHECK(!noMoreInput_);
    const auto sortingKeys = SpillState::makeSortingKeys(sortCompareFlags_);
    inputSpiller_ = std::make_unique<SortInputSpiller>(
        data_.get(), spillerStoreType_, sortingKeys, spillConfig_, spillStats_);
  }
  inputSpiller_->spill();
  data_->clear();
}

void SortBuffer::spillOutput() {
  if (hasSpilled()) {
    // Already spilled.
    return;
  }
  if (numOutputRows_ == sortedRows_.size()) {
    // All the output has been produced.
    return;
  }

  outputSpiller_ = std::make_unique<SortOutputSpiller>(
      data_.get(), spillerStoreType_, spillConfig_, spillStats_);
  auto spillRows = SpillerBase::SpillRows(
      sortedRows_.begin() + numOutputRows_,
      sortedRows_.end(),
      *memory::spillMemoryPool());
  outputSpiller_->spill(spillRows);
  data_->clear();
  sortedRows_.clear();
  sortedRows_.shrink_to_fit();
  // Finish right after spilling as the output spiller only spills at most
  // once.
  finishSpill();
}

void SortBuffer::prepareOutput(vector_size_t batchSize) {
  if (output_ != nullptr) {
    VectorPtr output = std::move(output_);
    BaseVector::prepareForReuse(output, batchSize);
    output_ = std::static_pointer_cast<RowVector>(output);
  } else {
    output_ = std::static_pointer_cast<RowVector>(
        BaseVector::create(input_, batchSize, pool_));
  }

  if (hasSpilled()) {
    spillSources_.resize(batchSize);
    spillSourceRows_.resize(batchSize);
    prepareOutputWithSpill();
  }

  VELOX_CHECK_GT(output_->size(), 0);
  VELOX_CHECK_LE(output_->size() + numOutputRows_, numInputRows_);
}

void SortBuffer::getOutputWithoutSpill() {
  VELOX_DCHECK_EQ(numInputRows_, sortedRows_.size());
  for (const auto& columnProjection : columnMap_) {
    data_->extractColumn(
        sortedRows_.data() + numOutputRows_,
        output_->size(),
        columnProjection.inputChannel,
        output_->childAt(columnProjection.outputChannel));
  }
  numOutputRows_ += output_->size();
}

void SortBuffer::getOutputWithSpill() {
  VELOX_CHECK_NOT_NULL(spillMerger_);
  VELOX_DCHECK_EQ(sortedRows_.size(), 0);

  int32_t outputRow = 0;
  int32_t outputSize = 0;
  bool isEndOfBatch = false;
  while (outputRow + outputSize < output_->size()) {
    SpillMergeStream* stream = spillMerger_->next();
    VELOX_CHECK_NOT_NULL(stream);

    spillSources_[outputSize] = stream->current().get();
    spillSourceRows_[outputSize] = stream->currentIndex(&isEndOfBatch);
    ++outputSize;
    if (isEndOfBatch) [[unlikely]] {
      // The stream is at end of input batch. Need to copy out the rows before
      // fetching next batch in 'pop'.
      gatherCopy(
          output_.get(),
          outputRow,
          outputSize,
          spillSources_,
          spillSourceRows_,
          columnMap_);
      outputRow += outputSize;
      outputSize = 0;
    }
    // Advance the stream.
    stream->pop();
  }
  VELOX_CHECK_EQ(outputRow + outputSize, output_->size());

  if (outputSize != 0) [[likely]] {
    gatherCopy(
        output_.get(),
        outputRow,
        outputSize,
        spillSources_,
        spillSourceRows_,
        columnMap_);
  }

  numOutputRows_ += output_->size();
}

void SortBuffer::finishSpill() {
  VELOX_CHECK_NULL(spillMerger_);
  VELOX_CHECK(spillPartitionSet_.empty());
  VELOX_CHECK_EQ(
      !!(outputSpiller_ != nullptr) + !!(inputSpiller_ != nullptr),
      1,
      "inputSpiller_ {}, outputSpiller_ {}",
      inputSpiller_ == nullptr ? "set" : "null",
      outputSpiller_ == nullptr ? "set" : "null");
  if (inputSpiller_ != nullptr) {
    VELOX_CHECK(!inputSpiller_->finalized());
    inputSpiller_->finishSpill(spillPartitionSet_);
  } else {
    VELOX_CHECK(!outputSpiller_->finalized());
    outputSpiller_->finishSpill(spillPartitionSet_);
  }
  VELOX_CHECK_EQ(spillPartitionSet_.size(), 1);
}

// Requires scalar columns, a spill executor, at least 2 merge streams, and
// enough rows to amortize async task dispatch.
bool SortBuffer::canParallelGatherMerge() const {
  static constexpr uint64_t kMinParallelGatherRows{4'096};
  return allScalarColumns_ && spillConfig_ != nullptr &&
      spillConfig_->parallelMergeEnabled && spillConfig_->executor != nullptr &&
      spillMerger_ != nullptr && spillMerger_->numStreams() >= 2 &&
      numInputRows_ >= kMinParallelGatherRows;
}

// Bounds in-flight prefetch purely by queue depth and estimated bytes without
// calling maybeReserve(), avoiding per-batch root-pool lock round-trips.
bool SortBuffer::canPrefetchNextGatherBatch() const {
  static constexpr size_t kMaxPrefetchGatherBatches{4};
  static constexpr uint64_t kMaxPrefetchGatherBytes{32ULL << 20};
  if (pendingGatherTasks_.empty()) {
    // Always schedule at least one batch to guarantee forward progress.
    return true;
  }
  return spillMerger_ != nullptr && estimatedOutputRowSize_.has_value() &&
      pendingGatherTasks_.size() < kMaxPrefetchGatherBatches &&
      inFlightGatherBytes_ < kMaxPrefetchGatherBytes;
}

// Advances TreeOfLosers on the driver thread for 'batchSize' rows and pins or
// detaches source RowVectors so background workers never race stream->pop().
SortBuffer::MergeBatchInputs SortBuffer::collectMergeBatch(
    vector_size_t batchSize) {
  VELOX_CHECK_NOT_NULL(spillMerger_);
  MergeBatchInputs inputs;
  inputs.sources.resize(batchSize);
  inputs.sourceRows.resize(batchSize);
  inputs.columnMayHaveNulls.assign(input_->size(), false);

  folly::F14FastSet<const RowVector*> pinnedSet;
  const RowVector* lastSourceRaw{nullptr};

  for (vector_size_t row{0}; row < batchSize; ++row) {
    SpillMergeStream* stream = spillMerger_->next();
    VELOX_CHECK_NOT_NULL(stream);

    bool isEndOfBatch{false};
    const RowVector* currentRaw{stream->current().get()};
    inputs.sources[row] = currentRaw;
    inputs.sourceRows[row] = stream->currentIndex(&isEndOfBatch);

    bool newlyPinned{false};
    if (currentRaw != lastSourceRaw) {
      lastSourceRaw = currentRaw;
      newlyPinned = pinnedSet.insert(currentRaw).second;
    }
    if (newlyPinned) {
      if (currentRaw->mayHaveNulls()) {
        inputs.allSourcesFlat = false;
      }
      for (const auto& projection : columnMap_) {
        const auto& sourceChild = currentRaw->childAt(projection.inputChannel);
        if (sourceChild->encoding() != VectorEncoding::Simple::FLAT) {
          inputs.allSourcesFlat = false;
        }
        if (sourceChild->mayHaveNulls()) {
          inputs.columnMayHaveNulls[projection.outputChannel] = true;
        }
      }
      inputs.pinnedBatches.push_back(stream->current());
    }
    if (isEndOfBatch) {
      stream->detachCurrentBatch();
    }
    stream->pop();
  }

  numDispatchedOutputRows_ += batchSize;
  if (numDispatchedOutputRows_ == numInputRows_) {
    // All rows have been popped from the merge tree; release SpillReadFile
    // buffers immediately rather than waiting for the trailing nullptr call.
    spillMerger_.reset();
  }
  return inputs;
}

// Pre-allocates the output batch on the driver thread, collects merge pointers,
// and dispatches flat scalar gatherCopy onto the spill executor.
void SortBuffer::scheduleParallelGatherBatch(vector_size_t batchSize) {
  VELOX_CHECK_GT(batchSize, 0);
  ensureOutputFits(batchSize);
  RowVectorPtr targetBatch =
      BaseVector::create<RowVector>(input_, batchSize, pool_);

  MergeBatchInputs inputs = collectMergeBatch(batchSize);
  const uint64_t estimatedBytes{
      estimatedOutputRowSize_.value_or(0) * static_cast<uint64_t>(batchSize)};

  // If any source vector is non-flat (e.g. ConstantVector), execute gatherCopy
  // synchronously on the driver thread so memory arbitration never re-enters
  // 'pool_' from a background worker thread. Still enqueue 'targetBatch' (with
  // 'asyncTask == nullptr') and count 'estimatedBytes' to preserve FIFO row
  // order behind earlier queued batches and balance subtraction on pop.
  if (!inputs.allSourcesFlat) {
    gatherCopy(
        targetBatch.get(),
        0,
        batchSize,
        inputs.sources,
        inputs.sourceRows,
        columnMap_);
    inputs.pinnedBatches.clear();
    inFlightGatherBytes_ += estimatedBytes;
    pendingGatherTasks_.push_back(
        PendingGatherTask{
            nullptr,
            std::move(targetBatch),
            {},
            estimatedBytes,
            nullptr,
        });
    maxParallelGatherQueueDepth_ =
        std::max(maxParallelGatherQueueDepth_, pendingGatherTasks_.size());
    return;
  }

  // Pre-allocate null bitmaps and verify value buffers on the driver thread so
  // background workers never allocate from 'pool_'.
  for (uint32_t col{0}; col < input_->size(); ++col) {
    VELOX_CHECK_NOT_NULL(targetBatch->childAt(col)->values());
    if (inputs.columnMayHaveNulls[col]) {
      targetBatch->childAt(col)->mutableRawNulls();
    }
  }

  RowVector* targetRaw{targetBatch.get()};
  const vector_size_t numRows{targetBatch->size()};
  const uint64_t batchOrdinal{nextParallelGatherOrdinal_++};
  const auto* columnMapPtr = &columnMap_;
  // Capture only raw pointers and moved index vectors inside the worker lambda
  // so 'output' and 'pinnedSources' stay owned by 'pendingGatherTasks_' and are
  // never destroyed on the executor thread even if an exception occurs.
  auto asyncTask = std::make_shared<AsyncSource<bool>>(
      [targetRaw,
       numRows,
       batchOrdinal,
       sources = std::move(inputs.sources),
       sourceRows = std::move(inputs.sourceRows),
       columnMapPtr]() {
        uint64_t ordinal{batchOrdinal};
        velox::common::testutil::TestValue::adjust(
            "facebook::velox::exec::SortBuffer::parallelGather", &ordinal);
        gatherCopy(targetRaw, 0, numRows, sources, sourceRows, *columnMapPtr);
        return std::make_unique<bool>(true);
      });
  try {
    pendingGatherTasks_.push_back(
        PendingGatherTask{
            asyncTask,
            std::move(targetBatch),
            std::move(inputs.pinnedBatches),
            estimatedBytes,
            nullptr,
        });
  } catch (...) {
    asyncTask->close();
    throw;
  }
  inFlightGatherBytes_ += estimatedBytes;
  maxParallelGatherQueueDepth_ =
      std::max(maxParallelGatherQueueDepth_, pendingGatherTasks_.size());
  try {
    spillConfig_->executor->add([asyncTask]() { asyncTask->prepare(); });
    ++numParallelGatherBatches_;
  } catch (...) {
    // Executor rejected submission; run 'asyncTask' inline on the driver thread
    // and clear 'asyncTask' so 'popRawParallelGatherBatch' returns 'output'
    // without attributing driver-thread fallback to 'parallelGatherCpuNanos_'.
    asyncTask->prepare();
    try {
      auto completed = asyncTask->move();
      VELOX_CHECK_NOT_NULL(completed);
    } catch (...) {
      pendingGatherTasks_.back().asyncTask.reset();
      pendingGatherTasks_.back().pinnedSources.clear();
      pendingGatherTasks_.pop_back();
      inFlightGatherBytes_ -= std::min(inFlightGatherBytes_, estimatedBytes);
      throw;
    }
    pendingGatherTasks_.back().asyncTask.reset();
    pendingGatherTasks_.back().pinnedSources.clear();
  }
}

// Pops the front PendingGatherTask in FIFO order, waits for completion if still
// running, and releases pinned source batches on the driver thread.
RowVectorPtr SortBuffer::popRawParallelGatherBatch() {
  VELOX_CHECK(!pendingGatherTasks_.empty());
  PendingGatherTask entry = std::move(pendingGatherTasks_.front());
  pendingGatherTasks_.pop_front();
  inFlightGatherBytes_ -= std::min(inFlightGatherBytes_, entry.estimatedBytes);
  if (entry.asyncTask != nullptr) {
    try {
      auto completed = entry.asyncTask->move();
      VELOX_CHECK_NOT_NULL(completed);
    } catch (...) {
      entry.pinnedSources.clear();
      throw;
    }
    parallelGatherCpuNanos_ += entry.asyncTask->prepareTiming().cpuNanos;
  }
  entry.pinnedSources.clear();
  if (entry.error != nullptr) {
    std::rethrow_exception(entry.error);
  }
  return std::move(entry.output);
}

RowVectorPtr SortBuffer::popNextParallelGatherBatch(vector_size_t targetRows) {
  VELOX_CHECK_GT(targetRows, 0);
  if (pendingOutput_ == nullptr) {
    pendingOutput_ = popRawParallelGatherBatch();
    VELOX_CHECK_NOT_NULL(pendingOutput_);
    pendingOutputOffset_ = 0;
  }

  RowVectorPtr result;
  if (pendingOutputOffset_ == 0 && pendingOutput_->size() == targetRows) {
    // Zero-copy fast path when 'maxOutputRows' is unchanged: 'pendingOutput_'
    // was already reserved and allocated in scheduleParallelGatherBatch().
    result = std::move(pendingOutput_);
  } else {
    // Fallback when caller varies 'maxOutputRows' across calls; only this path
    // allocates a new combined RowVector.
    ensureOutputFits(targetRows);
    result = BaseVector::create<RowVector>(input_, targetRows, pool_);
    vector_size_t copied{0};
    while (copied < targetRows) {
      if (pendingOutput_ == nullptr) {
        if (pendingGatherTasks_.empty()) {
          scheduleParallelGatherBatch(
              static_cast<vector_size_t>(std::min<uint64_t>(
                  numInputRows_ - numDispatchedOutputRows_,
                  targetRows - copied)));
        }
        pendingOutput_ = popRawParallelGatherBatch();
        VELOX_CHECK_NOT_NULL(pendingOutput_);
        pendingOutputOffset_ = 0;
      }
      const vector_size_t take{std::min<vector_size_t>(
          pendingOutput_->size() - pendingOutputOffset_, targetRows - copied)};
      result->copy(pendingOutput_.get(), copied, pendingOutputOffset_, take);
      copied += take;
      pendingOutputOffset_ += take;
      if (pendingOutputOffset_ == pendingOutput_->size()) {
        pendingOutput_.reset();
        pendingOutputOffset_ = 0;
      }
    }
  }

  numOutputRows_ += targetRows;
  if (numOutputRows_ == numInputRows_) {
    recordParallelGatherStats();
  }
  return result;
}

// Flushes accumulated counters once on merge completion to avoid per-batch
// runtime-stat map lookups and keep ~SortBuffer() non-allocating.
void SortBuffer::recordParallelGatherStats() {
  if (numParallelGatherBatches_ > 0) {
    addThreadLocalRuntimeStat(
        kNumParallelGatherBatches,
        RuntimeCounter(
            static_cast<int64_t>(numParallelGatherBatches_),
            RuntimeCounter::Unit::kNone));
    numParallelGatherBatches_ = 0;
  }
  if (parallelGatherCpuNanos_ > 0) {
    addThreadLocalRuntimeStat(
        kParallelGatherCpuNanos,
        RuntimeCounter(
            static_cast<int64_t>(parallelGatherCpuNanos_),
            RuntimeCounter::Unit::kNanos));
    parallelGatherCpuNanos_ = 0;
  }
  if (maxParallelGatherQueueDepth_ > 0) {
    addThreadLocalRuntimeStat(
        kMaxParallelGatherQueueDepth,
        RuntimeCounter(
            static_cast<int64_t>(maxParallelGatherQueueDepth_),
            RuntimeCounter::Unit::kNone));
    maxParallelGatherQueueDepth_ = 0;
  }
}

// Invoked during SortBuffer::spill() memory reclamation: waits for in-flight
// workers and frees pinned source batches in place while keeping gathered
// output (or any deferred worker exception) intact for subsequent getOutput().
void SortBuffer::reclaimPendingGatherMemory() noexcept {
  for (auto& entry : pendingGatherTasks_) {
    if (entry.asyncTask == nullptr) {
      continue;
    }
    try {
      entry.asyncTask->move();
      parallelGatherCpuNanos_ += entry.asyncTask->prepareTiming().cpuNanos;
    } catch (...) {
      entry.error = std::current_exception();
      entry.output.reset();
    }
    entry.asyncTask.reset();
    entry.pinnedSources.clear();
  }
}

void SortBuffer::drainPendingGatherTasks() noexcept {
  // Use AsyncSource::close() to discard unstarted tasks without running them
  // inline while still waiting for any actively executing worker before freeing
  // 'output' and 'pinnedSources'. Kept strictly non-allocating because this
  // runs from ~SortBuffer().
  for (auto& entry : pendingGatherTasks_) {
    if (entry.asyncTask != nullptr) {
      entry.asyncTask->close();
      entry.asyncTask.reset();
    }
    entry.pinnedSources.clear();
  }
  pendingGatherTasks_.clear();
  pendingOutput_.reset();
  pendingOutputOffset_ = 0;
  inFlightGatherBytes_ = 0;
  numParallelGatherBatches_ = 0;
  parallelGatherCpuNanos_ = 0;
  maxParallelGatherQueueDepth_ = 0;
}

void SortBuffer::prepareOutputWithSpill() {
  VELOX_CHECK(hasSpilled());
  if (spillMerger_ != nullptr || numDispatchedOutputRows_ > 0) {
    VELOX_CHECK(spillPartitionSet_.empty());
    return;
  }

  VELOX_CHECK_EQ(spillPartitionSet_.size(), 1);
  numDispatchedOutputRows_ = numOutputRows_;
  spillMerger_ = spillPartitionSet_.begin()->second->createOrderedReader(
      *spillConfig_, pool(), spillStats_);
  spillPartitionSet_.clear();
}
} // namespace facebook::velox::exec
