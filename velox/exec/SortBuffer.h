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

#include <deque>
#include <exception>
#include "velox/exec/ContainerRowSerde.h"
#include "velox/exec/Operator.h"
#include "velox/exec/OperatorUtils.h"
#include "velox/exec/PrefixSort.h"
#include "velox/exec/RowContainer.h"
#include "velox/vector/BaseVector.h"

namespace facebook::velox {
template <typename T>
class AsyncSource;
} // namespace facebook::velox

namespace facebook::velox::exec {
class SortInputSpiller;
class SortOutputSpiller;

/// A utility class to accumulate data inside and output the sorted result.
/// Spilling would be triggered if spilling is enabled and memory usage exceeds
/// limit.
class SortBuffer {
 public:
  SortBuffer(
      const RowTypePtr& input,
      const std::vector<column_index_t>& sortColumnIndices,
      const std::vector<CompareFlags>& sortCompareFlags,
      velox::memory::MemoryPool* pool,
      tsan_atomic<bool>* nonReclaimableSection,
      common::PrefixSortConfig prefixSortConfig,
      const common::SpillConfig* spillConfig = nullptr,
      exec::SpillStats* spillStats = nullptr);

  ~SortBuffer();

  /// The runtime stat with the number of rows that noMoreInput() found
  /// already in sort order, and so output without sorting.
  static constexpr std::string_view kNumPresortedRows{"numPresortedRows"};

  /// Runtime stats for parallel gatherCopy spill merge batches, peak prefetch
  /// queue depth, and off-thread worker CPU time.
  static constexpr std::string_view kNumParallelGatherBatches{
      "numParallelGatherBatches"};
  static constexpr std::string_view kMaxParallelGatherQueueDepth{
      "maxParallelGatherQueueDepth"};
  static constexpr std::string_view kParallelGatherCpuNanos{
      "parallelGatherCpuNanos"};

  void addInput(const VectorPtr& input);

  /// Indicates no more input and triggers either of:
  ///  - In-memory sorting on rows stored in 'data_' if spilling is not enabled.
  ///    Skips the sort if the rows are already in sort order, and then outputs
  ///    rows that tie on the sort columns in input order.
  ///  - Finish spilling and setup the sort merge reader for the un-spilling
  ///  processing for the output.
  void noMoreInput();

  /// Returns the sorted output rows in batch.
  RowVectorPtr getOutput(vector_size_t maxOutputRows);

  /// Indicates if this sort buffer can spill or not.
  bool canSpill() const {
    return spillConfig_ != nullptr;
  }

  /// Invoked to spill all the rows from 'data_'.
  void spill();

  memory::MemoryPool* pool() const {
    return pool_;
  }

  std::optional<uint64_t> estimateOutputRowSize() const;

  /// Returns the row container that holds the accumulated input rows. Used only
  /// for testing the RowContainer's construction (e.g. that the non-spillable
  /// row-pointer index is not enabled).
  const RowContainer* testingData() const {
    return data_.get();
  }

 private:
  // Ensures there is sufficient memory reserved to process 'input'.
  void ensureInputFits(const VectorPtr& input);

  // Reserves memory for output processing. If reservation cannot be increased,
  // spills enough to make output fit.
  void ensureOutputFits(vector_size_t outputBatchSize);

  // Reserves memory for sort. If reservation cannot be increased, spills enough
  // to make output fit.
  void ensureSortFits();

  void updateEstimatedOutputRowSize();

  // Invoked to initialize or reset the reusable output buffer to get output.
  void prepareOutput(vector_size_t outputBatchSize);

  // Invoked to initialize reader to read the spilled data from storage for
  // output processing.
  void prepareOutputWithSpill();

  void getOutputWithoutSpill();

  void getOutputWithSpill();

  // Collected source coordinates and pinned source batches popped from
  // 'spillMerger_' for a single gatherCopy batch.
  struct MergeBatchInputs {
    // Source batch pointer per output row.
    std::vector<const RowVector*> sources;
    // Source row index within 'sources[row]' per output row.
    std::vector<vector_size_t> sourceRows;
    // Distinct spilled source batches kept alive until gatherCopy completes.
    std::vector<RowVectorPtr> pinnedBatches;
    // True for each output column channel that may receive a null value.
    std::vector<bool> columnMayHaveNulls;
    // True if every touched source column is FLAT-encoded without row nulls.
    bool allSourcesFlat{true};
  };

  // Pairs an optional background gatherCopy task ('nullptr' when already
  // complete) with driver-owned output and pinned source vectors so
  // RowVectorPtrs are never captured or destroyed on worker threads.
  struct PendingGatherTask {
    // Async gatherCopy completion handle, or nullptr if already complete.
    std::shared_ptr<AsyncSource<bool>> asyncTask;
    // Gathered output batch ready to return once 'asyncTask' completes.
    RowVectorPtr output;
    // Spilled source batches kept alive until 'asyncTask' completes.
    std::vector<RowVectorPtr> pinnedSources;
    // Estimated output byte footprint accounted in 'inFlightGatherBytes_'.
    uint64_t estimatedBytes{0};
    // Exception captured if 'asyncTask' failed during memory reclamation.
    std::exception_ptr error;
  };

  // Returns true when spilled output merge can dispatch gatherCopy batches in
  // parallel onto 'spillConfig_->executor'.
  bool canParallelGatherMerge() const;

  // Returns true when another gather batch fits within batch-count and byte
  // prefetch limits.
  bool canPrefetchNextGatherBatch() const;

  // Pops 'batchSize' ordered rows from 'spillMerger_' and records their source
  // batches, row indices, and pinning metadata.
  MergeBatchInputs collectMergeBatch(vector_size_t batchSize);

  // Allocates an output batch and dispatches gatherCopy for 'batchSize' rows.
  void scheduleParallelGatherBatch(vector_size_t batchSize);

  // Pops the next completed batch from 'pendingGatherTasks_', releasing pinned
  // source vectors on this thread.
  RowVectorPtr popRawParallelGatherBatch();

  // Returns an output RowVector of exact 'targetRows' from the parallel gather
  // pipeline.
  RowVectorPtr popNextParallelGatherBatch(vector_size_t targetRows);

  // Emits accumulated parallel gather runtime stats onto thread-local operator
  // stats on normal merge completion.
  void recordParallelGatherStats();

  // Waits for in-flight gather tasks during memory reclamation and releases
  // their pinned source vectors while preserving gathered output rows.
  void reclaimPendingGatherMemory() noexcept;

  // Drains and discards all queued gather state on releaseRows() or teardown
  // without allocating.
  void drainPendingGatherTasks() noexcept;

  // Frees the accumulated rows once all of them have been returned as output. A
  // driver closes its operators only after the last one finishes, so a sort
  // that feeds another blocking operator in the same pipeline would otherwise
  // hold its rows until the whole task completes.
  void releaseRows();

  // Spill during input stage.
  void spillInput();

  // Spill during output stage.
  void spillOutput();

  // Finish spill, and we shouldn't get any rows from non-spilled partition as
  // there is only one hash partition for SortBuffer.
  void finishSpill();

  // Returns true if the sort buffer has spilled, regardless of during input or
  // output processing. If spilled() is true, it means the sort buffer is in
  // minimal memory mode and could not be spilled further.
  bool hasSpilled() const;

  const RowTypePtr input_;

  const std::vector<CompareFlags> sortCompareFlags_;

  velox::memory::MemoryPool* const pool_;

  // The flag is passed from the associated operator such as OrderBy or
  // TableWriter to indicate if this sort buffer object is under non-reclaimable
  // execution section or not.
  tsan_atomic<bool>* const nonReclaimableSection_;

  // Configuration settings for prefix-sort.
  const common::PrefixSortConfig prefixSortConfig_;

  const common::SpillConfig* const spillConfig_;

  exec::SpillStats* const spillStats_;

  // The column projection map between 'input_' and 'spillerStoreType_' as sort
  // buffer stores the sort columns first in 'data_'.
  std::vector<IdentityProjection> columnMap_;

  // Indicates no more input. Once it is set, addInput() can't be called on this
  // sort buffer object.
  bool noMoreInput_ = false;

  // The number of received input rows.
  uint64_t numInputRows_ = 0;

  // Used to store the input data in row format.
  std::unique_ptr<RowContainer> data_;

  std::vector<char*, memory::StlAllocator<char*>> sortedRows_;

  // The data type of the rows stored in 'data_' and spilled on disk. The
  // sort key columns are stored first then the non-sorted data columns.
  RowTypePtr spillerStoreType_;

  std::unique_ptr<SortInputSpiller> inputSpiller_;

  std::unique_ptr<SortOutputSpiller> outputSpiller_;

  SpillPartitionSet spillPartitionSet_;

  // Used to merge the sorted runs from in-memory rows and spilled rows on disk.
  std::unique_ptr<TreeOfLosers<SpillMergeStream>> spillMerger_;

  // Records the source rows to copy to 'output_' in order.
  std::vector<const RowVector*> spillSources_;

  std::vector<vector_size_t> spillSourceRows_;

  // Reusable output vector.
  RowVectorPtr output_;

  // Estimated size of a single output row by using the max
  // 'data_->estimateRowSize()' across all accumulated data set.
  std::optional<uint64_t> estimatedOutputRowSize_{};

  // The number of rows that has been returned.
  uint64_t numOutputRows_{0};

  // True if all output columns are scalar types, enabling lock-free parallel
  // gatherCopy into pre-allocated FlatVectors.
  bool allScalarColumns_{true};

  // Number of spilled rows already popped from 'spillMerger_' into
  // 'pendingGatherTasks_' when parallel gather merge is active.
  uint64_t numDispatchedOutputRows_{0};

  // Estimated output bytes currently held by 'pendingGatherTasks_' to cap
  // speculative prefetch memory pressure.
  uint64_t inFlightGatherBytes_{0};

  // Accumulated runtime stats emitted once on merge completion / releaseRows().
  uint64_t nextParallelGatherOrdinal_{0};
  uint64_t numParallelGatherBatches_{0};
  uint64_t parallelGatherCpuNanos_{0};
  size_t maxParallelGatherQueueDepth_{0};

  // Remainder slice when a caller varies 'maxOutputRows' across calls.
  RowVectorPtr pendingOutput_;
  vector_size_t pendingOutputOffset_{0};

  // Queued gatherCopy batches in FIFO output order.
  std::deque<PendingGatherTask> pendingGatherTasks_;
};
} // namespace facebook::velox::exec
