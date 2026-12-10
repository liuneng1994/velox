# Copyright (c) Facebook, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

velox_add_library(
  velox_dwio_parquet_common
  AlpEncoding.cpp
  BloomFilter.cpp
  LevelComparison.cpp
  LevelConversion.cpp
  XxHasher.cpp
  HEADERS
  AlpEncoding.h
  BitStreamUtilsInternal.h
  BloomFilter.h
  Hasher.h
  LevelComparison.h
  LevelConversion.h
  LevelConversionUtil.h
  ParquetConfig.h
  ParquetRuntimeStats.h
  RleEncodingInternal.h
  XxHasher.h
)

# ALP specifies the rounding of two separate floating-point multiplications.
if(VELOX_MONO_LIBRARY)
  set_source_files_properties(
    AlpEncoding.cpp TARGET_DIRECTORY velox PROPERTIES COMPILE_OPTIONS -fno-fast-math
  )
else()
  set_source_files_properties(AlpEncoding.cpp PROPERTIES COMPILE_OPTIONS -fno-fast-math)
endif()

velox_link_libraries(
  velox_dwio_parquet_common
  velox_dwio_parquet_thrift
  velox_type
  velox_dwio_common
  velox_dwio_common_compression
  velox_fastpforlib
  arrow
  fmt::fmt
  Folly::folly
  Snappy::snappy
  zstd::zstd
)
