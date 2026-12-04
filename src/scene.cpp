/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cinttypes>
#include <cstring>
#include <random>

#include <meshoptimizer.h>
#include <nvutils/logger.hpp>
#include <nvutils/parallel_work.hpp>
#include <nvutils/timers.hpp>
#include <fmt/format.h>
#include <nvutils/file_operations.hpp>
#include <nvutils/hash_operations.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/ext/scalar_constants.hpp>

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <sys/resource.h>
#include <unistd.h>
#endif

#include "scene.hpp"
#include "threadlocal_arena.hpp"


namespace lodclusters {

ProcessMemoryUsage getProcessMemoryUsage()
{
  ProcessMemoryUsage usage;

#if defined(_WIN32)
  PROCESS_MEMORY_COUNTERS counters{};
  if(GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters)))
  {
    usage.workingSet     = counters.WorkingSetSize;
    usage.peakWorkingSet = counters.PeakWorkingSetSize;
    // pagefile/commit charge excludes read-only mapped file pages (e.g. mmap'd gltf buffers),
    // so it better reflects actual heap/arena allocations than the working set does
    usage.privateCommit     = counters.PagefileUsage;
    usage.peakPrivateCommit = counters.PeakPagefileUsage;
  }
#elif defined(__linux__)
  struct rusage ru{};
  if(getrusage(RUSAGE_SELF, &ru) == 0)
  {
    // ru_maxrss is in KB on Linux
    usage.peakWorkingSet = uint64_t(ru.ru_maxrss) * 1024;
  }
  // resident and shared are in pages, private is what commit charge is on windows
  if(FILE* f = fopen("/proc/self/statm", "r"))
  {
    uint64_t total = 0, resident = 0, shared = 0;
    if(fscanf(f, "%" SCNu64 " %" SCNu64 " %" SCNu64, &total, &resident, &shared) == 3)
    {
      uint64_t pageSize   = uint64_t(sysconf(_SC_PAGESIZE));
      usage.workingSet    = resident * pageSize;
      usage.privateCommit = (resident - std::min(resident, shared)) * pageSize;
    }
    fclose(f);
  }
#endif

  return usage;
}

// total and currently available physical memory in bytes, zero if unsupported
static void getSystemMemory(uint64_t& total, uint64_t& available)
{
  total     = 0;
  available = 0;

#if defined(_WIN32)
  MEMORYSTATUSEX status{};
  status.dwLength = sizeof(status);
  if(GlobalMemoryStatusEx(&status))
  {
    total     = status.ullTotalPhys;
    available = status.ullAvailPhys;
  }
#elif defined(__linux__)
  // MemAvailable accounts for reclaimable page cache, unlike _SC_AVPHYS_PAGES
  if(FILE* f = fopen("/proc/meminfo", "r"))
  {
    char     line[256];
    uint64_t valueKB = 0;
    while(fgets(line, sizeof(line), f))
    {
      if(sscanf(line, "MemTotal: %" SCNu64 " kB", &valueKB) == 1)
        total = valueKB * 1024;
      else if(sscanf(line, "MemAvailable: %" SCNu64 " kB", &valueKB) == 1)
        available = valueKB * 1024;
    }
    fclose(f);
  }
#endif
}

uint64_t Scene::ProcessingInfo::estimateGeometryProcessingBytes(uint64_t triangleCount)
{
  // Rough model of the transient peak of `loadGeometryGLTF` + `buildGeometryLod`:
  // the input positions/attributes/indices, the resulting groupData, and the
  // clodBuild scratch (which dominates and is several times the input).
  // Measured across test scenes this lands around 128 bytes per input triangle.
  const uint64_t bytesPerTriangle = 128;
  return triangleCount * bytesPerTriangle;
}

void Scene::ProcessingInfo::setupMemoryBudget(int budgetGiB)
{
  uint64_t total     = 0;
  uint64_t available = 0;
  getSystemMemory(total, available);

  uint64_t budget = 0;

  if(budgetGiB > 0)
  {
    budget = uint64_t(budgetGiB) * 1024 * 1024 * 1024;
  }
  else if(total)
  {
    // 0 is automatic, negative is an explicit percentage.
    // Percentage is of installed memory, so the budget doesn't silently vary with
    // whatever else currently runs, matching how the VRAM budgets treat the heap size.
    double percentage = budgetGiB < 0 ? double(-budgetGiB) : 60.0;
    budget            = uint64_t(double(total) * percentage / 100.0);

    // but never plan beyond what is actually there right now
    if(available)
    {
      budget = std::min(budget, uint64_t(double(available) * 0.9));
    }
  }

  memoryBudget.budgetBytes = budget;

  if(budget)
  {
    LOGI("... processing memory budget: %.1f MB (%.1f MB installed, %.1f MB available)\n",
         double(budget) / (1024.0 * 1024.0), double(total) / (1024.0 * 1024.0), double(available) / (1024.0 * 1024.0));
  }
  else
  {
    LOGI("... processing memory budget: unlimited\n");
  }
}

void Scene::ProcessingInfo::MemoryBudget::acquire(uint64_t bytes)
{
  if(!budgetBytes)
    return;

  std::unique_lock lock(mutex);

  // always let at least one geometry through, otherwise a geometry bigger than the
  // entire budget would deadlock
  if(inFlightCount && inFlightBytes + bytes > budgetBytes)
  {
    waitCount++;
    condition.wait(lock, [&]() { return !inFlightCount || inFlightBytes + bytes <= budgetBytes; });
  }

  inFlightBytes += bytes;
  inFlightCount++;

  peakInFlightBytes = std::max(peakInFlightBytes, inFlightBytes);
  peakInFlightCount = std::max(peakInFlightCount, inFlightCount);
}

void Scene::ProcessingInfo::MemoryBudget::release(uint64_t bytes)
{
  if(!budgetBytes)
    return;

  {
    std::lock_guard lock(mutex);
    inFlightBytes -= bytes;
    inFlightCount--;
  }
  condition.notify_all();
}

void Scene::ProcessingInfo::init(float processingThreadsPct)
{
  numPoolThreadsOriginal = uint32_t(nvutils::get_thread_pool().get_thread_count());

  numPoolThreads = numPoolThreadsOriginal;
  if(processingThreadsPct > 0.0f && processingThreadsPct < 1.0f)
  {
    numPoolThreads = std::min(numPoolThreads, std::max(1u, uint32_t(ceilf(float(numPoolThreads) * processingThreadsPct))));

    if(numPoolThreads != numPoolThreadsOriginal)
      nvutils::get_thread_pool().reset(numPoolThreads);
  }
}

void Scene::ProcessingInfo::setupParallelism(size_t geometryCount_)
{
  geometryCount   = geometryCount_;
  numOuterThreads = numPoolThreads;
}

void Scene::ProcessingInfo::setupCompressedGltf(size_t bufferViewCount)
{
  bufferViewUsers.resize(bufferViewCount, {0});
  bufferViewLocks.resize(bufferViewCount, {0});
}

void Scene::ProcessingInfo::logBegin(uint64_t totalTriangleCount)
{
  LOGI("... geometry load & processing: geometries %" PRIu64 ", threads %d\n", geometryCount, numOuterThreads);

  // baseline before any geometry work, so the processing cost can be told apart
  // from what parsing / buffer loading already committed
  ProcessMemoryUsage usage = getProcessMemoryUsage();
  LOGI("... memory at start: %.1f MB commit, %.1f MB working set\n", double(usage.privateCommit) / (1024.0 * 1024.0),
       double(usage.workingSet) / (1024.0 * 1024.0));

  startTime = clock.getMicroseconds();

  triangleCount               = totalTriangleCount;
  progressTrianglesCompleted  = 0;
  progressGeometriesCompleted = 0;
  invalidGeometries           = 0;
  progressLastPercentage      = 0;
}

uint64_t Scene::ProcessingInfo::logCompletedGeometry(uint64_t geometryTriangleCount)
{
  std::lock_guard lock(progressMutex);

  progressGeometriesCompleted++;
  progressTrianglesCompleted += geometryTriangleCount;

  uint32_t percentage;
  if(!triangleCount)
  {
    percentage = uint32_t(double(progressGeometriesCompleted * 100) / double(geometryCount));
  }
  else
  {
    percentage = uint32_t((double(progressTrianglesCompleted) * 100) / double(triangleCount));
  }

  // statistics
  const uint32_t precentageGranularity = 5;
  uint32_t       percentageSnapped     = (percentage / precentageGranularity) * precentageGranularity;

  if(percentageSnapped > progressLastPercentage)
  {
    progressLastPercentage = percentageSnapped;

    // logging commit alongside the arena shows whether the peak is in-flight data
    // (sawtooth) or something that accumulates and is never given back (monotonic)
    ProcessMemoryUsage usage = getProcessMemoryUsage();
    LOGI("... geometry load & processing: %3d%%, meshopt arena %.1f MB reserved, %.1f MB commit, %.1f MB working set\n",
         percentageSnapped, double(threadLocalArenaReservedBytes()) / (1024.0 * 1024.0),
         double(usage.privateCommit) / (1024.0 * 1024.0), double(usage.workingSet) / (1024.0 * 1024.0));
  }

  // same unit as the percentage logged above, so the ui progress matches the log
  return triangleCount ? progressTrianglesCompleted : progressGeometriesCompleted;
}

void Scene::ProcessingInfo::logEnd()
{
  double endTime = clock.getMicroseconds();

  LOGI("... geometry load & processing: %f milliseconds\n", (endTime - startTime) / 1000.0f);
  LOGI("... meshopt arena: %.1f MB reserved peak, %.1f MB retained\n",
       double(threadLocalArenaPeakReservedBytes()) / (1024.0 * 1024.0),
       double(threadLocalArenaReservedBytes()) / (1024.0 * 1024.0));
  ProcessMemoryUsage usage = getProcessMemoryUsage();
  LOGI("... peak working set: %.1f MB (now %.1f MB)\n", double(usage.peakWorkingSet) / (1024.0 * 1024.0),
       double(usage.workingSet) / (1024.0 * 1024.0));
  if(usage.peakPrivateCommit)
  {
    LOGI("... peak commit (private): %.1f MB (now %.1f MB)\n", double(usage.peakPrivateCommit) / (1024.0 * 1024.0),
         double(usage.privateCommit) / (1024.0 * 1024.0));
  }
  else
  {
    // linux has no peak equivalent to the commit charge
    LOGI("... peak commit (private): n/a (now %.1f MB)\n", double(usage.privateCommit) / (1024.0 * 1024.0));
  }

  if(memoryBudget.budgetBytes)
  {
    LOGI("... processing memory budget: %.1f MB peak in-flight, %u geometries peak, %u throttled\n",
         double(memoryBudget.peakInFlightBytes) / (1024.0 * 1024.0), memoryBudget.peakInFlightCount, memoryBudget.waitCount);
  }

  // can be zero if loaded from cache
  if(stats.groups)
  {
    LOGI("Group Data Stats\n");
    LOGI("Groups:                  %12" PRIu64 "\n", (uint64_t)stats.groups);
    LOGI("Clusters:                %12" PRIu64 "\n", (uint64_t)stats.clusters);
    LOGI("Multi-Material Clusters: %12" PRIu64 "\n", (uint64_t)stats.multiMaterialClusters);
    LOGI("Vertices:                %12" PRIu64 "\n", (uint64_t)stats.vertices);
    LOGI("Group Unique Verts:      %12" PRIu64 "\n", (uint64_t)stats.groupUniqueVertices);
    LOGI("Group Header Bytes:      %12" PRIu64 "\n", (uint64_t)stats.groupHeaderBytes);
    LOGI("Cluster Header Bytes:    %12" PRIu64 "\n", (uint64_t)stats.clusterHeaderBytes);
    LOGI("Cluster BBox Bytes:      %12" PRIu64 "\n", (uint64_t)stats.clusterBboxBytes);
    LOGI("Cluster GGrp Bytes:      %12" PRIu64 "\n", (uint64_t)stats.clusterGenBytes);
    LOGI("Triangle Index Bytes:    %12" PRIu64 "\n", (uint64_t)stats.triangleIndexBytes);
    LOGI("Triangle Data Bytes:     %12" PRIu64 "\n", (uint64_t)stats.triangleDataBytes);
    LOGI("Vertex All Bytes:        %12" PRIu64 "\n",
         (uint64_t)(stats.vertexPosBytes + stats.vertexNrmBytes + stats.vertexTexCoordBytes));
    LOGI("Vertex Pos Bytes:        %12" PRIu64 "\n", (uint64_t)stats.vertexPosBytes);
    LOGI("Vertex TexCrd Bytes:     %12" PRIu64 "\n", (uint64_t)stats.vertexTexCoordBytes);
    LOGI("Vertex N&T Bytes:        %12" PRIu64 "\n", (uint64_t)stats.vertexNrmBytes);
    LOGI("Vertex Comp Bytes:       %12" PRIu64 "\n", (uint64_t)stats.vertexCompressedBytes);
    LOGI("Triangle Comp Bytes:     %12" PRIu64 "\n", (uint64_t)stats.triangleCompressedBytes);
    LOGI("\n");
  }
}

void Scene::ProcessingInfo::deinit()
{
  if(numPoolThreads != numPoolThreadsOriginal)
    nvutils::get_thread_pool().reset(numPoolThreadsOriginal);
}

void Scene::fillGroupRuntimeData(const GroupInfo&       srcGroupInfo,
                                 const GroupView&       srcGroupView,
                                 uint32_t               groupID,
                                 uint32_t               groupResidentID,
                                 uint32_t               clusterResidentID,
                                 void*                  dst,
                                 size_t                 dstSize,
                                 std::vector<uint32_t>& scratch)
{
  GroupInfo dstGroupInfo = srcGroupInfo;
  if(srcGroupInfo.uncompressedSizeBytes)
  {
    decompressGroup(srcGroupInfo, srcGroupView, dst, dstSize, scratch);

    dstGroupInfo.sizeBytes         = dstGroupInfo.uncompressedSizeBytes;
    dstGroupInfo.vertexDataCount   = dstGroupInfo.uncompressedVertexDataCount;
    dstGroupInfo.triangleDataCount = srcGroupInfo.getRuntimeTriangleDataCount();
  }
  else
  {
    assert(srcGroupView.rawSize <= dstSize);
    memcpy(dst, srcGroupView.raw, srcGroupView.rawSize);
  }

  // final patching
  {
    GroupStorage groupStorage(dst, dstGroupInfo);
    groupStorage.group->residentID        = groupResidentID;
    groupStorage.group->clusterResidentID = clusterResidentID;
  }
}

Scene::Result Scene::init(const std::filesystem::path& filePath,
                          const SceneConfig&           config,
                          const SceneLoaderConfig&     loaderConfig,
                          const std::string&           cacheSuffix,
                          bool                         skipCache)
{
  *this = {};

  m_filePath             = filePath;
  m_config               = config;
  m_loaderConfig         = loaderConfig;
  m_loadedFromCache      = false;
  m_cacheFilePath        = filePath;
  m_cachePartialFilePath = filePath;
  m_cacheFileSize        = 0;
  m_cacheSuffix          = cacheSuffix;

  std::string oldExtension = filePath.extension().string();
  m_cacheFilePath.replace_extension(oldExtension + cacheSuffix);
  m_cachePartialFilePath.replace_extension(oldExtension + cacheSuffix + "_partial");

  if(!skipCache && !m_loaderConfig.processingOnly && m_loaderConfig.autoLoadCache)
  {
    openCache();
  }

  ProcessingInfo processingInfo;
  processingInfo.init(m_loaderConfig.processingThreadsPct);

  Result loadResult = loadGLTF(processingInfo, filePath);
  if(loadResult == SCENE_RESULT_NEEDS_PREPROCESS || loadResult == SCENE_RESULT_CACHE_INVALID)
  {
    LOGI("Scene::init large scene or invalid cache detected\n  using dedicated preprocess pass\n");
    closeCache();

    // The failed pass left this Scene half-populated (push_back accumulators,
    // partial per-geometry storage, plus m_config which openCache overwrote
    // from the mismatched cache). Reset to a clean slate before retrying and
    // restore just the inputs, using the original `config` parameter rather
    // than the clobbered m_config.
    auto savedFilePath             = std::move(m_filePath);
    auto savedCacheFilePath        = std::move(m_cacheFilePath);
    auto savedCachePartialFilePath = std::move(m_cachePartialFilePath);
    auto savedCacheSuffix          = std::move(m_cacheSuffix);
    auto savedLoaderConfig         = m_loaderConfig;

    *this = {};

    m_filePath             = std::move(savedFilePath);
    m_cacheFilePath        = std::move(savedCacheFilePath);
    m_cachePartialFilePath = std::move(savedCachePartialFilePath);
    m_cacheSuffix          = std::move(savedCacheSuffix);
    m_config               = config;
    m_loaderConfig         = savedLoaderConfig;

    m_loaderConfig.processingOnly = true;
    loadResult                    = loadGLTF(processingInfo, filePath);
    m_loaderConfig.processingOnly = false;
    if(loadResult == SCENE_RESULT_PREPROCESS_COMPLETED)
    {
      openCache();
      loadResult = loadGLTF(processingInfo, filePath);
    }
  }

  processingInfo.deinit();

  if(loadResult != SCENE_RESULT_SUCCESS)
  {
    closeCache();

    return loadResult;
  }

  if(m_loadedFromCache)
  {
    m_cacheFileView.getHistograms(m_histograms);
  }

  m_originalInstanceCount = m_instances.size();
  m_originalGeometryCount = m_geometryViews.size();
  m_activeToOriginal.resize(m_originalGeometryCount);
  m_activeInstanceFactor.assign(m_originalGeometryCount, 1);
  for(size_t i = 0; i < m_originalGeometryCount; i++)
    m_activeToOriginal[i] = uint32_t(i);

  computeInstanceBBoxes();
  m_gridBbox = m_bbox;

  glm::vec3 modelExtent = m_bbox.hi - m_bbox.lo;
  m_isBig = modelExtent.y < 0.15f * std::max(modelExtent.x, modelExtent.z) && m_originalInstanceCount > 1024;

  for(auto& geometry : m_geometryViews)
  {
    m_hiPerGeometryTriangles = std::max(m_hiPerGeometryTriangles, geometry.hiTriangleCount);
    m_hiPerGeometryVertices  = std::max(m_hiPerGeometryVertices, geometry.hiVerticesCount);
    m_hiPerGeometryClusters  = std::max(m_hiPerGeometryClusters, geometry.hiClustersCount);
    m_hiPerGeometryGroups = std::max(m_hiPerGeometryGroups, geometry.lodLevels.empty() ? 0 : geometry.lodLevels[0].groupCount);

    m_maxPerGeometryTriangles = std::max(m_maxPerGeometryTriangles, geometry.totalTriangleCount);
    m_maxPerGeometryVertices  = std::max(m_maxPerGeometryVertices, geometry.totalVerticesCount);
    m_maxPerGeometryClusters  = std::max(m_maxPerGeometryClusters, geometry.totalClustersCount);
    m_maxPerGeometryGroups    = std::max(m_maxPerGeometryGroups, uint32_t(geometry.groupInfos.size()));
    m_maxClusterVertices      = std::max(m_maxClusterVertices, geometry.clusterMaxVerticesCount);
    m_maxClusterTriangles     = std::max(m_maxClusterTriangles, geometry.clusterMaxTrianglesCount);
    m_maxLodLevelsCount       = std::max(m_maxLodLevelsCount, geometry.lodLevelsCount);

    m_hiTrianglesCount += geometry.hiTriangleCount;
    m_hiClustersCount += geometry.hiClustersCount;
    m_totalClustersCount += geometry.totalClustersCount;
    m_totalTrianglesCount += geometry.totalTriangleCount;
    m_totalVerticesCount += geometry.totalVerticesCount;
  }
  for(size_t i = 0; i < m_instances.size(); i++)
  {
    const GeometryView& geometry = m_geometryViews[m_instances[i].geometryID];
    m_hiTrianglesCountInstanced += geometry.hiTriangleCount;
    m_hiClustersCountInstanced += geometry.hiClustersCount;
  }

  // e.g. a cache of the removed 256 triangle clusters
  if(m_maxClusterTriangles > (1u << PACKED_TRIANGLE_BITS))
  {
    LOGE("clusters have %d triangles, at most %d are supported\n", m_maxClusterTriangles, 1 << PACKED_TRIANGLE_BITS);
    closeCache();
    return SCENE_RESULT_ERROR;
  }

  {
    // estimate depth of lod tree based on highest detail group count
    uint32_t hiGroups   = m_hiPerGeometryGroups;
    uint32_t hiNodes    = (hiGroups + m_config.preferredNodeWidth - 1) / m_config.preferredNodeWidth;
    uint32_t rootPasses = 0;

    m_maxNodeTreeDepth = 1;
    while(hiNodes)
    {
      hiNodes = (hiNodes + m_config.preferredNodeWidth - 1) / m_config.preferredNodeWidth;
      m_maxNodeTreeDepth++;
      if(hiNodes == 1)
        break;
    }
    // lod tree to root
    m_maxNodeTreeDepth++;
  }


  LOGI("geometries: %zu (instances: %zu)\n", m_originalGeometryCount, m_originalInstanceCount);
  LOGI("material sets: %zu (render materials: %zu)\n", m_instanceMaterialSets.size(), m_instanceMaterialSetData.size());
  LOGI("cluster triangles: %d\n", m_config.clusterTriangles);
  LOGI("cluster vertices: %d\n", m_config.clusterTriangles);
  LOGI("cluster group: %d\n", m_config.clusterGroupSize);
  LOGI("clusters:  %" PRIu64 "\n", m_totalClustersCount);
  LOGI("triangles: %" PRIu64 "\n", m_totalTrianglesCount);
  LOGI("triangles/cluster: %.2f\n", double(m_totalTrianglesCount) / double(m_totalClustersCount));
  LOGI("vertices: %" PRIu64 "\n", m_totalVerticesCount);
  LOGI("vertices/cluster: %.2f\n", double(m_totalVerticesCount) / double(m_totalClustersCount));
  LOGI("hi clusters:  %" PRIu64 "\n", m_hiClustersCount);
  LOGI("hi triangles: %" PRIu64 "\n", m_hiTrianglesCount);
  LOGI("hi triangles/cluster: %.2f\n", double(m_hiTrianglesCount) / double(m_hiClustersCount));
  LOGI("max geo clusters:  %d\n", m_maxPerGeometryClusters);
  LOGI("max geo groups: %d\n", m_maxPerGeometryGroups);

  if(!m_loadedFromCache)
  {
    saveCache();
  }

  if(m_loadedFromCache && !m_loaderConfig.memoryMappedCache)
  {
    // everything was loaded into system memory,
    // close file mappings
    closeCache();
  }

  return loadResult;
}

void Scene::deinit()
{
  *this = {};
}

void Scene::updateSceneGrid(const SceneGridConfig& gridConfig)
{
  m_gridConfig = gridConfig;

  size_t copiesCount = std::max(1u, gridConfig.numCopies);

  size_t numOldCopies = m_instances.size() / m_originalInstanceCount;

  m_instances.resize(m_originalInstanceCount * copiesCount);

  // geometry sets in total, including the original. Which copies get a unique set
  // is random (own rng, so the grid placement is unaffected), all other copies keep the original set.
  float uniqueFraction = std::clamp(gridConfig.uniqueGeometries, 0.0f, 1.0f);
  size_t uniqueSets = std::clamp(size_t(std::lround(double(uniqueFraction) * double(copiesCount))), size_t(1), copiesCount);

  m_activeToOriginal.resize(m_originalGeometryCount * uniqueSets);
  m_activeInstanceFactor.assign(m_activeToOriginal.size(), 0);
  for(size_t i = 0; i < m_activeToOriginal.size(); i++)
    m_activeToOriginal[i] = uint32_t(i % m_originalGeometryCount);

  std::vector<size_t> copySets(copiesCount, 0);
  {
    std::vector<size_t> candidates(copiesCount - 1);
    for(size_t i = 0; i < candidates.size(); i++)
      candidates[i] = i + 1;
    std::default_random_engine uniqueRng(1337);
    std::shuffle(candidates.begin(), candidates.end(), uniqueRng);
    candidates.resize(uniqueSets - 1);
    std::sort(candidates.begin(), candidates.end());
    for(size_t i = 0; i < candidates.size(); i++)
      copySets[candidates[i]] = i + 1;
  }

  for(size_t copy = 0; copy < copiesCount; copy++)
  {
    for(size_t i = 0; i < m_originalGeometryCount; i++)
      m_activeInstanceFactor[copySets[copy] * m_originalGeometryCount + i]++;
  }

  std::default_random_engine            rng(2342);
  std::uniform_real_distribution<float> randomUnorm(0.0f, 1.0f);

  uint32_t axis    = gridConfig.gridBits;
  size_t   sq      = 1;
  int      numAxis = 0;
  if(!axis)
    axis = 3;

  for(int i = 0; i < 3; i++)
  {
    numAxis += (axis & (1 << i)) ? 1 : 0;
  }

  switch(numAxis)
  {
    case 1:
      sq = copiesCount;
      break;
    case 2:
      while(sq * sq < copiesCount)
      {
        sq++;
      }
      break;
    case 3:
      while(sq * sq * sq < copiesCount)
      {
        sq++;
      }
      break;
  }


  size_t lastCopyIndex = 0;

  glm::vec3 modelExtent = (m_bbox.hi - m_bbox.lo);
  glm::vec3 modelCenter = (m_bbox.hi + m_bbox.lo) * 0.5f;
  float     modelSize   = glm::length(modelExtent);
  glm::vec3 gridShift;
  glm::mat4 gridRotMatrix;

  for(size_t copyIndex = 1; copyIndex < copiesCount; copyIndex++)
  {
    gridShift = gridConfig.refShift * modelExtent;
    size_t c  = copyIndex;

    float u = 0;
    float v = 0;
    float w = 0;

    switch(numAxis)
    {
      case 1:
        u = float(c);
        break;
      case 2:
        u = float(c % sq);
        v = float(c / sq);
        break;
      case 3:
        u = float(c % sq);
        v = float((c / sq) % sq);
        w = float(c / (sq * sq));
        break;
    }

    float use = u;

    if(axis & (1 << 0))
    {
      gridShift.x *= -use;
      if(numAxis > 1)
        use = v;
    }
    else
    {
      gridShift.x = 0;
    }

    if(axis & (1 << 1))
    {
      gridShift.y *= use;
      if(numAxis > 2)
        use = w;
      else if(numAxis > 1)
        use = v;
    }
    else
    {
      gridShift.y = 0;
    }

    if(axis & (1 << 2))
    {
      gridShift.z *= -use;
    }
    else
    {
      gridShift.z = 0;
    }

    glm::mat4 scaleMatrix = glm::mat4(1.0f);

    if(gridConfig.minScale != 1.0f || gridConfig.maxScale != 1.0f)
    {
      float scale = glm::mix(gridConfig.minScale, gridConfig.maxScale, randomUnorm(rng));
      scaleMatrix = glm::scale(scaleMatrix, glm::vec3(scale));

      if(scale < 1.0f)
      {
        gridShift.y += modelSize * (1.0f - scale);
      }
      else
      {
        gridShift.y -= modelSize * (scale - 1.0f);
      }
    }

    if(axis & (8 | 16 | 32))
    {
      glm::vec3 mask    = {axis & 8 ? 1.0f : 0.0f, axis & 16 ? 1.0f : 0.0f, axis & 32 ? 1.0f : 0.0f};
      glm::vec3 gridDir = glm::vec3(randomUnorm(rng), randomUnorm(rng), randomUnorm(rng));
      gridDir           = glm::max(gridDir * mask, mask * 0.00001f);
      float gridAngle   = randomUnorm(rng) * 360.0f;
      gridDir           = glm::normalize(gridDir);

      // snap angle
      if(gridConfig.snapAngle > 0.0)
      {
        float remainder = std::fmod(gridAngle, gridConfig.snapAngle);
        gridAngle       = gridAngle - remainder;
      }

      // to radians
      gridAngle = gridAngle * glm::pi<float>() / 180.0f;

      gridRotMatrix = glm::rotate(glm::mat4(1), gridAngle, gridDir);
    }

    for(size_t i = 0; i < m_originalInstanceCount; i++)
    {
      Instance& instance = m_instances[i + copyIndex * m_originalInstanceCount];
      // copy state from reference
      instance = m_instances[i];

      // apply the copy's set of geometryIDs to this set of instances
      instance.geometryID += uint32_t(copySets[c] * m_originalGeometryCount);

      // modify matrix for the grid
      glm::mat4 worldMatrix = m_instances[i].matrix;
      glm::vec3 translation = worldMatrix[3];
      worldMatrix[3]        = glm::vec4(translation - modelCenter, 1.f);

      worldMatrix = scaleMatrix * worldMatrix;

      if(axis & (8 | 16 | 32))
      {
        worldMatrix = gridRotMatrix * worldMatrix;
      }
      translation    = worldMatrix[3];
      worldMatrix[3] = glm::vec4(translation + modelCenter + gridShift, 1.f);

      instance.matrix = worldMatrix;
    }
  }

  m_gridBbox = m_bbox;
  computeInstanceBBoxes();
  std::swap(m_gridBbox, m_bbox);

  // the instances changed in place, the partitions must be rebuilt
  m_instancePartitions.clear();
}

void Scene::computeInstanceBBoxes()
{
  m_bbox = {{FLT_MAX, FLT_MAX, FLT_MAX}, {-FLT_MAX, -FLT_MAX, -FLT_MAX}, 0, 0};

  for(size_t i = 0; i < m_instances.size(); i++)
  {
    Instance& instance = m_instances[i];

    instance.bbox = getInstanceWorldBBox(instance);

    m_bbox.lo = glm::min(m_bbox.lo, instance.bbox.lo);
    m_bbox.hi = glm::max(m_bbox.hi, instance.bbox.hi);
  }
}

shaderio::BBox Scene::getInstanceWorldBBox(const Instance& instance) const
{
  shaderio::BBox bbox = {{FLT_MAX, FLT_MAX, FLT_MAX}, {-FLT_MAX, -FLT_MAX, -FLT_MAX}, 0, 0};

  const KDopHull& hull = getActiveGeometryHull(instance.geometryID);

  if(hull.vertexCount)
  {
    for(uint32_t v = 0; v < hull.vertexCount; v++)
    {
      glm::vec3 corner = instance.matrix * glm::vec4(hull.vertices[v], 1.0f);

      bbox.lo = glm::min(bbox.lo, corner);
      bbox.hi = glm::max(bbox.hi, corner);
    }
  }
  else
  {
    // no hull, for example a geometry that was skipped during processing
    const GeometryView& geometry = getActiveGeometry(instance.geometryID);

    for(uint32_t v = 0; v < 8; v++)
    {
      glm::bvec3 weight((v & 1) != 0, (v & 2) != 0, (v & 4) != 0);
      glm::vec3  corner = glm::mix(geometry.bbox.lo, geometry.bbox.hi, weight);

      corner = instance.matrix * glm::vec4(corner, 1.0f);

      bbox.lo = glm::min(bbox.lo, corner);
      bbox.hi = glm::max(bbox.hi, corner);
    }
  }

  return bbox;
}

void Scene::processGeometry(ProcessingInfo& processingInfo, size_t geometryIndex, bool isCached)
{
  GeometryStorage& geometryStorage = m_geometryStorages[geometryIndex];
  GeometryView&    geometryView    = m_geometryViews[geometryIndex];

  bool viewFromStorage = true;

  if(isCached)
  {
    if(m_loaderConfig.memoryMappedCache)
    {
      m_cacheFileView.getGeometryView(geometryView, geometryIndex);

      viewFromStorage = false;
    }
    else
    {
      loadCachedGeometry(geometryStorage, geometryIndex);
    }
  }
  else
  {
    if(geometryStorage.triangles.empty())
    {
      geometryStorage = {};
    }
    else
    {
      // for cache file
      // The dedup might change the vertex count of the mesh, but for the cache file
      // comparison we actually want to use the original vertex count
      geometryStorage.lodInfo.inputTriangleCount       = geometryStorage.triangles.size();
      geometryStorage.lodInfo.inputVertexCount         = geometryStorage.vertexPositions.size();
      geometryStorage.lodInfo.inputTriangleIndicesHash = 0;
      geometryStorage.lodInfo.inputVerticesHash        = 0;

      size_t originalVertexCount = geometryStorage.vertexPositions.size();

      // some exports give us independent triangles, clean those up
      if(geometryStorage.vertexPositions.size() >= (geometryStorage.triangles.size() + geometryStorage.triangles.size() / 2))
      {
        buildGeometryDedupVertices(processingInfo, geometryStorage);
      }

      buildGeometryLod(processingInfo, geometryStorage);
    }
  }

  if(viewFromStorage)
  {
    (GeometryBase&)geometryView = geometryStorage;

    geometryView.groupData           = geometryStorage.groupData;
    geometryView.groupInfos          = geometryStorage.groupInfos;
    geometryView.groupOverlapInfos   = geometryStorage.groupOverlapInfos;
    geometryView.groupOverlapEntries = geometryStorage.groupOverlapEntries;
    geometryView.lodLevels           = geometryStorage.lodLevels;
    geometryView.lodNodes            = geometryStorage.lodNodes;
    geometryView.lodNodeBboxes       = geometryStorage.lodNodeBboxes;
    geometryView.localMaterialIDs    = geometryStorage.localMaterialIDs;
  }

  // always reset
  geometryView.instanceReferenceCount = 0;

  // the shaders index the lod level roots directly, see `LOD_LEVEL_NODE_OFFSET`
  if(!geometryView.lodNodes.empty())
  {
    const shaderio::NodeRange& root = geometryView.lodNodes[0].nodeRange;
    if(geometryView.lodNodes.size() < LOD_LEVEL_NODE_OFFSET + geometryView.lodLevelsCount || root.isGroup
       || root.childOffset != LOD_LEVEL_NODE_OFFSET || root.childCountMinusOne + 1 != geometryView.lodLevelsCount)
    {
      LOGE("geometry %zu: the lod root node does not list the lod levels as its children\n", geometryIndex);
      processingInfo.invalidGeometries++;
    }
  }

  // derived rather than cached, so changing the extraction costs no `geoVersion` bump
  kdopBuildHull(m_geometryHulls[geometryIndex], geometryView.kdop, geometryView.bbox.lo, geometryView.bbox.hi);

  if(m_processingOnlyFile)
  {
    saveProcessingOnly(processingInfo, geometryIndex);
  }
}

void Scene::computeLodBboxes_recursive(GeometryStorage& geometry, size_t i)
{
  const shaderio::Node& node = geometry.lodNodes[i];
  shaderio::BBox&       bbox = geometry.lodNodeBboxes[i];

  bbox = {{FLT_MAX, FLT_MAX, FLT_MAX}, {-FLT_MAX, -FLT_MAX, -FLT_MAX}, 0.0f, 0.0f};

  if(node.groupRange.isGroup)
  {
    GroupInfo groupInfo = geometry.groupInfos[node.groupRange.groupIndex];
    GroupView groupView(geometry.groupData, groupInfo);

    for(uint32_t c = 0; c < groupInfo.clusterCount; c++)
    {
      bbox.lo = glm::min(bbox.lo, groupView.clusterBboxes[c].lo);
      bbox.hi = glm::max(bbox.hi, groupView.clusterBboxes[c].hi);
    }
  }
  else
  {
    ((std::atomic_uint32_t&)m_histograms.nodeChildren[node.nodeRange.childCountMinusOne + 1])++;

    for(uint32_t n = 0; n <= node.nodeRange.childCountMinusOne; n++)
    {
      computeLodBboxes_recursive(geometry, node.nodeRange.childOffset + n);
    }

    for(uint32_t n = 0; n <= node.nodeRange.childCountMinusOne; n++)
    {
      bbox.lo = glm::min(bbox.lo, geometry.lodNodeBboxes[node.nodeRange.childOffset + n].lo);
      bbox.hi = glm::max(bbox.hi, geometry.lodNodeBboxes[node.nodeRange.childOffset + n].hi);
    }
  }
}

struct HashVertexRange
{
  uint32_t offset = 0;
  uint32_t count  = 0;
};

static_assert(std::atomic_uint32_t::is_always_lock_free && sizeof(std::atomic_uint32_t) == sizeof(uint32_t));

void Scene::buildGeometryDedupVertices(ProcessingInfo& processingInfo, GeometryStorage& geometry)
{
  std::vector<uint32_t> remap(geometry.vertexPositions.size());

  size_t uniqueVertices = 0;

  size_t attributeStride = geometry.vertexAttributes.size() / geometry.vertexPositions.size();

  if(attributeStride)
  {
    meshopt_Stream streams[2];

    streams[0].data   = geometry.vertexPositions.data();
    streams[0].size   = sizeof(float) * 3;
    streams[0].stride = sizeof(glm::vec3);
    streams[1].data   = geometry.vertexAttributes.data();
    streams[1].size   = sizeof(float) * attributeStride;
    streams[1].stride = sizeof(float) * attributeStride;

    uniqueVertices =
        meshopt_generateVertexRemapMulti(remap.data(), reinterpret_cast<const uint32_t*>(geometry.triangles.data()),
                                         geometry.triangles.size() * 3, geometry.vertexPositions.size(), streams, 2);
  }
  else
  {
    uniqueVertices = meshopt_generateVertexRemap(remap.data(), reinterpret_cast<const uint32_t*>(geometry.triangles.data()),
                                                 geometry.triangles.size() * 3, geometry.vertexPositions.data(),
                                                 geometry.vertexPositions.size(), sizeof(glm::vec3));
  }

  {
    std::vector<glm::vec3> newPositions(uniqueVertices);
    meshopt_remapVertexBuffer(newPositions.data(), geometry.vertexPositions.data(), geometry.vertexPositions.size(),
                              sizeof(glm::vec3), remap.data());
    geometry.vertexPositions = std::move(newPositions);
  }

  if(attributeStride)
  {
    std::vector<float> newAttributes(uniqueVertices * attributeStride);
    meshopt_remapVertexBuffer(newAttributes.data(), geometry.vertexAttributes.data(), geometry.vertexAttributes.size() / attributeStride,
                              sizeof(float) * attributeStride, remap.data());
    geometry.vertexAttributes = std::move(newAttributes);
  }

  meshopt_remapIndexBuffer(reinterpret_cast<uint32_t*>(geometry.triangles.data()),
                           reinterpret_cast<uint32_t*>(geometry.triangles.data()), geometry.triangles.size() * 3, remap.data());
}

void Scene::computeHistogramMaxs()
{
  m_histograms.clusterTrianglesMax = 0u;
  m_histograms.clusterVerticesMax  = 0u;
  m_histograms.groupClustersMax    = 0u;
  m_histograms.nodeChildrenMax     = 0u;
  m_histograms.lodLevelsMax        = 0u;

  for(size_t i = 0; i < m_histograms.clusterTriangles.size(); i++)
  {
    m_histograms.clusterTrianglesMax = std::max(m_histograms.clusterTrianglesMax, m_histograms.clusterTriangles[i]);
  }
  for(size_t i = 0; i < m_histograms.clusterVertices.size(); i++)
  {
    m_histograms.clusterVerticesMax = std::max(m_histograms.clusterVerticesMax, m_histograms.clusterVertices[i]);
  }

  for(size_t i = 0; i < m_histograms.groupClusters.size(); i++)
  {
    m_histograms.groupClustersMax = std::max(m_histograms.groupClustersMax, m_histograms.groupClusters[i]);
  }

  for(size_t i = 0; i < m_histograms.nodeChildren.size(); i++)
  {
    m_histograms.nodeChildrenMax = std::max(m_histograms.nodeChildrenMax, m_histograms.nodeChildren[i]);
  }

  for(size_t i = 0; i < m_histograms.lodLevels.size(); i++)
  {
    m_histograms.lodLevelsMax = std::max(m_histograms.lodLevelsMax, m_histograms.lodLevels[i]);
  }
}

//////////////////////////////////////////////////////////////////////////

uint32_t Scene::GroupInfo::estimateVertexDataCount(uint32_t attributeBits) const
{
  uint32_t dataCount = vertexCount * 3;
  if(attributeBits & shaderio::CLUSTER_ATTRIBUTE_VERTEX_NORMAL)
  {
    dataCount += vertexCount * 1;
  }
  if(attributeBits & shaderio::CLUSTER_ATTRIBUTE_VERTEX_TEX_0)
  {
    dataCount += vertexCount * 2;
    dataCount += clusterCount;  // potential padding
  }
  if(attributeBits & shaderio::CLUSTER_ATTRIBUTE_VERTEX_TEX_1)
  {
    dataCount += vertexCount * 2;
  }
  return dataCount;
}

uint32_t Scene::GroupInfo::estimateTriangleDataCount(bool hasTriangleMaterials) const
{
  uint32_t dataCount = triangleCount * 3;
  if(hasTriangleMaterials)
  {
    dataCount += triangleCount * 1;
  }
  return dataCount;
}

size_t Scene::GroupInfo::computeSize() const
{
  size_t threadGroupSize = sizeof(shaderio::Group);
  threadGroupSize        = nvutils::align_up(threadGroupSize, 16) + sizeof(shaderio::Cluster) * clusterCount;
  threadGroupSize        = nvutils::align_up(threadGroupSize, 4) + sizeof(uint32_t) * clusterCount;
  threadGroupSize        = nvutils::align_up(threadGroupSize, 16) + sizeof(shaderio::BBox) * clusterCount;
  threadGroupSize        = threadGroupSize + sizeof(uint8_t) * triangleDataCount;
  threadGroupSize        = nvutils::align_up(threadGroupSize, 8) + sizeof(float) * vertexDataCount;
  return nvutils::align_up(threadGroupSize, 16);
}

size_t Scene::GroupInfo::computeUncompressedSectionSize() const
{
  size_t threadGroupSize = sizeof(shaderio::Group);
  threadGroupSize        = nvutils::align_up(threadGroupSize, 16) + sizeof(shaderio::Cluster) * clusterCount;
  threadGroupSize        = nvutils::align_up(threadGroupSize, 4) + sizeof(uint32_t) * clusterCount;
  threadGroupSize        = nvutils::align_up(threadGroupSize, 16) + sizeof(shaderio::BBox) * clusterCount;
  return threadGroupSize;
}

size_t Scene::GroupInfo::computeRuntimeVerticesOffset() const
{
  size_t offset = computeUncompressedSectionSize();
  // the runtime triangle region is never compressed
  offset = offset + sizeof(uint8_t) * getRuntimeTriangleDataCount();
  offset = nvutils::align_up(offset, 8);
  return offset;
}
}  // namespace lodclusters
