/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#define FLT_MAX 3.402823466e+38f

TraversalInfo unpackTraversalInfo(uint64_t packed64)
{
  u32vec2       data = unpack32(packed64);
  TraversalInfo info;
  info.instanceID = data.x;
  info.packedNode = data.y;
  return info;
}
uint64_t packTraversalInfo(TraversalInfo info)
{
  return pack64(u32vec2(info.instanceID, info.packedNode));
}

#if TARGETS_RASTERIZATION
// Subgroup-packed enqueue into renderClusterInfos / alpha / SW lists (see traversal_run_groups).
void rasterBinning(uint clusterID, uint instanceID, bool useAlpha, bool useSW, bool renderClusterAny)
{
  bool renderCluster = false;
  bool renderClusterSW = false;
  bool renderClusterAlpha = false;
  bool renderClusterAlphaSW = false;

#if USE_SW_RASTER || HAS_ALPHA_TEST
  if (renderClusterAny)
  {
#if USE_SW_RASTER
    if (useSW)
    {
#if HAS_ALPHA_TEST
      if (useAlpha)
      {
        renderClusterAlphaSW = true;
      }
      else
#endif
      {
        renderClusterSW = true;
      }
    }
    else
#endif
    {
#if HAS_ALPHA_TEST
      if (useAlpha)
      {
        renderClusterAlpha = true;
      }
      else
#endif
      {
        renderCluster = true;
      }
    }
  }
#else
  renderCluster = renderClusterAny;
#endif

#if USE_SW_RASTER
  uvec4 voteClustersSW = subgroupBallot(renderClusterSW);
  uint countClustersSW = subgroupBallotBitCount(voteClustersSW);
#if HAS_ALPHA_TEST
  uvec4 voteClustersAlphaSW = subgroupBallot(renderClusterAlphaSW);
  uint countClustersAlphaSW = subgroupBallotBitCount(voteClustersAlphaSW);
#endif
#endif

  uvec4 voteClusters = subgroupBallot(renderCluster);
  uint countClusters = subgroupBallotBitCount(voteClusters);
#if HAS_ALPHA_TEST
  uvec4 voteClustersAlpha = subgroupBallot(renderClusterAlpha);
  uint countClustersAlpha = subgroupBallotBitCount(voteClustersAlpha);
#endif

  uint offsetClusters = 0;
  uint offsetClustersSW = 0;
  uint offsetClustersAlpha = 0;
  uint offsetClustersAlphaSW = 0;

  if (subgroupElect())
  {
    offsetClusters = atomicAdd(buildRW.renderClusterCounter, countClusters);
#if HAS_ALPHA_TEST
    offsetClustersAlpha = atomicAdd(buildRW.renderClusterCounterAlpha, countClustersAlpha);
#endif
#if USE_SW_RASTER
    offsetClustersSW = atomicAdd(buildRW.renderClusterCounterSW, countClustersSW);
#if HAS_ALPHA_TEST
    offsetClustersAlphaSW = atomicAdd(buildRW.renderClusterCounterAlphaSW, countClustersAlphaSW);
#endif
#endif
  }

  offsetClusters = subgroupBroadcastFirst(offsetClusters);
  offsetClusters += subgroupBallotExclusiveBitCount(voteClusters);
  renderCluster = renderCluster && offsetClusters < build.maxRenderClusters;

#if HAS_ALPHA_TEST
  offsetClustersAlpha = subgroupBroadcastFirst(offsetClustersAlpha);
  offsetClustersAlpha += subgroupBallotExclusiveBitCount(voteClustersAlpha);
  renderClusterAlpha = renderClusterAlpha && offsetClustersAlpha < build.maxRenderClusters;
#endif

#if USE_SW_RASTER
  offsetClustersSW = subgroupBroadcastFirst(offsetClustersSW);
  offsetClustersSW += subgroupBallotExclusiveBitCount(voteClustersSW);
  renderClusterSW = renderClusterSW && offsetClustersSW < build.maxRenderClusters;
#if HAS_ALPHA_TEST
  offsetClustersAlphaSW = subgroupBroadcastFirst(offsetClustersAlphaSW);
  offsetClustersAlphaSW += subgroupBallotExclusiveBitCount(voteClustersAlphaSW);
  renderClusterAlphaSW = renderClusterAlphaSW && offsetClustersAlphaSW < build.maxRenderClusters;
#endif
#endif

  if (renderCluster
#if HAS_ALPHA_TEST
      || renderClusterAlpha
#endif
#if USE_SW_RASTER
      || renderClusterSW
#if HAS_ALPHA_TEST
      || renderClusterAlphaSW
#endif
#endif
     )
  {
    TraversalInfo info;
    info.instanceID = instanceID;
    info.packedNode = clusterID;
#if USE_SW_RASTER || HAS_ALPHA_TEST
    uint writeIndex;
    uint64_t writePointer;
#if USE_SW_RASTER
    if (useSW)
    {
#if HAS_ALPHA_TEST
      if (useAlpha)
      {
        writeIndex = offsetClustersAlphaSW;
        writePointer = uint64_t(build.renderClusterInfosAlphaSW);
      }
      else
#endif
      {
        writeIndex = offsetClustersSW;
        writePointer = uint64_t(build.renderClusterInfosSW);
      }
    }
    else
#endif
    {
#if HAS_ALPHA_TEST
      if (useAlpha)
      {
        writeIndex = offsetClustersAlpha;
        writePointer = uint64_t(build.renderClusterInfosAlpha);
      }
      else
#endif
      {
        writeIndex = offsetClusters;
        writePointer = uint64_t(build.renderClusterInfos);
      }
    }
    uint64s_inout(writePointer).d[writeIndex] = packTraversalInfo(info);
#else
    uint writeIndex = offsetClusters;
    uint64s_inout(build.renderClusterInfos).d[writeIndex] = packTraversalInfo(info);
#endif
  }
}
#endif

#if USE_HYBRIDPATH
// Hybrid path, see docs/raster_hybrid.md: primary visible instances are rasterized from this
// frame's traversal and their blas must match that cut.

// Returns INSTANCE_VISIBLE_BIT, INSTANCE_HYBRID_OCCLUDED_BIT or 0. The raster needs this
// frame's frustum. Last frame's hiz can only judge occlusion where last frame's frustum saw
// the instance. Occluded instances are treated like culled ones by ray tracing, the second
// raster pass draws them if they reappear.
uint getHybridVisibility(bool isVisibleLast, bool inFrustumLast, vec3 bboxLo, vec3 bboxHi, mat4x3 worldMatrix)
{
#if USE_CULLING
  if (!intersectFrustumOnly(build.cullViewProjMatrix, bboxLo, bboxHi, worldMatrix)) return 0;
  return isVisibleLast || !inFrustumLast ? INSTANCE_VISIBLE_BIT : INSTANCE_HYBRID_OCCLUDED_BIT;
#else
  return INSTANCE_VISIBLE_BIT;
#endif
}

#if USE_CULLING
// The first raster pass draws what last frame's hiz saw, or could not judge.
bool testForHybridFirstPass(mat4x3 worldMatrix, BBox bbox)
{
  vec4 clipMin;
  vec4 clipMax;
  bool clipValid;
  bool inFrustum = intersectFrustum(build.cullViewProjMatrixLast, bbox.lo, bbox.hi, worldMatrix, clipMin, clipMax, clipValid);
  return !inFrustum || !clipValid || intersectHiz(clipMin, clipMax, 0);
}
#endif

// The geometry's longest edge is that of its finest level, the low detail cluster's
// triangles span about the whole bbox.
bool hybridLowDetailUsesSW(bool append, bool reject, uint instanceID, RenderInstance instance, Geometry geometry)
{
#if USE_HYBRID_SW_RASTER
  if (!append || reject) return false;
  vec4 clipMin;
  vec4 clipMax;
  vec2 clipExtent;
  bool clipValid;
  intersectFrustum(build.cullViewProjMatrix, geometry.bbox.lo, geometry.bbox.hi, transpose(instance.worldMatrix), clipMin, clipMax, clipValid, clipExtent);
  BBox bbox        = geometry.bbox;
  bbox.longestEdge = length(bbox.hi - bbox.lo);
  return hybridClusterUsesSW(clipMin, clipMax, clipExtent, clipValid, bbox, transpose(instance.worldMatrix), instanceID,
                             uint(instance.lowDetailClusterStateBits));
#else
  return false;
#endif
}

// subgroup uniform, all lanes must call. `reject` appends to the second pass' candidates,
// `useSW` to the compute raster's list.
void hybridAppendCluster(bool append, bool reject, bool useSW, uint instanceID, uint clusterID)
{
#if !USE_HYBRID_SW_RASTER
  useSW = false;
#endif
  bool  appendFirst  = append && !reject && !useSW;
  bool  appendSW     = append && !reject && useSW;
  bool  appendReject = append && reject;
  uvec4 voteFirst    = subgroupBallot(appendFirst);
  uvec4 voteReject   = subgroupBallot(appendReject);
  uint  offsetFirst  = 0;
  uint  offsetReject = 0;
#if USE_HYBRID_SW_RASTER
  uvec4 voteSW   = subgroupBallot(appendSW);
  uint  offsetSW = 0;
#endif
  if (subgroupElect())
  {
    uint countFirst  = subgroupBallotBitCount(voteFirst);
    uint countReject = subgroupBallotBitCount(voteReject);
    if (countFirst != 0) offsetFirst = atomicAdd(buildRW.hybridClusterCounter, countFirst);
    if (countReject != 0) offsetReject = atomicAdd(buildRW.hybridRejectCounter, countReject);
#if USE_HYBRID_SW_RASTER
    uint countSW = subgroupBallotBitCount(voteSW);
    if (countSW != 0) offsetSW = atomicAdd(buildRW.renderClusterCounterSW, countSW);
#endif
  }
  offsetFirst  = subgroupBroadcastFirst(offsetFirst) + subgroupBallotExclusiveBitCount(voteFirst);
  offsetReject = subgroupBroadcastFirst(offsetReject) + subgroupBallotExclusiveBitCount(voteReject);

  TraversalInfo info;
  info.instanceID = instanceID;
  info.packedNode = clusterID;
  if (appendFirst && offsetFirst < build.maxRenderClusters)
  {
    uint64s_inout(build.hybridClusterInfos).d[offsetFirst] = packTraversalInfo(info);
  }
  if (appendReject && offsetReject < build.maxRenderClusters)
  {
    uint64s_inout(build.hybridRejectClusterInfos).d[offsetReject] = packTraversalInfo(info);
  }
#if USE_HYBRID_SW_RASTER
  offsetSW = subgroupBroadcastFirst(offsetSW) + subgroupBallotExclusiveBitCount(voteSW);
  if (appendSW && offsetSW < build.maxRenderClusters)
  {
    uint64s_inout(build.renderClusterInfosSW).d[offsetSW] = packTraversalInfo(info);
  }
#endif
}
#endif

// Splits the discrete lod tag from a traversal item's instanceID.
// Returns true if the item was seeded at a discrete lod level.
bool unpackTraversalDiscrete(inout uint instanceID)
{
#if USE_DISCRETE_LOD || USE_HYBRIDPATH
  bool isDiscrete = (instanceID & TRAVERSAL_DISCRETE_BIT) != 0;
  instanceID      = instanceID & ~TRAVERSAL_DISCRETE_BIT;
  return isDiscrete;
#else
  return false;
#endif
}

// Splits the occlusion tag from a traversal item's instanceID.
bool unpackTraversalOccluded(inout uint instanceID)
{
#if USE_CULLED_GROUP_LOD
  bool isOccluded = (instanceID & TRAVERSAL_OCCLUDED_BIT) != 0;
  instanceID      = instanceID & ~TRAVERSAL_OCCLUDED_BIT;
  return isOccluded;
#else
  return false;
#endif
}

float computeUniformScale(mat4 transform)
{
  return max(max(length(vec3(transform[0])), length(vec3(transform[1]))), length(vec3(transform[2])));
}

float computeUniformScale(mat4x3 transform)
{
  return max(max(length(vec3(transform[0])), length(vec3(transform[1]))), length(vec3(transform[2])));
}

vec3 TraversalMetric_getSphere(TraversalMetric metric)
{
  return vec3(metric.boundingSphereX, metric.boundingSphereY, metric.boundingSphereZ);
}
void TraversalMetric_setSphere(inout TraversalMetric metric, vec3 sphere)
{
  metric.boundingSphereX = sphere.x;
  metric.boundingSphereY = sphere.y;
  metric.boundingSphereZ = sphere.z;
}

#if USE_CULLED_GROUP_LOD
// Ray tracing: parts of a primary visible instance whose lod metric sphere failed
// last frame's hiz use `culledErrorScale`. It depends on the metric alone, so the
// node test of a group and the generating group test of its clusters agree.
// A metric sphere contains all finer ones, so occlusion is inherited down the tree.
bool queryMetricOccluded(mat4x3 instanceTransform, TraversalMetric metric)
{
  vec3 sphereCenter = TraversalMetric_getSphere(metric);
  vec3 sphereExtent = vec3(metric.boundingSphereRadius);

  vec4 clipMin;
  vec4 clipMax;
  bool clipValid;
  bool inFrustum = intersectFrustum(build.cullViewProjMatrixLast, sphereCenter - sphereExtent, sphereCenter + sphereExtent,
                                    instanceTransform, clipMin, clipMax, clipValid);
  return !inFrustum || (clipValid && !intersectHiz(clipMin, clipMax, 0));
}
#endif

// key function for the lod metric evaluation
// returns true if error is over threshold ("coarse enough")
bool testForTraversal(mat4x3 instanceToEye, float uniformScale, TraversalMetric metric, float errorScale)
{
  vec3  boundingSpherePos = vec3(metric.boundingSphereX, metric.boundingSphereY, metric.boundingSphereZ);
  float minDistance       = view.nearPlane;
  float sphereDistance    = length(vec3(instanceToEye * vec4(boundingSpherePos, 1.0f)));
  float errorDistance     = max(minDistance, sphereDistance - metric.boundingSphereRadius * uniformScale);
  float errorOverDistance = metric.maxQuadricError * uniformScale / errorDistance;
  
  // error is over threshold, we are coarse enough
  return errorOverDistance >= build.errorOverDistanceThreshold * errorScale;
}

// variant of the above, assumes world space for view position and metric sphere position
bool testForTraversal(vec3 wViewPos, float uniformScale, TraversalMetric metric, float errorScale)
{
  vec3  boundingSpherePos = vec3(metric.boundingSphereX, metric.boundingSphereY, metric.boundingSphereZ);
  float minDistance       = view.nearPlane;
  float sphereDistance    = length(wViewPos - boundingSpherePos);
  float errorDistance     = max(minDistance, sphereDistance - metric.boundingSphereRadius * uniformScale);
  float errorOverDistance = metric.maxQuadricError * uniformScale / errorDistance;
  
  // error is over threshold, we are coarse enough
  return errorOverDistance >= build.errorOverDistanceThreshold * errorScale;
}

// The lod levels an instance may use. `lodLevelMin` is the highest potential
// detail, `lodLevelMax` the lowest.
struct InstanceLodClassification
{
  uint lodLevelMin;
  uint lodLevelMax;
  // false if no lod level was coarse enough, the instance is then far enough
  // away that only the lowest detail is required. `lodLevelMin` stays 0.
  bool lodLevelMinFound;
};

// Determines the lod level range of an instance from the geometry's root node,
// which has one child node per lod level.
//
// `startLevel` skips levels the caller is not interested in, `lodLevelMin` then
// stays 0 if no scanned level is coarse enough.
// `findMax` also computes `lodLevelMax`, which needs the per lod level minimum
// sphere data. Without it `lodLevelMax` is the geometry's last lod level.
InstanceLodClassification classifyInstanceLod(Geometry geometry,
                                              mat4x3   instanceToEye,
                                              vec3     oViewPos,
                                              float    uniformScale,
                                              float    errorScale,
                                              uint     startLevel,
                                              bool     findMax)
{
  uint childOffset = LOD_LEVEL_NODE_OFFSET;

  InstanceLodClassification classification;
  classification.lodLevelMin      = 0;
  classification.lodLevelMax      = geometry.lodLevelsCount - 1;
  classification.lodLevelMinFound = false;

  bool findMin = true;

  for (uint lodLevel = startLevel; lodLevel < geometry.lodLevelsCount; lodLevel++)
  {
    Node childNode                  = geometry.nodes.d[childOffset + lodLevel];
    TraversalMetric traversalMetric = childNode.traversalMetric;

    // During lod traversal, we use the offline accumulated maximum sphere of the cluster groups stored into lod nodes
    // to test whether there is potentially something to be rendered. We want to optimize for the highest
    // error we get away with. So we test in detail if something is "coarse enough" (error > threshold).
    // `childNode.traversalMetric` provides the data for the maximum sphere.
    //
    // An actual cluster is rendered if
    //  1) cluster's group            ` error over distance > threshold` (group's lod level is coarse enough)
    //  2) clusters' generating group `!error over distance > threshold` (generating group is in lod level - 1)

    // Example:
    //
    //  lod level                   | 0 | 1 | 2 | 3 | 4
    //  testForTraversal(maxSphere) | - | x | x | x | x
    //
    // In the example it's guaranteed that at least 1 cluster could be rendered at lod level 1.
    //   1) is ensured due to one group being represented within the accumulated maximum sphere
    //   2) is ensured because no such parent group can exist, otherwise `testForTraversal(maxSphere)`
    //      would have evaluated to true for lod level 0.
    //
    // The first transition of the metric determines the lod level of a certain surface region.
    // This serves as the "fine enough".
    // Clusters from higher, less detailed, lod levels (e.g 2,3,4) of the same
    // region will not trigger, because their generating group's will not pass 2)
    //
    // We will use this reasoning to find the highest possible lod level as well.

    if (findMin && testForTraversal(instanceToEye, uniformScale, traversalMetric, errorScale))
    {
      findMin = false;
      classification.lodLevelMin      = lodLevel;
      classification.lodLevelMinFound = true;

      if (!findMax) break;
    }

    if (findMax && !findMin)
    {
      // This time we use the smallest possible sphere for each lod level.
      //
      // The smallest possible sphere was pre-computed for the geometry for each lod level.
      // We took the smallest radius, and the smallest `maxQuadraticError` found in any group,
      // and the sphere is put at the furthest possible distance from the camera,
      // while still within the maximum sphere.
      // These conditions ensure that nothing with a smaller `error over distance`
      // behavior can exist.

      vec3 oSpherePos = TraversalMetric_getSphere(traversalMetric);
      vec3 oViewDir   = normalize(oSpherePos - oViewPos);

      oSpherePos.xyz += oViewDir * (traversalMetric.boundingSphereRadius - geometry.lodLevels.d[lodLevel].minBoundingSphereRadius);

      traversalMetric.boundingSphereX = oSpherePos.x;
      traversalMetric.boundingSphereY = oSpherePos.y;
      traversalMetric.boundingSphereZ = oSpherePos.z;
      traversalMetric.boundingSphereRadius = geometry.lodLevels.d[lodLevel].minBoundingSphereRadius;
      traversalMetric.maxQuadricError      = geometry.lodLevels.d[lodLevel].minMaxQuadricError;

      // Example:
      //
      //  lod level                   | 0 | 1 | 2 | 3 | 4
      //  testForTraversal(minSphere) | - | - | - | x | x
      //
      // If even the smallest possible group in lod level 3 is coarse enough, it
      // means there cannot be a group that would first transition in lod level 4
      //
      // Therefore lod level 3 is guaranteed to be the last active lod level.

      if (testForTraversal(instanceToEye, uniformScale, traversalMetric, errorScale))
      {
        classification.lodLevelMax = lodLevel;
        break;
      }
    }
  }

  return classification;
}

#if USE_CULLING && TARGETS_RASTERIZATION

// Node visibility test used by the lod traversal. Unlike clusters, nodes are
// tested against the best available hiz.
bool queryWasVisible(mat4x3 instanceTransform, vec3 bboxMin, vec3 bboxMax)
{
  vec4 clipMin;
  vec4 clipMax;
  bool clipValid;

#if USE_NODE_OCCLUSION_CULLING
  bool useOcclusion = true;
#else
  bool useOcclusion = false;
#endif

#if USE_TWO_PASS_CULLING

  // clusters are always first tested against last hiz
  // node's should be tested against best available hiz
  bool useLast =  build.cullPass == 0;

  bool inFrustum = intersectFrustum(useLast ? build.cullViewProjMatrixLast : build.cullViewProjMatrix, bboxMin, bboxMax, instanceTransform, clipMin, clipMax, clipValid);
  bool isVisible = inFrustum &&
    (!useOcclusion || !clipValid || (intersectSize(clipMin, clipMax, view.cullMinPixelSize) && intersectHiz(clipMin, clipMax, useLast ? 0 : 1)));
#else
  // always test against last frame visiblity
  bool inFrustum = intersectFrustum(build.cullViewProjMatrixLast, bboxMin, bboxMax, instanceTransform, clipMin, clipMax, clipValid);
  bool isVisible = inFrustum &&
    (!useOcclusion || !clipValid || (intersectSize(clipMin, clipMax, view.cullMinPixelSize) && intersectHiz(clipMin, clipMax, 0)));
#endif

  return isVisible;
}

// Coarse group test for the flat discrete lod composition, which has no node
// hierarchy above the groups to cull against. The group's lod metric sphere is
// used as bounds, it is looser than the node bboxes the traversal would use,
// but comes for free with the group header.
bool queryGroupWasVisible(mat4x3 instanceTransform, TraversalMetric metric)
{
  vec3 sphereCenter = TraversalMetric_getSphere(metric);
  vec3 sphereExtent = vec3(metric.boundingSphereRadius);

  return queryWasVisible(instanceTransform, sphereCenter - sphereExtent, sphereCenter + sphereExtent);
}

// Cluster visibility test used by the lod traversal and the flat discrete lod
// composition. Also classifies the cluster for sw rasterization.
bool queryClusterWasVisible(mat4x3 instanceTransform, BBox bbox, inout bool outRenderClusterSW)
{
  vec3 bboxMin = bbox.lo;
  vec3 bboxMax = bbox.hi;

  vec4 clipMin;
  vec4 clipMax;
  vec2 clipExtent;
  bool clipValid;

#if USE_CLUSTER_OCCLUSION_CULLING
  bool useOcclusion = true;
#else
  bool useOcclusion = false;
#endif

#if USE_TWO_PASS_REJECT_LISTS
  // A group only reaches this kernel in the pass that first traverses it, so a
  // single test against that pass' hiz is enough. The clusters the first pass
  // rejected are re-tested by `traversal_reject_clusters.comp.glsl` instead.
  bool useLast   = build.cullPass == 0;
  bool inFrustum = intersectFrustum(useLast ? build.cullViewProjMatrixLast : build.cullViewProjMatrix, bboxMin, bboxMax, instanceTransform, clipMin, clipMax, clipValid, clipExtent);
  bool isVisible = inFrustum &&
    (!useOcclusion || !clipValid || (intersectSize(clipMin, clipMax, view.cullMinPixelSize) && intersectHiz(clipMin, clipMax, useLast ? 0 : 1)));
#else
  // test if visible in last frame
  bool inFrustum = intersectFrustum(build.cullViewProjMatrixLast, bboxMin, bboxMax, instanceTransform, clipMin, clipMax, clipValid, clipExtent);
  bool isVisible = inFrustum &&
    (!useOcclusion || !clipValid || (intersectSize(clipMin, clipMax, view.cullMinPixelSize) && intersectHiz(clipMin, clipMax, 0)));

#if USE_TWO_PASS_CULLING
  if (build.cullPass == 1)
  {
    // in second pass also test against current visibility

    if (isVisible) {
      // was rendered in first pass already
      isVisible = false;
    }
    else {
      // test against current
      inFrustum = intersectFrustum(build.cullViewProjMatrix, bboxMin, bboxMax, instanceTransform, clipMin, clipMax, clipValid, clipExtent);
      isVisible = inFrustum &&
        (!clipValid || (intersectSize(clipMin, clipMax, view.cullMinPixelSize) && intersectHiz(clipMin, clipMax, 1)));
    }
  }
#endif
#endif

#if USE_SW_RASTER
  // The visibility may come from last frame's view, the raster draws with this frame's. After a camera cut a cluster
  // in front of the old view can be behind the new one, the sw raster would get vertices behind the eye.
  if (isVisible && clipBoundsNeedRefresh())
    intersectFrustum(build.cullViewProjMatrix, bboxMin, bboxMax, instanceTransform, clipMin, clipMax, clipValid, clipExtent);

  // check if sw rasterization is okay to use (not near/far clipped and smaller than threshold)

  vec3 bboxDim       = bboxMax - bboxMin;
  float relativeSize = swRasterRelativeSize(bbox.longestEdge / length(bboxDim), instanceTransform);
  float nearEdge     = swRasterNearEdgePixels(bbox.longestEdge, instanceTransform, clipMin.w);

  if (isVisible && clipMin.z > 0 && clipMax.z < 1 && clipValid && !swRasterLarger(clipExtent, build.swRasterThreshold, relativeSize, nearEdge))
  {
    outRenderClusterSW = true;
  }
#endif

  return isVisible;
}

#endif

#if TARGETS_RASTERIZATION

// Whether a cluster requires alpha testing, based on instance, group and cluster state.
bool queryClusterUsesAlpha(uint instanceID, Group_in groupRef, Group group, uint clusterIndex)
{
#if HAS_ALPHA_TEST
  if (instances[instanceID].opaqueStatus == SHADERIO_OPAQUE_STATUS_ALPHAMASKED)
  {
    return true;
  }
  if (instances[instanceID].opaqueStatus == SHADERIO_OPAQUE_STATUS_MIXED)
  {
    // check group state bit first if all clusters are alphamasked
    uint groupState       = group.stateBits;
    bool alphaMasked      = (groupState & CLUSTER_STATE_ALPHAMASKED) != 0;
    bool alphaMaskedMixed = (groupState & CLUSTER_STATE_ALPHAMASKED_MIXED) != 0;

    if (alphaMasked && !alphaMaskedMixed)
    {
      return true;
    }
    else if (alphaMasked && alphaMaskedMixed)
    {
      // check cluster state bits if not all clusters are alphamasked
      return (Group_getClusterState(groupRef, clusterIndex) & CLUSTER_STATE_ALPHAMASKED) != 0;
    }
  }
#endif
  return false;
}

#endif

#if USE_HIT_STREAMING_LOD
// per-instance demand for detail finer than the camera metric (see
// `streamingRegisterInstanceDemand`, filtered by `instance_hit_scale`). Returns the
// absolute errorScale a ray footprint demanded, or a large "no demand" sentinel.
// Combine with min(): a smaller errorScale lets the camera metric descend finer for
// this instance only,
// and min() lets the demand override even the culledErrorScale of a
// mirror-only-visible instance. Must be applied identically wherever a metric is
// evaluated (traversal_init, instance_classify_lod, traversal_run(_groups)) so the
// render cut stays consistent.
float instanceHitErrorScale(uint32s_inout instanceHitScale, uint instanceID)
{
  uint level = instanceHitScale.d[instanceID] & 0xFF;
  return level != 0 ? exp2(-float(level)) : uintBitsToFloat(0x7F7FFFFFu);
}

// camera floor for the lod clamp: the camera metric at a coarser errorScale opens a group
// without ray demand, so regions no ray reached yet (fast camera turns) are not left at the
// coarsest level. OR-ed with `streamingDemandsFiner` at both group tests, monotonic like it.
bool testForHitCameraFloor(mat4x3 instanceToEye, float uniformScale, TraversalMetric metric, float errorScale)
{
  return build.hitCameraErrorScale > 0
         && testForTraversal(instanceToEye, uniformScale, metric, errorScale * build.hitCameraErrorScale);
}
#endif

// The cached blas level an instance needing `lodLevelMin` uses: its own, else the closest coarser
// within `tolerance`, else the closest finer.
uint pickCachedLevel(uint cachedLevelMask, uint lodLevelMin, uint tolerance)
{
  uint finerMask   = (2u << lodLevelMin) - 1u;
  uint coarserMask = ((2u << min(lodLevelMin + tolerance, 31u)) - 1u) & ~finerMask;
  if ((cachedLevelMask & (1u << lodLevelMin)) != 0)
    return lodLevelMin;
  if ((cachedLevelMask & coarserMask) != 0)
    return findLSB(cachedLevelMask & coarserMask);
  if ((cachedLevelMask & finerMask) != 0)
    return findMSB(cachedLevelMask & finerMask);
  return TRAVERSAL_INVALID_LOD_LEVEL;
}

// Whether a geometry takes part in the sharing election, which needs at least two
// instances. Caching does not depend on this, it only needs `lodLevelMin`.
bool testForBlasSharing(Geometry geometry)
{
#if !USE_BLAS_SHARING
  return false;
#elif USE_BLAS_CACHING
  return geometry.instancesCount >= 1;
#else
  return geometry.instancesCount >= 2;
#endif
}
