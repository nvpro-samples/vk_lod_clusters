/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "shaderio_core.h"

#ifndef _SHADERIO_SCENE_H_
#define _SHADERIO_SCENE_H_

#ifdef __cplusplus
namespace shaderio {
using namespace glm;

enum ClusterAttributeBits
{
  CLUSTER_ATTRIBUTE_VERTEX_NORMAL           = 1,
  CLUSTER_ATTRIBUTE_VERTEX_TANGENT          = 2,
  CLUSTER_ATTRIBUTE_VERTEX_TEX_0            = 4,
  CLUSTER_ATTRIBUTE_VERTEX_TEX_1            = 8,
  CLUSTER_ATTRIBUTE_COMPRESSED_VERTEX_TEX_0 = 32,
  CLUSTER_ATTRIBUTE_COMPRESSED_VERTEX_TEX_1 = 64,
  CLUSTER_ATTRIBUTE_COMPRESSED_VERTEX_POS   = 128,
};

enum ClusterStateBits
{
  // cluster requires alpha testing
  CLUSTER_STATE_ALPHAMASKED = 1,
  // cluster has some triangles with and some without alpha-testing
  CLUSTER_STATE_ALPHAMASKED_MIXED = 2,
  // cluster requires disabling culling due to two-sided geometry
  CLUSTER_STATE_TWOSIDED = 4,
  // cluster has some triangles with and some without two-sidedness
  CLUSTER_STATE_TWOSIDED_MIXED = 8,
};

#else

#define CLUSTER_STATE_ALPHAMASKED 1
#define CLUSTER_STATE_ALPHAMASKED_MIXED 2
#define CLUSTER_STATE_TWOSIDED 4
#define CLUSTER_STATE_TWOSIDED_MIXED 8

#define CLUSTER_ATTRIBUTE_VERTEX_NORMAL 1
#define CLUSTER_ATTRIBUTE_VERTEX_TANGENT 2
#define CLUSTER_ATTRIBUTE_VERTEX_TEX_0 4
#define CLUSTER_ATTRIBUTE_VERTEX_TEX_1 8
#define CLUSTER_ATTRIBUTE_COMPRESSED_VERTEX_TEX_0 32
#define CLUSTER_ATTRIBUTE_COMPRESSED_VERTEX_TEX_1 64
#define CLUSTER_ATTRIBUTE_COMPRESSED_VERTEX_POS 128

#ifndef CLUSTER_VERTEX_COUNT
#define CLUSTER_VERTEX_COUNT 32
#endif

#ifndef CLUSTER_TRIANGLE_COUNT
#define CLUSTER_TRIANGLE_COUNT 32
#endif

#ifndef GROUP_CLUSTER_COUNT
#define GROUP_CLUSTER_COUNT 32
#endif

// The raster renderer's mesh shaders pass one perprimitive word instead of the ids and gl_PrimitiveID:
// the cluster's index in the draw's list, shifted, and the triangle. Mesh shader output space limits
// their occupancy. The raster renderer always enables it, the hybrid renderer when its list fits above the triangle.
#ifndef USE_PACKED_PRIMITIVE
#define USE_PACKED_PRIMITIVE 0
#endif

// if we have less triangles than vertices per cluster, or pack them, store
// cluster-uniform outputs perprimitive
#ifndef USE_PERPRIMITIVE_OUT
#define USE_PERPRIMITIVE_OUT ((CLUSTER_TRIANGLE_COUNT <= CLUSTER_VERTEX_COUNT) || USE_PACKED_PRIMITIVE)
#endif

// Whether the cluster rasterization mesh shader passes the instance/cluster ids and the
// primitive id on to the fragment shader.
#ifndef NEEDS_PRIMITIVE_IDS
#define NEEDS_PRIMITIVE_IDS (!USE_DEPTH_ONLY || HAS_ALPHA_TEST)
#endif

#define PACKED_PRIMITIVE (USE_PACKED_PRIMITIVE && USE_PERPRIMITIVE_OUT && NEEDS_PRIMITIVE_IDS)

#endif

// clusters have at most 1 << PACKED_TRIANGLE_BITS triangles, larger ones fail the scene load
#define PACKED_TRIANGLE_BITS 7

#define SHADERIO_CLUSTER_TRIANGLE_TWOSIDED (1 << 6)
#define SHADERIO_CLUSTER_TRIANGLE_ALPHAMASKED (1 << 7)

#define SHADERIO_OPAQUE_STATUS_OPAQUE 1
#define SHADERIO_OPAQUE_STATUS_ALPHAMASKED 2
#define SHADERIO_OPAQUE_STATUS_MIXED 3

#define SHADERIO_ORIGINAL_MESH_GROUP 0xffffffffu
#define SHADERIO_MAX_LOD_LEVELS 32

// Cached blas entries per geometry, in `SceneStreaming::cachedBlasAddresses`, indexed
// [geometryID * GEOMETRY_CACHED_BLAS_STRIDE + slot]. Slot is counted from the coarsest
// lod level, so it is implied by the level and needs no parallel array. Slot 0 stays
// empty, the coarsest level is the pre-built low detail blas, and an empty entry falls
// back to it in `instance_assign_blas`. Fixed stride: the index must come from the geometryID alone,
// and the live `cachingEnabledLevels` only governs how many slots are used.
#define GEOMETRY_CACHED_BLAS_STRIDE 16
#define GEOMETRY_CACHED_BLAS_SLOT(lodLevelsCount, level)                                                               \
  min(uint(GEOMETRY_CACHED_BLAS_STRIDE - 1), uint(lodLevelsCount) - 1u - uint(level))
#define SHADERIO_MAX_NODE_CHILDREN 32
#define SHADERIO_MAX_GROUP_CLUSTERS 128
#define SHADERIO_MAX_CLUSTER_TRIANGLES 256
#define SHADERIO_MAX_CLUSTER_VERTICES 256
#define SHADERIO_MAX_LOCAL_MATERIALS (SHADERIO_CLUSTER_TRIANGLE_TWOSIDED - 1)
#define SHADERIO_LOCAL_MATERIAL_MASK SHADERIO_MAX_LOCAL_MATERIALS
#define SHADERIO_PER_TRIANGLE_MATERIALS 0xFF

// bit width of the tightly packed group indices in the packed overlap entry array
// (see GroupOverlapInfo and decode20Bit); 20 bits per group index.
#define SHADERIO_GROUP_OVERLAP_ENTRY_BITS 20

struct BBox
{
  vec3 lo;
  vec3 hi;
  // relevant to cluster's triangles
  float shortestEdge;
  float longestEdge;
};
BUFFER_REF_DECLARE(BBox_in, BBox, readonly, 16);
BUFFER_REF_DECLARE_ARRAY(BBoxes_in, BBox, readonly, 16);

// A cluster contains a small number of triangles and vertices.
// It is always part of a group.
struct Cluster
{
  uint8_t triangleCountMinusOne;
  uint8_t vertexCountMinusOne;
  uint8_t lodLevel;
  uint8_t groupChildIndex;

  uint8_t attributeBits;
  uint8_t localMaterialID;  // if 0xFF then a per-triangle index is used
  uint8_t stateBits;

  // Three 24-bit byte offsets relative to the cluster header, packed into 72 bits.
  // (physical layout keeps the struct at 16 bytes: uint8 at byte 7, two uint32 at bytes 8..15)
  // Logical value V = offsetPacked0 | (offsetPacked1<<32) | (offsetPacked2<<64):
  //   positions  = (V >>  0) & 0xFFFFFF  -> vec3 positions[vertexCount]                (trailing group region)
  //   attributes = (V >> 24) & 0xFFFFFF  -> optional per-vertex normal/tangent + texcoords
  //   triangles  = (V >> 48) & 0xFFFFFF  -> uint8 triangles[triangleCount*3] (+ optional per-tri material)
  // For compressed groups these slots temporarily carry compressed-source / uncompressed-destination
  // offsets while decoding, see scene_cluster_compression.cpp.
  uint8_t  offsetPacked2;  // byte 7      bits [64:72)
  uint32_t offsetPacked0;  // bytes 8..11 bits [ 0:32)
  uint32_t offsetPacked1;  // bytes 12..15 bits [32:64)
};

#ifdef __cplusplus
inline uint32_t Cluster_getPositionsOffset(const Cluster& c)
{
  return c.offsetPacked0 & 0xFFFFFFu;
}
inline uint32_t Cluster_getAttributesOffset(const Cluster& c)
{
  return ((c.offsetPacked0 >> 24) | (c.offsetPacked1 << 8)) & 0xFFFFFFu;
}
inline uint32_t Cluster_getTrianglesOffset(const Cluster& c)
{
  return ((c.offsetPacked1 >> 16) | (uint32_t(c.offsetPacked2) << 16)) & 0xFFFFFFu;
}
inline void Cluster_setOffsets(Cluster& c, uint32_t positions, uint32_t attributes, uint32_t triangles)
{
  c.offsetPacked0 = (positions & 0xFFFFFFu) | ((attributes & 0xFFu) << 24);
  c.offsetPacked1 = ((attributes >> 8) & 0xFFFFu) | ((triangles & 0xFFFFu) << 16);
  c.offsetPacked2 = uint8_t((triangles >> 16) & 0xFFu);
}
#endif

BUFFER_REF_DECLARE(Cluster_in, Cluster, , 16);
BUFFER_REF_DECLARE_ARRAY(Clusters_inout, Cluster, , 16);
BUFFER_REF_DECLARE_SIZE(Cluster_size, Cluster, 16);

#ifndef __cplusplus
uint Cluster_getPositionsOffset(Cluster c)
{
  return c.offsetPacked0 & 0xFFFFFFu;
}
uint Cluster_getAttributesOffset(Cluster c)
{
  return ((c.offsetPacked0 >> 24) | (c.offsetPacked1 << 8)) & 0xFFFFFFu;
}
uint Cluster_getTrianglesOffset(Cluster c)
{
  return ((c.offsetPacked1 >> 16) | (uint(c.offsetPacked2) << 16)) & 0xFFFFFFu;
}

vec3s_in Cluster_getVertexPositions(Cluster_in cluster)
{
  return vec3s_in(uint64_t(cluster) + Cluster_getPositionsOffset(cluster.d));
}
uint32s_in Cluster_getVertexNormals(Cluster_in cluster)
{
  // normals/tangents are stored first in the attributes region
  return uint32s_in(uint64_t(cluster) + Cluster_getAttributesOffset(cluster.d));
}
vec2s_in Cluster_getVertexTexCoords(Cluster_in cluster)
{
  // texcoords come after the optional normal & tangent (8-byte aligned), positions live in a separate region
  uint32_t normalBytes =
      (cluster.d.attributeBits & CLUSTER_ATTRIBUTE_VERTEX_NORMAL) == 0 ? 0 : 4 * (cluster.d.vertexCountMinusOne + 1);
  return vec2s_in(uint64_t(cluster) + ((Cluster_getAttributesOffset(cluster.d) + normalBytes + 7) & ~7));
}
uint8s_in Cluster_getTriangleIndices(Cluster_in cluster)
{
  return uint8s_in(uint64_t(cluster) + Cluster_getTrianglesOffset(cluster.d));
}

// 8 th bit encodes alphatest on/off
// 7 th bit twosided
// lower 6 bits serve as index
uint8s_in Cluster_getTriangleMaterials(Cluster_in cluster)
{
  return uint8s_in(uint64_t(cluster) + (Cluster_getTrianglesOffset(cluster.d) + 3 * (cluster.d.triangleCountMinusOne + 1)));
}
#endif

// A group contains multiple clusters that are the result of
// a common mesh decimation operation. Clusters within a group
// are watertight to each other. Groups are always streamed in
// completely, which simplifies the streaming management.

struct TraversalMetric
{
  // must not change order, due to nvlclusterlod::Node
  // scalar by design, avoid hiccups with packing
  float boundingSphereX;
  float boundingSphereY;
  float boundingSphereZ;
  float boundingSphereRadius;
  float maxQuadricError;
};

struct Group
{
  // streaming: global unique id given on load
  //            clusters array starts directly after group
  // preloaded: local id within geometry
  uint32_t residentID;
  uint32_t clusterResidentID;

  uint8_t  lodLevel;
  uint8_t  stateBits;
  uint16_t clusterCount;  // 128 max

  TraversalMetric traversalMetric;
};

BUFFER_REF_DECLARE(Group_in, Group, , 16);
BUFFER_REF_DECLARE_ARRAY(Groups_in, Group, , 16);
BUFFER_REF_DECLARE_SIZE(Group_size, Group, 32);

#ifndef __cplusplus
uint Group_getGeneratingGroup(Group_in group, uint clusterIndex)
{
  return uint32s_in(uint64_t(group) + uint32_t(Group_size + Cluster_size * group.d.clusterCount)).d[clusterIndex];
}
BBox Group_getClusterBBox(Group_in group, uint clusterIndex)
{
  return BBoxes_in(uint64_t(group)
                   + uint32_t(Group_size + Cluster_size * group.d.clusterCount + (((4 * group.d.clusterCount) + 15) & ~15)))
      .d[clusterIndex];
}
uint Group_getClusterState(Group_in group, uint clusterIndex)
{
  Cluster_in clusterRef = Cluster_in(uint64_t(group) + uint32_t(Group_size + Cluster_size * clusterIndex));
  return uint(clusterRef.d.stateBits);
}
Group_in Cluster_getGroup(Cluster_in cluster)
{
  return Group_in(uint64_t(cluster) - uint32_t(cluster.d.groupChildIndex * Cluster_size + Group_size));
}
BBox Cluster_getBBox(Cluster_in cluster)
{
  return Group_getClusterBBox(Cluster_getGroup(cluster), cluster.d.groupChildIndex);
}
#endif

// packed per-group overlap table: one GroupOverlapInfo per group indexes a run of
// `countCoarse + countFine` entries in a flat group-index array (immediate coarser
// groups first, then immediate finer groups). Stores both +/-1 lod directions in a
// single compact table, derived from the generating-group DAG (exact same-surface).
struct GroupOverlapInfo
{
  uint16_t countCoarse;
  uint16_t countFine;
  uint32_t offset;  // entry index into the flat group overlap entry array
};
BUFFER_REF_DECLARE_ARRAY(GroupOverlapInfos_in, GroupOverlapInfo, , 8);

#ifdef __cplusplus
// must match `nvclusterlod::InteriorNode`
struct NodeRange
{
  uint32_t isGroup : 1;
  uint32_t childOffset : 26;
  uint32_t childCountMinusOne : 5;
};

// must match `nvclusterlod::LeafNode`
struct GroupRange
{
  uint32_t isGroup : 1;
  uint32_t groupIndex : 23;
  uint32_t groupClusterCountMinusOne : 8;
};
#endif

// `Scene::buildGeometryLodHierarchy`: the root is node 0, the roots of the lod levels follow it
// as its children, so lod level L is node 1 + L and the root has `Geometry::lodLevelsCount` children.
#define LOD_LEVEL_NODE_OFFSET 1

// must match `nvclusterlod::Node`
struct Node
{
#ifdef __cplusplus
  union
  {
    NodeRange  nodeRange;
    GroupRange groupRange;
  };
#else
  uint32_t packed;

#define Node_packed_isGroup 0 : 1

#define Node_packed_nodeChildOffset 1 : 26
#define Node_packed_nodeChildCountMinusOne 27 : 5

#define Node_packed_groupIndex 1 : 23
#define Node_packed_groupClusterCountMinusOne 24 : 8

#endif
  // use scalar to avoid glsl alignment hiccups
  TraversalMetric traversalMetric;
};
BUFFER_REF_DECLARE_ARRAY(Nodes_in, Node, readonly, 8);

struct LodLevel
{
  float    minBoundingSphereRadius;
  float    minMaxQuadricError;
  uint32_t groupOffset;
  uint32_t groupCount;
  uint32_t clusterOffset;
  uint32_t clusterCount;
};
BUFFER_REF_DECLARE_ARRAY(LodLevels_inout, LodLevel, , 8);

struct Geometry
{
  uint32_t instancesOffset;
  uint32_t instancesCount;
  uint8_t  lodLevelsCount;
  // lod level from which on the geometry renders as a single discrete level.
  // ray tracing: level the cached blas was built for (USE_BLAS_CACHING)
  // rasterization: level from which on all levels are fully resident (USE_DISCRETE_LOD)
  uint8_t discreteLodLevel;

  // lowest detail data is always available
  uint16_t lowDetailTriangles;
  uint32_t lowDetailClusterID;
  uint64_t lowDetailBlasAddress;

  // ray tracing: lod levels with a cached blas, one bit each (USE_BLAS_CACHING)
  uint32_t cachedLevelMask;
  // ray tracing: streaming frame of the last cached blas build, which can reuse the replaced
  // one's address, the ptlas still needs an update then (USE_BLAS_CACHING)
  uint32_t cachedBuildFrame;

  // object space geometry bbox
  BBox bbox;

  BUFFER_REF(LodLevels_inout) lodLevels;

  // lod hierarchy traversal
  BUFFER_REF(Nodes_in) nodes;
  BUFFER_REF(BBoxes_in) nodeBboxes;

  // streaming (null if preloaded)
  // provides memory address of a resident group.
  //
  // Note this 64-bit value uses a special encoding.
  // only addresses < STREAMING_INVALID_ADDRESS_BEGIN can be dereferenced.
  BUFFER_REF(uint64s_inout) streamingGroupAddresses;

  // packed per-group overlap table (see GroupOverlapInfo): persistent, one info
  // per group indexing a run of coarser-then-finer immediate (+/-1 lod) overlap
  // group indices in the flat entry array. Available for every group regardless
  // of residency.
  BUFFER_REF(GroupOverlapInfos_in) groupOverlapInfos;
  BUFFER_REF(uint32s_in) groupOverlapEntries;

  // faster stream-in (USE_HIT_STREAMING_LOD): persistent per-global-group demand,
  // packed like a groupHitFrames entry minus the no-finer bit (cyclic frame in
  // bits 30..16, inverted width in bits 15..0). Written every frame by
  // `stream_hit_demand_tree.comp.glsl`, which seeds it from the resident groups' hit
  // width and floods it coarse->fine one lod transition per frame through the
  // persistent overlap table, so a non-resident finer group can be demanded (and
  // requested) without waiting for each intermediate level to become resident
  // first. Consumed by `streamingDemandsFiner`.
  BUFFER_REF(uint32s_inout) groupDemand;

  // total group count of this geometry. The per-reverse-lod-level flat prefix
  // offsets that the level-wise demand pass (stream_hit_demand_tree.comp.glsl) binary
  // searches live in a scene-wide compact, level-major buffer rather than here
  // (SceneStreaming::m_geometryLevelOffsets, indexed [reverseLevel*numGeometries +
  // geometryIndex] and passed to the shader by address), so this hot struct — copied
  // per traversal thread — stays small.
  uint32_t groupsCount;

  // preloaded (null if streaming)
  // clusters
  BUFFER_REF(uint64s_in) preloadedGroups;
  BUFFER_REF(uint64s_in) preloadedClusters;
  // for ray tracing
  BUFFER_REF(uint64s_in) preloadedClusterClasAddresses;
  BUFFER_REF(uint32s_in) preloadedClusterClasSizes;
};
BUFFER_REF_DECLARE(Geometry_in, Geometry, readonly, 16);
BUFFER_REF_DECLARE(Geometry_inout, Geometry, , 16);
BUFFER_REF_DECLARE_SIZE(Geometry_size, Geometry, 160);

struct RenderMaterial
{
  uint16_t alphaMaskTexture;
  uint16_t baseTexture;

  uint16_t normalTexture;
  uint16_t occlusionTexture;

  uint16_t emissiveTexture;
  uint16_t metallicRoughnessTexture;

  // KHR_materials_specular
  uint16_t specularTexture;
  uint16_t specularColorTexture;

  uint8_t  twoSided;
  uint8_t  occlussion;
  uint16_t originalID;

  uint32_t packedAlbedo;
  uint32_t packedEmissive;
  // KHR_materials_specular: rgb = specularColorFactor, a = specularFactor
  uint32_t packedSpecular;
  float    roughness;
  float    metallic;
};
BUFFER_REF_DECLARE_ARRAY(RenderMaterials_in, RenderMaterial, readonly, 16);

struct RenderInstance
{
  // row-major 3x4 (transposed mat4x3), loads as vec4s, same layout as VkTransformMatrixKHR
  mat3x4 worldMatrix;
  mat3x4 worldMatrixI;

  uint32_t geometryID;

  uint8_t flipWinding;
  uint8_t twoSided;
  uint8_t multiMaterial;
  uint8_t opaqueStatus;

  // if multiMaterial is used, this serves as base ID combined with the cluster Local ID
  uint16_t materialID;
  uint16_t alphaMaskTexture;

  float    maxLodLevelRcp;
  uint32_t packedColor;

  // Copied from scene `GeometryBase::lowDetailClusterStateBits` (lowest-detail cluster state).
  uint8_t lowDetailClusterStateBits;

  // stride must stay a multiple of 16 for vectorized loads
  uint8_t  _pad8[3];
  uint32_t _pad32[2];
};
BUFFER_REF_DECLARE_ARRAY(RenderInstances_in, RenderInstance, readonly, 16);
BUFFER_REF_DECLARE_SIZE(RenderInstance_size, RenderInstance, 128);

#ifdef __cplusplus
}
#endif
#endif
