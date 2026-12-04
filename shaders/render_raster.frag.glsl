/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
  
  Shader Description
  ==================

  This fragment shader colorizes the cluster.

*/

#version 460

#extension GL_GOOGLE_include_directive : enable
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int32 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : enable
#extension GL_EXT_buffer_reference : enable
#extension GL_EXT_buffer_reference2 : enable
#extension GL_EXT_scalar_block_layout : enable
#extension GL_EXT_shader_atomic_int64 : enable
#if (!USE_DEPTH_ONLY && ALLOW_SHADING && (ALLOW_VERTEX_NORMALS || ALLOW_VERTEX_TEXCOORDS)) || (HAS_ALPHA_TEST && ALLOW_VERTEX_TEXCOORDS)
#extension GL_EXT_fragment_shader_barycentric : enable
#endif
#if USE_EXT_MESH_SHADER
#extension GL_EXT_mesh_shader : require
#else
#extension GL_NV_mesh_shader : require
#endif

#include "shaderio.h"

layout(push_constant) uniform pushData
{
  uint instanceID;
}
push;

layout(scalar, binding = BINDINGS_FRAME_UBO, set = 0) uniform frameConstantsBuffer
{
  FrameConstants view;
};

layout(scalar, binding = BINDINGS_READBACK_SSBO, set = 0) buffer readbackBuffer
{
  Readback readback;
};

layout(scalar, binding = BINDINGS_RENDERINSTANCES_SSBO, set = 0) buffer renderInstancesBuffer
{
  RenderInstance instances[];
};

layout(scalar, binding = BINDINGS_RENDERMATERIALS_SSBO, set = 0) buffer renderMaterialsBuffer
{
  RenderMaterial materials[];
};

layout(scalar, binding = BINDINGS_GEOMETRIES_SSBO, set = 0) buffer geometryBuffer
{
  Geometry geometries[];
};

layout(scalar, binding = BINDINGS_SCENEBUILDING_UBO, set = 0) uniform buildBuffer
{
  SceneBuilding build;
};

#if USE_STREAMING
layout(scalar, binding = BINDINGS_STREAMING_UBO, set = 0) uniform streamingBuffer
{
  SceneStreaming streaming;
};
layout(scalar, binding = BINDINGS_STREAMING_SSBO, set = 0) buffer streamingBufferRW
{
  SceneStreaming streamingRW;
};
#endif

#if HAS_ALPHA_TEST || HAS_TEXTURED_MATERIALS
layout(set = 1, binding = 0) uniform sampler2D bindlessTextures[];
#endif

///////////////////////////////////////////////////

#include "attribute_encoding.h"
// only the fragment stage can pass a bias to texture()
#define TEXTURING_IMPLICIT_HAS_BIAS 1
#include "texturing.glsl"
#if USE_DLSS && ALLOW_SHADING && !USE_SW_RASTER
#include "dlss_util.h"
#endif
#include "render_shading.glsl"

///////////////////////////////////////////////////

#if NEEDS_PRIMITIVE_IDS

#if USE_PERPRIMITIVE_OUT

  // Used if we have less triangles than vertices per cluster.
  // Stores cluster-uniform outputs as perprimitive output.

  layout(location = 0)
  #if USE_EXT_MESH_SHADER
  perprimitiveEXT
  #else
  perprimitiveNV
  #endif
  in PrimitiveAttributes
  {
#if PACKED_PRIMITIVE
    uint packed;
#else
    uint clusterID;
    uint instanceID;
#endif
  }
  INPRIM;

  #if ALLOW_SHADING
  layout(location = 2) in Interpolants
  {
    vec3      wPos;
  }
  IN;
  #endif

#else

  // Otherwise rely on non-interpolated vertex outputs.

  layout(location = 0) in Interpolants
  {
    flat uint clusterID;
    flat uint instanceID;
  #if ALLOW_SHADING
    vec3 wPos;
  #endif
  }
  IN;

#endif

#endif

#if (!USE_DEPTH_ONLY && ALLOW_SHADING && (ALLOW_VERTEX_NORMALS || ALLOW_VERTEX_TEXCOORDS)) || (HAS_ALPHA_TEST && ALLOW_VERTEX_TEXCOORDS)
layout(location = 3) pervertexEXT in Interpolants2
{
  uint vertexID;
}
INBARY[];
#endif

///////////////////////////////////////////////////

layout(location = 0, index = 0) out vec4 out_Color;
#if USE_DLSS && ALLOW_SHADING && !USE_SW_RASTER
layout(location = 1, index = 0) out vec2 out_DlssMotion;
#endif
#if !HAS_ALPHA_TEST
layout(early_fragment_tests) in;
#endif
///////////////////////////////////////////////////


void main()
{
  vec4 wTangent  = vec4(1);
  vec3 wNormal   = vec3(1);
  vec2 oTexCoord = vec2(1);
  
#if !NEEDS_PRIMITIVE_IDS
  // depth only without alpha testing: this shader is never attached to a pipeline, the mesh
  // shader does not write the ids, so nothing may read them here either
  uint instanceID = 0;
  uint clusterID  = 0;
  uint triangleID = 0;
#elif PACKED_PRIMITIVE
  // the list the mesh shader drew from
  uint listIndex  = INPRIM.packed >> PACKED_TRIANGLE_BITS;
  uint triangleID = INPRIM.packed & ((1u << PACKED_TRIANGLE_BITS) - 1);
#if HAS_ALPHA_TEST
  ClusterInfo cinfo = build.renderClusterInfosAlpha.d[listIndex];
#else
  ClusterInfo cinfo = build.renderClusterInfos.d[listIndex];
#endif
  uint instanceID = cinfo.instanceID;
  uint clusterID  = cinfo.clusterID;
#elif USE_PERPRIMITIVE_OUT
  uint instanceID = INPRIM.instanceID;
  uint clusterID  = INPRIM.clusterID;
  uint triangleID = uint(gl_PrimitiveID);
#else
  uint instanceID = IN.instanceID;
  uint clusterID  = IN.clusterID;
  uint triangleID = uint(gl_PrimitiveID);
#endif

  RenderInstance instance = instances[instanceID];
#if USE_STREAMING
  Cluster_in clusterRef = Cluster_in(streaming.resident.clusters.d[clusterID]);
#else
  Geometry   geometry   = geometries[instance.geometryID];
  Cluster_in clusterRef = Cluster_in(geometry.preloadedClusters.d[clusterID]);
#endif

#if (!USE_DEPTH_ONLY && ALLOW_SHADING && (ALLOW_VERTEX_NORMALS || ALLOW_VERTEX_TEXCOORDS)) || (HAS_ALPHA_TEST && ALLOW_VERTEX_TEXCOORDS)
  Cluster    cluster    = clusterRef.d;
  #if ALLOW_VERTEX_NORMALS && ALLOW_SHADING
    uint32s_in oNormals   = Cluster_getVertexNormals(clusterRef);
  #endif
  #if ALLOW_VERTEX_TEXCOORDS
    vec2s_in   oTexCoords = Cluster_getVertexTexCoords(clusterRef);
  #endif

  uvec3 triangleIndices = uvec3(INBARY[0].vertexID, INBARY[1].vertexID, INBARY[2].vertexID);
#endif

#if ALLOW_SHADING
  #if ALLOW_VERTEX_NORMALS
    if(view.facetShading != 0 || (cluster.attributeBits & CLUSTER_ATTRIBUTE_VERTEX_NORMAL) == 0)
  #endif
    {
      wNormal = -cross(dFdx(IN.wPos), dFdy(IN.wPos));
      wNormal = normalize(wNormal);
    }
  #if ALLOW_VERTEX_NORMALS
    else
    {
      vec3 baryWeight   = gl_BaryCoordEXT;
      mat3 worldMatrixI = transpose(mat3(instance.worldMatrixI));

      uvec3 triNormalsPacked =
          uvec3(oNormals.d[triangleIndices.x], oNormals.d[triangleIndices.y], oNormals.d[triangleIndices.z]);
      vec3 triNormals[3];

      triNormals[0] = normal_unpack(triNormalsPacked.x);
      triNormals[1] = normal_unpack(triNormalsPacked.y);
      triNormals[2] = normal_unpack(triNormalsPacked.z);

      vec3 oNormal = baryWeight.x * triNormals[0] + baryWeight.y * triNormals[1] + baryWeight.z * triNormals[2];

      wNormal = normalize(vec3(oNormal * worldMatrixI));

      // Snap the shading normal into the hemisphere of the viewer-facing geometric normal. The
      // screen-space derivative normal always points toward the camera, so this puts wNormal on the
      // visible side regardless of the vertex-normal orientation. Handles all of: mirrored (negative
      // determinant) instances, where the inverse-transpose flips the normal to the wrong side; the
      // back side of two-sided geometry; and the mesh-shader winding swap. Matches the geometric-side
      // flip the path tracer applies via backFacing.
      vec3 wGeoNormal = -cross(dFdx(IN.wPos), dFdy(IN.wPos));
      if(dot(wNormal, wGeoNormal) < 0.0)
        wNormal = -wNormal;

  #if ALLOW_VERTEX_TANGENTS
      if((cluster.attributeBits & CLUSTER_ATTRIBUTE_VERTEX_TANGENT) != 0)
      {
        vec4 tangent0 = tangent_unpack(triNormals[0], triNormalsPacked.x >> ATTRENC_NORMAL_BITS);
        wTangent.w    = tangent0.w;

        vec3 oTangent = baryWeight.x * tangent0.xyz
                        + baryWeight.y * tangent_unpack(triNormals[1], triNormalsPacked.y >> ATTRENC_NORMAL_BITS).xyz
                        + baryWeight.z * tangent_unpack(triNormals[2], triNormalsPacked.z >> ATTRENC_NORMAL_BITS).xyz;

        wTangent.xyz = normalize(oTangent * worldMatrixI);
      }
  #endif
    }
  #endif
#endif

#if ALLOW_SHADING || HAS_ALPHA_TEST
  #if ALLOW_VERTEX_TEXCOORD_0
    #if !HAS_ALPHA_TEST
    if((cluster.attributeBits & CLUSTER_ATTRIBUTE_VERTEX_TEX_0) != 0)
    #endif
    {
      oTexCoord = gl_BaryCoordEXT.x * oTexCoords.d[triangleIndices.x]
                + gl_BaryCoordEXT.y * oTexCoords.d[triangleIndices.y]
                + gl_BaryCoordEXT.z * oTexCoords.d[triangleIndices.z];
    #if HAS_ALPHA_TEST
      uint texIndex = resolveAlphaMaskTextureIndex(instance, clusterRef, triangleID);

      if(texIndex != 0xFFFF && texture(bindlessTextures[nonuniformEXT(texIndex)], oTexCoord).a < 0.333)
      {
        discard;
        return;
      }
    #endif
    }
  #endif
#endif

  uint visData = clusterID;
  uint materialID = instance.materialID;
  
#if ALLOW_SHADING
  materialID = resolveMaterialID(instance, clusterRef, triangleID);
  if(view.visualize == VISUALIZE_LOD || view.visualize == VISUALIZE_GROUP)
  {
    if(view.visualize == VISUALIZE_LOD)
    {
      visData = floatBitsToUint(float(clusterRef.d.lodLevel) * instances[instanceID].maxLodLevelRcp);
    }
    else
    {
      uvec2 baseAddress = unpackUint2x32(uint64_t(clusterRef) - clusterRef.d.groupChildIndex * Cluster_size);
      visData           = baseAddress.x ^ baseAddress.y;
    }
  }
  else if(view.visualize == VISUALIZE_TRIANGLE)
  {
    visData = clusterID * 256 + triangleID;
  }
  else if(view.visualize == VISUALIZE_MATERIAL)
  {
    visData = materialID ^ 0x14325231;
  }

  out_Color.w = 1.f;
  {
    const float overHeadLight = 1.0f;
    const float ambientLight  = 0.7f;

    out_Color = shading(instanceID, materialID, IN.wPos, wNormal, wTangent, oTexCoord, visData, overHeadLight, ambientLight, texLodImplicit());

    vec3 eyeToPos = IN.wPos - view.viewMatrixI[3].xyz;
    float eyeDist = length(eyeToPos);
    out_Color.xyz = applyFog(out_Color.xyz, eyeToPos / eyeDist, eyeDist);
  #if DEBUG_VISUALIZATION
    if(view.doWireframe != 0)
    {
      out_Color.xyz = addWireframe(out_Color.xyz, gl_BaryCoordEXT, true, fwidthFine(gl_BaryCoordEXT));
    }
  #endif
  }
#else
  {
    //uint triangleCountMinusOne = clusterRef.d.triangleCountMinusOne;
    uint triangleCountMinusOne = CLUSTER_TRIANGLE_COUNT-1;
    float relative = (float(triangleID) / float(triangleCountMinusOne)) * 0.25 + 0.75;
    out_Color = vec4(colorizeID(visData) * relative, 1.0);
  }
#endif

#if USE_DLSS && ALLOW_SHADING && !USE_SW_RASTER
  out_DlssMotion = calculateMotionVector(IN.wPos, view.viewProjMatrixPrev, view.viewProjMatrix, view.viewportf);
#endif

#if 1
  uvec2 pixelCoord = uvec2(gl_FragCoord.xy);
  if(pixelCoord == view.mousePosition)
  {
    uint32_t packedClusterTriangleId = (clusterID << 8) | (triangleID & 0xFF);
    atomicMax(readback.clusterTriangleId, packPickingValue(packedClusterTriangleId, gl_FragCoord.z));
    atomicMax(readback.instanceId, packPickingValue(instanceID, gl_FragCoord.z));
    atomicMax(readback.materialId, packPickingValue(materialID, gl_FragCoord.z));
  }
#endif
}