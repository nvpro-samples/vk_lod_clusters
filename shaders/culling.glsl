/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/*

  Utility code for frustum and occlusion culling of 
  bounding boxes
  
*/

const float c_epsilon    = 1.2e-07f;
const float c_depthNudge = 2.0/float(1<<24);

bool intersectSize(vec4 clipMin, vec4 clipMax, float threshold)
{
  vec2 rect = (clipMax.xy - clipMin.xy) * 0.5 * view.viewportf.xy;
  vec2 clipThreshold = vec2(threshold);
  return any(greaterThan(rect,clipThreshold));
}

// The clip bounds of a cluster come from last frame's view, except in the second pass which tests with this frame's.
#if USE_TWO_PASS_CULLING
#define clipBoundsNeedRefresh() (build.cullPass == 0)
#else
#define clipBoundsNeedRefresh() (true)
#endif

#if USE_SW_RASTER || USE_HYBRID_SW_RASTER
// clipExtent unclamped, the clamped bounds shrink a cluster at the viewport border
bool intersectSize(vec2 clipExtent, float threshold, float scale)
{
  vec2 rect = clipExtent * 0.5 * scale * view.viewportf.xy;
  vec2 clipThreshold = vec2(threshold);

  return any(greaterThan(rect,clipThreshold));
}

// The longest edge relative to the bbox is an object space ratio. A non-uniform scale can
// stretch an edge more than the bbox, widen it by the largest over the smallest axis scale.
float swRasterRelativeSize(float relativeEdge, mat4x3 worldMatrix)
{
  vec3 scale = vec3(dot(worldMatrix[0], worldMatrix[0]), dot(worldMatrix[1], worldMatrix[1]), dot(worldMatrix[2], worldMatrix[2]));
  return relativeEdge * sqrt(max(max(scale.x, scale.y), scale.z) / min(min(scale.x, scale.y), scale.z));
}

// The relative size spreads the edge over the whole projected bbox, a cluster reaching from close to the camera into
// the distance has its near edges much larger on screen. The longest edge in pixels where the bbox is nearest,
// `edge` in object space, `wMin` the smallest clip w of the bbox corners.
float swRasterNearEdgePixels(float edge, mat4x3 worldMatrix, float wMin)
{
  vec3  scale     = vec3(dot(worldMatrix[0], worldMatrix[0]), dot(worldMatrix[1], worldMatrix[1]), dot(worldMatrix[2], worldMatrix[2]));
  float pixelUnit = 0.5 * max(abs(view.projMatrix[0][0]) * view.viewportf.x, abs(view.projMatrix[1][1]) * view.viewportf.y);
  return edge * sqrt(max(max(scale.x, scale.y), scale.z)) * pixelUnit / max(wMin, 1e-6);
}

bool swRasterLarger(vec2 clipExtent, float threshold, float scale, float nearEdgePixels)
{
  return nearEdgePixels > threshold || intersectSize(clipExtent, threshold, scale);
}
#endif

#if USE_HYBRID_SW_RASTER
// Hybrid path: small clusters go to the compute raster, the second pass decides again for its
// own. Alpha tested ones stay with the fragment shader's test.
bool hybridClusterUsesSW(vec4 clipMin, vec4 clipMax, vec2 clipExtent, bool clipValid, BBox bbox, mat4x3 worldMatrix, uint instanceID, uint clusterState)
{
  float relativeSize = swRasterRelativeSize(bbox.longestEdge / length(bbox.hi - bbox.lo), worldMatrix);
  bool  useSW        = clipValid && clipMin.z > 0 && clipMax.z < 1
                && !intersectSize(clipExtent, build.swRasterThreshold, relativeSize);
#if HAS_ALPHA_TEST
  uint opaqueStatus = instances[instanceID].opaqueStatus;
  useSW = useSW && opaqueStatus != SHADERIO_OPAQUE_STATUS_ALPHAMASKED
          && !(opaqueStatus == SHADERIO_OPAQUE_STATUS_MIXED && (clusterState & CLUSTER_STATE_ALPHAMASKED) != 0);
#endif
  return useSW;
}
#endif

vec4 getClip(vec4 hPos, out bool valid) {
  valid = !(-c_epsilon < hPos.w && hPos.w < c_epsilon);
  return vec4(hPos.xyz / abs(hPos.w), hPos.w);
}

uint getCullBits(vec4 hPos)
{
  uint cullBits = 0;
  cullBits |= hPos.x < -hPos.w ?  1 : 0;
  cullBits |= hPos.x >  hPos.w ?  2 : 0;
  cullBits |= hPos.y < -hPos.w ?  4 : 0;
  cullBits |= hPos.y >  hPos.w ?  8 : 0;
  cullBits |= hPos.z <  0      ? 16 : 0;
  cullBits |= hPos.z >  hPos.w ? 32 : 0;
  cullBits |= hPos.w <= 0      ? 64 : 0; 
  return cullBits;
}

vec4 getBoxCorner(vec3 bboxMin, vec3 bboxMax, int n)
{
  bvec3 useMax = bvec3((n & 1) != 0, (n & 2) != 0, (n & 4) != 0);
  return vec4(mix(bboxMin, bboxMax, useMax),1);
}

// oClipextent: xy size of the unclamped bounds
bool intersectFrustum(mat4 viewProjMatrix, vec3 bboxMin, vec3 bboxMax, mat4x3 worldTM, out vec4 oClipmin, out vec4 oClipmax, out bool oClipvalid, out vec2 oClipextent)
{
  //vec3 bboxDim = (bboxMax - bboxMin) * 0.5;
  //vec3 bboxCtr = (bboxMax + bboxMin) * 0.5;
  //float len = length(bboxDim);
  //bboxDim = max(bboxDim, vec3(len * 0.1));
  //bboxMax = bboxCtr + bboxDim;
  //bboxMin = bboxCtr - bboxDim;

  mat4 worldViewProjTM = viewProjMatrix * toMat4(worldTM);
  bool valid;
  // clipspace bbox
  vec4 hPos     = worldViewProjTM * getBoxCorner(bboxMin, bboxMax, 0);
  vec4 clip     = getClip(hPos, valid);
  uint andBits  = getCullBits(hPos);
  uint orBits   = andBits;
  vec4 clipMin  = clip;
  vec4 clipMax  = clip;
  bool clipValid = valid;
  
  [[unroll]]
  for (int n = 1; n < 8; n++){
    hPos  = worldViewProjTM * getBoxCorner(bboxMin, bboxMax, n);
    clip  = getClip(hPos, valid);
    uint bits = getCullBits(hPos);
    orBits |= bits;
    andBits &= bits;
    clipMin = min(clipMin,clip);
    clipMax = max(clipMax,clip);

    clipValid = clipValid && valid;
  }
  
  // also detect whether to avoid occlusion culling lookups
  // 16 nearplane / 64 eye crossing
  clipValid = clipValid && (orBits & (16u | 64u)) == 0u;

  oClipvalid = clipValid;
  oClipmin = vec4(clamp(clipMin.xy, vec2(-1), vec2(1)), clipMin.zw);
  oClipmax = vec4(clamp(clipMax.xy, vec2(-1), vec2(1)), clipMax.zw);
  oClipextent = clipMax.xy - clipMin.xy;

  //return true;
  return andBits == 0;
}

bool intersectFrustum(mat4 viewProjMatrix, vec3 bboxMin, vec3 bboxMax, mat4x3 worldTM, out vec4 oClipmin, out vec4 oClipmax, out bool oClipvalid)
{
  vec2 clipExtent;
  return intersectFrustum(viewProjMatrix, bboxMin, bboxMax, worldTM, oClipmin, oClipmax, oClipvalid, clipExtent);
}

// conservative sphere vs. the six clip planes (Gribb-Hartmann), world space
bool intersectFrustumSphere(mat4 viewProjMatrix, vec4 sphere)
{
  vec4 row0 = vec4(viewProjMatrix[0][0], viewProjMatrix[1][0], viewProjMatrix[2][0], viewProjMatrix[3][0]);
  vec4 row1 = vec4(viewProjMatrix[0][1], viewProjMatrix[1][1], viewProjMatrix[2][1], viewProjMatrix[3][1]);
  vec4 row2 = vec4(viewProjMatrix[0][2], viewProjMatrix[1][2], viewProjMatrix[2][2], viewProjMatrix[3][2]);
  vec4 row3 = vec4(viewProjMatrix[0][3], viewProjMatrix[1][3], viewProjMatrix[2][3], viewProjMatrix[3][3]);

  vec4 planes[6] = vec4[6](row3 + row0, row3 - row0, row3 + row1, row3 - row1, row2, row3 - row2);
  vec4 center    = vec4(sphere.xyz, 1);

  bool inside = true;
  [[unroll]]
  for (int i = 0; i < 6; i++)
  {
    inside = inside && dot(planes[i], center) >= -sphere.w * length(planes[i].xyz);
  }
  return inside;
}

#if USE_INSTANCE_PRECULL
// outside every frustum this pass tests, the instance needs no instance or geometry loads
bool instancePreCulled(uint instanceID)
{
  vec4 sphere = build.instanceSpheres.d[instanceID];
#if USE_TWO_PASS_CULLING
  bool inside = intersectFrustumSphere(build.cullPass == 0 ? build.cullViewProjMatrixLast : build.cullViewProjMatrix, sphere);
#if USE_TWO_PASS_REJECT_LISTS
  // the first pass also records rejects within the current frustum
  inside = inside || (build.cullPass == 0 && intersectFrustumSphere(build.cullViewProjMatrix, sphere));
#endif
  return !inside;
#else
  return !intersectFrustumSphere(build.cullViewProjMatrixLast, sphere);
#endif
}
#endif

// frustum test without the clipspace bounds, saves the per corner divide.
// used to drop items that cannot reappear in the second cull pass.
bool intersectFrustumOnly(mat4 viewProjMatrix, vec3 bboxMin, vec3 bboxMax, mat4x3 worldTM)
{
  mat4 worldViewProjTM = viewProjMatrix * toMat4(worldTM);

  uint andBits = getCullBits(worldViewProjTM * getBoxCorner(bboxMin, bboxMax, 0));

  [[unroll]]
  for (int n = 1; n < 8; n++){
    andBits &= getCullBits(worldViewProjTM * getBoxCorner(bboxMin, bboxMax, n));
  }

  return andBits == 0;
}

#ifndef CULLING_NO_HIZ
bool intersectHiz(vec4 clipMin, vec4 clipMax, uint idx)
{
  clipMin.xy = clipMin.xy * 0.5 + 0.5;
  clipMax.xy = clipMax.xy * 0.5 + 0.5;
  
  clipMin.xy *= view.hizSizeFactors;
  clipMax.xy *= view.hizSizeFactors;
   
  clipMin.xy = min(clipMin.xy, view.hizSizeFactors);
  clipMax.xy = min(clipMax.xy, view.hizSizeFactors);
  
  vec2  size = (clipMax.xy - clipMin.xy);
  float maxSize = max(size.x * view.hizSize.x, size.y * view.hizSize.y);

  // round up to ensure the 2x2 footprint we sample covers the entire box.
  float mipLevel = ceil(log2(maxSize));

  // optimization from niagara renderer by Arseny Kapoulkine.
  // https://github.com/zeux/niagara/commit/acb8c838ef0413bf101d02177b66a84dcfed210d
  // use finer mip if our samples can fit in grid without straddling
  vec2 fineMipSize = view.hizSize * exp2(1 - mipLevel);
  mipLevel -= float(all(lessThanEqual(fract(clipMin.xy * fineMipSize) + size * fineMipSize, vec2(2.0))));

  // center at most on the mip's last valid texel, so the 2x2 footprint stays on texels the build wrote
  vec2 mipSize = view.hizSize * exp2(-max(mipLevel, 0.0));
  vec2 uv      = min((clipMin.xy + clipMax.xy) * 0.5, (ceil(view.hizSizeFactors * mipSize) - 1.0) / mipSize);

#if USE_TWO_PASS_CULLING
  float depth = textureLod(texHizFar[idx], uv, mipLevel).r;
#else
  float depth = textureLod(texHizFar, uv, mipLevel).r;
#endif
  bool result = clipMax.z >= depth - c_depthNudge;

  return result;
}
#endif

////////////////////////////////////////////////////////////////////////////

struct RasterVertex {
  vec2  xy;
  float z;
};

vec2 getScreenPos(vec4 hPos)
{
  return vec2(((hPos.xy/hPos.w) * 0.5 + 0.5) * view.viewportf.xy);
}

RasterVertex getRasterVertex(vec4 hPos)
{
  RasterVertex vtx;
  vtx.xy       = getScreenPos(hPos);
  vtx.z        = hPos.z/hPos.w;

  return vtx;
}

bool isFrontFacingSW(RasterVertex a, RasterVertex b, RasterVertex c)
{
  vec2 ab = b.xy - a.xy;
  vec2 ac = c.xy - a.xy;
  float cross_product = ab.y * ac.x - ab.x * ac.y;
  return cross_product >= 0;
}

bool isFrontFacingHW(vec4 ha, vec4 hb, vec4 hc)
{
  // https://zeux.io/2023/04/28/triangle-backface-culling/
  return determinant(mat3(ha.xyw, hb.xyw, hc.xyw)) <= 0;
}

void pixelBboxEpsilon(inout vec2 pixelMin, inout vec2 pixelMax)
{
  // apply some safety around the bbox to take into account fixed point rasterization
  // (our rasterization grid is 1/256)

  const float epsilon = (1.0 / 256);
  pixelMin -= epsilon;
  pixelMax += epsilon;
  pixelMin = round(pixelMin);
  pixelMax = round(pixelMax);
}

bool pixelBboxCull(vec2 pixelMin, vec2 pixelMax){
  // bbox culling
  bool cull = ( ( pixelMin.x == pixelMax.x) || ( pixelMin.y == pixelMax.y));
  return cull;
}

bool pixelViewportCull(vec2 pixelMin, vec2 pixelMax)
{
  return ((pixelMax.x < 0) || (pixelMin.x >= view.viewportf.x) || (pixelMax.y < 0) || (pixelMin.y >= view.viewportf.y));
}

bool testTrianglePixel(vec2 a, vec2 b, vec2 c, bool frustum, out vec2 pixelMin, out vec2 pixelMax)
{
  // compute the min and max in each X and Y direction
  pixelMin = min(a,min(b,c));
  pixelMax = max(a,max(b,c));

  pixelBboxEpsilon(pixelMin, pixelMax);

  // we may not test against frustum / viewport, given the hierarchical culling was doing that on a cluster level already
  if (frustum && pixelViewportCull(pixelMin, pixelMax)) return false;

  if (pixelBboxCull(pixelMin, pixelMax)) return false;
  
  return true;
}

bool testTriangleSW(RasterVertex a, RasterVertex b, RasterVertex c, out vec2 pixelMin, out vec2 pixelMax, out float triArea)
{
  // back face culling
  vec2 ab = b.xy - a.xy;
  vec2 ac = c.xy - a.xy;
  float cross_product = ab.y * ac.x - ab.x * ac.y;   

  triArea = cross_product;
#if !USE_FORCED_TWO_SIDED
  if (cross_product < 0) return false;
#endif

  return testTrianglePixel(a.xy, b.xy, c.xy, false, pixelMin, pixelMax);
}

bool testTriangleHW(vec4 ha, vec4 hb, vec4 hc)
{  
#if !USE_FORCED_TWO_SIDED
  if (!isFrontFacingHW(ha,hb,hc))
  {
    return false;
  }
#endif

  RasterVertex a = getRasterVertex(ha);
  RasterVertex b = getRasterVertex(hb);
  RasterVertex c = getRasterVertex(hc);

  vec2 pixelMin;
  vec2 pixelMax;
  
  return testTrianglePixel(a.xy, b.xy, c.xy, false, pixelMin, pixelMax);
}


