/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <volk.h>
#include <nvutils/alignment.hpp>
#include <fmt/format.h>

#include "renderer.hpp"
#include "../shaders/shaderio.h"

namespace lodclusters {

class RendererRasterClustersLod : public Renderer
{
public:
  virtual bool init(Resources& res, RenderScene& rscene, const RendererConfig& config) override;
  virtual void render(VkCommandBuffer primary, Resources& res, RenderScene& rscene, const FrameConfig& frame, nvvk::ProfilerGpuTimer& profiler) override;
  virtual void updatedFrameBuffer(Resources& res, RenderScene& rscene) override;
  virtual void deinit(Resources& res) override;

private:
  bool initShaders(Resources& res, RenderScene& scene);

  struct Shaders
  {
    Shader graphicsMesh;
    Shader graphicsFragment;

    Shader graphicsMeshAlpha;
    Shader graphicsFragmentAlpha;

    Shader computeTraversalPresort;
    Shader computeTraversalInit;
    Shader computeTraversalRun;
    Shader computeTraversalGroups;
    Shader computeTraversalRejectClusters;

    Shader computeBuildSetup;

    Shader computeRaster;
    Shader computeRasterAlpha;
    Shader graphicsAtomicMerge;
  };

  struct Pipelines
  {
    VkPipeline graphicsMesh                   = nullptr;
    VkPipeline graphicsMeshAlpha              = nullptr;
    VkPipeline graphicsBboxes                 = nullptr;
    VkPipeline computeTraversalPresort        = nullptr;
    VkPipeline computeTraversalInit           = nullptr;
    VkPipeline computeTraversalRun            = nullptr;
    VkPipeline computeTraversalGroups         = nullptr;
    VkPipeline computeTraversalRejectClusters = nullptr;
    VkPipeline computeBuildSetup              = nullptr;
    VkPipeline computeRaster                  = nullptr;
    VkPipeline computeRasterAlpha             = nullptr;
    VkPipeline graphicsAtomicMerge            = nullptr;
  };

  Shaders            m_shaders;
  Pipelines          m_pipelines;
  VkShaderStageFlags m_stageFlags{};
  VkPipelineLayout   m_pipelineLayout{};

  nvvk::DescriptorPack m_dsetPack;

  nvvk::Buffer m_sceneBuildBuffer;
  nvvk::Buffer m_sceneTraversalBuffer;
  nvvk::Buffer m_sceneDataBuffer;
  nvvk::Buffer m_instanceSphereBuffer;

  shaderio::SceneBuilding m_sceneBuildShaderio;

  // two pass culling continues the second pass from what the first pass rejected
  bool m_useRejectLists = false;
  // the merge resets what it reads, a new image needs one clear
  bool m_rasterAtomicCleared = false;
};

bool RendererRasterClustersLod::initShaders(Resources& res, RenderScene& rscene)
{
  if(m_config.useComputeRaster && (m_config.useShading || !m_config.useCulling))
  {
    return initFailed("compute rasterization requires the visibility buffer and culling");
  }

  if(!initBasicShaders(res, rscene, true))
  {
    return false;
  }

  shaderc::CompileOptions options = res.makeCompilerOptions();

  uint32_t meshletTriangles = rscene.scene->m_maxClusterTriangles;
  uint32_t meshletVertices  = rscene.scene->m_maxClusterVertices;
  LOGI("mesh shader config: %d triangles %d vertices\n", meshletTriangles, meshletVertices);

  options.AddMacroDefinition("SUBGROUP_SIZE", fmt::format("{}", res.m_physicalDeviceInfo.properties11.subgroupSize));
  options.AddMacroDefinition("USE_16BIT_DISPATCH", fmt::format("{}", res.m_use16bitDispatch ? 1 : 0));
  options.AddMacroDefinition("CLUSTER_VERTEX_COUNT", fmt::format("{}", meshletVertices));
  options.AddMacroDefinition("CLUSTER_TRIANGLE_COUNT", fmt::format("{}", meshletTriangles));
  options.AddMacroDefinition("GROUP_CLUSTER_COUNT", fmt::format("{}", rscene.scene->m_config.clusterGroupSize));
  options.AddMacroDefinition("TARGETS_RASTERIZATION", "1");
  options.AddMacroDefinition("USE_STREAMING", rscene.useStreaming ? "1" : "0");
  options.AddMacroDefinition("USE_SORTING", m_config.useSorting ? "1" : "0");
  options.AddMacroDefinition("USE_CULLING", m_config.useCulling ? "1" : "0");
  options.AddMacroDefinition("USE_PRIMITIVE_CULLING", m_config.useCulling && m_config.usePrimitiveCulling ? "1" : "0");
  options.AddMacroDefinition("USE_PACKED_PRIMITIVE", "1");
  options.AddMacroDefinition("USE_TWO_PASS_CULLING", m_config.useCulling && m_config.useTwoPassCulling ? "1" : "0");
  options.AddMacroDefinition("USE_TWO_PASS_REJECT_LISTS", m_useRejectLists ? "1" : "0");
  options.AddMacroDefinition("USE_INSTANCE_PRECULL", m_config.useCulling ? "1" : "0");
  options.AddMacroDefinition("USE_RENDER_STATS", m_config.useRenderStats ? "1" : "0");
  options.AddMacroDefinition("USE_DLSS", m_config.useDlss ? "1" : "0");
  options.AddMacroDefinition("USE_DLSS_GUIDE_BUFFERS", "0");
  options.AddMacroDefinition("USE_BLAS_REUSE", "0");
  options.AddMacroDefinition("USE_BLAS_SHARING", "0");
  options.AddMacroDefinition("USE_BLAS_MERGING", "0");
  options.AddMacroDefinition("USE_BLAS_CACHING", "0");
  options.AddMacroDefinition("USE_DISCRETE_LOD", m_config.useDiscreteLod ? "1" : "0");
  options.AddMacroDefinition("USE_EXT_MESH_SHADER", fmt::format("{}", m_config.useEXTmeshShader ? 1 : 0));
  options.AddMacroDefinition("MESHSHADER_WORKGROUP_SIZE", fmt::format("{}", m_meshShaderWorkgroupSize));
  options.AddMacroDefinition("MESHSHADER_BBOX_COUNT", fmt::format("{}", m_meshShaderBoxes));
  options.AddMacroDefinition("ALLOW_VERTEX_NORMALS", rscene.scene->m_hasVertexNormals && res.m_supportsBarycentrics ? "1" : "0");
  options.AddMacroDefinition("ALLOW_VERTEX_TANGENTS", rscene.scene->m_hasVertexTangents && res.m_supportsBarycentrics ? "1" : "0");
  options.AddMacroDefinition("ALLOW_VERTEX_TEXCOORDS",
                             rscene.scene->m_hasVertexTexCoord0 || rscene.scene->m_hasVertexTexCoord1 ? "1" : "0");
  options.AddMacroDefinition("ALLOW_VERTEX_TEXCOORD_0", rscene.scene->m_hasVertexTexCoord0 ? "1" : "0");
  options.AddMacroDefinition("ALLOW_VERTEX_TEXCOORD_1", rscene.scene->m_hasVertexTexCoord1 ? "1" : "0");
  options.AddMacroDefinition("ALLOW_SHADING", m_config.useShading && !m_config.useComputeRaster ? "1" : "0");
  options.AddMacroDefinition("USE_DEPTH_ONLY", !m_config.useShading && m_config.useDepthOnly ? "1" : "0");
  options.AddMacroDefinition("DEBUG_VISUALIZATION", m_config.useDebugVisualization && res.m_supportsBarycentrics ? "1" : "0");
  options.AddMacroDefinition("USE_SW_RASTER", m_config.useComputeRaster ? "1" : "0");
  options.AddMacroDefinition("USE_TWO_SIDED", rscene.scene->m_hasTwoSided && !m_config.forceTwoSided ? "1" : "0");
  options.AddMacroDefinition("USE_FORCED_TWO_SIDED", m_config.forceTwoSided ? "1" : "0");
  options.AddMacroDefinition("USE_PERSISTENT_TRAVERSAL_KERNEL", m_config.usePersistentTraversal ? "1" : "0");
  options.AddMacroDefinition("TRAVERSAL_VULKAN_MEMORY_MODEL",
                             m_config.usePersistentTraversal && m_config.useVulkanMemoryModel ? "1" : "0");
  options.AddMacroDefinition("TRAVERSAL_ATOMIC_LOAD_STORE", m_config.useAtomicLoadStore ? "1" : "0");
  options.AddMacroDefinition("HAS_TEXTURED_MATERIALS", rscene.scene->m_hasTexturedMaterials ? "1" : "0");
  options.AddMacroDefinition("USE_HIT_STREAMING", "0");
  options.AddMacroDefinition("USE_HIT_STREAMING_LOD", "0");

  shaderc::CompileOptions optionsNoAlpha = options;
  optionsNoAlpha.AddMacroDefinition("HAS_ALPHA_TEST", "0");
  options.AddMacroDefinition("HAS_ALPHA_TEST", rscene.scene->m_hasAlphaMask ? "1" : "0");

  const char* meshShaderFile = m_config.useEXTmeshShader ? "render_raster_clusters.mesh.glsl" : "render_raster_clusters_nv.mesh.glsl";

  res.compileShader(m_shaders.graphicsMesh, VK_SHADER_STAGE_MESH_BIT_NV, meshShaderFile, &optionsNoAlpha, "noalpha");
  res.compileShader(m_shaders.graphicsFragment, VK_SHADER_STAGE_FRAGMENT_BIT, "render_raster.frag.glsl", &optionsNoAlpha, "noalpha");

  res.compileShader(m_shaders.graphicsMeshAlpha, VK_SHADER_STAGE_MESH_BIT_NV, meshShaderFile, &options, "alpha");
  res.compileShader(m_shaders.graphicsFragmentAlpha, VK_SHADER_STAGE_FRAGMENT_BIT, "render_raster.frag.glsl", &options, "alpha");

  res.compileShader(m_shaders.computeTraversalPresort, VK_SHADER_STAGE_COMPUTE_BIT, "traversal_presort.comp.glsl", &options);
  res.compileShader(m_shaders.computeTraversalInit, VK_SHADER_STAGE_COMPUTE_BIT,
                    m_config.useDiscreteLod ? "traversal_init_discrete_lod.comp.glsl" : "traversal_init.comp.glsl", &options);
  res.compileShader(m_shaders.computeTraversalRun, VK_SHADER_STAGE_COMPUTE_BIT, "traversal_run.comp.glsl", &options);
  res.compileShader(m_shaders.computeTraversalGroups, VK_SHADER_STAGE_COMPUTE_BIT, "traversal_run_groups.comp.glsl", &options);
  if(m_useRejectLists)
  {
    res.compileShader(m_shaders.computeTraversalRejectClusters, VK_SHADER_STAGE_COMPUTE_BIT,
                      "traversal_reject_clusters.comp.glsl", &options);
  }
  res.compileShader(m_shaders.computeBuildSetup, VK_SHADER_STAGE_COMPUTE_BIT, "build_setup.comp.glsl", &options);

  if(m_config.useComputeRaster)
  {
    res.compileShader(m_shaders.computeRaster, VK_SHADER_STAGE_COMPUTE_BIT, "render_raster_clusters_sw.comp.glsl",
                      &optionsNoAlpha, "noalpha");
    res.compileShader(m_shaders.computeRasterAlpha, VK_SHADER_STAGE_COMPUTE_BIT, "render_raster_clusters_sw.comp.glsl",
                      &options, "alpha");
    res.compileShader(m_shaders.graphicsAtomicMerge, VK_SHADER_STAGE_FRAGMENT_BIT, "fullscreen_raster_atomic.frag.glsl", &options);
  }

  return res.verifyShaders(m_shaders);
}

bool RendererRasterClustersLod::init(Resources& res, RenderScene& rscene, const RendererConfig& config)
{
  m_resourceReservedUsage = {};
  m_config                = config;
  m_rasterAtomicCleared   = false;
  // partitions are a ray tracing feature
  m_config.usePartitions        = false;
  m_config.usePtlas             = false;
  m_config.usePartitionEarlyOut = false;
  res.setFramebufferUseRasterization(true);
  res.setFramebufferUseVisibilityBuffer(false);
#if USE_DLSS
  // NGX is only initialized once DLSS is requested
  m_config.useDlss = m_config.useDlss
                     && (!res.m_frameBuffer.dlssUpscaler.isInitialized() || res.m_frameBuffer.dlssUpscaler.isAvailable());
  res.setFramebufferDlss(m_config.useDlss ? Resources::DlssMode::eSuperResolution : Resources::DlssMode::eNone, m_config.dlssQuality);
  // setFramebufferDlss falls back to eNone if the upscaler fails to initialize at
  // runtime; reflect that before compiling shaders / building pipelines so they all
  // take the native path consistently.
  m_config.useDlss = m_config.useDlss && res.m_frameBuffer.dlssMode == Resources::DlssMode::eSuperResolution;
#else
  m_config.useDlss = false;
#endif
  m_maxRenderClusters = 1u << m_config.numRenderClusterBits;
  m_maxTraversalTasks = 1u << m_config.numTraversalTaskBits;
  m_useRejectLists    = m_config.useCulling && m_config.useTwoPassCulling && m_config.useTwoPassRejectLists;

  // see PACKED_PRIMITIVE, every list index must fit above the triangle
  if(m_config.numRenderClusterBits > 32 - PACKED_TRIANGLE_BITS)
  {
    return initFailed(fmt::format("rasterization supports at most {} render cluster bits", 32 - PACKED_TRIANGLE_BITS));
  }

  // the persistent kernel's Vulkan memory model variant uses device scope atomics
  if(!res.m_physicalDeviceInfo.features12.vulkanMemoryModelDeviceScope)
  {
    m_config.useVulkanMemoryModel = false;
  }

  if(!initShaders(res, rscene))
  {
    return initFailed("shaders failed to compile");
  }

  if(!rscene.updateClasRequired(false))
  {
    return initFailed("CLAS update failed");
  }

  initBasics(res, rscene);

  m_resourceReservedUsage.geometryMemBytes   = rscene.getGeometrySize(true);
  m_resourceReservedUsage.operationsMemBytes = logMemoryUsage(rscene.getOperationsSize(), "operations", "rscene total");

  {
    res.createBuffer(m_sceneBuildBuffer, sizeof(shaderio::SceneBuilding),
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    NVVK_DBG_NAME(m_sceneBuildBuffer.buffer);
    m_resourceReservedUsage.operationsMemBytes += logMemoryUsage(m_sceneBuildBuffer.bufferSize, "operations", "build shaderio");

    memset(&m_sceneBuildShaderio, 0, sizeof(m_sceneBuildShaderio));
    m_sceneBuildShaderio.numRenderInstances = uint32_t(m_renderInstances.size());
    m_sceneBuildShaderio.numGeometries      = uint32_t(rscene.scene->getActiveGeometryCount());
    m_sceneBuildShaderio.maxRenderClusters  = uint32_t(1u << m_config.numRenderClusterBits);
    m_sceneBuildShaderio.maxTraversalInfos  = uint32_t(1u << m_config.numTraversalTaskBits);

    m_sceneBuildShaderio.indirectDispatchGroups.gridY          = 1;
    m_sceneBuildShaderio.indirectDispatchGroups.gridZ          = 1;
    m_sceneBuildShaderio.indirectDispatchRejectInstances.gridY = 1;
    m_sceneBuildShaderio.indirectDispatchRejectInstances.gridZ = 1;
    m_sceneBuildShaderio.indirectDispatchRejectClusters.gridY  = 1;
    m_sceneBuildShaderio.indirectDispatchRejectClusters.gridZ  = 1;
    m_sceneBuildShaderio.indirectDrawClustersEXT.gridZ         = 1;
    m_sceneBuildShaderio.indirectDrawClustersNV.first          = 0;
    m_sceneBuildShaderio.indirectDispatchClustersSW.gridY      = 1;
    m_sceneBuildShaderio.indirectDispatchClustersSW.gridZ      = 1;
    m_sceneBuildShaderio.indirectDrawClustersAlphaEXT.gridZ    = 1;
    m_sceneBuildShaderio.indirectDrawClustersAlphaNV.first     = 0;
    m_sceneBuildShaderio.indirectDispatchClustersAlphaSW.gridY = 1;
    m_sceneBuildShaderio.indirectDispatchClustersAlphaSW.gridZ = 1;

    BufferRanges mem = {};
    m_sceneBuildShaderio.renderClusterInfos =
        mem.append(sizeof(shaderio::ClusterInfo) * m_sceneBuildShaderio.maxRenderClusters, 8);
    if(rscene.scene->m_hasAlphaMask)
    {
      m_sceneBuildShaderio.renderClusterInfosAlpha =
          mem.append(sizeof(shaderio::ClusterInfo) * m_sceneBuildShaderio.maxRenderClusters, 8);
    }

    if(m_config.useComputeRaster)
    {
      m_sceneBuildShaderio.renderClusterInfosSW =
          mem.append(sizeof(shaderio::ClusterInfo) * m_sceneBuildShaderio.maxRenderClusters, 8);
      if(rscene.scene->m_hasAlphaMask)
      {
        m_sceneBuildShaderio.renderClusterInfosAlphaSW =
            mem.append(sizeof(shaderio::ClusterInfo) * m_sceneBuildShaderio.maxRenderClusters, 8);
      }
    }

    if(m_config.useSorting)
    {
      m_sceneBuildShaderio.instanceSortKeys   = mem.append(sizeof(uint32_t) * m_renderInstances.size(), 4);
      m_sceneBuildShaderio.instanceSortValues = mem.append(sizeof(uint32_t) * m_renderInstances.size(), 4);
    }

    m_sceneBuildShaderio.traversalGroupInfos = mem.append(sizeof(uint64_t) * m_sceneBuildShaderio.maxTraversalInfos, 8);

    if(m_config.useDiscreteLod)
    {
      m_sceneBuildShaderio.geometryCachedRetain = mem.append(sizeof(uint32_t) * m_sceneBuildShaderio.numGeometries, 4);
    }

    // two pass culling and VISUALIZE_DISCRETE_LOD both read the instance state
    m_sceneBuildShaderio.instanceVisibility = mem.append(sizeof(uint8_t) * m_renderInstances.size(), 4);

    // one reject bit per cluster of a group
    const uint32_t rejectMaskWords = (rscene.scene->m_config.clusterGroupSize + 31) / 32;

    if(m_useRejectLists)
    {
      m_sceneBuildShaderio.rejectInstances  = mem.append(sizeof(uint32_t) * m_renderInstances.size(), 4);
      m_sceneBuildShaderio.rejectGroupInfos = mem.append(sizeof(uint64_t) * m_sceneBuildShaderio.maxTraversalInfos, 8);
      m_sceneBuildShaderio.rejectClusterMasks =
          mem.append(sizeof(uint32_t) * m_sceneBuildShaderio.maxTraversalInfos * rejectMaskWords, 4);
    }

    res.createBuffer(m_sceneDataBuffer, mem.getSize(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    NVVK_DBG_NAME(m_sceneDataBuffer.buffer);

    if(m_config.useCulling)
    {
      // world space bounding spheres, the frustum precull reads them instead of the full instance
      std::vector<glm::vec4> spheres(m_renderInstances.size());
      for(size_t i = 0; i < spheres.size(); i++)
      {
        const shaderio::BBox& bbox = rscene.scene->m_instances[i].bbox;
        spheres[i]                 = glm::vec4((bbox.lo + bbox.hi) * 0.5f, glm::length(bbox.hi - bbox.lo) * 0.5f);
      }
      res.createBuffer(m_instanceSphereBuffer, sizeof(glm::vec4) * spheres.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
      NVVK_DBG_NAME(m_instanceSphereBuffer.buffer);
      res.simpleUploadBuffer(m_instanceSphereBuffer, spheres.data());
      m_resourceReservedUsage.operationsMemBytes +=
          logMemoryUsage(m_instanceSphereBuffer.bufferSize, "operations", "instance spheres");
      m_sceneBuildShaderio.instanceSpheres = m_instanceSphereBuffer.address;
    }
    m_resourceReservedUsage.operationsMemBytes += logMemoryUsage(m_sceneDataBuffer.bufferSize, "operations", "build data");

    m_sceneBuildShaderio.renderClusterInfos += m_sceneDataBuffer.address;
    if(rscene.scene->m_hasAlphaMask)
    {
      m_sceneBuildShaderio.renderClusterInfosAlpha += m_sceneDataBuffer.address;
    }

    m_sceneBuildShaderio.instanceSortKeys += m_sceneDataBuffer.address;
    m_sceneBuildShaderio.instanceSortValues += m_sceneDataBuffer.address;
    m_sceneBuildShaderio.traversalGroupInfos += m_sceneDataBuffer.address;

    if(m_config.useDiscreteLod)
    {
      m_sceneBuildShaderio.geometryCachedRetain += m_sceneDataBuffer.address;
    }

    if(m_config.useComputeRaster)
    {
      m_sceneBuildShaderio.renderClusterInfosSW += m_sceneDataBuffer.address;
      if(rscene.scene->m_hasAlphaMask)
      {
        m_sceneBuildShaderio.renderClusterInfosAlphaSW += m_sceneDataBuffer.address;
      }
    }
    m_sceneBuildShaderio.instanceVisibility += m_sceneDataBuffer.address;
    if(m_useRejectLists)
    {
      m_sceneBuildShaderio.rejectInstances += m_sceneDataBuffer.address;
      m_sceneBuildShaderio.rejectGroupInfos += m_sceneDataBuffer.address;
      m_sceneBuildShaderio.rejectClusterMasks += m_sceneDataBuffer.address;
      // `traversalGroupInfos` is swapped to the reject array for the second pass,
      // the cluster reject masks stay indexed by the first pass' slots
      m_sceneBuildShaderio.pass0GroupInfos = m_sceneBuildShaderio.traversalGroupInfos;
    }

    // second pass gets its own node queue, both halves are covered by the per-frame
    // clear that the persistent traversal kernel's read-ahead depends on
    res.createBuffer(m_sceneTraversalBuffer,
                     sizeof(uint64_t) * m_sceneBuildShaderio.maxTraversalInfos * (m_useRejectLists ? 2 : 1),
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    NVVK_DBG_NAME(m_sceneTraversalBuffer.buffer);
    m_resourceReservedUsage.operationsMemBytes += logMemoryUsage(m_sceneTraversalBuffer.bufferSize, "operations", "build traversal");

    m_sceneBuildShaderio.traversalNodeInfos = m_sceneTraversalBuffer.address;
    if(m_useRejectLists)
    {
      m_sceneBuildShaderio.rejectNodeInfos = m_sceneTraversalBuffer.address + sizeof(uint64_t) * m_sceneBuildShaderio.maxTraversalInfos;
    }
  }

  updateBasicDescriptors(res, rscene, &m_sceneBuildBuffer);

  if(rscene.useStreaming)
  {
    rscene.sceneStreaming.updateBindings(m_sceneBuildBuffer);
  }

  {
    m_stageFlags = VK_SHADER_STAGE_MESH_BIT_NV | VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

    nvvk::DescriptorBindings bindings;
    bindings.addBinding(BINDINGS_FRAME_UBO, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, m_stageFlags);
    bindings.addBinding(BINDINGS_READBACK_SSBO, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, m_stageFlags);
    bindings.addBinding(BINDINGS_GEOMETRIES_SSBO, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, m_stageFlags);
    bindings.addBinding(BINDINGS_RENDERINSTANCES_SSBO, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, m_stageFlags);
    bindings.addBinding(BINDINGS_RENDERMATERIALS_SSBO, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, m_stageFlags);
    bindings.addBinding(BINDINGS_SCENEBUILDING_SSBO, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, m_stageFlags);
    bindings.addBinding(BINDINGS_SCENEBUILDING_UBO, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, m_stageFlags);
    bindings.addBinding(BINDINGS_HIZ_TEX, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                        m_config.useCulling && m_config.useTwoPassCulling ? 2 : 1, m_stageFlags);
    bindings.addBinding(BINDINGS_RASTER_ATOMIC, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, m_stageFlags);
    bindings.addBinding(BINDINGS_SKY_ENV_TEX, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, m_stageFlags);
    bindings.addBinding(BINDINGS_SKY_IRRADIANCE_TEX, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, m_stageFlags);
    if(rscene.useStreaming)
    {
      bindings.addBinding(BINDINGS_STREAMING_SSBO, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, m_stageFlags);
      bindings.addBinding(BINDINGS_STREAMING_UBO, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, m_stageFlags);
    }
    m_dsetPack.init(bindings, res.m_device);

    nvvk::createPipelineLayout(res.m_device, &m_pipelineLayout,
                               {m_dsetPack.getLayout(), rscene.sceneTextures.getDsetPack().getLayout()},
                               {{m_stageFlags, 0, sizeof(uint32_t)}});

    nvvk::WriteSetContainer writeSets;

    writeSets.append(m_dsetPack.makeWrite(BINDINGS_FRAME_UBO), res.m_commonBuffers.frameConstants);
    writeSets.append(m_dsetPack.makeWrite(BINDINGS_READBACK_SSBO), &res.m_commonBuffers.readBack);
    writeSets.append(m_dsetPack.makeWrite(BINDINGS_GEOMETRIES_SSBO), rscene.getShaderGeometriesBuffer());
    writeSets.append(m_dsetPack.makeWrite(BINDINGS_RENDERINSTANCES_SSBO), m_renderInstanceBuffer);
    writeSets.append(m_dsetPack.makeWrite(BINDINGS_RENDERMATERIALS_SSBO), m_renderMaterialBuffer);
    writeSets.append(m_dsetPack.makeWrite(BINDINGS_SCENEBUILDING_SSBO), m_sceneBuildBuffer);
    writeSets.append(m_dsetPack.makeWrite(BINDINGS_SCENEBUILDING_UBO), m_sceneBuildBuffer);
    writeSets.append(m_dsetPack.makeWrite(BINDINGS_HIZ_TEX, 0, 0), &res.m_hizUpdate[0].farImageInfo);
    if(m_config.useCulling && m_config.useTwoPassCulling)
    {
      writeSets.append(m_dsetPack.makeWrite(BINDINGS_HIZ_TEX, 0, 1), &res.m_hizUpdate[1].farImageInfo);
    }
    writeSets.append(m_dsetPack.makeWrite(BINDINGS_RASTER_ATOMIC), &res.m_frameBuffer.imgRasterAtomic);
    writeSets.append(m_dsetPack.makeWrite(BINDINGS_SKY_ENV_TEX), res.getSkyEnvDescriptor());
    writeSets.append(m_dsetPack.makeWrite(BINDINGS_SKY_IRRADIANCE_TEX), res.getSkyIrradianceDescriptor());
    if(rscene.useStreaming)
    {
      writeSets.append(m_dsetPack.makeWrite(BINDINGS_STREAMING_SSBO), rscene.sceneStreaming.getShaderStreamingBuffer());
      writeSets.append(m_dsetPack.makeWrite(BINDINGS_STREAMING_UBO), rscene.sceneStreaming.getShaderStreamingBuffer());
    }
    vkUpdateDescriptorSets(res.m_device, uint32_t(writeSets.size()), writeSets.data(), 0, nullptr);
  }

  {
    nvvk::GraphicsPipelineCreator graphicsGen;
    nvvk::GraphicsPipelineState   state = res.m_basicGraphicsState;
    graphicsGen.pipelineInfo.layout     = m_pipelineLayout;
    graphicsGen.pipelineInfo.flags      = res.getPipelineCreateFlags();

    graphicsGen.renderingState.depthAttachmentFormat = res.m_frameBuffer.pipelineRenderingInfo.depthAttachmentFormat;
    graphicsGen.renderingState.stencilAttachmentFormat = res.m_frameBuffer.pipelineRenderingInfo.stencilAttachmentFormat;
#if USE_DLSS
    if(m_config.useDlss)
    {
      graphicsGen.colorFormats = res.m_frameBuffer.dlssUpscaler.getBufferFormats();
      state.colorWriteMasks.resize(2, state.colorWriteMasks[0]);
      state.colorBlendEnables.resize(2, state.colorBlendEnables[0]);
      state.colorBlendEquations.resize(2, state.colorBlendEquations[0]);
      if(m_config.useComputeRaster || !m_config.useShading)
      {
        state.colorWriteMasks[1] = 0;
      }
    }
    else
#endif
      graphicsGen.colorFormats = {res.m_frameBuffer.colorFormat};

    state.rasterizationState.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    if(m_config.forceTwoSided)
    {
      state.rasterizationState.cullMode = VK_CULL_MODE_NONE;
    }
    if(m_config.useComputeRaster && false)
    {
      state.depthStencilState.depthWriteEnable = VK_FALSE;
      state.depthStencilState.depthTestEnable  = VK_FALSE;
      state.depthStencilState.depthCompareOp   = VK_COMPARE_OP_ALWAYS;
    }
    graphicsGen.addShader(VK_SHADER_STAGE_MESH_BIT_NV, "main", nvvkglsl::GlslCompiler::getSpirvData(m_shaders.graphicsMesh));
    if(!m_config.useDepthOnly)
    {
      graphicsGen.addShader(VK_SHADER_STAGE_FRAGMENT_BIT, "main", nvvkglsl::GlslCompiler::getSpirvData(m_shaders.graphicsFragment));
    }
    graphicsGen.createGraphicsPipeline(res.m_device, nullptr, state, &m_pipelines.graphicsMesh);
    res.dumpPipelineInternals(m_pipelines.graphicsMesh, m_shaders.graphicsMesh);

    graphicsGen.clearShaders();
    graphicsGen.addShader(VK_SHADER_STAGE_MESH_BIT_NV, "main", nvvkglsl::GlslCompiler::getSpirvData(m_shaders.graphicsMeshAlpha));
    graphicsGen.addShader(VK_SHADER_STAGE_FRAGMENT_BIT, "main", nvvkglsl::GlslCompiler::getSpirvData(m_shaders.graphicsFragmentAlpha));
    graphicsGen.createGraphicsPipeline(res.m_device, nullptr, state, &m_pipelines.graphicsMeshAlpha);
    res.dumpPipelineInternals(m_pipelines.graphicsMeshAlpha, m_shaders.graphicsMeshAlpha);

    if(m_config.useComputeRaster)
    {
      // the hardware raster's layout, switching layouts in the pass serializes the merge with it
      state.rasterizationState.cullMode = VK_CULL_MODE_NONE;
      graphicsGen.clearShaders();
      graphicsGen.addShader(VK_SHADER_STAGE_VERTEX_BIT, "main",
                            nvvkglsl::GlslCompiler::getSpirvData(m_basicShaders.fullScreenVertexShader));
      graphicsGen.addShader(VK_SHADER_STAGE_FRAGMENT_BIT, "main", nvvkglsl::GlslCompiler::getSpirvData(m_shaders.graphicsAtomicMerge));
      graphicsGen.createGraphicsPipeline(res.m_device, nullptr, state, &m_pipelines.graphicsAtomicMerge);
      res.dumpPipelineInternals(m_pipelines.graphicsAtomicMerge, m_shaders.graphicsAtomicMerge);
    }
  }

  {
    VkComputePipelineCreateInfo compInfo = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    compInfo.stage                       = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    compInfo.stage.stage                 = VK_SHADER_STAGE_COMPUTE_BIT;
    compInfo.stage.pName                 = "main";
    compInfo.layout                      = m_pipelineLayout;

    if(m_config.useSorting)
    {
      res.createComputePipeline(compInfo, m_shaders.computeTraversalPresort, m_pipelines.computeTraversalPresort);
    }

    res.createComputePipeline(compInfo, m_shaders.computeBuildSetup, m_pipelines.computeBuildSetup);

    res.createComputePipeline(compInfo, m_shaders.computeTraversalInit, m_pipelines.computeTraversalInit);

    res.createComputePipeline(compInfo, m_shaders.computeTraversalRun, m_pipelines.computeTraversalRun);

    res.createComputePipeline(compInfo, m_shaders.computeTraversalGroups, m_pipelines.computeTraversalGroups);

    if(m_useRejectLists)
    {
      res.createComputePipeline(compInfo, m_shaders.computeTraversalRejectClusters, m_pipelines.computeTraversalRejectClusters);
    }

    if(m_config.useComputeRaster)
    {
      res.createComputePipeline(compInfo, m_shaders.computeRaster, m_pipelines.computeRaster);

      res.createComputePipeline(compInfo, m_shaders.computeRasterAlpha, m_pipelines.computeRasterAlpha);
    }
  }

  return true;
}

static uint32_t getWorkGroupCount(uint32_t numThreads, uint32_t workGroupSize)
{
  return (numThreads + workGroupSize - 1) / workGroupSize;
}

void RendererRasterClustersLod::render(VkCommandBuffer cmd, Resources& res, RenderScene& rscene, const FrameConfig& frame, nvvk::ProfilerGpuTimer& profiler)
{
  VkMemoryBarrier memBarrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};

  m_sceneBuildShaderio.errorOverDistanceThreshold = updateLodPixelError(res, rscene, frame);

  m_sceneBuildShaderio.traversalViewMatrix    = frame.traversalViewMatrix;
  m_sceneBuildShaderio.cullViewProjMatrix     = frame.cullViewProjMatrix;
  m_sceneBuildShaderio.cullViewProjMatrixLast = frame.cullViewProjMatrixLast;

  m_sceneBuildShaderio.frameIndex        = m_frameIndex;
  m_sceneBuildShaderio.swRasterThreshold = frame.swRasterThreshold;

  m_sceneBuildShaderio.discreteEnabledLevels = frame.discreteEnabledLevels;
  m_sceneBuildShaderio.discreteLodRange      = frame.discreteLodRange;

  // skyLighting is baked on the device
  vkCmdUpdateBuffer(cmd, res.m_commonBuffers.frameConstants.buffer, 0, offsetof(shaderio::FrameConstants, skyLighting),
                    (const uint32_t*)&frame.frameConstants);
  vkCmdUpdateBuffer(cmd, m_sceneBuildBuffer.buffer, 0, sizeof(shaderio::SceneBuilding), (const uint32_t*)&m_sceneBuildShaderio);
  vkCmdFillBuffer(cmd, res.m_commonBuffers.readBack.buffer, 0, sizeof(shaderio::Readback), 0);
  vkCmdFillBuffer(cmd, m_sceneTraversalBuffer.buffer, 0, m_sceneTraversalBuffer.bufferSize, ~0);

  if(m_config.useDiscreteLod)
  {
    // required start value for the atomicMin in `traversal_init_discrete_lod.comp.glsl`
    vkCmdFillBuffer(cmd, m_sceneDataBuffer.buffer, m_sceneBuildShaderio.geometryCachedRetain - m_sceneDataBuffer.address,
                    sizeof(uint32_t) * m_sceneBuildShaderio.numGeometries, ~0);
  }

  if(m_config.useComputeRaster && !m_rasterAtomicCleared)
  {
    VkClearColorValue clearValue;
    clearValue.uint32[0] = 0u;
    clearValue.uint32[1] = 0u;
    clearValue.uint32[2] = 0u;
    clearValue.uint32[3] = 0u;

    VkImageSubresourceRange subResource = {};
    subResource.aspectMask              = VK_IMAGE_ASPECT_COLOR_BIT;
    subResource.levelCount              = 1;
    subResource.layerCount              = 1;

    vkCmdClearColorImage(cmd, res.m_frameBuffer.imgRasterAtomic.image, VK_IMAGE_LAYOUT_GENERAL, &clearValue, 1, &subResource);
    m_rasterAtomicCleared = true;
  }

  if(rscene.useStreaming)
  {
    SceneStreaming::FrameSettings settings;
    settings.freeze          = frame.freezeStreaming;
    settings.ageThreshold    = frame.streamingAgeThreshold;
    settings.unloadThreshold = frame.streamingUnloadThreshold;
    settings.useHitStreaming = false;
    settings.useBlasCaching  = false;
    settings.useDiscreteLod  = m_config.useDiscreteLod;

    rscene.sceneStreaming.cmdBeginFrame(cmd, res.m_queueStates.primary, res.m_queueStates.transfer, settings, profiler);
  }

  memBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  memBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
  vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                       0, 1, &memBarrier, 0, nullptr, 0, nullptr);

  if(rscene.useStreaming)
  {
    rscene.sceneStreaming.cmdPreTraversal(cmd, 0, profiler);

    memBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    memBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                         &memBarrier, 0, nullptr, 0, nullptr);
  }

  const uint32_t passCount = m_config.useCulling && m_config.useTwoPassCulling ? 2 : 1;
  const uint32_t lastPass  = passCount - 1;
  for(uint32_t pass = 0; pass < passCount; pass++)
  {
    // with two cull passes the same sections run twice, keep them apart in the
    // profiler so each pass' cost is visible on its own
    auto passSection = [&](const char* name) {
      return passCount > 1 ? fmt::format("{} {}", name, pass) : std::string(name);
    };

    {
      auto timerSection = profiler.cmdFrameSection(cmd, passSection("Traversal Preparation"));
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, m_dsetPack.getSetPtr(), 0, nullptr);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 1, 1,
                              rscene.sceneTextures.getDsetPack().getSetPtr(), 0, nullptr);


      if(pass == 0 && m_config.useSorting)
      {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeTraversalPresort);
        res.cmdLinearDispatch(cmd, getWorkGroupCount(m_sceneBuildShaderio.numRenderInstances, TRAVERSAL_PRESORT_WORKGROUP));

        memBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        memBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                             &memBarrier, 0, nullptr, 0, nullptr);

        vrdxCmdSortKeyValue(cmd, res.m_vrdxSorter, m_sceneBuildShaderio.numRenderInstances, m_sceneDataBuffer.buffer,
                            m_sceneBuildShaderio.instanceSortKeys - m_sceneDataBuffer.address, m_sceneDataBuffer.buffer,
                            m_sceneBuildShaderio.instanceSortValues - m_sceneDataBuffer.address,
                            m_sortingAuxBuffer.buffer, 0, nullptr, 0);

        memBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        memBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                             &memBarrier, 0, nullptr, 0, nullptr);
      }

      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, m_dsetPack.getSetPtr(), 0, nullptr);
      vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 1, 1,
                              rscene.sceneTextures.getDsetPack().getSetPtr(), 0, nullptr);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeTraversalInit);
      if(m_useRejectLists && pass != 0)
      {
        // only revisit the instances that the first pass rejected
        vkCmdDispatchIndirect(cmd, m_sceneBuildBuffer.buffer, offsetof(shaderio::SceneBuilding, indirectDispatchRejectInstances));
      }
      else
      {
        res.cmdLinearDispatch(cmd, getWorkGroupCount(m_sceneBuildShaderio.numRenderInstances, TRAVERSAL_INIT_WORKGROUP));
      }

      // this barrier covers init & streaming pre traversal
      memBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      memBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                           &memBarrier, 0, nullptr, 0, nullptr);

      uint32_t buildSetupID = BUILD_SETUP_TRAVERSAL_RUN;
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeBuildSetup);
      vkCmdPushConstants(cmd, m_pipelineLayout, m_stageFlags, 0, sizeof(uint32_t), &buildSetupID);
      vkCmdDispatch(cmd, 1, 1, 1);

      memBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;

      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1,
                           &memBarrier, 0, nullptr, 0, nullptr);
    }

    {
      auto timerSection = profiler.cmdFrameSection(cmd, passSection("Traversal Run"));

      if(m_config.usePersistentTraversal)
      {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeTraversalRun);
        res.cmdLinearDispatch(cmd, getWorkGroupCount(frame.traversalPersistentThreads, TRAVERSAL_RUN_WORKGROUP));

        memBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        memBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1,
                             &memBarrier, 0, nullptr, 0, nullptr);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeTraversalGroups);
        vkCmdDispatchIndirect(cmd, m_sceneBuildBuffer.buffer, offsetof(shaderio::SceneBuilding, indirectDispatchGroups));
      }
      else
      {
        // this is typically faster
        constexpr bool batchGroupsAtEnd = true;

        for(uint32_t p = 0; p < rscene.scene->m_maxNodeTreeDepth; p++)
        {
          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeTraversalRun);
          vkCmdDispatchIndirect(cmd, m_sceneBuildBuffer.buffer, offsetof(shaderio::SceneBuilding, indirectDispatchNodes));

          memBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
          memBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT;
          vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                               &memBarrier, 0, nullptr, 0, nullptr);

          // first time we hit hiNodes == 1, is when we built the tree over the groups of highest detail lod
          // second time is when we link that node to the root node
          bool isLast = rscene.scene->m_maxNodeTreeDepth - 1 == p;

          uint32_t buildSetupID = !isLast && batchGroupsAtEnd ? BUILD_SETUP_TRAVERSAL_RUN_PASS_NODES_ONLY :
                                                                BUILD_SETUP_TRAVERSAL_RUN_PASS_COMBINED;
          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeBuildSetup);
          vkCmdPushConstants(cmd, m_pipelineLayout, m_stageFlags, 0, sizeof(uint32_t), &buildSetupID);
          vkCmdDispatch(cmd, 1, 1, 1);

          memBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
          memBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
          vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT, 0, 1,
                               &memBarrier, 0, nullptr, 0, nullptr);

          if(buildSetupID == BUILD_SETUP_TRAVERSAL_RUN_PASS_COMBINED)
          {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeTraversalGroups);
            vkCmdDispatchIndirect(cmd, m_sceneBuildBuffer.buffer, offsetof(shaderio::SceneBuilding, indirectDispatchGroups));
          }
        }
      }

      if(m_useRejectLists && pass != 0)
      {
        // re-tests the clusters the first pass recorded as rejected. Independent of
        // the traversal above, only the cluster counters are shared, so no barrier
        // and it can overlap with the last group dispatch.
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeTraversalRejectClusters);
        vkCmdDispatchIndirect(cmd, m_sceneBuildBuffer.buffer, offsetof(shaderio::SceneBuilding, indirectDispatchRejectClusters));
      }

      memBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      memBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                           &memBarrier, 0, nullptr, 0, nullptr);

      uint32_t buildSetupID = BUILD_SETUP_DRAW;
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeBuildSetup);
      vkCmdPushConstants(cmd, m_pipelineLayout, m_stageFlags, 0, sizeof(uint32_t), &buildSetupID);
      vkCmdDispatch(cmd, 1, 1, 1);

      memBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      memBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT
                                 | VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_MESH_SHADER_BIT_NV | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                               | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                           0, 1, &memBarrier, 0, nullptr, 0, nullptr);
    }

    if(pass == lastPass && rscene.useStreaming)
    {
      rscene.sceneStreaming.cmdPostTraversal(cmd, 0, true, profiler);
    }
    else if(rscene.useStreaming)
    {
      auto timerSection = profiler.cmdFrameSection(cmd, "Stream Post Traversal");
    }

    {
      auto timerSection = profiler.cmdFrameSection(cmd, passSection("Draw"));

      if(m_config.useComputeRaster)
      {
        auto timerSection = profiler.cmdFrameSection(cmd, "SW-Raster");

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeRaster);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 0, 1, m_dsetPack.getSetPtr(), 0, nullptr);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelineLayout, 1, 1,
                                rscene.sceneTextures.getDsetPack().getSetPtr(), 0, nullptr);
        vkCmdDispatchIndirect(cmd, m_sceneBuildBuffer.buffer, offsetof(shaderio::SceneBuilding, indirectDispatchClustersSW));
        if(rscene.scene->m_hasAlphaMask)
        {
          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_pipelines.computeRasterAlpha);
          vkCmdDispatchIndirect(cmd, m_sceneBuildBuffer.buffer, offsetof(shaderio::SceneBuilding, indirectDispatchClustersAlphaSW));
        }

        // the merge reads and resets the atomics
        VkMemoryBarrier memBarrier = {VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        memBarrier.srcAccessMask   = VK_ACCESS_SHADER_WRITE_BIT;
        memBarrier.dstAccessMask   = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1,
                             &memBarrier, 0, nullptr, 0, nullptr);
      }

      // the sky fills the uncovered pixels after the last pass, the color needs no clear for it
      VkAttachmentLoadOp colorOp = pass == 1 ?
                                       VK_ATTACHMENT_LOAD_OP_LOAD :
                                       (m_config.useShading ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_CLEAR);
      VkAttachmentLoadOp depthOp = pass == 1 ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;

#if USE_DLSS
      if(m_config.useDlss)
      {
        const bool writeDlssMotion = m_config.useShading && !m_config.useComputeRaster;
        const VkAttachmentLoadOp motionLoadOp = writeDlssMotion && pass != 0 ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;

        res.cmdBeginRenderingDlssSr(cmd, colorOp, depthOp, motionLoadOp);
      }
      else
#endif
      {
        res.cmdBeginRendering(cmd, false, colorOp, depthOp);
      }

      {
        auto timerSection = profiler.cmdFrameSection(cmd, "HW-Raster");

        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelineLayout, 0, 1, m_dsetPack.getSetPtr(), 0, nullptr);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelineLayout, 1, 1,
                                rscene.sceneTextures.getDsetPack().getSetPtr(), 0, nullptr);

        if(m_config.useComputeRaster)
        {
          // first, so the hardware raster's early depth test sees it
          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelines.graphicsAtomicMerge);
          vkCmdDraw(cmd, 3, 1, 0, 0);
        }

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelines.graphicsMesh);

        cmdDrawMeshTasksIndirect(cmd, m_config.useEXTmeshShader, m_sceneBuildBuffer.buffer,
                                 offsetof(shaderio::SceneBuilding, indirectDrawClustersEXT),
                                 offsetof(shaderio::SceneBuilding, indirectDrawClustersNV));

        if(rscene.scene->m_hasAlphaMask)
        {
          vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, m_pipelines.graphicsMeshAlpha);

          cmdDrawMeshTasksIndirect(cmd, m_config.useEXTmeshShader, m_sceneBuildBuffer.buffer,
                                   offsetof(shaderio::SceneBuilding, indirectDrawClustersAlphaEXT),
                                   offsetof(shaderio::SceneBuilding, indirectDrawClustersAlphaNV));
        }
      }

      if(pass == lastPass && m_config.useShading)
      {
        writeBackgroundSky(cmd);
      }

      bool hasOverlays = frame.showClusterBboxes || (pass == lastPass && frame.showInstanceBboxes);

      if(hasOverlays)
      {
        if(frame.showClusterBboxes)
        {
          renderClusterBboxes(cmd, m_sceneBuildBuffer, false);
          if(rscene.scene->m_hasAlphaMask)
          {
            renderClusterBboxes(cmd, m_sceneBuildBuffer, true);
          }
        }

        if(pass == lastPass && frame.showInstanceBboxes)
        {
          renderInstanceBboxes(cmd);
        }
      }

      vkCmdEndRendering(cmd);
    }

    if(m_config.useComputeRaster)
    {
      // the merge's resets before the next compute raster, of this frame or the next
      memBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      memBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
      vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                           &memBarrier, 0, nullptr, 0, nullptr);
    }

    cmdBuildPassHiz(cmd, res, frame, profiler, m_config.useTwoPassCulling, pass);
  }
  if(passCount > 1)
  {
    profiler.getProfilerTimeline()->frameAccumulationSplit();
  }

#if USE_DLSS
  if(m_config.useDlss)
  {
    if(frame.hbaoActive)
    {
      res.cmdHBAO(cmd, frame, profiler);
    }
    res.cmdPrepareDlssSrEvaluation(cmd);
    // on failure the app disables DLSS before the next frame
    res.cmdEvaluateDlssSr(cmd, frame.frameConstants.jitter, profiler);
  }
#endif

  if(rscene.useStreaming)
  {
    rscene.sceneStreaming.cmdEndFrame(cmd, res.m_queueStates.primary, profiler);
  }

  // reservation for geometry may change
  m_resourceReservedUsage.geometryMemBytes = rscene.getGeometrySize(true);
  m_resourceActualUsage                    = m_resourceReservedUsage;
  m_resourceActualUsage.geometryMemBytes   = rscene.getGeometrySize(false);

  m_frameIndex++;
}

void RendererRasterClustersLod::updatedFrameBuffer(Resources& res, RenderScene& rscene)
{
  vkDeviceWaitIdle(res.m_device);
  m_rasterAtomicCleared = false;

  VkWriteDescriptorSet writes[3];

  writes[0]            = m_dsetPack.makeWrite(BINDINGS_RASTER_ATOMIC);
  writes[0].pImageInfo = &res.m_frameBuffer.imgRasterAtomic.descriptor;
  writes[1]            = m_dsetPack.makeWrite(BINDINGS_HIZ_TEX, 0, 0);
  writes[1].pImageInfo = &res.m_hizUpdate[0].farImageInfo;

  if(m_config.useCulling && m_config.useTwoPassCulling)
  {
    writes[2]            = m_dsetPack.makeWrite(BINDINGS_HIZ_TEX, 0, 1);
    writes[2].pImageInfo = &res.m_hizUpdate[1].farImageInfo;
  }

  vkUpdateDescriptorSets(res.m_device, m_config.useCulling && m_config.useTwoPassCulling ? 3 : 2, writes, 0, nullptr);

  Renderer::updatedFrameBuffer(res, rscene);
}

void RendererRasterClustersLod::deinit(Resources& res)
{
  res.destroyPipelines(m_pipelines);
  vkDestroyPipelineLayout(res.m_device, m_pipelineLayout, nullptr);

  m_dsetPack.deinit();

  res.m_allocator.destroyBuffer(m_sceneDataBuffer);
  res.m_allocator.destroyBuffer(m_instanceSphereBuffer);
  res.m_allocator.destroyBuffer(m_sceneBuildBuffer);
  res.m_allocator.destroyBuffer(m_sceneTraversalBuffer);

  deinitBasics(res);
}

std::unique_ptr<Renderer> makeRendererRasterClustersLod()
{
  return std::make_unique<RendererRasterClustersLod>();
}
}  // namespace lodclusters
