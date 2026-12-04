/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <volk.h>
#include <nvutils/file_operations.hpp>
#include <nvutils/logger.hpp>
#include <nvutils/spirv.hpp>
#include <nvvk/barriers.hpp>
#include <nvvk/formats.hpp>
#include <nvvk/mipmaps.hpp>
#include <nvvk/pipeline.hpp>

#include "resources.hpp"

namespace lodclusters {

void Resources::beginFrame(uint32_t cycleIndex)
{
  m_cycleIndex = cycleIndex;
}

void Resources::postProcessFrame(VkCommandBuffer cmd, const FrameConfig& frame, nvvk::ProfilerGpuTimer& profiler)
{
  auto sec = profiler.cmdFrameSection(cmd, "Post-process");

  if(frame.visualize == VISUALIZE_DEPTH_ONLY)
  {
    // no color was rendered, tonemapping would show a stale image
    cmdImageTransition(cmd, m_frameBuffer.imgColorLdr, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkClearColorValue       clear = {.float32 = {0, 0, 0, 1}};
    VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, m_frameBuffer.imgColorLdr.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clear, 1, &range);
  }
  else
  {
    // do hbao on the full-res input image
    bool runHbao = frame.hbaoActive && m_hbaoFrame.slot != ~0u;
#if USE_DLSS
    runHbao = runHbao && m_frameBuffer.dlssMode != DlssMode::eSuperResolution;
#endif
    uint32_t tonemapVariant = TonemapPass::VARIANT_PLAIN;
    if(runHbao)
    {
      cmdHBAO(cmd, frame, profiler, false);
      tonemapVariant = TonemapPass::VARIANT_HBAO;
    }

    cmdTonemap(cmd, profiler, tonemapVariant);
  }

  if(m_frameBuffer.useResolved)
  {
    // blit to resolved
    VkImageBlit region               = {0};
    region.dstOffsets[1].x           = frame.windowSize.width;
    region.dstOffsets[1].y           = frame.windowSize.height;
    region.dstOffsets[1].z           = 1;
    region.srcOffsets[1].x           = m_frameBuffer.targetSize.width;
    region.srcOffsets[1].y           = m_frameBuffer.targetSize.height;
    region.srcOffsets[1].z           = 1;
    region.dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.dstSubresource.layerCount = 1;
    region.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    region.srcSubresource.layerCount = 1;

    cmdImageTransition(cmd, m_frameBuffer.imgColorLdr, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    cmdImageTransition(cmd, m_frameBuffer.imgColorResolved, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);

    vkCmdBlitImage(cmd, m_frameBuffer.imgColorLdr.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   m_frameBuffer.imgColorResolved.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region, VK_FILTER_LINEAR);

    cmdImageTransition(cmd, m_frameBuffer.imgColorResolved, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  }
  else
  {
    cmdImageTransition(cmd, m_frameBuffer.imgColorLdr, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  }

  {
    nvvk::cmdMemoryBarrier(cmd, s_supportedShaderStages, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                           VK_ACCESS_2_TRANSFER_READ_BIT);

    VkBufferCopy region;
    region.size      = sizeof(shaderio::Readback);
    region.srcOffset = 0;
    region.dstOffset = m_cycleIndex * sizeof(shaderio::Readback);
    vkCmdCopyBuffer(cmd, m_commonBuffers.readBack.buffer, m_commonBuffers.readBackHost.buffer, 1, &region);
  }
}

void Resources::endFrame() {}

void Resources::emptyFrame(VkCommandBuffer cmd, const FrameConfig& frame, nvvk::ProfilerGpuTimer& profiler)
{
  auto sec = profiler.cmdFrameSection(cmd, "Render");
  cmdBeginRendering(cmd);
  vkCmdEndRendering(cmd);
}


void Resources::init(VkDevice device, VkPhysicalDevice physicalDevice, VkInstance instance, const nvvk::QueueInfo& queue, const nvvk::QueueInfo& queueTransfer)
{
  m_device         = device;
  m_physicalDevice = physicalDevice;
  m_queue          = queue;
  m_queueTransfer  = queueTransfer;

  m_physicalDeviceInfo.init(physicalDevice);
  vkGetPhysicalDeviceMemoryProperties(physicalDevice, &m_memoryProperties);

  m_use16bitDispatch = m_force16bitDispatch || m_physicalDeviceInfo.properties10.limits.maxComputeWorkGroupCount[0] < (1 << 30);

  m_basicGraphicsState.depthStencilState.depthCompareOp = VK_COMPARE_OP_GREATER;

  m_dumpInternal = m_dumpInternal && m_supportsPipelineExecutableInfo;

  {
    VkPhysicalDeviceProperties2 props2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext                       = &m_meshShaderPropsEXT;

    if(m_supportsMeshShaderNV)
    {
      m_meshShaderPropsNV.pNext = props2.pNext;
      props2.pNext              = &m_meshShaderPropsNV;
    }
    vkGetPhysicalDeviceProperties2(physicalDevice, &props2);
  }

  {
    VmaAllocatorCreateInfo allocatorInfo = {
        .flags          = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT,
        .physicalDevice = physicalDevice,
        .device         = device,
        .instance       = instance,
    };

    NVVK_CHECK(m_allocator.init(allocatorInfo));

    //m_allocator.setLeakID(30);
  }

  m_uploader.init(&m_allocator);

  {
    // load-time texture uploads run on the dedicated transfer queue and hand ownership
    // to the graphics queue;
    nvvk::AsyncUploader::InitInfo asyncInfo;
    asyncInfo.allocator      = &m_allocator;
    asyncInfo.transferQueue  = m_queueTransfer;
    asyncInfo.targetQueue    = m_queue;
    asyncInfo.debugName      = "Resources::m_asyncUploader";
    asyncInfo.keepBlockCount = 0;  // don't keep blocks, since we use this only for texture uploads
    NVVK_CHECK(m_asyncUploader.init(asyncInfo));
  }

  m_samplerPool.init(device);
  m_samplerPool.acquireSampler(m_samplerBiLinear);

  VkSamplerCreateInfo samplerCreateInfo = DEFAULT_VkSamplerCreateInfo;
  m_samplerPool.acquireSampler(m_samplerTriLinear, samplerCreateInfo);

  // temp command pool
  {
    VkCommandPoolCreateInfo createInfo = {
        .sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags            = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
        .queueFamilyIndex = m_queue.familyIndex,
    };

    NVVK_CHECK(vkCreateCommandPool(m_device, &createInfo, nullptr, &m_tempCommandPool));
  }

  {
    std::filesystem::path                    exeDirectoryPath = nvutils::getExecutablePath().parent_path();
    const std::vector<std::filesystem::path> searchPaths      = {
        // regular build
        std::filesystem::absolute(exeDirectoryPath / TARGET_EXE_TO_SOURCE_DIRECTORY / "shaders"),
        std::filesystem::absolute(exeDirectoryPath / TARGET_EXE_TO_NVSHADERS_DIRECTORY),
        // install build
        std::filesystem::absolute(exeDirectoryPath / TARGET_NAME "_files" / "shaders"),
        std::filesystem::absolute(exeDirectoryPath),
    };
    m_glslCompiler.addSearchPaths(searchPaths);
    m_glslCompiler.defaultOptions();
    m_glslCompiler.defaultTarget();
    m_glslCompiler.options().SetGenerateDebugInfo();
  }

  // common resources
  {
    m_allocator.createBuffer(m_commonBuffers.frameConstants, sizeof(shaderio::FrameConstants),
                             VK_BUFFER_USAGE_2_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_2_TRANSFER_DST_BIT,
                             VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    m_allocator.createBuffer(m_commonBuffers.readBack, sizeof(shaderio::Readback),
                             VK_BUFFER_USAGE_2_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_2_STORAGE_BUFFER_BIT,
                             VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    m_allocator.createBuffer(m_commonBuffers.readBackHost, sizeof(shaderio::Readback) * 4,
                             VK_BUFFER_USAGE_2_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_CPU_ONLY,
                             VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT);
  }

  {
    HbaoPass::Config config;
    config.maxFrames    = 1;
    config.targetFormat = m_frameBuffer.colorFormat;

    m_hbaoPass.init(&m_allocator, &m_samplerPool, &m_glslCompiler, config);
  }
#if USE_DLSS
  {
    DlssDenoiser::InitInfo info;
    info.resourceAllocator = &m_allocator;
    info.queueFamilyIndex  = m_queue.familyIndex;
    info.queue             = m_queue.queue;
    info.samplerPool       = &m_samplerPool;
    info.instance          = instance;

    // NGX itself is initialized on first use, it takes several seconds
    m_frameBuffer.dlssDenoiser.init(info);
  }
  {
    DlssUpscaler::InitInfo info;
    info.resourceAllocator = &m_allocator;
    info.queueFamilyIndex  = m_queue.familyIndex;
    info.queue             = m_queue.queue;
    info.samplerPool       = &m_samplerPool;
    info.instance          = instance;

    m_frameBuffer.dlssUpscaler.init(info);
  }
#endif
  initShadingPasses();

  {
    NVHizVK::Config config;
    config.msaaSamples             = 0;
    config.reversedZ               = true;
    config.supportsMinmaxFilter    = true;
    config.supportsSubGroupShuffle = true;
    m_hiz.init(m_device, config, 2);

    shaderc::SpvCompilationResult shaderResults[NVHizVK::SHADER_COUNT];
    for(uint32_t i = 0; i < NVHizVK::SHADER_COUNT; i++)
    {
      shaderc::CompileOptions options = makeCompilerOptions();
      m_hiz.appendShaderDefines(i, options);
      compileShader(shaderResults[i], VK_SHADER_STAGE_COMPUTE_BIT, "nvhiz-update.comp.glsl", &options,
                    "nvhiz-update.comp." + std::to_string(i));
    }
    m_hiz.initPipelines(shaderResults);
  }
  {
    VrdxSorterCreateInfo sorterCreateInfo;
    sorterCreateInfo.device         = m_device;
    sorterCreateInfo.physicalDevice = m_physicalDevice;
    sorterCreateInfo.pipelineCache  = nullptr;

    vrdxCreateSorter(&sorterCreateInfo, &m_vrdxSorter);
  }
  {
    m_queueStates.primary.init(m_device, m_queue.queue, m_queue.familyIndex, 0);
    NVVK_DBG_NAME(m_queueStates.primary.m_timelineSemaphore);

    m_queueStates.transfer.init(m_device, m_queueTransfer.queue, m_queueTransfer.familyIndex, 0);
    NVVK_DBG_NAME(m_queueStates.transfer.m_timelineSemaphore);
  }
}

void Resources::deinit()
{
  NVVK_CHECK(vkDeviceWaitIdle(m_device));

  m_allocator.destroyBuffer(m_commonBuffers.frameConstants);
  m_allocator.destroyBuffer(m_commonBuffers.readBack);
  m_allocator.destroyBuffer(m_commonBuffers.readBackHost);

  vkDestroyCommandPool(m_device, m_tempCommandPool, nullptr);

  deinitFramebuffer();
  deinitShadingPasses();
  m_hbaoPass.deinit();
  m_hiz.deinit();
#if USE_DLSS
  m_frameBuffer.dlssDenoiser.deinit();
  m_frameBuffer.dlssUpscaler.deinit();
#endif
  vrdxDestroySorter(m_vrdxSorter);
  m_queueStates.primary.deinit();
  m_queueStates.transfer.deinit();

  m_samplerPool.releaseSampler(m_samplerBiLinear);
  m_samplerPool.releaseSampler(m_samplerTriLinear);
  m_samplerPool.deinit();
  m_asyncUploader.deinit();
  m_uploader.deinit();
  m_allocator.deinit();
}

static void logFramebufferSizes(const Resources::FrameBuffer& frameBuffer)
{
  LOGI("framebuffer: %4d x %4d (window)\n", frameBuffer.windowSize.width, frameBuffer.windowSize.height);
  LOGI("             %4d x %4d (target)\n", frameBuffer.targetSize.width, frameBuffer.targetSize.height);
  LOGI("             %4d x %4d (render)\n", frameBuffer.renderSize.width, frameBuffer.renderSize.height);
}

bool Resources::initFramebuffer(const VkExtent2D& windowSize, int supersample, bool hbaoQuarterRes)
{
  // only the HBAO resolution changed, its images are the only thing that follows it
  if(m_frameBuffer.imgColor.image != 0 && windowSize.width == m_frameBuffer.windowSize.width
     && windowSize.height == m_frameBuffer.windowSize.height && supersample == m_frameBuffer.supersample
     && hbaoQuarterRes != m_frameBuffer.hbaoQuarterRes)
  {
    m_frameBuffer.hbaoQuarterRes = hbaoQuarterRes;
    if(m_hbaoFrame.slot != ~0u)
    {
      NVVK_CHECK(vkDeviceWaitIdle(m_device));
      HbaoPass::FrameConfig config = m_hbaoFrame.config;
      config.quarterRes            = hbaoQuarterRes;

      VkCommandBuffer cmd = createTempCmdBuffer();
      m_hbaoPass.initFrame(m_hbaoFrame, config, cmd);
      tempSyncSubmit(cmd);
      updateTonemapDescriptors();
      updateFramebufferMemBytes();
    }
    return true;
  }

  m_fboChangeID++;

  if(m_frameBuffer.imgColor.image != 0)
  {
    NVVK_CHECK(vkDeviceWaitIdle(m_device));

    m_allocator.destroyImage(m_frameBuffer.imgColorResolved);
  }

  bool oldResolved = m_frameBuffer.supersample > 1;

  VkExtent2D referenceSize = windowSize;
  bool       fixedSize     = true;  // all but the default case

  switch(supersample)
  {
    case 540:
      m_frameBuffer.targetSize.width  = 960;
      m_frameBuffer.targetSize.height = 540;
      referenceSize                   = m_frameBuffer.targetSize;
      break;
    case 720:
      m_frameBuffer.targetSize.width  = 1280;
      m_frameBuffer.targetSize.height = 720;
      referenceSize                   = m_frameBuffer.targetSize;
      break;
    case 1080:
      m_frameBuffer.targetSize.width  = 1920;
      m_frameBuffer.targetSize.height = 1080;
      referenceSize                   = m_frameBuffer.targetSize;
      break;
    case 1440:
      m_frameBuffer.targetSize.width  = 2560;
      m_frameBuffer.targetSize.height = 1440;
      referenceSize                   = m_frameBuffer.targetSize;
      break;
    case 2160:
      m_frameBuffer.targetSize.width  = 3840;
      m_frameBuffer.targetSize.height = 2160;
      referenceSize                   = m_frameBuffer.targetSize;
      break;
    case 1024:
      m_frameBuffer.targetSize.width  = 1024;
      m_frameBuffer.targetSize.height = 1024;
      referenceSize                   = m_frameBuffer.targetSize;
      break;
    case 2048:
      m_frameBuffer.targetSize.width  = 2048;
      m_frameBuffer.targetSize.height = 2048;
      referenceSize                   = m_frameBuffer.targetSize;
      break;
    case 4096:
      m_frameBuffer.targetSize.width  = 4096;
      m_frameBuffer.targetSize.height = 4096;
      referenceSize                   = m_frameBuffer.targetSize;
      break;
    default:
      fixedSize                       = false;
      supersample                     = std::min(supersample, FrameBuffer::MAX_SUPERSAMPLE);
      m_frameBuffer.targetSize.width  = windowSize.width * supersample;
      m_frameBuffer.targetSize.height = windowSize.height * supersample;
      break;
  }

  m_frameBuffer.windowSize     = windowSize;
  m_frameBuffer.referenceSize  = referenceSize;
  m_frameBuffer.supersample    = supersample;
  m_frameBuffer.hbaoQuarterRes = hbaoQuarterRes;
  m_frameBuffer.fixedSize      = fixedSize;

  bool targetChanged = m_frameBuffer.targetSize.width != m_frameBuffer.targetSizeLast.width
                       || m_frameBuffer.targetSize.height != m_frameBuffer.targetSizeLast.height;

#if USE_DLSS
  // keep the DLSS render size while its resources stay
  if(targetChanged || m_frameBuffer.dlssMode == DlssMode::eNone)
#endif
  {
    // may be lowered due to DLSS
    m_frameBuffer.renderSize = m_frameBuffer.targetSize;
  }


  // fixed resolutions are displayed and saved as is, the window downscale is left to the viewport
  m_frameBuffer.useResolved = supersample > 1 && !fixedSize;

  VkSampleCountFlagBits samplesUsed = VK_SAMPLE_COUNT_1_BIT;
  if(targetChanged)
  {
    m_allocator.destroyImage(m_frameBuffer.imgColor);
    m_allocator.destroyImage(m_frameBuffer.imgColorLdr);

    // color
    VkImageCreateInfo cbImageInfo = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    cbImageInfo.imageType         = VK_IMAGE_TYPE_2D;
    cbImageInfo.format            = m_frameBuffer.colorFormat;
    cbImageInfo.extent.width      = m_frameBuffer.targetSize.width;
    cbImageInfo.extent.height     = m_frameBuffer.targetSize.height;
    cbImageInfo.extent.depth      = 1;
    cbImageInfo.mipLevels         = 1;
    cbImageInfo.arrayLayers       = 1;
    cbImageInfo.samples           = samplesUsed;
    cbImageInfo.tiling            = VK_IMAGE_TILING_OPTIMAL;
    cbImageInfo.flags             = 0;
    cbImageInfo.initialLayout     = VK_IMAGE_LAYOUT_UNDEFINED;
    cbImageInfo.usage             = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT;

    VkImageViewCreateInfo cbImageViewInfo           = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    cbImageViewInfo.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
    cbImageViewInfo.format                          = m_frameBuffer.colorFormat;
    cbImageViewInfo.components.r                    = VK_COMPONENT_SWIZZLE_R;
    cbImageViewInfo.components.g                    = VK_COMPONENT_SWIZZLE_G;
    cbImageViewInfo.components.b                    = VK_COMPONENT_SWIZZLE_B;
    cbImageViewInfo.components.a                    = VK_COMPONENT_SWIZZLE_A;
    cbImageViewInfo.flags                           = 0;
    cbImageViewInfo.subresourceRange.levelCount     = 1;
    cbImageViewInfo.subresourceRange.baseMipLevel   = 0;
    cbImageViewInfo.subresourceRange.layerCount     = 1;
    cbImageViewInfo.subresourceRange.baseArrayLayer = 0;
    cbImageViewInfo.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;

    NVVK_CHECK(m_allocator.createImage(m_frameBuffer.imgColor, cbImageInfo, cbImageViewInfo));
    NVVK_DBG_NAME(m_frameBuffer.imgColor.image);
    NVVK_DBG_NAME(m_frameBuffer.imgColor.descriptor.imageView);

    cbImageInfo.format     = m_frameBuffer.ldrColorFormat;
    cbImageInfo.usage      = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    cbImageViewInfo.format = m_frameBuffer.ldrColorFormat;
    NVVK_CHECK(m_allocator.createImage(m_frameBuffer.imgColorLdr, cbImageInfo, cbImageViewInfo));
    NVVK_DBG_NAME(m_frameBuffer.imgColorLdr.image);
    NVVK_DBG_NAME(m_frameBuffer.imgColorLdr.descriptor.imageView);

    updateTonemapDescriptors();
  }

  if(m_frameBuffer.useResolved)
  {
    // resolve image
    VkImageCreateInfo resImageInfo = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    resImageInfo.imageType         = VK_IMAGE_TYPE_2D;
    resImageInfo.format            = m_frameBuffer.ldrColorFormat;
    resImageInfo.extent.width      = windowSize.width;
    resImageInfo.extent.height     = windowSize.height;
    resImageInfo.extent.depth      = 1;
    resImageInfo.mipLevels         = 1;
    resImageInfo.arrayLayers       = 1;
    resImageInfo.samples           = VK_SAMPLE_COUNT_1_BIT;
    resImageInfo.tiling            = VK_IMAGE_TILING_OPTIMAL;
    resImageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    resImageInfo.flags = 0;
    resImageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImageViewCreateInfo resImageViewInfo           = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    resImageViewInfo.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
    resImageViewInfo.format                          = m_frameBuffer.ldrColorFormat;
    resImageViewInfo.components.r                    = VK_COMPONENT_SWIZZLE_R;
    resImageViewInfo.components.g                    = VK_COMPONENT_SWIZZLE_G;
    resImageViewInfo.components.b                    = VK_COMPONENT_SWIZZLE_B;
    resImageViewInfo.components.a                    = VK_COMPONENT_SWIZZLE_A;
    resImageViewInfo.flags                           = 0;
    resImageViewInfo.subresourceRange.levelCount     = 1;
    resImageViewInfo.subresourceRange.baseMipLevel   = 0;
    resImageViewInfo.subresourceRange.layerCount     = 1;
    resImageViewInfo.subresourceRange.baseArrayLayer = 0;
    resImageViewInfo.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;

    NVVK_CHECK(m_allocator.createImage(m_frameBuffer.imgColorResolved, resImageInfo, resImageViewInfo));
    NVVK_DBG_NAME(m_frameBuffer.imgColorResolved.image);
    NVVK_DBG_NAME(m_frameBuffer.imgColorResolved.descriptor.imageView);
  }


  // initial resource transitions and target size dependent resources

  if(targetChanged)
  {
    deinitFramebufferRenderSizeDependent();

    VkCommandBuffer cmd = createTempCmdBuffer();

#if USE_DLSS
    if(m_frameBuffer.dlssMode != DlssMode::eNone)
    {
      updateFramebufferDlss(cmd);
    }
#endif


    updateFramebufferRenderSizeDependent(cmd);

    tempSyncSubmit(cmd);

    m_frameBuffer.targetSizeLast = m_frameBuffer.targetSize;
  }

  updateFramebufferScales();

  logFramebufferSizes(m_frameBuffer);

  {
    VkPipelineRenderingCreateInfo pipelineRenderingInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};

    pipelineRenderingInfo.colorAttachmentCount    = 1;
    pipelineRenderingInfo.pColorAttachmentFormats = &m_frameBuffer.colorFormat;
    pipelineRenderingInfo.depthAttachmentFormat   = m_frameBuffer.depthStencilFormat;

    m_frameBuffer.pipelineRenderingInfo = pipelineRenderingInfo;
  }

  updateFramebufferMemBytes();

  return true;
}

void Resources::updateFramebufferRenderSizeDependent(VkCommandBuffer cmd)
{
  VkSampleCountFlagBits samplesUsed = VK_SAMPLE_COUNT_1_BIT;

  // depth stencil
  m_frameBuffer.depthStencilFormat = nvvk::findDepthStencilFormat(m_physicalDevice);

  {
    VkImageCreateInfo dsImageInfo = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    dsImageInfo.imageType         = VK_IMAGE_TYPE_2D;
    dsImageInfo.format            = m_frameBuffer.depthStencilFormat;
    dsImageInfo.extent.width      = m_frameBuffer.renderSize.width;
    dsImageInfo.extent.height     = m_frameBuffer.renderSize.height;
    dsImageInfo.extent.depth      = 1;
    dsImageInfo.mipLevels         = 1;
    dsImageInfo.arrayLayers       = 1;
    dsImageInfo.samples           = samplesUsed;
    dsImageInfo.tiling            = VK_IMAGE_TILING_OPTIMAL;
    dsImageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    dsImageInfo.flags         = 0;
    dsImageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImageViewCreateInfo dsImageViewInfo           = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    dsImageViewInfo.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
    dsImageViewInfo.format                          = m_frameBuffer.depthStencilFormat;
    dsImageViewInfo.components.r                    = VK_COMPONENT_SWIZZLE_R;
    dsImageViewInfo.components.g                    = VK_COMPONENT_SWIZZLE_G;
    dsImageViewInfo.components.b                    = VK_COMPONENT_SWIZZLE_B;
    dsImageViewInfo.components.a                    = VK_COMPONENT_SWIZZLE_A;
    dsImageViewInfo.flags                           = 0;
    dsImageViewInfo.subresourceRange.levelCount     = 1;
    dsImageViewInfo.subresourceRange.baseMipLevel   = 0;
    dsImageViewInfo.subresourceRange.layerCount     = 1;
    dsImageViewInfo.subresourceRange.baseArrayLayer = 0;
    dsImageViewInfo.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_STENCIL_BIT | VK_IMAGE_ASPECT_DEPTH_BIT;

    NVVK_CHECK(m_allocator.createImage(m_frameBuffer.imgDepthStencil, dsImageInfo, dsImageViewInfo));
    NVVK_DBG_NAME(m_frameBuffer.imgDepthStencil.image);
    NVVK_DBG_NAME(m_frameBuffer.imgDepthStencil.descriptor.imageView);

    dsImageViewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    dsImageViewInfo.image                       = m_frameBuffer.imgDepthStencil.image;

    NVVK_CHECK(vkCreateImageView(m_device, &dsImageViewInfo, nullptr, &m_frameBuffer.viewDepth));

#if USE_DLSS
    if(m_frameBuffer.dlssMode == DlssMode::eSuperResolution)
    {
      m_frameBuffer.dlssUpscaler.setDepthResource(m_frameBuffer.imgDepthStencil.image, m_frameBuffer.viewDepth,
                                                  m_frameBuffer.depthStencilFormat);
    }
#endif
  }

  if(m_frameBuffer.useRasterization || m_frameBuffer.useRasterAtomic)
  {
    // compute rasterization
    VkImageCreateInfo imageInfo = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imageInfo.imageType         = VK_IMAGE_TYPE_2D;
    imageInfo.format            = VK_FORMAT_R64_UINT;
    imageInfo.extent.width      = m_frameBuffer.renderSize.width;
    imageInfo.extent.height     = m_frameBuffer.renderSize.height;
    imageInfo.extent.depth      = 1;
    imageInfo.mipLevels         = 1;
    imageInfo.arrayLayers       = 1;
    imageInfo.samples           = samplesUsed;
    imageInfo.tiling            = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.flags             = 0;
    imageInfo.initialLayout     = VK_IMAGE_LAYOUT_UNDEFINED;
    imageInfo.usage             = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    VkImageViewCreateInfo imageViewInfo           = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    imageViewInfo.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
    imageViewInfo.format                          = imageInfo.format;
    imageViewInfo.components.r                    = VK_COMPONENT_SWIZZLE_R;
    imageViewInfo.components.g                    = VK_COMPONENT_SWIZZLE_G;
    imageViewInfo.components.b                    = VK_COMPONENT_SWIZZLE_B;
    imageViewInfo.components.a                    = VK_COMPONENT_SWIZZLE_A;
    imageViewInfo.flags                           = 0;
    imageViewInfo.subresourceRange.levelCount     = 1;
    imageViewInfo.subresourceRange.baseMipLevel   = 0;
    imageViewInfo.subresourceRange.layerCount     = 1;
    imageViewInfo.subresourceRange.baseArrayLayer = 0;
    imageViewInfo.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;

    NVVK_CHECK(m_allocator.createImage(m_frameBuffer.imgRasterAtomic, imageInfo, imageViewInfo));
    NVVK_DBG_NAME(m_frameBuffer.imgRasterAtomic.image);
    NVVK_DBG_NAME(m_frameBuffer.imgRasterAtomic.descriptor.imageView);
  }


  if(m_supportsClusterRaytracing && !m_frameBuffer.useRasterization)
  {
    // ray tracing depth
    VkImageCreateInfo imageInfo = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imageInfo.imageType         = VK_IMAGE_TYPE_2D;
    imageInfo.format            = m_frameBuffer.raytracingDepthFormat;
    imageInfo.extent.width      = m_frameBuffer.renderSize.width;
    imageInfo.extent.height     = m_frameBuffer.renderSize.height;
    imageInfo.extent.depth      = 1;
    imageInfo.mipLevels         = 1;
    imageInfo.arrayLayers       = 1;
    imageInfo.samples           = samplesUsed;
    imageInfo.tiling            = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.flags             = 0;
    imageInfo.initialLayout     = VK_IMAGE_LAYOUT_UNDEFINED;
    imageInfo.usage             = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;

    VkImageViewCreateInfo imageViewInfo           = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    imageViewInfo.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
    imageViewInfo.format                          = m_frameBuffer.raytracingDepthFormat;
    imageViewInfo.components.r                    = VK_COMPONENT_SWIZZLE_R;
    imageViewInfo.components.g                    = VK_COMPONENT_SWIZZLE_G;
    imageViewInfo.components.b                    = VK_COMPONENT_SWIZZLE_B;
    imageViewInfo.components.a                    = VK_COMPONENT_SWIZZLE_A;
    imageViewInfo.flags                           = 0;
    imageViewInfo.subresourceRange.levelCount     = 1;
    imageViewInfo.subresourceRange.baseMipLevel   = 0;
    imageViewInfo.subresourceRange.layerCount     = 1;
    imageViewInfo.subresourceRange.baseArrayLayer = 0;
    imageViewInfo.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;

    NVVK_CHECK(m_allocator.createImage(m_frameBuffer.imgRaytracingDepth, imageInfo, imageViewInfo));
    NVVK_DBG_NAME(m_frameBuffer.imgRaytracingDepth.image);
    NVVK_DBG_NAME(m_frameBuffer.imgRaytracingDepth.descriptor.imageView);

#if USE_DLSS
    if(m_frameBuffer.dlssMode == DlssMode::eRayReconstruction)
    {
      m_frameBuffer.dlssDenoiser.setResource(DlssRayReconstruction::ResourceType::eDepth,
                                             m_frameBuffer.imgRaytracingDepth.image,
                                             m_frameBuffer.imgRaytracingDepth.descriptor.imageView,
                                             m_frameBuffer.imgRaytracingDepth.format);
    }
#endif
  }

  if(m_frameBuffer.useVisibilityBuffer)
  {
    VkImageCreateInfo imageInfo = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    imageInfo.imageType         = VK_IMAGE_TYPE_2D;
    imageInfo.format            = m_frameBuffer.visibilityBufferFormat;
    imageInfo.extent.width      = m_frameBuffer.renderSize.width;
    imageInfo.extent.height     = m_frameBuffer.renderSize.height;
    imageInfo.extent.depth      = 1;
    imageInfo.mipLevels         = 1;
    imageInfo.arrayLayers       = 1;
    imageInfo.samples           = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling            = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.initialLayout     = VK_IMAGE_LAYOUT_UNDEFINED;
    imageInfo.usage             = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT;

    VkImageViewCreateInfo imageViewInfo       = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    imageViewInfo.viewType                    = VK_IMAGE_VIEW_TYPE_2D;
    imageViewInfo.format                      = imageInfo.format;
    imageViewInfo.subresourceRange.levelCount = 1;
    imageViewInfo.subresourceRange.layerCount = 1;
    imageViewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;

    NVVK_CHECK(m_allocator.createImage(m_frameBuffer.imgVisibilityBuffer, imageInfo, imageViewInfo));
    NVVK_DBG_NAME(m_frameBuffer.imgVisibilityBuffer.image);
    NVVK_DBG_NAME(m_frameBuffer.imgVisibilityBuffer.descriptor.imageView);
  }

  // for two pass culling in rasterization need two
  for(uint32_t i = 0; i < 2; i++)
  {
    m_hiz.setupUpdateInfos(m_hizUpdate[i], m_frameBuffer.renderSize.width, m_frameBuffer.renderSize.height,
                           m_frameBuffer.depthStencilFormat, VK_IMAGE_ASPECT_DEPTH_BIT);

    // hiz
    VkImageCreateInfo hizImageInfo = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    hizImageInfo.imageType         = VK_IMAGE_TYPE_2D;
    hizImageInfo.format            = m_hizUpdate[i].farInfo.format;
    hizImageInfo.extent.width      = m_hizUpdate[i].farInfo.width;
    hizImageInfo.extent.height     = m_hizUpdate[i].farInfo.height;
    hizImageInfo.mipLevels         = m_hizUpdate[i].farInfo.mipLevels;
    hizImageInfo.extent.depth      = 1;
    hizImageInfo.arrayLayers       = 1;
    hizImageInfo.samples           = VK_SAMPLE_COUNT_1_BIT;
    hizImageInfo.tiling            = VK_IMAGE_TILING_OPTIMAL;
    hizImageInfo.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    hizImageInfo.flags = 0;
    hizImageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    NVVK_CHECK(m_allocator.createImage(m_frameBuffer.imgHizFar[i], hizImageInfo));
    NVVK_DBG_NAME(m_frameBuffer.imgHizFar[i].image);

    m_hizUpdate[i].sourceImage = m_frameBuffer.imgDepthStencil.image;
    m_hizUpdate[i].farImage    = m_frameBuffer.imgHizFar[i].image;
    m_hizUpdate[i].nearImage   = VK_NULL_HANDLE;

    m_hiz.initUpdateViews(m_hizUpdate[i]);
    m_hiz.updateDescriptorSet(m_hizUpdate[i], i);
  }

  if(m_frameBuffer.useRasterization)
  {
    HbaoPass::FrameConfig config;
    config.targetWidth             = m_frameBuffer.renderSize.width;
    config.targetHeight            = m_frameBuffer.renderSize.height;
    config.quarterRes              = m_frameBuffer.hbaoQuarterRes;
    config.sourceDepth.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    config.sourceDepth.imageView   = m_frameBuffer.viewDepth;
    config.sourceDepth.sampler     = VK_NULL_HANDLE;
    config.targetColor.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
#if USE_DLSS
    if(m_frameBuffer.dlssMode == DlssMode::eSuperResolution)
    {
      config.targetColor.imageView = m_frameBuffer.dlssUpscaler.getGBuffer().getColorImageView(DlssUpscaler::eDlssInputColor);
    }
    else
#endif
    {
      config.targetColor.imageView = m_frameBuffer.imgColor.descriptor.imageView;
    }
    config.targetColor.sampler = VK_NULL_HANDLE;

    m_hbaoPass.initFrame(m_hbaoFrame, config, cmd);
    updateTonemapDescriptors();
  }

  cmdImageTransition(cmd, m_frameBuffer.imgHizFar[0], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
  cmdImageTransition(cmd, m_frameBuffer.imgHizFar[1], VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
  if(m_frameBuffer.imgRaytracingDepth.image)
  {
    cmdImageTransition(cmd, m_frameBuffer.imgRaytracingDepth, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
  }
  if(m_frameBuffer.imgRasterAtomic.image)
  {
    cmdImageTransition(cmd, m_frameBuffer.imgRasterAtomic, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
  }
  if(m_frameBuffer.imgVisibilityBuffer.image)
  {
    cmdImageTransition(cmd, m_frameBuffer.imgVisibilityBuffer, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
  }

  {
    VkClearColorValue clear = {};
    clear.float32[0]        = 0.0f;
    clear.float32[1]        = 0.0f;
    clear.float32[2]        = 0.0f;
    clear.float32[3]        = 0.0f;

    VkImageSubresourceRange subResourceRange;
    subResourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    subResourceRange.baseArrayLayer = 0;
    subResourceRange.baseMipLevel   = 0;
    subResourceRange.layerCount     = VK_REMAINING_ARRAY_LAYERS;
    subResourceRange.levelCount     = VK_REMAINING_MIP_LEVELS;
    vkCmdClearColorImage(cmd, m_frameBuffer.imgHizFar[0].image, VK_IMAGE_LAYOUT_GENERAL, &clear, 1, &subResourceRange);
    vkCmdClearColorImage(cmd, m_frameBuffer.imgHizFar[1].image, VK_IMAGE_LAYOUT_GENERAL, &clear, 1, &subResourceRange);
  }

  {
    VkViewport vp;
    VkRect2D   sc;
    vp.x        = 0;
    vp.y        = 0;
    vp.width    = float(m_frameBuffer.renderSize.width);
    vp.height   = float(m_frameBuffer.renderSize.height);
    vp.minDepth = 0.0f;
    vp.maxDepth = 1.0f;

    sc.offset.x = 0;
    sc.offset.y = 0;
    sc.extent   = m_frameBuffer.renderSize;

    m_frameBuffer.viewport = vp;
    m_frameBuffer.scissor  = sc;
  }
}

void Resources::setFramebufferUseRasterization(bool enabled)
{
  if(m_frameBuffer.useRasterization != enabled)
  {
    m_frameBuffer.useRasterization = enabled;
    VkCommandBuffer cmd            = createTempCmdBuffer();

    deinitFramebufferRenderSizeDependent();
    updateFramebufferRenderSizeDependent(cmd);
    tempSyncSubmit(cmd);

    updateFramebufferMemBytes();
  }
}

void Resources::setFramebufferUseRasterAtomic(bool enabled)
{
  if(m_frameBuffer.useRasterAtomic != enabled)
  {
    m_frameBuffer.useRasterAtomic = enabled;
    VkCommandBuffer cmd           = createTempCmdBuffer();

    deinitFramebufferRenderSizeDependent();
    updateFramebufferRenderSizeDependent(cmd);
    tempSyncSubmit(cmd);

    updateFramebufferMemBytes();
  }
}

void Resources::setFramebufferUseVisibilityBuffer(bool enabled)
{
  if(m_frameBuffer.useVisibilityBuffer != enabled)
  {
    m_frameBuffer.useVisibilityBuffer = enabled;
    VkCommandBuffer cmd               = createTempCmdBuffer();

    deinitFramebufferRenderSizeDependent();
    updateFramebufferRenderSizeDependent(cmd);
    tempSyncSubmit(cmd);

    updateFramebufferMemBytes();
  }
}

#if USE_DLSS
void Resources::updateFramebufferDlss(VkCommandBuffer cmd)
{
  switch(m_frameBuffer.dlssMode)
  {
    case DlssMode::eRayReconstruction: {
      // setup resources
      VkExtent2D renderSize = m_frameBuffer.dlssDenoiser.updateSize(cmd, m_frameBuffer.targetSize, m_frameBuffer.dlssQuality);

      if(!m_frameBuffer.dlssDenoiser.isActive())
      {
        LOGW("DLSS-RR initialization failed; falling back to native rendering.\n");
        m_frameBuffer.dlssDenoiser.deinitResources();
        m_frameBuffer.dlssMode    = DlssMode::eNone;
        m_frameBuffer.hasDenoiser = false;
        m_frameBuffer.renderSize  = m_frameBuffer.targetSize;
        break;
      }

      m_frameBuffer.dlssDenoiser.setResource(DlssRayReconstruction::ResourceType::eColorOut, m_frameBuffer.imgColor.image,
                                             m_frameBuffer.imgColor.descriptor.imageView, m_frameBuffer.imgColor.format);

      m_frameBuffer.renderSize = renderSize;
      break;
    }
    case DlssMode::eSuperResolution: {
      VkExtent2D renderSize = m_frameBuffer.dlssUpscaler.updateSize(cmd, m_frameBuffer.targetSize, m_frameBuffer.dlssQuality);

      if(!m_frameBuffer.dlssUpscaler.isActive())
      {
        LOGW("DLSS-SR initialization failed; falling back to native rendering.\n");
        m_frameBuffer.dlssUpscaler.deinitResources();
        m_frameBuffer.dlssMode    = DlssMode::eNone;
        m_frameBuffer.hasDenoiser = false;
        m_frameBuffer.renderSize  = m_frameBuffer.targetSize;
        break;
      }

      m_frameBuffer.renderSize = renderSize;
      m_frameBuffer.dlssUpscaler.setOutputResource(m_frameBuffer.imgColor.image, m_frameBuffer.imgColor.descriptor.imageView,
                                                   m_frameBuffer.imgColor.format);
      m_frameBuffer.dlssSrColorLayout  = VK_IMAGE_LAYOUT_GENERAL;
      m_frameBuffer.dlssSrMotionLayout = VK_IMAGE_LAYOUT_GENERAL;
      break;
    }
    case DlssMode::eNone:
    default:
      m_frameBuffer.renderSize = m_frameBuffer.targetSize;
      break;
  }

  updateFramebufferScales();
}

void Resources::initDlssAsync(DlssMode mode, NVSDK_NGX_PerfQuality_Value dlssQuality)
{
  // one at a time, the other is started once this one is polled
  if(isDlssLoading())
    return;

  if(mode == DlssMode::eRayReconstruction)
  {
    m_frameBuffer.dlssDenoiser.initAsync();
  }
  else if(mode == DlssMode::eSuperResolution)
  {
    m_frameBuffer.dlssUpscaler.initAsync(dlssQuality);
  }
}

bool Resources::isDlssLoading() const
{
  return m_frameBuffer.dlssDenoiser.isInitPending() || m_frameBuffer.dlssUpscaler.isInitPending();
}

Resources::DlssMode Resources::pollDlssInit()
{
  DlssMode finished = DlssMode::eNone;
  if(m_frameBuffer.dlssDenoiser.pollInit())
    finished = DlssMode::eRayReconstruction;
  if(m_frameBuffer.dlssUpscaler.pollInit())
    finished = DlssMode::eSuperResolution;

  // waiting for DLSS means benchmarking, nothing may load in the background then
  if(finished != DlssMode::eNone && !m_dlssWaitForInit)
  {
    // prepare the other mode as well, users tend to switch between rasterization and ray tracing
    m_frameBuffer.dlssDenoiser.initAsync();
    m_frameBuffer.dlssUpscaler.initAsync(m_frameBuffer.dlssQuality);
  }
  return finished;
}

void Resources::setFramebufferDlss(DlssMode mode, NVSDK_NGX_PerfQuality_Value dlssQuality)
{
  if(!m_dlssWaitForInit
     && ((mode == DlssMode::eRayReconstruction && !m_frameBuffer.dlssDenoiser.isInitialized())
         || (mode == DlssMode::eSuperResolution && !m_frameBuffer.dlssUpscaler.isInitialized())))
  {
    // render natively until the init is done
    initDlssAsync(mode, dlssQuality);
    mode = DlssMode::eNone;
  }

  if(m_frameBuffer.dlssMode != mode || m_frameBuffer.dlssQuality != dlssQuality)
  {
    m_frameBuffer.dlssMode    = mode;
    m_frameBuffer.hasDenoiser = mode != DlssMode::eNone;
    m_frameBuffer.dlssQuality = dlssQuality;

    if(mode == DlssMode::eRayReconstruction)
    {
      m_frameBuffer.dlssDenoiser.ensureInitialized();
    }
    else if(mode == DlssMode::eSuperResolution)
    {
      m_frameBuffer.dlssUpscaler.ensureInitialized(dlssQuality);
    }

    VkCommandBuffer cmd = createTempCmdBuffer();

    if(mode != DlssMode::eRayReconstruction)
    {
      m_frameBuffer.dlssDenoiser.deinitResources();
    }
    if(mode != DlssMode::eSuperResolution)
    {
      m_frameBuffer.dlssUpscaler.deinitResources();
    }

    // updateFramebufferDlss handles the eNone case in its switch and always
    // refreshes the framebuffer scales from renderSize. Calling it in both
    // branches keeps them in sync — the previous eNone shortcut left
    // them at the last DLSS ratio, which broke mouseover picking.
    updateFramebufferDlss(cmd);
    deinitFramebufferRenderSizeDependent();
    updateFramebufferRenderSizeDependent(cmd);
    tempSyncSubmit(cmd);

    updateFramebufferMemBytes();
    // the render size follows the DLSS mode
    logFramebufferSizes(m_frameBuffer);
  }
}

void Resources::setFramebufferDlss(bool enabled, NVSDK_NGX_PerfQuality_Value dlssQuality)
{
  setFramebufferDlss(enabled ? DlssMode::eRayReconstruction : DlssMode::eNone, dlssQuality);
}
#endif

void Resources::deinitFramebufferRenderSizeDependent()
{
  m_allocator.destroyImage(m_frameBuffer.imgDepthStencil);
  m_allocator.destroyImage(m_frameBuffer.imgHizFar[0]);
  m_allocator.destroyImage(m_frameBuffer.imgHizFar[1]);
  m_allocator.destroyImage(m_frameBuffer.imgRaytracingDepth);
  m_allocator.destroyImage(m_frameBuffer.imgRasterAtomic);
  m_allocator.destroyImage(m_frameBuffer.imgVisibilityBuffer);

  vkDestroyImageView(m_device, m_frameBuffer.viewDepth, nullptr);
  m_frameBuffer.viewDepth = VK_NULL_HANDLE;

  m_hiz.deinitUpdateViews(m_hizUpdate[0]);
  m_hiz.deinitUpdateViews(m_hizUpdate[1]);
  m_hbaoPass.deinitFrame(m_hbaoFrame);
}

void Resources::deinitFramebuffer()
{
  NVVK_CHECK(vkDeviceWaitIdle(m_device));

  m_allocator.destroyImage(m_frameBuffer.imgColor);
  m_allocator.destroyImage(m_frameBuffer.imgColorLdr);
  m_allocator.destroyImage(m_frameBuffer.imgColorResolved);

  deinitFramebufferRenderSizeDependent();

  m_frameBufferMemBytes = 0;
}

glm::vec2 Resources::getFramebufferMouseScale() const
{
  return m_frameBuffer.mouseScale;
}

void Resources::updateFramebufferScales()
{
  const VkExtent2D& renderSize = m_frameBuffer.renderSize;

  // by height, the lod error is relative to the render height
  m_frameBuffer.renderScale = float(renderSize.height) / float(m_frameBuffer.referenceSize.height);
  m_frameBuffer.mouseScale  = glm::vec2(renderSize.width, renderSize.height)
                             / glm::vec2(m_frameBuffer.windowSize.width, m_frameBuffer.windowSize.height);

  m_basicGraphicsState.rasterizationState.lineWidth = std::max(1.0f, m_frameBuffer.renderScale);
}

void Resources::getReadbackData(shaderio::Readback& readback)
{
  const shaderio::Readback* pReadback = m_commonBuffers.readBackHost.data();
  readback                            = pReadback[m_cycleIndex];
}

void Resources::clearReadbackData()
{
  memset(m_commonBuffers.readBackHost.data(), 0, m_commonBuffers.readBackHost.bufferSize);
}

void Resources::cmdBuildHiz(VkCommandBuffer cmd, const FrameConfig& frame, nvvk::ProfilerGpuTimer& profiler, uint32_t idx)
{
  auto timerSection = profiler.cmdFrameSection(cmd, "HiZ");

  // transition depth read optimal
  cmdImageTransition(cmd, m_frameBuffer.imgDepthStencil, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

  m_hiz.cmdUpdateHiz(cmd, m_hizUpdate[idx], idx);
}

#if USE_DLSS
static void cmdTransitionImageLayout(VkCommandBuffer cmd, VkImage image, VkImageLayout& currentLayout, VkImageLayout newLayout, VkImageAspectFlags aspects)
{
  if(currentLayout == newLayout)
    return;

  nvvk::ImageMemoryBarrierParams imageBarrier;
  imageBarrier.image                       = image;
  imageBarrier.oldLayout                   = currentLayout;
  imageBarrier.newLayout                   = newLayout;
  imageBarrier.subresourceRange.aspectMask = aspects;

  nvvk::cmdImageMemoryBarrier(cmd, imageBarrier);

  currentLayout = newLayout;
}
#endif

void Resources::cmdHBAO(VkCommandBuffer cmd, const FrameConfig& frame, nvvk::ProfilerGpuTimer& profiler, bool apply)
{
  auto timerSection = profiler.cmdFrameSection(cmd, "HBAO");

  // transition color to general
#if USE_DLSS
  if(m_frameBuffer.dlssMode == DlssMode::eSuperResolution)
  {
    auto& gbuffer = m_frameBuffer.dlssUpscaler.getGBuffer();
    cmdTransitionImageLayout(cmd, gbuffer.getColorImage(DlssUpscaler::eDlssInputColor), m_frameBuffer.dlssSrColorLayout,
                             VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT);
  }
  else
#endif
  {
    cmdImageTransition(cmd, m_frameBuffer.imgColor, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
  }

  // transition depth read optimal
  cmdImageTransition(cmd, m_frameBuffer.imgDepthStencil, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

  // darkening linear color, 2.2 keeps the strength it has on the display values of the visualizations
  HbaoPass::Settings settings = frame.hbaoSettings;
  if(frame.frameConstants.tonemapMode != TONEMAP_MODE_BYPASS)
  {
    settings.powerExponent *= 2.2f;
  }
  m_hbaoPass.cmdCompute(cmd, m_hbaoFrame, settings, apply);

  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT);
}

void Resources::initShadingPasses()
{
  // tonemap
  {
    nvvk::DescriptorBindings bindings;
    bindings.addBinding(BINDINGS_FRAME_UBO, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    bindings.addBinding(BINDINGS_READBACK_SSBO, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    bindings.addBinding(BINDINGS_TONEMAP_IN, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    bindings.addBinding(BINDINGS_TONEMAP_OUT, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    bindings.addBinding(BINDINGS_TONEMAP_HBAO_UBO, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    bindings.addBinding(BINDINGS_TONEMAP_HBAO_DEPTH, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    bindings.addBinding(BINDINGS_TONEMAP_HBAO_RESULT, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    m_tonemap.dset.init(bindings, m_device);

    nvvk::createPipelineLayout(m_device, &m_tonemap.pipelineLayout, {m_tonemap.dset.getLayout()});

    nvvk::WriteSetContainer writeSets;
    writeSets.append(m_tonemap.dset.makeWrite(BINDINGS_FRAME_UBO), m_commonBuffers.frameConstants);
    writeSets.append(m_tonemap.dset.makeWrite(BINDINGS_READBACK_SSBO), m_commonBuffers.readBack);
    vkUpdateDescriptorSets(m_device, writeSets.size(), writeSets.data(), 0, nullptr);
  }

  // sky lighting
  {
    VkImageCreateInfo imageInfo = DEFAULT_VkImageCreateInfo;
    imageInfo.flags             = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    imageInfo.format            = VK_FORMAT_R16G16B16A16_SFLOAT;
    imageInfo.extent            = {SKY_ENV_SIZE, SKY_ENV_SIZE, 1};
    imageInfo.mipLevels         = SKY_ENV_MIPS;
    imageInfo.arrayLayers       = 6;
    imageInfo.usage             = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;

    VkImageViewCreateInfo viewInfo = DEFAULT_VkImageViewCreateInfo;
    viewInfo.viewType              = VK_IMAGE_VIEW_TYPE_CUBE;
    viewInfo.format                = imageInfo.format;
    viewInfo.subresourceRange      = {VK_IMAGE_ASPECT_COLOR_BIT, 0, SKY_ENV_MIPS, 0, 6};

    NVVK_CHECK(m_allocator.createImage(m_skyLighting.env, imageInfo, viewInfo));
    NVVK_DBG_NAME(m_skyLighting.env.image);

    imageInfo.extent                     = {SKY_IRRADIANCE_SIZE, SKY_IRRADIANCE_SIZE, 1};
    imageInfo.mipLevels                  = 1;
    viewInfo.subresourceRange.levelCount = 1;
    NVVK_CHECK(m_allocator.createImage(m_skyLighting.irradiance, imageInfo, viewInfo));
    NVVK_DBG_NAME(m_skyLighting.irradiance.image);

    // the bake writes 2d array views of the individual mips
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    viewInfo.image    = m_skyLighting.env.image;
    for(uint32_t mip = 0; mip < SKY_ENV_MIPS; mip++)
    {
      viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip, 1, 0, 6};
      NVVK_CHECK(vkCreateImageView(m_device, &viewInfo, nullptr, &m_skyLighting.envMipViews[mip]));
    }
    viewInfo.image            = m_skyLighting.irradiance.image;
    viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 6};
    NVVK_CHECK(vkCreateImageView(m_device, &viewInfo, nullptr, &m_skyLighting.irradianceStorageView));

    m_skyLighting.env.descriptor.sampler        = m_samplerTriLinear;
    m_skyLighting.irradiance.descriptor.sampler = m_samplerTriLinear;

    VkCommandBuffer cmd = createTempCmdBuffer();
    cmdImageTransition(cmd, m_skyLighting.env, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    cmdImageTransition(cmd, m_skyLighting.irradiance, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    tempSyncSubmit(cmd);

    nvvk::DescriptorBindings bindings;
    bindings.addBinding(BINDINGS_SKYBAKE_ENV, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, SKY_ENV_MIPS, VK_SHADER_STAGE_COMPUTE_BIT);
    bindings.addBinding(BINDINGS_SKYBAKE_IRRADIANCE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    bindings.addBinding(BINDINGS_SKYBAKE_FRAME_SSBO, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    bindings.addBinding(BINDINGS_ENV_HDRI_TEX, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT);
    m_skyLighting.dset.init(bindings, m_device);

    nvvk::createPipelineLayout(m_device, &m_skyLighting.pipelineLayout, {m_skyLighting.dset.getLayout()},
                               {{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(shaderio::SkyBakePush)}});

    VkDescriptorImageInfo mipInfos[SKY_ENV_MIPS];
    for(uint32_t mip = 0; mip < SKY_ENV_MIPS; mip++)
    {
      mipInfos[mip] = {VK_NULL_HANDLE, m_skyLighting.envMipViews[mip], VK_IMAGE_LAYOUT_GENERAL};
    }
    VkDescriptorImageInfo irradianceInfo = {VK_NULL_HANDLE, m_skyLighting.irradianceStorageView, VK_IMAGE_LAYOUT_GENERAL};

    nvvk::WriteSetContainer writeSets;
    writeSets.append(m_skyLighting.dset.makeWrite(BINDINGS_SKYBAKE_ENV, 0, 0, SKY_ENV_MIPS), mipInfos);
    writeSets.append(m_skyLighting.dset.makeWrite(BINDINGS_SKYBAKE_IRRADIANCE), irradianceInfo);
    writeSets.append(m_skyLighting.dset.makeWrite(BINDINGS_SKYBAKE_FRAME_SSBO), m_commonBuffers.frameConstants);
    vkUpdateDescriptorSets(m_device, writeSets.size(), writeSets.data(), 0, nullptr);
  }

  m_envHdri.init(&m_allocator, &m_samplerPool);
  loadEnvHdri({});

  reloadShadingShaders();
}

bool Resources::loadEnvHdri(const std::filesystem::path& file)
{
  vkDeviceWaitIdle(m_device);
  m_envHdri.destroyEnvironment();

  // HdrIbl creates the image in an undefined layout and leaves the transitions to the uploader
  m_uploader.setEnableLayoutBarriers(true);
  VkCommandBuffer cmd = createTempCmdBuffer();
  if(file.empty())
  {
    m_envHdri.loadEnvironment(cmd, m_uploader, std::span<float>{}, {0, 0});
  }
  else
  {
    m_envHdri.loadEnvironment(cmd, m_uploader, file, true);
  }
  m_uploader.cmdUploadAppended(cmd);
  // the sky bake reads coarser mips for wide samples
  VkExtent2D size = m_envHdri.getHdrImageSize();
  if(m_envHdri.isValid() && size.width > 1 && size.height > 1)
  {
    nvvk::cmdGenerateMipmaps(cmd, m_envHdri.getHdrImage().image, size, nvvk::mipLevels(size));
  }
  tempSyncSubmit(cmd);
  m_uploader.releaseStaging();
  m_uploader.setEnableLayoutBarriers(false);

  nvvk::WriteSetContainer writeSets;
  writeSets.append(m_skyLighting.dset.makeWrite(BINDINGS_ENV_HDRI_TEX), m_envHdri.getHdrImage().descriptor);
  vkUpdateDescriptorSets(m_device, writeSets.size(), writeSets.data(), 0, nullptr);

  m_envHdriVersion++;
  m_skyLighting.valid = false;

  if(!file.empty() && !m_envHdri.isValid())
  {
    LOGW("HDRI %s could not be loaded\n", nvutils::utf8FromPath(file).c_str());
    return false;
  }
  return true;
}

bool Resources::hasShadingPasses() const
{
  for(VkPipeline pipeline : m_tonemap.pipelines)
  {
    if(!pipeline)
      return false;
  }
  return m_skyLighting.pipeline != VK_NULL_HANDLE;
}

bool Resources::reloadShadingShaders()
{
  Shader shaders[TonemapPass::VARIANTS + 1];
  for(uint32_t v = 0; v < TonemapPass::VARIANTS; v++)
  {
    shaderc::CompileOptions options = makeCompilerOptions();
    options.AddMacroDefinition("TONEMAP_HBAO", v != TonemapPass::VARIANT_PLAIN ? "1" : "0");
    compileShader(shaders[v], VK_SHADER_STAGE_COMPUTE_BIT, "tonemap.comp.glsl", &options, std::to_string(v).c_str());
  }
  compileShader(shaders[TonemapPass::VARIANTS], VK_SHADER_STAGE_COMPUTE_BIT, "sky_bake.comp.glsl");

  if(!verifyShaders(TonemapPass::VARIANTS + 1, shaders))
  {
    return false;
  }

  for(uint32_t v = 0; v < TonemapPass::VARIANTS; v++)
  {
    vkDestroyPipeline(m_device, m_tonemap.pipelines[v], nullptr);
    m_tonemap.shaders[v] = std::move(shaders[v]);
  }
  vkDestroyPipeline(m_device, m_skyLighting.pipeline, nullptr);
  m_skyLighting.shader = std::move(shaders[TonemapPass::VARIANTS]);

  VkComputePipelineCreateInfo compInfo = {VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  compInfo.stage                       = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
  compInfo.stage.stage                 = VK_SHADER_STAGE_COMPUTE_BIT;
  compInfo.stage.pName                 = "main";

  compInfo.layout = m_tonemap.pipelineLayout;
  for(uint32_t v = 0; v < TonemapPass::VARIANTS; v++)
  {
    createComputePipeline(compInfo, m_tonemap.shaders[v], m_tonemap.pipelines[v]);
  }
  compInfo.layout = m_skyLighting.pipelineLayout;
  createComputePipeline(compInfo, m_skyLighting.shader, m_skyLighting.pipeline);

  // the bake itself may have changed
  m_skyLighting.valid = false;

  return true;
}

void Resources::deinitShadingPasses()
{
  for(VkPipeline pipeline : m_tonemap.pipelines)
  {
    vkDestroyPipeline(m_device, pipeline, nullptr);
  }
  vkDestroyPipelineLayout(m_device, m_tonemap.pipelineLayout, nullptr);
  m_tonemap.dset.deinit();

  m_envHdri.destroyEnvironment();
  m_envHdri.deinit();

  vkDestroyPipeline(m_device, m_skyLighting.pipeline, nullptr);
  vkDestroyPipelineLayout(m_device, m_skyLighting.pipelineLayout, nullptr);
  m_skyLighting.dset.deinit();
  for(VkImageView view : m_skyLighting.envMipViews)
  {
    vkDestroyImageView(m_device, view, nullptr);
  }
  vkDestroyImageView(m_device, m_skyLighting.irradianceStorageView, nullptr);
  m_allocator.destroyImage(m_skyLighting.env);
  m_allocator.destroyImage(m_skyLighting.irradiance);

  m_tonemap     = {};
  m_skyLighting = {};
}

void Resources::updateTonemapDescriptors()
{
  VkDescriptorImageInfo inInfo = {VK_NULL_HANDLE, m_frameBuffer.imgColor.descriptor.imageView, VK_IMAGE_LAYOUT_GENERAL};
  VkDescriptorImageInfo outInfo = {VK_NULL_HANDLE, m_frameBuffer.imgColorLdr.descriptor.imageView, VK_IMAGE_LAYOUT_GENERAL};

  nvvk::WriteSetContainer writeSets;
  writeSets.append(m_tonemap.dset.makeWrite(BINDINGS_TONEMAP_IN), inInfo);
  writeSets.append(m_tonemap.dset.makeWrite(BINDINGS_TONEMAP_OUT), outInfo);
  if(m_hbaoFrame.slot != ~0u)
  {
    writeSets.append(m_tonemap.dset.makeWrite(BINDINGS_TONEMAP_HBAO_UBO), m_hbaoPass.getUboInfo(m_hbaoFrame));
    writeSets.append(m_tonemap.dset.makeWrite(BINDINGS_TONEMAP_HBAO_DEPTH), m_hbaoFrame.config.sourceDepth);
    writeSets.append(m_tonemap.dset.makeWrite(BINDINGS_TONEMAP_HBAO_RESULT), m_hbaoFrame.images.result);
  }
  vkUpdateDescriptorSets(m_device, writeSets.size(), writeSets.data(), 0, nullptr);
}

void Resources::cmdTonemap(VkCommandBuffer cmd, nvvk::ProfilerGpuTimer& profiler, uint32_t variant)
{
  // also runs without a renderer, which fails to init without these
  if(!m_tonemap.pipelines[variant])
  {
    return;
  }

  auto timerSection = profiler.cmdFrameSection(cmd, "Tonemap");

  cmdImageTransition(cmd, m_frameBuffer.imgColor, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL, true);
  cmdImageTransition(cmd, m_frameBuffer.imgColorLdr, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);

  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_tonemap.pipelineLayout, 0, 1, m_tonemap.dset.getSetPtr(), 0, nullptr);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_tonemap.pipelines[variant]);
  vkCmdDispatch(cmd, (m_frameBuffer.targetSize.width + TONEMAP_WORKGROUP - 1) / TONEMAP_WORKGROUP,
                (m_frameBuffer.targetSize.height + TONEMAP_WORKGROUP - 1) / TONEMAP_WORKGROUP, 1);

  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT);
}

void Resources::cmdUpdateSkyLighting(VkCommandBuffer cmd, const FrameConfig& frame, nvvk::ProfilerGpuTimer& profiler)
{
  shaderio::SkyBakePush push{};
  push.sky            = frame.frameConstants.skyPhysical;
  push.upDir          = glm::normalize(frame.frameConstants.wUpDir);
  push.envHdri        = frame.frameConstants.envHdri;
  push.envHdriVersion = m_envHdriVersion;

  if(m_skyLighting.valid && memcmp(&push, &m_skyLighting.baked, sizeof(push)) == 0)
  {
    return;
  }

  auto timerSection = profiler.cmdFrameSection(cmd, "Sky Bake");

  cmdImageTransition(cmd, m_skyLighting.env, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
  cmdImageTransition(cmd, m_skyLighting.irradiance, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                         VK_ACCESS_2_MEMORY_READ_BIT, VK_ACCESS_2_SHADER_WRITE_BIT);

  vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_skyLighting.pipelineLayout, 0, 1,
                          m_skyLighting.dset.getSetPtr(), 0, nullptr);
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, m_skyLighting.pipeline);

  auto dispatch = [&](uint32_t mode, uint32_t mip, uint32_t size, uint32_t faces) {
    push.mode = mode;
    push.mip  = mip;
    vkCmdPushConstants(cmd, m_skyLighting.pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(push), &push);
    uint32_t groups = (size + SKY_BAKE_WORKGROUP - 1) / SKY_BAKE_WORKGROUP;
    vkCmdDispatch(cmd, groups, groups, faces);
  };

  for(uint32_t mip = 0; mip < SKY_ENV_MIPS; mip++)
  {
    dispatch(SKY_BAKE_ENV, mip, SKY_ENV_SIZE >> mip, 6);
  }
  dispatch(SKY_BAKE_IRRADIANCE, 0, SKY_IRRADIANCE_SIZE, 6);
  dispatch(SKY_BAKE_SUN, 0, 1, 1);

  nvvk::cmdMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                         VK_ACCESS_2_SHADER_WRITE_BIT, VK_ACCESS_2_MEMORY_READ_BIT);
  cmdImageTransition(cmd, m_skyLighting.env, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  cmdImageTransition(cmd, m_skyLighting.irradiance, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

  push.mode           = 0;
  push.mip            = 0;
  m_skyLighting.baked = push;
  m_skyLighting.valid = true;
}

bool Resources::compileShader(shaderc::SpvCompilationResult& compiled,
                              VkShaderStageFlagBits          shaderStage,
                              const std::filesystem::path&   filePath,
                              shaderc::CompileOptions*       options,
                              const std::filesystem::path&   dumpFileName)
{
  compiled = m_glslCompiler.compileFile(filePath, nvvkglsl::getShaderKind(shaderStage), options);
  if(compiled.GetCompilationStatus() == shaderc_compilation_status_success)
  {
    if(m_dumpSpirv)
    {
      // dump spirv files for improved aftermath debugging
      std::filesystem::path dumpFile = dumpFileName.empty() ? filePath.stem() : dumpFileName;
      dumpFile += ".spirv";

      nvutils::dumpSpirv(dumpFile, nvvkglsl::GlslCompiler::getSpirv(compiled), nvvkglsl::GlslCompiler::getSpirvSize(compiled));
    }
    return true;
  }
  else
  {
    std::string errorMessage = compiled.GetErrorMessage();
    if(!errorMessage.empty())
      nvutils::Logger::getInstance().log(nvutils::Logger::LogLevel::eWARNING, "%s", errorMessage.c_str());
    return false;
  }
}

bool Resources::compileShader(Shader&                      shader,
                              VkShaderStageFlagBits        shaderStage,
                              const std::filesystem::path& filePath,
                              shaderc::CompileOptions*     options,
                              const char*                  variant)
{
  shader.fileName = filePath.stem();
  if(variant)
  {
    shader.fileName += std::string(".") + variant;
  }
  return compileShader(shader.compiled, shaderStage, filePath, options, shader.fileName);
}

void Resources::dumpPipelineInternals(VkPipeline pipeline, const Shader& shader)
{
  if(!m_dumpInternal)
    return;

  nvvk::dumpPipelineInternals(m_device, pipeline, shader.fileName);
}

void Resources::createComputePipeline(VkComputePipelineCreateInfo& compInfo, const Shader& shader, VkPipeline& pipeline)
{
  VkShaderModuleCreateInfo shaderInfo = nvvkglsl::GlslCompiler::makeShaderModuleCreateInfo(shader);

  compInfo.stage.pNext = &shaderInfo;
  compInfo.flags |= getPipelineCreateFlags();

  NVVK_CHECK(vkCreateComputePipelines(m_device, nullptr, 1, &compInfo, nullptr, &pipeline));

  dumpPipelineInternals(pipeline, shader);
}

VkCommandBuffer Resources::createTempCmdBuffer()
{
  VkCommandBufferAllocateInfo allocInfo = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  allocInfo.level                       = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  allocInfo.commandPool                 = m_tempCommandPool;
  allocInfo.commandBufferCount          = 1;

  VkCommandBuffer cmd;
  NVVK_CHECK(vkAllocateCommandBuffers(m_device, &allocInfo, &cmd));

  VkCommandBufferBeginInfo beginInfo = {};
  beginInfo.sType                    = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  beginInfo.flags                    = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  beginInfo.pInheritanceInfo         = nullptr;

  NVVK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo));

  return cmd;
}

void Resources::tempSyncSubmit(VkCommandBuffer cmd)
{
  vkEndCommandBuffer(cmd);

  VkCommandBufferSubmitInfo cmdInfo = {
      .sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
      .commandBuffer = cmd,
  };

  VkSubmitInfo2 submitInfo2 = {
      .sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
      .flags                  = 0,
      .commandBufferInfoCount = 1,
      .pCommandBufferInfos    = &cmdInfo,
  };

  NVVK_CHECK(vkQueueSubmit2(m_queue.queue, 1, &submitInfo2, nullptr));
  NVVK_CHECK(vkDeviceWaitIdle(m_device));

  vkFreeCommandBuffers(m_device, m_tempCommandPool, 1, &cmd);
}

void Resources::cmdBeginRendering(VkCommandBuffer cmd, bool hasSecondary, VkAttachmentLoadOp loadOpColor, VkAttachmentLoadOp loadOpDepth)
{
  VkClearValue colorClear{.color = {m_bgColor.x, m_bgColor.y, m_bgColor.z, m_bgColor.w}};
  VkClearValue depthClear{.depthStencil = {0.0F, 0}};

  cmdImageTransition(cmd, m_frameBuffer.imgColor, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
  cmdImageTransition(cmd, m_frameBuffer.imgDepthStencil, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

  VkRenderingAttachmentInfo colorAttachment = {
      .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView   = m_frameBuffer.imgColor.descriptor.imageView,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp      = loadOpColor,
      .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue  = colorClear,
  };

  // Shared depth attachment
  VkRenderingAttachmentInfo depthStencilAttachment{
      .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView   = m_frameBuffer.imgDepthStencil.descriptor.imageView,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp      = loadOpDepth,
      .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue  = depthClear,
  };

  // Dynamic rendering information: color and depth attachments
  VkRenderingInfo renderingInfo{
      .sType                = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags                = hasSecondary ? VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT : VkRenderingFlags(0),
      .renderArea           = m_frameBuffer.scissor,
      .layerCount           = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments    = &colorAttachment,
      .pDepthAttachment     = &depthStencilAttachment,
  };

  vkCmdBeginRendering(cmd, &renderingInfo);

  vkCmdSetViewportWithCount(cmd, 1, &m_frameBuffer.viewport);
  vkCmdSetScissorWithCount(cmd, 1, &m_frameBuffer.scissor);
}

#if USE_DLSS
void Resources::cmdBeginRenderingDlssSrColor(VkCommandBuffer cmd, VkAttachmentLoadOp loadOpColor, VkAttachmentLoadOp loadOpDepth)
{
  VkClearValue colorClear{.color = {m_bgColor.x, m_bgColor.y, m_bgColor.z, m_bgColor.w}};
  VkClearValue depthClear{.depthStencil = {0.0F, 0}};

  auto& gbuffer = m_frameBuffer.dlssUpscaler.getGBuffer();

  cmdTransitionImageLayout(cmd, gbuffer.getColorImage(DlssUpscaler::eDlssInputColor), m_frameBuffer.dlssSrColorLayout,
                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
  cmdImageTransition(cmd, m_frameBuffer.imgDepthStencil, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

  VkRenderingAttachmentInfo colorAttachment = {
      .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView   = gbuffer.getColorImageView(DlssUpscaler::eDlssInputColor),
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp      = loadOpColor,
      .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue  = colorClear,
  };

  VkRenderingAttachmentInfo depthStencilAttachment{
      .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView   = m_frameBuffer.imgDepthStencil.descriptor.imageView,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp      = loadOpDepth,
      .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue  = depthClear,
  };

  VkRenderingInfo renderingInfo{
      .sType                = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea           = m_frameBuffer.scissor,
      .layerCount           = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments    = &colorAttachment,
      .pDepthAttachment     = &depthStencilAttachment,
  };

  vkCmdBeginRendering(cmd, &renderingInfo);

  vkCmdSetViewportWithCount(cmd, 1, &m_frameBuffer.viewport);
  vkCmdSetScissorWithCount(cmd, 1, &m_frameBuffer.scissor);
}

void Resources::cmdBeginRenderingDlssSr(VkCommandBuffer cmd, VkAttachmentLoadOp loadOpColor, VkAttachmentLoadOp loadOpDepth, VkAttachmentLoadOp loadOpMotion)
{
  VkClearValue colorClear{.color = {m_bgColor.x, m_bgColor.y, m_bgColor.z, m_bgColor.w}};
  VkClearValue motionClear{.color = {0.0F, 0.0F, 0.0F, 0.0F}};
  VkClearValue depthClear{.depthStencil = {0.0F, 0}};

  auto& gbuffer = m_frameBuffer.dlssUpscaler.getGBuffer();

  cmdTransitionImageLayout(cmd, gbuffer.getColorImage(DlssUpscaler::eDlssInputColor), m_frameBuffer.dlssSrColorLayout,
                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
  cmdTransitionImageLayout(cmd, gbuffer.getColorImage(DlssUpscaler::eDlssMotion), m_frameBuffer.dlssSrMotionLayout,
                           VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
  cmdImageTransition(cmd, m_frameBuffer.imgDepthStencil, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                     VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);

  VkRenderingAttachmentInfo colorAttachments[2] = {
      {
          .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
          .imageView   = gbuffer.getColorImageView(DlssUpscaler::eDlssInputColor),
          .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
          .loadOp      = loadOpColor,
          .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
          .clearValue  = colorClear,
      },
      {
          .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
          .imageView   = gbuffer.getColorImageView(DlssUpscaler::eDlssMotion),
          .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
          .loadOp      = loadOpMotion,
          .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
          .clearValue  = motionClear,
      },
  };

  VkRenderingAttachmentInfo depthStencilAttachment{
      .sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView   = m_frameBuffer.imgDepthStencil.descriptor.imageView,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      .loadOp      = loadOpDepth,
      .storeOp     = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue  = depthClear,
  };

  VkRenderingInfo renderingInfo{
      .sType                = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea           = m_frameBuffer.scissor,
      .layerCount           = 1,
      .colorAttachmentCount = 2,
      .pColorAttachments    = colorAttachments,
      .pDepthAttachment     = &depthStencilAttachment,
  };

  vkCmdBeginRendering(cmd, &renderingInfo);

  vkCmdSetViewportWithCount(cmd, 1, &m_frameBuffer.viewport);
  vkCmdSetScissorWithCount(cmd, 1, &m_frameBuffer.scissor);
}

void Resources::cmdPrepareDlssSrEvaluation(VkCommandBuffer cmd)
{
  auto& gbuffer = m_frameBuffer.dlssUpscaler.getGBuffer();

  cmdTransitionImageLayout(cmd, gbuffer.getColorImage(DlssUpscaler::eDlssInputColor), m_frameBuffer.dlssSrColorLayout,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT);
  cmdTransitionImageLayout(cmd, gbuffer.getColorImage(DlssUpscaler::eDlssMotion), m_frameBuffer.dlssSrMotionLayout,
                           VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_ASPECT_COLOR_BIT);
  cmdImageTransition(cmd, m_frameBuffer.imgDepthStencil, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, VK_IMAGE_LAYOUT_GENERAL);
  cmdImageTransition(cmd, m_frameBuffer.imgColor, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
}

bool Resources::cmdEvaluateDlssSr(VkCommandBuffer cmd, glm::vec2 jitter, nvvk::ProfilerGpuTimer& profiler)
{
  auto timerSection = profiler.cmdFrameSection(cmd, "DLSS-SR");
  bool success      = m_frameBuffer.dlssUpscaler.upscale(cmd, jitter);
  if(!success && !m_dlssEvaluateFailed)
  {
    LOGE("DLSS-SR evaluation failed; falling back to native rendering.\n");
    m_dlssEvaluateFailed = true;
  }
  return success;
}
#endif

void Resources::cmdBeginRayTracing(VkCommandBuffer cmd)
{
  cmdImageTransition(cmd, m_frameBuffer.imgColor, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL);
}

void Resources::cmdImageTransition(VkCommandBuffer cmd, nvvk::Image& rimg, VkImageAspectFlags aspects, VkImageLayout newLayout, bool needBarrier) const
{
  if(newLayout == rimg.descriptor.imageLayout && !needBarrier)
    return;

  nvvk::ImageMemoryBarrierParams imageBarrier;
  imageBarrier.image                       = rimg.image;
  imageBarrier.oldLayout                   = rimg.descriptor.imageLayout;
  imageBarrier.newLayout                   = newLayout;
  imageBarrier.subresourceRange.aspectMask = aspects;

  nvvk::cmdImageMemoryBarrier(cmd, imageBarrier);

  rimg.descriptor.imageLayout = newLayout;
}

VkDeviceSize Resources::getDeviceLocalHeapSize() const
{
  const VkPhysicalDeviceMemoryProperties& memProperties = m_memoryProperties;

  for(uint32_t type = 0; type < memProperties.memoryTypeCount; type++)
  {
    // find the heap that is purely tagged as device local
    if(memProperties.memoryTypes[type].propertyFlags == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
    {
      return memProperties.memoryHeaps[memProperties.memoryTypes[type].heapIndex].size;
    }
  }

  // otherwise take something that is device local and host visible
  for(uint32_t type = 0; type < memProperties.memoryTypeCount; type++)
  {
    if((memProperties.memoryTypes[type].propertyFlags & (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
       == (VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
    {
      return memProperties.memoryHeaps[memProperties.memoryTypes[type].heapIndex].size;
    }
  }
  assert(0);
  return 0;
}

static VkDeviceSize getImageMemBytes(const nvvk::ResourceAllocator& allocator, const nvvk::Image& img)
{
  if(img.allocation == nullptr)
    return 0;
  VmaAllocationInfo info{};
  vmaGetAllocationInfo(allocator, img.allocation, &info);
  return info.size;
}

static VkDeviceSize getGBufferMemBytes(const nvvk::ResourceAllocator& allocator, const nvvk::GBuffer& gBuffer, uint32_t colorCount)
{
  VkDeviceSize bytes = 0;
  for(uint32_t i = 0; i < colorCount; i++)
  {
    bytes += getImageMemBytes(allocator, gBuffer.getColorNvvkImage(i));
  }
  bytes += getImageMemBytes(allocator, gBuffer.getDepthNvvkImage());
  return bytes;
}

void Resources::updateFramebufferMemBytes()
{
  VkDeviceSize bytes = 0;

  bytes += getImageMemBytes(m_allocator, m_frameBuffer.imgColor);
  bytes += getImageMemBytes(m_allocator, m_frameBuffer.imgColorLdr);
  bytes += getImageMemBytes(m_allocator, m_frameBuffer.imgColorResolved);
  bytes += getImageMemBytes(m_allocator, m_frameBuffer.imgDepthStencil);
  bytes += getImageMemBytes(m_allocator, m_frameBuffer.imgRaytracingDepth);
  bytes += getImageMemBytes(m_allocator, m_frameBuffer.imgVisibilityBuffer);
  bytes += getImageMemBytes(m_allocator, m_frameBuffer.imgRasterAtomic);
  bytes += getImageMemBytes(m_allocator, m_frameBuffer.imgHizFar[0]);
  bytes += getImageMemBytes(m_allocator, m_frameBuffer.imgHizFar[1]);

  bytes += getImageMemBytes(m_allocator, m_hbaoFrame.images.resultArray);
  bytes += getImageMemBytes(m_allocator, m_hbaoFrame.images.linearDepthArray);
  bytes += getImageMemBytes(m_allocator, m_hbaoFrame.images.viewNormal);
  bytes += getImageMemBytes(m_allocator, m_hbaoFrame.images.result);

#if USE_DLSS
  if(m_frameBuffer.dlssMode == DlssMode::eRayReconstruction)
  {
    bytes += getGBufferMemBytes(m_allocator, m_frameBuffer.dlssDenoiser.getGBuffers(), DlssDenoiser::eDlssCount);
  }
  else if(m_frameBuffer.dlssMode == DlssMode::eSuperResolution)
  {
    bytes += getGBufferMemBytes(m_allocator, m_frameBuffer.dlssUpscaler.getGBuffer(), DlssUpscaler::eDlssCount);
  }
#endif

  m_frameBufferMemBytes = bytes;
}

bool Resources::isBufferSizeValid(VkDeviceSize size) const
{
  return size <= m_physicalDeviceInfo.properties13.maxBufferSize && size <= m_physicalDeviceInfo.properties11.maxMemoryAllocationSize;
}

void QueueState::init(VkDevice device, VkQueue queue, uint32_t familyIndex, uint64_t initialValue)
{
  assert(m_device == nullptr);

  m_device      = device;
  m_queue       = queue;
  m_familyIndex = familyIndex;

  VkSemaphoreTypeCreateInfo timelineSemaphoreCreateInfo{.sType         = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
                                                        .pNext         = nullptr,
                                                        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
                                                        .initialValue  = initialValue};
  VkSemaphoreCreateInfo     semaphoreCreateInfo{
          .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &timelineSemaphoreCreateInfo, .flags = 0};

  vkCreateSemaphore(device, &semaphoreCreateInfo, nullptr, &m_timelineSemaphore);

  m_device        = device;
  m_timelineValue = initialValue + 1;
}

void QueueState::deinit()
{
  if(!m_device)
    return;
  vkDestroySemaphore(m_device, m_timelineSemaphore, nullptr);
}

VkSemaphoreSubmitInfo QueueState::getWaitSubmit(VkPipelineStageFlags2 stageMask, uint32_t deviceIndex /*= 0*/) const
{
  VkSemaphoreSubmitInfo signalSubmitInfo{.sType       = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                                         .pNext       = nullptr,
                                         .semaphore   = m_timelineSemaphore,
                                         .value       = m_timelineValue,
                                         .stageMask   = stageMask,
                                         .deviceIndex = deviceIndex};

  return signalSubmitInfo;
}

VkSemaphoreSubmitInfo QueueState::advanceSignalSubmit(VkPipelineStageFlags2 stageMask, uint32_t deviceIndex /*= 0*/)
{
  VkSemaphoreSubmitInfo signalSubmitInfo{.sType       = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                                         .pNext       = nullptr,
                                         .semaphore   = m_timelineSemaphore,
                                         .value       = m_timelineValue++,
                                         .stageMask   = stageMask,
                                         .deviceIndex = deviceIndex};

  return signalSubmitInfo;
}

}  // namespace lodclusters
