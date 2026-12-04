/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <thread>

#include <backends/imgui_impl_vulkan.h>
#include <nvapp/application.hpp>
#include <nvutils/camera_manipulator.hpp>
#include <nvutils/parameter_parser.hpp>
#include <nvutils/parameter_sequencer.hpp>
#include <nvvk/context.hpp>
#include <nvvk/profiler_vk.hpp>
#include <nvgui/enum_registry.hpp>

#include "renderer.hpp"
#include "camera_path.hpp"
#include "frame_capture.hpp"
#include "scene_streaming_vis.hpp"

namespace lodclusters {

class LodClusters : public nvapp::IAppElement
{
public:
  enum RendererType
  {
    RENDERER_RASTER_CLUSTERS_LOD,
    RENDERER_RAYTRACE_CLUSTERS_LOD,
    RENDERER_PATHTRACE_CLUSTERS_LOD,
    RENDERER_HYBRID_CLUSTERS_LOD,
  };

  enum ClusterConfig
  {
    CLUSTER_64T_64V,
    CLUSTER_64T_128V,
    CLUSTER_64T_192V,
    CLUSTER_96T_96V,
    CLUSTER_128T_128V,
    CLUSTER_128T_256V,
    // 6 was 256 triangles, see PACKED_TRIANGLE_BITS.
    // Appended to keep the --clusterconfig values. The NV mesh shader's indices of 84 or 126 triangles and the count
    // fit 256 or 384 bytes, fewer vertices need less output space.
    CLUSTER_84T_64V = 7,
    CLUSTER_126T_64V,
    CLUSTER_126T_96V,
    CLUSTER_126T_128V,
  };

  static constexpr uint32_t NUM_CLUSTER_CONFIGS = 10;

  struct ClusterInfo
  {
    uint32_t      tris;
    uint32_t      verts;
    ClusterConfig cfg;
  };

  static const ClusterInfo s_clusterInfos[NUM_CLUSTER_CONFIGS];

  // maximum number of entries in the "Open Recent" list
  static const size_t s_recentFilesMax = 16;

  enum GuiEnums
  {
    GUI_RENDERER,
    GUI_BUILDMODE,
    GUI_SUPERSAMPLE,
    GUI_MESHLET,
    GUI_VISUALIZE,
    GUI_PARTITIONLAYOUT,
    GUI_OPTICAL,
  };

  enum ScreenshotMode
  {
    SCREENSHOT_OFF,
    SCREENSHOT_WINDOW,
    SCREENSHOT_VIEWPORT
  };

  struct Tweak
  {
    ClusterConfig clusterConfig = CLUSTER_128T_128V;

    RendererType renderer    = RENDERER_RAYTRACE_CLUSTERS_LOD;
    int          supersample = 2;
    bool         hbaoQuarter = true;

    bool facetShading = true;
    bool useStreaming = true;

    bool     autoResetTimers      = false;
    uint32_t autoResetTimersDelay = 8;  // frames skipped after a config/sequence change (sample-side, unclamped)
    bool     autoSharing          = true;

    bool  hbaoActive = true;
    float hbaoRadius = 0.05f;
    // grey and palette visualizations: exposure boost in stops, sky lighting scale
    float debugExposure    = 0.6f;
    float debugSkyScale    = 0.35f;
    float rasterSkyScale   = 0.6f;
    float debugRoughness   = 0.5f;
    float debugSpecular    = 1.0f;
    float debugPaletteGain = 1.5f;
    float debugContrast    = 1.2f;
    float debugSaturation  = 1.15f;
    float aoRadius         = 0.1f;
    float fogDistance      = 0.0f;
    // HDRI environment instead of the physical sky, once one is loaded
    bool  useEnvHdri          = true;
    float envHdriIntensity    = 1.0f;
    float envHdriRotationDeg  = 0.0f;
    float envHdriElevationDeg = 0.0f;

    float mirrorBoxScale  = 0.2f;
    float clickSpeedScale = 0.33f;

    // user part of the texture LOD bias, the DLSS render/target ratio is added on top
    float texLodBias = 0.0f;

    // rasterization-only solo filters; -1 disables (default)
    int32_t filterInstanceID = -1;
    int32_t filterClusterID  = -1;
  };


  struct ViewPoint
  {
    std::string name;
    glm::mat4   mat;
    float       sceneScale;
    float       fov;
  };

  struct TargetImage
  {
    VkImage     image;
    VkImageView view;
    VkFormat    format;
  };

  struct Info
  {
    nvutils::ProfilerManager*                   profilerManager{};
    nvutils::ParameterRegistry*                 parameterRegistry{};
    nvutils::ParameterParser*                   parameterParser{};
    std::shared_ptr<nvutils::CameraManipulator> cameraManipulator;
  };

  LodClusters(const Info& info);

  ~LodClusters() override { m_info.profilerManager->destroyTimeline(m_profilerTimeline); }

  void onAttach(nvapp::Application* app) override;
  void onDetach() override;
  void onUIMenu() override;
  void onUIRender() override;
  void onPreRender() override;
  void onRender(VkCommandBuffer cmd) override;
  void onResize(VkCommandBuffer cmd, const VkExtent2D& size) override;
  void onFileDrop(const std::filesystem::path& filename) override;
  void onLastHeadlessFrame() override;
  void onPostRender() override;

  // must be called after the ImGui context exists, adds the recent files to the .ini settings
  void registerRecentFilesHandler();

  void setSupportsClusterRaytracing(bool supported) { m_resources.m_supportsClusterRaytracing = supported; }
  void setSupportsPartitionedTlas(bool supported) { m_resources.m_supportsPartitionedTlas = supported; }
  void setSupportsBarycentrics(bool supported) { m_resources.m_supportsBarycentrics = supported; }
  void setSupportsMeshShaderNV(bool supported) { m_resources.m_supportsMeshShaderNV = supported; }
  void setSupportsSmBuiltinsNV(bool supported) { m_resources.m_supportsSmBuiltinsNV = supported; }
  void setSupportsPipelineExecutableInfo(bool supported) { m_resources.m_supportsPipelineExecutableInfo = supported; }
  // the application's third queue encodes H.264
  void setSupportsVideoEncode(bool supported) { m_supportsVideoEncode = supported; }
  bool getShowDebugUI() const { return m_showDebugUI; }
  // otherwise a window keeps rendering, and a sequence counting frames, while the scene loads
  void setSceneLoadBlocking(bool blocking) { m_sceneLoadBlocking = blocking; }
#if USE_DLSS
  // otherwise renders without DLSS until its NGX init finished
  void setDlssWaitForInit(bool wait) { m_resources.m_dlssWaitForInit = wait; }
#endif

  bool isProcessingOnly() const { return !m_sceneFilePathDropNew.empty() && m_sceneLoaderConfig.processingOnly; }
  void doProcessingOnly();

  // accumulate the readback means over the frames the profiler is averaging
  void accumulateFrameStats();

  void parameterSequenceCallback(const nvutils::ParameterSequencer::State& state);

  // builds the per-frame memory/stats report body (caller must have a valid m_renderer)
  void appendMemoryReport(std::string& message);
  // wraps appendMemoryReport with a "MemoryReport <label> = { ... }" envelope and logs it
  void logMemoryReport(const std::string& label);

private:
  // saves the window or the rendered viewport, headless always uses the viewport
  void saveScreenshot(ScreenshotMode mode, const std::string& filename, int quality = 100);

  VkExtent2D                 m_windowSize;
  Info                       m_info;
  nvutils::ProfilerTimeline* m_profilerTimeline{};
  nvvk::ProfilerGpuTimer     m_profilerGpuTimer{};
  nvapp::Application*        m_app{};

  //////////////////////////////////////////////////////////////////////////

  // key components

  Resources       m_resources;
  FrameConfig     m_frameConfig;
  double          m_lastTime = 0;
  VkDescriptorSet m_imguiTexture{};
  VkSampler       m_imguiSampler{};

  // fragmentation view of the persistent clas allocator, updated while its widget is visible
  StreamingAllocatorVis m_clasAllocatorVis;
  bool                  m_clasAllocatorVisVisible     = false;
  bool                  m_clasAllocatorVisShowGroups  = true;
  bool                  m_clasAllocatorVisHistogram   = false;
  ImVec2                m_clasAllocatorVisDisplaySize = {};

  // toggled from the "View" menu. The dockable panels are on by default, the clas
  // allocator inspector is opt-in and floats over the viewport.
  struct WindowShow
  {
    bool settings        = true;
    bool miscSettings    = true;
    bool statistics      = true;
    bool streamingMemory = true;
    bool clasAllocator   = false;
  };
  WindowShow m_showWindow;

  nvgui::EnumRegistry       m_ui;
  nvutils::PerformanceTimer m_clock;

  bool m_reloadShaders    = false;
  bool m_revealTonemapper = false;

  // auto-exposure, adapts towards the luminance the tonemap pass sampled
  float                     m_exposure = 1.0f;
  nvutils::PerformanceTimer m_exposureTimer;
#ifndef NDEBUG
  bool m_showDebugUI = true;
#else
  bool m_showDebugUI = false;
#endif
  bool           m_dlssDelayLoad          = true;
  bool           m_streamingResetRequest  = false;  // one-shot, cleared once applied
  bool           m_streamingKeepPositions = false;
  int            m_frames                 = 0;
  double         m_animTime               = 0;
  ScreenshotMode m_sequenceScreenshotMode = SCREENSHOT_OFF;
  // profiler's averaged-frame count last time the readback means were accumulated
  uint32_t       m_statsNumAveragedLast    = 0;
  ScreenshotMode m_screenshotMode          = SCREENSHOT_VIEWPORT;
  int            m_screenshotFrameInterval = 0;  // save a screenshot every n frames, 0 disables
  std::string    m_screenshotTimeStamp;          // session startup time, keeps screenshots of multiple runs apart
  uint32_t       m_memoryReportInterval = 0;     // log a memory report every N frames (0 = off)

  glm::vec2 m_headlessPicking     = {-1, -1};  // relative to the viewport, negative uses the mouse
  glm::vec2 m_headlessPickingLast = {-1, -1};
  int       m_headlessPickingWait = -1;  // rendered frames until the readback has the result, -1 idle

  // per-frame readback samples since the profiler's last reset, the newest `numAveraged` of
  // them are the window the timers average over
  std::array<Renderer::FrameStats, nvutils::ProfilerTimeline::MAX_LAST_FRAMES> m_statsSamples;

  uint32_t             m_statsSampleCount    = 0;
  Renderer::FrameStats m_statsTotal          = {};
  uint64_t             m_statsProfilerResets = 0;
  // --hybridmatchcheck frames over the edge budget since the last report
  uint32_t m_hybridMatchFailedFrames = 0;
  uint32_t m_hybridMatchWorst        = 0;

  Tweak m_tweak;
  Tweak m_tweakLast;

  uint32_t m_lastAmbientOcclusionSamples = 0;

  // only ever a scene that is ready to use: the loader thread hands its result over via
  // m_scenePending and handleChanges installs it, so the ui (which keeps drawing during a load)
  // can rely on a plain null test.
  std::unique_ptr<Scene> m_scene;
  std::unique_ptr<Scene> m_scenePending;
  std::filesystem::path  m_sceneFilePath;
  std::filesystem::path  m_sceneFilePathDefault;
  std::filesystem::path  m_sceneFilePathDropLast;
  std::filesystem::path  m_sceneFilePathDropNew;
  std::string            m_sceneCacheSuffix = ".nvsngeo";
  SceneLoaderConfig      m_sceneLoaderConfig;
  SceneLoaderConfig      m_sceneLoaderConfigLast;
  // state after the command line was parsed, restored when switching to a different scene so
  // that a scene's config file and its scene_overrides do not leak into the next scene
  SceneConfig       m_sceneConfigBaseline;
  SceneLoaderConfig m_sceneLoaderConfigBaseline;
  SceneConfig       m_sceneConfig;
  SceneConfig       m_sceneConfigLast;
  SceneConfig       m_sceneConfigEdit;
  glm::vec3         m_sceneUpVector = glm::vec3(0, 1, 0);
  SceneGridConfig   m_sceneGridConfig;
  SceneGridConfig   m_sceneGridConfigLast;
  std::atomic_bool  m_sceneLoading      = false;
  bool              m_sceneLoadBlocking = false;
  // progress signals shared with the background loader via m_sceneLoaderConfig.progressInfo
  std::atomic_uint64_t m_sceneCompletedCount = 0;  // items done in the current phase
  std::atomic_uint64_t m_sceneTotalCount     = 0;  // items total in the current phase
  std::atomic_uint32_t m_sceneProgressPhase  = 0;  // current LoadPhase
  // set by the loader thread once textures are loaded into m_renderScenePending; the main thread
  // then promotes it to m_renderScene and finishes the GPU geometry setup in handleChanges.
  std::atomic_bool m_renderSceneGeometryPending = false;
  bool             m_sceneLoadFromConfig        = false;
  std::thread      m_sceneLoadingThread;

  std::string m_cameraString;
  std::string m_cameraStringLast;
  std::string m_cameraStringCommandLine;
  float       m_cameraSpeed    = 0;
  float       m_cameraClipNear = 0;
  float       m_cameraClipFar  = 0;
  int         m_cameraGltf     = 0;

  std::filesystem::path m_envHdriFile;
  std::filesystem::path m_envHdriFileLast;
  //std::filesystem::path  m_cameraFilePath;

  // Fixed camera paths (fly-through), see camera_path.hpp.
  // Defined via `--addcamerapath` (order == index) and/or the UI, and
  // played back either in real-time (UI) or with a fixed number of frames
  // (`--runcamerapath <index> <framecount>`) for deterministic benchmarking.
  enum CameraPathPlayback
  {
    CAMERA_PATH_STOP,      // not playing
    CAMERA_PATH_REALTIME,  // advance by wall-clock time over `duration` seconds
    CAMERA_PATH_FIXED,     // advance one keyframe-step per rendered frame (deterministic)
  };

  std::vector<CameraPath> m_cameraPaths;  // path definitions, index == order added
  bool m_cameraPathsExternal = false;  // paths set via --addcamerapath/--loadcamerapaths (command line, config, or sequence); global, take precedence over per-scene files
  std::filesystem::path m_cameraPathsLoadedScene;  // scene for which the per-scene paths file was last loaded
  int                   m_cameraPathActive   = -1;
  CameraPathPlayback    m_cameraPathPlayback = CAMERA_PATH_STOP;
  bool                  m_cameraPathStarted  = false;  // real-time: first frame has zero delta
  double                m_cameraPathU        = 0.0;    // normalized playback position [0,1]
  int                   m_cameraPathFrames   = 128;    // fixed: total frames for a full traversal
  int                   m_cameraPathFrame    = 0;      // fixed: current frame
  bool                  m_cameraPathLoop     = false;  // fixed: wrap instead of holding at the end
  int                   m_cameraPathEditKey  = -1;     // UI: selected keyframe

  FrameCapture m_frameCapture;
  bool         m_supportsVideoEncode = false;

  std::unique_ptr<RenderScene> m_renderScene;
  // Built on the loader thread (textures only) and promoted to m_renderScene on the main thread once
  // loading completes. Kept separate so the UI/render path never sees a half-constructed RenderScene.
  std::unique_ptr<RenderScene> m_renderScenePending;
  bool                         m_renderSceneCanPreload = false;
  // Can be used to withdraw the permission for handleChanges to implicitly re-attempt the init every frame after an
  // attempt failed. Granted again by the next explicit attempt (config change, scene reload) or by a
  // shader reload.
  bool m_renderSceneInitAllowed = true;

  StreamingConfig m_streamingConfig;
  StreamingConfig m_streamingConfigLast;

  SceneTexturesConfig m_texturesConfig;
  SceneTexturesConfig m_texturesConfigLast;

  // Memory budgets as provided on the command line or via config file.
  // > 0 is an absolute MiB value, < 0 a percentage of the device local
  // heap (-25 == 25 %), 0 keeps the built-in default.
  struct MemoryBudgetArgs
  {
    int32_t maxTransferMegaBytes    = 0;
    int32_t maxGeometryMegaBytes    = 0;
    int32_t maxClasMegaBytes        = 0;
    int32_t startClasMegaBytes      = 0;
    int32_t clasGrowMegaBytes       = 0;
    int32_t maxBlasCachingMegaBytes = 0;
    // textures differ: 0 is a valid value that disables the limit
    int32_t maxTextureMegaBytes = 4096;
  };
  MemoryBudgetArgs m_memoryBudgetArgs;
  MemoryBudgetArgs m_memoryBudgetArgsLast;

  std::unique_ptr<Renderer> m_renderer;
  uint64_t                  m_rendererFboChangeID{};
  RendererConfig            m_rendererConfig;
  RendererConfig            m_rendererConfigLast;

  std::vector<uint32_t> m_streamClasHistory;
  std::vector<uint32_t> m_streamGeometryHistory;
  uint32_t              m_streamHistoryMax    = 0;
  int32_t               m_streamHistoryOffset = 0;

  uint32_t m_equalFrames = 0;

  // most recently loaded scene/config files, persisted through the imgui .ini
  std::vector<std::filesystem::path> m_recentFiles;

  // use by-value copies for flexibility
  void initScene(std::filesystem::path filePath, std::string cacheSuffix, bool configChange);

  void setSceneCamera(const std::filesystem::path& filePath, Scene& scene);
  void saveCacheFile();
  void applyMemoryBudgetArgs();
  void clampStreamingConfig(const Scene& scene);

  // runs "scene_overrides/<stem of filePath>.cfg" if it exists, must happen before the scene is loaded
  void applySceneOverrides(const std::filesystem::path& filePath);

  void addToRecentFiles(const std::filesystem::path& filePath);
  void removeFromRecentFiles(const std::filesystem::path& filePath);

  void deinitScene();
  void postInitNewScene(Scene& scene);

  void initRenderScene();
  void initRenderSceneGeometry();
  void deinitRenderScene();

  void initRenderer(RendererType rtype);
  void deinitRenderer();
  // path tracing and hybrid are the ray tracing renderer with path tracing
  bool usesRayTracing() const { return m_tweak.renderer != RENDERER_RASTER_CLUSTERS_LOD; }
  bool usesPathTracing() const
  {
    return m_tweak.renderer == RENDERER_PATHTRACE_CLUSTERS_LOD || m_tweak.renderer == RENDERER_HYBRID_CLUSTERS_LOD;
  }
  bool usesBlasDedup() const
  {
    return m_tweak.renderer == RENDERER_HYBRID_CLUSTERS_LOD ? m_rendererConfig.useHybridBlasDedup : m_rendererConfig.useBlasDedup;
  }
  void resolvePathtraceRenderer();
  // set when --pathtrace was parsed, see resolvePathtraceRenderer
  bool m_pathtraceParsed = false;

  void updateImguiImage();

  ClusterConfig findSceneClusterConfig(const SceneConfig& sceneConfig);
  void          setFromClusterConfig(SceneConfig& sceneConfig, ClusterConfig& clusterConfig);
  void          updatedSceneGrid(const Scene& scene);

  void handleChanges();
  void updateDerivedStreamingConfig();
  void applyCameraString();

  // Camera path (see camera_path.hpp)
  void registerCameraPathParameters();   // `--addcamerapath`, `--loadcamerapaths`, `--runcamerapath`
  void updateCameraPath(double time);    // drive the manipulator during playback (called from onRender)
  bool applyCameraPathSample(double u);  // sample active path at `u` and set the camera; false if unavailable
  void cameraPathUI();
  // Per-scene camera paths file, stored next to the model file and named after
  // it (e.g. "<modeldir>/<scene>.camerapaths.txt")
  std::filesystem::path sceneCameraPathsFile(const std::filesystem::path& scenePath) const;

  float decodePickingDepth(const shaderio::Readback& readback);
  bool  isPickingValid(const shaderio::Readback& readback);
  void  updateExposure(const shaderio::Readback& readback);
  // unlit and not tonemapped
  bool isRawVisualize() const
  {
    return m_frameConfig.visualize == VISUALIZE_VIS_BUFFER || m_frameConfig.visualize == VISUALIZE_DEPTH_ONLY;
  }

  void viewportUI(ImVec2 corner, ImVec2 imageSize);

  // world space position under the mouse, false without a hit
  bool getHitPosition(const shaderio::Readback& readback, glm::dvec3& hitPos);
  // "Hit Info" panel text, Ctrl+H copies it
  std::string getHitInfoText(const shaderio::Readback& readback, bool pickingValid, const glm::dvec3& hitPos);

  // the individual panels of `onUIRender`, each is a no-op when its window is hidden
  void uiSettings();
  // collapsing sections within the "Settings" panel
  void uiSettingsSceneModifiers();
  void uiSettingsRendering();
  void uiSettingsTraversal();
  void uiSettingsClusterGeneration();
  void uiSettingsStreaming();
  void uiStreamingMemory();
  void uiStatistics();
  void uiMiscSettings(bool pickingValid, const glm::dvec3& hitPos);
  void uiDebug();
  // floating inspector for the persistent clas allocator's memory
  void clasAllocatorUI();

  void loadingUI();

  template <typename T>
  bool sceneChanged(const T& val) const
  {
    size_t offset = size_t(&val) - size_t(&m_sceneConfig);
    assert(offset < sizeof(m_sceneConfig));
    return memcmp(&val, reinterpret_cast<const uint8_t*>(&m_sceneConfigLast) + offset, sizeof(T)) != 0;
  }

  template <typename T>
  bool tweakChanged(const T& val) const
  {
    size_t offset = size_t(&val) - size_t(&m_tweak);
    assert(offset < sizeof(m_tweak));
    return memcmp(&val, reinterpret_cast<const uint8_t*>(&m_tweakLast) + offset, sizeof(T)) != 0;
  }

  template <typename T>
  bool rendererCfgChanged(const T& val) const
  {
    size_t offset = size_t(&val) - size_t(&m_rendererConfig);
    assert(offset < sizeof(m_rendererConfig));
    return memcmp(&val, reinterpret_cast<const uint8_t*>(&m_rendererConfigLast) + offset, sizeof(T)) != 0;
  }

  template <typename T>
  bool streamingCfgChanged(const T& val) const
  {
    size_t offset = size_t(&val) - size_t(&m_streamingConfig);
    assert(offset < sizeof(m_rendererConfig));
    return memcmp(&val, reinterpret_cast<const uint8_t*>(&m_streamingConfigLast) + offset, sizeof(T)) != 0;
  }
};
}  // namespace lodclusters
