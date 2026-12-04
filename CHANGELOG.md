# Changelog for vk_lod_clusters
* 2026-11-28:

  * `--framecapturedepth 1` writes the depth the HiZ is built from, as raw 32 bit floats, instead of the color of each captured frame. See [docs/camera_paths.md](docs/camera_paths.md#recording-a-video).
  * `--renderstats 1` logs the clusters and triangles of the compute rasterizer without `--primitiveculling`.

* 2026-11-27:

  * `--cachesuffix` applies when the cache file is saved, it was only used for loading.
  * Fixed a GPU hang of the compute rasterizer after a camera cut: with one pass culling a cluster could be judged for `--swraster` by last frame's view and reach the compute rasterizer behind the new eye. The compute rasterizer also no longer takes clusters whose triangles near the camera exceed the threshold.

* 2026-11-22:

  * The mesh shaders of the raster and hybrid renderers output one value per triangle, the cluster's index in the draw list and the triangle, instead of the cluster and instance ids and `gl_PrimitiveID`. Less mesh shader output space, the hardware raster of both is 11% faster on junkworld.
  * `--clusterconfig 6`, clusters of 256 triangles and vertices, is removed: clusters that large suit neither mesh shaders nor ray tracing clusters. Scenes and caches with more than 128 triangles per cluster fail to load.
  * `--clusterconfig` 7 to 10 build clusters of 84 triangles and 64 vertices, or 126 triangles and 64, 96 or 128 vertices. 84 or 126 triangles and their count fit the NV mesh shader's index output in 256 or 384 bytes, fewer vertices need less output space: against 126 triangles and 128 vertices the hardware raster is 38% (84/64), 33% (126/64) and 19% (126/96) faster on junkworld, with 85%, 94% and 18% more clusters.

* 2026-11-12:

  * _"Hybrid blas dedup"_ (`--hybridblasdedup`, on by default) turns on BLAS deduplication for the hybrid renderer, whose visible instances cannot share or merge BLAS. `--blasdedup` no longer applies to it.
  * The rasterizer draws the sky after the geometry, only uncovered pixels evaluate it. 0.2-0.5 ms faster on Caldera, junkworld and Zorah.
  * The rasterizer culls instances outside the frustum by a bounding sphere before loading them. 0.08-0.25 ms faster traversal preparation on scenes with millions of instances.
  * New frame capture (`--framecapture 1`, UI: _Misc Settings → Frame Capture_) writes every rendered frame, of the viewport or the whole window, to numbered png or jpg files, or pipes them into ffmpeg for a video, or encodes H.264 with Vulkan Video, e.g. of a camera path. See [docs/camera_paths.md](docs/camera_paths.md#recording-a-video).
  * The rasterizer's `--swraster` merges the compute rasterized pixels before the hardware raster, as the hybrid renderer does, instead of resolving all pixels after it. 0.13-0.15 ms faster draw on Caldera, junkworld and Zorah.
  * The compute rasterizer steps its barycentrics from pixel to pixel instead of evaluating three edge functions, as in [CuRast](https://github.com/m-schuetz/CuRast). Its pass is 3-10% faster on Zorah and junkworld.
  * The compute rasterizer runs two clusters per workgroup instead of four, its pass is 4-8% faster on Zorah and junkworld at 3840x2160.
  * _"Allow SW-Raster"_ (`--swraster`) is on by default. The hybrid renderer's draw is 12-31% faster (0.06-0.35 ms) on junkworld and Zorah at 3840x2160 output.

* 2026-11-11:

  **WARNING** Old cache files are not compatible anymore (`geoVersion` 16). Cluster group overlap information added for hit-based streaming propagation.

  **WARNING** The ray and path tracing profiler timer "Render" is now "Trace", scripts that parse the timers have to follow.

  **WARNING** `--pathtrace` deprecated use `--renderer 2`

  * New hit-based streaming for ray tracing (`--hitstreaming 1`, off by default): what rays hit decides which cluster groups are loaded and unloaded and, with `--hitstreaminglod`, the level of detail. See [docs/hitbased_streaming.md](docs/hitbased_streaming.md). Thanks Jan Schmid and Christian Rouet for help.
  * _"Optical Effect"_ (`--opticalmode`) replaces the reflective box checkbox in ray and path tracing: 1 mirror box (`M`), 2 mirror sphere, 3 magnifier lens (`L`, `--lenszoom`).
  * `--streamingagethreshold` sets the unload frame delay, `--memoryreportframes` logs a memory report every N frames.
  * `--autosavecache` is removed, a processed scene always stores its cache file. Large scenes already wrote it during processing.
  * New hybrid renderer (`--renderer 3`): primary visibility is rasterized into a visibility buffer and path tracing continues from there. `--renderer 2` is the path tracer, `--pathtrace` remains for older command lines. `--swraster` applies to its raster passes as well. See [docs/raster_hybrid.md](docs/raster_hybrid.md).
  * New `--rayquery` (UI: "Ray query") generates the ray traced and path traced image in a compute shader with ray queries instead of the ray tracing pipeline. Same images. With DLSS-RR, path traced frames are 0.5-1.1 ms faster on Caldera, junkworld and Zorah, ray traced ones within ±0.03 ms.
  * New **BLAS deduplication** ("Blas Dedup" checkbox, `--blasdedup`, default off) skips building a BLAS when another BLAS in the same frame references the same set of CLAS, which happens a lot for instanced props that top or bottom out in the LoD DAG. It is orthogonal to the BLAS sharing family and can be combined with it. On 256 copies of one geometry with sharing disabled it takes 256 BLAS builds down to 17. New [blas_dedup_scan.comp.glsl](shaders/blas_dedup_scan.comp.glsl), described in a [separate document](docs/blas_dedup.md). The "blas reuse" visualization shows deduplicated instances in pink. The algorithm originates from Evan Hart.
  * `--forcedinvisculling` (UI: "Force Invisible Culling") is removed. _"Culled group lod"_ (`--culledgrouplod`) applies the culled error scale to occluded parts of visible instances in ray tracing.
  * _"Cached levels"_ (`--cachinglevels`, default 1) keeps a chain of cached BLAS lod levels per geometry, refined by one level per frame.
  * The compute rasterizer (`--swraster`) runs four clusters per workgroup, on junkworld its pass is up to 20% faster at the default threshold.
  * Bugfix: `--swraster` judged a cluster at the viewport border by its visible part and could rasterize large triangles in compute. Non-uniform instance scaling is taken into account as well.

* 2026-11-10:

  * New instance partitions (`--partitions 1`, off by default) and, built on them, the partitioned TLAS (`--ptlas 1`, `VK_NV_partitioned_acceleration_structure`), which only rewrites the instances whose BLAS changed. The partition early-out skips the per-instance work of unchanged partitions with either TLAS. See [docs/partitions_and_ptlas.md](docs/partitions_and_ptlas.md).
  * `--blascaching` is on by default.
  * `--cachingpushlevels` and `--cachingstickylevels` let an instance give up or keep extra lod levels to stay on the cached BLAS. `--cachingenabledlevels` is limited to 16.
  * `--camerapathloop 1` makes `--runcamerapath` wrap, `<framecount>` is then one lap.

* 2026-11-09:

  * Bugfix: with BLAS caching and sharing both active, reaching the cached lod level discarded a sharing instance elected at a finer level. That instance still built its BLAS, but the instances between the two levels traversed for their own (or the merged) BLAS instead of sharing it. Most visible with `--cachingenabledlevels` below `--sharingenabledlevels`. Thanks to Calvin Hsu.

* 2026-11-04:

  * `--cullminpixelsize` (UI: Traversal > Other settings) replaces the `CULL_MIN_PIXEL_SIZE` define. Boxes smaller than this in render pixels are culled; the default 1 is lossless, 2 drops small objects but can render much less in scenes with many distant instances.

* 2026-11-03:

  * Bugfix: with a small `--rendertraversalbits` the persistent traversal kernel could size the group pass launch before all groups were written, so groups were skipped although the tasks fit. Rasterization rendered nothing at 11 bits on the bunny grid.

* 2026-11-02:

  * Bugfix: hiz culling clamped lookups two texels short of the screen edge and rounded odd render sizes down, so occluded tests at the right/top edge could wrongly pass or fail. Odd sizes are handled now. The MSAA first pass also skipped the last row and column.

* 2026-10-26:

  * HBAO runs at quarter resolution by default (`--hbaoquarter 0` for full), upsampled depth-aware.
  * HBAO normals are rebuilt per pixel from the plane-consistent neighbours, which removes the dark dashes along creases.

* 2026-10-21:

  * `--gridunique` is now a fraction (0..1) of grid copies with unique geometries, `0` and `1` behave as before.
  * The "blas" visualization colors by geometry when BLAS sharing is off, so copies of one geometry share a color.
  * The cluster rasterization mesh shader is split per extension: [render_raster_clusters.mesh.glsl](shaders/render_raster_clusters.mesh.glsl) for `EXT_mesh_shader` and [render_raster_clusters_nv.mesh.glsl](shaders/render_raster_clusters_nv.mesh.glsl) for `NV_mesh_shader`, which is the only one with primitive culling.
  * Bugfix: the EXT mesh shader did not compile with alpha testing (`--extmeshshader 1` on a scene with alpha masked materials). `tests/seq_materials.txt` covers it now.
  * Bugfix: the mesh shader's two sided winding test read other threads' vertex positions without a barrier.

* 2026-10-19:

  * Fixed `--supersample` resolutions keep their aspect ratio in the viewport (letterboxed) and viewport screenshots are saved at that resolution.
  * Viewport screenshot keys: `F12` saves jpg, `Shift+F12` png. `F11` is no longer used. They save the displayed image, e.g. the window-sized resolve of `--supersample 2`.
  * Bugfix: hit info crashed when hovering copies of the default scene's bunny grid, or any grid with unique geometries.

* 2026-10-14:

  * New `--streamingreset` resets the streaming state, e.g. per parameter sequence.
  * New `--headlesspicking x y` picks at a position relative to the viewport instead of the mouse and logs the hit info. Ctrl+H copies the hit info to the clipboard.
  * Bugfix: with a fixed `--supersample` resolution such as 2160 and DLSS, the lod pixel error depended on the window size. It is now measured in pixels of that resolution.
  * Bugfix: mouse-over picking at fixed `--supersample` resolutions without DLSS.

* 2026-10-13:

  * **`--pathtracebounces` now counts indirect bounces, one less than before.** 0 is direct lighting only. Subtract 1 in existing configs and sequences. The default is now 1 bounce plus the ambient last bounce below, which comes close to the old default of 3.
  * New `--pathtraceambient` ("AO settings > Ambient last bounce", on by default) lights the path tracer's last hit like ray tracing: sun shadow ray plus the baked sky, occluded by sky visibility and reflection rays. `--pathtraceambientfill` keeps a fraction of it in occluded directions.
  * Bugfix: the path tracer lost part of the sky lighting at the last hit of each path.
  * New `--cameragltf` picks which of the scene's glTF cameras to start with.
  * New `--windowsize`, also sets the viewport of headless runs.
  * New `--hdrifile` (or drop a `.hdr` file) lights all renderers with an HDRI instead of the physical sky, `--hdri 0` switches back to the sky, `--hdriintensity`, `--hdrirotation` and `--hdrielevation` adjust it ("Lighting" UI). Ray tracing and rasterization get its sun only through the baked ambient, without shadows.

* 2026-10-12:

  * DLSS falls back to native rendering on a failed evaluation or an unsupported quality mode, `--dlssquality` no longer lists ultra quality.
  * Bugfix: ray tracing with DLSS crashed in unsupported quality modes such as `--dlssquality 4`.
  * Bugfix: DLSS-RR was always created for max performance and without the reversed-Z depth flag, and ray tracing wrote misses at the near plane.

* 2026-10-9:

  * DLSS loads on a worker thread, overlapping scene loading, and only once it is requested. With a window the sample renders without DLSS until it is ready, the ui option is greyed out meanwhile (`--dlssdelayload 0` waits instead, as headless runs and sequence files always do). Afterwards the other DLSS mode loads in the background too.
  * DLSS SDK 310.9.1, its default ray reconstruction model is RR2 (preset F).

* 2026-10-6:

  * New `--cameraclipnear` and `--cameraclipfar` override the default camera clip planes, as fraction of the scene diagonal or absolute when negative, like `--aoradius`.
  * Bugfix: scenes with glTF cameras used the camera's default clip planes instead of the ones derived from the scene size.
  * New `--fogdistance` ("Lighting" UI) hazes the "shaded" visualization towards the sky in all renderers, scaled by the sky's haze. Off by default.
  * Fixes from [Arseny Kapoulkine](https://github.com/zeux), thanks!
    * Bugfix: the shortest/longest edge of a cluster was computed from the wrong triangles when an earlier cluster of the group had per-triangle materials, which could crash.
    * Bugfix: vertex deduplication left attributes of some unique vertices uncopied, and compared vertices with attribute offsets that did not match the actual layout.

* 2026-10-5:

  * All renderers write linear HDR color, tonemapped by a shared pass after DLSS that also composites HBAO. `--pathtracetonemap`, `--pathtraceautoexposure` and `--pathtraceexposure` are now `--tonemap`, `--autoexposure` and `--exposure`.
  * Rasterization and ray tracing light with the physical sky like the path tracer, from a prefiltered cube map baked whenever the sky changes. `--rasterskyscale` (default 0.6) dims raster's sky lighting to make up for the missing sun shadows.
  * Grey and the palette visualizations are physically lit in all renderers, tuned for readable shapes in "Misc Settings > Debug Colorization". The visibility buffer stays raw.
  * `--lightmixer` defaults to 0.85.
  * Bugfix: the path tracer's diffuse BRDF lacked the `1/pi`, and its sky sampling ignored y-up scenes.
  * Bugfix: changing `--supersample` kept a stale render scale, and with DLSS dropped the DLSS render size when the target size stayed the same.

* 2026-9-30:

  * Improved matrix storage for aligned 128-bit loads.
  * New `--traversalvulkanmemorymodel` and `--traversalatomics` to experiment with the persistent traversal kernel's memory ordering.

* 2026-9-22:

  * Material texture LOD gets a bias (`--texlodbias`, "Misc Settings > Advanced"), and when DLSS renders below display resolution `log2(render / display)` is added on top. Ray cones and hardware derivatives are taken at render resolution, so without it DLSS upscales textures that were already sampled too blurry. Same bias [RTX Path Tracing](https://github.com/NVIDIA-RTX/RTXPT) applies, it covers super resolution and ray reconstruction alike.

* 2026-9-20:

  **WARNING** Old cache files are not compatible anymore (`geoVersion` 15). Geometries store a k-DOP next to their bounding box now.

  * Per-instance bounding boxes come from a per-geometry 26-DOP ([scene_kdop.hpp](src/scene_kdop.hpp)) instead of transforming the geometry's bounding box, which gets looser the more an instance is rotated. Roughly a third of the volume for rotated instances, unchanged for axis aligned ones. Host only, `Scene::getInstanceWorldBBox` builds the box.

* 2026-9-16:

  * New `tests` directory with headless render permutation tests: 154 parameter sequences covering the visualization modes, the BLAS sharing/merging/caching and culling/two pass culling/discrete lod matrices, the traversal kernels, streaming against preloaded, mesh and material states, the 16 bit compute launch grid and the user defined limits being exceeded. `tests/run_tests.ps1` / `tests/run_tests.sh` run the lot in about two minutes with the validation layers on. See [tests/README.md](tests/README.md).
  * New `tests/materialtest.gltf` fixture (generated by `tests/make_materialtest.py`): boxes covering the vertex attribute sets, alpha masking and blending, two sided, several materials on one mesh and a primitive without a material. The bundled bunny is position + normal and one opaque material, which leaves those shader permutations unreachable.
  * New `--simplifydilatetwosided` (default on) turns `--simplifydilateall` on for the geometries that use a two-sided material. Foliage is usually two sided and loses a lot of its area to simplification, while enabling dilation globally would apply it to everything. Available per mesh in the simplify overrides and in the "Cluster Generation" UI as well.
  * Ray traced shadows scale their ray start offset with the distance to the camera (`--shadowraydistancebias`, default 1, 0 restores a constant offset), the base offset is `--shadowraymint` (default 0.001 world units). The lod error is a screen-space value, so the geometry a shadow ray can re-hit drifts from the shaded surface proportionally to that distance, which showed up as shadow acne far from the camera. Thanks to [Arseny Kapoulkine](https://github.com/zeux), the distance scaling is his. Both are in the "Rendering" UI and apply to the path tracer as well.
  * New `--force16bitdispatch` takes the `USE_16BIT_DISPATCH` launch grid path on devices whose `maxComputeWorkGroupCount` does not require it.
  * New `--instancebboxes` and `--clusterbboxes` expose the bounding box overlays that were UI only.
  * Memory budget options (`--maxclasmegabytes` and friends) are now resolved in `handleChanges`, so they also apply when set after the scene was loaded. Previously they were parsed and silently ignored.
  * `--maxresidentgroups` below the scene's geometry count is clamped whenever it changes, not only at scene load: every geometry needs a resident slot for its lowest detail group.
  * The streaming CLAS build defers a group that would not fit the build scratch, rather than only asserting it fits.
  * The CLAS setup logs the worst-case CLAS size per cluster and per frame next to the budget, which is what a `--maxclasmegabytes` value has to be judged against.
  * Bugfix: "BLAS Caching" with `--clasallocator 0` lost the device, the move based compaction relocates CLAS that a cached BLAS still points at. It now requires the persistent CLAS allocator, see [docs/blas_caching.md](docs/blas_caching.md). Such requirements are applied to the renderer's config copy now, so they no longer overwrite the requested setting.
  * The memory budget UI fields no longer clamp `--maxgeomegabytes` to 128 MiB, `--maxclasmegabytes` to 256 MiB, `--startclasmegabytes` to 128 MiB and `--clasgrowmegabytes` to 128 MiB. `nvgui`'s clamped inputs write their range back every frame, so a smaller value given on the command line was silently raised again on the first UI pass, which made the low budget runs in `tests/seq_limits.txt` test the default budget instead. CLAS budgets below the 128 MiB sparse chunk size now also get a plain, fully allocated buffer instead of tripping asserts.
  * Bugfix: [render_raster_clusters_sw.comp.glsl](shaders/render_raster_clusters_sw.comp.glsl) did not compile under `USE_16BIT_DISPATCH`, its cluster load was left half-edited.
  * Bugfix: [render_raytrace.rgen.glsl](shaders/render_raytrace.rgen.glsl) read `rayHit.color` in the DLSS albedo write when shading was off, which the depth only payload does not have.
  * Bugfix: `SceneStreaming`'s shader buffer was missing `VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR`, although the move based CLAS compaction uses it as the indirect `srcInfosCount` of the cluster build.
  * Bugfix: the cluster rasterization mesh shader dropped its per-primitive outputs and `gl_PrimitiveID` for the depth only pass while the fragment shader still declared them, and the alpha tested pipeline always has a fragment stage. The stage interfaces did not match (`VUID-RuntimeSpirv-OpEntryPoint-08743`); both sides now key off the new `NEEDS_PRIMITIVE_IDS`.
  * Bugfix: the "Streaming memory" panel read the streaming stats whenever a render scene existed, while the histogram it sits behind is sized from the requested streaming state. Switching streaming back on crashed on the frame in between, where the scene is still the preloaded one whose streaming was never initialized.
  * Bugfix: the lod build passed `attributesWithWeights` as `vertex_attributes_stride`, which is only correct when every attribute takes part in the error metric. With any attribute weight at 0 the simplifier read the attributes at the wrong stride. The weight array was also one short of the worst case layout (normal + texcoord 0 + texcoord 1 + tangent + material = 12 floats).

* 2026-9-15:

  * New "Discrete LoD" option for rasterization (`--discretelod`, off by default, tuned with `--discreteenabledlevels` and `--discretelodrange`): an instance that gets away with a single, fully resident, discrete lod level seeds the traversal at that level's node instead of the root, so the node culling is kept but the lod metric and the generating group lookup are skipped. It is the rasterization counterpart to ray tracing's BLAS caching and mostly interesting for a hybrid renderer, see the new [Discrete LoD documentation](docs/raster_discrete_lod.md).
  * Bugfix: [build_setup.comp.glsl](shaders/build_setup.comp.glsl) wrote the SW raster indirect dispatch to a non-existent `indirectDrawClustersSW` when `USE_16BIT_DISPATCH` was set, so the shader did not compile at all on devices that use the 16-bit launch grid.
  * Bugfix: in the same shader the `USE_EXT_MESH_SHADER` path wrote the alpha cluster and alpha bounding box draw arguments over the opaque ones, leaving `indirectDrawClustersAlphaEXT` and `indirectDrawClusterBoxesAlphaEXT` unwritten. Alpha masked geometry was drawn with the opaque count and its own indirect draw never received a grid.
  * New "TwoPass Reject Lists" (`--twopassrejectlists`, default on): the first cull pass records what it rejected, the second continues from those lists instead of traversing the scene again. Saves 9-12 % frame time on multi-million instance scenes, little where instance counts are low. See [Rasterization Two-Pass Culling](docs/raster_twopass_culling.md).
  * The profiler splits the two cull passes ("Traversal Run 0" / "1" and so on), the sequence report lists the reject list sizes.

* 2026-9-14:

  **WARNING** Old cache files are not compatible anymore (`geoVersion` 14). `GeometryLodInput` now has a reserved section, so further lod inputs won't need another bump.

  * Compressed groups now run their triangle indices through `meshopt_encodeMeshlet` / `meshopt_decodeMeshlet` per cluster, which shrinks index data about 3x (bunny 417 KB -> 131 KB). Decoding is cheap enough for the streaming path. Thanks to [Arseny Kapoulkine](https://github.com/zeux) for the suggestion. The codec may cyclically rotate a triangle's corners, keeping geometry and winding but changing the provoking vertex, so ray tracing resolves a few silhouette pixels differently.
  * Per-triangle material bytes in compressed groups get a per-cluster palette, since a cluster usually mixes only two or three distinct values even when its geometry has many material slots. Thanks to [Arseny Kapoulkine](https://github.com/zeux) for the suggestion to look into it.
  * Bugfix: for compressed groups the CLAS build took per-triangle alpha/two-sided flags from `GroupView::getClusterIndices`, which points at vertex data there. Clusters with mixed such materials got wrong geometry flags; `Scene::getGroupTriangleMaterials` now provides them.
  * New `--simplifyoverrides <file.json>` overrides the simplification settings per mesh, matched by a name regular expression. See `README.md`. Meshes that simplify differently no longer deduplicate into one geometry.
  * Updated [meshopt_clusterlod.h](src/meshopt_clusterlod.h) to `meshoptimizer` [clusterlod.h](https://github.com/zeux/meshoptimizer/blob/9443e0cbd49eb82d7672714faa476e158af11366/demo/clusterlod.h). Upstream now stores cluster indices in a flat arena and guards against empty simplification results, so the only local change left is the artificial single-cluster terminal group, which keeps diffing against upstream easy.
  * New options due to updated [meshoptimizer](https://github.com/zeux/meshoptimizer): `--simplifyerrorclamped` (default on, clamps the attribute error to the position error scale), `--simplifypreservefolds`, `--simplifydilateall` (for [foliage](https://github.com/zeux/meshoptimizer/pull/1093)) and `--optimizeclusterslevel` (triangle order within a cluster, higher trades processing time for compression ratio). Also in the "Cluster Generation" UI.
  * Removed the "inner parallelism" mode of mesh processing (`--processingmode` is gone). Multi-threading a single geometry's lod build made the result non-deterministic and rarely paid off, threads are now always spent over geometries.
  * New `scene_overrides` directory next to `shaders`: loading a scene also runs `scene_overrides/<scene name>.cfg` if present, after the scene's own config and before loading. Lets settings for a model live with the sample rather than the model.
  * Local `AsyncUploader` replaced by `nvpro_core2`'s `nvvk::AsyncUploader`, which it was the prototype for.

* 2026-9-10:

  * The "BLAS Caching" option no longer requires "BLAS Sharing" activated, `--blascaching` and `--blassharing` are now independent so each technique can be enabled and measured on its own ("BLAS Merging" stays an extension of sharing). Both are driven by the per-instance lod range classification, which is expressed as the new `USE_BLAS_REUSE` / `useBlasReuse()`; `traversal_init_blas_sharing.comp.glsl` was renamed to [`traversal_init_blas_reuse.comp.glsl`](shaders/traversal_init_blas_reuse.comp.glsl) accordingly.
  * Bugfix: There was a major regression in `SceneStreaming::handleBlasCaching`, it re-declared `cachedClustersCount` inside its lod level loop, as a result Blas caching was ineffective for several versions.
  * Bugfix: Detection of low detail BLAS within `traversal_init.comp.glsl` for geometries that only have one level.
  * Lowering "Cached tail levels" in UI now also affects geometries that already have a cached BLAS. `SceneStreaming::appendBlasCacheRevalidation` sweeps them back through the regular caching logic over a few frames, so they are rebuilt coarser or invalidated without a streaming reset. This exists for UI behavior only, the caching algorithm itself does not need it.
  * The "blas cached" visualization became "blas reuse" (`--visualize 9`) and now colors each instance by where its BLAS comes from, greener the more it is reused: green for the pre-built low detail or the geometry's cached BLAS, yellow for another instance's shared BLAS, orange for the geometry's merged BLAS, and red for a BLAS that was built for that instance alone in this frame.
  * Bugfix: potential crash due to hbao not initialized properly due to stale raster vs ray-tracing state. Regression from recent attempt to reduce memory consumption for raster/raytracing independently.

* 2026-8-31:

  * New "CLAS Allocator Memory" inspector ("View" menu), a floating fragmentation view of the persistent CLAS allocator. Two compute passes render into an offscreen texture ([stream_allocator_vis.comp.glsl](shaders/stream_allocator_vis.comp.glsl), [scene_streaming_vis.hpp](src/scene_streaming_vis.hpp)): the allocator's `usedBits` become an occupancy heat map, then each resident group's allocation is painted on top, colored by resident group ID with its wasted tail (the padding to the allocation granularity) in red. One row covers a whole number of allocator sectors, so allocations never straddle rows. Only updated while the window is visible.
  * The inspector also plots a histogram of the sizes the resident groups occupy in the allocator, filled by a third compute pass and read back to the host. The pass and its readback only run while that section of the widget is expanded. Its size axis grows to the largest allocation seen and never shrinks, so it does not rescale as groups stream in and out.
  * The "View" menu now toggles the "Settings", "Misc Settings", "Statistics", "Streaming memory" and "Debug" windows, which previously could be closed but not reopened.
  * `LodClusters::onUIRender` was split into one function per panel (`uiSettings`, `uiStreamingMemory`, `uiStatistics`, `uiMiscSettings`, `uiDebug`), each a no-op while its window is hidden, and the "Settings" panel further into one per collapsing section (`uiSettingsSceneModifiers`, `uiSettingsRendering`, `uiSettingsTraversal`, `uiSettingsClusterGeneration`, `uiSettingsStreaming`).

* 2026-8-28:

  **WARNING** Old cache files are not compatible anymore. First time loading such scenes will trigger processing and overwrite / delete them.

  **WARNING** We changed the LoD pixel error computation. A value of `1.0` in previous versions would be `0.5` now. This is closer to what other engines are doing (error diameter vs radius).

  * **NEW Asset:** We have released the textured version of the Zorah scene. Look for details in the `README.md`. Thanks to [Calvin Hsu](https://github.com/calhsu-nvidia) for a lot of work on this, try it with the new [RTXMG](https://github.com/NVIDIA-RTX/RTXMG) release.
  * New `--processingmemorygigabytes <GiB>` throttles how many geometries are processed in parallel by their estimated memory, rather than by thread count, so the large ones no longer all end up in-flight at once. `0` (default) is 60 % of installed memory, negative is a percentage of it (`-50` == 50 %), clamped to what is available. On the textured Zorah scene a 16 GiB budget lowered peak memory from 71 GB to 20 GB, costing ~10 % processing time.
  * All megabyte budgets (`--maxgeomegabytes`, `--maxclasmegabytes`, `--startclasmegabytes`, `--clasgrowmegabytes`, `--maxblascachingmegabytes`, `--maxtransfermegabytes`, `--maxtexturemegabytes`) also accept a **negative** value, which is interpreted as a percentage of the device local heap. For example `--maxgeomegabytes -10 --maxclasmegabytes -10` reserves 10 % of VRAM each, independent of the GPU in use. Bugfix: `--maxgeomegabytes` and `--maxclasmegabytes` from the command line were previously overwritten by the heap-size heuristic at startup.
  * The path tracer now uses `nvpro_core2`'s tonemapper: `shaderio::TonemapperData` settings edited with `nvgui::tonemapperWidget` ("Misc Settings > Tonemapper"), and `applyTonemap()` applied inline at the end of the ray-gen shader (no extra post-process pass). Adds the AgX and Khronos PBR operators, color grading, white balance and dither; `--pathtracetonemap` values changed (`0` Filmic, `1` Uncharted2, `2` Clip, `3` ACES, `4` AgX, `5` Khronos PBR) and `--pathtraceexposurebias` (EV stops) was replaced by `--pathtraceexposure` (multiplier). Auto-exposure still comes from the grid-sampled readback, now honoring the widget's speed, EV range and center metering (mean only, there is no histogram pass). Only the path tracer tonemaps, raster and ray tracing write sRGB directly.
  * Added support for the [`KHR_materials_specular`](https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_specular) glTF extension, which tints and scales the dielectric F0 of the metallic-roughness BRDF. Materials without the extension render unchanged.
  * New `--screenshotframegap <n>` saves a screenshot every n frames, plus one after the last headless frame, to grab content without a window. Files are named `screenshot_<session start time>_<frame>.jpg`. `--screenshotmode` picks full window (1) or rendered viewport (2, default), headless always uses the viewport.
  * `--headless` now waits for the scene loading thread, rather than loading in the background. Otherwise `--headlessframes` would render (and end the run) while the scene is still loading.
  * A texture that cannot be loaded no longer aborts the whole scene load. Only DDS and KTX2 are supported, so a glTF referencing e.g. PNGs used to fail before the renderer initialized. Such textures now warn and fall back to the default 1x1 texture.
  * Bugfix: textures carrying fewer channels than glTF specifies are detected by component count and swizzled into place via the image view: two-channel metallic-roughness (e.g. `BC5`) to `1GB`, single-channel specular (e.g. `BC4`) to `111A`. A `KTXswizzle` declared by a KTX2 file still takes precedence.
  * New "Skip normal maps" option ("Scene Modifiers", `--skipnormalmaps`) skips loading normal map textures when textured materials are enabled. Triggers a scene reload like the other Scene Modifiers.
  * Cluster LoD processing now serves `meshoptimizer`'s temporary allocations from a per-thread stack arena ([threadlocal_arena.hpp](src/threadlocal_arena.hpp)), installed through `meshopt_setAllocator`. Suggested by [Arseny Kapoulkine](https://github.com/zeux) / `meshoptimizer`, who documented these allocations as temporary and freed in stack order, and pointed out the contention on the global allocator. Use `--meshoptarena 0` to disable, and `--meshoptarenabudget <MiB>` (default 8) to cap what each thread retains between calls.
  * Bugfix: deduplicated glTF geometries took their materials from whichever mesh created them. Instances now carry their own material set (`Scene::Instance::materialSetID`), so one geometry can be instanced under different materials. The renderer allocates a render material range per distinct set; shaders are unchanged. Thanks to [Mathias Heyer](https://github.com/nvmheyer)
  * The dedup key now also covers the local material slot partition, and the `twoSided` / `alphaMasked` properties baked into the cluster/triangle state bits. Meshes differing only in colors or textures still share a geometry. New `GeometryLodInput::inputMaterialSetHash` invalidates the cache when materials change.
  * Bugfix: the single-material path took the material of primitive `0` instead of the first *supported* primitive. If primitive `0` was skipped, `localMaterialIDs` stayed empty and was read out of bounds.
  * Bugfix: out of bounds read in the renderer's per-geometry material offsets when grid copies used unique geometries.
  * Meshes with more than `SHADERIO_MAX_LOCAL_MATERIALS` distinct primitive materials now warn and merge the excess, instead of truncating the slot index.

* 2026-8-3:

  **WARNING** Old cache files are not compatible anymore. First time loading such scenes will trigger processing and overwrite / delete them.

  * **NEW Streaming Logic:** Ray tracing will use positions at stream-in only once for CLAS builds, then rely on ray-tracing position fetch to avoid the memory cost. Rasterization will continue to stream as before. As a result the `shaderio::Group` and `shaderio::Cluster` have been modified to change the order of storage, positions come now last. During streaming we still load a group as one blob from disk (and de-compress as one blob), but from the staging memory ray-tracing will copy into two separate locations: the persistent group storage, and the temporary CLAS build position buffer. Rasterization continues to copy everything into the persistent group storage. Thanks to [Calvin Hsu](https://github.com/calhsu-nvidia) for implementing this in another sample.
  * By default we now always use disk compression for the cache (`--compressed 1`)

* 2026-7-31:
  * Debug visualization: bboxes of the mouseover-picked instance / cluster now pulse in yellow, with the picking result latched CPU-side into `FrameConstants` (last frame's value) so the highlight is stable across shader passes and barriers. Added `timeSec` and `pickedInstanceID` / `pickedClusterID` to `FrameConstants`.
  * Rasterization-only "solo" filters under _Misc Settings → Advanced_: **Solo Instance ID** (applied in `traversal_init`) and **Solo Cluster ID** (applied in the raster cluster mesh shader and the cluster bbox mesh shader). Both default to disabled (`-1`). Press **P** while hovering the viewport to solo the picked instance, **Shift+P** for instance + cluster; pressing **P** again with any filter active clears both.
* 2026-7-30:
  * Textures now load on a background thread via new `AsyncUploader` (transfer queue with queue-family ownership transfer). The scene-load busy popup reports its current phase — _Processing Scene_, _Loading Scene_, _Probing Textures_, _Loading Textures_ — instead of a generic "Loading Scene".
  * Added `Stream Residency Stats` panel under _Statistics_ with two histograms: **Reverse LoD Residency %** (loaded/total groups per reverse LoD level) and **Reverse LoD Distribution %** (share of currently-loaded groups per level). Aggregated across all geometries, maintained incrementally on load/unload.
  * Added streaming unload threshold: unloading is deferred while the memory load factor is below `--streamingunloadthreshold` (UI: _Streaming → Unloading threshold pct._). Default 0 (unchanged behavior).
  * Changed default mesh simplification weights: normal 0 → 0.5, tangent-sign 0.1 → 0.2, texcoord 0 → 0.5. Affects newly built caches only; delete existing caches to pick up the new weights.
  * Bugfix in the cluster LoD builder (`meshopt_clusterlod.h`): if the top of the hierarchy got stuck in simplification, it could be emitted as a multi-cluster terminal group, breaking the single-root-cluster assumption. Also guards against empty simplification results.
  * Bugfix: glTF loader double-counted triangles from deduplicated meshes in the progress-bar total, making the bar jump backwards.
  * Path tracer visual tweaks: added `Clip` tonemap operator (mode 3), and the camera flashlight now cross-fades with the sun via `lightMixer` and is modulated by a hemisphere AO trace so crevices still darken as the sun fades out — matches the raster/RT ambient behavior.
  * Bugfix: processing a changed glTF file that mismatches its cache.
  * Bugfix: crashes if scene had no materials, or glTF mesh primitive had no material.
  * Bugfix: mouseover picking coordinates were wrong after disabling DLSS — `renderScale` was left at the DLSS ratio.

* 2026-7-22:
  * Unified texture LoD handling, which was influenced from the implementation of [RTXPT](https://github.com/NVIDIA-RTX/RTXPT). There is a new `--texlodmode <int>`, with `0 gradient, 1 explicit LoD, 2 mip0` and the old `--anisotropicgradient` was removed in favor of a simpler heuristic from RTXPT.
* 2026-7-21:
  * Added keyframed **camera paths** for scripted fly-throughs, defined within the sample and copy/paste friendly. Thanks to Pyarelal Knowles for providing a reference implementation.
    Author them under _Misc Settings → Camera Paths_, or provide them on the command line with 
    `--addcamerapath "..."` (repeatable; index equals the order added).
    `--runcamerapath <index> <framecount>` plays a path back with fixed-step timing 
    (path position `f / (framecount-1)` per rendered frame) for **deterministic benchmarking**, e.g. dropped into 
    each sequence of a `--sequencefile`.
    Paths can be saved to / loaded from a `<model>.camerapaths.txt` text file stored next to the model
    file (UI **Save** / **Load**), which is **auto-loaded** when that scene loads;
    `--loadcamerapaths "file.txt"` loads a specific file (full overwrite), and command-line paths take
    precedence over the per-scene file. See [Camera Path](README.md#camera-path).
  * Improved shading robustness on low-tessellated geometry for both the ray tracer and the path tracer:
    * The shading normal falls back to the geometric normal when it would reflect the view direction below the surface (avoids black specular artifacts and self-intersecting bounce rays).
    * Shadow rays are offset along the smooth per-vertex normals (Hanika 2021, ["Hacking the Shadow Terminator"](https://jo.dreggn.org/home/2021_terminator.pdf)) to avoid self-shadowing along the terminator.
* 2026-7-20:
  * Texturing and material related fixes (wrong texture channels, and wrong number of mip maps loaded).
  * "Path tracing" option added for the ray tracer. Based on the setup from [vk_gltf_renderer](https://github.com/nvpro-samples/vk_gltf_renderer) there is a new set of shaders that allow multi-bounce path tracing (see `shaders/render_pathtrace...`). This should be used with DLSS-RR active, otherwise it will appear noisy as the renderer will not do any accumulation.
* 2026-7-16:
  * Added optional VRAM budget for material textures via `--maxtexturemegabytes` (default **4096** MiB / 4 GiB; **0** disables the limit and loads all mips). Under _Settings → Scene Modifiers → Max texture MiB_ in the UI. When a budget is set, textures start at full resolution; if the total exceeds the budget, finer mips are dropped in round-robin order across textures until the limit is met. Each texture always retains at least its coarsest mip. Mip sizes are probed from DDS/KTX headers without decoding image data. Changing the budget reloads all textures.
* 2026-7-9:
  * bugfix BLAS merging for cluster group sizes > 32
  * bugfix crash due to illegal geometryIndex when multi-materials were active but alpha test was off. Mixing Two-sided multi-materials still relies on alpha testing being enabled globally to work.
* 2026-7-6:
  * Added adaptive LoD error based on streaming load factor.
  * Changed visualization of streaming memory into single combined graph.
  * CLAS allocator now makes use of sparse buffers to grow CLAS allocation based on use. As with geometry data, there is no need for a large upfront allocation.
* 2026-6-10:
  * Added basic textured PBR shading for glTF materials using the **metallic-roughness** workflow. Specular-glossiness materials are not supported for texturing (factor colors only).
    * Disabled by default (`--texturedmaterials 0`). Unlike cluster geometry, **material textures are not streamed** — every referenced texture is fully loaded into VRAM at scene init and stays resident.
    * **Requirements:**
      * glTF must provide `TEXCOORD_0`, `NORMAL`, and `TANGENT` vertex attributes. Enable loading via `--attributes 7` (normal + tangent + texcoord 0) or the **NRM**, **TAN**, and **TEX 0** checkboxes under _Cluster Settings → Other → Enabled Attributes_.
      * Only `TEXCOORD_0` is used for texture lookups (glTF texcoord indices on material textures are ignored).
      * Textures must be provided as external `dds` or `ktx2` files.
      * Per-triangle materials require `--multimaterials 1` (or _Mesh Multi-Materials_ in the UI).
    * **Enable via command line:** `--multimaterials 1 --attributes 7 --texturedmaterials 1`
    * **Enable via UI:** _Scene Modifiers → Allow textured materials_, plus the cluster settings above.
    * Supports base color, metallic-roughness, normal, occlusion, and emissive maps. Alpha-masked materials continue to use the base color texture's alpha channel.
  * added DLSS-SR support for rasterization. Shaded mode uses color and motion render targets; other visualize modes (including `visibility buffer` and `depth only`) upscale color and depth only.
* 2026-6-6:
  * bugfix in compressed disk cache for texcoord alignment (thanks [Mathias Heyer](https://github.com/nvmheyer)). **WARNING** this might have corrupted some old cache files with textures.
* 2026-6-1:
  * bugfix in occlusion culling, missed testing for crossed eye plane / near plane and skip.
  * bugfix picking, wasn't adjusted for inverted Z
  * add [hi-z mip optimization](https://github.com/zeux/niagara/commit/acb8c838ef0413bf101d02177b66a84dcfed210d) from Arseny Kapoulkine
* 2026-4-29:
  
  **WARNING** Old cache files are not compatible anymore. First time loading such scenes will trigger processing and overwrite / delete them.

  * Added support for alpha-masked textured materials. So far those are the only textures loaded and there is no streaming for them. The textures must be provided as `dds` or `ktx2`. Only `TEXCOORD0` is used for these textures and it must be enabled via `--attributes <bitflag>`, by default only vertex normals are enabled.
  * Added support for handling multiple materials in a mesh. Note this has to be enabled specifically via `--multimaterials 1` as it alters the geometry processing. This allows per-triangle alpha-masking as well as two-sided handling.
  * Bugfix: the SW-Raster path did always put the lowest detail clusters into the hw-rasterization queue, now it bins appropriately.
* 2026-4-20:
  * Always use the separate groups kernel (USE_SEPARATE_GROUPS == 1) and removed the alternative, which was slower and hurt readability of the traversal kernel (now just `traversal_run_groups.comp.glsl`).
  * Added multi-pass traversal, persistent kernel is still the default on NVIDIA, however it has off-spec behavior.
* 2026-4-10:
  * Added "EXT_mesh_gpu_instancing" support. Ideally the transform data is stored in a separate buffer file.
    The buffer views used by it must not be compressed by KHR/EXT_meshopt_compression.
* 2026-4-8:
  * Added "Hit Info" under "Misc Settings" to show details of hit point the mouse is currently hovering over.
* 2026-3-10:
  * Add command-line options to filter instances by name, material name, or mesh name using `c++ std::regex` strings. `--skipnodes`, `--skipmaterials` , `--skipmeshes`. This does not affect the geometry processed nor the cache file.
  * Updated Zorah scene files (minor internal changes, mostly smaller gltf size due to EXT_meshopt_compression use).
  * Lowered default number of clusters and tasks to `1 << 20`.
* 2026-2-22:
  * Bugfix regression: EXT_mesh_shader and USE_PERPRIMITIVE_OUT usage
  * Add more statistics for automatic benchmark reports
* 2026-2-18:
  * Add screenshot for viewport with `F11 (jpg)` and `F12 (png)`.
  * Add automatic USE_PERPRIMITIVE_OUT in mesh-shaders to move cluster uniform outputs to either be per-triangle or per-vertex.
* 2026-2-3:
  * Bugfix freeze culling with "Two Pass Culling" and manage the matrix assignment outside the renderers.
  * Bugfix regression when applying cluster changes in UI due to new cachesuffix changes.
* 2026-1-30:
  * Performance fix in `Scene::decompressGroup` accidental reads on write-combined memory (thanks Arseny Kapoulkine). This impacted streaming performance when using compressed data quite a lot. In future we intend to decompress on GPU.
  * Bugfix regression with `Allow SW-Raster`, forgot changes for "reverse Z".
* 2026-1-29:
  * Added `--headless` and `--headlessframes <int frame count>` options to run benchmarks without window creation.
  * Added `--sequencescreenshot <mode: 0 default off, 1 window, 2 viewport>` to store a screenshot with each completed scripted sequence.
  * Added `--cachesuffix <string default ".nvsngeo">`
* 2026-1-23:
  * Added scripted benchmark mode: `--sequencefile <filename>` leveraging `nvutils::ParameterSequencer`. Pass a text file with command-line arguments. Each sequence starts with a line like `SEQUENCE "sequence name"` followed by command-line arguments that define the settings used.
* 2026-1-12:
  * Added `Force Invisible Culling` option to "Traversal -> Other" for ray tracing when culling is enabled. This will remove instances and clusters that aren't primary visible.
  It allows to get the same scene complexity as rasterization in both streaming and rendering complexity.  
  Note that it does create artifacts in secondary rays due to missing geometry, and BLAS sharing/merging may also cause missing geometry (technically only BLAS caching is valid). Furthermore, it may yield missing geometry under motion, as it lacks a "Two Pass Culling" equivalent.
* 2026-1-8:
  * Updated SSAO implementation, taken from [NVIDIA-RTX/Donut](https://github.com/NVIDIA-RTX/Donut)
  * Use "reverse Z" to improve depth precision in rasterization.
* 2025-12-15:
  WARNING: Needs updated nvpro_core2
  * Added `Two Pass Culling` to Traversal options, to do proper temporal coherent occlusion culling for rasterization.
    This fixes the artifacts on the screen borders on rapid movement.
    The first pass uses the previous frame's HiZ to do the occlusion culling. After its rendering a new HiZ is built.
    The second pass renders everything that wasn't rendered in the first pass (passes old HiZ) and passes the new HiZ.
    After the second pass the HiZ is updated again, to be used for the next frame.
  * Support two-sided materials in `EXT_mesh_shader`, note this is a lot slower than `NV_mesh_shader` due to use of shared memory to dynamically flip the winding to be always front-facing. The alternative is to use two PSOs, with different rasterization state and then bin clusters accordingly.
  * Added `depth only (black)` visualize mode to emulate shadow map rendering.
  * Split `Culling / LoD Freeze` into `Freeze Lod` and `Freeze Culling`, also for shadow map style rendering emulation.
  * Added a few fixed size square texture modes for super resolution.
* 2025-12-11:
  * Bugfix in ray tracing's flip winding handling (regression from previous change). No need to set the flag, as ray tracing handles negative determinants automatically.
  * Added support for glTF "doubleSided" material property handling.
  * Removed `twosided` command-line parameter (silently ignored as used by zorah config file), added `forcetwosided` instead.
  * Improved `primitive culling` using determinant as mentioned in https://zeux.io/2023/04/28/triangle-backface-culling/
  * Switched to `mat4x3` to keep `RenderInstance` in 128 bytes.
* 2025-12-10:
  * Updated `meshopt_clusterlod.h` to reflect new options from meshoptimizer v1
  * Added `primitive culling` support for `NV_mesh_shader`
  * Improved back-face culling, using flip of the triangle winding based on instance matrix determinant. (Material-based two-sided yet to be done).
* 2025-12-9:
  * Removed meshoptimizer as submodule, it is now part of nvpro_core2
  * Removed LoD pixel scale adjustment when using the fixed super resolutions (`720p`...)
  * Disable HBAO in `visibility buffer` mode
* 2025-12-2:
  * Added `Allow SW-Raster` option for compute-based rasterization and a few conditions (visibility buffer mode, culling on, separate groups on). Very crude basic implementation so far.
  * Added `720p`, `1080p` and `1440p` as "super sampling" modes to set fixed resolutions.
* 2025-12-1:
  * Added `visibility buffer` visualization mode that turns off all shading.
* 2025-11-25:
  * Refactored glTF loading to use dedicated `Scene::loadGeometryGLTF`
  * Added support for glTF `EXT_meshopt_compression`
* 2025-11-13:
  * Skip file mapping glTF buffers when file cache is used
  * Bugfix shader compilation bug
  * Add note about tangent space encoding
* 2025-11-10:

  **WARNING** Old cache files are not compatible anymore. First time loading such scenes will trigger processing and overwrite / delete them.

  * Removed `nv_cluster_lod_library` usage and dependency, `meshoptimizer`'s cluster LoD builder is now the only implementation and enabled the removal of some abstractions.
  * Added [documentation](docs/lod_generation.md) about cluster LoD generation, that originated from the nv library.
  * Combined vertex normal and tangent to single 32-bit value.
  * Revised UI around cluster settings
  * Revised progress bar for processing/loading to be based on triangle count, not geometry count
  * Added second texture coordinate attribute (unused so far)
  * Added histograms to scene cache file for faster loading times (avoids iterating clusters).
  * Added support for basic cluster group compression. See `Scene::compressGroup` within [scene_cluster_compression.cpp](src/scene_cluster_compression.cpp). Position and texcoord floats are encoded lossless, however, we recommend combining it with dropping mantissa bits for better compression. New command-line options are `--compressed 0/1`, `--compressedpositionbits <dropped bits>` and  `--compressedtexcoordbits <dropped bits>`. Currently decompression is done prior upload via `Scene::decompressGroup`, however we intend to do this in a compute shader after upload, to reduce the streaming traffic.

* 2025-10-30:

  **WARNING** Old cache files are not compatible anymore. First time loading such scenes will trigger processing and overwrite / delete them.

  * Major refactoring of the scene cache file. It now stores the runtime data so that it can be easily streamed in
    using a single binary blob for the whole group. The `shaderio::Cluster` and `shaderio::Group` data structures
    were changed to allow more optional vertex attributes, as well as ease compatibility with HLSL / byte offsets
    and not relying on 64-bit VAs.

    Further work is being done on compressed representations for the disk cache that are decoded by compute shaders, and will be the next bigger update.
  * Spatial sorting of cluster groups within a LoD level to help with streaming locality. Thanks to
    Arseny Kapoulkine for the `partition_sort` option that was added to `meshopt_clusterlod.h`
  * Preparations for enhanced materials have been done. UV and tangent space vertex attributes were added.
    All attributes are taken into account during mesh simplification according to meshoptimizers weight handling. The weights can be set by command-line, for example `--simplifynormalweight 1.0`. To ignore all attribute loading use `--attributes 0`. Default value is `1` which means only vertex normals are enabled (see `shaderio::ClusterAttributeBits`). Later versions will add more material features, such as texture loading etc.
  * Moved optional vertex attribute loading into fragment shader. `VK_KHR_fragment_shader_barycentric` is now required for proper shading. This keeps the mesh shader smaller in its output size.
* 2025-10-17:
  * Added `Cluster BBoxes` visualization to "Rendering -> Other settings". Note the bounding box visualizations don't work for ray tracing when DLSS is active, and they will only show clusters that are part of BLAS builds in that frame.
  * Bugfix supersampling change in UI causing some rendering artifacts.
  * Reduce risk of out of memory in the local modified meshoptimizer clusterlod builder. Rarely hit a case at the end of the mip chain where more clusters were generated after simplification than input cluster count.
  * Added option to compute simple metric for occupancy within cluster bounding boxes.
  * Expose `RA split factor` in "Clusterization -> Other settings" to influence the correspondign value in meshoptimizer's clusterizer when it is set to prefer rasterization.
* 2025-10-8:
  * Updated meshoptimizer to use its [improved partitioner](https://github.com/zeux/meshoptimizer/pull/964) that supports spatial partitioning. As a result removed the `partition_spatial_average` logic from our local version.
* 2025-9-30:
  * Improved processing of large scenes through the ordering of the processing of geometries by descending triangle counts. This yields better work distribution across threads. Thanks to Arseny Kapoulkine for this suggestion. As result the zorah scene can be processed in around 6 minutes on a 16-core AMD Ryzen 9.
  * added `partition_spatial_average` to the local [modified meshoptimizer clusterlod builder](src/meshopt_clusterlod.h). Improves number of clusters per group, which is better for streaming in this sample and also increases the chance that the last LoD level is a single cluster, which is mandatory for this sample.
* 2025-9-25:
  * All new cluster LoD hierarchy builder based on [meshoptimizer's clusterlod.h](https://github.com/zeux/meshoptimizer/blob/master/demo/clusterlod.h). It is about 5x faster and 20x less memory during processing, also deterministic and the new default. Special thanks to Arseny Kapoulkine. This sample still uses a slightly [modified version](src/meshopt_clusterlod.h) of his work, to allow optional parallel processing. At the moment of writing `nv_cluster_lod_library` does perform better on meshes made of topology with little connectivity (leaves, rubble).
  * Moved cluster LoD building into [scene_cluster_lod.cpp](src/scene_cluster_lod.cpp).
  * New version of `nv_cluster_lod_library` that no longer has `meshoptimizer` as git sub module, as result the `meshoptimizer` library is now a git sub module of this sample and was updated to a newer commit as well.
  * Larger scenes are preprocessed automatically with a dedicated pass during loading. Use `--forcepreprocessmegabytes 2048` to control this behavior. If a scene's raw geometry (vertex & indices) is greater than this cutoff, loading uses a dedicated preprocess pass. Can be quicker and allows using memory mapped cache file. Default is 2048 for 2 GiB.
* 2025-9-17:
  * Fix `VK_EXT_mesh_shader` respecting 16 bit grid dispatch limit.
  * Added support for 16 bit limit of gridX dispatch dimension for all compute shaders as well.
* 2025-9-16:
  * Added support for subgroup size 64 (untested).
* 2025-9-15:
  * Added `VK_EXT_mesh_shader` support (still default to NV if available).
  * Removed unnecessary `VK_NV_SHADER_SUBGROUP_PARTITIONED` requirements
  * Split README a bit.
* 2025-9-10:
  * Added ["BLAS Caching"](docs/blas_caching.md). This option enhances "BLAS Sharing" so that fully resident LoD levels
    are kept in a dedicated BLAS that can be re-used many frames. Any instance whose minimum LoD level is higher or 
    equal than this BLAS's LoD level can use it. Therefore we can further reduce the number of BLAS built per frame.
  * Added ["BLAS Merging"](docs/blas_merging.md). This option enhances "BLAS Sharing" such that we build a single BLAS for 
    all instances that overlap in near LoD range. The instances still make streaming requests, however, only a 
    single BLAS is built based on the highest available detail that is already streamed in. This technique therefore
    guarantees that at most only two BLAS are built per unique geometry in the scene. Which significantly helps
    reduce worst-case memory reservations and further reduces BLAS builds. Special thanks to Pyarelal Knowles for
    the idea to drive LoD picking based on streaming state.
  * Enforce facet shading when scene has no vertex normals (compile shaders `ALLOW_VERTEX_NORMALS` accordingly)
  * Bugfix "CLAS position drop bits" option being ignored.
  * Bugfix detection when pre-loading is likely to overshoot device memory
  * Bugfix HiZ render target size with DLSS-RR denoising active, which resulted in objects classifed as culled when they weren't.
  * Lot's of UI changes and added visible progress bar during scene loading.
  * Added `--processingpartial 1` command line option which allows the `--processingonly 1` mode to resume from partial results.
  * `--processingonly 1` mode now skips Vulkan context and application window creation.
  * `--processingmode <int>` 0 auto, -1 inner (within geometry), +1 outer (over geometries) parallelism. default 0.
  * Added `Scene::buildGeometryDedupVertices` which is triggered when we detect that a mesh as fully independent triangles (some exports do this).
  * Bugfix CMAKE USE_DLSS off case
* 2025-8-24:
  * Updated `meshoptimizer` submodule to `v 0.25`
* 2025-8-5:
  * DLSS-RR denoiser support in ray tracing. Activate `USE_DLSS` in `cmake` to download and enable support within the application. 
* 2025-7-31:
  * Bugfix for objects with single LoD level appearing black in LoD visualization.
  * Filter out instances whose material uses BLENDED transparency.
  * Double-Click/SPACE also changes walk speed (percentage of distance to hit point).
* 2025-7-30:
  * Added "Separate Groups Kernel" optimization to "Traversal" (default true). See `USE_SEPARATE_GROUPS` in [shaders/traversal_run.comp.glsl](shaders/traversal_run.comp.glsl) as well as the new kernel [shaders/traversal_run_groups.comp.glsl](shaders/traversal_run_groups.comp.glsl).
  * Tweaked heuristic for persistent kernel threads once more.
* 2025-7-24:
  * Major feature update.
  * Added ["BLAS Sharing"](docs/blas_sharing.md) under "Traversal" to drastically reduce BLAS builds when geometries are instanced a lot. It is automatically enabled (`--autosharing 0/1`) for scene configurations that may benefit.
  * Added "Culled error scale" under "Traversal" to allow more control over the LoD error allowed in indirectly visible instances (`--cullederrorscale <float>`).
  * Added "Rendered Statistics" option to enable/disable computation of rendering statistics under "Traversal", this was always on before but had quite the performance impact and is now disabled.
  * Allow changing of cluster & LoD settings for files that were loaded with a cache, triggers processing again.
  * Auto enable storing the cache file.
* 2025-7-18:
  * Mirror Box: Double right-click or M key to investigate out of frustum / occluded object behavior. Under the "Settings" tab this box can be adjusted manually as well.
  * Improve ray offsets for shadows/ao in large scenes to avoid self-intersection.
* 2025-7-17:
  * Blas Sharing. Significantly reduces BLAS builds in ray tracing by sharing BLAS among instances. See new documentation TODO.
* 2025-7-16:
  * Bugfix crash for ray tracing when not all tlas instances had a valid blas. This could have happened when we ran out of renderable clusters. The fix ensures the use of the low detail blas.
* 2025-7-14:
  * Improve streaming request and unload logic. The logic was moved after ensuring a positive node traversal decision. Otherwise too many false positives were generated.
* 2025-7-11:
  * The downloadable extra scenes `threedscans_animals` and `threedscans_statues` were updated. By accident they were stored with independent triangles which increased storage and processing time unnecessarily.
  * Change default cluster config to 128 triangles 128 vertices (more common).
  * Add `Geometries` to "Statistics" UI.
  * Updated `nv_cluster_lod_library` submodule, which brings performance improvements to "inner" parallelism, the `threedscans_animals` processing improved from 26 to 11 seconds on a windows test system.
* 2025-7-10:
  * Reduce number of BLAS builds by introducing a per-geometry `lowDetailBlas` that is built once at scene preparation time.
    A new compute shader step was added `shaders/tlas_instances_blas.comp.glsl` (now [shaders/instance_assign_blas.comp.glsl](/shaders/instance_assign_blas.comp.glsl)) and
    the number of BLAS build operations is now sourced indirectly from the GPU.
  * Reduce system memory consumption greatly after building the cluster and LoD data.
* 2025-7-9:
  * Fix regression of `nvpro_core2` port: culling parameter was not properly hooked up
* 2025-7-7:
  * Fix regression of `nvpro_core2` port: sky light intensity & missing sky UI
  * Note: `nvpro_core2` must be a version that already includes fixes to `nvutils::IDPool` and `nvvk::BufferSubAllocator` to fix some instabilities during streaming.
  * Add basic accessor-based detection of unique geometries within gltf meshes.
  * Add simple colored material import from gltf.
* 2025-7-4:
  * Add missing file menu entries (lost during framework porting)
  * Add file menu to delete the cache file.
* 2025-7-3:
  * Change to `--mappedcache 0` default. Loads cachefiles into system memory for faster access during streaming.
  * Bugfix loading cache file introduced by last update
* 2025-6-27
  * Updated `nv_cluster_lod_library` submodule, which has new API & proper vertex limit support.
* 2025-6-26:
  * Ported to use `nvpro_core2`, as result command-line arguments are now prefixed with `--` rather than just `-`. It is recommended to delete existing /_build or the CMake cache prior building or generating new solutions.
* 2025-6-2:
  * Scale traversal LoD error internally based on super-sampling. Significantly speeds things up compared to old defaults which caused much more geometry to be loaded and rendered.
  * Skip traversal and directly enqueue lowest detail cluster in `traversal_init.comp.glsl` when only lowest LoD is used.
* 2025-5-30:
  * Added early detection if only last LoD level is required in `traversal_init.comp.glsl`
  * Changed persistent kernel thread count heuristic. Works much better on larger scenes.
* 2025-4-26:
  * Added "Disable back-face culling" to "Scene Complexity" UI.
* 2025-4-25:
  * Added "Instance Sorting" option, does sort instances by distance to camera. `--instancesorting 0/1`.
  * bugfix gltf meshes with multiple primitives
* 2025-4-23:
  * Add `--processingthreadpct <float 0-1.0>` to control the percentage of threads doing the geometry processing (number of geometries in parallel). Percentage of what the system supports for concurrency. Default is `0.5`.
  * Add `--processingonly 0/1` to reduce peak memory consumption during processing and saving the cache file. This always saves a cache file (unless the old one was valid) and terminates the application afterwards.
* 2025-4-11:
  * Interleave geometry processing with loading to reduce peak memory consumption.
  * Add visualization of instance bounding boxes
* 2025-4-7:
  * Bugfix to cache file header detection.
  * The cache file can be used via memory mapping, avoiding a copy into system memory. `--mappedcache 0/1` defaults to true.
  * Use "octant" encoding for vertex normals according to [A Survey of Efficient Representations for Independent Unit Vectors](http://jcgt.org/published/0003/02/01/paper.pdf)
* 2025-4-4: 
  * The cache file format now stores everything geometry related for rendering. Instance and material information, as well as original vertex/triangle counts still comes from the gltf. The new file ending is `.nvsngeo`, the old `.nvcllod` files no longer work.
  * Added `--autoloadcache 0/1` option to disable loading from a cache file.
  * Some basic preparation to allow working from memory mapped cache files without loading into system memory.
* 2025-2-7:
  * Added _"File > Save Cache"_ menu entry, as well as `--autosavecache 1` option. This allows to store the results of the LoD cluster mesh processing into a file next to the original model.
    This allows speeding up future load times of the model a lot. See new notes in **Model processing** section of README
  * Improved warnings and some memory statistics.
  * Streaming geometry memory now guaranteed to stay within limit.
* 2025-1-30: Initial release