# Wormhole Lens

A Godot 4 component that renders an existing 3D scene through the two-mouth Ellis wormhole metric. Every pixel is traced along a geodesic of the metric and intersected with the scene, so ground, props and sky are lensed without per-material shader work.

![alt text](image.png)

## Files

| File | Role |
|---|---|
| `universe/wormhole_world_trace.glsl` | Compute shader. Traces one ray per texel: integrates the metric, queries the scene, samples the sky. |
| `scripts/wormhole_world_tracer.gd` | Builds the BVH and sky buffers, manages the descriptor set, dispatches the compute pass. |
| `scripts/wormhole2_lens.gd` | The component. Parameters, mouth packing, presenter quad, fallback path. |
| `scripts/wormhole_math.gd` | The same metric on the CPU. Used for HUD readouts and throat-crossing tests. |
| `universe/wormhole2.gdshader` | Presenter. Samples the traced texture on a full-screen quad. |
| `universe/wormhole2_unified.gdshader` | Fallback used when no RenderingDevice is available. Draws the sky only. |
| `scripts/wormhole_ground_demo.gd` | Demo scene: flight, crossing counter, command line. |
| `scripts/planet_body.gd` | Analytic planet for the demo, intersected by the shader instead of triangulated. |
| `scripts/sky_texture.gd` | Bakes the demo's star and daylight sky panoramas. |

## Usage

1. Add a `Node3D` under the camera and attach `wormhole2_lens.gd`.
2. Set `mouth_a` and `mouth_b` to the world transforms of the two mouths, and `mouth_radius` to their radius.
3. Put the geometry that should be lensed on render layer 2 (`SCENE_LAYER`). The lens collects it into a BVH at startup.
4. Provide a sky, either through a `WorldEnvironment` or by assigning `sky` and `sky_b` directly.

Mouth transforms are read as world coordinates. Keep the lens node's own transform at identity, otherwise both mouths shift with it.

`connection` is the rotation that joins the two mouth frames. With the identity rotation, a ray entering mouth A leaves mouth B with the same heading.

## Rendering

1. Coarse pass. One ray per 2×2 block; the remaining three texels take the block value.
2. Refine pass. The other three texels are traced only where the block colour spread exceeds `adaptive_threshold`.
3. Each ray queries the scene in front of the mouth, integrates the metric, then queries the scene again from the exit point along the exit direction. An exit ray that meets the second mouth continues there, up to `max_events` times.
4. The presenter quad samples the result texture and applies edge anti-aliasing. The filter costs a few texture fetches, a second traced ray per pixel would cost as much as the first.

## Design constraints

**Truncated metric.** The Ellis metric deflects light at every distance. Tracing it to infinity would need an unbounded number of scene queries, so the metric is confined to a ball of radius `lens_range × mouth_radius` around each mouth. A C² window (`lens_fade`) tapers the deflection and its first two derivatives to zero at that radius, so the lensed image joins the ordinary one without a seam. The taper also reduces the deflection of rays that pass near the ball boundary below the exact metric value.

**Two scene queries per lens event.** One query covers the ray from its origin to the closest approach to the mouth; the second starts at the exit point. The count is fixed, so the cost per pixel does not grow with the distance to the geometry.

**Keep the lens ball empty.** The first query ends at the closest approach to the mouth and the second starts at the exit point, so the segment between them is not tested against the scene. An object inside the ball is hit only if the ray meets it before that closest approach; an object behind it is missed and appears cut. Keep `lens_range × mouth_radius` around each mouth clear of objects. Two mouths must also be at least `2 × lens_range × mouth_radius` apart, or their balls overlap and each lens cuts the other's image.

## Parameters

### Mouths

| Parameter | Default | Description |
|---|---|---|
| `mouth_a` | origin | World transform of mouth A. Its rotation sets the mouth orientation. |
| `mouth_b` | (26000, 0, -20000) | World transform of mouth B. |
| `connection` | identity | Rotation that joins the two mouth frames. |
| `mouth_radius` | 1000 | Mouth radius in world units. It is the length unit of the metric. |

### Metric

| Parameter | Default | Description |
|---|---|---|
| `lens_range` | 8 | Reach of the lens in mouth radii. Rays beyond it stay straight. Larger values lens more of the scene and cost more per pixel. |

### Integration

| Parameter | Default | Description |
|---|---|---|
| `steps` | 2048 | Step budget per lens event. |
| `step_scale` | 1 | Multiplier on every step. Larger is faster and less accurate. |
| `near_field_radius` | 10 | Radius near the throat where the step shrinks. |
| `error_limit` | 0.01 | Allowed change of acceleration per step. Smaller is more accurate and slower. |
| `surface_clearance` | 4 | Minimum distance kept between a ray origin and a surface, which avoids self-intersection. |
| `max_events` | 4 | Maximum number of mouths one ray may pass. |

### Sampling

| Parameter | Default | Description |
|---|---|---|
| `trace_size` | 1920×1080 | Trace resolution. The presenter stretches the result to the viewport. |
| `auto_trace` | false | Trace at viewport size every frame. |
| `adaptive_sampling` | true | Off: every texel is traced, at roughly four times the cost. |
| `adaptive_threshold` | 0.035 | Allowed colour spread inside one block. Smaller refines more blocks. |

### Sky and Sun

| Parameter | Default | Description |
|---|---|---|
| `sun_direction` | (0.35, 0.85, 0.4) | Direction of the fixed sun. |
| `sun_color` | (1, 0.96, 0.88) | Sun colour. |
| `sun_intensity` | 3 | Sun intensity. |
| `sun_angular_degrees` | 2 | Angular diameter of the sun. Controls the softness of the shadow edge. |
| `ambient_light` | 0.18 | Ambient floor on surfaces facing away from the sun. |

### Analytic Plane

| Parameter | Default | Description |
|---|---|---|
| `plane_enabled` | false | Adds an infinite checkerboard plane that needs no triangles. |
| `plane_normal` | (0, 1, 0) | Plane normal. |
| `plane_distance` | 0 | Plane equation: `dot(normal, point) = distance`. |
| `plane_cell` | 2500 | Checker size in world units. |
| `plane_color` / `plane_color_alt` | dark grey | The two checker colours. |

### Scene

| Parameter | Default | Description |
|---|---|---|
| `scene_geometry_root` | empty | Root node for geometry collection. Empty uses the whole current scene. |
| `collection_radius` | 0 | Above zero, only geometry within this distance of a mouth enters the BVH. Use it to bound the BVH in a large world. |
| `auto_sky_from_environment` | true | Read the sky from the `WorldEnvironment`. |
| `sky` / `sky_b` | empty | Sky seen from each mouth. Empty gives both mouths the same sky. |

### Debug

| Parameter | Default | Description |
|---|---|---|
| `diagnostic` | 0 | 0: off. 1: scene hits in green. 2: impact-parameter heat map, which shows where rays wind around a throat. |
| `auto_start` | true | Start on ready with the viewport's current camera. |

## Demo scene

`scenes/wormhole_ground_test.tscn` places two analytic planets, one mouth above each surface, against a sky.

```bash
godot --path . --disable-vsync
```

Left mouse locks the cursor, `WASD` moves, `F3` cycles the diagnostic mode, `F4` flips the connection.

Command-line options follow `--`:

| Option | Description |
|---|---|
| `--shot=file`, `--shot_frame=N` | Save a PNG at frame N. |
| `--pos=x,y,z`, `--aim=x,y,z` | Camera start position and aim point. |
| `--steps=N` | Step budget. |
| `--step_scale=N`, `--error=N` | Step multiplier and error limit. |
| `--escape=N` | Lens range in mouth radii. |
| `--radius=N` | BVH collection radius. |
| `--adaptive=N`, `--no-adaptive` | Adaptive threshold, or disable adaptive sampling. |
| `--trace=auto`, `--trace=WxH` | Trace resolution. |
| `--speed=N`, `--fly=speed,frames` | Movement speed, or automatic forward flight. |
| `--diagnostic=N` | Diagnostic mode. |

Set `WH2_TIMING=1` to print the mean frame time every 60 frames.

## Performance

At 1920×1080 with adaptive sampling on: 5–10 ms per frame on the reference machine.

Frame time varies between runs of the same build. The first second covers window creation and compute shader compilation. Compare the median of several runs.

The cost is set by the trace resolution, the step budget, and the number of pixels the lens ball covers. A smaller `lens_range` and a larger `adaptive_threshold` are cheaper.

## Limitations

- Geometry is supported as triangles. Analytic shapes need their own intersection code in the shader.
- The sky is sampled as an equirectangular panorama.
- Lens balls that overlap each other cut both images.

## Credits

- The edge anti-aliasing in `universe/wormhole2.gdshader` implements FXAA 3.11 by Timothy Lottes (NVIDIA).
- The lens integrates the Ellis drainhole metric. The integration scheme, the scene walk, the sampling pipeline and the demo are written for this project.
