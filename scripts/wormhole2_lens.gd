## Two-mouth Ellis wormhole lens for any 3D scene.
## Add this node under a camera and set the two mouth transforms. It traces one
## ray per pixel through the scene's own geometry with the lens metric, so the
## existing ground, props and sky are lensed with no shader work per material.
extends Node3D
class_name Wormhole2Lens

const SCENE_LAYER := 2 # scene geometry layer the tracer collects into its BVH
const PRESENTER_LAYER := 20 # full-screen quad layer; the only thing the camera rasterises

const PRESENTER_SHADER := preload("res://universe/wormhole2.gdshader")
const FALLBACK_SHADER := preload("res://universe/wormhole2_unified.gdshader")
const WORLD_TRACER_SCRIPT := preload("res://scripts/wormhole_world_tracer.gd")

@export_group("Mouths")
@export var mouth_a := Transform3D(Basis(), Vector3.ZERO) # mouth A position and frame
@export var mouth_b := Transform3D(Basis(), Vector3(26000.0, 0.0, -20000.0)) # mouth B position and frame
@export var connection := Transform3D.IDENTITY # rotation that joins the two mouth frames
@export var mouth_radius := 1000.0

@export_group("Metric")
@export_range(2.0, 64.0, 0.5) var lens_range := 8.0 # lens reach in mouth radii; beyond it the lens is off

@export_group("Integration")
@export var steps := 2048 # step budget per chart event
@export_range(0.25, 16.0, 0.25) var step_scale := 1.0 # multiplies every step; larger is faster and softer
@export_range(1.0, 64.0, 0.5) var near_field_radius := 10.0 # |l| below which the step shrinks
@export var error_limit := 0.01 # allowed acceleration change per step
@export var surface_clearance := 4.0 # distance kept between a ray origin and a surface
@export_range(0, 16, 1) var max_events := 4 # chart events per ray

@export_group("Sampling")
@export var trace_size := Vector2i(1920, 1080) # internal trace resolution
@export var auto_trace := false # true: trace at viewport size every frame
## One traced ray per 2x2 block, then the other three only where the block is not
## flat. Off: every pixel is traced.
@export var adaptive_sampling := true
@export var adaptive_threshold := 0.035 # allowed colour spread inside one block

@export_group("Sky and Sun")
## Fixed sun: direction, angular size, colour and the ambient floor on the night side.
@export var sun_direction := Vector3(0.35, 0.85, 0.4)
@export var sun_color := Color(1.0, 0.96, 0.88)
@export var sun_intensity := 3.0
@export_range(0.0, 10.0, 0.1) var sun_angular_degrees := 2.0
@export_range(0.0, 1.0, 0.01) var ambient_light := 0.18

@export_group("Analytic Plane")
@export var plane_enabled := false # infinite checkerboard plane, no triangles
@export var plane_normal := Vector3.UP
@export var plane_distance := 0.0 # plane: dot(normal, point) = distance
@export var plane_cell := 2500.0 # checker size in world units
@export var plane_color := Color(0.21, 0.23, 0.27)
@export var plane_color_alt := Color(0.13, 0.14, 0.17)

@export_group("Scene")
@export var scene_geometry_root: Node3D # null: collect the whole current scene
@export var collection_radius := 0.0 # >0: only geometry this close to a mouth enters the BVH
@export var auto_sky_from_environment := true # true: read the world sky from WorldEnvironment
@export var sky: Texture2D # sky sampled by rays from mouth A
@export var sky_b: Texture2D # sky sampled by rays from mouth B

@export_group("Debug")
@export_range(0.0, 2.0, 1.0) var diagnostic := 0.0
@export var auto_start := true # true: set up on ready with the viewport's current camera

var active_mouth := 0
var camera_self_4d := Vector4.ZERO
var camera_other_4d := Vector4.ZERO
var camera_self_velocity_4d := Vector4.ZERO
var camera_other_velocity_4d := Vector4.ZERO

var _camera: Camera3D
var _quad: MeshInstance3D
var _mat: ShaderMaterial
var _tracer: Node
var _started := false
var _planets_cache := PackedFloat32Array()

func _ready() -> void:
	if auto_start:
		_auto_setup.call_deferred()

func _auto_setup() -> void:
	if _started:
		return
	var current := get_viewport().get_camera_3d() if is_inside_tree() else null
	if current != null:
		setup(current)

## Build the presenter quad and the tracer, then run one sync.
func setup(camera: Camera3D) -> void:
	if camera == null:
		return
	if _started:
		return
	_started = true
	_camera = camera
	_build_presenter()
	_build_tracer()
	sync(camera)

func _build_presenter() -> void:
	_quad = MeshInstance3D.new()
	_quad.name = "WormholeTraceOutput"
	_quad.layers = 1 << (PRESENTER_LAYER - 1)
	var mesh := QuadMesh.new()
	mesh.size = Vector2(2.0, 2.0)
	mesh.custom_aabb = AABB(Vector3(-1.0, -1.0, -2.0), Vector3(2.0, 2.0, 4.0))
	_quad.mesh = mesh
	_quad.position = Vector3(0.0, 0.0, -2.0)
	_quad.sorting_offset = 10000.0
	_mat = ShaderMaterial.new()
	_mat.shader = PRESENTER_SHADER
	_mat.render_priority = 127
	_quad.material_override = _mat
	add_child(_quad)

func _build_tracer() -> void:
	_tracer = WORLD_TRACER_SCRIPT.new()
	_tracer.name = "WormholeWorldTracer"
	_tracer.image_size = trace_size
	_tracer.max_portal_depth = max_events
	add_child(_tracer)
	if not _tracer.setup(_camera, _mat):
		# No RenderingDevice: fall back to the sky-only fragment shader.
		_mat.shader = FALLBACK_SHADER
		_tracer.queue_free()
		_tracer = null
		print("[wormhole2] RenderingDevice unavailable; using the sky-only fallback shader")
		return
	_resolve_sky()
	var centers: Array[Vector3] = [mouth_a.origin, mouth_b.origin]
	_tracer.configure_scene(_collect_scene_root(), SCENE_LAYER, centers, collection_radius)
	_tracer.configure_sky(sky)
	_tracer.configure_sky_b(sky_b)
	_tracer.configure_mouths(_mouth_buffer())
	_apply_sun()
	_apply_world_objects()
	# The compute pass draws every pixel, so the raster camera only needs the quad.
	_camera.cull_mask = 1 << (PRESENTER_LAYER - 1)
	print("[wormhole2] tracer active: triangles=%d bvh_nodes=%d sky=%s" % [
		_tracer.triangle_count(), _tracer.bvh_node_count(), _tracer.sky_size()])

func _resolve_sky() -> void:
	if sky != null or not auto_sky_from_environment:
		return
	var environment := _find_world_environment(_collect_scene_root())
	if environment == null or environment.environment == null or environment.environment.sky == null:
		return
	var material := environment.environment.sky.sky_material
	if material is PanoramaSkyMaterial:
		sky = (material as PanoramaSkyMaterial).panorama
		if sky_b == null:
			sky_b = sky

func _collect_scene_root() -> Node:
	if scene_geometry_root != null:
		return scene_geometry_root
	var tree := _camera.get_tree() if _camera != null else null
	if tree != null and tree.current_scene != null:
		return tree.current_scene
	return _camera.get_parent() if _camera != null else self

func _find_world_environment(node: Node) -> WorldEnvironment:
	if node == null:
		return null
	if node is WorldEnvironment:
		return node
	for child in node.get_children():
		var found := _find_world_environment(child)
		if found != null:
			return found
	return null

## Push the camera and the lens parameters to the tracer for this frame.
func sync(camera: Camera3D) -> void:
	if not _started or _mat == null:
		return
	if camera != null:
		_camera = camera
	if _tracer != null and _tracer.is_active():
		if auto_trace and _camera != null:
			var viewport_size := _camera.get_viewport().get_visible_rect().size
			if viewport_size.x > 0.0 and viewport_size.y > 0.0:
				trace_size = Vector2i(viewport_size)
		_tracer.image_size = trace_size
		_tracer.configure_plane(plane_normal, plane_distance, plane_color,
			plane_color_alt, plane_cell, plane_enabled)
		_tracer.adaptive_sampling = adaptive_sampling
		_tracer.adaptive_threshold = adaptive_threshold
		_apply_sun()
		_apply_world_objects()
		_tracer.sync(_camera, _mouth_buffer(), lens_range, steps,
			near_field_radius, error_limit, surface_clearance, 1e-4,
			diagnostic, step_scale)
		return
	_sync_fallback()

## Every PlanetBody under the scene root feeds the tracer. The packed records
## are small, so they are re-sent only when they change.
func _apply_world_objects() -> void:
	if _tracer == null:
		return
	var planets := _find_components(_collect_scene_root(), PlanetBody)
	var planet_data := PackedFloat32Array()
	for planet in planets:
		planet_data.append_array(planet.pack())
	if planet_data != _planets_cache:
		_planets_cache = planet_data
		_tracer.configure_planets(planet_data, planets.size())

func _apply_sun() -> void:
	if _tracer == null:
		return
	_tracer.configure_sun(sun_direction, sun_color, sun_intensity,
		deg_to_rad(sun_angular_degrees), ambient_light)

func _find_components(node: Node, type) -> Array:
	var found: Array = []
	_collect_components(node, type, found)
	return found

func _collect_components(node: Node, type, found: Array) -> void:
	if node == null:
		return
	if is_instance_of(node, type) and (node as Node3D).enabled:
		found.append(node)
	for child in node.get_children():
		_collect_components(child, type, found)

## Uniforms for the sky-only fragment shader, used when the tracer is unavailable.
func _sync_fallback() -> void:
	if _camera == null:
		return
	var basis := _camera.global_transform.basis
	_mat.set_shader_parameter("u_cam_pos", _camera.global_position)
	_mat.set_shader_parameter("u_cam_forward", -basis.z)
	_mat.set_shader_parameter("u_cam_right", basis.x)
	_mat.set_shader_parameter("u_cam_up", basis.y)
	_mat.set_shader_parameter("u_tan_fov", tan(deg_to_rad(_camera.fov) * 0.5))
	var viewport := _camera.get_viewport().get_visible_rect().size
	if viewport.y > 0.0:
		_mat.set_shader_parameter("u_aspect", viewport.x / viewport.y)
	_mat.set_shader_parameter("u_active_mouth", active_mouth)
	_mat.set_shader_parameter("u_throat_r", 1.0)
	_mat.set_shader_parameter("u_escape_r", lens_range)
	_mat.set_shader_parameter("u_steps", clampi(steps, 1, 512))
	_mat.set_shader_parameter("u_max_precision_radius", near_field_radius)
	_mat.set_shader_parameter("u_max_acceleration_change", error_limit)
	_mat.set_shader_parameter("u_mouth_a_pos", mouth_a.origin)
	_mat.set_shader_parameter("u_mouth_b_pos", mouth_b.origin)
	_mat.set_shader_parameter("u_mouth_a_x", _mouth_frame(0).x)
	_mat.set_shader_parameter("u_mouth_a_y", _mouth_frame(0).y)
	_mat.set_shader_parameter("u_mouth_a_z", _mouth_frame(0).z)
	_mat.set_shader_parameter("u_mouth_b_x", _mouth_frame(1).x)
	_mat.set_shader_parameter("u_mouth_b_y", _mouth_frame(1).y)
	_mat.set_shader_parameter("u_mouth_b_z", _mouth_frame(1).z)
	if sky != null:
		_mat.set_shader_parameter("u_sky_a", sky)
	if sky_b != null:
		_mat.set_shader_parameter("u_sky_b", sky_b)

## Lens bodies for the tracer: the two mouths.
func _mouth_buffer() -> PackedFloat32Array:
	var result := PackedFloat32Array()
	_append_mouth(result, mouth_a.origin, _mouth_frame(0), connection_for(0, 1),
		1, 1.0, mouth_radius)
	_append_mouth(result, mouth_b.origin, _mouth_frame(1), connection_for(1, 0),
		0, -1.0, mouth_radius)
	return result

## One lens body: center+radius, frame, link and flags.
func _append_mouth(data: PackedFloat32Array, center: Vector3, frame: Basis,
		link: Basis, target: int, side: float, radius: float) -> void:
	_append_vec4(data, center, maxf(radius, 1.0))
	_append_vec4(data, frame.x, 0.0)
	_append_vec4(data, frame.y, 0.0)
	_append_vec4(data, frame.z, 0.0)
	_append_vec4(data, link.x, 0.0)
	_append_vec4(data, link.y, 0.0)
	_append_vec4(data, link.z, 0.0)
	_append_vec4(data, Vector3(float(target), side, 0.0), 0.0)

func _append_vec4(data: PackedFloat32Array, value: Vector3, w: float) -> void:
	data.append(value.x)
	data.append(value.y)
	data.append(value.z)
	data.append(w)

func _mouth_frame(index: int) -> Basis:
	return (mouth_a.basis if index == 0 else mouth_b.basis).orthonormalized()

func _connection_frame() -> Basis:
	return connection.basis.orthonormalized()

## Connection rotation as seen from `source_mouth`; identity for the same mouth.
func connection_for(source_mouth: int, target_mouth: int) -> Basis:
	if source_mouth == target_mouth:
		return Basis.IDENTITY
	var frame := _connection_frame()
	return frame if source_mouth == 0 else frame.inverse()

	return _connection_frame()

## Camera position in both chart embeddings; `self_mouth` picks the active chart.
func set_camera_chart_pair(self_coord: Vector4, other_coord: Vector4,
		self_mouth: int, self_velocity: Vector4 = Vector4.ZERO,
		other_velocity: Vector4 = Vector4.ZERO) -> void:
	camera_self_4d = self_coord
	camera_other_4d = other_coord
	camera_self_velocity_4d = self_velocity
	camera_other_velocity_4d = other_velocity
	active_mouth = 0 if self_mouth == 0 else 1

func set_diagnostic(value: float) -> void:
	diagnostic = clampf(value, 0.0, 2.0)

func material() -> ShaderMaterial:
	return _mat

func tracer() -> Node:
	return _tracer
