## RenderingDevice compute tracer: builds the scene BVH and sky buffers, then
## dispatches one ray per texel on the render thread. The presenter samples the
## result texture directly, so a frame needs no readback or upload.
extends Node
class_name WormholeWorldTracer

const TRACE_SHADER := preload("res://universe/wormhole_world_trace.glsl")
const MAX_TRIANGLES_PER_LEAF := 8
const SCENE_DATA_LAYER := 2
const PARAM_VEC4_COUNT := 17 # must match Params in wormhole_world_trace.glsl

@export var image_size := Vector2i(960, 540)
@export_range(0, 16, 1) var max_portal_depth := 4
@export var enabled := true

var _rd: RenderingDevice
var _shader: RID
var _pipeline: RID
var _output_rid: RID
var _coarse_rid: RID
var _output_texture: Texture2DRD
## Adaptive sampling: one traced ray per 2x2 block, then the rest only where the
## block is not flat. `adaptive_threshold` is the allowed colour spread there.
var adaptive_sampling := true
var adaptive_threshold := 0.035
var _params_rid: RID
var _triangles_rid: RID
var _bvh_rid: RID
var _sky_rid: RID
var _sky_b_rid: RID
var _mouths_rid: RID
var _planets_rid: RID
var _planet_count := 0
var _sun_direction := Vector3(0.35, 0.85, 0.4)
var _sun_color := Color(1.0, 0.96, 0.88)
var _sun_intensity := 3.0
var _sun_angular_radians := 0.035
var _ambient := 0.18
var _uniform_set: RID
var _material: ShaderMaterial
var _camera: Camera3D
var _last_size := Vector2i.ZERO
var _node_count := 0
var _triangle_count := 0
var _sky_size := Vector2i(1, 1)
var _active := false
var _scene_root: Node
var _mouth_bytes := 0
var _frame_serial := 0
var _frame_phase := 0
var _plane_enabled := false
var _plane_normal := Vector3.UP
var _plane_distance := 0.0
var _plane_color_a := Color(0.21, 0.23, 0.27)
var _plane_color_b := Color(0.13, 0.14, 0.17)
var _plane_cell := 2500.0
var _collection_radius := 0.0
var _collection_centers: Array[Vector3] = []

func setup(camera: Camera3D, material: ShaderMaterial) -> bool:
	_camera = camera
	_frame_phase += 1
	_material = material
	if not enabled: # presenter stays unbound until the resources exist
		return false
	_rd = RenderingServer.get_rendering_device()
	if _rd == null:
		push_warning("Unified wormhole tracer requires a RenderingDevice; compatibility/headless keeps the ordinary scene")
		return false

	var shader_file: RDShaderFile = TRACE_SHADER
	var spirv: RDShaderSPIRV = shader_file.get_spirv()
	if spirv == null:
		push_error("Unified wormhole compute shader has no imported SPIR-V; reimport universe/wormhole_world_trace.glsl")
		return false
	_shader = _rd.shader_create_from_spirv(spirv, "wormhole_world_trace")
	if not _shader.is_valid():
		push_error("Unified wormhole compute shader compilation failed\n  %s" \
			% spirv.compile_error_compute)
		return false
	_pipeline = _rd.compute_pipeline_create(_shader)
	if not _pipeline.is_valid():
		push_error("Unified wormhole compute pipeline creation failed")
		return false
	_create_output(image_size)
	# Valid placeholders keep the descriptor set usable while the scene is assembled.
	_set_scene_buffers(PackedFloat32Array(), PackedFloat32Array(), 0, 0)
	_set_sky_buffer(PackedByteArray(), Vector2i.ONE)
	_set_sky_b_buffer(PackedByteArray(), Vector2i.ONE)
	_set_mouth_buffer(PackedFloat32Array())
	_set_planet_buffer(PackedFloat32Array(), 0)
	var dummy_params := PackedFloat32Array()
	for _i in PARAM_VEC4_COUNT:
		_append_vec4(dummy_params, Vector3.ZERO, 0.0)
	_update_or_create_params(dummy_params)
	_active = _uniform_set.is_valid()
	if _material != null and _output_texture != null:
		_material.set_shader_parameter("u_trace_output", _output_texture)
	return _active

func is_active() -> bool:
	return _active

func triangle_count() -> int:
	return _triangle_count

func bvh_node_count() -> int:
	return _node_count

func sky_size() -> Vector2i:
	return _sky_size

## Optional analytic plane: dot(normal, point) = distance, no triangles.
func configure_plane(normal: Vector3, distance: float, color_a: Color,
		color_b: Color, cell: float, enabled: bool) -> void:
	_plane_enabled = enabled
	_plane_normal = normal.normalized() if normal.length_squared() > 0.0 else Vector3.UP
	_plane_distance = distance
	_plane_color_a = color_a
	_plane_color_b = color_b
	_plane_cell = maxf(cell, 1e-3)

## `radius` > 0 keeps only instances within that distance of `centers`, which
## bounds the BVH for a world too large to trace whole.
func configure_scene(root: Node, scene_layer: int = SCENE_DATA_LAYER,
		centers: Array[Vector3] = [], radius: float = 0.0) -> void:
	var started := Time.get_ticks_msec()
	_scene_root = root
	_collection_radius = radius
	_collection_centers = centers
	var records: Array = []
	_collect_meshes(root, scene_layer, records)
	var ordered: Array = []
	var nodes: Array = []
	var leaves: Array = []
	if not records.is_empty():
		var indices: Array = []
		for index in records.size():
			indices.append(index)
		_build_bvh(records, indices, nodes, leaves)
		for index in leaves:
			ordered.append(records[index])
	var triangle_data := PackedFloat32Array()
	for record in ordered:
		var a: Vector3 = record["a"]
		var b: Vector3 = record["b"]
		var c: Vector3 = record["c"]
		var color: Color = record["color"]
		_append_vec4(triangle_data, a, 0.0)
		_append_vec4(triangle_data, b, 0.0)
		_append_vec4(triangle_data, c, 0.0)
		var linear := color.srgb_to_linear()
		_append_vec4(triangle_data, Vector3(linear.r, linear.g, linear.b), 1.0)
	var bvh_data := PackedFloat32Array()
	for node in nodes:
		var minimum: Vector3 = node["minimum"]
		var maximum: Vector3 = node["maximum"]
		_append_vec4(bvh_data, minimum, 0.0)
		_append_vec4(bvh_data, maximum, 0.0)
		bvh_data.append(float(node["left"]))
		bvh_data.append(float(node["right"]))
		bvh_data.append(float(node["first"]))
		bvh_data.append(float(node["count"]))
	_set_scene_buffers(triangle_data, bvh_data, ordered.size(), nodes.size())
	print("[wormhole2] tracer scene triangles=%d bvh_nodes=%d build_ms=%d" % [ordered.size(), nodes.size(), Time.get_ticks_msec() - started])
	_active = _pipeline.is_valid() and _uniform_set.is_valid()

## Packs a sky into a mip chain: level count, then per level (offset, width,
## height), then RGB texels. The shader picks the LOD from this header.
func _pack_sky_with_mips(raw: PackedByteArray, width: int, height: int) -> PackedInt32Array:
	var packed := PackedInt32Array()
	packed.append(0) # level-count placeholder
	var offset := 1
	var cw := width
	var ch := height
	var data := raw
	var level := 0
	while cw >= 1 and ch >= 1 and level < 12:
		packed.append(offset)
		packed.append(cw)
		packed.append(ch)
		var row_bytes := cw * 3
		for y in ch:
			for x in cw:
				var byte_index := y * row_bytes + x * 3
				if byte_index + 2 >= data.size():
					packed.append(0)
				else:
					packed.append(int(data[byte_index]) \
						| (int(data[byte_index + 1]) << 8) \
						| (int(data[byte_index + 2]) << 16))
		offset += cw * ch
		level += 1
		var nw := maxi(cw / 2, 1)
		var nh := maxi(ch / 2, 1)
		if nw == cw and nh == ch:
			break
		var next := PackedByteArray()
		next.resize(nw * nh * 3)
		for y in nh:
			for x in nw:
				var acc := Vector3i.ZERO
				var count := 0
				for oy in 2:
					for ox in 2:
						var sy := y * 2 + oy
						var sx := x * 2 + ox
						if sy >= ch or sx >= cw:
							continue
						var bi := sy * row_bytes + sx * 3
						acc.x += int(data[bi])
						acc.y += int(data[bi + 1])
						acc.z += int(data[bi + 2])
						count += 1
				if count > 0:
					var out_index := (y * nw + x) * 3
					next[out_index] = int(round(acc.x / float(count)))
					next[out_index + 1] = int(round(acc.y / float(count)))
					next[out_index + 2] = int(round(acc.z / float(count)))
		data = next
		cw = nw
		ch = nh
	packed[0] = level
	return packed

func _sky_image(sky: Texture2D) -> Image:
	if sky == null:
		return null
	var image := sky.get_image()
	if image == null or image.is_empty():
		return null
	if image.get_format() != Image.FORMAT_RGB8:
		image = image.duplicate()
		image.convert(Image.FORMAT_RGB8)
	return image

func configure_sky(sky: Texture2D) -> void:
	var image := _sky_image(sky)
	if image == null:
		_set_sky_buffer(PackedByteArray(), Vector2i.ONE)
		return
	var size := Vector2i(image.get_width(), image.get_height())
	var packed := _pack_sky_with_mips(image.get_data(), size.x, size.y)
	_set_sky_buffer(packed.to_byte_array(), size)

func configure_sky_b(sky_b: Texture2D) -> void:
	var image := _sky_image(sky_b)
	if image == null:
		_set_sky_b_buffer(PackedByteArray(), Vector2i.ONE)
		return
	var size := Vector2i(image.get_width(), image.get_height())
	var packed := _pack_sky_with_mips(image.get_data(), size.x, size.y)
	_set_sky_b_buffer(packed.to_byte_array(), size)

func configure_mouths(mouth_data: PackedFloat32Array) -> void:
	_set_mouth_buffer(mouth_data)
	_active = _pipeline.is_valid() and _uniform_set.is_valid()

## Analytic spheres: four vec4 per planet (center, colours, grid, flags).
func configure_planets(data: PackedFloat32Array, count: int) -> void:
	_set_planet_buffer(data, count)

## One sun for the whole scene: direction, angular radius, colour, ambient.
func configure_sun(direction: Vector3, color: Color, intensity: float,
		angular_radians: float, ambient: float) -> void:
	_sun_direction = direction.normalized() if direction.length_squared() > 0.0 else Vector3.UP
	_sun_color = color
	_sun_intensity = maxf(intensity, 0.0)
	_sun_angular_radians = maxf(angular_radians, 0.0)
	_ambient = clampf(ambient, 0.0, 1.0)

func sync(camera: Camera3D, mouth_data: PackedFloat32Array,
		escape_radius: float, steps: int, max_precision_radius: float,
		max_acceleration_change: float, surface_clearance: float,
		epsilon: float, diagnostic: float = 0.0,
		step_scale: float = 1.0) -> void:
	if not _active or camera == null:
		return
	_camera = camera
	var basis := camera.global_transform.basis.orthonormalized() # -Z is forward
	var viewport_size := camera.get_viewport().get_visible_rect().size
	var aspect := 1.0
	if viewport_size.y > 0.0:
		aspect = viewport_size.x / viewport_size.y
	# std140: build whole vec4 records, or every later field shifts.
	var params := PackedFloat32Array()
	_append_vec4(params, camera.global_position, 180.0) # p(0)
	_append_vec4(params, basis.x, 0.0) # p(1)
	_append_vec4(params, basis.y, 0.0) # p(2)
	_append_vec4(params, -basis.z, 0.0) # p(3)
	var viewport_params: Vector3 = Vector3(
		float(max(image_size.x, 1)),
		float(max(image_size.y, 1)),
		tan(deg_to_rad(camera.fov) * 0.5)
	)
	_append_vec4(params, viewport_params, aspect) # p(4)
	var mouth_params: Vector3 = Vector3(
		float(mouth_data.size() / 32), # 8 vec4 per lens body
		float(clampi(max_portal_depth, 0, 16)),
		clampf(escape_radius, 2.0, 64.0)
	)
	_append_vec4(params, mouth_params, maxf(surface_clearance, 0.0)) # p(5)
	var integration_params: Vector3 = Vector3(
		float(clampi(steps, 1, 4096)),
		maxf(epsilon, 1e-4),
		maxf(max_precision_radius, 1.0)
	)
	_append_vec4(params, integration_params, maxf(max_acceleration_change, 1e-7)) # p(6)
	var scene_params: Vector3 = Vector3(
		float(max(_sky_size.x, 1)),
		float(max(_sky_size.y, 1)),
		float(_node_count)
	)
	_append_vec4(params, scene_params, float(_triangle_count)) # p(7)
	_append_vec4(params, Vector3(diagnostic, 0.0, 0.0), 0.0) # p(8): diagnostic only
	_append_vec4(params, Vector3(clampf(step_scale, 0.25, 16.0), 0.0, 0.0), 0.0) # p(9): step scale
	_append_vec4(params, _plane_normal, _plane_distance) # p(10)
	var plane_a := _plane_color_a.srgb_to_linear()
	var plane_b := _plane_color_b.srgb_to_linear()
	_append_vec4(params, Vector3(plane_a.r, plane_a.g, plane_a.b), _plane_cell) # p(11)
	_append_vec4(params, Vector3(plane_b.r, plane_b.g, plane_b.b),
		1.0 if _plane_enabled else 0.0) # p(12)
	# p(13): pass flag (0 coarse, 1 refine, 2 single pass) and the flat threshold
	_append_vec4(params, Vector3(2.0 if not adaptive_sampling else 0.0,
		adaptive_threshold, 0.0), 0.0)
	_append_vec4(params, _sun_direction, _sun_angular_radians) # p(14)
	var sun := _sun_color.srgb_to_linear()
	_append_vec4(params, Vector3(sun.r, sun.g, sun.b) * _sun_intensity, _ambient) # p(15)
	_append_vec4(params, Vector3(float(_planet_count), 0.0, 0.0), 0.0) # p(16)
	# Buffers and dispatch go to the render thread in one call: a main-thread
	# update on a buffer the GPU may still read stalls the device.
	var mouth_bytes := mouth_data.to_byte_array()
	_frame_phase += 1
	var started := Time.get_ticks_usec()
	RenderingServer.call_on_render_thread(_dispatch_threaded.bind(params, mouth_bytes))
	if OS.get_environment("WH2_TIMING") == "1" and _frame_phase < 40:
		print("[tracer] frame=%d render_thread_call_us=%d" % [
			_frame_phase, Time.get_ticks_usec() - started])

func _dispatch_threaded(params: PackedFloat32Array, mouth_bytes: PackedByteArray) -> void:
	if not _active or not _uniform_set.is_valid():
		return
	if image_size != _last_size: # auto_trace or a window resize
		_create_output(image_size)
	_update_or_create_params(params)
	_update_mouth_bytes(mouth_bytes)
	var full_x := maxi(image_size.x, 1)
	var full_y := maxi(image_size.y, 1)
	var groups_x := ceili(float(full_x) / 8.0)
	var groups_y := ceili(float(full_y) / 8.0)
	var list := _rd.compute_list_begin()
	_rd.compute_list_bind_compute_pipeline(list, _pipeline)
	_rd.compute_list_bind_uniform_set(list, _uniform_set, 0)
	if not adaptive_sampling:
		_rd.compute_list_dispatch(list, groups_x, groups_y, 1)
		_rd.compute_list_end()
		_frame_serial += 1
		return
	_rd.compute_list_dispatch(list, ceili(float((full_x + 1) / 2) / 8.0),
		ceili(float((full_y + 1) / 2) / 8.0), 1)
	_rd.compute_list_end()
	# The refine pass shares this descriptor set, so only the pass flag changes.
	_rd.buffer_update(_params_rid, 13 * 16, 16,
		PackedFloat32Array([1.0, adaptive_threshold, 0.0, 0.0]).to_byte_array())
	var refine := _rd.compute_list_begin()
	_rd.compute_list_bind_compute_pipeline(refine, _pipeline)
	_rd.compute_list_bind_uniform_set(refine, _uniform_set, 0)
	_rd.compute_list_dispatch(refine, groups_x, groups_y, 1)
	_rd.compute_list_end()
	_frame_serial += 1
	if OS.get_environment("WH2_TIMING") == "1" and _frame_serial < 8:
		print("[tracer] frame=%d queued on render thread" % _frame_serial)

func _create_output(size: Vector2i) -> void:
	_free_uniform_set()
	if _rd == null:
		return
	_free_rid(_output_rid)
	var format := RDTextureFormat.new()
	format.width = max(size.x, 1)
	format.height = max(size.y, 1)
	format.depth = 1
	format.array_layers = 1
	format.mipmaps = 1
	format.texture_type = RenderingDevice.TEXTURE_TYPE_2D
	format.samples = RenderingDevice.TEXTURE_SAMPLES_1
	format.format = RenderingDevice.DATA_FORMAT_R8G8B8A8_UNORM # holds sRGB-encoded colour; the presenter decodes
	format.usage_bits = RenderingDevice.TEXTURE_USAGE_STORAGE_BIT \
		| RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT \
		| RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT
	_output_rid = _rd.texture_create(format, RDTextureView.new(), [])
	_free_rid(_coarse_rid)
	format.width = (max(size.x, 1) + 1) / 2
	format.height = (max(size.y, 1) + 1) / 2
	_coarse_rid = _rd.texture_create(format, RDTextureView.new(), [])
	_last_size = size
	if _output_texture == null: # the presenter samples this RID directly
		_output_texture = Texture2DRD.new()
	_output_texture.texture_rd_rid = _output_rid
	_rebuild_uniform_set()

func _set_scene_buffers(triangle_data: PackedFloat32Array,
		bvh_data: PackedFloat32Array, triangle_count: int, node_count: int) -> void:
	var safe_triangles := triangle_data
	if safe_triangles.is_empty(): # dummy: node_count=0 prevents any read
		safe_triangles = PackedFloat32Array([
			0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 1.0])
	var safe_bvh := bvh_data
	if safe_bvh.is_empty(): # one node, three vec4: matches the shader stride
		safe_bvh = PackedFloat32Array([
			0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 0.0,
			0.0, 0.0, 0.0, 0.0])
	_triangles_rid = _recreate_buffer(_triangles_rid, safe_triangles.to_byte_array())
	_bvh_rid = _recreate_buffer(_bvh_rid, safe_bvh.to_byte_array())
	_triangle_count = triangle_count
	_node_count = node_count
	_rebuild_uniform_set()

func _set_sky_buffer(bytes: PackedByteArray, size: Vector2i) -> void:
	var safe_bytes := bytes
	if safe_bytes.is_empty():
		safe_bytes = PackedByteArray([0, 0, 0, 0, 0, 0, 0, 0])
	_sky_rid = _recreate_buffer(_sky_rid, safe_bytes)
	_sky_size = Vector2i(max(size.x, 1), max(size.y, 1))
	_rebuild_uniform_set()

func _set_sky_b_buffer(bytes: PackedByteArray, size: Vector2i) -> void:
	var safe_bytes := bytes
	if safe_bytes.is_empty():
		safe_bytes = PackedByteArray([0, 0, 0, 0, 0, 0, 0, 0])
	_sky_b_rid = _recreate_buffer(_sky_b_rid, safe_bytes)
	_rebuild_uniform_set()

func _set_planet_buffer(data: PackedFloat32Array, count: int) -> void:
	_planet_count = count
	_planets_rid = _recreate_buffer(_planets_rid, data.to_byte_array())
	_rebuild_uniform_set()

func _set_mouth_buffer(data: PackedFloat32Array) -> void:
	var safe_data := data
	if safe_data.is_empty(): # one disabled mouth, until a real buffer arrives
		for _i in 8:
			_append_vec4(safe_data, Vector3.ZERO, 0.0)
	var bytes := safe_data.to_byte_array()
	if _mouths_rid.is_valid() and _mouth_bytes == bytes.size(): # same size: in place
		_update_buffer(_mouths_rid, bytes)
		return
	_mouth_bytes = bytes.size()
	_mouths_rid = _recreate_buffer(_mouths_rid, bytes)
	_rebuild_uniform_set()

## Mouth buffer update on the render thread; same size updates in place.
func _update_mouth_bytes(bytes: PackedByteArray) -> void:
	if _rd == null:
		return
	var safe := bytes
	if safe.is_empty():
		safe = PackedByteArray([0, 0, 0, 0])
	if _mouths_rid.is_valid() and _mouth_bytes == safe.size():
		_update_buffer(_mouths_rid, safe)
		return
	_mouth_bytes = safe.size()
	_mouths_rid = _recreate_buffer(_mouths_rid, safe)
	_rebuild_uniform_set()

func _update_or_create_params(data: PackedFloat32Array) -> void:
	var bytes := data.to_byte_array()
	if _params_rid.is_valid():
		_update_buffer(_params_rid, bytes)
	else:
		_params_rid = _rd.uniform_buffer_create(bytes.size(), bytes)
		_rebuild_uniform_set()

## Replaces one storage buffer and returns the new RID. Callers assign it: two
## invalid RIDs compare equal, so the slot cannot be identified from its value.
func _recreate_buffer(current: RID, bytes: PackedByteArray) -> RID:
	# Storage buffers cannot be zero-sized on all Vulkan drivers.
	if _rd == null:
		return current
	_free_uniform_set()
	_free_rid(current)
	var safe_bytes := bytes if not bytes.is_empty() else PackedByteArray([0, 0, 0, 0])
	return _rd.storage_buffer_create(safe_bytes.size(), safe_bytes)

func _update_buffer(buffer: RID, bytes: PackedByteArray) -> void:
	if not buffer.is_valid() or bytes.is_empty():
		return
	_rd.buffer_update(buffer, 0, bytes.size(), bytes)

func _rebuild_uniform_set() -> void:
	if (not _shader.is_valid() or not _output_rid.is_valid()
			or not _params_rid.is_valid()
			or not _triangles_rid.is_valid() or not _bvh_rid.is_valid()
			or not _sky_rid.is_valid() or not _sky_b_rid.is_valid()
			or not _mouths_rid.is_valid() or not _coarse_rid.is_valid()
			or not _planets_rid.is_valid()):
		return
	_free_uniform_set()
	var uniforms: Array[RDUniform] = []
	uniforms.append(_make_uniform(RenderingDevice.UNIFORM_TYPE_IMAGE, 0, _output_rid))
	uniforms.append(_make_uniform(RenderingDevice.UNIFORM_TYPE_UNIFORM_BUFFER, 1, _params_rid))
	uniforms.append(_make_uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, 2, _triangles_rid))
	uniforms.append(_make_uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, 3, _bvh_rid))
	uniforms.append(_make_uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, 4, _sky_rid))
	uniforms.append(_make_uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, 5, _mouths_rid))
	uniforms.append(_make_uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, 6, _sky_b_rid))
	uniforms.append(_make_uniform(RenderingDevice.UNIFORM_TYPE_IMAGE, 7, _coarse_rid))
	uniforms.append(_make_uniform(RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER, 8, _planets_rid))
	_uniform_set = _rd.uniform_set_create(uniforms, _shader, 0)

func _make_uniform(uniform_type: int, binding: int, resource: RID) -> RDUniform:
	var uniform := RDUniform.new()
	uniform.uniform_type = uniform_type
	uniform.binding = binding
	uniform.add_id(resource)
	return uniform

func _free_uniform_set() -> void:
	if (_rd != null and _uniform_set.is_valid()
			and _rd.uniform_set_is_valid(_uniform_set)):
		_rd.free_rid(_uniform_set)
	_uniform_set = RID()

func _free_rid(rid: RID) -> void:
	if _rd != null and rid.is_valid():
		_rd.free_rid(rid)

func _append_vec4(array: PackedFloat32Array, value: Vector3, w: float) -> void:
	array.append(value.x)
	array.append(value.y)
	array.append(value.z)
	array.append(w)

func _collect_meshes(node: Node, scene_layer: int, records: Array) -> void:
	if node is MeshInstance3D:
		var instance := node as MeshInstance3D
		# Only the scene layer and the default layer hold world geometry; the
		# presenter quad and visual markers sit on their own layers.
		var scene_bit := 1 << maxi(scene_layer - 1, 0)
		if (instance.layers & (scene_bit | 1)) != 0 and instance.mesh != null \
				and _inside_work_set(instance):
			_collect_instance_triangles(instance, records)
	for child in node.get_children():
		_collect_meshes(child, scene_layer, records)

func _inside_work_set(instance: MeshInstance3D) -> bool:
	if _collection_radius <= 0.0 or _collection_centers.is_empty():
		return true
	var center := instance.global_transform * instance.get_aabb().get_center()
	for origin in _collection_centers:
		if center.distance_to(origin) <= _collection_radius:
			return true
	return false

func _collect_instance_triangles(instance: MeshInstance3D, records: Array) -> void:
	var mesh := instance.mesh
	for surface in mesh.get_surface_count():
		var arrays: Array = mesh.surface_get_arrays(surface)
		if arrays.is_empty() or arrays[Mesh.ARRAY_VERTEX] == null:
			continue
		var vertices: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
		if vertices.size() < 3:
			continue
		var indices: PackedInt32Array = PackedInt32Array()
		if arrays[Mesh.ARRAY_INDEX] != null:
			indices = arrays[Mesh.ARRAY_INDEX]
		var color := _surface_color(instance, surface)
		if indices.is_empty():
			for base in range(0, vertices.size() - 2, 3):
				_add_triangle_record(instance.global_transform * vertices[base],
					instance.global_transform * vertices[base + 1],
					instance.global_transform * vertices[base + 2], color, records)
		else:
			for base in range(0, indices.size() - 2, 3):
				var ia := indices[base]
				var ib := indices[base + 1]
				var ic := indices[base + 2]
				if ia < 0 or ib < 0 or ic < 0 \
						or ia >= vertices.size() or ib >= vertices.size() or ic >= vertices.size():
					continue
				_add_triangle_record(instance.global_transform * vertices[ia],
					instance.global_transform * vertices[ib],
					instance.global_transform * vertices[ic], color, records)

func _surface_color(instance: MeshInstance3D, surface: int) -> Color:
	var material := instance.get_active_material(surface)
	if material is BaseMaterial3D:
		var base: Color = material.albedo_color
		var emission: Color = material.emission
		if material.emission_enabled:
			base += emission * material.emission_energy_multiplier
		return base
	return Color.WHITE

func _add_triangle_record(a: Vector3, b: Vector3, c: Vector3,
		color: Color, records: Array) -> void:
	var minimum := a.min(b).min(c)
	var maximum := a.max(b).max(c)
	records.append({
		"a": a,
		"b": b,
		"c": c,
		"color": color,
		"minimum": minimum,
		"maximum": maximum,
		"centroid": (a + b + c) / 3.0,
	})

func _build_bvh(records: Array, indices: Array, nodes: Array,
		leaves: Array) -> int:
	var node_index := nodes.size()
	nodes.append({})
	var minimum := Vector3(INF, INF, INF)
	var maximum := Vector3(-INF, -INF, -INF)
	var centroid_min := Vector3(INF, INF, INF)
	var centroid_max := Vector3(-INF, -INF, -INF)
	for index in indices:
		var record: Dictionary = records[index]
		minimum = minimum.min(record["minimum"])
		maximum = maximum.max(record["maximum"])
		centroid_min = centroid_min.min(record["centroid"])
		centroid_max = centroid_max.max(record["centroid"])
	if indices.size() <= MAX_TRIANGLES_PER_LEAF:
		var first := leaves.size()
		for index in indices:
			leaves.append(index)
		nodes[node_index] = {
			"minimum": minimum,
			"maximum": maximum,
			"left": -1,
			"right": -1,
			"first": first,
			"count": indices.size(),
		}
		return node_index
	var extent := centroid_max - centroid_min
	var axis := 0
	if extent.y > extent.x and extent.y >= extent.z:
		axis = 1
	elif extent.z > extent.x and extent.z > extent.y:
		axis = 2
	indices.sort_custom(func(left_index: int, right_index: int) -> bool:
		return records[left_index]["centroid"][axis] \
			< records[right_index]["centroid"][axis])
	var middle := indices.size() / 2
	var left_indices: Array = indices.slice(0, middle)
	var right_indices: Array = indices.slice(middle)
	var left := _build_bvh(records, left_indices, nodes, leaves)
	var right := _build_bvh(records, right_indices, nodes, leaves)
	nodes[node_index] = {
		"minimum": minimum,
		"maximum": maximum,
		"left": left,
		"right": right,
		"first": 0,
		"count": 0,
	}
	return node_index

func _exit_tree() -> void:
	if _rd == null:
		return
	if _material != null:
		_material.set_shader_parameter("u_trace_output", null) # sampler goes first
	RenderingServer.call_on_render_thread(_release_resources) # device owner thread

func _release_resources() -> void:
	_free_uniform_set()
	_free_rid(_params_rid)
	_free_rid(_triangles_rid)
	_free_rid(_bvh_rid)
	_free_rid(_sky_rid)
	_free_rid(_sky_b_rid)
	_free_rid(_mouths_rid)
	_free_rid(_planets_rid)
	_free_rid(_pipeline)
	_free_rid(_shader)
	_free_rid(_output_rid)
	_free_rid(_coarse_rid)
	_params_rid = RID()
	_triangles_rid = RID()
	_bvh_rid = RID()
	_sky_rid = RID()
	_sky_b_rid = RID()
	_mouths_rid = RID()
	_planets_rid = RID()
	_pipeline = RID()
	_shader = RID()
	_output_rid = RID()
	_coarse_rid = RID()
