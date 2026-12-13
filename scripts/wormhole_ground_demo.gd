## Two connected mouths on two planets:
## keyboard flight and throat crossing checks on a scene made of analytic bodies.
extends Node3D

const VISUAL_LAYER := 3 # marker layer drawn by the camera but never traced

@export var seed_val := 20260819
@export var start_speed := 1500.0
@export var start_pos := Vector3(3000.0, 700.0, -500.0)
@export var start_aim := Vector3(0.0, 1500.0, 0.0)
@export var seam_clearance := 4.0 # clearance kept from the mouth sphere after a crossing
@export var mouth_surface_direction_a := Vector3(0.62, 0.55, 0.56) # planet A, unit normal
@export var mouth_surface_direction_b := Vector3(0.62, 0.55, 0.56) # planet B, same world side: the view through the mouth lands on its ground
@export var mouth_clearance_radii := 1.8 # mouth centre height above the surface, in mouth radii
@export var camera_clearance_radii := 8.0 # camera height above the surface, in mouth radii

var _speed := 1500.0
var _yaw := 0.0
var _pitch := 0.0
var _active_mouth := 0
var _camera_self_4d := Vector4.ZERO
var _camera_other_4d := Vector4.ZERO
var _camera_self_velocity_4d := Vector4.ZERO
var _camera_other_velocity_4d := Vector4.ZERO
var _camera_velocity_world := Vector3.ZERO
var _coordinate_time := 0.0
var _crossings := 0
var _world_environment: WorldEnvironment
var _sky: Texture2D # the single world sky; a crossing never swaps it
var _sky_b: Texture2D # second sky, used by night mode only
var _debug_label: Label
var _fps_label: Label
var _flip_connection := false
var _shot_file := ""
var _shot_frame := -1
var _frame := 0
var _cli_position := Vector3.ZERO
var _cli_aim := Vector3.ZERO
var _has_cli_position := false
var _has_cli_aim := false
var _flat_sky := false
var _night_sky := false
var _diagnostic_from_cli := false
var _fly_speed := 0.0
var _fly_frames := 0
var _fly_count := 0
var _fly_capture_every := 8
var _rotate_test_deg := 0.0
var _rotate_test_frame := -1
var _delta_sum := 0.0
var _delta_n := 0

@onready var _camera: Camera3D = $Camera
@onready var _lens = $Camera/Lens

func _build_basis() -> void:
	var forward := Vector3(
		-cos(_pitch) * sin(_yaw),
		sin(_pitch),
		-cos(_pitch) * cos(_yaw)).normalized()
	var right := Vector3(cos(_yaw), 0.0, -sin(_yaw)).normalized()
	var up := right.cross(forward).normalized()
	_camera.global_transform.basis = Basis(right, up, -forward)

func _aim_at(target: Vector3) -> void:
	var direction := (target - _camera.global_position).normalized()
	_yaw = atan2(-direction.x, -direction.z)
	_pitch = asin(clampf(direction.y, -1.0, 1.0))
	_build_basis()

func _apply_connection() -> void:
	if _flip_connection:
		var axis_ab2: Vector3 = (_lens.mouth_b.origin - _lens.mouth_a.origin).normalized()
		var up_axis: Vector3 = Vector3.UP - axis_ab2 * axis_ab2.dot(Vector3.UP)
		if up_axis.length_squared() < 1e-6:
			up_axis = axis_ab2.cross(Vector3.RIGHT)
			if up_axis.length_squared() < 1e-6:
				up_axis = axis_ab2.cross(Vector3.FORWARD)
		up_axis = up_axis.normalized()
		_lens.connection = Transform3D(Basis(Quaternion(up_axis, PI)), Vector3.ZERO)
	else:
		_lens.connection = Transform3D.IDENTITY
	print("[wormhole2] connection: %s — press F4 to toggle" % (
		"flipped (straight-through transit)" if _flip_connection else "identity (back-to-back)"))

func _parse_cli_args() -> void:
	for argument in OS.get_cmdline_user_args():
		if argument.begins_with("--shot="):
			_shot_file = argument.get_slice("=", 1)
		elif argument.begins_with("--shot_frame="):
			_shot_frame = maxi(int(argument.get_slice("=", 1)), 2)
		elif argument.begins_with("--pos="):
			var pos_parts := argument.get_slice("=", 1).split(",")
			if pos_parts.size() >= 3:
				_cli_position = Vector3(float(pos_parts[0]), float(pos_parts[1]), float(pos_parts[2]))
				_has_cli_position = true
		elif argument.begins_with("--aim="):
			var aim_parts := argument.get_slice("=", 1).split(",")
			if aim_parts.size() >= 3:
				_cli_aim = Vector3(float(aim_parts[0]), float(aim_parts[1]), float(aim_parts[2]))
				_has_cli_aim = true
		elif argument == "--flat_sky":
			_flat_sky = true
		elif argument == "--night_sky":
			_night_sky = true
		elif argument.begins_with("--speed="):
			start_speed = maxf(float(argument.get_slice("=", 1)), 30.0)
		elif argument.begins_with("--steps="):
			_lens.steps = clampi(int(argument.get_slice("=", 1)), 1, 4096)
		elif argument.begins_with("--trace="):
			var trace_arg := argument.get_slice("=", 1)
			if trace_arg == "auto":
				_lens.auto_trace = true
			else:
				_lens.auto_trace = false
				var size_parts := trace_arg.split("x")
				if size_parts.size() >= 2:
					_lens.trace_size = Vector2i(
						maxi(int(size_parts[0]), 64),
						maxi(int(size_parts[1]), 64))
		elif argument.begins_with("--escape="):
			_lens.lens_range = maxf(float(argument.get_slice("=", 1)), 2.0)
		elif argument == "--no-adaptive":
			_lens.adaptive_sampling = false
		elif argument.begins_with("--adaptive="):
			_lens.adaptive_threshold = maxf(float(argument.get_slice("=", 1)), 0.0)
		elif argument.begins_with("--error="):
			_lens.error_limit = maxf(float(argument.get_slice("=", 1)), 1e-6)
		elif argument.begins_with("--radius="):
			_lens.collection_radius = maxf(float(argument.get_slice("=", 1)), 0.0)
		elif argument.begins_with("--step_scale="):
			_lens.step_scale = clampf(float(argument.get_slice("=", 1)), 0.25, 16.0)
		elif argument.begins_with("--rotate_test="):
			var rotate_parts := argument.get_slice("=", 1).split(",")
			_rotate_test_deg = float(rotate_parts[0])
			if rotate_parts.size() > 1:
				_rotate_test_frame = maxi(int(rotate_parts[1]), 2)
		elif argument.begins_with("--diagnostic="):
			_lens.diagnostic = clampf(float(argument.get_slice("=", 1)), 0.0, 2.0)
			_diagnostic_from_cli = true
		elif argument.begins_with("--fly="):
			var fly_parts := argument.get_slice("=", 1).split(",")
			_fly_speed = maxf(float(fly_parts[0]), 30.0)
			if fly_parts.size() > 1:
				_fly_frames = maxi(int(fly_parts[1]), 2)
			if fly_parts.size() > 2:
				_fly_capture_every = maxi(int(fly_parts[2]), 1)

func _ready() -> void:
	_parse_cli_args()
	if _flat_sky:
		var flat := Image.create(512, 256, false, Image.FORMAT_RGB8)
		flat.fill(Color(0.23, 0.41, 0.67))
		_sky = ImageTexture.create_from_image(flat)
		_sky_b = _sky
	elif _night_sky:
		_sky = SkyTexture.render_equirect(seed_val)
		_sky_b = SkyTexture.render_equirect(seed_val ^ 0x5D5E5F)
	else:
		# One sky for both charts: a crossing must not change the background.
		_sky = SkyTexture.render_day_sky()
		_sky_b = _sky

	# The lens reads this PanoramaSkyMaterial when its own sky is unset.
	_world_environment = WorldEnvironment.new()
	var environment := Environment.new()
	var sky_material := PanoramaSkyMaterial.new()
	sky_material.panorama = _sky
	var sky := Sky.new()
	sky.sky_material = sky_material
	environment.sky = sky
	environment.background_mode = Environment.BG_SKY
	environment.ambient_light_energy = 0.0
	environment.tonemap_mode = Environment.TONE_MAPPER_LINEAR
	environment.glow_enabled = false
	_world_environment.environment = environment
	add_child(_world_environment)

	_place_mouths_on_planets()

	_lens.sky = _sky
	_lens.sky_b = _sky_b
	if not _diagnostic_from_cli:
		_lens.set_diagnostic(0.0)
	print("[wormhole2] diagnostic mode %s" % ("CLI=%d" % int(_lens.diagnostic) if _diagnostic_from_cli else "OFF — press F3 to toggle"))

	_camera.current = true
	_camera.cull_mask = 1 | 2 | (1 << (VISUAL_LAYER - 1))
	_camera.global_position = start_pos
	_aim_at(_lens.mouth_a.origin)
	_aim_at(start_aim)
	if _has_cli_position:
		_camera.global_position = _cli_position
	if _has_cli_aim:
		_aim_at(_cli_aim)
	_apply_connection()
	# The lens auto-starts on ready with the viewport camera; per-frame sync is in _process.
	_speed = maxf(start_speed, 30.0)
	_sync_camera_chart_pair()

	var canvas := CanvasLayer.new()
	_debug_label = Label.new()
	_debug_label.add_theme_color_override("font_color", Color(0.70, 1.0, 0.80))
	_debug_label.add_theme_font_size_override("font_size", 16)
	_debug_label.position = Vector2(14.0, 12.0)
	canvas.add_child(_debug_label)
	_fps_label = Label.new() # frame-rate readout, top right
	_fps_label.add_theme_color_override("font_color", Color(0.70, 1.0, 0.80))
	_fps_label.add_theme_color_override("font_outline_color", Color(0.05, 0.08, 0.07, 0.85))
	_fps_label.add_theme_constant_override("outline_size", 4)
	_fps_label.add_theme_font_size_override("font_size", 16)
	_fps_label.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
	_fps_label.anchor_left = 1.0
	_fps_label.anchor_right = 1.0
	_fps_label.offset_left = -260.0
	_fps_label.offset_right = -14.0
	_fps_label.offset_top = 12.0
	_fps_label.offset_bottom = 36.0
	canvas.add_child(_fps_label)
	add_child(canvas)
	_update_debug_label()

## Each mouth sits on a planet surface, high enough that the mouth ball never
## reaches the ground. The camera starts above mouth A and looks at it.
func _place_mouths_on_planets() -> void:
	var planet_a: PlanetBody = $PlanetA
	var planet_b: PlanetBody = $PlanetB
	var radius := float(_lens.mouth_radius)
	var direction_a := mouth_surface_direction_a.normalized()
	var direction_b := mouth_surface_direction_b.normalized()
	var ground_a := planet_a.surface_point(direction_a)
	var ground_b := planet_b.surface_point(direction_b)
	_lens.mouth_a = Transform3D(Basis(), ground_a + direction_a * radius * mouth_clearance_radii)
	_lens.mouth_b = Transform3D(Basis(), ground_b + direction_b * radius * mouth_clearance_radii)
	start_pos = ground_a + direction_a * radius * camera_clearance_radii
	print("[wormhole2] mouths on planets: A=%s B=%s ground gap=%.0f" % [
		_lens.mouth_a.origin, _lens.mouth_b.origin, radius * (mouth_clearance_radii - 1.0)])

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseMotion and Input.mouse_mode == Input.MOUSE_MODE_CAPTURED:
		_yaw -= event.relative.x * 0.002
		_pitch -= event.relative.y * 0.002
		_pitch = clampf(_pitch, -1.45, 1.45)
		_build_basis()
		get_viewport().set_input_as_handled()
	elif event is InputEventKey and event.pressed and event.keycode == KEY_F3:
		var next_diagnostic := fmod(_lens.diagnostic + 1.0, 3.0)
		_lens.set_diagnostic(next_diagnostic)
		match int(next_diagnostic):
			0: print("[wormhole2] diagnostic OFF")
			1: print("[wormhole2] diagnostic ON")
			2: print("[wormhole2] bhat^2 heatmap ON — cyan=crossed, red/yellow=same-side")
	elif event is InputEventKey and event.pressed and event.keycode == KEY_F4:
		_flip_connection = not _flip_connection
		_apply_connection()
	elif event.is_action_pressed(&"ui_cancel"):
		if Input.mouse_mode == Input.MOUSE_MODE_CAPTURED:
			Input.mouse_mode = Input.MOUSE_MODE_VISIBLE
		else:
			Input.mouse_mode = Input.MOUSE_MODE_CAPTURED
	elif event is InputEventMouseButton and event.pressed:
		match event.button_index:
			MOUSE_BUTTON_LEFT:
				Input.mouse_mode = Input.MOUSE_MODE_CAPTURED
			MOUSE_BUTTON_WHEEL_UP:
				_speed *= 1.25
			MOUSE_BUTTON_WHEEL_DOWN:
				_speed = maxf(_speed * 0.8, 30.0)

func _process(delta: float) -> void:
	_frame += 1
	_coordinate_time += delta
	if OS.get_environment("WH2_TIMING") == "1": # one report per 60 frames; a print per frame distorts timing
		_delta_sum += delta * 1000.0
		_delta_n += 1
		if _delta_n >= 60:
			print("[demo] frames=%d avg_ms=%.2f fps=%.1f" % [
				_delta_n, _delta_sum / _delta_n, 1000.0 * _delta_n / _delta_sum])
			_delta_n = 0
			_delta_sum = 0.0
	# Input.get_axis(negative, positive): the first action gives -1.
	var input := Vector3(
		Input.get_axis(&"move_left", &"move_right"),
		Input.get_axis(&"move_down", &"move_up"),
		Input.get_axis(&"move_forward", &"move_back"))
	var previous := _camera.global_position
	if _fly_speed > 0.0:
		_camera.global_position += _camera.global_transform.basis \
			* Vector3.FORWARD * _fly_speed * delta
		_camera_velocity_world = (_camera.global_position - previous) / maxf(delta, 1e-6)
		_fly_count += 1
		if _fly_capture_every > 0 and _fly_count % _fly_capture_every == 0:
			await _fly_save_frame(_fly_count)
		if _fly_frames > 0 and _fly_count >= _fly_frames:
			get_tree().quit(0)
	elif input.length_squared() > 0.01:
		_camera.global_position += _camera.global_transform.basis \
			* input.normalized() * _speed * delta
		_camera_velocity_world = (_camera.global_position - previous) / maxf(delta, 1e-6)
	else:
		_camera_velocity_world = Vector3.ZERO

	var crossing := _first_crossing(previous, _camera.global_position)
	if not crossing.is_empty():
		crossing["previous"] = previous
		_apply_crossing(crossing)
	# Reprojection check: turn the camera by DEG at one frame, with no reset.
	if _rotate_test_frame >= 0 and _frame == _rotate_test_frame:
		_yaw += deg_to_rad(_rotate_test_deg)
		_build_basis()
		print("[wormhole2] rotate_test: yaw += %.1f deg at frame %d" % [_rotate_test_deg, _frame])
	_sync_camera_chart_pair()
	_lens.sync(_camera)
	_update_debug_label()
	if _shot_frame >= 0 and _frame == _shot_frame:
		_capture_shot()

func _fly_save_frame(frame: int) -> void:
	await RenderingServer.frame_post_draw
	var image := get_viewport().get_texture().get_image()
	var path := "res://shots/ground_fly_%05d.png" % frame
	DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path(path.get_base_dir()))
	var result := image.save_png(path)
	print("[wormhole2] fly f=%d mouth=%s self_l=%+.3f pos=%s result=%s" % [
		frame, "A" if _active_mouth == 0 else "B",
		_camera_self_4d.y, _camera.global_position, result])

func _capture_shot() -> void:
	if _shot_file.is_empty():
		return
	await RenderingServer.frame_post_draw
	var image := get_viewport().get_texture().get_image()
	var path := _shot_file
	if not path.begins_with("res://"):
		path = "res://shots/" + path
	DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path(path.get_base_dir()))
	var result := image.save_png(path)
	print("[wormhole2] shot %s result=%s size=%s" % [path, result, image.get_size()])
	get_tree().quit(0)

func _portal_center(index: int) -> Vector3:
	return _lens.mouth_a.origin if index == 0 else _lens.mouth_b.origin

func _portal_basis(index: int) -> Basis:
	return (_lens.mouth_a.basis if index == 0 else _lens.mouth_b.basis).orthonormalized()

## Camera event in both charts; the other chart comes from the connection.
func _sync_camera_chart_pair() -> void:
	var self_index := _active_mouth
	var other_index := 1 - self_index
	var self_center := _portal_center(self_index)
	var self_basis := _portal_basis(self_index)
	var self_side := 1.0 if self_index == 0 else -1.0
	var pair := WormholeMath.chart_pair_from_world(
		_camera.global_position,
		self_center,
		self_basis,
		_lens.mouth_radius,
		self_side,
		self_index,
		other_index,
		_lens.connection_for(self_index, other_index),
		_coordinate_time)
	_camera_self_4d = pair["self"]
	_camera_other_4d = pair["other"]
	var velocity_pair := WormholeMath.chart_velocity_pair_from_world(
		_camera.global_position,
		_camera_velocity_world,
		self_center,
		self_basis,
		_lens.mouth_radius,
		self_side,
		self_index,
		other_index,
		_lens.connection_for(self_index, other_index))
	_camera_self_velocity_4d = velocity_pair["self"]
	_camera_other_velocity_4d = velocity_pair["other"]
	_lens.set_camera_chart_pair(
		_camera_self_4d,
		_camera_other_4d,
		self_index,
		_camera_self_velocity_4d,
		_camera_other_velocity_4d)

func _first_crossing(previous: Vector3, current: Vector3) -> Dictionary:
	var best_t := 2.0
	var best_index := -1
	var best_candidate: Dictionary = {}
	for index in 2:
		var candidate := WormholeMath.segment_seam_candidate(
			previous,
			current,
			_portal_center(index),
			_portal_basis(index),
			_lens.mouth_radius,
			1.0 if index == 0 else -1.0,
			_coordinate_time)
		if candidate.is_empty():
			continue
		var candidate_t := float(candidate["t"])
		if candidate_t < best_t:
			best_t = candidate_t
			best_index = index
			best_candidate = candidate
	if best_index < 0:
		return {}
	return {"index": best_index,
		"point": best_candidate["point"],
		"source_chart": best_candidate["source_chart"],
		"source_l": best_candidate["source_l"]}

func _apply_crossing(crossing: Dictionary) -> void:
	var source_index: int = int(crossing["index"])
	var target_index := 1 - source_index
	var source := _portal_center(source_index)
	var target := _portal_center(target_index)
	var source_basis := _portal_basis(source_index)
	var target_basis := _portal_basis(target_index)

	# Tube seam, the map the tracer uses too: enter the near cap here, leave the
	# far cap there, keep the heading. _active_mouth follows the camera.
	var connection_frame: Basis = _lens.connection_for(source_index, target_index)
	_camera.global_position = WormholeMath.tube_crossing_position(
		_camera.global_position, source, target, source_basis, target_basis,
		_lens.mouth_radius, seam_clearance, connection_frame)
	_active_mouth = target_index

	var target_dist := _camera.global_position.distance_to(target)
	print("[wormhole2] crossing %d: rho=%.1f (mouth_r=%d, heading kept)" % [
		_crossings + 1, target_dist, _lens.mouth_radius])
	_crossings += 1
	print("[wormhole2] crossing %d: %s -> %s" % [
		_crossings,
		"A" if source_index == 0 else "B",
		"B" if target_index == 1 else "A",
	])

func _signed_r(center: Vector3, side: float) -> float:
	return WormholeMath.signed_r_from_distance(
		_camera.global_position.distance_to(center),
		_lens.mouth_radius,
		_lens.mouth_radius,
		side)

func _update_debug_label() -> void:
	if _fps_label != null:
		_fps_label.text = "%d FPS" % Engine.get_frames_per_second()
	if _debug_label == null:
		return
	var r_a := _signed_r(_lens.mouth_a.origin, 1.0)
	var r_b := _signed_r(_lens.mouth_b.origin, -1.0)
	_debug_label.text = "MOUTH %s   self_l=%+.3f   other_l=%+.3f   rA=%+.2f   rB=%+.2f   crossings=%d   speed=%.0f   F3=diagnostic" % [
		"A" if _active_mouth == 0 else "B",
		_camera_self_4d.y,
		_camera_other_4d.y,
		r_a,
		r_b,
		_crossings,
		_speed,
	]
