## Ellis chart and portal mapping shared by the tracer and the demo.
## Metric: ds^2 = -dt^2 + dr^2 + (r^2 + b^2)dOmega^2, with rho^2 = r^2 + b^2 for
## the areal radius. Mouth A holds r > 0, mouth B holds r < 0.
class_name WormholeMath

static func areal_radius(r: float, b: float) -> float:
	return sqrt(maxf(r * r + b * b, 0.0))

static func cap_radius(b: float) -> float:
	return b

static func is_side_a(cam_r: float) -> bool:
	return cam_r >= 0.0

static func transit_state(cam_r: float, b: float, _throat_len: float) -> Dictionary:
	var throat := maxf(absf(b), 1e-6)
	var in_transit := absf(cam_r) < throat
	var progress := 0.0
	if in_transit:
		progress = clampf((cam_r + throat) / (2.0 * throat), 0.0, 1.0)
	return {
		"side_a": cam_r >= 0.0,
		"in_transit": in_transit,
		"progress": progress,
	}

static func signed_r_from_distance(distance: float, mouth_r: float,
		render_scale: float, side: float) -> float:
	var scale := maxf(render_scale, 1e-6)
	var b := absf(mouth_r) / scale
	var rho := maxf(distance / scale, b)
	var radial := sqrt(maxf(rho * rho - b * b, 0.0))
	return (1.0 if side >= 0.0 else -1.0) * radial

static func chart_r_from_world_distance(distance: float, mouth_r: float,
		render_scale: float, side: float) -> float:
	return signed_r_from_distance(distance, mouth_r, render_scale, side)

## Chart coordinate: Vector4(t, l/b, theta, phi), the radial part signed and
## normalized by the throat radius. The paired chart is the same event at the
## other mouth, not a second camera.
static func polar_direction(theta: float, phi: float) -> Vector3:
	var st := sin(theta)
	return Vector3(st * cos(phi), st * sin(phi), cos(theta))

static func direction_to_polar(direction: Vector3) -> Vector2:
	var n := direction.normalized() if direction.length_squared() > 1e-12 else Vector3(0.0, 0.0, 1.0)
	return Vector2(acos(clampf(n.z, -1.0, 1.0)), atan2(n.y, n.x))

## Direction to SubViewport UV; includes the bottom-left texture origin flip.
static func capture_uv_from_direction(direction_world: Vector3,
		camera_basis: Basis, tan_fov: float, aspect: float) -> Vector2:
	var local := camera_basis.inverse() * direction_world.normalized()
	var depth := -local.z
	if depth <= 1e-12:
		return Vector2(-1.0, -1.0)
	var screen_uv := Vector2(
		0.5 + 0.5 * local.x / maxf(depth * tan_fov * aspect, 1e-12),
		0.5 - 0.5 * local.y / maxf(depth * tan_fov, 1e-12))
	return Vector2(screen_uv.x, 1.0 - screen_uv.y)

## Cartesian position and velocity to (rho_dot, theta_dot, phi_dot); scale free.
static func spherical_velocity(position: Vector3, velocity: Vector3) -> Vector3:
	var radius := position.length()
	if radius < 1e-12:
		return Vector3.ZERO
	var radial := position.dot(velocity) / radius
	var sin_theta := sqrt(maxf(1.0 - (position.z * position.z) / (radius * radius), 0.0))
	var denominator := maxf(radius * sin_theta, 1e-12)
	var theta_dot := (position.z * radial / radius - velocity.z) / denominator
	var xy2 := position.x * position.x + position.y * position.y
	var phi_dot := (position.x * velocity.y - position.y * velocity.x) / maxf(xy2, 1e-12)
	return Vector3(radial, theta_dot, phi_dot)

## Direction to screen UV in the normal screen-texture convention.
static func screen_uv_from_direction(direction_world: Vector3,
		camera_basis: Basis, tan_fov: float, aspect: float) -> Vector2:
	var local := camera_basis.inverse() * direction_world.normalized()
	var depth := -local.z
	if depth <= 1e-12:
		return Vector2(-1.0, -1.0)
	return Vector2(
		0.5 + 0.5 * local.x / maxf(depth * tan_fov * aspect, 1e-12),
		0.5 - 0.5 * local.y / maxf(depth * tan_fov, 1e-12))

## World velocity to chart velocity (t_dot, l_dot/b, theta_dot, phi_dot). l_dot
## is zero near l=0, where dl/drho is singular.
static func chart_velocity4_from_world(world_position: Vector3,
		world_velocity: Vector3, mouth_center: Vector3, mouth_basis: Basis,
		mouth_r: float, side: float) -> Vector4:
	var frame := mouth_basis.orthonormalized()
	var b := maxf(absf(mouth_r), 1e-6)
	var local_position := frame.inverse() * (world_position - mouth_center)
	var local_velocity := frame.inverse() * world_velocity
	var position_units := local_position / b
	var velocity_units := local_velocity / b
	var rho := maxf(position_units.length(), 1.0)
	var spherical_rates := spherical_velocity(position_units, velocity_units)
	var l_abs := sqrt(maxf(rho * rho - 1.0, 0.0))
	var l_dot := 0.0
	if l_abs > 1e-5:
		l_dot = side * rho / l_abs * spherical_rates.x
	return Vector4(1.0, l_dot, spherical_rates.y, spherical_rates.z)

## Chart velocity in the paired chart: the radial rate flips branch sign and the
## angular tangent is rotated by the connection.
static func paired_velocity4(self_chart: Vector4,
		self_velocity: Vector4, connection: Basis) -> Vector4:
	var source_frame := connection.orthonormalized()
	var source_n := polar_direction(self_chart.z, self_chart.w)
	var source_theta := Vector3(
		cos(self_chart.z) * cos(self_chart.w),
		cos(self_chart.z) * sin(self_chart.w),
		-sin(self_chart.z))
	var source_phi := Vector3(-sin(self_chart.w), cos(self_chart.w), 0.0)
	var source_radius := sqrt(maxf(self_chart.y * self_chart.y + 1.0, 1e-12))
	var source_tangent := source_theta * (source_radius * self_velocity.z)
	var sin_source := maxf(absf(sin(self_chart.z)), 1e-6)
	source_tangent += source_phi * (source_radius * sin_source * self_velocity.w)
	var target_n := source_frame * source_n
	var target_tangent := source_frame * source_tangent
	var target_angles := direction_to_polar(target_n)
	var target_theta := Vector3(
		cos(target_angles.x) * cos(target_angles.y),
		cos(target_angles.x) * sin(target_angles.y),
		-sin(target_angles.x))
	var target_phi := Vector3(-sin(target_angles.y), cos(target_angles.y), 0.0)
	var target_radius := source_radius
	var target_theta_dot := target_tangent.dot(target_theta) / target_radius
	var target_sin := maxf(absf(sin(target_angles.x)), 1e-6)
	var target_phi_dot := target_tangent.dot(target_phi) / maxf(target_radius * target_sin, 1e-6)
	return Vector4(self_velocity.x, -self_velocity.y,
		target_theta_dot, target_phi_dot)

## Both chart velocities of one world state.
static func chart_velocity_pair_from_world(world_position: Vector3,
		world_velocity: Vector3, self_center: Vector3, self_basis: Basis,
		self_mouth_r: float, self_side: float, self_mouth: int,
		other_mouth: int, connection: Basis) -> Dictionary:
	var self_chart := chart4_from_world(world_position, self_center,
		self_basis, self_mouth_r, self_side)
	var self_velocity := chart_velocity4_from_world(world_position,
		world_velocity, self_center, self_basis, self_mouth_r, self_side)
	return {
		"self_mouth": self_mouth,
		"other_mouth": other_mouth,
		"self": self_velocity,
		"other": paired_velocity4(self_chart, self_velocity, connection),
	}

## World position to one mouth's chart; side is +1 for A and -1 for B.
static func chart4_from_world(world_position: Vector3, mouth_center: Vector3,
		mouth_basis: Basis, mouth_r: float, side: float,
		time: float = 0.0) -> Vector4:
	var frame := mouth_basis.orthonormalized()
	var b := maxf(absf(mouth_r), 1e-6)
	var local := frame.inverse() * (world_position - mouth_center)
	var rho := maxf(local.length() / b, 1.0)
	var n := local.normalized() if local.length_squared() > 1e-12 else Vector3(0.0, 0.0, 1.0)
	var angles := direction_to_polar(n)
	var l_abs := sqrt(maxf(rho * rho - 1.0, 0.0)) # throat units, as in the shader
	return Vector4(time, l_abs if side >= 0.0 else -l_abs, angles.x, angles.y)

## Chart coordinate back to the mouth's world embedding.
static func world_from_chart4(chart: Vector4, mouth_center: Vector3,
		mouth_basis: Basis, mouth_r: float) -> Vector3:
	var b := maxf(absf(mouth_r), 1e-6)
	var rho := b * sqrt(chart.y * chart.y + 1.0)
	return mouth_center + mouth_basis.orthonormalized() \
		* (polar_direction(chart.z, chart.w) * rho)

## Camera crossing: the source near cap maps to the antipodal point of the target
## mouth, heading kept, frame pair rotated by the connection.
static func tube_crossing_position(world_position: Vector3,
		source_center: Vector3, target_center: Vector3,
		source_basis: Basis, target_basis: Basis, mouth_r: float,
		clearance: float, connection: Basis) -> Vector3:
	var b := maxf(absf(mouth_r), 1e-6)
	var source_frame := source_basis.orthonormalized()
	var target_frame := target_basis.orthonormalized()
	var source_local := source_frame.inverse() * (world_position - source_center)
	var target_local := -(connection.orthonormalized() * source_local)
	var minimum := b + maxf(clearance, 0.0)
	if target_local.length() < minimum:
		var direction := target_local.normalized() \
			if target_local.length_squared() > 1e-12 else Vector3(0.0, 0.0, 1.0)
		target_local = direction * minimum
	return target_center + target_frame * target_local

## The same event in the paired chart, rotated by the connection.
static func paired_chart4(self_chart: Vector4, connection: Basis) -> Vector4:
	var other_n := connection.orthonormalized() \
		* polar_direction(self_chart.z, self_chart.w)
	var other_angles := direction_to_polar(other_n)
	return Vector4(self_chart.x, -self_chart.y,
		other_angles.x, other_angles.y)

## Rebase a camera event at l=0 onto the target mouth. source_residual_local is
## the frame movement after the throat hit, in source-mouth local units.
static func cross_chart_pair(source_chart: Vector4, source_mouth: int,
		target_mouth: int, source_residual_local: Vector3, mouth_r: float,
		clearance: float, connection: Basis) -> Dictionary:
	var b := maxf(absf(mouth_r), 1e-6)
	var connection_frame := connection.orthonormalized()
	var source_seam := Vector4(source_chart.x, 0.0,
		source_chart.z, source_chart.w)
	var source_n := polar_direction(source_seam.z, source_seam.w)
	var source_radial := source_residual_local.dot(source_n)
	var source_tangent := source_residual_local - source_n * source_radial
	var target_local_n := connection_frame * source_n
	var target_local := target_local_n * b + connection_frame * source_tangent
	var target_n := target_local.normalized() if target_local.length_squared() > 1e-12 else target_local_n
	var target_angles := direction_to_polar(target_n)
	var l_abs := maxf(-source_radial, maxf(clearance, 1e-3)) / b
	var source_side := 1.0 if source_mouth == 0 else -1.0
	var target_l := -source_side * l_abs
	var target_chart := Vector4(source_chart.x, target_l,
		target_angles.x, target_angles.y)
	var reverse_connection := connection_frame.inverse()
	return {
		"self_mouth": target_mouth,
		"other_mouth": source_mouth,
		"self": target_chart,
		"other": paired_chart4(target_chart, reverse_connection),
	}

## Both chart representations of one world position.
static func chart_pair_from_world(world_position: Vector3,
		self_center: Vector3, self_basis: Basis, self_mouth_r: float,
		self_side: float, self_mouth: int,
		other_mouth: int, other_connection: Basis,
		time: float = 0.0) -> Dictionary:
	var self_chart := chart4_from_world(world_position, self_center,
		self_basis, self_mouth_r, self_side, time)
	return {
		"self_mouth": self_mouth,
		"other_mouth": other_mouth,
		"self": self_chart,
		"other": paired_chart4(self_chart, other_connection),
	}

## Swap the active and paired charts at a seam.
static func swap_chart_pair(pair: Dictionary) -> Dictionary:
	return {
		"self_mouth": int(pair["other_mouth"]),
		"other_mouth": int(pair["self_mouth"]),
		"self": pair["other"],
		"other": pair["self"],
	}

## First l=0 event of one straight camera segment, in the form cross_chart_pair takes.
static func segment_seam_candidate(previous_world: Vector3,
		current_world: Vector3, mouth_center: Vector3, mouth_basis: Basis,
		mouth_r: float, side: float, time: float = 0.0) -> Dictionary:
	var segment := current_world - previous_world
	var segment_len2 := segment.length_squared()
	var radius := absf(mouth_r)
	if segment_len2 < 1e-8 or radius <= 1e-6:
		return {}
	if previous_world.distance_squared_to(mouth_center) <= radius * radius:
		return {}
	var offset := previous_world - mouth_center
	var quadratic_b := 2.0 * offset.dot(segment)
	var quadratic_c := offset.length_squared() - radius * radius
	var discriminant := quadratic_b * quadratic_b \
		- 4.0 * segment_len2 * quadratic_c
	if discriminant < 0.0:
		return {}
	var root := sqrt(discriminant)
	var t := (-quadratic_b - root) / (2.0 * segment_len2)
	if t < 0.0:
		t = (-quadratic_b + root) / (2.0 * segment_len2)
	if t < 0.0 or t > 1.0:
		return {}
	var point := previous_world.lerp(current_world, t)
	var chart := chart4_from_world(
		point, mouth_center, mouth_basis, mouth_r, side, time)
	return {"hit": true, "t": t, "point": point,
		"source_chart": chart, "source_l": chart.y}

## Direction through the throat: the inward radial part becomes outward, the
## tangent part is kept.
static func portal_direction_in_frame(vector_world: Vector3,
		source_basis: Basis, target_basis: Basis,
		source_radial_local: Vector3,
		connection: Basis = Basis.IDENTITY) -> Vector3:
	var n := source_radial_local.normalized()
	var source_local := source_basis.inverse() * vector_world
	var radial := source_local.dot(n)
	var tangent := source_local - n * radial
	var connection_frame := connection.orthonormalized()
	var target_n := connection_frame * n
	var target_local := connection_frame * tangent - target_n * radial
	var mapped := target_basis * target_local
	return mapped.normalized() if mapped.length_squared() > 1e-10 else target_basis * target_n

## Camera frame across the throat. The chart map reflects the radial axis, so the
## basis must stay proper: keep screen-up and derive screen-right from forward x up.
static func portal_camera_basis_in_frame(source_camera_basis: Basis,
		source_basis: Basis, target_basis: Basis,
		source_radial_local: Vector3,
		connection: Basis = Basis.IDENTITY) -> Basis:
	var source_forward := -source_camera_basis.z
	var source_up := source_camera_basis.y
	var mapped_forward := portal_direction_in_frame(
		source_forward, source_basis, target_basis,
		source_radial_local, connection).normalized()
	var mapped_up := portal_direction_in_frame(
		source_up, source_basis, target_basis,
		source_radial_local, connection)
	mapped_up = (mapped_up - mapped_forward * mapped_up.dot(mapped_forward))
	if mapped_up.length_squared() < 1e-10:
		var source_right := source_camera_basis.x
		var mapped_right := portal_direction_in_frame(
			source_right, source_basis, target_basis,
			source_radial_local, connection)
		mapped_up = mapped_right.cross(mapped_forward)
	mapped_up = mapped_up.normalized()
	var mapped_right_final := mapped_forward.cross(mapped_up).normalized()
	mapped_up = mapped_right_final.cross(mapped_forward).normalized()
	return Basis(mapped_right_final, mapped_up, -mapped_forward).orthonormalized()

## Radial and angular acceleration in the equatorial reduction; throat in l units.
static func ellis_equatorial_acceleration(l: float, l_dot: float,
		phi_dot: float, throat: float = 1.0) -> Vector2:
	var radius2 := maxf(l * l + throat * throat, 1e-12)
	return Vector2(l * phi_dot * phi_dot,
		-2.0 * l * l_dot * phi_dot / radius2)

static func _rotation_basis_between(from: Vector3, to: Vector3) -> Basis:
	var a := from.normalized() if from.length_squared() > 1e-12 else Vector3.RIGHT
	var b := to.normalized() if to.length_squared() > 1e-12 else Vector3.RIGHT
	var d := clampf(a.dot(b), -1.0, 1.0)
	if d > 0.999999:
		return Basis.IDENTITY
	if d < -0.999999:
		var axis := Vector3.RIGHT.cross(a)
		if axis.length_squared() < 1e-8:
			axis = Vector3.UP.cross(a)
		return Basis(Quaternion(axis.normalized(), PI))
	var axis := a.cross(b)
	return Basis(Quaternion(axis.x, axis.y, axis.z, 1.0 + d).normalized())

## Throat-sphere hit in one mouth frame; impact is b_hat = rho * |d_tangent|.
static func mouth_ray_candidate(local_position: Vector3,
		local_direction: Vector3, throat: float = 1.0) -> Dictionary:
	var direction: Vector3 = local_direction.normalized() \
		if local_direction.length_squared() > 1e-12 else Vector3.FORWARD
	var throat_radius := maxf(absf(throat), 1e-6)
	var rho: float = local_position.length()
	if rho <= throat_radius:
		return {"hit": false, "distance": 1e30, "impact": 0.0,
			"dpar": 0.0}
	var radial: Vector3 = local_position / rho
	var dpar: float = direction.dot(radial)
	var tangent: Vector3 = direction - radial * dpar
	var impact: float = rho * tangent.length()
	if dpar >= 0.0 or impact > throat_radius:
		return {"hit": false, "distance": 1e30, "impact": impact,
			"dpar": dpar}
	var discriminant: float = maxf(throat_radius * throat_radius
		- impact * impact, 0.0)
	return {"hit": true,
		"distance": -dpar * rho - sqrt(discriminant),
		"impact": impact, "dpar": dpar}

## Reference single-mouth trace in mouth-local Cartesian units (|position| >= 1),
## source_side +1 on the +l branch and -1 on the -l branch. Unoptimized and pure;
## the tests use it to check the shader's initial conditions and seam handling.
static func trace_single_mouth(local_position: Vector3,
		local_direction: Vector3, source_side: float,
		throat: float = 1.0, escape_radius: float = 60.0,
		max_steps: int = 512,
		max_acceleration_change: float = 0.01,
		max_impact: float = -1.0,
		surface_clearance: float = 0.004) -> Dictionary:
	var position_cart := local_position
	var direction_cart := local_direction.normalized() \
		if local_direction.length_squared() > 1e-12 else Vector3.FORWARD
	var throat_radius := maxf(absf(throat), 1e-6)
	var rho := position_cart.length()
	var hit := false
	var escaped := false
	if rho < throat_radius:
		return {"hit": false, "escaped": false, "crossed": false,
			"final_l": 0.0, "bhat2": 0.0, "min_abs_l": 0.0,
			"steps": 0, "backtracks": 0,
			"exit_position": position_cart, "exit_direction": direction_cart,
			"surface_position": position_cart, "surface_direction": direction_cart}
	var radial := position_cart / rho
	var dpar := direction_cart.dot(radial)
	var tangent := direction_cart - radial * dpar
	var impact := rho * tangent.length()
	var has_impact_limit := max_impact > 0.0 # test-only cutoff; production traces every inward ray
	var impact_limit := maxf(max_impact, throat_radius) if has_impact_limit else 0.0
	if has_impact_limit and impact > impact_limit:
		var initial_l := sqrt(maxf(rho * rho - throat_radius * throat_radius, 0.0))
		return {"hit": false, "escaped": false, "crossed": false,
			"final_l": source_side * initial_l, "bhat2": impact * impact,
			"min_abs_l": initial_l,			"steps": 0, "backtracks": 0,
			"exit_position": position_cart, "exit_direction": direction_cart,
			"surface_position": position_cart, "surface_direction": direction_cart}
	hit = true

	var side := 1.0 if source_side >= 0.0 else -1.0
	var l := side * sqrt(maxf(rho * rho - throat_radius * throat_radius, 0.0))
	if absf(l) < 1e-6:
		l = side * 1e-6
	var rotation := _rotation_basis_between( # +Z is north, as in the shader
		position_cart.cross(direction_cart), Vector3(0.0, 0.0, 1.0))
	if position_cart.cross(direction_cart).length_squared() < 1e-12:
		rotation = _rotation_basis_between(position_cart, Vector3.RIGHT)
	var inverse_rotation := rotation.inverse()
	var eq_position := rotation * position_cart
	var eq_direction := rotation * direction_cart
	eq_position.z = 0.0
	eq_direction.z = 0.0
	eq_direction = eq_direction.normalized()
	var radius0 := maxf(eq_position.length(), throat_radius)
	var er0 := Vector2(eq_position.x, eq_position.y).normalized()
	var ephi0 := Vector2(-er0.y, er0.x)
	# Orthonormal tetrad: l_dot is the metric radial rate, not the areal rate.
	# l grows away from the throat only on the +l branch.
	var branch_sign := 1.0 if source_side >= 0.0 else -1.0
	var l_dot: float = branch_sign * (eq_direction.x * er0.x + eq_direction.y * er0.y)
	var phi_dot: float = (eq_direction.x * ephi0.x + eq_direction.y * ephi0.y) / radius0
	var initial_l_dot: float = l_dot
	var initial_phi_dot: float = phi_dot
	var bhat := (l * l + throat_radius * throat_radius) * phi_dot # signed angular momentum
	var bhat2 := bhat * bhat
	var radial_sign: float = signf(l_dot)
	if absf(radial_sign) < 0.5:
		radial_sign = -side
	var phi := atan2(eq_position.y, eq_position.x)
	var acceleration := ellis_equatorial_acceleration(l, l_dot, phi_dot, throat_radius)
	var ds := clampf(0.0125 if absf(l) <= throat_radius else 0.35, 0.0025, 0.5)
	var min_abs_l := absf(l)
	var actual_steps := 0
	var backtracks := 0
	var precision := maxf(max_acceleration_change, 1e-7)
	var seam_recorded := false
	var seam_phi := 0.0
	var seam_l_dot := 0.0
	var seam_phi_dot := 0.0

	for _step in max_steps:
		if absf(l) >= escape_radius:
			escaped = true
			break
		min_abs_l = minf(min_abs_l, absf(l))
		var trial_ds := clampf(ds, 0.0025, 0.5)
		var accepted := false
		var next_position := Vector2.ZERO
		var next_velocity := Vector2.ZERO
		var accepted_error := 0.0
		for _retry in 8:
			var trial_position := Vector2(
				l + l_dot * trial_ds + 0.5 * acceleration.x * trial_ds * trial_ds,
				phi + phi_dot * trial_ds + 0.5 * acceleration.y * trial_ds * trial_ds)
			var predicted_velocity := Vector2(
				l_dot + acceleration.x * trial_ds,
				phi_dot + acceleration.y * trial_ds)
			var predicted_acceleration := ellis_equatorial_acceleration(
				trial_position.x, predicted_velocity.x, predicted_velocity.y, throat_radius)
			var corrected_velocity := Vector2(
				l_dot + 0.5 * (acceleration.x + predicted_acceleration.x) * trial_ds,
				phi_dot + 0.5 * (acceleration.y + predicted_acceleration.y) * trial_ds)
			accepted_error = maxf(
				absf(predicted_acceleration.x - acceleration.x),
				absf(predicted_acceleration.y - acceleration.y))
			if accepted_error > precision and trial_ds > 0.0025 + 1e-7:
				trial_ds *= 0.5
				backtracks += 1
				continue
			next_position = trial_position
			next_velocity = corrected_velocity
			accepted = true
			break
		if not accepted:
			break

		var previous_l := l
		var previous_phi := phi
		var previous_l_dot := l_dot
		var previous_phi_dot := phi_dot
		var turning_l_sq := maxf(bhat2 - throat_radius * throat_radius, 0.0)
		if turning_l_sq > 0.0 and next_position.x * next_position.x < turning_l_sq:
			var turning_sign := signf(l)
			if absf(turning_sign) < 0.5:
				turning_sign = side
			l = turning_sign * sqrt(turning_l_sq)
		else:
			l = next_position.x
		var radius2 := maxf(l * l + throat_radius * throat_radius, 1e-12)
		phi = next_position.y
		phi_dot = bhat / radius2
		var radial_energy := 1.0 - radius2 * phi_dot * phi_dot
		if radial_energy > 1e-8:
			var next_sign: float = signf(next_velocity.x)
			if absf(next_sign) < 0.5:
				next_sign = radial_sign
			l_dot = next_sign * sqrt(radial_energy)
			radial_sign = next_sign
		else:
			l_dot = 0.0
			radial_sign = -radial_sign
		if not seam_recorded and ((previous_l > 0.0 and l <= 0.0)
				or (previous_l < 0.0 and l >= 0.0)):
			var seam_denominator := absf(previous_l) + absf(l)
			var seam_t := absf(previous_l) / maxf(seam_denominator, 1e-12)
			seam_phi = lerpf(previous_phi, phi, seam_t)
			seam_l_dot = lerpf(previous_l_dot, l_dot, seam_t)
			seam_phi_dot = lerpf(previous_phi_dot, phi_dot, seam_t)
			seam_recorded = true
		acceleration = ellis_equatorial_acceleration(l, l_dot, phi_dot, throat_radius)
		actual_steps += 1
		ds = trial_ds * 1.5 if accepted_error < precision * 0.125 else trial_ds
		ds = clampf(ds, 0.0025, 0.5)

	if absf(l) >= escape_radius:
		escaped = true
	var exit_radius := sqrt(maxf(l * l + throat_radius * throat_radius, 1e-12))
	var er := Vector2(cos(phi), sin(phi))
	var ephi := Vector2(-er.y, er.x)
	# The l/R factor is the chart-to-areal-radius Jacobian.
	var exit_tangent := er * ((l / exit_radius) * l_dot) + ephi * (exit_radius * phi_dot)

	var exit_direction_eq := Vector3(exit_tangent.x, exit_tangent.y, 0.0).normalized()
	var exit_position_eq := Vector3(er.x * exit_radius, er.y * exit_radius, 0.0)
	var exit_direction := inverse_rotation * exit_direction_eq
	var exit_position := inverse_rotation * exit_position_eq
	var surface_position := exit_position
	var surface_direction := exit_direction.normalized()
	if seam_recorded:
		# Scene tangent just outside the l=0 seam, on the target branch.
		var surface_l := -side * maxf(surface_clearance, 1e-4)
		var surface_radius := sqrt(maxf(surface_l * surface_l
			+ throat_radius * throat_radius, 1e-12))
		var surface_er := Vector2(cos(seam_phi), sin(seam_phi))
		var surface_ephi := Vector2(-surface_er.y, surface_er.x)
		var surface_tangent := surface_er * ((surface_l / surface_radius) * seam_l_dot) \
			+ surface_ephi * (surface_radius * seam_phi_dot)
		surface_position = inverse_rotation * Vector3(
			surface_er.x * surface_radius,
			surface_er.y * surface_radius, 0.0)
		surface_direction = (inverse_rotation * Vector3(
			surface_tangent.x, surface_tangent.y, 0.0)).normalized()
	return {"hit": hit, "escaped": escaped,
		"crossed": escaped and l * side < 0.0, "final_l": l,
		"bhat2": bhat2, "min_abs_l": min_abs_l,
		"steps": actual_steps, "backtracks": backtracks,
		"initial_l_dot": initial_l_dot, "initial_phi_dot": initial_phi_dot,
		"exit_position": exit_position, "exit_direction": exit_direction.normalized(),
		"surface_position": surface_position, "surface_direction": surface_direction}

