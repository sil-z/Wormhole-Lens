#[compute]
#version 450

// One pass per frame: each texel traces a single ray through the two-mouth Ellis
// metric, walks the scene BVH along that ray, and writes a colour. The presenter
// quad samples the result, so nothing is read back to the CPU.
//
// Adaptive sampling runs the pass twice: a coarse pass traces every 2x2 block,
// then a refine pass traces the other three texels only where the block is not
// flat. p(13).x selects the pass.
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0, rgba8) uniform image2D output_image;

layout(set = 0, binding = 1, std140) uniform Params {
		vec4 data[17];
} params;

layout(set = 0, binding = 2, std430) readonly buffer TriangleBuffer {
	vec4 data[];
} triangles;

layout(set = 0, binding = 3, std430) readonly buffer BvhBuffer {
	vec4 data[];
} bvh;

layout(set = 0, binding = 4, std430) readonly buffer SkyBufferA {
	uint data[];
} sky_pixels_a;

layout(set = 0, binding = 5, std430) readonly buffer MouthBuffer {
	vec4 data[];
} mouths;

layout(set = 0, binding = 6, std430) readonly buffer SkyBufferB {
	uint data[];
} sky_pixels_b;

// Every other pixel of the current frame: the coarse pass writes it, the refine
// pass reads it to decide where a traced ray is worth the cost.
layout(set = 0, binding = 7, rgba8) uniform image2D coarse_image;

// Analytic planets: center+radius, colours, grid, flags. Four vec4 per planet.
layout(set = 0, binding = 8, std430) readonly buffer PlanetBuffer {
	vec4 data[];
} planets;

const int MAX_MOUTHS = 10;
const int MAX_PLANETS = 4;
const int MOUTH_STRIDE = 8;
const int MAX_BVH_STACK = 24;
const int MAX_EVENTS = 16;
const int MAX_INTEGRATION_STEPS = 4096;
const int MAX_BACKTRACKS = 8;
const float PI = 3.14159265358979323846;
const float TAU = 6.28318530717958647692;
const float EPS = 1e-6;
const float MIN_STEP = 0.12;             // step floor; the acceleration vanishes at l = 0
const float MAX_STEP = 0.75;             // step ceiling away from the throat
// Width of the C^2 fade that takes the lens field and its two derivatives to
// zero at the lens radius, so the lensed image joins the ordinary one.
const float LENS_FADE_BAND = 0.2;        // fraction of the lens radius
const float LENS_FADE_BAND_MIN = 0.75;   // floor, in mouth radii

// Per-frame constants, one vec4 per slot; the tracer appends them in this order.
//  0  camera position, w = unused
//  1  camera right      2  camera up      3  camera forward
//  4  viewport width, height, tan(fov/2), aspect
//  5  mouth count, max events, lens range, surface clearance
//  6  steps, epsilon, near-field radius, max acceleration change
//  7  sky width, sky height, BVH node count, triangle count
//  8  diagnostic mode   9  step scale
// 10  plane normal, w = plane distance
// 11  plane colour A, w = cell size   12  plane colour B, w = enabled
// 13  pass flag (0 coarse, 1 refine, 2 single), flat threshold
// 14  sun direction, w = angular radius   15  sun radiance, w = ambient
// 16  planet count
vec4 p(int index) { return params.data[index]; }

// Sun and ambient. p(14): direction, angular radius. p(15): radiance, ambient.
vec3 sun_direction() {
	vec3 d = p(14).xyz;
	float len2 = dot(d, d);
	return len2 > 1e-8 ? d * inversesqrt(len2) : vec3(0.3, 0.9, 0.4);
}
float sun_angular_radius() { return max(p(14).w, 0.0); }
vec3 sun_radiance() { return max(p(15).rgb, vec3(0.0)); }
float ambient_level() { return clamp(p(15).w, 0.0, 1.0); }

// Sunlit surface: ambient floor on the night side, full sun on the day side.
vec3 sun_lit(vec3 color, vec3 normal) {
	float lit = max(dot(normal, sun_direction()), 0.0);
	float ambient = ambient_level();
	return color * (ambient + (1.0 - ambient) * lit);
}

vec4 mouth_value(int mouth, int row) {
	return mouths.data[mouth * MOUTH_STRIDE + row];
}

vec3 mouth_center(int mouth) { return mouth_value(mouth, 0).xyz; }
float mouth_radius(int mouth) { return max(mouth_value(mouth, 0).w, EPS); }

vec3 mouth_axis(int mouth, int axis) {
	return normalize(mouth_value(mouth, axis).xyz);
}

vec3 mouth_to_world(vec3 v, int mouth) {
	return mouth_axis(mouth, 1) * v.x + mouth_axis(mouth, 2) * v.y + mouth_axis(mouth, 3) * v.z;
}

vec3 world_to_mouth(vec3 v, int mouth) {
	return vec3(dot(v, mouth_axis(mouth, 1)), dot(v, mouth_axis(mouth, 2)), dot(v, mouth_axis(mouth, 3)));
}

vec3 connection_axis(int source, int axis) {
	return normalize(mouth_value(source, axis + 3).xyz);
}

vec3 connection_to_target_dir(vec3 v, int source) {
	return connection_axis(source, 1) * v.x + connection_axis(source, 2) * v.y + connection_axis(source, 3) * v.z;
}

vec3 safe_normalize(vec3 v, vec3 fallback) {
	float len2 = dot(v, v);
	return len2 > EPS ? v * inversesqrt(len2) : fallback;
}

vec2 safe_normalize(vec2 v, vec2 fallback) {
	float len2 = dot(v, v);
	return len2 > EPS ? v * inversesqrt(len2) : fallback;
}

vec4 quaternion_from_to(vec3 from, vec3 to) {
	vec3 a = safe_normalize(from, vec3(1,0,0));
	vec3 b = safe_normalize(to, vec3(1,0,0));
	float d = clamp(dot(a, b), -1.0, 1.0);
	if (d > 0.999999) return vec4(0,0,0,1);
	if (d < -0.999999) {
		vec3 axis = abs(a.x) < 0.9
			? safe_normalize(cross(a, vec3(1,0,0)), vec3(0,1,0))
			: safe_normalize(cross(a, vec3(0,1,0)), vec3(0,0,1));
		return vec4(axis, 0);
	}
	return normalize(vec4(cross(a, b), 1.0 + d));
}

vec3 rotate_quaternion(vec3 v, vec4 q) {
	vec4 qn = normalize(q);
	vec3 t = 2.0 * cross(qn.xyz, v);
	return v + qn.w * t + cross(qn.xyz, t);
}

vec4 conjugate_quaternion(vec4 q) { return vec4(-q.xyz, q.w); }

void rotate_ray_to_equator(vec3 pos, vec3 dir, out vec3 eq_pos, out vec3 eq_dir, out vec4 inv_rot) {
	vec3 n = cross(pos, dir);
	vec4 rot;
	if (dot(n,n) > EPS) {
		rot = quaternion_from_to(n, vec3(0,0,1));
	} else {
		rot = quaternion_from_to(safe_normalize(pos, vec3(1,0,0)), vec3(1,0,0));
	}
	eq_pos = rotate_quaternion(pos, rot);
	eq_dir = rotate_quaternion(dir, rot);
	eq_pos.z = 0.0;
	eq_dir.z = 0.0;
	eq_dir = safe_normalize(eq_dir, vec3(1,0,0));
	inv_rot = conjugate_quaternion(rot);
}

vec2 ellis_acceleration(float l, float l_dot, float phi_dot) {
	float r2 = max(l * l + 1.0, EPS);
	return vec2(l * phi_dot * phi_dot, -2.0 * l * l_dot * phi_dot / r2);
}

float step_scale() { return max(p(9).x, 0.25); }   // multiplier on every step size

float step_cap(float abs_l) {
	return (abs_l < 2.0 ? MAX_STEP : 4.0) * step_scale();   // long steps past the last chord threshold
}

float adaptive_step(float abs_l, float prec_r) {
	return (abs_l <= 1.0 ? MIN_STEP : 0.35) * step_scale();   // seed only; resized by the measured error
}

float lens_radius() { return clamp(p(5).z, 2.0, 64.0); }   // default range in body radii
// C^2 window: 1 well inside the lens, 0 at the lens radius with zero first and
// second derivatives, so the deflection decays to zero instead of stopping.
float lens_fade(float impact) {
	float radius = lens_radius();
	float band = max(radius * LENS_FADE_BAND, LENS_FADE_BAND_MIN);
	float d = max(radius - impact, 0.0) / band;
	return 1.0 - exp(-d * d * d);
}

bool intersect_scene(vec3 origin, vec3 dir, float max_distance,
		out float hit_t, out vec3 hit_color, out vec3 hit_normal);
bool intersect_scene_segment(vec3 start, vec3 finish,
		out float hit_t, out vec3 hit_color, out vec3 hit_normal);
vec3 mouth_local_to_world(vec3 local_pos, int mouth);
vec3 mouth_local_dir_to_world(vec3 local_dir, int mouth);

// Chord thresholds on the outgoing half of the geodesic, in increasing |l|. The
// scene is walked along these points so the path follows the bend.
const int LENS_CHORD_COUNT = 2;
const float LENS_CHORD_L[LENS_CHORD_COUNT] = float[LENS_CHORD_COUNT](0.5, 2.0);   // mouth radii

struct GeodesicResult {
	int valid;
	int escaped;
	int crossed;
	vec3 path[LENS_CHORD_COUNT];
	int path_count;
	int mouth_event;
	int event_mouth;
	int escaped_code;
	vec3 event_position;
	vec3 event_direction;
	vec3 exit_position;
	vec3 exit_direction;
	float bhat2;
	float min_abs_l;
};

// Ellis integration in one mouth chart. Scene depth is not tested here: the
// caller runs one BVH query in front of the lens and one behind it.
GeodesicResult trace_ellis(vec3 entry_world, vec3 ray_world, int source_mouth) {
	GeodesicResult result;
	result.valid = 0;
	result.escaped = 0;
	result.crossed = 0;
	result.path_count = 0;
	for (int i = 0; i < LENS_CHORD_COUNT; i++) result.path[i] = entry_world;
	result.mouth_event = 0;
	result.event_mouth = -1;
	result.escaped_code = 0;
	result.event_position = vec3(0);
	result.event_direction = safe_normalize(ray_world, vec3(0,0,-1));
	result.exit_position = entry_world;
	result.exit_direction = result.event_direction;
	result.bhat2 = 0.0;
	result.min_abs_l = 1e30;

	float b = mouth_radius(source_mouth);
	float escape_r = lens_radius();
	float prec_r = max(p(6).z, 1.0);
	int step_limit = clamp(int(p(6).x), 1, MAX_INTEGRATION_STEPS);
	int target_mouth = 1 - source_mouth;
	vec3 ray_dir = safe_normalize(ray_world, vec3(0, 0, -1));

	vec3 lp = world_to_mouth(entry_world - mouth_center(source_mouth), source_mouth) / b;
	vec3 ld = safe_normalize(world_to_mouth(ray_world, source_mouth), vec3(0,0,-1));
	float rho = length(lp);
	if (rho < 1.0) {
		lp = safe_normalize(lp, vec3(0,0,1)) * 1.001;
		rho = length(lp);
	}
	result.valid = 1;

	float ss = mouth_value(source_mouth, 7).y >= 0.0 ? 1.0 : -1.0;
	float l = ss * sqrt(max(rho * rho - 1.0, 0.0));

	vec3 eq_pos, eq_dir;
	vec4 inv_rot;
	rotate_ray_to_equator(lp, ld, eq_pos, eq_dir, inv_rot);

	float r0 = max(length(eq_pos.xy), 1.0);
	vec2 er0 = safe_normalize(eq_pos.xy, vec2(1,0));
	vec2 ephi0 = vec2(-er0.y, er0.x);
	// Matches the CPU oracle (WormholeMath.trace_single_mouth): the flat radial
	// rate of the pixel ray is used directly as l_dot, so the null constraint
	// l_dot^2 + rho^2*phi_dot^2 = 1 holds exactly. Applying the embedding
	// Jacobian rho/l here would overshoot it.
	float rho_dot = dot(eq_dir.xy, er0);
	float l_dot = ss * rho_dot;
	float phi_dot = dot(eq_dir.xy, ephi0) / r0;
	float bhat = (l * l + 1.0) * phi_dot;
	float bhat2 = bhat * bhat;
	float radial_sign = sign(l_dot);
	if (abs(radial_sign) < 0.5) radial_sign = -ss;

	


	float phi = atan(eq_pos.y, eq_pos.x);
	vec2 acc = ellis_acceleration(l, l_dot, phi_dot);
	float ds = adaptive_step(abs(l), prec_r);

	for (int step = 0; step < MAX_INTEGRATION_STEPS; step++) {
		if (step >= step_limit) break;
		// Chart escape, counted only while the ray leaves the lens: an observer
		// farther away than the lens radius still looks into it.
		if (abs(l) >= escape_r && sign(l_dot) == sign(l)) {
			result.escaped = 1;
			result.escaped_code = 0;
			break;
		}
		float trial_ds = clamp(ds, MIN_STEP * step_scale(), MAX_STEP * step_scale());
		bool accepted = false;
		vec2 tp = vec2(l, phi);
		vec2 cv = vec2(l_dot, phi_dot);
		float accepted_error = 0.0;
		float error_limit = max(p(6).w, 1e-7);
		for (int retry = 0; retry < MAX_BACKTRACKS; retry++) {
			tp = vec2(l + l_dot * trial_ds + 0.5 * acc.x * trial_ds * trial_ds,
				phi + phi_dot * trial_ds + 0.5 * acc.y * trial_ds * trial_ds);
			vec2 pv = vec2(l_dot + acc.x * trial_ds, phi_dot + acc.y * trial_ds);
			vec2 pa = ellis_acceleration(tp.x, pv.x, pv.y);
			cv = vec2(l_dot + 0.5 * (acc.x + pa.x) * trial_ds,
				phi_dot + 0.5 * (acc.y + pa.y) * trial_ds);
			accepted_error = max(abs(pa.x - acc.x), abs(pa.y - acc.y));
			if (accepted_error > error_limit && trial_ds > MIN_STEP + 1e-6) {
				trial_ds *= 0.5;
				continue;
			}
			accepted = true;
			break;
		}
		if (!accepted) {
			result.escaped_code = 2;   // step budget spent: drawn straight by the caller
			break;
		}

		float prev_l = l;
		float prev_phi = phi;
		float prev_l_dot = l_dot;
		float tls = max(bhat2 - 1.0, 0.0);
		bool turned = false;
		if (tls > 0.0 && tp.x * tp.x < tls) {
			// Clamp to the invariant turning radius and rebuild the outward rate
			// from the conserved energy; l_dot = 0 would stall the path here.
			float tr = sqrt(tls);
			float ts = sign(prev_l);
			if (abs(ts) < 0.5) ts = ss;
			l = ts * tr;
			turned = true;
		} else {
			l = tp.x;
		}

		float r2 = max(l * l + 1.0, EPS);
		phi = tp.y;
		phi_dot = bhat / r2;
		float re = 1.0 - r2 * phi_dot * phi_dot;
		if (re > 1e-8) {
			float ns = turned ? -sign(prev_l_dot) : sign(cv.x);
			if (abs(ns) < 0.5) ns = radial_sign;
			l_dot = ns * sqrt(re);
			radial_sign = ns;
		} else {
			// Exact critical tangent: keep the reflected side for the next step.
			l_dot = 0.0;
			radial_sign = -radial_sign;
		}

		// Throat passage: leave through the far cap of the other mouth with the
		// same world direction. The connection rotates the mouth frames only, so
		// both lenses act and the picture cannot mirror when l changes sign.
		if ((prev_l > 0.0 && l <= 0.0) || (prev_l < 0.0 && l >= 0.0)) {
			float den = abs(prev_l) + abs(l);
			float st = abs(prev_l) / max(den, EPS);
			float seam_phi = mix(prev_phi, phi, st);
			vec3 seam_eq = vec3(cos(seam_phi), sin(seam_phi), 0.0);
			vec3 seam_source_local = rotate_quaternion(seam_eq, inv_rot);
			vec3 seam_target_world = mouth_local_to_world(
				connection_to_target_dir(-seam_source_local, source_mouth), target_mouth);
			result.mouth_event = 1;
			result.event_mouth = target_mouth;
			result.event_position = seam_target_world;
			result.event_direction = ray_dir;
			result.bhat2 = bhat2;
			result.min_abs_l = 0.0;
			return result;
		}

		// Record the outgoing path at each chord threshold for the caller's walk.
		if (l_dot * l > 0.0) {
			while (result.path_count < LENS_CHORD_COUNT
					&& abs(l) >= LENS_CHORD_L[result.path_count]) {
				float c_rho = sqrt(max(l * l + 1.0, EPS));
				vec3 c_local = rotate_quaternion(
					vec3(c_rho * cos(phi), c_rho * sin(phi), 0.0), inv_rot);
				result.path[result.path_count] = mouth_center(source_mouth)
					+ b * mouth_to_world(c_local, source_mouth);
				result.path_count++;
			}
		}

		acc = ellis_acceleration(l, l_dot, phi_dot);
		// The accepted error sets the next step: local error grows as ds^3, so
		// the error ratio gives the step ratio as its cube root.
		float err_ratio = error_limit / max(accepted_error, 1e-12);
		float grow = clamp(pow(err_ratio, 1.0 / 3.0), 0.4, 2.0);
		ds = clamp(trial_ds * grow, MIN_STEP * step_scale(), step_cap(abs(l)));
		if (abs(l) < 1.0 && abs(prev_l) > 1.0) {
			ds = min(ds, MIN_STEP * step_scale());
		}
		result.min_abs_l = min(result.min_abs_l, abs(l));
	}

	result.crossed = (l * ss < 0.0) ? 1 : 0;
	result.bhat2 = bhat2;
	result.min_abs_l = min(result.min_abs_l, abs(l));

	// Exit state in the mouth frame.
	float er = sqrt(max(l * l + 1.0, EPS));
	vec2 er2 = vec2(cos(phi), sin(phi));
	vec2 ep2 = vec2(-er2.y, er2.x);
	vec2 et = er2 * ((l / er) * l_dot) + ep2 * (er * phi_dot);
	vec3 ed_eq = safe_normalize(vec3(et, 0.0), vec3(1,0,0));
	vec3 ep_eq = vec3(er2 * er, 0.0);
	result.exit_direction = rotate_quaternion(ed_eq, inv_rot);
	result.exit_position = rotate_quaternion(ep_eq, inv_rot);
	return result;
}

// Sky sampling
uint read_sky_pixel(int sky_index, int index) {
	if (sky_index == 1) return sky_pixels_b.data[index];
	return sky_pixels_a.data[index];
}

// One texel of the sky buffer, packed as R|G<<8|B<<16.
vec3 sky_texel(int sky_index, int index) {
	uint c = read_sky_pixel(sky_index, index);
	vec3 encoded = vec3(float(c & 255u), float((c >> 8u) & 255u), float((c >> 16u) & 255u)) / 255.0;
	return pow(encoded, vec3(2.2)); // the sky texture holds sRGB bytes"
}

// Bilinear sample of mip 0. Mapping: theta from +Z (top row = +Z), phi from
// atan2(y, x) with +Y at u = 0.75, as the CPU bakers write it.
vec3 sample_sky(vec3 dir, int sky_index) {
	vec3 d = normalize(dir);
	uint off = read_sky_pixel(sky_index, 1);
	uint w = read_sky_pixel(sky_index, 2);
	uint h = read_sky_pixel(sky_index, 3);
	if (w == 0u || h == 0u) return vec3(0.0);
	float theta = acos(clamp(d.z, -1.0, 1.0));
	float phi = atan(d.y, d.x);
	vec2 uv = vec2(phi / TAU + 0.5, theta / PI);
	vec2 texel = uv * vec2(w, h) - 0.5;
	ivec2 base = ivec2(floor(texel));
	vec2 f = fract(texel);
	int iw = int(w);
	int ih = int(h);
	int x0 = base.x % iw;
	if (x0 < 0) x0 += iw;
	int x1 = (base.x + 1) % iw;
	if (x1 < 0) x1 += iw;
	int y0 = clamp(base.y, 0, ih - 1);
	int y1 = clamp(base.y + 1, 0, ih - 1);
	int o = int(off);
	vec3 v00 = sky_texel(sky_index, o + y0 * iw + x0);
	vec3 v10 = sky_texel(sky_index, o + y0 * iw + x1);
	vec3 v01 = sky_texel(sky_index, o + y1 * iw + x0);
	vec3 v11 = sky_texel(sky_index, o + y1 * iw + x1);
	return mix(mix(v00, v10, f.x), mix(v01, v11, f.x), f.y);
}

// Sky plus the sun disc, both behind the lens and in the ordinary view.
vec3 sky_color(vec3 dir, int side) {
	vec3 base = sample_sky(dir, side);
	float radius = sun_angular_radius();
	if (radius <= 0.0) return base;
	vec3 d = normalize(dir);
	float cos_angle = dot(d, sun_direction());
	float angle = acos(clamp(cos_angle, -1.0, 1.0));
	float disc = 1.0 - smoothstep(radius * 0.85, radius, angle);
	float glow = pow(max(cos_angle, 0.0), 600.0) * 0.25;
	return mix(base, sun_radiance(), disc) + sun_radiance() * glow;
}

// Scene intersection
bool intersect_aabb(vec3 origin, vec3 dir, vec3 mn, vec3 mx, float limit, out float near_t) {
	near_t = limit;
	float enter = 0.0, leave = limit;
	for (int axis = 0; axis < 3; axis++) {
		float o = origin[axis], d = dir[axis];
		if (abs(d) < EPS) {
			if (o < mn[axis] || o > mx[axis]) return false;
			continue;
		}
		float t0 = (mn[axis] - o) / d;
		float t1 = (mx[axis] - o) / d;
		float ae = min(t0, t1), al = max(t0, t1);
		enter = max(enter, ae);
		leave = min(leave, al);
		if (leave < enter) return false;
	}
	near_t = enter;
	return enter <= limit && leave >= max(enter, 0.0);
}

// Barycentric slack: two triangles sharing an edge must both accept a hit on
// it, or the pixel leaks through to the sky along that edge.
const float BARY_EPS = 1e-5;

bool intersect_triangle(vec3 origin, vec3 dir, vec3 a, vec3 b, vec3 c, out float hit_t, out vec3 normal) {
	hit_t = 1e30;
	normal = vec3(0,1,0);
	vec3 e1 = b - a, e2 = c - a;
	vec3 pv = cross(dir, e2);
	float det = dot(e1, pv);
	if (abs(det) < 1e-7) return false;
	float idet = 1.0 / det;
	vec3 tv = origin - a;
	float u = dot(tv, pv) * idet;
	if (u < -BARY_EPS || u > 1.0 + BARY_EPS) return false;
	vec3 qv = cross(tv, e1);
	float v = dot(dir, qv) * idet;
	if (v < -BARY_EPS || u + v > 1.0 + BARY_EPS) return false;
	hit_t = dot(e2, qv) * idet;
	if (hit_t < 0.0) return false;
	normal = safe_normalize(cross(e1, e2), vec3(0,1,0));
	return true;
}

// Straight query between two world points, for the chords of the bent path.
bool intersect_scene_segment(vec3 start, vec3 finish,
		out float hit_t, out vec3 hit_color, out vec3 hit_normal) {
	vec3 delta = finish - start;
	float len = length(delta);
	if (len <= 1e-4) return false;
	vec3 dir = delta / len;
	float eps = min(1e-2, len * 1e-4);   // absolute trim only; a relative one leaves a wedge at each end
	return intersect_scene(start + dir * eps, dir, max(len - eps, 1e-4),
		hit_t, hit_color, hit_normal);
}

// Checker pattern on the analytic plane, in world units. Beyond the distance
// where one cell is smaller than a pixel the pattern fades to its mean colour,
// which removes the moire that would otherwise band the horizon.
vec3 plane_color(vec3 point, vec3 normal, vec3 dir, float cell, float distance) {
	vec2 uv = abs(normal.y) > 0.5 ? point.xz : (abs(normal.x) > 0.5 ? point.zy : point.xy);
	float checker = mod(floor(uv.x / cell) + floor(uv.y / cell), 2.0);
	vec3 cell_color = mix(p(11).rgb, p(12).rgb, checker);
	// One pixel covers this much ground: the angular size at that distance,
	// stretched by the grazing angle. Fade the pattern before it can alias.
	float pixel_angle = (2.0 * p(4).z) / max(p(4).y, 1.0);
	float footprint = distance * pixel_angle / max(abs(dot(dir, normal)), 0.02);
	float resolve = smoothstep(1.0, 4.0, cell / max(footprint, 1e-6));
	return mix((p(11).rgb + p(12).rgb) * 0.5, cell_color, resolve);
}

// Latitude/longitude grid on an analytic planet, lit by the sun. The grid fades
// to its mean where one cell falls below a few pixels.
vec3 planet_surface(int index, vec3 normal, vec3 dir, float distance) {
	int base = index * 4;
	vec4 body = planets.data[base];
	vec4 face = planets.data[base + 1];
	vec4 lines = planets.data[base + 2];
	vec4 grid = planets.data[base + 3];
	float lat = asin(clamp(normal.y, -1.0, 1.0));
	float lon = atan(normal.z, normal.x);
	float step_lat = max(radians(grid.x), 1e-4);
	float step_lon = max(radians(grid.y), 1e-4);
	float band = mod(floor(lat / step_lat) + floor(lon / step_lon), 2.0);
	vec3 cell = mix(face.rgb, lines.rgb, clamp(band * face.w, 0.0, 1.0));
	float cell_size = body.w * min(step_lat, step_lon * max(cos(lat), 0.02));
	float pixel_angle = (2.0 * p(4).z) / max(p(4).y, 1.0);
	float footprint = distance * pixel_angle / max(abs(dot(dir, normal)), 0.05);
	float resolve = smoothstep(1.0, 4.0, cell_size / max(footprint, 1e-6));
	vec3 color = mix(mix(face.rgb, lines.rgb, face.w * 0.5), cell, resolve);
	return sun_lit(color, normal);
}

// One scene query: the analytic plane first, then the BVH under `closest`.
bool intersect_scene(vec3 origin, vec3 dir, float max_distance,
		out float hit_t, out vec3 hit_color, out vec3 hit_normal) {
	hit_t = max_distance;
	hit_color = vec3(0);
	hit_normal = vec3(0);
	float closest = max_distance;
	vec3 best_color = vec3(0);
	vec3 best_normal = vec3(0);
	bool found = false;
	if (p(12).w > 0.5) { // analytic plane: dot(normal, point) = distance
		vec3 normal = safe_normalize(p(10).xyz, vec3(0, 1, 0));
		float denom = dot(dir, normal);
		if (abs(denom) > 1e-8) {
			float tp = (p(10).w - dot(origin, normal)) / denom;
			if (tp > 0.0 && tp < closest) {
				closest = tp;
				best_color = plane_color(origin + dir * tp, normal, dir, max(p(11).w, 1e-3), tp);
				best_normal = normal;
				found = true;
			}
		}
	}
	int planet_count = clamp(int(p(16).x), 0, MAX_PLANETS);
	for (int i = 0; i < MAX_PLANETS; i++) {
		if (i >= planet_count) break;
		int pb = i * 4;
		if (planets.data[pb + 2].w < 0.5) continue; // disabled
		vec4 body = planets.data[pb];
		vec3 off = origin - body.xyz;
		float proj = dot(off, dir);
		float disc = proj * proj - (dot(off, off) - body.w * body.w);
		if (disc < 0.0) continue;
		float root = sqrt(disc);
		float tp = -proj - root;
		if (tp < 1e-3) tp = -proj + root; // origin inside the sphere: take the far wall
		if (tp < 1e-3 || tp >= closest) continue;
		vec3 point = origin + dir * tp;
		vec3 n = safe_normalize(point - body.xyz, vec3(0, 1, 0));
		closest = tp;
		best_color = planet_surface(i, n, dir, tp);
		best_normal = n;
		found = true;
	}
	int nc = int(p(7).z);
	if (nc <= 0) {
		hit_t = closest;
		hit_color = best_color;
		hit_normal = best_normal;
		return found;
	}
	int stack[MAX_BVH_STACK];
	int ss = 0;
	stack[ss++] = 0;
	while (ss > 0) {
		int ni = stack[--ss];
		vec3 mn = bvh.data[ni * 3].xyz;
		vec3 mx = bvh.data[ni * 3 + 1].xyz;
		float nn;
		if (!intersect_aabb(origin, dir, mn, mx, closest, nn)) continue;
		vec4 info = bvh.data[ni * 3 + 2];
		int left = int(info.x), right = int(info.y);
		int first = int(info.z), count = int(info.w);
		if (left < 0) {
			for (int i = 0; i < 8; i++) {
				if (i >= count) break;
				int ti = first + i;
				int base = ti * 4;
				float tt;
				vec3 tn;
				if (intersect_triangle(origin, dir, triangles.data[base].xyz,
						triangles.data[base + 1].xyz, triangles.data[base + 2].xyz,
						tt, tn) && tt < closest) {
					closest = tt;
					best_color = triangles.data[base + 3].rgb;
					best_normal = tn;
					found = true;
				}
			}
		} else {
			if (ss < MAX_BVH_STACK) stack[ss++] = left;
			if (ss < MAX_BVH_STACK) stack[ss++] = right;
		}
	}
	hit_t = closest;
	hit_color = best_color;
	hit_normal = best_normal;
	return found;
}

vec3 shade_scene(vec3 color, vec3 normal, vec3 dir) {
	return sun_lit(color, normal);
}


// Radius of the lens ball around one body, in world units.
float lens_ball_radius(int body) { return lens_radius() * mouth_radius(body); }

vec3 mouth_local_to_world(vec3 local_pos, int mouth) {
	return mouth_center(mouth) + mouth_radius(mouth) * mouth_to_world(local_pos, mouth);
}
vec3 mouth_local_dir_to_world(vec3 local_dir, int mouth) {
	return mouth_to_world(local_dir, mouth);
}

// The two BVH queries. Query 1 follows the straight ray up to the closest
// approach to the mouth, so everything in front of the bend resolves by it;
// query 2 starts there along the exit direction, so everything behind the bend,
// including the ground that wraps around the throat, resolves by it. A throat
// crossing puts its seam between the two, so the pair is still one in, one out.

// Distance along the ray to the closest approach to this mouth, or 1e30 when
// the lens cannot bend this ray (impact beyond the lens radius, or the closest
// approach lies behind the origin).
float lens_entry_limit(vec3 origin, vec3 dir, int mouth) {
	vec3 off = origin - mouth_center(mouth);
	float radius = lens_ball_radius(mouth);
	float t_ca = -dot(off, dir);
	float impact2 = max(dot(off, off) - t_ca * t_ca, 0.0);
	if (t_ca <= 0.0 || impact2 >= radius * radius) return 1e30;
	return t_ca;
}

// Far exit point of a straight ray through one lens ball, 1e30 when it misses.
float lens_ball_far(vec3 origin, vec3 dir, int body) {
	vec3 off = origin - mouth_center(body);
	float radius = lens_ball_radius(body);
	float proj = dot(off, dir);
	float disc = proj * proj - (dot(off, off) - radius * radius);
	if (disc < 0.0) return 1e30;
	float t = -proj + sqrt(disc);
	return t > 0.0 ? t : 1e30;
}

// First entry into another mouth's lens ball, 0 when already inside; this chains
// overlapping lens ranges: one lens's exit ray becomes the next one's entry.
float lens_ball_entry(vec3 origin, vec3 dir, int skip_mouth, out int hit_mouth) {
	float best = 1e30;
	hit_mouth = -1;
	int count = clamp(int(p(5).x), 0, MAX_MOUTHS);
	for (int m = 0; m < MAX_MOUTHS; m++) {
		if (m >= count) break;
		if (m == skip_mouth) continue;
		float radius = lens_ball_radius(m);
		vec3 off = origin - mouth_center(m);
		float bv = dot(off, dir);
		float cv = dot(off, off) - radius * radius;
		if (cv <= 0.0) {
			hit_mouth = m;
			return 0.0;
		}
		float disc = bv * bv - cv;
		if (disc < 0.0) continue;
		float t = -bv - sqrt(disc);
		if (t > 1e-3 && t < best) {
			best = t;
			hit_mouth = m;
		}
	}
	if (hit_mouth < 0) best = 1e30;
	return best;
}

vec3 straight_world_color(vec3 origin, vec3 direction, int sky_side, float diagnostic) {
	float hit_t;
	vec3 hit_color;
	vec3 hit_normal;
	if (intersect_scene(origin, direction, 1e30, hit_t, hit_color, hit_normal)) {
		if (diagnostic > 0.5) return vec3(0.0, 0.85, 0.0);
		return shade_scene(hit_color, hit_normal, direction);
	}
	return sky_color(direction, sky_side);
}

// Trace one branch from the camera: no projected disk, matching sphere, impact
// cutoff or front/back plane; the chart is evaluated from the current ray state
// and its weak-field part fades into the ordinary ray.
vec3 trace_lens_branch(vec3 cam_origin, vec3 ray_dir, int source_mouth,
		int sky_side, float diagnostic) {
	vec3 origin = cam_origin;
	vec3 direction = safe_normalize(ray_dir, vec3(0, 0, -1));
	int max_depth = clamp(int(p(5).y), 1, MAX_EVENTS);
	int current_mouth = source_mouth;
	int current_sky = 0;   // one universe, so a crossing never changes the background

	for (int event_index = 0; event_index < MAX_EVENTS; event_index++) {
		if (event_index >= max_depth) break;

		float entry_t = lens_entry_limit(origin, direction, current_mouth);

		// Query 1 runs first, so a surface in front of the mouth still hides the
		// throat. It reaches the shift point the outgoing query starts from, so no
		// surface falls into the gap between the two.
		float out_shift = mouth_radius(current_mouth) * 1e-4;
		if (event_index == 0 && entry_t < 1e29) {
			float in_t;
			vec3 in_color;
			vec3 in_normal;
			if (intersect_scene(origin, direction, entry_t + out_shift,
					in_t, in_color, in_normal)) {
				if (diagnostic > 0.5) return vec3(0.0, 0.85, 0.0);
				return shade_scene(in_color, in_normal, direction);
			}
		}

		GeodesicResult geodesic = trace_ellis(origin, direction, current_mouth);
		if (diagnostic > 1.5 && event_index == 0) {
			if (geodesic.escaped == 0 && geodesic.mouth_event == 0) {
				if (geodesic.escaped_code == 2) return vec3(1.0, 1.0, 0.0);
				return vec3(1.0, 0.0, 1.0);
			}
			float heat = clamp(geodesic.bhat2 * 0.5, 0.0, 1.0);
			if (geodesic.mouth_event != 0) return vec3(0.0, heat, heat);
			return geodesic.bhat2 >= 1.0
				? vec3(heat, 0.0, 0.0)
				: vec3(heat, 0.3, 0.0);
		}
		if (geodesic.mouth_event != 0) {
			// Continue at the far cap of the other mouth; that lens acts next.
			origin = geodesic.event_position
				+ geodesic.event_direction * mouth_radius(geodesic.event_mouth) * 0.002;
			direction = geodesic.event_direction;
			current_mouth = geodesic.event_mouth;
			continue;
		}
		if (geodesic.valid == 0) {
			return straight_world_color(origin, direction, current_sky, diagnostic);
		}

		// A ray that started beyond the throat leaves through the connection, so
		// the light it brings back is the other mouth's world.
		int exit_mouth = current_mouth;
		vec3 exit_local_dir = geodesic.exit_direction;
		vec3 exit_local_pos = geodesic.exit_position;
		if (geodesic.crossed != 0) {
			exit_mouth = 1 - current_mouth;
			exit_local_dir = connection_to_target_dir(exit_local_dir, current_mouth);
			exit_local_pos = connection_to_target_dir(exit_local_pos, current_mouth);
		}
		vec3 exit_direction = mouth_local_dir_to_world(exit_local_dir, exit_mouth);
		vec3 exit_position = mouth_local_to_world(exit_local_pos, exit_mouth);
		float fade = geodesic.crossed != 0 ? 1.0 : lens_fade(geodesic.min_abs_l);
		if (fade < 0.9999) {
			exit_direction = safe_normalize(mix(direction, exit_direction, fade), direction);
			// A faded bend must leave from where the straight ray leaves the ball,
			// or the image jumps across the lens edge.
			float t_straight = lens_ball_far(origin, direction, current_mouth);
			if (t_straight < 1e29) {
				exit_position = mix(origin + direction * t_straight, exit_position, fade);
			}
		}
		if (geodesic.crossed != 0) current_mouth = exit_mouth;

		// Query 2 starts where query 1 stopped and swings along the bent direction,
		// so it also finds the ground that wraps around the throat. A later event
		// has no query 1 and sweeps the full ray from its own origin.
		float out_start = (event_index == 0 && entry_t < 1e29) ? entry_t : 0.0;
		vec3 out_origin = origin + direction * out_start;
		out_origin += exit_direction * out_shift;
		int next_mouth = -1;
		float scene_t;
		vec3 scene_color;
		vec3 scene_normal;
		// Walk the scene along the chords: one straight chord from the closest
		// approach would cut the corner where the lens bends hardest.
		if (fade >= 0.9999) { // a faded path is straight, so its chords add nothing
			for (int ci = 0; ci < geodesic.path_count; ci++) {
				vec3 chord_dir = safe_normalize(geodesic.path[ci] - out_origin, exit_direction);
				if (intersect_scene_segment(out_origin, geodesic.path[ci],
						scene_t, scene_color, scene_normal)) {
					if (diagnostic > 0.5) return vec3(0.0, 0.85, 0.0);
					return shade_scene(scene_color, scene_normal, chord_dir);
				}
				out_origin = geodesic.path[ci];
			}
		}
		float next_t = lens_ball_entry(out_origin, exit_direction,
			current_mouth, next_mouth);
		if (intersect_scene(out_origin, exit_direction, next_t,
				scene_t, scene_color, scene_normal)) {
				if (diagnostic > 0.5) return vec3(0.0, 0.85, 0.0);
				return shade_scene(scene_color, scene_normal, exit_direction);
		}
		if (next_mouth >= 0) {
			origin = out_origin + exit_direction * (next_t + mouth_radius(next_mouth) * 1e-4);
			direction = exit_direction;
			current_mouth = next_mouth;
			continue;
		}
		return sky_color(exit_direction, current_sky);
	}

	return straight_world_color(origin, direction, current_sky, diagnostic);
}

vec3 trace_world(vec3 cam_origin, vec3 ray_dir) {
	vec3 direction = safe_normalize(ray_dir, vec3(0, 0, -1));
	float diagnostic = p(8).x;

	int mouth_count = clamp(int(p(5).x), 0, MAX_MOUTHS);
	int max_depth = clamp(int(p(5).y), 1, MAX_EVENTS);
	if (mouth_count < 1 || max_depth < 1) {
		return straight_world_color(cam_origin, direction, 0, diagnostic);
	}

	// Integrate in the lens range this ray meets first, or the one the camera
	// already sits in. Outside every range the pixel is the ordinary ray.
	int chart_mouth = -1;
	float best_inside = 1e30;
	for (int m = 0; m < MAX_MOUTHS; m++) {
		if (m >= mouth_count) break;
		float radius = lens_ball_radius(m);
		vec3 off = cam_origin - mouth_center(m);
		float off2 = dot(off, off);
		if (off2 < radius * radius && off2 < best_inside) {
			best_inside = off2;
			chart_mouth = m;
		}
	}
	if (chart_mouth < 0) {
		float best_entry = 1e30;
		for (int m = 0; m < MAX_MOUTHS; m++) {
			if (m >= mouth_count) break;
			float radius = lens_ball_radius(m);
			vec3 off = cam_origin - mouth_center(m);
			float t_ca = -dot(off, direction);
			float impact2 = max(dot(off, off) - t_ca * t_ca, 0.0);
			if (t_ca > 0.0 && impact2 < radius * radius && t_ca < best_entry) {
				best_entry = t_ca;
				chart_mouth = m;
			}
		}
	}
	if (chart_mouth < 0) {
		return straight_world_color(cam_origin, direction, 0, diagnostic);
	}
	return trace_lens_branch(cam_origin, direction, chart_mouth, 0, diagnostic);
}

vec3 trace_pixel(ivec2 pixel, ivec2 size) {
	vec2 uv = (vec2(pixel) + 0.5) / vec2(size);
	vec2 ndc = uv * 2.0 - 1.0;
	float sny = ndc.y;
	vec3 ray = safe_normalize(
		p(3).xyz
		+ p(1).xyz * ndc.x * p(4).z * p(4).w
		- p(2).xyz * sny * p(4).z,
		vec3(0,0,-1));
	return trace_world(p(0).xyz, ray);
}

// 8-bit storage keeps sRGB precision; the presenter decodes to linear.
vec4 encode_color(vec3 color) {
	return vec4(pow(max(color, vec3(0)), vec3(1.0 / 2.2)), 1.0);
}

void main() {
	ivec2 size = ivec2(max(p(4).x, 1.0), max(p(4).y, 1.0));
	ivec2 coarse_size = ivec2((size.x + 1) / 2, (size.y + 1) / 2);

	// Single pass: every pixel, no coarse stage.
	if (p(13).x > 1.5) {
		ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
		if (pixel.x >= size.x || pixel.y >= size.y) return;
		imageStore(output_image, pixel, encode_color(trace_pixel(pixel, size)));
		return;
	}

	// Pass 0: one ray per 2x2 block.
	if (p(13).x < 0.5) {
		ivec2 coarse_pixel = ivec2(gl_GlobalInvocationID.xy);
		if (coarse_pixel.x >= coarse_size.x || coarse_pixel.y >= coarse_size.y) return;
		ivec2 pixel = coarse_pixel * 2;
		vec4 encoded = encode_color(trace_pixel(pixel, size));
		imageStore(output_image, pixel, encoded);
		imageStore(coarse_image, coarse_pixel, encoded);
		return;
	}

	// Pass 1: fill the rest, but only trace where the coarse block is not flat.
	ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
	if (pixel.x >= size.x || pixel.y >= size.y) return;
	if ((pixel.x & 1) == 0 && (pixel.y & 1) == 0) return; // pass 0 wrote it
	ivec2 base = pixel / 2;
	ivec2 next = min(base + 1, coarse_size - 1);
	vec3 c00 = imageLoad(coarse_image, ivec2(base.x, base.y)).rgb;
	vec3 c10 = imageLoad(coarse_image, ivec2(next.x, base.y)).rgb;
	vec3 c01 = imageLoad(coarse_image, ivec2(base.x, next.y)).rgb;
	vec3 c11 = imageLoad(coarse_image, ivec2(next.x, next.y)).rgb;
	vec3 lo = min(min(c00, c10), min(c01, c11));
	vec3 hi = max(max(c00, c10), max(c01, c11));
	float spread = max(hi.r - lo.r, max(hi.g - lo.g, hi.b - lo.b));
	// A block that ends early or sits at the border is never interpolated.
	bool uniform_block = spread <= p(13).y && next.x > base.x && next.y > base.y;
	vec4 encoded;
	if (uniform_block) {
		vec2 t = vec2(pixel - base * 2) * 0.5;
		encoded = vec4(mix(mix(c00, c10, t.x), mix(c01, c11, t.x), t.y), 1.0);
	} else {
		encoded = encode_color(trace_pixel(pixel, size));
	}
	imageStore(output_image, pixel, encoded);
}
