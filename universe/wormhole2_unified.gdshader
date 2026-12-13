// Wormhole dual-mouth — Ellis drainhole, fragment-shader path.
//
// Per-pixel ray:
//   1. Test world-space closest-approach to each mouth's throat sphere.
//      If impact² <= 1.0 → enter Ellis integration.
//   2. Ellis integration: equitorial-Verlet RHS (same as smoke-verified
//      WormholeMath.trace_single_mouth).
//   3. Exit:
//      - crossed (l changed sign)   → sky of the OTHER mouth (portal)
//      - not crossed, min_abs_l <= 0.2 → black (absorption disc)
//      - not crossed, min_abs_l > 0.2  → sky of the ACTIVE mouth (lensed)
//   4. Rays that never enter any mouth sample the active mouth's sky
//      in the original world direction (ordinary background).
shader_type spatial;
render_mode unshaded, cull_disabled, fog_disabled, depth_test_disabled, depth_draw_never, blend_mix;

// --- Sky textures ----------------------------------------------------------

uniform sampler2D u_sky_a : source_color, filter_linear_mipmap, repeat_enable, hint_default_black;
uniform sampler2D u_sky_b : source_color, filter_linear_mipmap, repeat_enable, hint_default_black;

// --- Camera ----------------------------------------------------------------

uniform vec3 u_cam_pos;
uniform vec3 u_cam_forward;
uniform vec3 u_cam_right;
uniform vec3 u_cam_up;
uniform float u_tan_fov  = 0.9;
uniform float u_aspect   = 1.778;

// --- Physics ---------------------------------------------------------------

uniform float u_throat_r              = 1000.0;
uniform float u_escape_r              = 60.0;
uniform int   u_steps                 = 512;
uniform float u_max_precision_radius  = 10.0;
uniform float u_max_acceleration_change = 0.01;

// --- Mouth A (+l branch) ----------------------------------------------------

uniform vec3 u_mouth_a_pos;
uniform vec3 u_mouth_a_x = vec3(1.0, 0.0, 0.0);
uniform vec3 u_mouth_a_y = vec3(0.0, 1.0, 0.0);
uniform vec3 u_mouth_a_z = vec3(0.0, 0.0, 1.0);

// --- Mouth B (−l branch) ----------------------------------------------------

uniform vec3 u_mouth_b_pos;
uniform vec3 u_mouth_b_x = vec3(1.0, 0.0, 0.0);
uniform vec3 u_mouth_b_y = vec3(0.0, 1.0, 0.0);
uniform vec3 u_mouth_b_z = vec3(0.0, 0.0, 1.0);

// ===========================================================================
// Helpers
// ===========================================================================

vec3 to_polar(vec3 p) {
	float r = length(p);
	if (r < 1e-12) return vec3(0.0);
	// Horizontal-pole: theta from +Z, phi = atan2(y, x) (matches the sky
	// bakers: texture top row = world +Z, zenith +Y at u = 0.75).
	return vec3(r, acos(clamp(p.z / r, -1.0, 1.0)), atan(p.y, p.x));
}

vec3 to_cart(vec3 pol) {
	float st = sin(pol.y);
	return vec3(pol.x * st * cos(pol.z), pol.x * st * sin(pol.z), pol.x * cos(pol.y));
}

vec4 quat_from_to(vec3 from, vec3 to) {
	vec3 a = normalize(from);
	vec3 b = normalize(to);
	float d = clamp(dot(a, b), -1.0, 1.0);
	if (d > 0.999999) return vec4(0.0, 0.0, 0.0, 1.0);
	if (d < -0.999999) {
		vec3 axis = abs(a.x) < 0.9
			? normalize(cross(a, vec3(1.0, 0.0, 0.0)))
			: normalize(cross(a, vec3(0.0, 1.0, 0.0)));
		return vec4(axis, 0.0);
	}
	return normalize(vec4(cross(a, b), 1.0 + d));
}

vec3 rot_quat(vec3 v, vec4 q) {
	q = normalize(q);
	vec3 t = 2.0 * cross(q.xyz, v);
	return v + q.w * t + cross(q.xyz, t);
}

vec4 conj_quat(vec4 q) { return vec4(-q.xyz, q.w); }

// <pos, dir> → equatorial XY plane; returns inverse rotation.
void to_equator(vec3 pos, vec3 dir, out vec3 epos, out vec3 edir, out vec4 irot) {
	vec3 n = cross(pos, dir);
	vec4 rot;
	if (dot(n, n) > 1e-12) {
		rot = quat_from_to(n, vec3(0.0, 0.0, 1.0));
	} else {
		rot = quat_from_to(normalize(pos), vec3(1.0, 0.0, 0.0));
	}
	epos = rot_quat(pos, rot);  edir = rot_quat(dir, rot);
	epos.z = 0.0;               edir.z = 0.0;
	edir = normalize(edir);
	irot = conj_quat(rot);
}

vec2 ellis_accel(float l, float ld, float pd) {
	float r2 = max(l * l + 1.0, 1e-12);
	return vec2(l * pd * pd,  -2.0 * l * ld * pd / r2);
}

// --- Sky sampling -----------------------------------------------------------

vec2 angle_to_uv(vec2 angle) {
	float theta = mod(angle.x, TAU);
	float phi   = angle.y;
	if (theta >= PI) { phi += PI; theta -= PI; }
	phi = mod(phi, TAU);
	return vec2(phi / TAU + 0.5, theta / PI);
}

vec3 sample_sky(sampler2D sky_tex, vec3 dir_world) {
	vec3 d = normalize(dir_world);
	vec3 pol = to_polar(d);
	return texture(sky_tex, angle_to_uv(pol.yz)).rgb;
}

// --- Mouth helpers ----------------------------------------------------------

// mouth-local transform: world vec → local vec (mapped through axis[x,y,z])
vec3 world_to_local(vec3 wpos, vec3 center, vec3 ax, vec3 ay, vec3 az) {
	vec3 rel = wpos - center;
	return vec3(dot(rel, ax), dot(rel, ay), dot(rel, az));
}

vec3 local_to_world(vec3 lpos, vec3 center, vec3 ax, vec3 ay, vec3 az) {
	return center + (ax * lpos.x + ay * lpos.y + az * lpos.z);
}

// Closest-approach distance² (in throat-radius units²).
// Returns true if the ray passes within the physical throat.
bool ray_mouth_candidate(vec3 origin, vec3 direction, vec3 mpos, float mb,
		out float mouth_t, out float impact2) {
	vec3 rel = origin - mpos;
	float drel = -dot(rel, direction);
	if (drel <= 1e-4) {
		mouth_t = 1e30; impact2 = 1e30; return false;
	}
	vec3 closest = rel + direction * drel;
	float r = max(mb, 1e-6);
	impact2 = dot(closest, closest) / (r * r);
	mouth_t = drel;
	return impact2 <= 1.0;
}

// ===========================================================================
// Main Ellis geodesic integrator  (equitorial reduction)
// ===========================================================================

struct GeodesicResult {
	bool valid;
	bool escaped;
	bool crossed;
	float min_abs_l;
	vec3 exit_direction;   // mouth-local
	vec3 surface_direction; // mouth-local at seam (for portal)
};

GeodesicResult trace_ellis(vec3 pos_local, vec3 dir_local, float source_side, float b) {
	GeodesicResult res;
	res.valid = false; res.escaped = false; res.crossed = false;
	res.min_abs_l = 1e30;
	res.exit_direction = normalize(dir_local);
	res.surface_direction = res.exit_direction;

	float rho = length(pos_local);
	if (rho < 1.0) { return res; }
	res.valid = true;

	float l = source_side * sqrt(max(rho * rho - 1.0, 0.0));
	vec3 epos, edir; vec4 irot;
	to_equator(pos_local, normalize(dir_local), epos, edir, irot);

	float rad0 = max(length(epos.xy), 1.0);
	vec2 er0   = normalize(epos.xy);
	vec2 ep0   = vec2(-er0.y, er0.x);

	float ld   = source_side * dot(edir.xy, er0);
	float pd   = dot(edir.xy, ep0) / rad0;
	float bh   = (l * l + 1.0) * pd;  // conserved signed angular momentum
	float bh2  = bh * bh;

	float rsign = sign(ld);
	if (abs(rsign) < 0.5) rsign = -source_side;

	float phi = atan(epos.y, epos.x);
	vec2  acc = ellis_accel(l, ld, pd);
	float ds  = 0.35;
	res.min_abs_l = abs(l);

	bool  seam_ok  = false;
	float seam_phi = 0.0, seam_ld = 0.0, seam_pd = 0.0;

	for (int s = 0; s < 512; s++) {
		if (s >= u_steps) break;
		if (abs(l) >= u_escape_r) { res.escaped = true; break; }

		float tstep = smoothstep(1.0, u_max_precision_radius, abs(l));
		ds = mix(0.0125, 0.35, tstep);
		ds = clamp(ds, 0.0025, 0.5);

		bool ok = false;
		vec2 trial_p, corr_v; float err = 0.0;

		for (int r = 0; r < 8; r++) {
			trial_p = vec2(l + ld * ds + 0.5 * acc.x * ds * ds,
			               phi + pd * ds + 0.5 * acc.y * ds * ds);
			vec2 pred_v = vec2(ld + acc.x * ds, pd + acc.y * ds);
			vec2 pred_a = ellis_accel(trial_p.x, pred_v.x, pred_v.y);
			corr_v = vec2(ld + 0.5 * (acc.x + pred_a.x) * ds,
			              pd + 0.5 * (acc.y + pred_a.y) * ds);
			err = max(abs(pred_a.x - acc.x), abs(pred_a.y - acc.y));
			if (err > u_max_acceleration_change && ds > 0.00251) {
				ds *= 0.5; continue;
			}
			ok = true; break;
		}
		if (!ok) break;

		float prev_l   = l;
		float prev_phi = phi;
		float prev_ld  = ld;
		float prev_pd  = pd;

		float turn_sq = max(bh2 - 1.0, 0.0);
		if (turn_sq > 0.0 && trial_p.x * trial_p.x < turn_sq) {
			l = sign(l) * sqrt(turn_sq);
		} else {
			l = trial_p.x;
		}
		float r2 = max(l * l + 1.0, 1e-12);
		phi = trial_p.y;
		pd  = bh / r2;

		float re = 1.0 - r2 * pd * pd;
		if (re > 1e-8) {
			float ns = sign(corr_v.x);
			if (abs(ns) < 0.5) ns = rsign;
			ld = ns * sqrt(re);
			rsign = ns;
		} else {
			ld = 0.0;
			rsign = -rsign;
		}

		if (!seam_ok && ((prev_l > 0.0 && l <= 0.0) || (prev_l < 0.0 && l >= 0.0))) {
			float den = abs(prev_l) + abs(l);
			float t   = abs(prev_l) / max(den, 1e-12);
			seam_phi = mix(prev_phi, phi, t);
			seam_ld  = mix(prev_ld,  ld,   t);
			seam_pd  = mix(prev_pd,  pd,   t);
			seam_ok  = true;
		}

		res.min_abs_l = min(res.min_abs_l, abs(l));
		acc = ellis_accel(l, ld, pd);

		if (err < u_max_acceleration_change * 0.125) {
			ds = min(ds * 1.5, 0.5);
		}
	}

	if (abs(l) >= u_escape_r) res.escaped = true;
	if (!res.escaped) return res;

	res.crossed = l * source_side < 0.0;

	float exit_r = sqrt(max(l * l + 1.0, 1e-12));
	vec2 er_out  = vec2(cos(phi), sin(phi));
	vec2 ep_out  = vec2(-er_out.y, er_out.x);
	vec2 tgt      = er_out * ((l / exit_r) * ld) + ep_out * (exit_r * pd);
	vec3 eq_exit  = normalize(vec3(tgt, 0.0));
	res.exit_direction = normalize(rot_quat(eq_exit, irot));

	if (seam_ok) {
		float sl = -source_side * 0.1;
		float sr = sqrt(max(sl * sl + 1.0, 1e-12));
		vec2 ser  = vec2(cos(seam_phi), sin(seam_phi));
		vec2 sep  = vec2(-ser.y, ser.x);
		vec2 stgt = ser * ((sl / sr) * seam_ld) + sep * (sr * seam_pd);
		res.surface_direction = normalize(rot_quat(normalize(vec3(stgt, 0.0)), irot));
	}

	return res;
}

// ===========================================================================
// Vertex  (clip-space fullscreen quad)
// ===========================================================================

void vertex() { POSITION = vec4(VERTEX.xy, 1.0, 1.0); }

// ===========================================================================
// Fragment
// ===========================================================================

void fragment() {
	vec2 ndc = SCREEN_UV * 2.0 - 1.0;
	vec3 ray_world = normalize(u_cam_forward
		+ u_cam_right * ndc.x * u_tan_fov * u_aspect
		- u_cam_up    * ndc.y * u_tan_fov);

	float b = max(u_throat_r, 1e-6);

	vec3 mouth_pos_a = u_mouth_a_pos;
	vec3 mouth_pos_b = u_mouth_b_pos;

	// Find the nearest mouth that this ray enters.
	float mt_a, i2_a;
	bool  hit_a = ray_mouth_candidate(u_cam_pos, ray_world, mouth_pos_a, b, mt_a, i2_a);
	float mt_b, i2_b;
	bool  hit_b = ray_mouth_candidate(u_cam_pos, ray_world, mouth_pos_b, b, mt_b, i2_b);

	bool a_first = hit_a && (!hit_b || mt_a < mt_b || (abs(mt_a - mt_b) < 1e-5 && i2_a < i2_b));
	bool entered = hit_a || hit_b;

	vec3 col = vec3(0.0);

	if (entered) {
		int   best   = a_first ? 0 : 1;
		vec3  mpos   = a_first ? mouth_pos_a : mouth_pos_b;
		vec3  mx     = a_first ? u_mouth_a_x : u_mouth_b_x;
		vec3  my     = a_first ? u_mouth_a_y : u_mouth_b_y;
		vec3  mz     = a_first ? u_mouth_a_z : u_mouth_b_z;
		float msign  = a_first ? 1.0 : -1.0;
		int   target = a_first ? 1 : 0;
		vec3  tpos   = a_first ? mouth_pos_b : mouth_pos_a;
		vec3  tx     = a_first ? u_mouth_b_x : u_mouth_a_x;
		vec3  ty     = a_first ? u_mouth_b_y : u_mouth_a_y;
		vec3  tz     = a_first ? u_mouth_b_z : u_mouth_a_z;

		vec3 pos_loc = world_to_local(u_cam_pos, mpos, mx, my, mz) / b;
		vec3 dir_loc = normalize(world_to_local(ray_world, mpos, mx, my, mz));

		// pos_loc is normalized by b above, so the Ellis integrator must use
		// the normalized throat radius. Passing the world radius here mixes
		// metres with throat units and collapses every hit into the black
		// unresolved branch.
		GeodesicResult gr = trace_ellis(pos_loc, dir_loc, msign, 1.0);

		if (gr.escaped) {
			if (gr.crossed) {
				// Tube seam: the ray leaves the far cap of the target mouth in
				// the direction it entered with, never mirrored.
				vec3 exit_world = normalize(local_to_world(dir_loc, tpos, tx, ty, tz));
				if (target == 0) {
					col = sample_sky(u_sky_a, exit_world);
				} else {
					col = sample_sky(u_sky_b, exit_world);
				}
			} else if (gr.min_abs_l <= 0.2) {
				col = vec3(0.0);
			} else {
				vec3 exit_world = normalize(local_to_world(
					gr.exit_direction, mpos, mx, my, mz));
				if (best == 0) {
					col = sample_sky(u_sky_a, exit_world);
				} else {
					col = sample_sky(u_sky_b, exit_world);
				}
			}
		} else {
			// The finite integration budget is a continuation state, not a
			// visible diagnostic color. Keep the unresolved ray dark until the
			// budget is sufficient; never paint the physical frame magenta.
			col = vec3(0.0);
		}
	} else {
		col = sample_sky(u_sky_a, ray_world);
	}

	ALBEDO = clamp(col, vec3(0.0), vec3(64.0));
	ALPHA  = 1.0;
}