// Fullscreen presenter for wormhole_world_trace.glsl. Anti-aliasing runs here,
// not in the tracer: a second traced ray per pixel costs about as much as the
// first, an edge filter costs a few texture fetches.
shader_type spatial;
render_mode unshaded, cull_disabled, fog_disabled, depth_test_disabled, depth_draw_never;

uniform sampler2D u_trace_output;
uniform float u_edge_threshold = 0.06; // luma range below which a pixel counts as flat
uniform float u_aa_strength : hint_range(0.0, 1.0) = 1.0; // 1 = full FXAA, 0 = off

float luma(vec3 c) {
	return dot(c, vec3(0.299, 0.587, 0.114));
}

vec3 sample_trace(vec2 uv) {
	vec3 encoded = texture(u_trace_output, vec2(uv.x, 1.0 - uv.y)).rgb; // compute writes row 0 at the bottom
	return pow(encoded, vec3(2.2)); // stored as sRGB for 8-bit precision
}

// FXAA 3.11 by Timothy Lottes (NVIDIA): the gradient axis, the tap positions
// and the local range check follow the original. The fetch is a lookup in the
// traced texture. Blend along the edge the corner gradients imply, and drop the
// blend when it leaves the local luma range.
vec3 anti_aliased(vec2 uv, vec2 texel) {
	vec3 rgb_m = sample_trace(uv);
	float l_m = luma(rgb_m);
	float l_nw = luma(sample_trace(uv + vec2(-1.0, -1.0) * texel));
	float l_ne = luma(sample_trace(uv + vec2(1.0, -1.0) * texel));
	float l_sw = luma(sample_trace(uv + vec2(-1.0, 1.0) * texel));
	float l_se = luma(sample_trace(uv + vec2(1.0, 1.0) * texel));
	float l_min = min(l_m, min(min(l_nw, l_ne), min(l_sw, l_se)));
	float l_max = max(l_m, max(max(l_nw, l_ne), max(l_sw, l_se)));
	if (l_max - l_min < max(u_edge_threshold, l_max * 0.125)) { // flat: no edge
		return rgb_m;
	}
	vec2 dir = vec2(-((l_nw + l_ne) - (l_sw + l_se)), (l_nw + l_sw) - (l_ne + l_se));
	float reduce = max((abs(dir.x) + abs(dir.y)) * 0.015625, 1.0 / 128.0);
	dir = clamp(dir * (1.0 / (min(abs(dir.x), abs(dir.y)) + reduce)),
		vec2(-8.0), vec2(8.0)) * texel;
	vec3 rgb_a = 0.5 * (sample_trace(uv + dir * (1.0 / 3.0 - 0.5))
		+ sample_trace(uv + dir * (2.0 / 3.0 - 0.5)));
	vec3 rgb_b = rgb_a * 0.5 + 0.25 * (sample_trace(uv + dir * -0.5)
		+ sample_trace(uv + dir * 0.5));
	float l_b = luma(rgb_b);
	if (l_b < l_min || l_b > l_max) {
		rgb_b = rgb_a;
	}
	return mix(rgb_m, rgb_b, u_aa_strength);
}

void vertex() {
	POSITION = vec4(VERTEX.xy, 1.0, 1.0);
}

void fragment() {
	vec2 texel = 1.0 / vec2(textureSize(u_trace_output, 0));
	ALBEDO = anti_aliased(UV, texel);
	ALPHA = 1.0;
}
