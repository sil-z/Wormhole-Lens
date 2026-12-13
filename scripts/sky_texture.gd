## Sky textures for the demo scene, baked on the CPU into equirectangular
## panoramas. The tracer samples a panorama by ray direction, so a ray bent by
## the lens picks up the star or gradient that lies in its exit direction.
##
## Both bakers are pure functions: the same arguments give the same pixels, and
## nothing depends on a scene tree or on hidden state.
class_name SkyTexture
extends RefCounted

const TAU := 6.28318530717958647692
const PI := 3.14159265358979323846

## Star panorama, black background.
## Stars are spread uniformly over the sphere, so a deflected ray shows the star
## that sits in its exit direction. Brightness follows a power law: many faint
## stars, few bright ones. The map matches the shader: x = phi/2pi + 0.5 wraps,
## y = theta/pi with theta measured from +Z at the top row.
static func render_equirect(seed_val: int, width: int = 2048, height: int = 1024) -> ImageTexture:
	var rng := RandomNumberGenerator.new()
	rng.seed = seed_val
	var img := Image.create(width, height, false, Image.FORMAT_RGB8)
	img.fill(Color(0.0, 0.0, 0.0, 1.0))   # deep space, no gradient
	var count := 40000
	var palette: Array[float] = [5200.0, 6000.0, 6800.0, 8500.0, 11000.0, 16000.0, 24000.0]
	for i in count:
		# Uniform direction: rejection sampling keeps the rng sequence fixed.
		var p := Vector3.ZERO
		while true:
			p = Vector3(rng.randf() * 2.0 - 1.0, rng.randf() * 2.0 - 1.0, rng.randf() * 2.0 - 1.0)
			if p.length_squared() <= 1.0 and p.length_squared() > 1e-6:
				break
		p = p.normalized()
		var theta := acos(clampf(p.z, -1.0, 1.0))
		var phi := atan2(p.y, p.x)
		var cx := (phi / TAU + 0.5) * width
		var cy := (theta / PI) * height
		var bright := 0.18 + 0.82 * pow(rng.randf(), 1.8)
		var bb := bb_color(palette[int(rng.randf() * palette.size())])
		var chroma := bb / maxf(maxf(bb.x, bb.y), bb.z)
		var col := chroma * bright
		# Round star: every neighbour inside the radius fades by a radial gaussian.
		var rad := 1.5 + rng.randf() * 1.0
		var reach := 3
		var sigma2 := 0.8
		for dy in range(-reach, reach + 1):
			for dx in range(-reach, reach + 1):
				var d2 := float(dx * dx + dy * dy)
				if d2 > rad * rad:
					continue
				var wgt := exp(-d2 / sigma2) * 0.65
				var px := posmod(int(cx) + dx, width)
				var py := int(cy) + dy
				if py < 0 or py >= height:
					continue
				var base := img.get_pixel(px, py)
				img.set_pixel(px, py, Color(
					minf(base.r + col.x * wgt, 1.0),
					minf(base.g + col.y * wgt, 1.0),
					minf(base.b + col.z * wgt, 1.0), 1.0))
	# Mipmaps keep the dense star field from aliasing where the lens minifies it.
	img.generate_mipmaps()
	return ImageTexture.create_from_image(img)

## Daylight panorama: zenith to horizon gradient, a sun disc and a glow centred
## on `sun_direction`. Same map as render_equirect, so the sun lands in the world
## direction it is given.
static func render_day_sky(width: int = 1024, height: int = 512,
		sun_direction: Vector3 = Vector3(-0.541, 0.455, 0.707).normalized()) -> ImageTexture:
	var img := Image.create(width, height, false, Image.FORMAT_RGB8)
	var zenith := Color(0.24, 0.52, 0.93)
	var horizon := Color(0.72, 0.87, 0.98)
	var below := Color(0.55, 0.62, 0.68)   # under the horizon, only softens the filter edge
	var sun := sun_direction.normalized()
	var sun_radius := 0.045                # angular radius of the disc, rad
	var glow_sigma := 0.16                 # angular width of the glow, rad
	var glow_gain := 0.35
	# Per-row and per-column trigonometry, so the inner loop needs none.
	var st := PackedFloat32Array()
	var ct := PackedFloat32Array()
	st.resize(height)
	ct.resize(height)
	for y in height:
		var theta := (float(y) + 0.5) / float(height) * PI
		st[y] = sin(theta)
		ct[y] = cos(theta)
	var sp := PackedFloat32Array()
	var cp := PackedFloat32Array()
	sp.resize(width)
	cp.resize(width)
	for x in width:
		var phi := ((float(x) + 0.5) / float(width) - 0.5) * TAU
		sp[x] = sin(phi)
		cp[x] = cos(phi)
	for y in height:
		for x in width:
			# theta from +Z: dx = sinθ·cosφ, dy = sinθ·sinφ, dz = cosθ.
			var dx := st[y] * cp[x]
			var dy := st[y] * sp[x]
			var dz := ct[y]
			var col: Color
			if dy >= 0.0:
				col = horizon.lerp(zenith, pow(dy, 0.55))
			else:
				col = horizon.lerp(below, clampf(-dy * 2.0, 0.0, 1.0))
			var dot_sun := dx * sun.x + dy * sun.y + dz * sun.z
			if dot_sun > 0.82:   # within about 35° of the sun: the only place with extra cost
				var ang := acos(clampf(dot_sun, -1.0, 1.0))
				var glow := exp(-(ang * ang) / (2.0 * glow_sigma * glow_sigma)) * glow_gain
				var disc := 0.0
				if ang < sun_radius:
					disc = 1.0 - smoothstep(0.75, 1.0, ang / sun_radius)
				col = Color(
					minf(col.r + (glow + disc) * 1.0, 1.0),
					minf(col.g + (glow + disc) * 0.95, 1.0),
					minf(col.b + (glow + disc) * 0.84, 1.0), 1.0)
			img.set_pixel(x, y, col)
	img.generate_mipmaps()
	return ImageTexture.create_from_image(img)

## Blackbody colour from three wavelength samples per channel, normalised to
## white at 6600 K. Monotonic over the whole range, so it never turns green.
static func bb_color(t: float) -> Vector3:
	var s := Vector3(
		_planck(610.0, t) + _planck(650.0, t) + _planck(690.0, t),
		_planck(530.0, t) + _planck(560.0, t) + _planck(580.0, t),
		_planck(450.0, t) + _planck(480.0, t) + _planck(510.0, t))
	return s / Vector3(0.10947, 0.06133, 0.032814)

static func _planck(lambda_nm: float, t: float) -> float:
	var x := 1.4388e7 / (lambda_nm * t)   # hc/k in nm·K
	return 1.0 / (exp(x) - 1.0)
