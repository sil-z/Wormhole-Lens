## Analytic planet: a sphere the tracer intersects directly, so it costs one
## ray-sphere test and no triangles. The surface is a latitude/longitude grid
## and the sun from the lens module lights it.
extends Node3D
class_name PlanetBody

const VEC4_PER_PLANET := 4

@export var radius := 30000.0
@export var surface_color := Color(0.16, 0.38, 0.72) # lit face
@export var grid_color := Color(0.09, 0.23, 0.48) # the other grid square
@export_range(1.0, 90.0, 1.0) var grid_latitude_degrees := 12.0 # row height
@export_range(1.0, 90.0, 1.0) var grid_longitude_degrees := 12.0 # column width
@export_range(0.0, 1.0, 0.01) var grid_contrast := 0.6
@export var enabled := true

func center() -> Vector3:
	return global_position

## Point on the surface along a unit direction from the center.
func surface_point(direction: Vector3) -> Vector3:
	return global_position + direction.normalized() * radius

## Sphere record for the tracer: center+radius, colours, grid, flags.
func pack() -> PackedFloat32Array:
	var data := PackedFloat32Array()
	var base := surface_color.srgb_to_linear()
	var grid := grid_color.srgb_to_linear()
	_append_vec4(data, global_position, maxf(radius, 1.0))
	_append_vec4(data, Vector3(base.r, base.g, base.b), grid_contrast)
	_append_vec4(data, Vector3(grid.r, grid.g, grid.b), 1.0 if enabled else 0.0)
	_append_vec4(data, Vector3(grid_latitude_degrees, grid_longitude_degrees, 0.0), 0.0)
	return data

func _append_vec4(data: PackedFloat32Array, value: Vector3, w: float) -> void:
	data.append(value.x)
	data.append(value.y)
	data.append(value.z)
	data.append(w)
