# Follows OpenCV 5.1 (modules/geometry/src/convhull.cpp, rotcalipers.cpp and modules/core/src/types.cpp), Apache
# License 2.0: see NOTICE.md.
#
# The convex hull of a set of points, the rectangle of least area around them and its corners, as OpenCV's
# `convexHull`, `minAreaRect` and `boxPoints` define them, computed in Julia's own arithmetic.

"""
	convex_hull(points)

The convex hull of `points` (as (x, y)): the points at its corners, none on a straight stretch of it, once each,
counter-clockwise with y upwards (clockwise on a page, its y downwards), from the one of least x (and least y among
those). Fewer than three points, or points all on a line, give the two ends of the line.
"""
function convex_hull(points::AbstractVector{T}) where T <: NTuple{2, Real}
	p = sort!(unique(points))
	n = length(p)
	n <= 2 && return p
	turn(o, a, b) = (Float64(a[1]) - o[1]) * (Float64(b[2]) - o[2]) - (Float64(a[2]) - o[2]) * (Float64(b[1]) - o[1])
	hull = T[]
	for q in p
		while length(hull) >= 2 && turn(hull[end - 1], hull[end], q) <= 0
			pop!(hull)
		end
		push!(hull, q)
	end
	lower = length(hull) + 1
	for k in n - 1:-1:1
		q = p[k]
		while length(hull) >= lower && turn(hull[end - 1], hull[end], q) <= 0
			pop!(hull)
		end
		push!(hull, q)
	end
	pop!(hull)
	hull
end

"""
	min_area_rect(points) -> ((cx, cy), (width, height), angle)

The rectangle of least area around `points` (as (x, y)), as OpenCV's `minAreaRect` gives it: one of its sides lies
along a side of their convex hull (Freeman and Shapira 1975), tried in turn. Given as its centre, its width and height
and its angle in degrees, above 0 up to 90, as OpenCV's since 4.5.1: the width lies along that angle, the height
across it. No points give a rectangle of no size at (0, 0) and one point one at that point, both at 0 degrees; two
points the segment between them, its length the width, at its own angle.
"""
function min_area_rect(points::AbstractVector{<:NTuple{2, Real}})
	hull = convex_hull(points)
	n = length(hull)
	n == 0 && return ((0.0, 0.0), (0.0, 0.0), 0.0)
	n == 1 && return (Float64.(hull[1]), (0.0, 0.0), 0.0)
	if n == 2
		(ax, ay), (bx, by) = Float64.(hull[1]), Float64.(hull[2])
		return (((ax + bx) / 2, (ay + by) / 2), (hypot(bx - ax, by - ay), 0.0), atand(by - ay, bx - ax))
	end
	best_area = Inf
	centre, along, extent = (0.0, 0.0), (1.0, 0.0), (0.0, 0.0)
	for i in 1:n
		(ax, ay), (bx, by) = Float64.(hull[i]), Float64.(hull[mod1(i + 1, n)])
		length = hypot(bx - ax, by - ay)
		ux, uy = (bx - ax) / length, (by - ay) / length
		lo_u = hi_u = lo_v = hi_v = 0.0
		for q in hull
			dx, dy = q[1] - ax, q[2] - ay
			s, t = dx * ux + dy * uy, dy * ux - dx * uy
			lo_u, hi_u, lo_v, hi_v = min(lo_u, s), max(hi_u, s), min(lo_v, t), max(hi_v, t)
		end
		area = (hi_u - lo_u) * (hi_v - lo_v)
		if area < best_area
			best_area = area
			mu, mv = (lo_u + hi_u) / 2, (lo_v + hi_v) / 2
			centre = (ax + mu * ux - mv * uy, ay + mu * uy + mv * ux)
			along, extent = (ux, uy), (hi_u - lo_u, hi_v - lo_v)
		end
	end
	# the side whose direction lies above 0 up to 90 degrees (a side's direction taken to 180 degrees) is the width
	angle = mod(atand(along[2], along[1]), 180)
	0 < angle <= 90 ? (centre, extent, angle) : (centre, (extent[2], extent[1]), angle == 0 ? 90.0 : angle - 90)
end

"""
	box_points(rect) -> Vector{NTuple{2, Float64}}

The four corners of the rectangle `rect` (centre, width and height, angle in degrees), as OpenCV's `boxPoints` gives
them: the first at the end of the height and the start of the width (the bottom left on a page when the angle is 0),
the others in turn around it.
"""
function box_points(rect)
	(cx, cy), (w, h), angle = rect
	b, a = cosd(angle) / 2, sind(angle) / 2
	p1 = (cx - a * h - b * w, cy + b * h - a * w)
	p2 = (cx + a * h - b * w, cy - b * h - a * w)
	[p1, p2, (2cx - p1[1], 2cy - p1[2]), (2cx - p2[1], 2cy - p2[2])]
end
