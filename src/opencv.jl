# Ported from OpenCV 4.10 (modules/imgproc/src/imgwarp.cpp, drawing.cpp, morph.dispatch.cpp, thresh.cpp,
# shapedescr.cpp and convhull.cpp, and modules/core/src/matmul.simd.hpp) and from its Carotene library for Arm
# processors (3rdparty/carotene/src/colorconvert.cpp, div.cpp and intrinsics.hpp), Apache License 2.0: see NOTICE.md.
#
# OpenCV's routines as PaddleX calls them to cut the regions PP-DocLayoutV4 finds out of their page and to split a
# displayed formula into its rows (doclayoutcrops.jl and formulasplit.jl), each giving what OpenCV gives, pixel for
# pixel, as it runs on Arm processors, where Carotene takes over the grey of a page and division. An image of one band
# is a matrix of rows by columns, as OpenCV holds it; a page is Seshat's (bands, width, height), in red, green and blue.

"""
The grey of the page `image` (bands, width, height), rows by columns, as OpenCV's `cvtColor` (`COLOR_BGR2GRAY`) finds
it with Carotene: 9798 red, 19235 green and 3735 blue in 32768ths, rounded. A page of one band is its own grey, as the
three equal bands OpenCV reads it as give it back.
"""
function opencv_grey(image::AbstractArray{UInt8, 3})
	bands, width, height = size(image)
	grey = Matrix{UInt8}(undef, height, width)
	@inbounds for y in 1:height, x in 1:width
		grey[y, x] = bands < 3 ? image[1, x, y] :
			UInt8((Int(image[1, x, y]) * 9798 + Int(image[2, x, y]) * 19235 + Int(image[3, x, y]) * 3735 + 16384) >> 15)
	end
	grey
end

"""
The reciprocal of `x` as Carotene finds it: the estimate of Arm's `FRECPE` instruction, to 8 bits, refined by two
steps of Newton's method, each of Arm's fused `FRECPS` (2 - x r, rounded once) and a product.
"""
function carotene_reciprocal(x::Float32)
	bits = reinterpret(UInt32, x)
	scaled = 0x100 | Int((bits >> 15) & 0xff)
	estimate = (div(1 << 19, 2scaled + 1) + 1) >> 1
	r = reinterpret(Float32, UInt32(253 - Int((bits >> 23) & 0xff)) << 23 | UInt32(estimate & 0xff) << 15)
	r = fma(-x, r, 2.0f0) * r
	fma(-x, r, 2.0f0) * r
end

"""
`a` times `scale` over `b`, byte by byte, as OpenCV's `divide` finds it with Carotene: 0 where `b` is 0; the bytes in
the order OpenCV holds them (row by row) by 16 and then by 8 as a product with `carotene_reciprocal`, the last few
by a division, rounded to even and cut to 0 to 255.
"""
function carotene_divide(a::Matrix{UInt8}, b::Matrix{UInt8}, scale::Float32)
	height, width = size(a)
	n = height * width
	out = Matrix{UInt8}(undef, height, width)
	wide = n >= 15 ? n - 15 : 0
	narrow = n >= 7 ? n - 7 : 0
	vector = 0
	while vector < wide
		vector += 16
	end
	while vector < narrow
		vector += 8
	end
	@inbounds for k in 0:n - 1
		y, x = divrem(k, width) .+ 1
		p, q = a[y, x], b[y, x]
		out[y, x] = if q == 0
			0x00
		elseif k < vector
			UInt8(min(255, round(Int, Float32(p) * scale * carotene_reciprocal(Float32(q)), RoundNearest)))
		else
			UInt8(clamp(round(Int, scale * Float32(p) / Float32(q), RoundNearest), 0, 255))
		end
	end
	out
end

"""
The threshold Otsu's method chooses for `image`, as OpenCV's `threshold` (`THRESH_OTSU`) finds it: the grey that
best separates the histogram's two classes, by the variance between them, in double precision.
"""
function otsu_threshold(image::AbstractMatrix{UInt8})
	counts = zeros(Int, 256)
	for v in image
		counts[v + 1] += 1
	end
	scale = 1 / length(image)
	mu = 0.0
	for i in 0:255
		mu += i * Float64(counts[i + 1])
	end
	mu *= scale
	mu1 = q1 = 0.0
	best_sigma = 0.0
	best = 0
	for i in 0:255
		p = counts[i + 1] * scale
		mu1 *= q1
		q1 += p
		q2 = 1.0 - q1
		(min(q1, q2) < eps(Float32) || max(q1, q2) > 1.0 - eps(Float32)) && continue
		mu1 = (mu1 + i * p) / q1
		mu2 = (mu - q1 * mu1) / q2
		sigma = q1 * q2 * (mu1 - mu2) * (mu1 - mu2)
		if sigma > best_sigma
			best_sigma = sigma
			best = i
		end
	end
	best
end

"""
The ink of `image` by Otsu's threshold, as OpenCV's `threshold` (`THRESH_BINARY_INV + THRESH_OTSU`) marks it: 255 at
or below the threshold, 0 above it.
"""
function otsu_ink(image::AbstractMatrix{UInt8})
	t = otsu_threshold(image)
	map(v -> v > t ? 0x00 : 0xff, image)
end

"""
OpenCV's elliptic structuring element of `width` by `height` (`getStructuringElement`, `MORPH_ELLIPSE`), rows by
columns: in each row, the columns within the ellipse's half width at that height, rounded to even.
"""
function opencv_ellipse(width::Int, height::Int)
	element = falses(height, width)
	(width, height) == (1, 1) && return trues(1, 1)
	r, c = height ÷ 2, width ÷ 2
	inv_r2 = r > 0 ? 1 / (Float64(r) * r) : 0.0
	for i in 0:height - 1
		dy = i - r
		abs(dy) <= r || continue
		dx = round(Int, c * sqrt((r * r - dy * dy) * inv_r2), RoundNearest)
		element[i + 1, max(c - dx, 0) + 1:min(c + dx + 1, width)] .= true
	end
	element
end

"""
The dilation (`dilate = true`) or erosion of `image` by `element` (rows by columns), as OpenCV's `dilate` and `erode`
find it with their default border: the largest or smallest of the pixels at the element's places around each pixel,
the element anchored at its middle (its half width and height, rounded down) and not mirrored, pixels beyond the
image left out.
"""
function opencv_morphology(image::AbstractMatrix{UInt8}, element::AbstractMatrix{Bool}, dilate::Bool)
	height, width = size(image)
	ay, ax = size(element, 1) ÷ 2, size(element, 2) ÷ 2
	init = dilate ? 0x00 : 0xff
	pick(u, v) = dilate ? max(u, v) : min(u, v)
	if all(element)
		# a rectangle, by its rows and then its columns
		across = similar(image)
		@inbounds for y in 1:height, x in 1:width
			v = init
			for xx in max(1, x - ax):min(width, x - ax + size(element, 2) - 1)
				v = pick(v, image[y, xx])
			end
			across[y, x] = v
		end
		out = similar(image)
		@inbounds for x in 1:width, y in 1:height
			v = init
			for yy in max(1, y - ay):min(height, y - ay + size(element, 1) - 1)
				v = pick(v, across[yy, x])
			end
			out[y, x] = v
		end
		return out
	end
	runs = [(i - 1 - ay, first(r) - 1 - ax, last(r) - 1 - ax) for i in axes(element, 1)
		for r in (findfirst(element[i, :]):findlast(element[i, :]),) if any(element[i, :])]
	out = similar(image)
	@inbounds for x in 1:width, y in 1:height
		v = init
		for (dy, dx1, dx2) in runs
			yy = y + dy
			1 <= yy <= height || continue
			for xx in max(1, x + dx1):min(width, x + dx2)
				v = pick(v, image[yy, xx])
			end
		end
		out[y, x] = v
	end
	out
end

"""OpenCV's closing of `image` by `element` (`morphologyEx`, `MORPH_CLOSE`): its dilation, then its erosion."""
opencv_close(image::AbstractMatrix{UInt8}, element::AbstractMatrix{Bool}) =
	opencv_morphology(opencv_morphology(image, element, true), element, false)

"""OpenCV's opening of `image` by `element` (`morphologyEx`, `MORPH_OPEN`): its erosion, then its dilation."""
opencv_open(image::AbstractMatrix{UInt8}, element::AbstractMatrix{Bool}) =
	opencv_morphology(opencv_morphology(image, element, false), element, true)

"""
The pieces of ink of `ink` (its pixels other than 0), touching across sides or corners, as OpenCV's
`connectedComponentsWithStats` finds them: the piece of each pixel (`labels`, 0 for none) and, for each piece, its
left, top, width, height and area (`stats`, one row each, the background left out). The pieces are numbered in the
order their first pixels come, row by row, where OpenCV's may come in another order.
"""
function connected_components(ink::AbstractMatrix)
	height, width = size(ink)
	labels = zeros(Int32, height, width)
	parent = Int32[]
	function root(i)
		while parent[i] != i
			parent[i] = parent[parent[i]]
			i = parent[i]
		end
		i
	end
	@inbounds for y in 1:height, x in 1:width
		ink[y, x] == 0 && continue
		label = Int32(0)
		for (dy, dx) in ((-1, -1), (-1, 0), (-1, 1), (0, -1))
			yy, xx = y + dy, x + dx
			(1 <= yy && 1 <= xx <= width) || continue
			other = labels[yy, xx]
			other == 0 && continue
			if label == 0
				label = root(other)
			else
				a, b = root(label), root(other)
				a != b && (parent[max(a, b)] = min(a, b))
				label = min(a, b)
			end
		end
		if label == 0
			push!(parent, Int32(length(parent) + 1))
			label = Int32(length(parent))
		end
		labels[y, x] = label
	end
	# the pieces numbered in the order their first pixels come, row by row
	number = zeros(Int32, length(parent))
	count = 0
	stats = Vector{NTuple{5, Int}}()
	bounds = Vector{Vector{Int}}()
	@inbounds for y in 1:height, x in 1:width
		labels[y, x] == 0 && continue
		r = root(labels[y, x])
		if number[r] == 0
			count += 1
			number[r] = count
			push!(bounds, [x, y, x, y, 0])
		end
		k = number[r]
		labels[y, x] = k
		b = bounds[k]
		b[1], b[2], b[3], b[4], b[5] = min(b[1], x), min(b[2], y), max(b[3], x), max(b[4], y), b[5] + 1
	end
	table = Matrix{Int}(undef, count, 5)
	for (k, b) in enumerate(bounds)
		table[k, :] .= (b[1] - 1, b[2] - 1, b[3] - b[1] + 1, b[4] - b[2] + 1, b[5])
	end
	(labels = labels, stats = table)
end

# --- Polygons -------------------------------------------------------------------------------------------------------

"""
The points of the line from `p1` to `p2` (whole pixels, as (x, y)) within an image of `width` by `height`, as
OpenCV's `LineIterator` steps along it with 8 neighbours, from left to right, after `clipLine` cuts it to the image;
none when it misses the image.
"""
function opencv_line_points(p1::NTuple{2, Int}, p2::NTuple{2, Int}, width::Int, height::Int)
	x1, y1 = p1
	x2, y2 = p2
	if !(0 <= x1 < width && 0 <= x2 < width && 0 <= y1 < height && 0 <= y2 < height)
		(x1, y1), (x2, y2), inside = clip_line(width, height, (x1, y1), (x2, y2))
		inside || return NTuple{2, Int}[]
	end
	sx = sy = 1
	dx, dy = x2 - x1, y2 - y1
	if dx < 0
		dx, dy = -dx, -dy
		x1, y1 = x2, y2
	end
	if dy < 0
		dy = -dy
		sy = -1
	end
	vertical = dy > dx
	vertical && ((dx, dy) = (dy, dx))
	err = dx - 2dy
	points = NTuple{2, Int}[]
	x, y = x1, y1
	for _ in 1:dx + 1
		push!(points, (x, y))
		minor = err < 0
		err += -2dy + (minor ? 2dx : 0)
		if vertical
			y += sy
			minor && (x += sx)
		else
			x += sx
			minor && (y += sy)
		end
	end
	points
end

"""
OpenCV's `clipLine`: the line from `p1` to `p2` cut to an image of `width` by `height`, its ends moved along it to
the edges in integer steps, and whether it lies within the image; its ends may have moved when it does not.
"""
function clip_line(width::Int, height::Int, p1::NTuple{2, Int}, p2::NTuple{2, Int})
	(width <= 0 || height <= 0) && return (p1, p2, false)
	right, bottom = width - 1, height - 1
	x1, y1 = p1
	x2, y2 = p2
	code(x, y) = (x < 0) + (x > right) * 2 + (y < 0) * 4 + (y > bottom) * 8
	c1, c2 = code(x1, y1), code(x2, y2)
	if (c1 & c2) == 0 && (c1 | c2) != 0
		if c1 & 12 != 0
			a = c1 < 8 ? 0 : bottom
			x1 += trunc(Int, Float64(a - y1) * (x2 - x1) / (y2 - y1))
			y1 = a
			c1 = (x1 < 0) + (x1 > right) * 2
		end
		if c2 & 12 != 0
			a = c2 < 8 ? 0 : bottom
			x2 += trunc(Int, Float64(a - y2) * (x2 - x1) / (y2 - y1))
			y2 = a
			c2 = (x2 < 0) + (x2 > right) * 2
		end
		if (c1 & c2) == 0 && (c1 | c2) != 0
			if c1 != 0
				a = c1 == 1 ? 0 : right
				y1 += trunc(Int, Float64(a - x1) * (y2 - y1) / (x2 - x1))
				x1 = a
				c1 = 0
			end
			if c2 != 0
				a = c2 == 1 ? 0 : right
				y2 += trunc(Int, Float64(a - x2) * (y2 - y1) / (x2 - x1))
				x2 = a
				c2 = 0
			end
		end
	end
	((x1, y1), (x2, y2), (c1 | c2) == 0)
end

"""
Fills the polygon `points` (whole pixels, as (x, y)) of `image` (rows by columns) with `value`, as OpenCV's `fillPoly`
does with 8 neighbours: each side drawn as a line (`opencv_line_points`), then the rows between the sides filled,
their places along each row followed in fixed point of 65536ths.
"""
function fill_poly!(image::AbstractMatrix, points::AbstractVector{NTuple{2, Int}}, value)
	height, width = size(image)
	shift = 16
	one = Int64(1) << shift
	edges = NTuple{4, Int64}[]   # (y0, y1, x, dx)
	n = length(points)
	p0 = (Int64(points[n][1]) << shift, Int64(points[n][2]))
	for i in 1:n
		p1 = (Int64(points[i][1]) << shift, Int64(points[i][2]))
		t0 = ((p0[1] + (one >> 1)) >> shift, p0[2])
		t1 = ((p1[1] + (one >> 1)) >> shift, p1[2])
		for (x, y) in opencv_line_points((Int(t0[1]), Int(t0[2])), (Int(t1[1]), Int(t1[2])), width, height)
			image[y + 1, x + 1] = value
		end
		c0, c1 = p0, p1
		if !(0 <= t0[1] < width && 0 <= t1[1] < width && 0 <= t0[2] < height && 0 <= t1[2] < height)
			(a, b), (c, d), _ = clip_line(width, height, (Int(t0[1]), Int(t0[2])), (Int(t1[1]), Int(t1[2])))
			if b != d
				c0, c1 = (Int64(a) << shift, Int64(b)), (Int64(c) << shift, Int64(d))
			end
		else
			c0, c1 = (p0[1] + (one >> 1), p0[2]), (p1[1] + (one >> 1), p1[2])
		end
		if p0[2] != p1[2]
			dx = div(c1[1] - c0[1], c1[2] - c0[2])
			if p0[2] < p1[2]
				push!(edges, (p0[2], p1[2], c0[1] + (p0[2] - c0[2]) * dx, dx))
			else
				push!(edges, (p1[2], p0[2], c1[1] + (p1[2] - c1[2]) * dx, dx))
			end
		end
		p0 = p1
	end
	fill_edges!(image, edges, value)
end

"""OpenCV's `FillEdgeCollection` with 8 neighbours: the rows of `image` between the `edges` of a polygon filled."""
function fill_edges!(image::AbstractMatrix, edges::Vector{NTuple{4, Int64}}, value)
	height, width = size(image)
	shift = 16
	total = length(edges)
	total < 2 && return image
	ymin, ymax = typemax(Int), typemin(Int)
	xmin, xmax = typemax(Int64), -one(Int64)
	for (y0, y1, x, dx) in edges
		x1 = x + (y1 - y0) * dx
		ymin, ymax = min(ymin, y0), max(ymax, y1)
		xmin, xmax = min(xmin, x, x1), max(xmax, x, x1)
	end
	(ymax < 0 || ymin >= height || xmax < 0 || xmin >= Int64(width) << shift) && return image
	sort!(edges; by = e -> (e[1], e[3], e[4]))
	# the edges as a linked list, as OpenCV keeps them: their place along the row, step and lower end
	ex = [e[3] for e in edges]
	edx = [e[4] for e in edges]
	ey0 = [Int(e[1]) for e in edges]
	ey1 = [Int(e[2]) for e in edges]
	push!(ey0, typemax(Int))
	next = zeros(Int, total + 1)
	head = 0                       # the list starts after a sentinel, 0
	nextof(k) = k == 0 ? head : next[k]
	function setnext!(k, v)
		k == 0 ? (head = v) : (next[k] = v)
	end
	xof(k) = ex[k]
	i = 1
	ymax = min(ymax, height)
	y = ey0[1]
	while y < ymax
		draw = false
		clipline = y < 0
		prelast = 0
		last = nextof(0)
		while last != 0 || ey0[i] == y
			if last != 0 && ey1[last] == y
				setnext!(prelast, nextof(last))
				last = nextof(last)
				continue
			end
			keep_prelast = prelast
			if last != 0 && (ey0[i] > y || xof(last) < ex[i])
				prelast = last
				last = nextof(last)
			elseif i <= total
				setnext!(prelast, i)
				next[i] = last
				prelast = i
				i += 1
			else
				break
			end
			if draw
				if !clipline
					a, b = xof(keep_prelast), xof(prelast)
					x1, x2 = a > b ? (b >> shift, a >> shift) : (a >> shift, b >> shift)
					if x1 < width && x2 >= 0
						for x in max(x1, 0):min(x2, width - 1)
							image[y + 1, x + 1] = value
						end
					end
				end
				ex[keep_prelast] += edx[keep_prelast]
				ex[prelast] += edx[prelast]
			end
			draw = !draw
		end
		# the active edges sorted by their places, by bubble sort
		keep_prelast = -1
		while true
			prelast = 0
			last = nextof(0)
			last_exchange = -1
			while last != keep_prelast && last != 0 && next[last] != 0
				te = next[last]
				if ex[last] > ex[te]
					setnext!(prelast, te)
					next[last] = next[te]
					next[te] = last
					prelast = te
					last_exchange = prelast
				else
					prelast = last
					last = te
				end
			end
			last_exchange == -1 && break
			keep_prelast = last_exchange
			(keep_prelast == nextof(0) || keep_prelast == 0) && break
		end
		y += 1
	end
	image
end

"""
The points `points` taken through the perspective transform `m`, as OpenCV's `perspectiveTransform` takes them, in the
precision of the points: each divided by its third coordinate, all in double precision, `(0, 0)` where that is
within single precision's epsilon of 0.
"""
function opencv_perspective(points::AbstractVector{NTuple{2, T}}, m::AbstractMatrix{Float64}) where T <: AbstractFloat
	map(points) do (x, y)
		w = x * m[3, 1] + y * m[3, 2] + m[3, 3]
		abs(w) > eps(Float32) || return (zero(T), zero(T))
		w = 1 / w
		(T((x * m[1, 1] + y * m[1, 2] + m[1, 3]) * w), T((x * m[2, 1] + y * m[2, 2] + m[2, 3]) * w))
	end
end

"""The area of the polygon `points`, as OpenCV's `contourArea` finds it: the shoelace sum in double precision of its single-precision points, halved."""
function contour_area(points::AbstractVector{<:NTuple{2, Real}})
	area = 0.0
	px, py = Float32.(points[end])
	for (x, y) in points
		x, y = Float32(x), Float32(y)
		area += Float64(px) * y - Float64(py) * x
		px, py = x, y
	end
	abs(area * 0.5)
end

"""Whether the polygon `points` is convex, as OpenCV's `isContourConvex` finds it in single precision: its turns all the same way, none straight."""
function contour_convex(points::AbstractVector{<:NTuple{2, Real}})
	n = length(points)
	n == 0 && return false
	px, py = Float32.(points[mod1(n - 1, n)])
	cx, cy = Float32.(points[n])
	dx0, dy0 = cx - px, cy - py
	orientation = 0
	for i in 1:n
		px, py = cx, cy
		cx, cy = Float32.(points[i])
		dx, dy = cx - px, cy - py
		dxdy0, dydx0 = dx * dy0, dy * dx0
		orientation |= dydx0 > dxdy0 ? 1 : dydx0 < dxdy0 ? 2 : 3
		orientation == 3 && return false
		dx0, dy0 = dx, dy
	end
	true
end

"""
The perspective transform from the four points `source` to the four points `target`, as OpenCV's
`getPerspectiveTransform` finds it: the products of its system in single precision, solved by OpenCV's LU
decomposition with partial pivoting.
"""
function perspective_transform(source::AbstractVector{NTuple{2, Float32}}, target::AbstractVector{NTuple{2, Float32}})
	A, b = zeros(8, 8), zeros(8)
	for i in 1:4
		(x, y), (u, v) = source[i], target[i]
		A[i, 1:3] .= (x, y, 1.0)
		A[i + 4, 4:6] .= (x, y, 1.0)
		A[i, 7:8] .= (-x * u, -y * u)
		A[i + 4, 7:8] .= (-x * v, -y * v)
		b[i], b[i + 4] = u, v
	end
	for i in 1:8
		k = i
		for j in i + 1:8
			abs(A[j, i]) > abs(A[k, i]) && (k = j)
		end
		if k != i
			A[[i, k], i:8] = A[[k, i], i:8]
			b[i], b[k] = b[k], b[i]
		end
		d = -1 / A[i, i]
		for j in i + 1:8
			alpha = A[j, i] * d
			for k in i + 1:8
				A[j, k] += alpha * A[i, k]
			end
			b[j] += alpha * b[i]
		end
	end
	for i in 8:-1:1
		s = b[i]
		for k in i + 1:8
			s -= A[i, k] * b[k]
		end
		b[i] = s / A[i, i]
	end
	[b[1] b[2] b[3]; b[4] b[5] b[6]; b[7] b[8] 1.0]
end

# --- Warping --------------------------------------------------------------------------------------------------------

"""
Calls `f(x, y, X, Y)` for each pixel (`x`, `y`, from 0) of an image of `width` by `height` that `warpPerspective`
fills through the inverse transform `m`: `X` and `Y`, its place in the source in fixed point of 32nds of a pixel,
found as OpenCV finds them on Arm processors, in blocks of 16 rows and up to 1024 pixels, the first multiples of 16
of each block's columns with fused multiply-adds.
"""
function warp_places(f::F, m::AbstractMatrix{Float64}, width::Int, height::Int) where F
	block_height = min(16, height)
	block_width = min(1024 ÷ block_height, width)
	limit(z) = clamp(z, Float64(typemin(Int32)), Float64(typemax(Int32)))
	@inbounds for y in 0:height - 1, start in 0:block_width:width - 1
		x0 = m[1, 1] * start + m[1, 2] * y + m[1, 3]
		y0 = m[2, 1] * start + m[2, 2] * y + m[2, 3]
		w0 = m[3, 1] * start + m[3, 2] * y + m[3, 3]
		columns = min(block_width, width - start)
		fused = 16 * (columns ÷ 16)
		for x1 in 0:columns - 1
			if x1 < fused
				W = fma(m[3, 1], Float64(x1), w0)
				W = W != 0 ? 32 / W : 0.0
				X = round(Int, limit(fma(m[1, 1], Float64(x1), x0) * W))
				Y = round(Int, limit(fma(m[2, 1], Float64(x1), y0) * W))
			else
				W = w0 + m[3, 1] * x1
				W = W != 0 ? 32 / W : 0.0
				X = round(Int, limit((x0 + m[1, 1] * x1) * W))
				Y = round(Int, limit((y0 + m[2, 1] * x1) * W))
			end
			f(start + x1, y, X, Y)
		end
	end
end

"""
OpenCV's bilinear weights in 32768ths (`initInterTab2D`, `INTER_LINEAR`) of the four pixels around each of 32 by 32
fractions of a pixel: at no fraction, 32767 and 1, as OpenCV's table holds them, which give the pixel itself.
"""
const LINEAR_TABLE = let
	table = Array{Int}(undef, 4, 32 * 32)
	for fy in 0:31, fx in 0:31
		table[:, fy * 32 + fx + 1] .= ((32 - fy) * (32 - fx) * 32, (32 - fy) * fx * 32, fy * (32 - fx) * 32, fy * fx * 32)
	end
	table[:, 1] .= (32767, 0, 0, 1)
	table
end

"""
`image` (bands, width, height) taken through the perspective transform `m` (from its pixels to those of the result)
to an image of `width` by `height`, as OpenCV's `warpPerspective` does with bilinear interpolation and a constant
border of `border`: each pixel from the four around its place in `image` (`warp_places`), in 32768ths, those beyond
`image` taken as `border`.
"""
function warp_linear(image::AbstractArray{UInt8, 3}, m::AbstractMatrix{Float64}, width::Int, height::Int; border::UInt8 = 0xff)
	inverse = invert3(Matrix{Float64}(m))
	bands, w, h = size(image)
	out = Array{UInt8}(undef, bands, width, height)
	warp_places(inverse, width, height) do x, y, X, Y
		sx = clamp(X >> 5, -32768, 32767)
		sy = clamp(Y >> 5, -32768, 32767)
		@inbounds if sx >= w || sx + 1 < 0 || sy >= h || sy + 1 < 0
			out[:, x + 1, y + 1] .= border
		else
			weights = view(LINEAR_TABLE, :, (Y & 31) * 32 + (X & 31) + 1)
			inside(a, b) = 0 <= a < w && 0 <= b < h
			for band in 1:bands
				value(a, b) = inside(a, b) ? Int(image[band, a + 1, b + 1]) : Int(border)
				total = value(sx, sy) * weights[1] + value(sx + 1, sy) * weights[2] + value(sx, sy + 1) * weights[3] +
					value(sx + 1, sy + 1) * weights[4]
				out[band, x + 1, y + 1] = clamp((total + (1 << 14)) >> 15, 0, 255)
			end
		end
	end
	out
end
