# Follows OpenCV 5.1 (modules/imgproc/src/imgwarp.cpp, resize.cpp, drawing.cpp, morph.dispatch.cpp, thresh.cpp and
# connectedcomponents.cpp, and modules/geometry/src/shapedescr.cpp), Apache License 2.0: see NOTICE.md.
#
# OpenCV's routines as PaddleX calls them to cut the regions PP-DocLayoutV4 finds out of their page and to split a
# displayed formula into its rows (doclayoutcrops.jl and formulasplit.jl): what each does, computed in Julia's own
# arithmetic. An image of one band is a matrix of rows by columns, as OpenCV holds it; a page is Seshat's (bands,
# width, height), in red, green and blue.

"""
The grey of the page `image` (bands, width, height), rows by columns, as OpenCV's `cvtColor` (`COLOR_BGR2GRAY`) defines
it: 0.299 red, 0.587 green and 0.114 blue, rounded. A page of one band is its own grey.
"""
function opencv_grey(image::AbstractArray{UInt8, 3})
	bands, width, height = size(image)
	grey = Matrix{UInt8}(undef, height, width)
	@inbounds for y in 1:height, x in 1:width
		grey[y, x] = bands < 3 ? image[1, x, y] :
			UInt8(min(255, round(Int, 0.299 * image[1, x, y] + 0.587 * image[2, x, y] + 0.114 * image[3, x, y])))
	end
	grey
end

"""
`a` times `scale` over `b`, byte by byte, as OpenCV's `divide` defines it: 0 where `b` is 0, otherwise rounded and cut
to 0 to 255.
"""
function opencv_divide(a::Matrix{UInt8}, b::Matrix{UInt8}, scale::Real)
	out = similar(a)
	@inbounds for k in eachindex(a, b)
		out[k] = b[k] == 0 ? 0x00 : UInt8(clamp(round(Int, scale * a[k] / b[k]), 0, 255))
	end
	out
end

"""
The threshold Otsu's method chooses for `image`, as OpenCV's `threshold` (`THRESH_OTSU`) finds it: the grey that
best separates the histogram's two classes, by the variance between them.
"""
function otsu_threshold(image::AbstractMatrix{UInt8})
	counts = zeros(Int, 256)
	for v in image
		counts[v + 1] += 1
	end
	total = length(image)
	mu = sum(i * counts[i + 1] for i in 0:255) / total
	below = 0
	sum_below = 0
	best_sigma = 0.0
	best = 0
	for i in 0:255
		below += counts[i + 1]
		sum_below += i * counts[i + 1]
		(below == 0 || below == total) && continue
		q1 = below / total
		q2 = 1 - q1
		mu1 = sum_below / below
		mu2 = (mu - q1 * mu1) / q2
		sigma = q1 * q2 * (mu1 - mu2)^2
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
does with 8 neighbours: each side drawn as a line (`opencv_line_points`), then each row filled between the places
where the sides cross it, taken in pairs (even-odd), from the first whole pixel at or right of the one to the last at
or left of the other. A side counts on a row from its upper end down to just above its lower end.
"""
function fill_poly!(image::AbstractMatrix, points::AbstractVector{NTuple{2, Int}}, value)
	height, width = size(image)
	n = length(points)
	n == 0 && return image
	for i in 1:n, (x, y) in opencv_line_points(points[i == 1 ? n : i - 1], points[i], width, height)
		image[y + 1, x + 1] = value
	end
	crossings = Float64[]
	for y in max(minimum(last, points), 0):min(maximum(last, points), height - 1)
		empty!(crossings)
		for i in 1:n
			(x0, y0), (x1, y1) = points[i == 1 ? n : i - 1], points[i]
			y0 > y1 && ((x0, y0, x1, y1) = (x1, y1, x0, y0))
			y0 <= y < y1 && push!(crossings, x0 + (y - y0) * (x1 - x0) / (y1 - y0))
		end
		sort!(crossings)
		for k in 1:2:length(crossings) - 1
			for x in max(ceil(Int, crossings[k]), 0):min(floor(Int, crossings[k + 1]), width - 1)
				image[y + 1, x + 1] = value
			end
		end
	end
	image
end

"""
The points `points` taken through the perspective transform `m`, as OpenCV's `perspectiveTransform` takes them: each
divided by its third coordinate, `(0, 0)` where that is 0.
"""
function opencv_perspective(points::AbstractVector{NTuple{2, T}}, m::AbstractMatrix{Float64}) where T <: AbstractFloat
	map(points) do (x, y)
		w = x * m[3, 1] + y * m[3, 2] + m[3, 3]
		w == 0 && return (zero(T), zero(T))
		(T((x * m[1, 1] + y * m[1, 2] + m[1, 3]) / w), T((x * m[2, 1] + y * m[2, 2] + m[2, 3]) / w))
	end
end

"""The area of the polygon `points`, as OpenCV's `contourArea` finds it: the shoelace sum, halved."""
function contour_area(points::AbstractVector{<:NTuple{2, Real}})
	area = 0.0
	px, py = Float64.(points[end])
	for (x, y) in points
		area += px * y - py * x
		px, py = Float64(x), Float64(y)
	end
	abs(area / 2)
end

"""Whether the polygon `points` is convex, as OpenCV's `isContourConvex` finds it: its turns all the same way, none straight."""
function contour_convex(points::AbstractVector{<:NTuple{2, Real}})
	n = length(points)
	n == 0 && return false
	px, py = Float64.(points[mod1(n - 1, n)])
	cx, cy = Float64.(points[n])
	dx0, dy0 = cx - px, cy - py
	orientation = 0
	for i in 1:n
		px, py = cx, cy
		cx, cy = Float64.(points[i])
		dx, dy = cx - px, cy - py
		turn = dy * dx0 - dx * dy0
		orientation |= turn > 0 ? 1 : turn < 0 ? 2 : 3
		orientation == 3 && return false
		dx0, dy0 = dx, dy
	end
	true
end

"""
The perspective transform from the four points `source` to the four points `target`, as OpenCV's
`getPerspectiveTransform` finds it: the system of eight equations its eight coefficients meet, solved.
"""
function perspective_transform(source::AbstractVector{<:NTuple{2, Real}}, target::AbstractVector{<:NTuple{2, Real}})
	A, b = zeros(8, 8), zeros(8)
	for i in 1:4
		(x, y), (u, v) = Float64.(source[i]), Float64.(target[i])
		A[i, 1:3] .= (x, y, 1.0)
		A[i + 4, 4:6] .= (x, y, 1.0)
		A[i, 7:8] .= (-x * u, -y * u)
		A[i + 4, 7:8] .= (-x * v, -y * v)
		b[i], b[i + 4] = u, v
	end
	c = A \ b
	[c[1] c[2] c[3]; c[4] c[5] c[6]; c[7] c[8] 1.0]
end

# --- Resizing -------------------------------------------------------------------------------------------------------

"""
The place in an axis of `n` pixels of pixel `d` (from 0) of the same axis scaled to `m`, as OpenCV's `resize` takes it:
their centres matched, `(d + 0.5) n / m - 0.5`; the pixel before it (from 0) and how far past that pixel it lies.
"""
@inline function resize_place(d::Int, n::Int, m::Int)
	p = (d + 0.5) * n / m - 0.5
	s = floor(Int, p)
	s, p - s
end

"""
The coefficients of OpenCV's `resize` of an axis of `n` pixels to `m` by bilinear interpolation (`INTER_LINEAR`), for
each output pixel: the two input pixels it reads (from 1) and their weights, in 2048ths, each rounded from single
precision as OpenCV rounds it. At the ends of a row (`ends`), a pixel outside the image takes the weight of the
nearest pixel alone; along a column, the weights are kept and the rows read are those of the image nearest, as OpenCV
4.10 computes them.
"""
function opencv_coefficients(n::Int, m::Int, ends::Bool)
	scale = n / m
	first, second, w0, w1 = (Vector{Int}(undef, m) for _ in 1:4)
	for d in 0:m - 1
		f = Float32((d + 0.5) * scale - 0.5)
		s = floor(Int, f)
		f -= Float32(s)
		if ends
			s < 0 && ((f, s) = (0.0f0, 0))
			s >= n - 1 && ((f, s) = (0.0f0, n - 1))
		end
		first[d + 1], second[d + 1] = clamp(s, 0, n - 1) + 1, clamp(s + 1, 0, n - 1) + 1
		w0[d + 1], w1[d + 1] = round(Int, (1.0f0 - f) * 2048.0f0), round(Int, f * 2048.0f0)
	end
	first, second, w0, w1
end

"""
The image `image` (bands, width, height) of bytes scaled to `width` by `height` as OpenCV's `resize` scales an image of
bytes in colour by bilinear interpolation: the rows first, in integers, then the columns, each sum rounded as its
vectorised code rounds it, `((r0 >> 4) w0 >> 16) + ((r1 >> 4) w1 >> 16) + 2 >> 2`.
"""
function opencv_resize(image::AbstractArray{UInt8, 3}, width::Int, height::Int)
	bands, w, h = size(image)
	x0, x1, a0, a1 = opencv_coefficients(w, width, true)
	y0, y1, b0, b1 = opencv_coefficients(h, height, false)
	rows = Array{Int}(undef, bands, width, h)
	@inbounds for y in 1:h, x in 1:width, b in 1:bands
		rows[b, x, y] = Int(image[b, x0[x], y]) * a0[x] + Int(image[b, x1[x], y]) * a1[x]
	end
	out = Array{UInt8}(undef, bands, width, height)
	@inbounds for y in 1:height, x in 1:width, b in 1:bands
		v = (((rows[b, x, y0[y]] >> 4) * b0[y]) >> 16) + (((rows[b, x, y1[y]] >> 4) * b1[y]) >> 16) + 2
		out[b, x, y] = clamp(v >> 2, 0, 255)
	end
	out
end

"""Keys' bicubic weights (`interpolateCubic` of OpenCV, A = -0.75) of the four pixels around the fraction `x`."""
function cubic_weights(x::Float64)
	A = -0.75
	c0 = ((A * (x + 1) - 5A) * (x + 1) + 8A) * (x + 1) - 4A
	c1 = ((A + 2) * x - (A + 3)) * x * x + 1
	c2 = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1
	(c0, c1, c2, 1 - c0 - c1 - c2)
end

"""
OpenCV's table of bicubic weights in fixed point (`initInterTab2D`): for each of 32 by 32 fractions of a pixel, the
16 weights of the pixels around it, in 32768ths, their sum made exactly 32768 at the largest or smallest of the
middle four.
"""
const CUBIC_TABLE = let
	table = Array{Int}(undef, 16, 32 * 32)
	for fy in 0:31, fx in 0:31
		wy, wx = cubic_weights(fy / 32), cubic_weights(fx / 32)
		t = [round(Int, wy[k1] * wx[k2] * 32768) for k2 in 1:4, k1 in 1:4]
		diff = sum(t) - 32768
		if diff != 0
			small = large = (3, 3)
			for k1 in 3:4, k2 in 3:4
				if t[k2, k1] < t[small...]
					small = (k2, k1)
				elseif t[k2, k1] > t[large...]
					large = (k2, k1)
				end
			end
			diff < 0 ? (t[large...] -= diff) : (t[small...] -= diff)
		end
		table[:, fy * 32 + fx + 1] = vec(t)
	end
	table
end

"""
The coefficients of OpenCV's `resize` of an axis of `n` pixels to `m` by bicubic interpolation (`INTER_CUBIC`), for each
output pixel: the first of the four input pixels it reads (from 0, before they are kept inside the image) and their
weights (`cubic_weights`), in 2048ths, rounded.
"""
function opencv_cubic_coefficients(n::Int, m::Int)
	start = Vector{Int}(undef, m)
	weights = Matrix{Int}(undef, 4, m)
	for d in 0:m - 1
		s, f = resize_place(d, n, m)
		start[d + 1] = s - 1
		for (k, c) in enumerate(cubic_weights(f))
			weights[k, d + 1] = clamp(round(Int, c * 2048), -32768, 32767)
		end
	end
	start, weights
end

"""
The image `image` (bands, width, height) of bytes scaled to `width` by `height` as OpenCV's `resize` scales an image of
bytes by bicubic interpolation (`INTER_CUBIC`): along the rows, then along the columns, each pixel from the four around
its place, those beyond the image the nearest within, weighed in 2048ths (`opencv_cubic_coefficients`) in integers,
and rounded once at the end, as OpenCV's `VResizeCubic` rounds; the image itself when the size is its own.
"""
function opencv_resize_cubic(image::AbstractArray{UInt8, 3}, width::Int, height::Int)
	bands, w, h = size(image)
	(w, h) == (width, height) && return Array{UInt8}(image)
	xs, a = opencv_cubic_coefficients(w, width)
	ys, b = opencv_cubic_coefficients(h, height)
	rows = Array{Int}(undef, bands, width, h)
	@inbounds for y in 1:h, x in 1:width
		s = xs[x]
		for c in 1:bands
			rows[c, x, y] = sum(Int(image[c, clamp(s + k, 1, w), y]) * a[k, x] for k in 1:4)
		end
	end
	out = Array{UInt8}(undef, bands, width, height)
	@inbounds for y in 1:height
		r = ntuple(k -> clamp(ys[y] + k, 1, h), 4)
		for x in 1:width, c in 1:bands
			v = sum(rows[c, x, r[k]] * b[k, y] for k in 1:4)
			out[c, x, y] = clamp((v + (1 << 21)) >> 22, 0, 255)
		end
	end
	out
end

# --- Warping --------------------------------------------------------------------------------------------------------

"""
The place in the source image of the pixel (`x`, `y`, from 0) of a warped image, through the inverse perspective
transform `m`, as OpenCV's `warpPerspective` finds it: in fixed point of 32nds of a pixel, rounded; (0, 0) where its
third coordinate is 0.
"""
@inline function warp_place(m::AbstractMatrix{Float64}, x::Real, y::Real)
	w = m[3, 1] * x + m[3, 2] * y + m[3, 3]
	w = w != 0 ? 32 / w : 0.0
	limit(z) = clamp(z, Float64(typemin(Int32)), Float64(typemax(Int32)))
	(round(Int, limit((m[1, 1] * x + m[1, 2] * y + m[1, 3]) * w)), round(Int, limit((m[2, 1] * x + m[2, 2] * y + m[2, 3]) * w)))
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
border of `border`: each pixel from the four around its place in `image` (`warp_place`), weighed in 32768ths
(`LINEAR_TABLE`), those beyond `image` taken as `border`.
"""
function warp_linear(image::AbstractArray{UInt8, 3}, m::AbstractMatrix{Float64}, width::Int, height::Int; border::UInt8 = 0xff)
	inverse = LinearAlgebra.inv(Matrix{Float64}(m))
	bands, w, h = size(image)
	out = Array{UInt8}(undef, bands, width, height)
	@inbounds for y in 0:height - 1, x in 0:width - 1
		X, Y = warp_place(inverse, x, y)
		sx, sy = clamp(X >> 5, -32768, 32767), clamp(Y >> 5, -32768, 32767)
		if sx >= w || sx + 1 < 0 || sy >= h || sy + 1 < 0
			out[:, x + 1, y + 1] .= border
		else
			weights = view(LINEAR_TABLE, :, (Y & 31) * 32 + (X & 31) + 1)
			for band in 1:bands
				value(a, b) = 0 <= a < w && 0 <= b < h ? Int(image[band, a + 1, b + 1]) : Int(border)
				total = value(sx, sy) * weights[1] + value(sx + 1, sy) * weights[2] + value(sx, sy + 1) * weights[3] +
					value(sx + 1, sy + 1) * weights[4]
				out[band, x + 1, y + 1] = clamp((total + (1 << 14)) >> 15, 0, 255)
			end
		end
	end
	out
end
