# Ported in part from PaddleOCR 3.8 and PaddleX 3.8 (paddlex/inference/models/text_detection/processors.py,
# paddlex/inference/pipelines/components/common/crop_image_regions.py and sort_boxes.py), Copyright PaddlePaddle
# Authors, Apache License 2.0; from Transformers 5 (models/pp_ocrv6_medium_det and pp_lcnet_v4), Copyright The
# HuggingFace Team, Apache License 2.0; from OpenCV 4.10 (modules/imgproc/src/rotcalipers.cpp, imgwarp.cpp and
# imgproc.hpp), Apache License 2.0; and from Clipper 6.4.2 (ClipperOffset, used by pyclipper), Copyright Angus Johnson,
# Boost Software License 1.0: see NOTICE.md.
#
# PP-OCRv6's text detection, PaddlePaddle's PP-OCRv6_medium_det, as PaddleOCR's OCR pipeline runs it. The page, in
# blue, green and red, its sides rounded to multiples of 32, goes through PP-LCNetV4, the backbone of PP-OCRv6's
# recognition, whose four stages see it at a quarter, an eighth, a sixteenth and a thirty-second of its size; a neck
# passes what each scale finds to the others, from the coarsest down and back up, refines each scale with convolutions
# of long kernels across and along the lines (intra-class blocks), and stacks the four, scaled to a quarter of the
# page; a head scales them back to the page and gives each pixel the probability that it lies on text. The pixels above
# a threshold make regions, as Differentiable Binarization (DB) reads them: each region's smallest rectangle, kept if
# the probability within it is high enough, is widened by a margin in proportion to its area over its perimeter, as
# the network was trained on text shrunk by that margin, and is one line. The network is laid out for speed as
# PP-OCRv6's recognition is (ppocr.jl): channels first, each batch normalisation folded into its convolution.

"""
An intra-class block of the neck of PP-OCRv6's detection: a convolution of 1 by 1 to fewer channels (`reduce`), then
three rounds (`convs`, of long, middle and short kernels) of three convolutions added together, one square, one along
the columns and one along the rows, and a convolution of 1 by 1 back to the block's channels with its batch
normalisation and ReLU (`final`), added to the block's input.
"""
struct DBIntraclass
	reduce::Pointwise
	convs::Vector{NTuple{3, Dense}}
	final::Pointwise
end

"""
A transposed convolution of 2 by 2 and stride 2, which doubles the width and the height, with its batch normalisation
folded in: the product of each place of its kernel (`weights`, (outputs, inputs), at (1, 1), (2, 1), (1, 2) and (2, 2)
as (column, row)), its `bias` and its `activation` (`:relu`, or `:sigmoid` for the last layer of the head).
"""
struct UpConvolution
	weights::NTuple{4, Matrix{Float32}}
	bias::Vector{Float32}
	activation::Symbol
end

"""
PaddlePaddle's PP-OCRv6 detection network, laid out for speed: the stem of PP-LCNetV4 (`stem`, `stem4`) and its four
stages of blocks (`stages`); the neck's convolutions of 1 by 1 to its channels (`adjust`), of 9 by 9 that project each
scale (`project`), of stride 2 that pass each scale up to the next (`pan`), of 9 by 9 after (`lateral`) and its
intra-class blocks (`intraclass`); and the head, a convolution of 3 by 3 (`down`) and two transposed convolutions
(`up`, `final`).
"""
struct DBNetwork
	stem::NTuple{4, Dense}
	stem4::Pointwise
	stages::Vector{Vector{FastBlock}}
	adjust::Vector{Pointwise}
	project::Vector{Dense}
	pan::Vector{Dense}
	lateral::Vector{Dense}
	intraclass::Vector{DBIntraclass}
	down::Dense
	up::UpConvolution
	final::UpConvolution
end

"""`layer` on `x` (channels, width, height), its patches in the buffers of `workspace`."""
run_dense(layer::Dense, x::Array{Float32, 3}, workspace::PPOCRWorkspace) =
	dense!(Array{Float32}(undef, output_size(layer, x)), layer, x, workspace)

function (layer::UpConvolution)(x::Array{Float32, 3})
	channels, width, height = size(x)
	outputs = size(layer.weights[1], 1)
	y = Array{Float32}(undef, outputs, 2width, 2height)
	inputs = reshape(x, channels, :)
	for (k, (kx, ky)) in enumerate(((1, 1), (2, 1), (1, 2), (2, 2)))
		place = reshape(layer.weights[k] * inputs, outputs, width, height)
		@views y[:, kx:2:end, ky:2:end] .= place
	end
	if layer.activation === :sigmoid
		y .= NNlib.sigmoid.(y .+ layer.bias)
	else
		bias_activate!(y, layer.bias, layer.activation)
	end
	y
end

"""`x` (channels, width, height) scaled `s` times wider and higher by repeating each pixel, as nearest interpolation does."""
function upsample(x::Array{Float32, 3}, s::Int)
	s == 1 && return x
	channels, width, height = size(x)
	y = Array{Float32}(undef, channels, s * width, s * height)
	@inbounds for j in 1:height, b in 1:s, i in 1:width, a in 1:s
		copyto!(view(y, :, s * (i - 1) + a, s * (j - 1) + b), view(x, :, i, j))
	end
	y
end

function (block::DBIntraclass)(x::Array{Float32, 3}, workspace::PPOCRWorkspace)
	h = block.reduce(x)
	for (symmetric, vertical, horizontal) in block.convs
		h = run_dense(symmetric, h, workspace) .+ run_dense(vertical, h, workspace) .+ run_dense(horizontal, h, workspace)
	end
	x .+ block.final(h)
end

"""
The probability of text at each pixel of the prepared page `x` (3, width, height), as PP-OCRv6's detection network
`net` gives it (width, height): the backbone's four stages, the neck and the head.
"""
function db_probabilities(net::DBNetwork, x::Array{Float32, 3})
	workspace = PPOCRWorkspace()
	stem1, stem2a, stem2b, stem3 = net.stem
	a = run_dense(stem1, x, workspace)
	c = run_dense(stem2b, run_dense(stem2a, a, workspace), workspace)
	joined = same_maxpool!(Array{Float32}(undef, size(a, 1) + size(c, 1), size(a, 2), size(a, 3)), a)
	joined[size(a, 1) + 1:end, :, :] = c
	y = net.stem4(run_dense(stem3, joined, workspace))
	features = Array{Float32, 3}[]
	for stage in net.stages
		for block in stage
			y = block(y)
		end
		push!(features, y)
	end
	n = length(features)
	adjusted = [net.adjust[i](features[i]) for i in 1:n]
	# from the coarsest scale down, each scale added to the one above it, scaled to its size
	down = copy(adjusted)
	for i in n - 1:-1:1
		down[i] = adjusted[i] .+ upsample(down[i + 1], 2)
	end
	projected = [run_dense(net.project[i], i < n ? down[i] : adjusted[n], workspace) for i in 1:n]
	# and back up, each scale added to the one below it, passed through a convolution of stride 2
	up = copy(projected)
	for i in 2:n
		up[i] = projected[i] .+ run_dense(net.pan[i - 1], up[i - 1], workspace)
	end
	refined = [net.intraclass[i](run_dense(net.lateral[i], i == 1 ? projected[1] : up[i], workspace), workspace) for i in 1:n]
	# the four scales at a quarter of the page, the coarsest first
	fused = cat((upsample(refined[i], 2^(i - 1)) for i in n:-1:1)...; dims = 1)
	probability = net.final(net.up(run_dense(net.down, fused, workspace)))
	reshape(probability, size(probability, 2), size(probability, 3))
end

"""
The page `image` (bands, width, height) as PaddleOCR's OCR pipeline prepares it for PP-OCRv6's detection
(`DetResizeForTest` with `limit_side_len` 64, `limit_type` min and `max_side_limit` 4,000, then `NormalizeImage`):
scaled, when a side is shorter than `limit_side_len` or longer than `max_side_limit`, then to sides that are multiples
of 32, by OpenCV's bilinear `resize`; in blue, green and red, each value x / 255, less the mean of its channel, over
its standard deviation (ImageNet's), each step in single precision (3, width, height).
"""
function db_input(image::AbstractArray{UInt8, 3}; limit_side_len::Int = 64, max_side_limit::Int = 4000)
	bands, w, h = size(image)
	colour = bands == 3 ? image : repeat(image[1:1, :, :], 3, 1, 1)
	ratio = min(h, w) < limit_side_len ? (h < w ? limit_side_len / h : limit_side_len / w) : 1.0
	rh, rw = trunc(Int, h * ratio), trunc(Int, w * ratio)
	if max(rh, rw) > max_side_limit
		ratio = max_side_limit / max(rh, rw)
		rh, rw = trunc(Int, rh * ratio), trunc(Int, rw * ratio)
	end
	rh, rw = max(round(Int, rh / 32) * 32, 32), max(round(Int, rw / 32) * 32, 32)
	resized = rh == h && rw == w ? colour : opencv_resize(colour, rw, rh)
	# blue, green and red, as OpenCV reads an image, with the mean and deviation PaddleOCR gives each
	mean, deviation = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
	alpha = Float32.((1 / 255) ./ deviation)
	beta = Float32.(.-mean ./ deviation)
	x = Array{Float32}(undef, 3, rw, rh)
	@inbounds for y in 1:rh, col in 1:rw, c in 1:3
		x[c, col, y] = Float32(resized[4 - c, col, y]) * alpha[c] + beta[c]
	end
	x
end

# The rectangle of least area around a set of points, as OpenCV's minAreaRect finds it, by rotating calipers around
# their convex hull, in single precision; and its corners, as boxPoints gives them

"""
One chain of OpenCV's Sklansky hull: the indices (from 0) of the points `p` (sorted by x, then y) from `start` towards
`stop`, kept as `Sklansky_` keeps them, with the index after the last at the end; and their number.
"""
function sklansky_chain(p::Vector{NTuple{2, Float32}}, start::Int, stop::Int, nsign::Int, sign2::Int)
	at(i) = p[i + 1]
	(start == stop || at(start) == at(stop)) && return [start], 1
	incr = stop > start ? 1 : -1
	pprev, pcur = start, start + incr
	pnext = pcur + incr
	stack = zeros(Int, length(p) + 3)
	stack[1:3] = [pprev, pcur, pnext]
	size = 3
	after = stop + incr
	while pnext != after
		cury, nexty = Float64(at(pcur)[2]), Float64(at(pnext)[2])
		by = nexty - cury
		if sign(by) != nsign
			ax, bx = Float64(at(pcur)[1]) - at(pprev)[1], Float64(at(pnext)[1]) - at(pcur)[1]
			ay = cury - at(pprev)[2]
			convexity = ay * bx - ax * by
			if sign(convexity) == sign2 && (ax != 0 || ay != 0)
				pprev, pcur = pcur, pnext
				pnext += incr
				stack[size + 1] = pnext
				size += 1
			elseif pprev == start
				pcur = pnext
				stack[2] = pcur
				pnext += incr
				stack[3] = pnext
			else
				stack[size - 1] = pnext
				pcur = pprev
				pprev = stack[size - 3]
				size -= 1
			end
		else
			pnext += incr
			stack[size] = pnext
		end
	end
	stack[1:size], size - 1
end

"""
The convex hull of the points `points` (x, y), as OpenCV's `convexHull` gives it (not clockwise, as points): Sklansky's
algorithm on the points sorted by x, then y, its start shifted, when it can, so that the points' indices in `points`
rise or fall along it.
"""
function convex_hull(points::Vector{NTuple{2, Float32}})
	total = length(points)
	total == 0 && return NTuple{2, Float32}[]
	order = sortperm(points)
	p = points[order]
	miny = maxy = 0
	for i in 1:total - 1
		y = p[i + 1][2]
		p[miny + 1][2] > y && (miny = i)
		p[maxy + 1][2] < y && (maxy = i)
	end
	p[1] == p[total] && return [p[1]]
	hull = Int[]
	tl, tl_count = sklansky_chain(p, 0, maxy, -1, 1)
	tr, tr_count = sklansky_chain(p, total - 1, maxy, -1, -1)
	tl, tr, tl_count, tr_count = tr, tl, tr_count, tl_count
	append!(hull, tl[1:tl_count - 1])
	append!(hull, tr[tr_count:-1:2])
	stop_index = tr_count > 2 ? tr[2] : tl_count > 2 ? tl[tl_count - 1] : -1
	bl, bl_count = sklansky_chain(p, 0, miny, 1, -1)
	br, br_count = sklansky_chain(p, total - 1, miny, 1, 1)
	if stop_index >= 0
		check = bl_count > 2 ? bl[2] : bl_count + br_count > 3 ? br[3] : -1
		if check == stop_index || (0 <= check < total && p[check + 1] == p[stop_index + 1])
			bl_count, br_count = min(bl_count, 2), min(br_count, 2)
		end
	end
	append!(hull, bl[1:bl_count - 1])
	append!(hull, br[br_count:-1:2])
	index = [order[k + 1] for k in hull]
	n = length(index)
	if n >= 3
		lo = hi = 1
		rises = 0
		for i in 2:n
			rises += index[i - 1] < index[i]
			rises > 1 && rises <= i - 3 && break
			index[i] < index[lo] && (lo = i)
			index[i] > index[hi] && (hi = i)
		end
		distance = abs(hi - lo)
		if (distance == 1 || distance == n - 1) && (rises <= 1 || rises >= n - 2)
			ascending = mod(hi, n) + 1 == lo
			first = ascending ? lo : hi
			if first > 1
				shifted = circshift(index, 1 - first)
				if all(ascending == (shifted[i] < shifted[i + 1]) for i in 1:n - 1)
					index = shifted
				end
			end
		end
	end
	points[index]
end

"""
The rectangle of least area around `points`, as OpenCV's `minAreaRect` gives it: its centre, its width and height, and
its angle in degrees.
"""
function min_area_rect(points::Vector{NTuple{2, Float32}})
	hull = convex_hull(points)
	n = length(hull)
	if n <= 2
		n == 0 && return ((0.0f0, 0.0f0), (0.0f0, 0.0f0), 0.0f0)
		n == 1 && return (hull[1], (0.0f0, 0.0f0), 0.0f0)
		dx, dy = Float64(hull[2][1]) - hull[1][1], Float64(hull[2][2]) - hull[1][2]
		return (((hull[1][1] + hull[2][1]) * 0.5f0, (hull[1][2] + hull[2][2]) * 0.5f0), (Float32(sqrt(dx^2 + dy^2)), 0.0f0),
			Float32(Float64(Float32(atan(dy, dx)) * 180.0f0) / pi))
	end
	vx, vy, inv_length = zeros(Float32, n), zeros(Float32, n), zeros(Float32, n)
	left = bottom = right = top = 1
	left_x = right_x = hull[1][1]
	top_y = bottom_y = hull[1][2]
	for i in 1:n
		p0, p1 = hull[i], hull[i == n ? 1 : i + 1]
		p0[1] < left_x && ((left_x, left) = (p0[1], i))
		p0[1] > right_x && ((right_x, right) = (p0[1], i))
		p0[2] > top_y && ((top_y, top) = (p0[2], i))
		p0[2] < bottom_y && ((bottom_y, bottom) = (p0[2], i))
		dx, dy = Float64(p1[1]) - p0[1], Float64(p1[2]) - p0[2]
		vx[i], vy[i] = Float32(dx), Float32(dy)
		inv_length[i] = Float32(1 / sqrt(dx^2 + dy^2))
	end
	# the hull's orientation, from the first turn that is not straight
	orientation = 0.0f0
	ax, ay = Float64(vx[n]), Float64(vy[n])
	for i in 1:n
		bx, by = Float64(vx[i]), Float64(vy[i])
		convexity = ax * by - ay * bx
		if convexity != 0
			orientation = convexity > 0 ? 1.0f0 : -1.0f0
			break
		end
		ax, ay = bx, by
	end
	base_a, base_b = orientation, 0.0f0
	seq = [bottom, right, top, left]
	minarea = floatmax(Float32)
	best = (0, 0.0f0, 0.0f0, 0.0f0, 0.0f0, 0)
	for _ in 1:n
		# the caliper whose edge turns least: the edges turned to the first caliper's side, the one to the right of
		# the others, by the sign of a cross product
		turned = ((vx[seq[1]], vy[seq[1]]), (vy[seq[2]], -vx[seq[2]]), (-vx[seq[3]], -vy[seq[3]]), (-vy[seq[4]], vx[seq[4]]))
		main = 1
		for i in 2:4
			v, w = turned[i], turned[main]
			v[2] * w[1] + -v[1] * w[2] < 0 && (main = i)
		end
		k = seq[main]
		lead_x, lead_y = vx[k] * inv_length[k], vy[k] * inv_length[k]
		base_a, base_b = main == 1 ? (lead_x, lead_y) : main == 2 ? (lead_y, -lead_x) : main == 3 ? (-lead_x, -lead_y) : (-lead_y, lead_x)
		seq[main] = seq[main] == n ? 1 : seq[main] + 1
		dx, dy = hull[seq[2]][1] - hull[seq[4]][1], hull[seq[2]][2] - hull[seq[4]][2]
		width = dx * base_a + dy * base_b
		dx, dy = hull[seq[3]][1] - hull[seq[1]][1], hull[seq[3]][2] - hull[seq[1]][2]
		height = -dx * base_b + dy * base_a
		area = width * height
		if area <= minarea
			minarea = area
			best = (seq[4], base_a, width, base_b, height, seq[1])
		end
	end
	leftmost, a1, width, b1, height, lowest = best
	a2, b2 = -b1, a1
	c1 = a1 * hull[leftmost][1] + hull[leftmost][2] * b1
	c2 = a2 * hull[lowest][1] + hull[lowest][2] * b2
	idet = 1.0f0 / (a1 * b2 - a2 * b1)
	px, py = (c1 * b2 - c2 * b1) * idet, (a1 * c2 - a2 * c1) * idet
	o1 = (a1 * width, b1 * width)
	o2 = (a2 * height, b2 * height)
	centre = (px + (o1[1] + o2[1]) * 0.5f0, py + (o1[2] + o2[2]) * 0.5f0)
	size = (Float32(sqrt(Float64(o1[1])^2 + Float64(o1[2])^2)), Float32(sqrt(Float64(o2[1])^2 + Float64(o2[2])^2)))
	angle = Float32(atan(Float64(o1[2]), Float64(o1[1])))
	(centre, size, Float32(Float64(angle * 180.0f0) / pi))
end

"""The corners of the rectangle `rect` (centre, size, angle in degrees), as OpenCV's `boxPoints` gives them."""
function box_points(rect)
	(cx, cy), (w, h), angle = rect
	radians = Float64(angle) * pi / 180
	b = Float32(cos(radians)) * 0.5f0
	a = Float32(sin(radians)) * 0.5f0
	p1 = (cx - a * h - b * w, cy + b * h - a * w)
	p2 = (cx + a * h - b * w, cy - b * h - a * w)
	[p1, p2, (2cx - p1[1], 2cy - p1[2]), (2cx - p2[1], 2cy - p2[2])]
end

"""
The corners of the rectangle of least area around `points`, in PaddleOCR's order (`get_mini_boxes`): the two of least
x on the left, the upper first, the two others on the right, from the upper; and its shorter side.
"""
function mini_box(points::Vector{NTuple{2, Float32}})
	rect = min_area_rect(points)
	p = sort(box_points(rect); by = first)
	first_left, last_left = p[2][2] > p[1][2] ? (1, 2) : (2, 1)
	first_right, last_right = p[4][2] > p[3][2] ? (3, 4) : (4, 3)
	[p[first_left], p[first_right], p[last_right], p[last_left]], min(rect[2]...)
end

"""
The mean probability of `probability` (width, height) within the box `box` (its corners), as PaddleOCR's
`box_score_fast` takes it: over the pixels of the box's bounding rectangle inside the box, its corners truncated to
whole pixels.
"""
function box_score(probability::AbstractMatrix{Float32}, box::Vector{NTuple{2, Float32}})
	w, h = size(probability)
	xs, ys = first.(box), last.(box)
	xmin, xmax = clamp(floor(Int, minimum(xs)), 0, w - 1), clamp(ceil(Int, maximum(xs)), 0, w - 1)
	ymin, ymax = clamp(floor(Int, minimum(ys)), 0, h - 1), clamp(ceil(Int, maximum(ys)), 0, h - 1)
	polygon = [(trunc(Int, x - xmin), trunc(Int, y - ymin)) for (x, y) in box]
	total, count = 0.0, 0
	for y in 0:ymax - ymin, x in 0:xmax - xmin
		if inside_or_on(polygon, x, y)
			total += probability[x + xmin + 1, y + ymin + 1]
			count += 1
		end
	end
	count == 0 ? 0.0 : total / count
end

"""Whether the pixel (`x`, `y`) lies inside the convex polygon `polygon` or on its edge."""
function inside_or_on(polygon::Vector{NTuple{2, Int}}, x::Int, y::Int)
	sign = 0
	n = length(polygon)
	for i in 1:n
		(x1, y1), (x2, y2) = polygon[i], polygon[i == n ? 1 : i + 1]
		c = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
		c == 0 && continue
		s = c > 0 ? 1 : -1
		sign == 0 && (sign = s)
		s != sign && return false
	end
	true
end

"""Clipper's rounding of a coordinate to a whole number, half away from zero."""
clipper_round(v::Float64) = v < 0 ? trunc(Int, v - 0.5) : trunc(Int, v + 0.5)

"""
The polygon `points` widened by `delta`, as Clipper's `ClipperOffset` widens it with round joins and an arc tolerance
of 0.25 (pyclipper's), its corners first made whole numbers as pyclipper makes them: each edge moved out by `delta`,
each corner rounded by an arc of as many steps as the tolerance asks. Gives the corners of the widened polygon.
"""
function clipper_offset(points::Vector{NTuple{2, Float32}}, delta::Float64)
	poly = NTuple{2, Int}[]
	for p in points
		q = (trunc(Int, p[1]), trunc(Int, p[2]))
		(isempty(poly) || poly[end] != q) && push!(poly, q)
	end
	length(poly) > 1 && poly[end] == poly[1] && pop!(poly)
	length(poly) < 3 && return poly
	# Clipper's orientation: a positive area, its y axis pointing up
	area = 0.0
	for i in eachindex(poly)
		j = i == 1 ? length(poly) : i - 1
		area += (Float64(poly[j][1]) + poly[i][1]) * (Float64(poly[j][2]) - poly[i][2])
	end
	-area * 0.5 >= 0 || reverse!(poly)
	tolerance = 0.25 > abs(delta) * 0.25 ? abs(delta) * 0.25 : 0.25
	steps = pi / acos(1 - tolerance / abs(delta))
	steps > abs(delta) * pi && (steps = abs(delta) * pi)
	sin_step, cos_step = sin(2pi / steps), cos(2pi / steps)
	steps_per_radian = steps / 2pi
	delta < 0 && (sin_step = -sin_step)
	n = length(poly)
	normals = map(1:n) do j
		p, q = poly[j], poly[j == n ? 1 : j + 1]
		dx, dy = Float64(q[1] - p[1]), Float64(q[2] - p[2])
		f = 1 / sqrt(dx^2 + dy^2)
		(dy * f, -dx * f)
	end
	out = NTuple{2, Int}[]
	k = n
	for j in 1:n
		nk, nj = normals[k], normals[j]
		sin_a = nk[1] * nj[2] - nj[1] * nk[2]
		src = poly[j]
		at(nx, ny) = (clipper_round(src[1] + nx * delta), clipper_round(src[2] + ny * delta))
		if abs(sin_a * delta) < 1.0
			if nk[1] * nj[1] + nk[2] * nj[2] > 0
				push!(out, at(nk...))
				k = j
				continue
			end
		elseif sin_a > 1.0
			sin_a = 1.0
		elseif sin_a < -1.0
			sin_a = -1.0
		end
		if sin_a * delta < 0
			push!(out, at(nk...), src, at(nj...))
		else
			a = atan(sin_a, nk[1] * nj[1] + nk[2] * nj[2])
			s = max(clipper_round(steps_per_radian * abs(a)), 1)
			x, y = nk
			for _ in 1:s
				push!(out, at(x, y))
				x, y = x * cos_step - sin_step * y, x * sin_step + y * cos_step
			end
			push!(out, at(nj...))
		end
		k = j
	end
	out
end

"""
The 8-connected regions of the pixels set in `bitmap` (width, height), and the 4-connected regions of the pixels not
set that they enclose (holes): for each, the pixels of its border, as OpenCV's `findContours` lists the borders of a
binary image (`RETR_LIST`), each as the points (x, y) from 0.
"""
function region_borders(bitmap::AbstractMatrix{Bool})
	w, h = size(bitmap)
	label = zeros(Int32, w, h)
	borders = Vector{NTuple{2, Float32}}[]
	queue = Int[]
	region = 0
	set(x, y) = 1 <= x <= w && 1 <= y <= h && bitmap[x, y]
	for start in eachindex(bitmap)
		(bitmap[start] && label[start] == 0) || continue
		region += 1
		label[start] = region
		empty!(queue)
		push!(queue, start)
		border = NTuple{2, Float32}[]
		head = 1
		while head <= length(queue)
			i = queue[head]
			head += 1
			x, y = (i - 1) % w + 1, (i - 1) ÷ w + 1
			(set(x - 1, y) && set(x + 1, y) && set(x, y - 1) && set(x, y + 1)) || push!(border, (Float32(x - 1), Float32(y - 1)))
			for dy in -1:1, dx in -1:1
				u, v = x + dx, y + dy
				if 1 <= u <= w && 1 <= v <= h && bitmap[u, v] && label[u, v] == 0
					label[u, v] = region
					push!(queue, u + (v - 1) * w)
				end
			end
		end
		push!(borders, border)
	end
	# the holes: regions of unset pixels that do not reach the edge of the bitmap
	seen = falses(w, h)
	for start in eachindex(bitmap)
		(bitmap[start] || seen[start]) && continue
		seen[start] = true
		empty!(queue)
		push!(queue, start)
		edge = false
		ring = Set{NTuple{2, Int}}()
		head = 1
		while head <= length(queue)
			i = queue[head]
			head += 1
			x, y = (i - 1) % w + 1, (i - 1) ÷ w + 1
			(x == 1 || x == w || y == 1 || y == h) && (edge = true)
			for (u, v) in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
				1 <= u <= w && 1 <= v <= h || continue
				if bitmap[u, v]
					push!(ring, (u, v))
				elseif !seen[u, v]
					seen[u, v] = true
					push!(queue, u + (v - 1) * w)
				end
			end
		end
		edge || isempty(ring) || push!(borders, [(Float32(u - 1), Float32(v - 1)) for (u, v) in ring])
	end
	borders
end

"""
The lines PP-OCRv6's detection finds in `probability` (width, height, the network's output) on a page of `width` by
`height` pixels, as PaddleOCR's `DBPostProcess` finds them with the settings of its OCR pipeline: the pixels above
`thresh`, the rectangle of least area around each region of them, kept when its shorter side is 3 or more and the
mean probability within it `box_thresh` or more, widened by its area times `unclip_ratio` over its perimeter (Clipper),
the rectangle around that kept when its shorter side is 5 or more, and scaled to the page. Gives the corners of each
(whole pixels, in `mini_box`'s order) and its score.
"""
function db_boxes(probability::AbstractMatrix{Float32}, width::Int, height::Int; thresh::Real = 0.3, box_thresh::Real = 0.6,
		unclip_ratio::Real = 1.5, max_candidates::Int = 1000)
	w, h = size(probability)
	bitmap = probability .> Float32(thresh)
	sx, sy = Float32(width / w), Float32(height / h)
	boxes, scores = Vector{NTuple{2, Int}}[], Float64[]
	for border in Iterators.take(region_borders(bitmap), max_candidates)
		box, side = mini_box(border)
		side < 3 && continue
		score = box_score(probability, box)
		score < box_thresh && continue
		area = 0.0
		for i in 1:4
			p, q = box[i], box[i == 4 ? 1 : i + 1]
			area += Float64(p[1]) * q[2] - Float64(q[1]) * p[2]
		end
		perimeter = sum(i -> hypot(Float64(box[i == 4 ? 1 : i + 1][1]) - box[i][1], Float64(box[i == 4 ? 1 : i + 1][2]) - box[i][2]), 1:4)
		expanded = clipper_offset(box, abs(area) / 2 * unclip_ratio / perimeter)
		length(expanded) < 3 && continue
		wide, side = mini_box([(Float32(x), Float32(y)) for (x, y) in expanded])
		side < 5 && continue
		push!(boxes, [(clamp(Int(round(x * sx)), 0, width), clamp(Int(round(y * sy)), 0, height)) for (x, y) in wide])
		push!(scores, score)
	end
	boxes, scores
end

"""
The boxes `boxes` (their corners) in PaddleOCR's order (`SortQuadBoxes`): by the top and left of their first corner,
then a box moved before the one before it when their tops are less than 10 pixels apart and it is to its left.
"""
function sort_quad_boxes(boxes::Vector{Vector{NTuple{2, Int}}})
	order = sortperm(boxes; by = b -> (b[1][2], b[1][1]))
	for i in 1:length(order) - 1, j in i:-1:1
		a, b = boxes[order[j]][1], boxes[order[j + 1]][1]
		abs(b[2] - a[2]) < 10 && b[1] < a[1] || break
		order[j], order[j + 1] = order[j + 1], order[j]
	end
	order
end

# The crop of a line PaddleOCR makes for recognition (get_minarea_rect_crop and get_rotate_crop_image): the rectangle
# of least area around the line's corners, straightened by a perspective transform with OpenCV's bicubic
# interpolation, its edges repeated, and turned a quarter to the left when it is half as high again as it is wide

"""OpenCV's bicubic weights (`interpolateCubic`, A = -0.75) of the four pixels around the fraction `x`."""
function cubic_weights(x::Float32)
	A = -0.75f0
	c0 = ((A * (x + 1) - 5A) * (x + 1) + 8A) * (x + 1) - 4A
	c1 = ((A + 2) * x - (A + 3)) * x * x + 1
	c2 = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1
	(c0, c1, c2, 1.0f0 - c0 - c1 - c2)
end

"""
OpenCV's table of bicubic weights in fixed point (`initInterTab2D`): for each of 32 by 32 fractions of a pixel, the
16 weights of the pixels around it, in 32768ths, their sum made exactly 32768 at the largest or smallest of the
middle four.
"""
const CUBIC_TABLE = let
	table = Array{Int}(undef, 16, 32 * 32)
	for fy in 0:31, fx in 0:31
		wy, wx = cubic_weights(fy / 32.0f0), cubic_weights(fx / 32.0f0)
		t = [round(Int, wy[k1] * wx[k2] * 32768.0f0) for k2 in 1:4, k1 in 1:4]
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
The perspective transform from the corners `corners` to those of a rectangle of `width` by `height`, as OpenCV's
`getPerspectiveTransform` finds it: the products of its system in single precision, solved by OpenCV's LU
decomposition with partial pivoting.
"""
function perspective_transform(corners::Vector{NTuple{2, Float32}}, width::Int, height::Int)
	target = ((0.0f0, 0.0f0), (Float32(width), 0.0f0), (Float32(width), Float32(height)), (0.0f0, Float32(height)))
	A, b = zeros(8, 8), zeros(8)
	for i in 1:4
		(x, y), (u, v) = corners[i], target[i]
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

"""The inverse of the 3 by 3 matrix `m`, by its cofactors, as OpenCV's `invert` finds it."""
function invert3(m::Matrix{Float64})
	d = m[1, 1] * (m[2, 2] * m[3, 3] - m[2, 3] * m[3, 2]) - m[1, 2] * (m[2, 1] * m[3, 3] - m[2, 3] * m[3, 1]) +
		m[1, 3] * (m[2, 1] * m[3, 2] - m[2, 2] * m[3, 1])
	d = 1 / d
	[(m[2, 2] * m[3, 3] - m[2, 3] * m[3, 2]) * d (m[1, 3] * m[3, 2] - m[1, 2] * m[3, 3]) * d (m[1, 2] * m[2, 3] - m[1, 3] * m[2, 2]) * d;
		(m[2, 3] * m[3, 1] - m[2, 1] * m[3, 3]) * d (m[1, 1] * m[3, 3] - m[1, 3] * m[3, 1]) * d (m[1, 3] * m[2, 1] - m[1, 1] * m[2, 3]) * d;
		(m[2, 1] * m[3, 2] - m[2, 2] * m[3, 1]) * d (m[1, 2] * m[3, 1] - m[1, 1] * m[3, 2]) * d (m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1]) * d]
end

"""
The quadrilateral `corners` of `image` (bands, width, height), PaddleOCR's order, straightened to a rectangle of
`width` by `height` pixels as OpenCV's `warpPerspective` does with bicubic interpolation and its edges repeated: the
perspective transform from the rectangle to the corners, each pixel's place in fixed point of 32nds of a pixel, found
as OpenCV finds it on ARM processors, in blocks of columns, the first multiples of 16 of each block with fused
multiply-adds.
"""
function warp_perspective(image::AbstractArray{UInt8, 3}, corners::Vector{NTuple{2, Float32}}, width::Int, height::Int)
	m = invert3(perspective_transform(corners, width, height))
	bands, w, h = size(image)
	out = Array{UInt8}(undef, bands, width, height)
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
			ix, iy = X >> 5, Y >> 5
			weights = view(CUBIC_TABLE, :, (Y & 31) * 32 + (X & 31) + 1)
			for band in 1:bands
				total = 0
				for k1 in 0:3, k2 in 0:3
					total += Int(image[band, clamp(ix - 1 + k2, 0, w - 1) + 1, clamp(iy - 1 + k1, 0, h - 1) + 1]) * weights[k1 * 4 + k2 + 1]
				end
				out[band, start + x1 + 1, y + 1] = clamp((total + (1 << 14)) >> 15, 0, 255)
			end
		end
	end
	out
end

"""
The line of `image` (bands, width, height) within the corners `corners`, as PaddleOCR cuts it for recognition: the
rectangle of least area around them straightened (`warp_perspective`), as wide and as high as its longer sides, turned
a quarter to the left when it is half as high again as it is wide; `nothing` when it has no width or height.
"""
function paddle_crop(image::AbstractArray{UInt8, 3}, corners::Vector{NTuple{2, Int}})
	box, _ = mini_box([(Float32(x), Float32(y)) for (x, y) in corners])
	side(p, q) = sqrt((p[1] - q[1])^2 + (p[2] - q[2])^2)
	width = trunc(Int, max(side(box[1], box[2]), side(box[3], box[4])))
	height = trunc(Int, max(side(box[1], box[4]), side(box[2], box[3])))
	(width == 0 || height == 0) && return nothing
	cut = warp_perspective(image, box, width, height)
	height / width >= 1.5 ? reverse(permutedims(cut, (1, 3, 2)); dims = 3) : cut
end

"""
	PaddleDetSegmenter

PaddlePaddle's PP-OCRv6 detection model, which finds the lines of a page, as [`load_paddledet`](@ref) loads it: its
network (`network`), the settings of PaddleOCR's OCR pipeline it finds the lines with (`thresh`, `box_thresh` and
`unclip_ratio`), the tensors it was read from (`tensors`), the file (`path`) and its checksum (`sha256`).
"""
struct PaddleDetSegmenter <: AbstractSegmenter
	network::DBNetwork
	thresh::Float32
	box_thresh::Float32
	unclip_ratio::Float32
	tensors::Vector{NamedTuple{(:name, :shape, :dtype, :count), Tuple{String, Vector{Int}, String, Int}}}
	path::String
	sha256::String
end

Base.show(io::IO, model::PaddleDetSegmenter) = print(io, "PaddleDetSegmenter(", basename(dirname(model.path)), ")")

"""Whether `folder` holds a detection model of PP-OCRv6 as PaddlePaddle publishes it: its weights and its configuration."""
is_paddledet_folder(folder::AbstractString) = isfile(joinpath(folder, "model.safetensors")) &&
	isfile(joinpath(folder, "config.json")) && occursin("_det", get(JSON.parsefile(joinpath(folder, "config.json")), "model_type", ""))

"""
	load_paddledet(folder; thresh = 0.3, box_thresh = 0.6, unclip_ratio = 1.5) -> PaddleDetSegmenter

PaddlePaddle's PP-OCRv6 detection model in `folder`, as its safetensors repositories hold it (as
`model_path(:pp_ocrv6_medium_det)` gives it): its weights, `model.safetensors`, with the names of the Transformers
port, and its configuration, `config.json`. It finds the lines of a page with [`segment`](@ref) as PaddleOCR's OCR
pipeline finds them, with its settings `thresh`, `box_thresh` and `unclip_ratio`.
"""
function load_paddledet(folder::AbstractString; thresh::Real = 0.3, box_thresh::Real = 0.6, unclip_ratio::Real = 1.5)
	path = joinpath(folder, "model.safetensors")
	is_paddledet_folder(folder) ||
		throw(ArgumentError("$(folder) does not hold model.safetensors and the config.json of a detection model, as PaddlePaddle publishes PP-OCRv6's."))
	bytes = read(path)
	_, tensors = read_safetensors(bytes, path)
	config = JSON.parsefile(joinpath(folder, "config.json"))
	listed, get_tensor, norm, conv = paddle_reader(tensors, path)
	backbone = config["backbone_config"]
	_, middle, out = Int.(backbone["stem_channels"])
	stem = paddle_stem(conv, middle, out)
	stages = map(enumerate(backbone["block_configs"])) do (s, specs)
		map(enumerate(specs)) do (k, spec)
			kernel, in, outputs, stride, se = spec
			stride = stride isa AbstractVector ? (Int(stride[1]), Int(stride[2])) : (Int(stride), Int(stride))
			b = (kernel = Int(kernel), in = Int(in), out = Int(outputs), stride = stride, se = Bool(se))
			FastBlock(paddle_block(get_tensor, conv, b, "model.backbone.encoder.blocks.$(s - 1).blocks.$(k - 1)"))
		end
	end
	channels = [Int(last(specs)[3]) for specs in backbone["block_configs"]]
	neck, quarter = Int(config["neck_out_channels"]), Int(config["neck_out_channels"]) ÷ 4
	# a convolution with a bias and no batch normalisation
	function plain(n, in, outs, kh, kw; stride = (1, 1), bias = true, activation = :none)
		weight = reshape(get_tensor("$(n).weight", (outs, in, kh, kw)), kw, kh, in, outs)
		b = bias ? copy(get_tensor("$(n).bias", (outs,))) : zeros(Float32, outs)
		ConvNorm(weight, stride, ((kw - 1) ÷ 2, (kw - 1) ÷ 2, (kh - 1) ÷ 2, (kh - 1) ÷ 2), 1, bias_norm(b), activation)
	end
	m = "model.neck"
	adjust = [Pointwise(plain("$(m).input_channel_adjustment_convolution.$(i - 1)", channels[i], neck, 1, 1; bias = false)) for i in eachindex(channels)]
	project = [Dense(plain("$(m).input_feature_projection_convolution.$(i - 1)", neck, quarter, 9, 9)) for i in eachindex(channels)]
	pan = [Dense(plain("$(m).path_aggregation_head_convolution.$(i - 2)", quarter, quarter, 3, 3; stride = (2, 2), bias = false)) for i in 2:length(channels)]
	lateral = [Dense(plain("$(m).path_aggregation_lateral_convolution.$(i - 1)", quarter, quarter, 9, 9)) for i in eachindex(channels)]
	reduced = quarter ÷ Int(config["reduce_factor"])
	intraclass = map(1:Int(config["intraclass_block_number"])) do i
		n = "$(m).intraclass_blocks.$(i - 1)"
		convs = map(("longratio", "midratio", "shortratio")) do size
			k = Dict("longratio" => 7, "midratio" => 5, "shortratio" => 3)[size]
			(Dense(plain("$(n).symmetric_conv_long_$(size)", reduced, reduced, k, k)),
				Dense(plain("$(n).vertical_long_to_small_conv_$(size)", reduced, reduced, k, 1)),
				Dense(plain("$(n).horizontal_small_to_long_conv_$(size)", reduced, reduced, 1, k)))
		end
		final_bias = get_tensor("$(n).conv_final.convolution.bias", (quarter,))
		final = conv("$(n).conv_final", reduced, quarter, 1; activation = :relu, norm_name = "norm")
		# the convolution's bias carried by its batch normalisation, as its mean less the bias
		f = final.norm
		final = ConvNorm(final.weight, final.stride, final.pad, 1, BatchNorm(f.mean .- final_bias, f.variance, f.weight, f.bias, f.eps), :relu)
		DBIntraclass(Pointwise(plain("$(n).conv_reduce_channel", quarter, reduced, 1, 1)), collect(convs), Pointwise(final))
	end
	down = Dense(conv("head.conv_down", neck, quarter, 3; activation = :relu, norm_name = "norm"))
	# the transposed convolutions of the head, PyTorch's weights (inputs, outputs, kernel height, kernel width) read as
	# (kernel width, kernel height, outputs, inputs), and the batch normalisation of the first folded in
	up_weight = reshape(get_tensor("head.conv_up.convolution.weight", (quarter, quarter, 2, 2)), 2, 2, quarter, quarter)
	up_bias = get_tensor("head.conv_up.convolution.bias", (quarter,))
	scale, shift = folded(norm("head.conv_up.norm", quarter))
	up = UpConvolution(Tuple(up_weight[kx, ky, :, :] .* scale for (kx, ky) in ((1, 1), (2, 1), (1, 2), (2, 2))),
		scale .* up_bias .+ shift, :relu)
	final_weight = reshape(get_tensor("head.conv_final.weight", (quarter, 1, 2, 2)), 2, 2, 1, quarter)
	final = UpConvolution(Tuple(final_weight[kx, ky, :, :] for (kx, ky) in ((1, 1), (2, 1), (1, 2), (2, 2))),
		copy(get_tensor("head.conv_final.bias", (1,))), :sigmoid)
	stem1, stem2a, stem2b, stem3, stem4 = stem.stem1, stem.stem2a, stem.stem2b, stem.stem3, stem.stem4
	network = DBNetwork((Dense(stem1), Dense(stem2a), Dense(stem2b), Dense(stem3)), Pointwise(stem4), stages,
		adjust, project, pan, lateral, intraclass, down, up, final)
	PaddleDetSegmenter(network, Float32(thresh), Float32(box_thresh), Float32(unclip_ratio), listed, path, bytes2hex(SHA.sha256(bytes)))
end

segmentation_input(model::PaddleDetSegmenter, image::Array{UInt8, 3}) = (input = db_input(image),)

network_output(model::PaddleDetSegmenter, prepared::NamedTuple; kwargs...) = db_probabilities(model.network, prepared.input)

"""
The lines of the page `image` from the probabilities `output` of `model` (`network_output`), as PaddleOCR's OCR
pipeline finds them (`db_boxes`) and orders them (`sort_quad_boxes`); in columns from right to left, each from the top,
when `text_direction` is `"vertical-rl"`, from left to right when `"vertical-lr"`. Each line's outline is its four
corners, and its baseline down its middle when it is half as high again as it is wide, as the lines of vertical
writing, else along its foot. There are no regions.
"""
function segment_output(model::PaddleDetSegmenter, output::AbstractMatrix{Float32}, prepared::NamedTuple, image::Array{UInt8, 3};
		path::AbstractString = "", text_direction::AbstractString = "horizontal-lr")
	text_direction in ("horizontal-lr", "horizontal-rl", "vertical-lr", "vertical-rl") ||
		throw(ArgumentError("The text direction is \"horizontal-lr\", \"horizontal-rl\", \"vertical-lr\" or \"vertical-rl\", not \"$(text_direction)\"."))
	width, height = size(image, 2), size(image, 3)
	boxes, _ = db_boxes(output, width, height; thresh = model.thresh, box_thresh = model.box_thresh, unclip_ratio = model.unclip_ratio)
	boxes = boxes[sort_quad_boxes(boxes)]
	if startswith(text_direction, "vertical")
		centre(b) = sum(first, b) / 4
		sort!(boxes; by = b -> (text_direction == "vertical-rl" ? -centre(b) : centre(b)), alg = MergeSort)
	end
	lines = map(enumerate(boxes)) do (i, b)
		top_left, top_right, bottom_right, bottom_left = b
		mid(p, q) = ((p[1] + q[1]) ÷ 2, (p[2] + q[2]) ÷ 2)
		tall = hypot(top_left[1] - bottom_left[1], top_left[2] - bottom_left[2]) >= 1.5 * hypot(top_left[1] - top_right[1], top_left[2] - top_right[2])
		baseline = tall ? [mid(top_left, top_right), mid(bottom_left, bottom_right)] : [bottom_left, bottom_right]
		TextLine("line_$(i)", baseline, collect(b), "")
	end
	Segmentation(path, width, height, lines, fill("default", length(lines)), Region[], [Int[] for _ in lines])
end

# What Seshat tells of a PP-OCRv6 detection model: its parts, tensors, settings and checks, as of the other
# segmentation models (summary.jl, checks.jl)

"""The configuration of the PP-OCRv6 detection model `model`, the `config.json` of its folder."""
paddledet_config(model::PaddleDetSegmenter) = JSON.parsefile(joinpath(dirname(model.path), "config.json"))

"""The name PaddlePaddle gives the detection model `model`, from its configuration, as `PP-OCRv6_medium_det`."""
function paddledet_name(model::PaddleDetSegmenter)
	type = String(get(paddledet_config(model), "model_type", "pp_ocrv6_medium_det"))
	replace(type, r"^pp_ocrv(\d+)" => s"PP-OCRv\1")
end

weight_tensors(model::PaddleDetSegmenter) = copy(model.tensors)

"""
The parts of the network of `model`, in order, each with what it is, its weights and its output (its channels and how
many times smaller than the page, as it is scaled, it is), for `write_model_summary` and the checks: the stem and the
blocks of PP-LCNetV4, the neck, the head of DB and the binarisation that turns its map into boxes. The height of each
output is that of the page, which keeps its size, divided (`nothing`).
"""
function paddledet_layers(model::PaddleDetSegmenter)
	config = paddledet_config(model)
	count(prefix) = sum(t -> t.count, (t for t in model.tensors if startswith(t.name, prefix)); init = 0)
	output(divisor, channels) = Dict{String, Any}("height" => nothing, "channels" => channels, "width_divisor" => divisor)
	backbone = config["backbone_config"]
	stem = Int(backbone["stem_channels"][3])
	layers = Dict{String, Any}[]
	divisor = 4
	push!(layers, Dict{String, Any}("kind" => "stem", "filters" => stem, "weights" => count("model.backbone.encoder.convolution."),
		"output" => output(divisor, stem)))
	for (s, specs) in enumerate(backbone["block_configs"]), (k, spec) in enumerate(specs)
		kernel, in, out, stride, se = spec
		stride = stride isa AbstractVector ? Int.(stride) : [Int(stride), Int(stride)]
		divisor *= stride[1]
		push!(layers, Dict{String, Any}("kind" => "lcnet block", "name" => "stage$(s).$(k - 1)", "kernel" => [Int(kernel), Int(kernel)],
			"filters" => Int(out), "stride" => stride, "squeeze_excitation" => Bool(se), "residual" => in == out && stride == [1, 1],
			"weights" => count("model.backbone.encoder.blocks.$(s - 1).blocks.$(k - 1)."), "output" => output(divisor, Int(out))))
	end
	neck = Int(config["neck_out_channels"])
	scales = length(backbone["block_configs"])
	push!(layers, Dict{String, Any}("kind" => "neck", "name" => "neck", "scales" => scales, "filters" => neck ÷ 4,
		"intraclass_blocks" => Int(config["intraclass_block_number"]), "weights" => count("model.neck."), "output" => output(4, neck)))
	push!(layers, Dict{String, Any}("kind" => "db head", "name" => "head", "weights" => count("head."), "output" => output(1, 1)))
	push!(layers, Dict{String, Any}("kind" => "binarisation", "name" => "binarisation", "thresh" => model.thresh,
		"box_thresh" => model.box_thresh, "unclip_ratio" => model.unclip_ratio, "weights" => 0))
	layers
end

# The settings of a PP-OCRv6 detection model worth reading: how a page is scaled, and how the map of its head is
# turned into boxes
metadata_entries(model::PaddleDetSegmenter) = Pair{String, Any}["model_type" => paddledet_name(model),
	"scaling" => "the page kept at its size, its sides rounded to multiples of 32, the shorter at least 64, the longer at most 4000",
	"thresh" => model.thresh, "box_thresh" => model.box_thresh, "unclip_ratio" => model.unclip_ratio, "box_type" => "quad"]

model_vgsl(model::PaddleDetSegmenter) = nothing
model_architecture(model::PaddleDetSegmenter) = paddledet_name(model)
record_metadata(model::PaddleDetSegmenter) = Dict{String, Any}()
segmenter_topline(model::PaddleDetSegmenter) = nothing
segmenter_kinds(model::PaddleDetSegmenter) = "text"

function model_summary(model::PaddleDetSegmenter, name::AbstractString)
	Dict("name" => name, "model_type" => "segmentation", "vgsl" => nothing, "architecture" => model_architecture(model),
		"input" => Dict("height" => nothing, "channels" => 3, "multiple" => 32, "shortest" => 64, "longest" => 4000),
		"layers" => paddledet_layers(model), "weights" => sum(t -> t.count, model.tensors; init = 0),
		"classes" => [Dict("group" => "boxes", "name" => "text", "channel" => 0)], "topline" => nothing,
		"bounding_regions" => String[], "lines" => "boxes", "metadata" => metadata_summary(model), "tensors" => tensors_summary(model))
end

"""
	write_model_summary(path, model::PaddleDetSegmenter; name = "", checks = nothing, source = nothing) -> path

Write to `path` a JSON description of the PP-OCRv6 detection model `model`, as of a segmentation model in Kraken's
format: `architecture`, its name (`PP-OCRv6_medium_det`), in place of a VGSL specification, the parts of its network
in `layers`, its input, a page kept at its size, its one kind of object, `text`, in the group `boxes`, `lines`,
`"boxes"`, as it finds each line as a box, and its tensors, with the names of the Transformers port.
"""
function write_model_summary(path::AbstractString, model::PaddleDetSegmenter; name::AbstractString = "", checks = nothing,
		source::Union{Nothing, AbstractString} = nothing)
	summary = model_summary(model, name)
	summary["record"] = model_record(model; name, source, weights = summary["weights"])
	checks === nothing || (summary["checks"] = checks_summary(checks))
	write(path, JSON.json(summary))
	path
end

"""
	check_model(model::PaddleDetSegmenter; source = nothing) -> NamedTuple

The checks of the PP-OCRv6 detection model `model`, as [`check_model`](@ref) gives them for a model of Kraken's
format: with `source`, the folder or safetensors file it was loaded from, its tensors, by name, against those its network read,
each at the shape its configuration (`config.json`) implies, a tensor of the file not read or one read and not in
the file failing; and its one output, a map of the probability that each point lies on a line.
"""
function check_model(model::PaddleDetSegmenter; source::Union{AbstractString, Nothing} = nothing)
	rows = Any[]
	if source !== nothing
		# a folder as PaddlePaddle publishes the model, or its model.safetensors
		bytes = read(isdir(source) ? joinpath(source, "model.safetensors") : source)
		n = Int(ltoh(reinterpret(UInt64, bytes[1:8])[1]))
		header = JSON.parse(String(bytes[9:8 + n]))
		found = Dict{String, Vector{Int}}(String(k) => Int.(e["shape"]) for (k, e) in header
			if k != "__metadata__" && !endswith(k, "num_batches_tracked"))
		expected = Dict(t.name => t.shape for t in model.tensors)
		for (index, name) in enumerate(sort!(collect(union(keys(found), keys(expected)))))
			e, f = get(expected, name, nothing), get(found, name, nothing)
			push!(rows, (index = index, expected = e === nothing ? "" : join(e, "×"), found = f === nothing ? "" : join(f, "×"),
				layer = name, expected_weights = e === nothing ? Vector{Int}[] : [e], found_weights = f === nothing ? Vector{Int}[] : [f],
				matches = e !== nothing && e == f))
		end
	end
	(architecture = rows, architecture_matches = all(row -> row.matches, rows), outputs = 1, normalisation = nothing,
		coverage = nothing, metadata = metadata_entries(model), source = source === nothing ? nothing : String(source),
		same_file = false, expected_layers = paddledet_layers(model), expected_input = (height = 0, channels = 3),
		network = "the network of $(paddledet_name(model))", unit = "tensor", task = "segmentation",
		output_kind = "channel of the probabilities of its head", classes = 1, classes_match = true)
end

"""
The architecture of the PP-OCRv6 detection model in `folder`, as [`model_specification`](@ref) gives it, read from its
configuration without its weights: a segmentation model of the architecture its name gives (`PP-OCRv6_medium_det`),
with no VGSL specification, a page of any height (0) in colour, its sides rounded to a `multiple` of 32, the shorter at
least `shortest` (64) and the longer at most `longest` (4,000) pixels, one kind of object, `text`, in the group
`"boxes"`, and the settings [`load_paddledet`](@ref) turns the map of its head into boxes with by default (`thresh`,
`box_thresh`, `unclip_ratio`).
"""
function paddledet_specification(folder::AbstractString)
	type = String(get(JSON.parsefile(joinpath(folder, "config.json")), "model_type", "pp_ocrv6_medium_det"))
	(task = "segmentation", architecture = replace(type, r"^pp_ocrv(\d+)" => s"PP-OCRv\1"), vgsl = "", height = 0, channels = 3,
		layers = vgsl_layer.(SubString{String}[]), alphabet = String[], normalisation = nothing, classes = Dict("boxes" => ["text"]),
		class_mapping = Dict("boxes" => Dict("text" => 0)), topline = nothing, bounding_regions = String[], widths = Int[],
		multiple = 32, shortest = 64, longest = 4000, thresh = 0.3, box_thresh = 0.6, unclip_ratio = 1.5)
end
