# Ported from Kraken 7.2 (kraken/lib/dataset/augment.py), Copyright Benjamin Kiessling, Apache License 2.0: see NOTICE.md.
# Ported in part from torchvision 0.29, Copyright Soumith Chintala, BSD 3-Clause License: see NOTICE.md.
# The augmentation of the training lines of `fine_tune(...; augment = true)`, Kraken 7.2's DefaultAugmenter (ketos
# train --augment): the same 13 distortions of a line, with the same probabilities and ranges, after torchvision's and
# Kraken's own code, drawn with Julia's random numbers, so that it matches Kraken in kind, not value for value. The
# warps sample the line by bilinear interpolation with NNlib's grid_sample, as torchvision's do with PyTorch's. A line
# in colour, as PP-OCRv6 reads it, is distorted as Kraken distorts it: each distortion drawn once for the line and
# applied to its three channels alike, the show-through and the microfilm made from the mean of the channels, the
# grayscale torchvision's grey of the channels and the colour jitter torchvision's ColorJitter.
module Augmentation

import NNlib
import Random

"""
	augment(rng, x; p = 0.5, max_ops = 3)

The line `x` augmented as Kraken's DefaultAugmenter augments a training line, `x` as the network reads it, 0 to 1, ink
high: in grey (height, width), as a model in Kraken's format reads it, or in colour (width, height, 3), as PP-OCRv6
reads it. Half the lines are left as they are; for the others each of the distortions of `RECIPE` is drawn with its
probability, at most 3 of them are kept (3 at random, in the recipe's order, when more are drawn), they are applied in
turn, and the result is clamped to 0 to 1. Every number is drawn from `rng`.
"""
augment(rng, x::Matrix{Float32}; p::Real = 0.5, max_ops::Int = 3) = distort(rng, x, p, max_ops)

function augment(rng, x::Array{Float32, 3}; p::Real = 0.5, max_ops::Int = 3)
	planes = permutedims(x, (2, 1, 3))  # (height, width, channels), as the distortions take a line
	y = distort(rng, planes, p, max_ops)
	y === planes ? x : permutedims(y, (2, 1, 3))
end

"""
The line `x` (height, width), or (height, width, channels), distorted as [`augment`](@ref) says, with the probability
`p` and at most `max_ops` distortions.
"""
function distort(rng, x::AbstractArray{Float32}, p::Real, max_ops::Int)
	rand(rng) >= p && return x
	chosen = [f for (f, q) in RECIPE if rand(rng) < q]
	length(chosen) > max_ops && (chosen = chosen[sort(Random.randperm(rng, length(chosen))[1:max_ops])])
	for f in chosen
		x = f(rng, x)
	end
	clamp.(x, 0.0f0, 1.0f0)
end

"""A number drawn uniformly between `a` and `b` (Kraken's `_u`)."""
between(rng, a::Real, b::Real) = a + (b - a) * rand(rng)

"""
An image of `size` (height, width), by default that of `x`, whose pixel (column, row), numbered from 0, is `x` (height,
width), or each channel of `x` (height, width, channels), at the 0-based coordinates `source(column, row)`, by bilinear
interpolation and 0 outside `x`: NNlib's `grid_sample`, whose -1 and 1 are the centres of the corner pixels.
"""
function warped(x::AbstractArray{Float32}, source; size::NTuple{2, Int} = (Base.size(x, 1), Base.size(x, 2)))
	h, w, channels = Base.size(x, 1), Base.size(x, 2), Base.size(x, 3)
	grid = Array{Float32}(undef, 2, size..., 1)
	for j in 1:size[2], i in 1:size[1]
		c, r = source(j - 1, i - 1)
		grid[1, i, j, 1] = 2 * r / max(h - 1, 1) - 1
		grid[2, i, j, 1] = 2 * c / max(w - 1, 1) - 1
	end
	y = NNlib.grid_sample(reshape(x, h, w, channels, 1), grid; padding_mode = :zeros)
	x isa AbstractMatrix ? y[:, :, 1, 1] : y[:, :, :, 1]
end

"""One of torchvision's four warps of Kraken's recipe, each as likely: an affine map, a perspective, a rotation, an elastic warp."""
warp(rng, x) = (affine, perspective, rotation, elastic)[rand(rng, 1:4)](rng, x)

"""
torchvision's RandomAffine of Kraken's recipe: a translation of up to 2% of the width and 4% of the height (rounded to
pixels), a scale of 0.92 to 1.08 and a horizontal shear of -3 to 3 degrees, about the centre of the line.
"""
function affine(rng, x)
	h, w = size(x)
	tx = round(Int, between(rng, -0.02w, 0.02w))
	ty = round(Int, between(rng, -0.04h, 0.04h))
	s = between(rng, 0.92, 1.08)
	t = tan(deg2rad(between(rng, -3.0, 3.0)))
	cx, cy = (w - 1) / 2, (h - 1) / 2
	# the map takes p to s [1 -t; 0 1] (p - c) + c + (tx, ty); the line is sampled at its inverse
	warped(x, (c, r) -> begin
		u, v = (c - cx - tx) / s, (r - cy - ty) / s
		(u + t * v + cx, v + cy)
	end)
end

"""torchvision's RandomRotation of Kraken's recipe: a rotation of -2 to 2 degrees about the centre of the line."""
function rotation(rng, x)
	h, w = size(x)
	a = deg2rad(between(rng, -2.0, 2.0))
	cx, cy = (w - 1) / 2, (h - 1) / 2
	warped(x, (c, r) -> (cos(a) * (c - cx) + sin(a) * (r - cy) + cx, -sin(a) * (c - cx) + cos(a) * (r - cy) + cy))
end

"""
torchvision's RandomPerspective of Kraken's recipe (a distortion scale of 0.15): each corner of the line moved inwards
by up to 15% of half the width and half the height, drawn in whole pixels, and the line mapped onto the new corners.
"""
function perspective(rng, x)
	h, w = size(x)
	bh, bw = trunc(Int, 0.15 * (h ÷ 2)) + 1, trunc(Int, 0.15 * (w ÷ 2)) + 1
	ends = [(rand(rng, 0:bw - 1), rand(rng, 0:bh - 1)), (rand(rng, w - bw:w - 1), rand(rng, 0:bh - 1)),
		(rand(rng, w - bw:w - 1), rand(rng, h - bh:h - 1)), (rand(rng, 0:bw - 1), rand(rng, h - bh:h - 1))]
	starts = [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]
	m = homography(ends, starts)
	warped(x, (c, r) -> begin
		d = m[3, 1] * c + m[3, 2] * r + 1
		((m[1, 1] * c + m[1, 2] * r + m[1, 3]) / d, (m[2, 1] * c + m[2, 2] * r + m[2, 3]) / d)
	end)
end

"""The homography (3 by 3, its last entry 1) that takes the four points `from` (column, row) to `to`."""
function homography(from, to)
	a, b = zeros(8, 8), zeros(8)
	for (k, ((x, y), (u, v))) in enumerate(zip(from, to))
		a[2k - 1, :] = [x, y, 1, 0, 0, 0, -u * x, -u * y]
		a[2k, :] = [0, 0, 0, x, y, 1, -v * x, -v * y]
		b[2k - 1], b[2k] = u, v
	end
	q = a \ b
	[q[1] q[2] q[3]; q[4] q[5] q[6]; q[7] q[8] 1]
end

"""
torchvision's ElasticTransform of Kraken's recipe (alpha 20, sigma 5): a displacement of each pixel in each direction,
drawn uniformly between -1 and 1, smoothed by a Gaussian blur of 41 pixels and scaled by alpha over the width (across)
and the height (down) in torchvision's coordinates, -1 to 1 over the line, so by up to alpha / 2 pixels.
"""
function elastic(rng, x; alpha::Real = 20.0, sigma::Real = 5.0)
	h, w = size(x)
	k = trunc(Int, 8 * sigma + 1)
	iseven(k) && (k += 1)
	dx = gaussian_blur(2 .* rand(rng, Float32, h, w) .- 1, k, sigma)
	dy = gaussian_blur(2 .* rand(rng, Float32, h, w) .- 1, k, sigma)
	warped(x, (c, r) -> (c + dx[r + 1, c + 1] * alpha / 2, r + dy[r + 1, c + 1] * alpha / 2))
end

"""torchvision's Gaussian kernel of `k` taps for `sigma`: the softmax of -(t / sigma)^2 over `k` points from -(k - 1) / 2√2 to (k - 1) / 2√2."""
function torch_gaussian(k::Int, sigma::Real)
	lim = (k - 1) / (2 * sqrt(2.0))
	g = exp.(-(range(-lim, lim; length = k) ./ sigma) .^ 2)
	Float32.(g ./ sum(g))
end

"""The index `i` of 1 to `n` reflected at the ends, as PyTorch's reflect padding reflects it (the end pixel not repeated)."""
function reflect(i::Int, n::Int)
	n == 1 && return 1
	m = mod(i - 1, 2n - 2)
	m < n ? m + 1 : 2n - 1 - m
end

"""`x` blurred by torchvision's Gaussian blur of `k` by `k` taps for `sigma`, its edges reflected, each channel alike."""
function gaussian_blur(x::Matrix{Float32}, k::Int, sigma::Real)
	g = torch_gaussian(k, sigma)
	r = k ÷ 2
	h, w = size(x)
	down = [sum(g[t + r + 1] * x[reflect(i + t, h), j] for t in -r:r) for i in 1:h, j in 1:w]
	[sum(g[t + r + 1] * down[i, reflect(j + t, w)] for t in -r:r) for i in 1:h, j in 1:w]
end

gaussian_blur(x::Array{Float32, 3}, k::Int, sigma::Real) = stack(gaussian_blur(x[:, :, b], k, sigma) for b in axes(x, 3))

"""The mean of the channels of `x` (height, width): `x` itself in grey, as Kraken's `mean(0)` of a line."""
channel_mean(x::Matrix{Float32}) = x
channel_mean(x::Array{Float32, 3}) = dropdims(sum(x; dims = 3); dims = 3) ./ Float32(size(x, 3))

"""The grey line `t` (height, width) in as many channels as `x`, each the same, as Kraken expands a grey result."""
like_channels(x::Matrix{Float32}, t::Matrix{Float32}) = t
like_channels(x::Array{Float32, 3}, t::Matrix{Float32}) = repeat(t, 1, 1, size(x, 3))

"""Kraken's morph: the ink dilated (the most of each 3 by 3 pixels) or eroded (the least), each as likely, by half to all the way."""
function morph(rng, x)
	h, w = size(x, 1), size(x, 2)
	dilate = rand(rng) < 0.5
	m = similar(x)
	for c in axes(x, 3), j in 1:w, i in 1:h
		v = x[i, j, c]
		for b in max(1, j - 1):min(w, j + 1), a in max(1, i - 1):min(h, i + 1)
			v = dilate ? max(v, x[a, b, c]) : min(v, x[a, b, c])
		end
		m[i, j, c] = v
	end
	x .+ Float32(between(rng, 0.5, 1.0)) .* (m .- x)
end

"""
Kraken's show-through, the ink of the verso: the line (the mean of its channels) mirrored, blurred by the mean of 5 by 5
pixels (0 beyond the edges), shifted circularly by up to a sixth of the height and across the width, and kept where
0.08 to 0.25 of it is darker than the line, in every channel.
"""
function show_through(rng, x)
	h, w = size(x, 1), size(x, 2)
	mirrored = reverse(channel_mean(x); dims = 2)
	ghost = [sum(mirrored[a, b] for b in max(1, j - 2):min(w, j + 2), a in max(1, i - 2):min(h, i + 2)) / 25
		for i in 1:h, j in 1:w]
	ghost = circshift(ghost, (trunc(Int, between(rng, -h / 6, h / 6)), trunc(Int, between(rng, 0, w))))
	max.(x, Float32(between(rng, 0.08, 0.25)) .* ghost)
end

"""Kraken's ruling: one or two faint ruled lines, 1 to 2 pixels wide, at 0.1 to 0.3 of the ink, across the line at a slope of up to 2 pixels."""
function ruling(rng, x)
	h, w = size(x, 1), size(x, 2)
	out = x
	for _ in 1:rand(rng, 1:2)
		start = between(rng, 0, h - 1)
		slope = between(rng, -2.0, 2.0) / max(w - 1, 1)
		width = between(rng, 1.0, 2.0)
		strength = between(rng, 0.1, 0.3)
		band = [Float32(strength * clamp(width - abs(i - 1 - (start + (j - 1) * slope)), 0, 1)) for i in 1:h, j in 1:w]
		out = max.(out, band)
	end
	out
end

"""
Kraken's intrusion, the ascenders and descenders of the lines above and below: at the top, the bottom or both (the top
when neither is drawn), a band of 8% to 22% of the height filled with the line shifted down (or up) by 65% to 90% of
its height and circularly across its width.
"""
function intrusion(rng, x)
	h, w = size(x, 1), size(x, 2)
	top, bottom = rand(rng) < 0.5, rand(rng) < 0.5
	top |= !bottom
	out = x
	for (edge, sign) in ((top, 1), (bottom, -1))
		edge || continue
		dy = trunc(Int, between(rng, 0.65, 0.9) * h)
		band = min(trunc(Int, between(rng, 0.08, 0.22) * h), dy)
		shifted = circshift(x, (sign * dy, trunc(Int, between(rng, 0, w))))
		fragment = zeros(Float32, size(x))
		rows = sign == 1 ? (1:band) : (h - band + 1:h)
		fragment[rows, :, :] .= view(shifted, rows, :, :)
		out = max.(out, fragment)
	end
	out
end

"""
Kraken's grayscale: a line in grey left as it is; a line in colour made grey, torchvision's 0.2989 of its red, 0.587 of
its green and 0.114 of its blue, in each of its three channels.
"""
grayscale(rng, x::Matrix{Float32}) = x
grayscale(rng, x::Array{Float32, 3}) = like_channels(x, grey(x))

"""torchvision's grey of a line in colour (height, width, 3): 0.2989 of its red, 0.587 of its green and 0.114 of its blue."""
grey(x::Array{Float32, 3}) = @views x[:, :, 1] .* 0.2989f0 .+ x[:, :, 2] .* 0.587f0 .+ x[:, :, 3] .* 0.114f0

"""
Kraken's colour jitter: a line in grey, its ink scaled by 0.6 to 1.15; a line in colour, torchvision's ColorJitter of
Kraken's recipe, its brightness by 0.6 to 1.15, its contrast by 0.7 to 1.3, its saturation by 0.5 to 1.5 and its hue
turned by -0.1 to 0.1 of a turn, in an order drawn at random, each result clamped to 0 to 1 but the hue's.
"""
colour(rng, x::Matrix{Float32}) = x .* Float32(between(rng, 0.6, 1.15))

function colour(rng, x::Array{Float32, 3})
	order = Random.randperm(rng, 4)
	brightness, contrast = between(rng, 0.6, 1.15), between(rng, 0.7, 1.3)
	saturation, hue = between(rng, 0.5, 1.5), between(rng, -0.1, 0.1)
	for k in order
		x = k == 1 ? blend(x, 0.0f0, brightness) : k == 2 ? blend(x, mean_grey(x), contrast) :
			k == 3 ? blend(x, grey(x), saturation) : turn_hue(x, hue)
	end
	x
end

"""The mean of the grey of a line in colour over all its pixels, as torchvision's `adjust_contrast` blends to it."""
mean_grey(x::Array{Float32, 3}) = (g = grey(x); sum(g) / length(g))

"""torchvision's `_blend`: `ratio` of `x` and the rest of `y`, clamped to 0 to 1."""
blend(x::Array{Float32, 3}, y, ratio::Real) = clamp.(Float32(ratio) .* x .+ Float32(1 - ratio) .* y, 0.0f0, 1.0f0)

"""
torchvision's `adjust_hue` of a line in colour (height, width, 3): each pixel's hue turned by `turn` of a full turn, its
saturation and value kept, by torchvision's conversions to HSV and back (after Pillow's).
"""
function turn_hue(x::Array{Float32, 3}, turn::Real)
	y = similar(x)
	t = Float32(turn)
	@inbounds for j in axes(x, 2), i in axes(x, 1)
		r, g, b = x[i, j, 1], x[i, j, 2], x[i, j, 3]
		maxc, minc = max(r, g, b), min(r, g, b)
		same = maxc == minc
		range = maxc - minc
		s = range / (same ? 1.0f0 : maxc)
		d = same ? 1.0f0 : range
		rc, gc, bc = (maxc - r) / d, (maxc - g) / d, (maxc - b) / d
		h = maxc != r ? (maxc == g ? 2.0f0 + rc - bc : 4.0f0 + gc - rc) : bc - gc
		h = mod(mod(h / 6.0f0 + 1.0f0, 1.0f0) + t, 1.0f0)
		h6 = h * 6.0f0
		k = floor(h6)
		f = h6 - k
		v = maxc
		p = clamp((1.0f0 - s) * v, 0.0f0, 1.0f0)
		q = clamp((1.0f0 - s * f) * v, 0.0f0, 1.0f0)
		u = clamp((s * f + 1.0f0 - s) * v, 0.0f0, 1.0f0)
		sector = mod(Int(k), 6)
		y[i, j, 1], y[i, j, 2], y[i, j, 3] = sector == 0 ? (v, u, p) : sector == 1 ? (q, v, p) : sector == 2 ? (p, v, u) :
			sector == 3 ? (p, q, v) : sector == 4 ? (u, p, v) : (v, p, q)
	end
	y
end

"""Kraken's gamma: the line, made dark on light again, raised to a power of 0.6 to 1.6 (torchvision's adjust_gamma)."""
function gamma(rng, x)
	g = Float32(between(rng, 0.6, 1.6))
	1 .- clamp.(clamp.(1 .- x, 0, 1) .^ g, 0, 1)
end

"""
Kraken's shading, an uneven light on the paper: the paper made darker by 0 to 10%-35% at the points of a grid of 2 rows
and 2 columns for every 192 pixels of width or so, interpolated over the line (PyTorch's bilinear interpolation with
its corners aligned, which is grid_sample's).
"""
function shading(rng, x)
	h, w = size(x, 1), size(x, 2)
	n = max(2, w ÷ 192 + 2)
	noise = rand(rng, Float32, 2, n)
	field = 1 .- noise .* Float32(between(rng, 0.1, 0.35))
	f = warped(field, (c, r) -> (c * (n - 1) / max(w - 1, 1), r / max(h - 1, 1)); size = (h, w))
	1 .- clamp.(1 .- x, 0, 1) .* f
end

"""
Kraken's microfilm: a harsh contrast, an S-curve (a sigmoid of steepness 6 to 14 about 0.45 to 0.7 of the paper's
light, stretched to 0 to 1), and a film grain of a standard deviation of 0.02 to 0.05; a line in colour made from the
mean of its channels, and grey, the same in each.
"""
function microfilm(rng, x)
	m = channel_mean(x)
	tau, k = between(rng, 0.45, 0.7), between(rng, 6.0, 14.0)
	lo, hi = 1 / (1 + exp(tau * k)), 1 / (1 + exp((tau - 1) * k))
	o = (1 ./ (1 .+ exp.(-((1 .- m) .- Float32(tau)) .* Float32(k))) .- Float32(lo)) ./ Float32(hi - lo)
	grain = randn(rng, Float32, size(m))
	like_channels(x, 1 .- o .+ grain .* Float32(between(rng, 0.02, 0.05)))
end

"""torchvision's GaussianNoise of Kraken's recipe: a noise of a standard deviation of 0.04, not clamped."""
noise(rng, x) = x .+ 0.04f0 .* randn(rng, Float32, size(x))

"""torchvision's GaussianBlur of Kraken's recipe: 3 by 3 taps, a sigma of 0.1 to 1, to keep the fine strokes."""
blur(rng, x) = gaussian_blur(x, 3, between(rng, 0.1, 1.0))

"""
torchvision's RandomErasing of Kraken's recipe: a rectangle of 1% to 8% of the line, of an aspect ratio of 0.3 to 3.3
(drawn on a log scale), set to 0, the paper; after 10 draws that do not fit in the line, the line is left as it is.
"""
function erase(rng, x)
	h, w = size(x, 1), size(x, 2)
	for _ in 1:10
		area = h * w * between(rng, 0.01, 0.08)
		aspect = exp(between(rng, log(0.3), log(3.3)))
		eh, ew = round(Int, sqrt(area * aspect)), round(Int, sqrt(area / aspect))
		eh < h && ew < w || continue
		i, j = rand(rng, 0:h - eh), rand(rng, 0:w - ew)
		y = copy(x)
		y[i + 1:i + eh, j + 1:j + ew, :] .= 0
		return y
	end
	x
end

"""Kraken's recipe: each distortion with its probability, in the order they are applied."""
const RECIPE = ((warp, 0.25), (morph, 0.20), (show_through, 0.20), (ruling, 0.15), (intrusion, 0.20), (grayscale, 0.25),
	(colour, 0.30), (gamma, 0.25), (shading, 0.20), (microfilm, 0.10), (noise, 0.20), (blur, 0.20), (erase, 0.10))

end
