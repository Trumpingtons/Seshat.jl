# The parts of Leptonica 1.82.0 that Tesseract calls to prepare a line for its LSTM networks, for images of 8-bit grey
# (a matrix of UInt8, (width, height), as Leptonica's Pix of depth 8 lies in memory): the conversion of a colour image
# to grey (pixConvertRGBToLuminance) and pixScale, which scales by area mapping, linear interpolation or smoothing, by
# the scale factor, and sharpens the result by unsharp masking. Each does what Leptonica's does, in Julia's own
# arithmetic.

"""The weights of red, green and blue in Leptonica's luminance (pix.h)."""
const LEPT_WEIGHTS = (0.3, 0.5, 0.2)

"""A value rounded to a byte, kept within 0 to 255."""
lept_byte(v::Real) = UInt8(clamp(round(Int, v), 0, 255))

"""
	lept_grey(image::Array{UInt8, 3}) -> Matrix{UInt8}

An image (bands, width, height) in grey as Leptonica makes it: one band as it is; three or four (the fourth, alpha,
left out) by pixConvertRGBToLuminance, 0.3 red, 0.5 green and 0.2 blue, rounded.
"""
function lept_grey(image::Array{UInt8, 3})
	bands, width, height = size(image)
	bands == 1 && return image[1, :, :]
	r, g, b = LEPT_WEIGHTS
	[lept_byte(r * image[1, x, y] + g * image[2, x, y] + b * image[3, x, y]) for x in 1:width, y in 1:height]
end

"""The size of a side of `n` pixels scaled by `scale`, rounded as Leptonica rounds it, halves up."""
lept_side(scale::Real, n::Int) = floor(Int, scale * n + 0.5)

"""
	lept_scale(pix::Matrix{UInt8}, scale::Float32) -> Matrix{UInt8}

`pix` scaled by `scale` in both directions as pixScale scales an image of 8-bit grey: a copy at 1; below 0.02 by
smoothing, below 0.7 by area mapping, else by linear interpolation; then sharpened by unsharp masking (a half width
of 1 and a fraction of 0.2 below 0.7, else 2 and 0.4) when the scale is above 0.2 and below 1.4.
"""
function lept_scale(pix::Matrix{UInt8}, scale::Float32)
	scale == 1f0 && return copy(pix)
	if scale < 0.7f0
		scaled = scale < 0.02f0 ? lept_scale_smooth(pix, scale) : lept_scale_area_map(pix, scale)
		return scale > 0.2f0 ? lept_unsharp(scaled, 1, 0.2) : scaled
	end
	scaled = lept_scale_linear(pix, scale)
	scale < 1.4f0 ? lept_unsharp(scaled, 2, 0.4) : scaled
end

"""
The share of each source pixel of an axis of `n` pixels under each of the `m` pixels it is scaled to: for each, the
first source pixel (from 1) under it and the share of it and of each after it under it, the length of it covered.
"""
function lept_area_weights(n::Int, m::Int)
	step = n / m
	map(0:m - 1) do d
		lo, hi = d * step, min((d + 1) * step, n)
		first = floor(Int, lo)
		last = min(ceil(Int, hi), n) - 1
		(first + 1, [min(hi, k + 1) - max(lo, k) for k in first:last])
	end
end

"""
Area mapping (pixScaleAreaMap): each pixel of the result the mean of the source under it, the source pixels it partly
covers counted by the share of them it covers.
"""
function lept_scale_area_map(pix::Matrix{UInt8}, scale::Float32)
	ws, hs = size(pix)
	wd, hd = lept_side(scale, ws), lept_side(scale, hs)
	(wd < 1 || hd < 1) && error("A line of $(ws) by $(hs) pixels is too small to scale by $(scale).")
	across, down = lept_area_weights(ws, wd), lept_area_weights(hs, hd)
	rows = Matrix{Float64}(undef, wd, hs)
	@inbounds for y in 1:hs, (j, (first, shares)) in enumerate(across)
		rows[j, y] = sum(shares[k] * pix[first + k - 1, y] for k in eachindex(shares)) / sum(shares)
	end
	out = Matrix{UInt8}(undef, wd, hd)
	@inbounds for (i, (first, shares)) in enumerate(down), j in 1:wd
		out[j, i] = lept_byte(sum(shares[k] * rows[j, first + k - 1] for k in eachindex(shares)) / sum(shares))
	end
	out
end

"""
Linear interpolation (pixScaleGrayLI): pixel (j, i) of the result from the four around (j ws / wd, i hs / hd) of the
source, those beyond it the nearest within.
"""
function lept_scale_linear(pix::Matrix{UInt8}, scale::Float32)
	ws, hs = size(pix)
	wd, hd = lept_side(scale, ws), lept_side(scale, hs)
	out = Matrix{UInt8}(undef, wd, hd)
	@inbounds for i in 0:hd - 1
		y = i * hs / hd
		y0 = floor(Int, y)
		fy = y - y0
		r0, r1 = clamp(y0, 0, hs - 1) + 1, clamp(y0 + 1, 0, hs - 1) + 1
		for j in 0:wd - 1
			x = j * ws / wd
			x0 = floor(Int, x)
			fx = x - x0
			c0, c1 = clamp(x0, 0, ws - 1) + 1, clamp(x0 + 1, 0, ws - 1) + 1
			v = (1 - fy) * ((1 - fx) * pix[c0, r0] + fx * pix[c1, r0]) + fy * ((1 - fx) * pix[c0, r1] + fx * pix[c1, r1])
			out[j + 1, i + 1] = lept_byte(v)
		end
	end
	out
end

"""pixScaleSmooth: each pixel of the result the mean of a square of the source, as wide as 1 / scale, rounded."""
function lept_scale_smooth(pix::Matrix{UInt8}, scale::Float32)
	ws, hs = size(pix)
	isize = clamp(round(Int, 1 / scale), 2, 10000)
	(ws < isize || hs < isize) && return fill(pix[ws ÷ 2 + 1, hs ÷ 2 + 1], 1, 1)
	wd, hd = max(1, lept_side(scale, ws)), max(1, lept_side(scale, hs))
	out = Matrix{UInt8}(undef, wd, hd)
	@inbounds for i in 0:hd - 1
		row = min(floor(Int, i * hs / hd), hs - isize)
		for j in 0:wd - 1
			column = min(floor(Int, j * ws / wd), ws - isize)
			out[j + 1, i + 1] = lept_byte(mean(Float64, view(pix, column + 1:column + isize, row + 1:row + isize)))
		end
	end
	out
end

"""
pixUnsharpMaskingGray2D, half width 1 or 2: the image plus `fraction` of its difference from the mean of the square
around each pixel, rounded; the border as wide as the half width kept as it is.
"""
function lept_unsharp(pix::Matrix{UInt8}, half::Int, fraction::Real)
	w, h = size(pix)
	out = copy(pix)
	@inbounds for i in 1 + half:h - half, j in 1 + half:w - half
		around = mean(Float64, view(pix, j - half:j + half, i - half:i + half))
		s = Float64(pix[j, i])
		out[j, i] = lept_byte(s + fraction * (s - around))
	end
	out
end
