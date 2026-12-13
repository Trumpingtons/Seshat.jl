# Kraken 7.2's binarisation, nlbin (kraken/binarization.py, after Thomas Breuel's ocropus-nlbin, Apache 2.0), and the
# functions of SciPy's ndimage it is made of, as SciPy 1.16 computes them: zoom and affine_transform with cubic splines
# (spline_filter, mode "constant"), percentile_filter and gaussian_filter (mode "reflect"), binary_dilation, and NumPy's
# percentile (numpy_percentile, in formulasplit.jl). The page is held as NumPy holds it, rows first: a matrix of (height, width).

# The pole of the cubic B-spline, and the gain of its filter
const SPLINE_POLE = sqrt(3.0) - 2.0

"""
SciPy's spline_filter1d of order 3 along each column of `c` (in place): the coefficients of the cubic B-spline through
the values, the signal mirrored at its ends (SciPy's prefilter for modes "mirror" and "constant").
"""
function spline_coefficients!(c::AbstractVector{Float64})
	n = length(c)
	n == 1 && return c
	z = SPLINE_POLE
	gain = (1.0 - z) * (1.0 - 1.0 / z)
	c .*= gain
	# _init_causal_mirror
	z_i = z
	z_n_1 = z^(n - 1)
	c[1] = c[1] + z_n_1 * c[n]
	for i in 1:n - 2
		c[1] += z_i * (c[i + 1] + z_n_1 * c[n - i])
		z_i *= z
	end
	c[1] /= 1.0 - z_n_1 * z_n_1
	for i in 2:n
		c[i] += z * c[i - 1]
	end
	# _init_anticausal_mirror
	c[n] = (z * c[n - 1] + c[n]) * z / (z * z - 1.0)
	for i in n - 1:-1:1
		c[i] = z * (c[i + 1] - c[i])
	end
	c
end

"""SciPy's spline_filter of order 3 of the matrix `x`: along its rows' axis, then its columns'."""
function spline_filter3(x::Matrix{Float64})
	c = copy(x)
	for j in axes(c, 2)
		spline_coefficients!(view(c, :, j))
	end
	for i in axes(c, 1)
		spline_coefficients!(view(c, i, :))
	end
	c
end

"""The weights of the cubic B-spline at the four knots around `x`, as SciPy's get_spline_interpolation_weights gives them."""
function spline_weights(x::Float64)
	y = x - floor(x)
	z = 1.0 - y
	w1 = (y * y * (y - 2.0) * 3.0 + 4.0) / 6.0
	w2 = (z * z * (z - 2.0) * 3.0 + 4.0) / 6.0
	w0 = z * z * z / 6.0
	w3 = 1.0 - w0 - w1 - w2
	(w0, w1, w2, w3)
end

"""The index `idx` (from 0) of an axis of `len` values mirrored at its ends, as SciPy maps the knots of a spline."""
function mirror_index(idx::Int, len::Int)
	len <= 1 && return 0
	s2 = 2len - 2
	if idx < 0
		idx = s2 * (-idx ÷ s2) + idx
		idx = idx <= 1 - len ? idx + s2 : -idx
	elseif idx >= len
		idx -= s2 * (idx ÷ s2)
		idx >= len && (idx = s2 - idx)
	end
	idx
end

"""
The value at (`r`, `c`), counted from 0, of the cubic spline of coefficients `coefficients`, as SciPy interpolates in
mode "constant": `cval` outside the grid, the knots past its edges mirrored.
"""
function spline_value(coefficients::Matrix{Float64}, r::Float64, c::Float64; cval::Float64 = 0.0)
	rows, cols = size(coefficients)
	(r < 0 || r > rows - 1 || c < 0 || c > cols - 1) && return cval
	wr, wc = spline_weights(r), spline_weights(c)
	r0, c0 = floor(Int, r) - 1, floor(Int, c) - 1
	value = 0.0
	for a in 0:3
		ri = mirror_index(r0 + a, rows) + 1
		row = 0.0
		for b in 0:3
			row += coefficients[ri, mirror_index(c0 + b, cols) + 1] * wc[b + 1]
		end
		value += row * wr[a + 1]
	end
	value
end

"""SciPy's zoom of `x` by `factor`, cubic, in mode "constant": the shape rounded as Python rounds, the corners kept."""
function spline_zoom(x::Matrix{Float64}, factor::Float64)
	rows, cols = size(x)
	out_rows, out_cols = round(Int, rows * factor, RoundNearest), round(Int, cols * factor, RoundNearest)
	zr = out_rows > 1 ? (rows - 1) / (out_rows - 1) : 0.0
	zc = out_cols > 1 ? (cols - 1) / (out_cols - 1) : 0.0
	coefficients = spline_filter3(x)
	out = Matrix{Float64}(undef, out_rows, out_cols)
	Threads.@threads for i in 1:out_rows
		for j in 1:out_cols
			out[i, j] = spline_value(coefficients, (i - 1) * zr, (j - 1) * zc)
		end
	end
	out
end

"""SciPy's affine_transform of `x` by the diagonal matrix of `scale` (rows, columns) into `shape`, cubic, in mode "constant"."""
function spline_scale(x::Matrix{Float64}, scale::NTuple{2, Float64}, shape::NTuple{2, Int})
	coefficients = spline_filter3(x)
	out = Matrix{Float64}(undef, shape...)
	Threads.@threads for i in 1:shape[1]
		for j in 1:shape[2]
			out[i, j] = spline_value(coefficients, scale[1] * (i - 1), scale[2] * (j - 1))
		end
	end
	out
end

"""The index `idx` (from 0) of an axis of `len` values reflected at its ends (SciPy's mode "reflect": d c b a | a b c d)."""
function reflect_index(idx::Int, len::Int)
	len == 1 && return 0
	period = 2len
	idx = mod(idx, period)
	idx < len ? idx : period - 1 - idx
end

"""
SciPy's percentile_filter of `x` at `percentile` over a window of `size` (rows, columns), in mode "reflect": the value of
rank `int(size * percentile / 100)` of the window, whose centre is at `size ÷ 2` of each axis.
"""
function nlbin_percentile_filter(x::Matrix{Float64}, percentile::Real, size::NTuple{2, Int})
	rows, cols = Base.size(x)
	n = size[1] * size[2]
	rank = percentile == 100 ? n - 1 : unsafe_trunc(Int, Float64(n) * percentile / 100.0)
	out = similar(x)
	Threads.@threads for i in 1:rows
		window = Vector{Float64}(undef, n)
		for j in 1:cols
			k = 0
			for a in 0:size[1] - 1, b in 0:size[2] - 1
				k += 1
				window[k] = x[reflect_index(i - 1 + a - size[1] ÷ 2, rows) + 1, reflect_index(j - 1 + b - size[2] ÷ 2, cols) + 1]
			end
			out[i, j] = partialsort!(window, rank + 1)
		end
	end
	out
end

"""
SciPy's correlate1d of each line of `x` along `dim` with the symmetric `weights` (of half-width `radius`), in mode
"reflect", summed as SciPy sums a symmetric filter: the centre, then each pair of values the same distance from it.
"""
function symmetric_correlate(x::Matrix{Float64}, weights::Vector{Float64}, radius::Int, dim::Int)
	out = similar(x)
	len = size(x, dim)
	lines = size(x, 3 - dim)
	Threads.@threads for l in 1:lines
		line = dim == 1 ? view(x, :, l) : view(x, l, :)
		target = dim == 1 ? view(out, :, l) : view(out, l, :)
		for i in 1:len
			value = line[i] * weights[radius + 1]
			for j in -radius:-1
				value += (line[reflect_index(i - 1 + j, len) + 1] + line[reflect_index(i - 1 - j, len) + 1]) * weights[radius + 1 + j]
			end
			target[i] = value
		end
	end
	out
end

"""SciPy's gaussian_filter of `x` of standard deviation `sigma`, in mode "reflect": along its rows' axis, then its columns'."""
function nlbin_gaussian_filter(x::Matrix{Float64}, sigma::Float64)
	radius = unsafe_trunc(Int, 4.0 * sigma + 0.5)
	weights = gaussian_kernel(sigma, 0, radius)
	symmetric_correlate(symmetric_correlate(x, weights, radius, 1), weights, radius, 2)
end

"""
SciPy's binary_dilation of `x` by a line of `n` ones along `dim`, outside the matrix false: a pixel is set when one in the
`n` from `n ÷ 2 - 1` before it to `n ÷ 2` after it is (the structure reflected, as dilation reflects it).
"""
function line_dilation(x::BitMatrix, n::Int, dim::Int)
	out = falses(size(x))
	before, after = n - 1 - n ÷ 2, n ÷ 2
	len = size(x, dim)
	for l in 1:size(x, 3 - dim)
		for i in 1:len
			set = false
			for k in max(1, i - before):min(len, i + after)
				if (dim == 1 ? x[k, l] : x[l, k])
					set = true
					break
				end
			end
			dim == 1 ? (out[i, l] = set) : (out[l, i] = set)
		end
	end
	out
end

"""
	nlbin(image; threshold = 0.5, zoom = 0.5, escale = 1.0, border = 0.1, perc = 80, range = 20, low = 5, high = 90) -> Array{UInt8, 3}

The page `image` (bands, width, height) binarised as Kraken 7.2's `nlbin` binarises it, a page of one band, black (0)
and white (255). Thomas Breuel's non-linear binarisation of ocropus: the page in grey, its values scaled from 0 to 1;
its background estimated on the page zoomed by `zoom`, by the `perc` percentile of windows of `range` by 2 and 2 by
`range` pixels, scaled back and taken away; the black and white levels estimated as the `low` and `high` percentiles of
the parts of the page, `border` of each side left out, where its values vary (by Gaussian filters of 20 `escale`, the
parts dilated by 50 `escale` pixels); the page stretched between them, and each pixel white above `threshold`. A page of
two colours already is returned unchanged.
"""
function nlbin(image::Array{UInt8, 3}; threshold::Real = 0.5, zoom::Real = 0.5, escale::Real = 1.0, border::Real = 0.1,
		perc::Real = 80, range::Int = 20, low::Real = 5, high::Real = 90)
	colours = Set{NTuple{3, UInt8}}()
	for i in CartesianIndices((size(image, 2), size(image, 3)))
		push!(colours, size(image, 1) == 1 ? (image[1, i], image[1, i], image[1, i]) : (image[1, i], image[2, i], image[3, i]))
		length(colours) > 2 && break
	end
	length(colours) == 2 && return image
	raw = Float64.(permutedims(grey(image))) ./ 255.0
	lowest, highest = extrema(raw)
	lowest == highest && throw(ArgumentError("The page is empty: all its pixels are the same."))
	page = raw .- lowest
	page ./= maximum(page)
	# the background, estimated on the page zoomed out
	m = spline_zoom(page, Float64(zoom))
	m = nlbin_percentile_filter(m, perc, (range, 2))
	m = nlbin_percentile_filter(m, perc, (2, range))
	m = spline_scale(m, (size(m, 1) / size(page, 1), size(m, 2) / size(page, 2)), size(page))
	flat = clamp.(page .- m .+ 1, 0.0, 1.0)
	# the black and white levels, from the parts of the page where its values vary
	d0, d1 = size(flat)
	o0, o1 = unsafe_trunc(Int, border * d0), unsafe_trunc(Int, border * d1)
	est = flat[o0 + 1:d0 - o0, o1 + 1:d1 - o1]
	sigma = escale * 20.0
	v = sqrt.(nlbin_gaussian_filter((est .- nlbin_gaussian_filter(est, sigma)) .^ 2, sigma))
	v = v .> 0.3 * maximum(v)
	reach = unsafe_trunc(Int, escale * 50)
	v = line_dilation(line_dilation(v, reach, 1), reach, 2)
	chosen = est[v]
	lo, hi = numpy_percentile(chosen, low), numpy_percentile(chosen, high)
	flat .-= lo
	flat ./= hi - lo
	clamp!(flat, 0.0, 1.0)
	reshape(permutedims(UInt8.(255 .* (flat .> threshold))), 1, size(flat, 2), size(flat, 1))
end
