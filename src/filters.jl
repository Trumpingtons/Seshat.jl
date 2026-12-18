# Ported in part from SciPy 1.16, Copyright SciPy Developers, BSD 3-Clause License: see NOTICE.md.
# Ported in part from scikit-image 0.26, Copyright the scikit-image team, BSD License: see NOTICE.md.
# The image filters of SciPy 1.16 and scikit-image 0.26 that Kraken 7.2's segmenter uses, as they define them
# (scipy/ndimage/src/ni_filters.c), computed in Julia's own arithmetic. A map is a matrix
# (width, height), pixel (x, y) at [x + 1, y + 1]: NumPy's axis 0 (rows) is its second dimension, and axis 1 its first.

"""
SciPy's `_gaussian_kernel1d`: the Gaussian of standard deviation `sigma` (order 0) or its first derivative (order 1),
sampled from -`radius` to `radius`.
"""
function gaussian_kernel(sigma::Float64, order::Int, radius::Int)
	order in (0, 1) || error("Gaussian kernels of order $(order) are not computed.")
	sigma2 = sigma * sigma
	x = -radius:radius
	phi = [exp(-0.5 / sigma2 * Float64(k^2)) for k in x]
	phi ./= sum(phi)
	order == 0 && return phi
	# q(x) = -x / sigma^2, as the matrix operator of SciPy computes it
	q = -1 / sigma2
	[(0.0 + Float64(k) * q) * p for (k, p) in zip(x, phi)]
end

"""
SciPy's `correlate1d` of `input` with `weights` along dimension `dim`, in double precision and stored as `T`, the line
extended by `cval` (`mode` :constant) or by its mirror image (:reflect, d c b a | a b c d | d c b a).
"""
function correlate1d(input::Matrix{<:AbstractFloat}, weights::Vector{Float64}, dim::Int; mode::Symbol = :constant,
		cval::Float64 = 0.0, T::Type{<:AbstractFloat} = eltype(input))
	correlate1d!(Matrix{T}(undef, size(input)), input, weights, dim; mode, cval)
end

"""
[`correlate1d`](@ref) written into `out`, of the size of `input`, its values stored as the element type of `out`.
Each line is copied, extended, into a buffer of doubles, and each output computed from it.
"""
function correlate1d!(out::Matrix{<:AbstractFloat}, input::Matrix{<:AbstractFloat}, weights::Vector{Float64}, dim::Int;
		mode::Symbol = :constant, cval::Float64 = 0.0)
	mode in (:constant, :reflect) || error("The mode is :constant or :reflect.")
	dim in (1, 2) || error("The dimension is 1 or 2.")
	size(out) == size(input) || error("The output is not of the size of the input.")
	size1 = length(weights) ÷ 2
	size2 = length(weights) - size1 - 1
	mode == :reflect && size(input, dim) < max(size1, size2) && error("The line is shorter than the kernel's half.")
	if dim == 1
		correlate_columns!(out, input, weights, mode == :reflect, cval)
	else
		correlate_rows!(out, input, weights, mode == :reflect, cval)
	end
	out
end

"""
Extends the line held in `buffer[size1 + 1:size1 + n]` by `size1` values before and `size2` after: its mirror image
when `reflect`, `cval` otherwise.
"""
@inline function extend_line!(buffer::AbstractVector{Float64}, n::Int, size1::Int, size2::Int, reflect::Bool, cval::Float64)
	@inbounds if reflect
		for k in 1:size1
			buffer[size1 + 1 - k] = buffer[size1 + k]
		end
		for k in 1:size2
			buffer[size1 + n + k] = buffer[size1 + n + 1 - k]
		end
	else
		for k in 1:size1
			buffer[k] = cval
		end
		for k in 1:size2
			buffer[size1 + n + k] = cval
		end
	end
	buffer
end

"""The `length(sums)` outputs of one line, extended in `buffer`, correlated with `weights`, written into `sums`."""
function correlate_line!(sums::AbstractVector{Float64}, buffer::AbstractVector{Float64}, weights::Vector{Float64})
	@inbounds for l in eachindex(sums)
		total = 0.0
		@simd for k in eachindex(weights)
			total += weights[k] * buffer[l + k - 1]
		end
		sums[l] = total
	end
	sums
end

"""Runs `f` on parts of `1:n`, one part to each of Julia's threads; on one thread, on `1:n` itself."""
function on_threads(f, n::Int)
	threads = Threads.nthreads()
	(threads == 1 || n <= 1) && return f(1:n)
	@sync for part in Iterators.partition(1:n, cld(n, threads))
		Threads.@spawn f(part)
	end
	nothing
end

"""`correlate1d!` along dimension 1: each column is a line."""
function correlate_columns!(out::Matrix{<:AbstractFloat}, input::Matrix{<:AbstractFloat}, weights::Vector{Float64},
		reflect::Bool, cval::Float64)
	n, lines = size(input)
	size1 = length(weights) ÷ 2
	size2 = length(weights) - size1 - 1
	on_threads(lines) do part
		buffer = Vector{Float64}(undef, size1 + n + size2)
		sums = Vector{Float64}(undef, n)
		for line in part
			@inbounds for i in 1:n
				buffer[size1 + i] = Float64(input[i, line])
			end
			extend_line!(buffer, n, size1, size2, reflect, cval)
			correlate_line!(sums, buffer, weights)
			@inbounds for i in 1:n
				out[i, line] = sums[i]
			end
		end
	end
	out
end

"""
`correlate1d!` along dimension 2: each row is a line. The rows are taken a block at a time, copied into the columns of a
buffer, so that each is read and written in the order of memory.
"""
function correlate_rows!(out::Matrix{<:AbstractFloat}, input::Matrix{<:AbstractFloat}, weights::Vector{Float64},
		reflect::Bool, cval::Float64)
	width, n = size(input)
	size1 = length(weights) ÷ 2
	size2 = length(weights) - size1 - 1
	block = 64
	on_threads(cld(width, block)) do part
		buffers = Matrix{Float64}(undef, size1 + n + size2, block)
		sums = Matrix{Float64}(undef, n, block)
		for b in part
			start = (b - 1) * block + 1
			rows = min(block, width - start + 1)
			@inbounds for i in 1:n, r in 1:rows
				buffers[size1 + i, r] = Float64(input[start + r - 1, i])
			end
			for r in 1:rows
				extend_line!(view(buffers, :, r), n, size1, size2, reflect, cval)
				correlate_line!(view(sums, :, r), view(buffers, :, r), weights)
			end
			@inbounds for i in 1:n, r in 1:rows
				out[start + r - 1, i] = sums[i, r]
			end
		end
	end
	out
end

"""
SciPy's `gaussian_filter` of `x` with standard deviation `sd` and the derivative orders `orders` (NumPy's axis 0, the
rows, then axis 1), mode "constant", the kernels truncated at `truncate` standard deviations.
"""
function gaussian_filter(x::Matrix{Float32}, sd::Float64, orders::NTuple{2, Int}; truncate::Float64 = 4.0)
	gaussian_filter!(similar(x), similar(x), x, sd, orders; truncate)
end

"""[`gaussian_filter`](@ref) written into `out`, the pass along the rows kept in `rows`."""
function gaussian_filter!(out::Matrix{Float32}, rows::Matrix{Float32}, x::Matrix{Float32}, sd::Float64,
		orders::NTuple{2, Int}; truncate::Float64 = 4.0)
	radius = unsafe_trunc(Int, truncate * sd + 0.5)
	# SciPy reverses the kernel, since it correlates
	correlate1d!(rows, x, reverse(gaussian_kernel(sd, orders[1], radius)), 2)
	correlate1d!(out, rows, reverse(gaussian_kernel(sd, orders[2], radius)), 1)
end

"""
Kraken's `_sato`: the Sato tubeness of `im` (scikit-image's, truncated at 8 standard deviations), the largest over the
scales 1, 3, 5, 7 and 9 of the largest eigenvalue of the Hessian of the inverted map, scaled by the square of the
scale, in single precision as NumPy computes it.
"""
function sato(im::Matrix{Float32})
	x = -im
	rows, gr, gc, hrr, hrc, hcc = (similar(x) for _ in 1:6)
	result = similar(x)
	for (k, sigma) in enumerate(1:2:9)
		sd = sigma / sqrt(2)
		gaussian_filter!(gr, rows, x, sd, (1, 0); truncate = 8.0)
		gaussian_filter!(gc, rows, x, sd, (0, 1); truncate = 8.0)
		gaussian_filter!(hrr, rows, gr, sd, (1, 0); truncate = 8.0)
		gaussian_filter!(hrc, rows, gr, sd, (0, 1); truncate = 8.0)
		gaussian_filter!(hcc, rows, gc, sd, (0, 1); truncate = 8.0)
		s2 = Float32(sigma^2)
		if k == 1
			result .= tubeness.(hrr, hrc, hcc, s2)
		else
			# the largest so far, scale after scale, as the reduction of the maps of all scales
			result .= max.(result, tubeness.(hrr, hrc, hcc, s2))
		end
	end
	result
end

"""The largest eigenvalue of the Hessian (`rr`, `rc`, `cc`) if positive, else 0, times `s2`, in single precision."""
@inline function tubeness(rr::Float32, rc::Float32, cc::Float32, s2::Float32)
	largest = (rr + cc) / 2.0f0 + sqrt(rc * rc + ((rr - cc) / 2.0f0) * ((rr - cc) / 2.0f0))
	s2 * max(largest, 0.0f0)
end

"""
The image features on which Kraken cuts the outlines of the lines, `gaussian_filter(sobel(scaled), 0.5)`: the Sobel
magnitude of the grey page `scaled` (width, height) as scikit-image computes it, the page from 0 to 1, each direction a
3 by 3 correlation of SciPy (mode "reflect") and the magnitude the root of half the sum of their squares, then SciPy's
Gaussian of standard deviation 0.5 (mode "reflect"), all in double precision. The result is a grid (rows, columns).
"""
function image_features(scaled::Matrix{UInt8})
	image = permutedims(Float64.(scaled) .* (1.0 / 255))
	nrows, ncols = size(image)
	at(r, c) = image[clamp_reflect(r, nrows), clamp_reflect(c, ncols)]
	sobel = Matrix{Float64}(undef, nrows, ncols)
	Threads.@threads for c in 1:ncols
		@inbounds for r in 1:nrows
			# the Sobel kernels, a quarter of the difference across, smoothed along
			a = ((at(r + 1, c - 1) - at(r - 1, c - 1)) + 2 * (at(r + 1, c) - at(r - 1, c)) + (at(r + 1, c + 1) - at(r - 1, c + 1))) / 4
			b = ((at(r - 1, c + 1) - at(r - 1, c - 1)) + 2 * (at(r, c + 1) - at(r, c - 1)) + (at(r + 1, c + 1) - at(r + 1, c - 1))) / 4
			sobel[r, c] = sqrt(a * a + b * b) / sqrt(2.0)
		end
	end
	sd = 0.5
	radius = unsafe_trunc(Int, 4.0 * sd + 0.5)
	kernel = reverse(gaussian_kernel(sd, 0, radius))
	y = correlate1d(sobel, kernel, 1; mode = :reflect)
	correlate1d(y, kernel, 2; mode = :reflect)
end

"""The index `i` of a line of `n` values extended by its mirror image (SciPy's "reflect"), for one step past an end."""
clamp_reflect(i::Int, n::Int) = i < 1 ? 1 - i : i > n ? 2n + 1 - i : i
