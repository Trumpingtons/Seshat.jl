# Ported in part from SciPy 1.16, Copyright SciPy Developers, BSD 3-Clause License: see NOTICE.md.
# Ported in part from scikit-image 0.26, Copyright the scikit-image team, BSD License: see NOTICE.md.
# The image filters of SciPy 1.16 and scikit-image 0.26 that Kraken 7.2's segmenter uses, computed as their C code
# computes them (scipy/ndimage/src/ni_filters.c), so that a map comes out with the same values. A map is a matrix
# (width, height), pixel (x, y) at [x + 1, y + 1]: NumPy's axis 0 (rows) is its second dimension, and axis 1 its first.

"""
NumPy's sum of `v` (`np.add.reduce` on a contiguous array of doubles): pairwise, with eight partial sums in blocks of
up to 128 values, as `pairwise_sum` in numpy/_core/src/umath/loops_utils.h.
"""
function numpy_sum(v::AbstractVector{Float64})
	n = length(v)
	n < 8 && return foldl(+, v; init = -0.0)
	if n <= 128
		# the eight partial sums, kept in the processor's registers
		r = Base.Cartesian.@ntuple 8 k -> v[k]
		for i in 9:8:n - (n % 8)
			r = Base.Cartesian.@ntuple 8 k -> r[k] + v[i + k - 1]
		end
		total = ((r[1] + r[2]) + (r[3] + r[4])) + ((r[5] + r[6]) + (r[7] + r[8]))
		for i in n - (n % 8) + 1:n
			total += v[i]
		end
		return total
	end
	half = n ÷ 2
	half -= half % 8
	# the type asserted, as inference stops at the recursion and would leave the sum to be decided at run time
	numpy_sum(view(v, 1:half))::Float64 + numpy_sum(view(v, half + 1:n))::Float64
end

"""The C library's `exp`, which NumPy calls, and which Julia's own `exp` does not always match in the last bit."""
libm_exp(x::Float64) = ccall(:exp, Float64, (Float64,), x)

"""The C library's `sin`, `cos` and `atan2`, which NumPy's scalars call; Julia's own differ from them in the last bit."""
libm_sin(x::Float64) = ccall(:sin, Float64, (Float64,), x)
libm_cos(x::Float64) = ccall(:cos, Float64, (Float64,), x)
libm_atan2(y::Float64, x::Float64) = ccall(:atan2, Float64, (Float64, Float64), y, x)

"""
SciPy's `_gaussian_kernel1d`: the Gaussian of standard deviation `sigma` (order 0) or its first derivative (order 1),
sampled from -`radius` to `radius`.
"""
function gaussian_kernel(sigma::Float64, order::Int, radius::Int)
	order in (0, 1) || error("Gaussian kernels of order $(order) are not computed.")
	sigma2 = sigma * sigma
	x = -radius:radius
	phi = [libm_exp(-0.5 / sigma2 * Float64(k^2)) for k in x]
	phi ./= numpy_sum(phi)
	order == 0 && return phi
	# q(x) = -x / sigma^2, as the matrix operator of SciPy computes it
	q = -1 / sigma2
	[(0.0 + Float64(k) * q) * p for (k, p) in zip(x, phi)]
end

"""
SciPy's `correlate1d` of `input` with `weights` along dimension `dim`, in double precision and stored as `T`, the line
extended by `cval` (`mode` :constant) or by its mirror image (:reflect, d c b a | a b c d | d c b a), its sums as
NI_Correlate1D makes them: in pairs from the outside in for a symmetric or antisymmetric kernel, each step a fused
multiply-add as clang compiles it for arm64.
"""
function correlate1d(input::Matrix{<:AbstractFloat}, weights::Vector{Float64}, dim::Int; mode::Symbol = :constant,
		cval::Float64 = 0.0, T::Type{<:AbstractFloat} = eltype(input))
	correlate1d!(Matrix{T}(undef, size(input)), input, weights, dim; mode, cval)
end

"""
[`correlate1d`](@ref) written into `out`, of the size of `input`, its values stored as the element type of `out`.
Each line is copied, extended, into a buffer of doubles, and each output computed from it with the steps of
NI_Correlate1D in their order; the outputs of a line are computed together, step by step, which the processor does
several at a time, each with the same steps as alone.
"""
function correlate1d!(out::Matrix{<:AbstractFloat}, input::Matrix{<:AbstractFloat}, weights::Vector{Float64}, dim::Int;
		mode::Symbol = :constant, cval::Float64 = 0.0)
	mode in (:constant, :reflect) || error("The mode is :constant or :reflect.")
	dim in (1, 2) || error("The dimension is 1 or 2.")
	size(out) == size(input) || error("The output is not of the size of the input.")
	size1 = length(weights) ÷ 2
	size2 = length(weights) - size1 - 1
	mode == :reflect && size(input, dim) < max(size1, size2) && error("The line is shorter than the kernel's half.")
	# each symmetry written out, so that the loops compiled for it are chosen when this is compiled, not at run time
	symmetry = kernel_symmetry(weights)
	if symmetry == 1
		correlate_lines!(out, input, weights, Val(1), dim, mode == :reflect, cval)
	elseif symmetry == -1
		correlate_lines!(out, input, weights, Val(-1), dim, mode == :reflect, cval)
	else
		correlate_lines!(out, input, weights, Val(0), dim, mode == :reflect, cval)
	end
	out
end

"""The lines of `input` along dimension `dim` correlated with `weights`, of the symmetry `symmetry`, into `out`."""
function correlate_lines!(out::Matrix{<:AbstractFloat}, input::Matrix{<:AbstractFloat}, weights::Vector{Float64},
		symmetry::Val, dim::Int, reflect::Bool, cval::Float64)
	if dim == 1
		correlate_columns!(out, input, weights, symmetry, reflect, cval)
	else
		correlate_rows!(out, input, weights, symmetry, reflect, cval)
	end
	nothing
end

"""
1 when the kernel `weights` is symmetric, -1 when antisymmetric, 0 otherwise or when its length is even, as
NI_Correlate1D decides it.
"""
function kernel_symmetry(weights::Vector{Float64})
	n = length(weights)
	iseven(n) && return 0
	half = n ÷ 2
	all(abs(weights[half + 1 + i] - weights[half + 1 - i]) <= eps(Float64) for i in 1:half) && return 1
	all(abs(weights[half + 1 + i] + weights[half + 1 - i]) <= eps(Float64) for i in 1:half) && return -1
	0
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

"""
The `length(sums)` outputs of one line, extended in `buffer`, correlated with `weights`, written into `sums`. Each output
takes the steps of NI_Correlate1D in their order (`symmetry` 1, -1 or 0). Eight outputs at a time are computed
together, their sums kept in the processor's registers from the first step to the last; the outputs left over, one
at a time.
"""
function correlate_line!(sums::AbstractVector{Float64}, buffer::AbstractVector{Float64}, weights::Vector{Float64},
		symmetry::Val)
	n = length(sums)
	full = n - n % 8
	@inbounds for l in 1:8:full
		eight = correlate_eight(buffer, weights, l, symmetry)
		for k in 1:8
			sums[l + k - 1] = eight[k]
		end
	end
	@inbounds for l in full + 1:n
		sums[l] = correlate_one(buffer, weights, l, symmetry)
	end
	sums
end

"""The outputs `l` to `l + 7` of [`correlate_line!`](@ref), each with the steps of NI_Correlate1D in their order."""
@inline function correlate_eight(buffer::AbstractVector{Float64}, weights::Vector{Float64}, l::Int,
		::Val{symmetry}) where {symmetry}
	size1 = length(weights) ÷ 2
	size2 = length(weights) - size1 - 1
	@inbounds if symmetry != 0
		c = size1 + l
		w = weights[size1 + 1]
		sums = Base.Cartesian.@ntuple 8 k -> buffer[c + k - 1] * w
		for j in -size1:-1
			w = weights[size1 + 1 + j]
			sums = if symmetry > 0
				Base.Cartesian.@ntuple 8 k -> fma(buffer[c + k - 1 + j] + buffer[c + k - 1 - j], w, sums[k])
			else
				Base.Cartesian.@ntuple 8 k -> fma(buffer[c + k - 1 + j] - buffer[c + k - 1 - j], w, sums[k])
			end
		end
	else
		c = size1 + l
		w = weights[size1 + 1 + size2]
		sums = Base.Cartesian.@ntuple 8 k -> buffer[c + k - 1 + size2] * w
		for j in -size1:size2 - 1
			w = weights[size1 + 1 + j]
			sums = Base.Cartesian.@ntuple 8 k -> fma(buffer[c + k - 1 + j], w, sums[k])
		end
	end
	sums
end

"""The output `l` of [`correlate_line!`](@ref), with the steps of NI_Correlate1D in their order."""
@inline function correlate_one(buffer::AbstractVector{Float64}, weights::Vector{Float64}, l::Int,
		::Val{symmetry}) where {symmetry}
	size1 = length(weights) ÷ 2
	size2 = length(weights) - size1 - 1
	c = size1 + l
	@inbounds if symmetry != 0
		s = buffer[c] * weights[size1 + 1]
		for j in -size1:-1
			pair = symmetry > 0 ? buffer[c + j] + buffer[c - j] : buffer[c + j] - buffer[c - j]
			s = fma(pair, weights[size1 + 1 + j], s)
		end
	else
		s = buffer[c + size2] * weights[size1 + 1 + size2]
		for j in -size1:size2 - 1
			s = fma(buffer[c + j], weights[size1 + 1 + j], s)
		end
	end
	s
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
		symmetry::Val, reflect::Bool, cval::Float64)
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
			correlate_line!(sums, buffer, weights, symmetry)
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
		symmetry::Val, reflect::Bool, cval::Float64)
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
				correlate_line!(view(sums, :, r), view(buffers, :, r), weights, symmetry)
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
			# the kernels of ndimage.convolve, flipped, their non-zero weights in row order
			a = 0.0
			a = fma(-0.25, at(r - 1, c - 1), a)
			a = fma(-0.5, at(r - 1, c), a)
			a = fma(-0.25, at(r - 1, c + 1), a)
			a = fma(0.25, at(r + 1, c - 1), a)
			a = fma(0.5, at(r + 1, c), a)
			a = fma(0.25, at(r + 1, c + 1), a)
			b = 0.0
			b = fma(-0.25, at(r - 1, c - 1), b)
			b = fma(0.25, at(r - 1, c + 1), b)
			b = fma(-0.5, at(r, c - 1), b)
			b = fma(0.5, at(r, c + 1), b)
			b = fma(-0.25, at(r + 1, c - 1), b)
			b = fma(0.25, at(r + 1, c + 1), b)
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
