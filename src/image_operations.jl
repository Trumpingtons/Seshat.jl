# Convolutions, pooling and normalisations of images (width, height, channels, batch), forward and backward, on any
# array: on the CPU's by NNlib and Seshat's own code, as before; on a device's by products and broadcasts alone, which
# every backend runs and Reactant can trace. Each place of a kernel (or of a pooling's window) is a strided view of
# the padded image, so that a convolution is one product a place, its backward pass the transposed products, and no
# value is written by two threads at once: no im2col matrix, no scatter and no atomic adds.

"""The padding `pad` as NNlib's four numbers (left, right, top, bottom), from one, two or four."""
four_pads(pad::Integer) = (pad, pad, pad, pad)
four_pads(pad::NTuple{2, Integer}) = (pad[1], pad[1], pad[2], pad[2])
four_pads(pad::NTuple{4, Integer}) = pad

"""The places along an axis of the image of a kernel's place `i` for `n` outputs at stride `s`."""
kernel_places(i::Int, s::Int, n::Int) = i:s:i + s * (n - 1)

"""
	image3(x)

`x` (width, height, channels, batch) seen as (width × height, channels, batch), the same array, for broadcasts on a
device: Metal.jl's broadcasts over four dimensions or more run about 6 times as slowly as over three, the same
values computed ([`channels3`](@ref) for the vector of each channel).
"""
image3(x::AbstractArray{<:Any, 4}) = reshape(x, size(x, 1) * size(x, 2), size(x, 3), size(x, 4))

"""`v`, a value for each channel, seen as (1, channels, 1), to be broadcast with an [`image3`](@ref)."""
channels3(v::AbstractVector) = reshape(v, 1, :, 1)

"""`x` (width, height, channels, batch) padded with zeros by `pad` (left, right, top, bottom), as (width, height, batch, channels)."""
function padded_batch_last(x::AbstractArray{T, 4}, pad::NTuple{4, Int}) where {T}
	width, height, channels, batch = size(x)
	left, right, top, bottom = pad
	padded = fill!(similar(x, width + left + right, height + top + bottom, batch, channels), zero(T))
	view(padded, left + 1:left + width, top + 1:top + height, :, :) .= permutedims(x, (1, 2, 4, 3))
	padded
end

"""
	convolution(x, weight; stride = (1, 1), pad = 0, groups = 1) -> y

PyTorch's convolution of `x` (width, height, channels, batch) by `weight` (kernel width, kernel height, input channels
of a group, output channels), without bias: NNlib's `conv` with `flipped = true`, `stride` (width, height) and `pad`
NNlib's (one, two or four numbers, left, right, top, bottom). On the CPU's arrays NNlib computes it; on a device's,
NNlib too when the device's package gives it a convolution of its own ([`native_convolution`](@ref): Metal.jl's by
MPSGraph, CUDA.jl's by cuDNN, AMDGPU.jl's by MIOpen), 10 to 60 times as fast on Metal as [`shifted_convolution`](@ref),
which computes it on the others and wherever the device's `vendor_convolution` is off ([`device_tuning`](@ref)).
"""
function convolution(x::AbstractArray{T, 4}, weight::AbstractArray{T, 4}; stride::NTuple{2, Int} = (1, 1), pad = 0,
		groups::Int = 1) where {T}
	(host_array(x) || device_tuning(x).vendor_convolution && native_convolution(x, weight)) &&
		return NNlib.conv(x, weight; stride, pad, groups, flipped = true)
	shifted_convolution(x, weight; stride, pad, groups)
end

const NATIVE_CONVOLUTIONS = Dict{Tuple{DataType, DataType}, Bool}()
const NATIVE_CONVOLUTIONS_LOCK = ReentrantLock()

"""
	native_convolution(x, weight) -> Bool

Whether NNlib convolves arrays of the types of `x` and `weight` by a method of the device's own package (an extension
of NNlib's `conv!` defined outside NNlib, as Metal.jl's, CUDA.jl's with cuDNN and AMDGPU.jl's), rather than by NNlib's
generic code, which reads the arrays value by value; found once for each pair of types.
"""
function native_convolution(x::AbstractArray, weight::AbstractArray)
	key = (typeof(x), typeof(weight))
	lock(NATIVE_CONVOLUTIONS_LOCK) do
		get!(NATIVE_CONVOLUTIONS, key) do
			# the method is chosen by the arrays' types alone: a convolution of one place by one stands for any
			cdims = NNlib.DenseConvDims((1, 1, 1, 1), (1, 1, 1, 1); flipkernel = true)
			method = which(NNlib.conv!, (typeof(x), typeof(x), typeof(weight), typeof(cdims)))
			parentmodule(method) !== NNlib
		end
	end
end

const NATIVE_BATCHED = Dict{DataType, Bool}()

"""
	batched_product(a, b; transpose_a = false) -> c
	batched_product!(c, a, b; transpose_a = false) -> c

The product of each matrix of `a` (rows, inner, batch; with `transpose_a`, inner, rows, batch, each transposed) by the
same matrix of `b` (inner, columns, batch), on a device's arrays: by NNlib's `batched_mul` where the device's package
gives NNlib a batched product of its own ([`native_batched`](@ref): CUDA.jl's by CUBLAS, AMDGPU.jl's by rocBLAS,
Metal.jl's by MPSGraph), one call for the whole batch; else, on JLArrays', OpenCL.jl's and oneAPI.jl's arrays, for
which NNlib has none, one product of matrices for each.
"""
batched_product(a::AbstractArray{T, 3}, b::AbstractArray{T, 3}; transpose_a::Bool = false) where {T} =
	batched_product!(similar(b, transpose_a ? size(a, 2) : size(a, 1), size(b, 2), size(b, 3)), a, b; transpose_a)

function batched_product!(c::AbstractArray{T, 3}, a::AbstractArray{T, 3}, b::AbstractArray{T, 3}; transpose_a::Bool = false) where {T}
	native_batched(c) && return NNlib.batched_mul!(c, transpose_a ? NNlib.batched_transpose(a) : a, b)
	for k in axes(c, 3)
		ak = view(a, :, :, k)
		LinearAlgebra.mul!(view(c, :, :, k), transpose_a ? transpose(ak) : ak, view(b, :, :, k))
	end
	c
end

"""
	native_batched(c) -> Bool

Whether NNlib's batched products into arrays of the type of `c` are computed by a method of the device's own package
(NNlib's `_batched_gemm!` for that type of array, as CUDA.jl's, AMDGPU.jl's and Metal.jl's), rather than by NNlib's
generic code, which reads the arrays value by value; found once for each type.
"""
function native_batched(c::AbstractArray)
	lock(NATIVE_CONVOLUTIONS_LOCK) do
		get!(NATIVE_BATCHED, typeof(c)) do
			A, T = typeof(c), eltype(c)
			isdefined(NNlib, :_batched_gemm!) && hasmethod(NNlib._batched_gemm!, Tuple{Type{A}, Char, Char, T, A, A, T, A})
		end
	end
end

"""
	shifted_convolution(x, weight; stride = (1, 1), pad = 0, groups = 1) -> y

[`convolution`](@ref) by products and broadcasts: for each place of the kernel, the image's values it meets at every
output (a strided view of the padded image) times the kernel's weights at that place, one product for all the
outputs, images and channels of a group, added to the output; a depthwise convolution (a group for each channel, one
output each) by a broadcast in place of the product.
"""
function shifted_convolution(x::AbstractArray{T, 4}, weight::AbstractArray{T, 4}; stride::NTuple{2, Int} = (1, 1),
		pad = 0, groups::Int = 1) where {T}
	width, height, channels, batch = size(x)
	kw, kh, per, outputs = size(weight)
	channels == per * groups || throw(DimensionMismatch("$(channels) channels for $(groups) groups of $(per)."))
	pads = four_pads(pad)
	sw, sh = stride
	ow, oh = (width + pads[1] + pads[2] - kw) ÷ sw + 1, (height + pads[3] + pads[4] - kh) ÷ sh + 1
	padded = padded_batch_last(x, pads)
	taps = permutedims(weight, (3, 4, 1, 2))
	depthwise = per == 1 && outputs == channels
	each = outputs ÷ groups
	out = fill!(similar(x, ow * oh * batch, outputs), zero(T))
	values = similar(x, ow, oh, batch, channels)
	for j in 1:kh, i in 1:kw
		values .= view(padded, kernel_places(i, sw, ow), kernel_places(j, sh, oh), :, :)
		patch = reshape(values, :, channels)
		tap = taps[:, :, i, j]
		if depthwise
			out .+= patch .* tap
		elseif groups == 1
			LinearAlgebra.mul!(out, patch, tap, true, true)
		else
			for g in 1:groups
				view(out, :, (g - 1) * each + 1:g * each) .+= patch[:, (g - 1) * per + 1:g * per] * tap[:, (g - 1) * each + 1:g * each]
			end
		end
	end
	permutedims(reshape(out, ow, oh, batch, outputs), (1, 2, 4, 3))
end

"""
	convolution_backward(dy, x, weight; stride = (1, 1), pad = 0, groups = 1, data = true) -> (dx, dweight)

The gradients of [`convolution`](@ref) with respect to its input `x` (`nothing` without `data`) and to its `weight`,
from `dy`, the gradient with respect to its output: NNlib's `∇conv_data` and `∇conv_filter` on the CPU's arrays; on a
device's, for each place of the kernel, the transposed products of its forward pass, the input's gradient added to
the strided view of the padded image that place met.
"""
function convolution_backward(dy::AbstractArray{T, 4}, x::AbstractArray{T, 4}, weight::AbstractArray{T, 4};
		stride::NTuple{2, Int} = (1, 1), pad = 0, groups::Int = 1, data::Bool = true) where {T}
	if host_array(x)
		dims = NNlib.DenseConvDims(x, weight; stride, padding = pad, groups, flipkernel = true)
		return data ? NNlib.∇conv_data(dy, weight, dims) : nothing, NNlib.∇conv_filter(x, dy, dims)
	end
	width, height, channels, batch = size(x)
	kw, kh, per, outputs = size(weight)
	pads = four_pads(pad)
	sw, sh = stride
	ow, oh = size(dy, 1), size(dy, 2)
	padded = padded_batch_last(x, pads)
	dpadded = data ? fill!(similar(padded), zero(T)) : nothing
	taps = permutedims(weight, (3, 4, 1, 2))
	dtaps = similar(taps)
	depthwise = per == 1 && outputs == channels
	each = outputs ÷ groups
	d = reshape(permutedims(dy, (1, 2, 4, 3)), :, outputs)
	values = similar(x, ow, oh, batch, channels)
	dpatch = data ? similar(x, ow * oh * batch, channels) : nothing
	for j in 1:kh, i in 1:kw
		places = (kernel_places(i, sw, ow), kernel_places(j, sh, oh))
		values .= view(padded, places..., :, :)
		patch = reshape(values, :, channels)
		tap = taps[:, :, i, j]
		if depthwise
			view(dtaps, 1, :, i, j) .= vec(sum(patch .* d; dims = 1))
			data && (dpatch .= d .* tap)
		elseif groups == 1
			view(dtaps, :, :, i, j) .= transpose(patch) * d
			data && LinearAlgebra.mul!(dpatch, d, transpose(tap))
		else
			for g in 1:groups
				ins, outs = (g - 1) * per + 1:g * per, (g - 1) * each + 1:g * each
				view(dtaps, :, outs, i, j) .= transpose(patch[:, ins]) * d[:, outs]
				data && (view(dpatch, :, ins) .= d[:, outs] * transpose(tap[:, outs]))
			end
		end
		data && (view(dpadded, places..., :, :) .+= reshape(dpatch, ow, oh, batch, channels))
	end
	dx = data ? permutedims(dpadded[pads[1] + 1:pads[1] + width, pads[3] + 1:pads[3] + height, :, :], (1, 2, 4, 3)) : nothing
	dx, permutedims(dtaps, (3, 4, 1, 2))
end

"""The size of a pooling's output, NNlib's, for `x` and the window `window` at `stride`, without padding."""
pooled_size(x::AbstractArray, window::NTuple{2, Int}, stride::NTuple{2, Int}) =
	((size(x, 1) - window[1]) ÷ stride[1] + 1, (size(x, 2) - window[2]) ÷ stride[2] + 1)

"""
	max_pool(x, window; stride = window) -> y

NNlib's `maxpool` of `x` (width, height, channels, batch), without padding: NNlib on the CPU's arrays; on a device's,
the greatest of the strided views of each place of the window.
"""
function max_pool(x::AbstractArray{T, 4}, window::NTuple{2, Int}; stride::NTuple{2, Int} = window) where {T}
	host_array(x) && return NNlib.maxpool(x, window; stride, pad = 0)
	ow, oh = pooled_size(x, window, stride)
	# the channels and images as one dimension, for broadcasts of three ([`image3`](@ref))
	x3 = reshape(x, size(x, 1), size(x, 2), :)
	y = fill!(similar(x, ow, oh, size(x, 3) * size(x, 4)), typemin(T))
	for j in 1:window[2], i in 1:window[1]
		y .= max.(y, view(x3, kernel_places(i, stride[1], ow), kernel_places(j, stride[2], oh), :))
	end
	reshape(y, ow, oh, size(x, 3), size(x, 4))
end

"""
	max_pool_backward(dy, y, x, window; stride = window) -> dx

The gradient of [`max_pool`](@ref) with respect to `x`, from `dy` and the pooling's output `y`: each window's gradient
to its first greatest value, its places in NNlib's order (along the width first), as NNlib's `∇maxpool` gives it.
"""
function max_pool_backward(dy::AbstractArray{T, 4}, y::AbstractArray{T, 4}, x::AbstractArray{T, 4},
		window::NTuple{2, Int}; stride::NTuple{2, Int} = window) where {T}
	host_array(x) && return NNlib.∇maxpool(dy, y, x, NNlib.PoolDims(x, window; stride, padding = 0))
	ow, oh = size(y, 1), size(y, 2)
	dx = fill!(similar(x), zero(T))
	chosen = fill!(similar(y, Bool), false)
	for j in 1:window[2], i in 1:window[1]
		places = (kernel_places(i, stride[1], ow), kernel_places(j, stride[2], oh))
		hit = (view(x, places..., :, :) .== y) .& .!chosen
		view(dx, places..., :, :) .+= ifelse.(hit, dy, zero(T))
		chosen .|= hit
	end
	dx
end

"""
	mean_pool(x, window; stride = window) -> y

NNlib's `meanpool` of `x` (width, height, channels, batch), without padding: NNlib on the CPU's arrays; on a device's,
the sum of the strided views of each place of the window over their number.
"""
function mean_pool(x::AbstractArray{T, 4}, window::NTuple{2, Int}; stride::NTuple{2, Int} = window) where {T}
	host_array(x) && return NNlib.meanpool(x, window; stride, pad = 0)
	ow, oh = pooled_size(x, window, stride)
	x3 = reshape(x, size(x, 1), size(x, 2), :)
	y = fill!(similar(x, ow, oh, size(x, 3) * size(x, 4)), zero(T))
	for j in 1:window[2], i in 1:window[1]
		y .+= view(x3, kernel_places(i, stride[1], ow), kernel_places(j, stride[2], oh), :)
	end
	y .*= inv(T(prod(window)))
	reshape(y, ow, oh, size(x, 3), size(x, 4))
end

"""
	batch_norm(x, mean, variance, weight, bias, eps) -> y

PyTorch's batch normalisation of `x` (width, height, channels, batch) in inference, as [`BatchNorm`](@ref) computes it:
each channel times `weight / sqrt(variance + eps)`, plus `bias - mean` times that, the vectors of the array's kind.
"""
function batch_norm(x::AbstractArray{T, 4}, mean::AbstractVector, variance::AbstractVector, weight::AbstractVector,
		bias::AbstractVector, eps::Real) where {T}
	scale = weight ./ sqrt.(variance .+ T(eps))
	shift = bias .- mean .* scale
	reshape(image3(x) .* channels3(scale) .+ channels3(shift), size(x))
end

"""
	group_norm(x, groups, weight, bias; eps = 1e-5) -> (y, means, rstds)

A group normalisation of `x` (width, height, channels, batch) on a device's arrays, by reductions over each group of
each image: its values less their mean, times the reciprocal of their standard deviation (`rstd`, with PyTorch's
epsilon), scaled and shifted by each channel's `weight` and `bias`, of the array's kind; with the means and `rstd`s
(groups × images), which [`group_norm_backward`](@ref) needs. The CPU's is [`normalise`](@ref), PyTorch's own order of
sums.
"""
function group_norm(x::AbstractArray{T, 4}, groups::Int, weight::AbstractVector, bias::AbstractVector; eps::Real = 1e-5) where {T}
	width, height, channels, batch = size(x)
	per = channels ÷ groups
	n = T(width * height * per)
	values = reshape(x, width, height, per, groups, batch)
	means = reshape(staged_sum(values) ./ n, 1, groups, batch)
	# the broadcasts over the image of three dimensions ([`image3`](@ref)): each group's values as one
	deviations = abs2.(reshape(x, :, groups, batch) .- means)
	rstds = inv.(sqrt.(reshape(staged_sum(reshape(deviations, width, height, per, groups, batch)), 1, groups, batch) ./ n .+ T(eps)))
	# each channel's scale and shift, as normalise computes them on the CPU: y = scale x + shift
	scale = reshape(weight, per, groups, 1) .* rstds
	shift = reshape(bias, per, groups, 1) .- scale .* means
	y = image3(x) .* reshape(scale, 1, channels, batch) .+ reshape(shift, 1, channels, batch)
	reshape(y, size(x)), reshape(means, groups, batch), reshape(rstds, groups, batch)
end

"""
	staged_sum(v)

The sums of `v` over its first three dimensions (a group's width, height and channels), one dimension at a time: each
a sum of at most a few thousand values, whose rounding stays that of the CPU's pairwise sums. Summed in one reduction,
the millions of values of a group of a page lose about three significant digits in single precision on Metal
(a relative error of 2e-3 in the variance of BLLA's groups, against 3e-7 summed by dimension).
"""
staged_sum(v) = sum(sum(sum(v; dims = 1); dims = 2); dims = 3)

"""
	group_norm_backward(dy, x, means, rstds, groups, weight) -> (dx, dweight, dbias)

The gradients of [`group_norm`](@ref) with respect to `x`, its `weight` and its `bias`, from `dy`, as PyTorch's
backward pass of group normalisation computes them: for each channel, the sums of dy x and dy over the image give the
gradients of its weight and bias; for each group, those sums weighted by the channels' weights give the two terms the
mean and the variance add to the gradient of every value of the group. By reductions and broadcasts, in `x`'s type.
"""
function group_norm_backward(dy::AbstractArray{T, 4}, x::AbstractArray{T, 4}, means::AbstractMatrix, rstds::AbstractMatrix,
		groups::Int, weight::AbstractVector) where {T}
	width, height, channels, batch = size(x)
	per = channels ÷ groups
	n = T(width * height * per)
	x5, dy5 = reshape(x, width, height, per, groups, batch), reshape(dy, width, height, per, groups, batch)
	m, r = reshape(means, 1, 1, 1, groups, batch), reshape(rstds, 1, 1, 1, groups, batch)
	w = reshape(weight, 1, 1, per, groups, 1)
	# by one dimension at a time, as staged_sum sums
	sx, sd = sum(sum(dy5 .* x5; dims = 1); dims = 2), sum(sum(dy5; dims = 1); dims = 2)
	dweight = vec(sum((sx .- sd .* m) .* r; dims = 5))
	dbias = vec(sum(sd; dims = 5))
	ds, db = sum(sx .* w; dims = 3), sum(sd .* w; dims = 3)
	c2 = (db .* m .- ds) .* r .^ 3 ./ n
	c3 = .-c2 .* m .- db .* r ./ n
	reshape(r .* w .* dy5 .+ c2 .* x5 .+ c3, width, height, channels, batch), dweight, dbias
end
