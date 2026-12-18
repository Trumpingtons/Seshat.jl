# Ported in part from PyTorch 2.14, Copyright Facebook, Inc. and the PyTorch contributors, BSD 3-Clause License: see NOTICE.md.
# The backward pass of a recognition network in training, written by hand for every layer, with no automatic
# differentiation (`backend = NoAutoDiff()`): each layer's forward pass keeps what its backward pass needs, and the
# backward pass, from the gradient of the loss with respect to the logits, adds the gradients of the layer's weights to
# its gradient and returns the gradient with respect to its input. The LSTMs' is lstm_backward!, in gradient.jl.

"""
`layer`, the `k`-th of the network, on `x` in training, as [`training_layer`](@ref) computes it: its output, the length
of the line after it (`len` before it), and what its backward pass needs.
"""
# a convolution of stride 1 whose output is the size of its input by Seshat's convolution a block of places at a time,
# as in recognition, others by NNlib's, with the bias and the activation in place
function layer_forward(layer::Convolution, x::Array{Float32, 4}, len::Int, seed, k::Int)
	dims = NNlib.DenseConvDims(x, layer.weight; stride = layer.stride, padding = layer.pad, flipkernel = true)
	if same_size(layer)
		y = blocked_convolution(layer, x)
	else
		y = NNlib.conv(x, layer.weight, dims)
		y .+= reshape(layer.bias, 1, 1, :, 1)
		activate!(y, layer.activation)
	end
	y, sequence_length(layer, x, y, len), (x, y, dims)
end

"""
`y` through the activation `name`, in place, as [`activate`](@ref) computes it; or, those of Transformers, `:gelu_tanh`,
GELU of the tanh approximation (SigLIP's `gelu_pytorch_tanh`, [`gelu_tanh!`](@ref)), `:gelu`, GELU of erf
(transformers' `GELUActivation`, [`trocr_gelu!`](@ref)), and `:quick_gelu`, `x σ(1.702 x)` (CLIP's).
"""
function activate!(y::AbstractArray, name::Symbol)
	if name === :gelu_tanh
		gelu_tanh!(y)
	elseif name === :gelu
		trocr_gelu!(y)
	elseif name === :quick_gelu
		elementwise!(quick_gelu, y, y)
	elseif name === :relu
		y .= NNlib.relu.(y)
	elseif haskey(LEAKY_SLOPES, name)
		y .= NNlib.leakyrelu.(y, LEAKY_SLOPES[name])
	elseif name === :tanh
		y .= tanh.(y)
	elseif !(name in (:linear, :sigmoid))
		error("The activation $(name) is not one Seshat computes.")
	end
	y
end

# the dropout's mask is not kept: the backward pass computes it again from the seed
function layer_forward(layer::Dropout, x::Array{Float32, 4}, len::Int, seed, k::Int)
	seed === nothing && return x, len, nothing
	dropout!(similar(x), layer, x, seed, k), len, (seed, k)
end

"""
`x` times the mask of the dropout `layer`, the `k`-th of the network, with `seed`, into `y` (which can be `x`), value by
value as `x .* dropout_mask(layer, x, seed, k)`, without the mask; on a device, by a broadcast of the draws.
"""
function dropout!(y::AbstractArray{Float32, 4}, layer::Dropout, x::AbstractArray{Float32, 4}, seed::UInt64, k::Int)
	p = Float32(layer.p)
	keep = 1f0 / Float32(1 - layer.p)
	if !(host_array(x) && host_array(y))
		w, h, c, b = size(x)
		# by channel, the draws of each channel of each image (1 × 1 × channels × images), or by value
		draws = layer.dim == 2 ? reshape(1:c * b, 1, 1, c, b) : places(x)
		y .= x .* ifelse.(uniform.(seed, k, draws) .< p, 0f0, keep)
		return y
	end
	if layer.dim == 2
		w, h, c, b = size(x)
		X, Y = reshape(x, w * h, c * b), reshape(y, w * h, c * b)
		for j in 1:c * b
			m = uniform(seed, k, j) < p ? 0f0 : keep
			@views Y[:, j] .= X[:, j] .* m
		end
	else
		@inbounds for j in eachindex(x, y)
			y[j] = x[j] * (uniform(seed, k, j) < p ? 0f0 : keep)
		end
	end
	y
end

"""
Whether the dropout after `layer` can write its output over `layer`'s: the backward pass of `layer` reads no more of
its output than its sign, which the dropout keeps, as for a convolution with ReLU or leaky ReLU, or none at all.
"""
sign_kept(layer::Convolution) = layer.activation !== :tanh
sign_kept(layer) = false

"""The dropout `layer`, the `k`-th of the network, on `x` in training, written over `x` ([`sign_kept`](@ref))."""
function dropout_in_place!(layer::Dropout, x::Array{Float32, 4}, len::Int, seed, k::Int)
	seed === nothing && return x, len, nothing
	dropout!(x, layer, x, seed, k), len, (seed, k)
end

function layer_forward(layer::MaxPool, x::Array{Float32, 4}, len::Int, seed, k::Int)
	dims = NNlib.PoolDims(x, layer.window; stride = layer.stride, padding = 0)
	y = NNlib.maxpool(x, dims)
	y, sequence_length(layer, x, y, len), (x, y, dims)
end

function layer_forward(layer::GroupNorm, x::Array{Float32, 4}, len::Int, seed, k::Int)
	# over the line's own columns, as Kraken's GroupNorm in training; a channels-last tensor's moments with one of
	# PyTorch's threads, as in recognition
	y, means, rstds = line_normalise(layer, x, len, 1)
	y, len, (x, means, rstds, clamp(len, 1, size(x, 1)))
end

function layer_forward(layer::Reshape, x::Array{Float32, 4}, len::Int, seed, k::Int)
	y = layer(x)
	y, sequence_length(layer, x, y, len), size(x)
end

function layer_forward(layer::BidirectionalLSTM, x::Array{Float32, 4}, len::Int, seed, k::Int)
	if layer.vertical
		y, saved = lstm_forward(layer, permutedims(x, (2, 1, 3, 4)))
		return permutedims(y, (2, 1, 3, 4)), len, (saved, size(x))
	end
	# a page (segmentation) is read whole; a line, of height 1, up to its own length
	size(x, 2) == 1 || len >= size(x, 1) ||
		throw(ArgumentError("An LSTM along the width needs a height of 1 in training, or the whole width, not $(size(x, 2))."))
	# the line up to its own length, as in training_layer
	y, saved = lstm_forward(layer, len < size(x, 1) ? x[1:len, :, :, :] : x)
	y, len, (saved, size(x))
end

function layer_forward(layer::Linear, x::Array{Float32, 4}, len::Int, seed, k::Int)
	layer(x), len, x
end

layer_forward(layer, x, len, seed, k) =
	throw(ArgumentError("Seshat has no backward pass of $(typeof(layer)) in training."))

"""
What the forward pass of `layer` can compute once for all the lines of a batch, its weights being the same for each
(`nothing`, by default), given to [`layer_forward`](@ref) as its last argument.
"""
prepare_layer(layer) = nothing

layer_forward(layer, x, len, seed, k, ::Nothing) = layer_forward(layer, x, len, seed, k)

# a layer that does not use the arrays of a TrainingWorkspace allocates its own
layer_forward(layer, x, len, seed, k, prepared, workspace) = layer_forward(layer, x, len, seed, k, prepared)
layer_backward!(grad, layer, saved, dy, first_layer::Bool, workspace) = layer_backward!(grad, layer, saved, dy, first_layer)

"""
The gradient `grad` of `layer`, summed over the lines of a batch, made whole once for the batch: a layer whose backward
pass leaves part of the gradient of each line in another form, which is linear in it, turns the sum into the gradient
of its weights here. By default, `grad` as it is.
"""
finish_gradient!(grad, layer) = grad

"""
The backward pass of `layer`, from what its forward pass `saved` and `dy`, the gradient with respect to its output: the
gradients of its weights added to `grad` (of the same type), and the gradient with respect to its input returned, or
`nothing` when the layer is the network's first (`first_layer`), whose input (the line) needs none.
"""
function layer_backward!(grad::Convolution, layer::Convolution, saved, dy::Array{Float32, 4}, first_layer::Bool)
	x, y, dims = saved
	dz = activation_gradient!(layer.activation, y, dy)
	grad.bias .+= vec(sum(dz; dims = (1, 2, 4)))
	same_size(layer) && return blocked_convolution_backward!(grad.weight, layer.weight, layer.pad, x, dz, first_layer)
	grad.weight .+= NNlib.∇conv_filter(x, dz, dims)
	first_layer ? nothing : NNlib.∇conv_data(dz, layer.weight, dims)
end

"""
The gradient with respect to the input of the activation `activation`, from its output `y` and `dy`, the gradient with
respect to that output, written over `dy`: of ReLU, tanh and LeakyReLU (whose output is above 0 where its input is);
`dy` as it is for `:linear`, and `:sigmoid`, which `activate` leaves as it is.
"""
function activation_gradient!(activation::Symbol, y::Array{Float32, 4}, dy::Array{Float32, 4})
	if activation === :relu
		dy .*= y .> 0f0
	elseif activation === :tanh
		dy .*= 1f0 .- y .^ 2
	elseif haskey(LEAKY_SLOPES, activation)
		dy .*= ifelse.(y .> 0f0, 1f0, LEAKY_SLOPES[activation])
	end
	dy
end

"""
The backward pass of [`blocked_convolution`](@ref), of a layer of weights `weight` and padding `pad` on `x`, from `dz`,
the gradient of its output before its activation: the gradient of the weights added to `gweight`, and the gradient of
`x` returned, or `nothing` for the network's first layer (`first_layer`). The places of `dz` are laid out on the padded
width, as the forward pass lays out its output, the columns of the padding at zero; the patches of a block of places,
copied as the forward pass copies them, times the block's gradients, give the weights' gradient, and the block's
gradients times the weights, added back where each patch's values came from, the gradient of the padded image, whose
image without its padding is `x`'s. NNlib copies the patches of the whole image (im2col) for each of the two
gradients, so that this keeps the memory of a block, not of as many images as the kernel has places.
"""
function blocked_convolution_backward!(gweight::Array{Float32, 4}, weight::Array{Float32, 4}, pad::NTuple{2, Int},
		x::Array{Float32, 4}, dz::Array{Float32, 4}, first_layer::Bool; block::Int = patch_block(size(weight)))
	width, height, channels, batch = size(x)
	kw, kh, _, outputs = size(weight)
	pw, ph = pad
	weights = reshape(weight, kw * kh * channels, outputs)
	gweights = reshape(gweight, kw * kh * channels, outputs)
	dx = first_layer ? nothing : Array{Float32, 4}(undef, size(x))
	if kw == 1 && kh == 1 && pw == 0 && ph == 0
		# a kernel of 1 by 1: the image's rows are the patches
		pixels, dpixels = reshape(x, width * height, channels, batch), reshape(dz, width * height, outputs, batch)
		for b in 1:batch
			LinearAlgebra.mul!(gweights, transpose(view(pixels, :, :, b)), view(dpixels, :, :, b), 1f0, 1f0)
			first_layer || LinearAlgebra.mul!(view(reshape(dx, width * height, channels, batch), :, :, b), view(dpixels, :, :, b), transpose(weights))
		end
		return dx
	end
	padded = width + 2pw
	places = padded * height
	image = zeros(Float32, padded, height + 2ph + 1, channels)
	rows = reshape(image, :, channels)
	dimage = first_layer ? image : zeros(Float32, size(image))
	drows = reshape(dimage, :, channels)
	dplaces = zeros(Float32, places, outputs)
	patch = Matrix{Float32}(undef, block, kw * kh * channels)
	dpatch = first_layer ? patch : Matrix{Float32}(undef, block, kw * kh * channels)
	for b in 1:batch
		image[pw + 1:pw + width, ph + 1:ph + height, :] = view(x, :, :, :, b)
		@inbounds for o in 1:outputs, h in 1:height
			@simd for w in 1:width
				dplaces[(h - 1) * padded + w, o] = dz[w, h, o, b]
			end
		end
		first_layer || fill!(dimage, 0f0)
		for start in 1:block:places
			m = min(block, places - start + 1)
			fill_patch!(patch, rows, m, start - 1, kw, kh, channels, padded)
			gradients = view(dplaces, start:start + m - 1, :)
			LinearAlgebra.mul!(gweights, transpose(view(patch, 1:m, :)), gradients, 1f0, 1f0)
			if !first_layer
				LinearAlgebra.mul!(view(dpatch, 1:m, :), gradients, transpose(weights))
				add_patch!(drows, dpatch, m, start - 1, kw, kh, channels, padded)
			end
		end
		first_layer || (dx[:, :, :, b] = view(dimage, pw + 1:pw + width, ph + 1:ph + height, :))
	end
	dx
end

"""
The first `m` rows of `dpatch`, the gradients of the patches of `m` places from place `before` + 1, added to the padded
image's gradient `drows` where [`fill_patch!`](@ref) copies each value of a patch from.
"""
function add_patch!(drows::AbstractMatrix{Float32}, dpatch::Matrix{Float32}, m::Int, before::Int, kw::Int, kh::Int,
		channels::Int, padded::Int)
	@inbounds for c in 1:channels, j in 1:kh, i in 1:kw
		column = i + (j - 1) * kw + (c - 1) * kw * kh
		shift = (i - 1) + (j - 1) * padded + before
		@simd for r in 1:m
			drows[shift + r, c] += dpatch[r, column]
		end
	end
	nothing
end

# PyTorch's backward pass of group normalisation (GroupNormBackwardKernelImpl): for each channel, the sums of dy x and dy
# over the image give the gradients of its weight and bias; for each group, those sums weighted by the channels'
# weights give the two terms that the mean and the variance add to the gradient of every value of the group. The sums
# are in double precision.
function layer_backward!(grad::GroupNorm, layer::GroupNorm, saved, dy::Array{Float32, 4}, first_layer::Bool)
	# the line's own columns, `width` of them; the padding was set to 0, so its gradient is 0
	x, means, rstds, width = saved
	_, height, channels, batch = size(x)
	per = channels ÷ layer.groups
	n = width * height * per
	dx = first_layer ? nothing : zeros(Float32, size(x))
	for b in 1:batch, g in 1:layer.groups
		mean, rstd = Float64(means[g, b]), Float64(rstds[g, b])
		ds, db = 0.0, 0.0
		for c in (g - 1) * per + 1:g * per
			sx, sd = 0.0, 0.0
			@inbounds for j in 1:height, i in 1:width
				sx += Float64(dy[i, j, c, b]) * x[i, j, c, b]
				sd += dy[i, j, c, b]
			end
			grad.weight[c] += Float32((sx - sd * mean) * rstd)
			grad.bias[c] += Float32(sd)
			ds += sx * layer.weight[c]
			db += sd * layer.weight[c]
		end
		first_layer && continue
		c2 = (db * mean - ds) * rstd^3 / n
		c3 = -c2 * mean - db * rstd / n
		for c in (g - 1) * per + 1:g * per
			c1 = rstd * layer.weight[c]
			@inbounds for j in 1:height, i in 1:width
				dx[i, j, c, b] = Float32(c1 * dy[i, j, c, b] + c2 * x[i, j, c, b] + c3)
			end
		end
	end
	dx
end

layer_backward!(grad::Dropout, layer::Dropout, saved, dy::Array{Float32, 4}, first_layer::Bool) =
	saved === nothing ? dy : dropout!(dy, layer, dy, saved...)

function layer_backward!(grad::MaxPool, layer::MaxPool, saved, dy::Array{Float32, 4}, first_layer::Bool)
	x, y, dims = saved
	NNlib.∇maxpool(dy, y, x, dims)
end

function layer_backward!(grad::Reshape, layer::Reshape, shape, dy::Array{Float32, 4}, first_layer::Bool)
	# the reshape moves values without changing them: each value of dy goes back where its value came from
	source = reshape_layer(layer, reshape(collect(1:prod(shape)), shape))
	dx = Array{Float32, 4}(undef, shape)
	dx[vec(source)] = vec(dy)
	dx
end

function layer_backward!(grad::BidirectionalLSTM, layer::BidirectionalLSTM, saved, dy::Array{Float32, 4}, first_layer::Bool)
	rows, shape = saved
	if layer.vertical
		dx = lstm_backward!(grad, layer, shape[3], rows, permutedims(dy, (2, 1, 3, 4)))
		return permutedims(dx, (2, 1, 3, 4))
	end
	dx = lstm_backward!(grad, layer, shape[3], rows, dy)
	size(dx, 1) == shape[1] && return dx
	# the padding of the line, which the LSTM did not read, has no gradient
	padded = zeros(Float32, shape)
	padded[1:size(dx, 1), :, :, :] = dx
	padded
end

function layer_backward!(grad::Linear, layer::Linear, x, dy::Array{Float32, 4}, first_layer::Bool)
	width, height, channels, batch = size(x)
	inputs = reshape(permutedims(x, (3, 1, 2, 4)), channels, :)
	doutputs = reshape(permutedims(dy, (3, 1, 2, 4)), size(layer.weight, 1), :)
	LinearAlgebra.mul!(grad.weight, doutputs, transpose(inputs), 1f0, 1f0)
	grad.bias .+= vec(sum(doutputs; dims = 2))
	permutedims(reshape(transpose(layer.weight) * doutputs, channels, width, height, batch), (2, 3, 1, 4))
end

"""
The CTC loss of the line `x` of `len` columns (padded) with the labels `target`, in training with the dropout of
`seed`, and its gradient with respect to `layers`, in the form of `layers`, times `scale`, by the backward pass of each layer, written
by hand: one pass forward and one back, with no automatic differentiation. The pass back stops at the
`first_trained`-th layer, the gradients of the layers before it left at zero. `prepared` is what
[`prepare_layer`](@ref) gives for each layer, computed once for a batch; with `finish = false`, the gradient is left
for [`finish_gradient!`](@ref) to make whole once the gradients of the lines of a batch are added up. A first layer with
a decoder of guided training ([`guide!`](@ref)) adds the gradient of the decoder's loss times `guide_scale`. The
gradient is added to `grads`, of zeros by default, which a caller can keep from line to line ([`zero_gradient!`](@ref)),
and a layer that can uses the arrays of `workspace` ([`TrainingWorkspace`](@ref)), from line to line too.
"""
function backpropagation(layers::Tuple, x::Array{Float32, 4}, len::Int, seed, target::AbstractVector{Int},
		first_trained::Int = 1, scale::Float32 = 1.0f0; prepared = map(prepare_layer, layers), finish::Bool = true,
		guide_scale::Float32 = 0.0f0, grads = Enzyme.make_zero(layers), workspace = nothing)
	workspace === nothing || (workspace.next = 1)
	saved = Vector{Any}(undef, length(layers))
	y = x
	for (k, layer) in enumerate(layers)
		# a dropout after a layer that keeps no more of its output than its sign writes over that output
		y, len, saved[k] = layer isa Dropout && k > 1 && sign_kept(layers[k - 1]) ? dropout_in_place!(layer, y, len, seed, k) :
			layer_forward(layer, y, len, seed, k, prepared[k], workspace)
	end
	loss, weights = ctc_loss_and_gradient(permutedims(y[1:len, 1, :, 1]), target)
	weights .*= scale
	dy = zeros(Float32, size(y))
	dy[1:len, 1, :, 1] = permutedims(weights)
	saved[1] = guide!(grads[1], layers[1], saved[1], target, seed, guide_scale, first_trained == 1)
	for k in length(saved):-1:first_trained
		dy = layer_backward!(grads[k], layers[k], saved[k], dy, k == first_trained, workspace)
	end
	finish && foreach(finish_gradient!, grads, layers)
	loss, grads
end
