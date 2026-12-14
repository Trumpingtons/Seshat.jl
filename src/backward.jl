# Ported in part from PyTorch 2.14, Copyright Facebook, Inc. and the PyTorch contributors, BSD 3-Clause License: see NOTICE.md.
# The backward pass of a recognition network in training, written by hand for every layer, with no automatic
# differentiation (`backend = NoAutoDiff()`): each layer's forward pass keeps what its backward pass needs, and the
# backward pass, from the gradient of the loss with respect to the logits, adds the gradients of the layer's weights to
# its gradient and returns the gradient with respect to its input. The LSTMs' is lstm_backward!, in gradient.jl.

"""
`layer`, the `k`-th of the network, on `x` in training, as [`training_layer`](@ref) computes it: its output, the length
of the line after it (`len` before it), and what its backward pass needs.
"""
function layer_forward(layer::Convolution, x::Array{Float32, 4}, len::Int, seed, k::Int)
	dims = NNlib.DenseConvDims(x, layer.weight; stride = layer.stride, padding = layer.pad, flipkernel = true)
	y = activate(NNlib.conv(x, layer.weight, dims) .+ reshape(layer.bias, 1, 1, :, 1), layer.activation)
	y, sequence_length(layer, x, y, len), (x, y, dims)
end

function layer_forward(layer::Dropout, x::Array{Float32, 4}, len::Int, seed, k::Int)
	seed === nothing && return x, len, nothing
	mask = dropout_mask(layer, x, seed, k)
	x .* mask, len, mask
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
	dz = activation_gradient(layer.activation, y, dy)
	grad.weight .+= NNlib.∇conv_filter(x, dz, dims)
	grad.bias .+= vec(sum(dz; dims = (1, 2, 4)))
	first_layer ? nothing : NNlib.∇conv_data(dz, layer.weight, dims)
end

"""
The gradient with respect to the input of the activation `activation`, from its output `y` and `dy`, the gradient with
respect to that output: of ReLU, tanh and LeakyReLU (whose output is above 0 where its input is); `dy` itself for
`:linear`, and `:sigmoid`, which `activate` leaves as it is.
"""
function activation_gradient(activation::Symbol, y::Array{Float32, 4}, dy::Array{Float32, 4})
	activation === :relu && return dy .* (y .> 0f0)
	activation === :tanh && return dy .* (1f0 .- y .^ 2)
	haskey(LEAKY_SLOPES, activation) && return dy .* ifelse.(y .> 0f0, 1f0, LEAKY_SLOPES[activation])
	dy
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

layer_backward!(grad::Dropout, layer::Dropout, mask, dy::Array{Float32, 4}, first_layer::Bool) =
	mask === nothing ? dy : dy .* mask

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
a decoder of guided training ([`guide!`](@ref)) adds the gradient of the decoder's loss times `guide_scale`.
"""
function backpropagation(layers::Tuple, x::Array{Float32, 4}, len::Int, seed, target::AbstractVector{Int},
		first_trained::Int = 1, scale::Float32 = 1.0f0; prepared = map(prepare_layer, layers), finish::Bool = true,
		guide_scale::Float32 = 0.0f0)
	saved = Vector{Any}(undef, length(layers))
	y = x
	for (k, layer) in enumerate(layers)
		y, len, saved[k] = layer_forward(layer, y, len, seed, k, prepared[k])
	end
	loss, weights = ctc_loss_and_gradient(permutedims(y[1:len, 1, :, 1]), target)
	weights .*= scale
	dy = zeros(Float32, size(y))
	dy[1:len, 1, :, 1] = permutedims(weights)
	grads = Enzyme.make_zero(layers)
	saved[1] = guide!(grads[1], layers[1], saved[1], target, seed, guide_scale, first_trained == 1)
	for k in length(saved):-1:first_trained
		dy = layer_backward!(grads[k], layers[k], saved[k], dy, k == first_trained)
	end
	finish && foreach(finish_gradient!, grads, layers)
	loss, grads
end
