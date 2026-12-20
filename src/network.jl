# Ported from Kraken 7.2 (kraken/lib/vgsl/layers.py), Copyright Benjamin Kiessling, Apache License 2.0: see NOTICE.md.
# Ported in part from PyTorch 2.14, Copyright Facebook, Inc. and the PyTorch contributors, BSD 3-Clause License: see NOTICE.md.
# The layers of a Kraken recognition network, computed as Kraken computes them with PyTorch. Arrays are in NNlib's
# order (width, height, channels, batch), which is PyTorch's (batch, channels, height, width) read backwards, so a
# PyTorch reshape or permute of Kraken's code is done here on the reversed dimensions.
#
# Each layer holds its arrays in the types of its parameters: the CPU's `Array`s as it is read, a device's when it is
# moved there. On the CPU's arrays each layer runs its own loops, as before; on a device's, the operations of
# `image_operations.jl` (convolutions, poolings, group normalisation) and products and broadcasts (the LSTMs, the
# output layer), the same for every family whose network is made of these layers: Kraken's models, BLLA, PyLaia's and
# the CRNNs. Each layer's input is moved to the kind of its own arrays first ([`to_layer`](@ref)), so that the layers
# of one network may be held on two devices ([`components`](@ref)).

"""
	Convolution

A two-dimensional convolution with its activation, padded by half the kernel as Kraken pads it, so that with a stride
of 1 it keeps the height and width. `weight` is (kernel width, kernel height, input channels, output channels), and
`stride` (width, height). Its arrays are of types `W` and `V` (`Array{Float32, 4}` and `Vector{Float32}` as it is read).
"""
struct Convolution{W <: AbstractArray{<:Real, 4}, V <: AbstractVector}
	weight::W
	bias::V
	pad::NTuple{2, Int}
	stride::NTuple{2, Int}
	activation::Symbol
	Convolution{W, V}(weight, bias, pad, stride, activation) where {W, V} = new{W, V}(weight, bias, pad, stride, activation)
end

function Convolution(weight::AbstractArray{<:Real, 4}, bias::AbstractVector, pad, stride, activation::Symbol)
	w, b = layer_storage(weight), layer_storage(bias)
	Convolution{typeof(w), typeof(b)}(w, b, pad, stride, activation)
end

"""
`x` as a layer holds it: in the CPU's memory as `Array{Float32}`, as the layers of Kraken's networks have always been
held (a copy when it is not one already); a device's array as it is.
"""
layer_storage(x::AbstractArray) = host_array(x) ? convert(Array{Float32, ndims(x)}, x) : x

# on a device: PyTorch's convolution ([`convolution`](@ref)), then its bias and activation, broadcast over the image
# seen in three dimensions ([`image3`](@ref))
function (layer::Convolution)(x::AbstractArray{<:Real, 4})
	y = convolution(x, layer.weight; stride = layer.stride, pad = layer.pad)
	y3 = image3(y)
	y3 .+= channels3(layer.bias)
	reshape(activate(y3, layer.activation), size(y))
end

function (layer::Convolution)(x::Array{Float32, 4})
	same_size(layer) && return blocked_convolution(layer, x)
	y = NNlib.conv(x, layer.weight; pad = layer.pad, stride = layer.stride, flipped = true) .+ reshape(layer.bias, 1, 1, :, 1)
	activate(y, layer.activation)
end

"""Whether `layer`'s output is the size of its input: a stride of 1 and a kernel of odd size along both axes, padded by
half of one less than its size, which [`blocked_convolution`](@ref) takes; a kernel of even size, as the 4 by 2 of
CATMuS-Print [Large], makes an output smaller by one, which NNlib computes."""
same_size(layer::Convolution) = layer.stride == (1, 1) && all(2 .* layer.pad .== size(layer.weight)[1:2] .- 1)

"""
`layer`, of stride 1 and an output the size of its input ([`same_size`](@ref)), on `x`, its patches copied into a matrix a block of `block` places at a time, each block one
product with the weights. NNlib copies the patches of the whole image first (im2col), a matrix as many times the image
as the kernel has places, 39 for a kernel of 13 by 3, which no cache holds; a block of them stays in the cache while it
is multiplied. The image is padded once and laid out row after row, so that the patch of a place of the kernel is a
range of its rows; a kernel of 1 by 1 takes the image as it is, its rows the patch. Each block's product goes to a
matrix of its own, used again for every block, from which the bias and the activation write the places of the output,
the columns of the padding left out. With `pool`, the window of a max pooling that follows the convolution and its
ReLU, each value goes straight to its window, which keeps the largest, so that the full output is never made. A block holds as many places, a power of 2 from 32 to 512, as keep its patch
within 1.25 MiB, the size measured fastest on an Apple M4 for the convolutions of BLLA and CATMuS Medieval; the block
changes the time, not the output.
"""
function blocked_convolution(layer::Convolution, x::Array{Float32, 4}; block::Int = patch_block(size(layer.weight)),
		pool::NTuple{2, Int} = (1, 1))
	layer.activation in (:relu, :leaky_relu, :leaky_relu_02, :tanh, :linear, :sigmoid) || error("The activation $(layer.activation) is not one Seshat computes.")
	pooled = pool != (1, 1)
	pooled && layer.activation !== :relu && error("Only a convolution followed by ReLU takes its max pooling with it.")
	width, height, channels, batch = size(x)
	kw, kh, _, outputs = size(layer.weight)
	pw, ph = layer.pad
	direct = kw == 1 && kh == 1 && pw == 0 && ph == 0
	padded = width + 2pw
	places = padded * height
	# one row more than the padding, so that the last place's range stays in the array
	image = direct ? Array{Float32, 3}(undef, 0, 0, channels) : zeros(Float32, padded, height + 2ph + 1, channels)
	rows = reshape(image, :, channels)
	pixels = reshape(x, width * height, channels, batch)
	# the weights in the order of the patch's columns: the place along the width first, then the height, then the channel
	weights = reshape(layer.weight, kw * kh * channels, outputs)
	product = Matrix{Float32}(undef, block, outputs)
	patch = Matrix{Float32}(undef, direct ? 0 : block, kw * kh * channels)
	# with a max pooling, the output of each window of the pooling, NNlib's size
	y = pooled ? fill(-Inf32, (width - pool[1]) ÷ pool[1] + 1, (height - pool[2]) ÷ pool[2] + 1, outputs, batch) :
		Array{Float32, 4}(undef, width, height, outputs, batch)
	for b in 1:batch
		direct || (image[pw + 1:pw + width, ph + 1:ph + height, :] = view(x, :, :, :, b))
		for start in 1:block:places
			m = min(block, places - start + 1)
			if direct
				LinearAlgebra.mul!(view(product, 1:m, :), view(pixels, start:start + m - 1, :, b), weights)
			else
				fill_patch!(patch, rows, m, start - 1, kw, kh, channels, padded)
				LinearAlgebra.mul!(view(product, 1:m, :), view(patch, 1:m, :), weights)
			end
			if pooled
				write_pooled!(y, b, product, m, start - 1, padded, width, layer.bias, pool)
			else
				write_places!(y, b, product, m, start - 1, padded, layer.bias, layer.activation)
			end
		end
	end
	y
end

"""The places of a block for a kernel of size `kernel`: its patch within 1.25 MiB, from 32 to 512 places."""
patch_block(kernel::NTuple{4, Int}) = clamp(prevpow(2, max(1, 327_680 ÷ (kernel[1] * kernel[2] * kernel[3]))), 32, 512)

"""The patches of `m` places from place `before` + 1 of the padded image `rows`, into the first `m` rows of `patch`."""
function fill_patch!(patch::Matrix{Float32}, rows::AbstractMatrix{Float32}, m::Int, before::Int, kw::Int, kh::Int,
		channels::Int, padded::Int)
	@inbounds for c in 1:channels, j in 1:kh, i in 1:kw
		column = i + (j - 1) * kw + (c - 1) * kw * kh
		shift = (i - 1) + (j - 1) * padded + before
		@simd for r in 1:m
			patch[r, column] = rows[shift + r, c]
		end
	end
	nothing
end

"""
The first `m` rows of `product`, the places from place `before` + 1 of the output computed on the padded width
`padded`, with the bias added and the activation applied (ReLU, leaky ReLU and tanh here; a sigmoid is applied later,
and linear is none), into image `b` of `y`, the places in the columns of the padding left out.
"""
function write_places!(y::Array{Float32, 4}, b::Int, product::Matrix{Float32}, m::Int, before::Int, padded::Int,
		bias::Vector{Float32}, activation::Symbol)
	width = size(y, 1)
	relu, leaky, tanh = activation === :relu, haskey(LEAKY_SLOPES, activation), activation === :tanh
	slope = get(LEAKY_SLOPES, activation, 0.0f0)
	@inbounds for o in axes(y, 3)
		h, w = divrem(before, padded)
		r = 1
		while r <= m
			# the places of this row of the output in the block, then those of the padding skipped
			n = min(m - r + 1, padded - w)
			last = min(n, width - w)
			@simd for k in 1:last
				v = product[r + k - 1, o] + bias[o]
				y[w + k, h + 1, o, b] = relu ? max(v, 0.0f0) : leaky ? (v < 0 ? slope * v : v) : tanh ? Base.tanh(v) : v
			end
			r += n
			w, h = 0, h + 1
		end
	end
	nothing
end

"""
The first `m` rows of `product`, the places from place `before` + 1 of the output computed on the padded width
`padded`, the output `width` wide, with the bias added and ReLU applied, each kept in `y`, image `b`, where it is the
largest of its window of the max pooling `pool` (width, height), the window's stride its size; places beyond the last
whole window left out, as NNlib leaves them.
"""
function write_pooled!(y::Array{Float32, 4}, b::Int, product::Matrix{Float32}, m::Int, before::Int, padded::Int,
		width::Int, bias::Vector{Float32}, pool::NTuple{2, Int})
	px, py = pool
	ow, oh = size(y, 1), size(y, 2)
	@inbounds for o in axes(y, 3)
		h, w = divrem(before, padded)
		r = 1
		while r <= m
			n = min(m - r + 1, padded - w)
			row = h ÷ py + 1
			# the columns of this row in the block, from 0, those of whole windows only: [lo, hi)
			lo, hi = w, min(w + n, width, ow * px)
			if row <= oh && lo < hi
				# product's row for column col is r + col - w
				shift = r - w
				first_whole, past_whole = cld(lo, px), fld(hi, px)
				# windows the block cuts, at its start or its end, a column at a time
				for col in Iterators.flatten((lo:min(hi, first_whole * px) - 1, max(lo, past_whole * px):hi - 1))
					c = col ÷ px + 1
					y[c, row, o, b] = max(y[c, row, o, b], max(product[shift + col, o] + bias[o], 0.0f0))
				end
				if px == 2
					@simd for c in first_whole:past_whole - 1
						left = max(product[shift + 2c, o] + bias[o], 0.0f0)
						right = max(product[shift + 2c + 1, o] + bias[o], 0.0f0)
						y[c + 1, row, o, b] = max(y[c + 1, row, o, b], max(left, right))
					end
				else
					for c in first_whole:past_whole - 1, i in 0:px - 1
						y[c + 1, row, o, b] = max(y[c + 1, row, o, b], max(product[shift + c * px + i, o] + bias[o], 0.0f0))
					end
				end
			end
			r += n
			w, h = 0, h + 1
		end
	end
	nothing
end

"""
`layers` run one after the other on `x`, a convolution of stride 1 with ReLU, followed by a max pooling whose stride is
its window (dropouts between them pass their input on), computed with its pooling in one pass.
"""
function run_layers(layers::AbstractVector, x::Array{Float32, 4})
	all(layer_on_host, layers) || return run_each_layer(layers, x)
	k = 1
	while k <= length(layers)
		layer = layers[k]
		next = k + 1
		while next <= length(layers) && layers[next] isa Dropout
			next += 1
		end
		if layer isa Convolution && same_size(layer) && layer.activation === :relu && next <= length(layers) &&
				layers[next] isa MaxPool && layers[next].window == layers[next].stride
			x = blocked_convolution(layer, x; pool = layers[next].window)
			k = next + 1
		else
			x = layer(x)::Array{Float32, 4}
			k += 1
		end
	end
	x
end

# on a device, or on two: each layer on its input moved to the kind of its own arrays
run_layers(layers::AbstractVector, x::AbstractArray{<:Real, 4}) = run_each_layer(layers, x)

"""`layers` run one after the other on `x`, each on `x` moved to the kind of its own arrays ([`to_layer`](@ref))."""
function run_each_layer(layers::AbstractVector, x::AbstractArray{<:Real, 4})
	for layer in layers
		x = layer(to_layer(layer, x))
	end
	x
end

"""
	GroupNorm

PyTorch's group normalisation (Kraken's VGSL `Gn`): the channels split into `groups` groups, each normalised by the
mean and variance of its values over the whole image, then scaled by `weight` and shifted by `bias`, channel by
channel, with PyTorch's epsilon of 1e-5. `channels_last` records that the tensor PyTorch normalises is laid out with
its channels last, as after an LSTM along the height; it does not change what is computed. Its vectors are of type `V`.
"""
struct GroupNorm{V <: AbstractVector}
	groups::Int
	weight::V
	bias::V
	channels_last::Bool
	GroupNorm{V}(groups, weight, bias, channels_last) where {V} = new{V}(groups, weight, bias, channels_last)
end

function GroupNorm(groups, weight::AbstractVector, bias::AbstractVector, channels_last)
	w, b = layer_storage(weight), layer_storage(bias)
	GroupNorm{typeof(w)}(groups, w, b, channels_last)
end

GroupNorm(groups, weight::AbstractVector, bias::AbstractVector) = GroupNorm(groups, weight, bias, false)

"""
	(layer::GroupNorm)(x)

`x` (width, height, channels, images) normalised by `layer`.
"""
(layer::GroupNorm)(x::Array{Float32, 4}) = first(normalise(layer, x))

# on a device, by reductions over each group of each image
(layer::GroupNorm)(x::AbstractArray{<:Real, 4}) = first(group_norm(x, layer.groups, layer.weight, layer.bias))

"""
`x` normalised by `layer`, and the mean and reciprocal standard deviation of each group of each image (groups ×
images), which the backward pass needs: the moments of each group summed in double precision.
"""
function normalise(layer::GroupNorm, x::Array{Float32, 4})
	width, height, channels, batch = size(x)
	per = channels ÷ layer.groups
	y = similar(x)
	means = Matrix{Float32}(undef, layer.groups, batch)
	rstds = Matrix{Float32}(undef, layer.groups, batch)
	Threads.@threads for (g, b) in collect(Iterators.product(1:layer.groups, 1:batch))
		values = view(x, :, :, (g - 1) * per + 1:g * per, b)
		m = mean(Float64, values)
		variance = sum(v -> (v - m)^2, values) / length(values)
		rstd = 1 / sqrt(variance + 1e-5)
		means[g, b], rstds[g, b] = m, rstd
		for c in (g - 1) * per + 1:g * per
			scale = rstd * layer.weight[c]
			shift = layer.bias[c] - scale * m
			@inbounds for j in 1:height, i in 1:width
				y[i, j, c, b] = scale * x[i, j, c, b] + shift
			end
		end
	end
	y, means, rstds
end

"""
`x`, a line of `len` columns padded to the width of its batch, normalised by `layer` as Kraken's GroupNorm normalises it
in training (kraken/lib/vgsl/layers.py): over the line's own columns only (`len`, between 1 and the width), the
padding columns set to 0, as [`normalise`](@ref) normalises a tensor, with its moments.
"""
function line_normalise(layer::GroupNorm, x::Array{Float32, 4}, len::Int)
	l = clamp(len, 1, size(x, 1))
	l == size(x, 1) && return normalise(layer, x)
	y = zeros(Float32, size(x))
	own, means, rstds = normalise(layer, x[1:l, :, :, :])
	y[1:l, :, :, :] = own
	y, means, rstds
end

# The slope of a leaky ReLU below 0, PyTorch's default (`nn.LeakyReLU`), as PyLaia's convolutions take it
const LEAKY_SLOPE = 0.01f0

# The slope below 0 of each leaky ReLU Seshat computes: `:leaky_relu`, PyTorch's default, and `:leaky_relu_02`, 0.2, as
# the convolutions of Achim Rabus's CRNNs take it
const LEAKY_SLOPES = Dict(:leaky_relu => LEAKY_SLOPE, :leaky_relu_02 => 0.2f0)

"""
The activation `name` applied to `y`. A sigmoid is not applied: Kraken keeps the outputs of a convolution with a sigmoid
as logits.
"""
function activate(y, name::Symbol)
	name === :relu && return NNlib.relu.(y)
	haskey(LEAKY_SLOPES, name) && return NNlib.leakyrelu.(y, LEAKY_SLOPES[name])
	name === :tanh && return tanh.(y)
	name in (:linear, :sigmoid) && return y
	error("The activation $(name) is not one Seshat computes.")
end

"""
	MaxPool

A max-pooling of `window` (width, height) with `stride`, without padding, the last rows and columns dropped when they
do not fill a window, as in PyTorch.
"""
struct MaxPool
	window::NTuple{2, Int}
	stride::NTuple{2, Int}
end

(layer::MaxPool)(x::AbstractArray{<:Real, 4}) = max_pool(x, layer.window; stride = layer.stride)

"""
	Reshape

Kraken's reshape layer (VGSL `S`): it splits dimension `source` (in PyTorch's order, from 0) in two of sizes `part_a`
and `part_b` (-1 for the rest), and moves them into dimensions `high` and `low`, which it then merges.
"""
struct Reshape
	source::Int
	part_a::Int
	part_b::Int
	high::Int
	low::Int
end

"""The size of `x` in PyTorch's order."""
torchsize(x) = reverse(size(x))

"""PyTorch's `reshape` to `shape` (in PyTorch's order, one dimension possibly -1), done on the reversed dimensions."""
function torchreshape(x, shape)
	known = prod(s for s in shape if s != -1; init = 1)
	full = map(s -> s == -1 ? length(x) ÷ known : s, shape)
	reshape(x, reverse(full)...)
end

"""PyTorch's `permute` by `perm` (counted from 0, in PyTorch's order), done on the reversed dimensions."""
function torchpermute(x, perm)
	n = length(perm)
	permutedims(x, [n - perm[n - j + 1] for j in 1:n])
end

(layer::Reshape)(x::AbstractArray{<:Real, 4}) = reshape_layer(layer, x)

"""The values of `x` (4 dimensions, of any type, on any device) as `layer` reshapes them."""
function reshape_layer(layer::Reshape, x::AbstractArray{<:Any, 4})
	# the split into five dimensions and the merge back into four are tuples of fixed length, so that the type of the
	# output is known before the layer runs, which Enzyme needs to differentiate the layers after it statically
	split = reshape_split(torchsize(x), layer.source, layer.part_a, layer.part_b)
	y = torchreshape(x, split)
	src, dest = layer.source, layer.low
	if layer.high != src
		dest = layer.high
	else
		src += 1
	end
	perm = collect(0:4)
	step = dest > src ? 1 : -1
	for k in src:step:dest - step
		perm[k + 1], perm[k + step + 1] = perm[k + step + 1], perm[k + 1]
	end
	permuted = torchpermute(y, perm)
	torchreshape(permuted, reshape_merge(torchsize(permuted), dest))
end

"""The shape (PyTorch's order) of `shape`, 4 dimensions, with dimension `k` (from 0) split into `a` and `b`."""
reshape_split(shape::NTuple{4, Int}, k::Int, a::Int, b::Int) =
	ntuple(i -> i <= k ? shape[i] : i == k + 1 ? a : i == k + 2 ? b : shape[i - 1], Val(5))

"""The shape (PyTorch's order) of `shape`, 5 dimensions, with dimensions `k` and `k + 1` (from 0) merged."""
reshape_merge(shape::NTuple{5, Int}, k::Int) =
	ntuple(i -> i <= k ? shape[i] : i == k + 1 ? shape[k + 1] * shape[k + 2] : shape[i + 1], Val(4))

"""
	LSTMDirection

One direction of an LSTM: `input` (4 × hidden, inputs) and `recurrent` (4 × hidden, hidden), the gates stacked in
PyTorch's order (input, forget, cell, output), and the sum of both biases; in arrays of types `M` and `V`.
"""
struct LSTMDirection{M <: AbstractMatrix, V <: AbstractVector}
	input::M
	recurrent::M
	bias::V
	LSTMDirection{M, V}(input, recurrent, bias) where {M, V} = new{M, V}(input, recurrent, bias)
end

function LSTMDirection(input::AbstractMatrix, recurrent::AbstractMatrix, bias::AbstractVector)
	i, r, b = layer_storage(input), layer_storage(recurrent), layer_storage(bias)
	LSTMDirection{typeof(i), typeof(b)}(i, r, b)
end

"""
The hidden states of `direction` (hidden, time) over the sequence `x` (inputs, time), read from the end when
`backward`.
"""
function run(direction::LSTMDirection, x::AbstractMatrix{Float32}; backward::Bool = false)
	n, steps = size(direction.recurrent, 2), size(x, 2)
	gates = direction.input * x .+ direction.bias
	h, c, z = zeros(Float32, n), zeros(Float32, n), zeros(Float32, 4n)
	out = Matrix{Float32}(undef, n, steps)
	recurrent = direction.recurrent
	for t in (backward ? (steps:-1:1) : (1:steps))
		# the recurrent product by columns, without BLAS, whose threads cost more than this small product
		fill!(z, 0.0f0)
		@inbounds for j in 1:n
			hj = h[j]
			@simd for i in 1:4n
				z[i] += recurrent[i, j] * hj
			end
		end
		@inbounds for k in 1:n
			i = NNlib.sigmoid(z[k] + gates[k, t])
			f = NNlib.sigmoid(z[n + k] + gates[n + k, t])
			g = tanh(z[2n + k] + gates[2n + k, t])
			o = NNlib.sigmoid(z[3n + k] + gates[3n + k, t])
			c[k] = f * c[k] + i * g
			h[k] = o * tanh(c[k])
		end
		out[:, t] = h
	end
	out
end

"""
	BidirectionalLSTM

Kraken's bidirectional LSTM along the width (VGSL `Lbx`), or along the height when `vertical` (VGSL `Lby`, which
Kraken saves as a permutation of the height and width before the LSTM): each row (each column) of each image is a
sequence, and the output at each step is the forward hidden state followed by the backward one. Its two directions
are of type `D`, their arrays of one kind.
"""
struct BidirectionalLSTM{D <: LSTMDirection}
	forward::D
	backward::D
	vertical::Bool
end

BidirectionalLSTM(forward::LSTMDirection, backward::LSTMDirection) = BidirectionalLSTM(forward, backward, false)

# on a device: the sequences of every row (every column) of every image together ([`lstm_sequences`](@ref))
function (layer::BidirectionalLSTM)(x::AbstractArray{<:Real, 4})
	lstm_sequences(layer, x; across = !layer.vertical)
end

"""
	lstm_sequences(layer, x, lengths = nothing; across = false) -> y

`layer` over the sequences of `x` (sequences, steps, channels, images; with `across`, steps, sequences, channels,
images, the rows of an image read along its width, without a transposition of their own) on any array, a device's among them, as
[`lstm_columns`](@ref) computes it on the CPU's: the inputs' products with both directions' input weights, for every
step and sequence, one product; then a step at a time, all the sequences of all the images together, one product of
their hidden states with the recurrent weights and the gates as broadcasts. With `lengths` (one image), each
sequence of its own length: its state held after its end in the forward direction and kept at zero before it in the
backward one, which so starts from the sequence's own last step, and its outputs after its end zero. The output is of
the size of `x`, in its order, the forward hidden states followed by the backward ones as its channels.
"""
function lstm_sequences(layer::BidirectionalLSTM, x::AbstractArray{T, 4}, lengths::Union{Nothing, Vector{Int}} = nothing;
		across::Bool = false) where {T}
	sequences, steps, channels, batch = across ? (size(x, 2), size(x, 1), size(x, 3), size(x, 4)) : size(x)
	lengths === nothing || batch == 1 || throw(ArgumentError("Sequences of their own lengths are of one image, not $(batch)."))
	n = size(layer.forward.recurrent, 2)
	N = sequences * batch
	# each step's inputs as columns: (channels, sequences of each image, steps), in one rearrangement of `x` either way
	columns = reshape(permutedims(x, across ? (3, 2, 4, 1) : (3, 1, 4, 2)), channels, N * steps)
	input = vcat(layer.forward.input, layer.backward.input)
	gates = reshape(input * columns .+ vcat(layer.forward.bias, layer.backward.bias), 8n, N, steps)
	running = lengths === nothing ? nothing :
		copyto!(similar(x, Bool, 1, N, steps), reshape([t <= lengths[s] for s in 1:N, t in 1:steps], 1, N, steps))
	y = fill!(similar(x, 2n, N, steps), zero(T))
	if !host_array(x) && device_tuning(x).lstm_step === :fused
		fused_lstm_steps!(y, layer, gates, running, n, N, steps)
		return permutedims(reshape(y, 2n, sequences, batch, steps), across ? (4, 2, 1, 3) : (2, 4, 1, 3))
	end
	for (direction, rows, out, backward) in ((layer.forward, 1:4n, 1:n, false), (layer.backward, 4n + 1:8n, n + 1:2n, true))
		h, c = fill!(similar(x, n, N), zero(T)), fill!(similar(x, n, N), zero(T))
		z = similar(x, 4n, N)
		i, f, g, o = view(z, 1:n, :), view(z, n + 1:2n, :), view(z, 2n + 1:3n, :), view(z, 3n + 1:4n, :)
		for s in 1:steps
			t = backward ? steps + 1 - s : s
			LinearAlgebra.mul!(z, direction.recurrent, h)
			z .+= view(gates, rows, :, t)
			if running === nothing
				c .= NNlib.sigmoid.(f) .* c .+ NNlib.sigmoid.(i) .* tanh.(g)
				h .= NNlib.sigmoid.(o) .* tanh.(c)
				view(y, out, :, t) .= h
			else
				m = view(running, :, :, t)
				c .= ifelse.(m, NNlib.sigmoid.(f) .* c .+ NNlib.sigmoid.(i) .* tanh.(g), c)
				h .= ifelse.(m, NNlib.sigmoid.(o) .* tanh.(c), h)
				view(y, out, :, t) .= ifelse.(m, h, zero(T))
			end
		end
	end
	permutedims(reshape(y, 2n, sequences, batch, steps), across ? (4, 2, 1, 3) : (2, 4, 1, 3))
end

"""
The steps of [`lstm_sequences`](@ref) with the device's `lstm_step` `:fused` ([`device_tuning`](@ref)), their hidden
states written into `y` (2n, N, steps): the two directions together, each step one batched product of both their
recurrent weights with their hidden states and one kernel of their cells ([`lstm_cell!`](@ref)), in place of a product
and the gates' broadcasts for each direction, one after the other; the forward direction at step s, the backward one at
its own first step, the last.
"""
function fused_lstm_steps!(y::AbstractArray{T, 3}, layer::BidirectionalLSTM, gates::AbstractArray{T, 3}, running, n::Int, N::Int,
		steps::Int) where {T}
	recurrent = cat(layer.forward.recurrent, layer.backward.recurrent; dims = 3)
	h, c = fill!(similar(y, n, N, 2), zero(T)), fill!(similar(y, n, N, 2), zero(T))
	z = similar(y, 4n, N, 2)
	mask = running === nothing ? fill!(similar(y, Bool, 1, 1, 1), true) : running
	cell! = lstm_cell!(KernelAbstractions.get_backend(y))
	for s in 1:steps
		batched_product!(z, recurrent, h)
		cell!(h, c, y, z, gates, mask, running !== nothing, n, s, steps + 1 - s; ndrange = (n, N, 2))
	end
	y
end

"""
A step of the cells of both directions of a bidirectional LSTM on any device, in one kernel: of value `k` of sequence
`s` of direction `d` (1 forward, at step `forward_step`; 2 backward, at `backward_step`), its gates `z` (the recurrent
product) plus `gates` (the inputs' product, the forward direction's rows first), its cell `c` and hidden state `h`
made new, and `h` written into its direction's rows of `y` at its step; with `masked`, a sequence past its own end
(`mask` false) left as it is, its output zero.
"""
KernelAbstractions.@kernel function lstm_cell!(h, c, y, @Const(z), @Const(gates), @Const(mask), masked::Bool, n::Int,
		forward_step::Int, backward_step::Int)
	k, s, d = KernelAbstractions.@index(Global, NTuple)
	t = d == 1 ? forward_step : backward_step
	r = (d - 1) * 4n
	@inbounds if !masked || mask[1, s, t]
		zi = z[k, s, d] + gates[r + k, s, t]
		zf = z[n + k, s, d] + gates[r + n + k, s, t]
		zg = z[2n + k, s, d] + gates[r + 2n + k, s, t]
		zo = z[3n + k, s, d] + gates[r + 3n + k, s, t]
		cell = NNlib.sigmoid(zf) * c[k, s, d] + NNlib.sigmoid(zi) * tanh(zg)
		hidden = NNlib.sigmoid(zo) * tanh(cell)
		c[k, s, d] = cell
		h[k, s, d] = hidden
		y[(d - 1) * n + k, s, t] = hidden
	end
end

function (layer::BidirectionalLSTM)(x::Array{Float32, 4})
	width, height, _, batch = size(x)
	# one sequence, a line of text: its steps, too small for the matrix library, in Seshat's own loop
	!layer.vertical && height * batch == 1 && return single_lstm(layer, x)
	# many: the sequences along the first dimension, the columns of the images as they are for a vertical layer, their
	# rows, transposed, for a horizontal one
	layer.vertical && return lstm_columns(layer, x)
	permutedims(lstm_columns(layer, permutedims(x, (2, 1, 3, 4))), (2, 1, 3, 4))
end

function single_lstm(layer::BidirectionalLSTM, x::Array{Float32, 4})
	n = size(layer.forward.recurrent, 2)
	y = Array{Float32, 4}(undef, size(x, 1), 1, 2n, 1)
	sequence = permutedims(x[:, 1, :, 1])
	# the two directions are independent: the backward one runs on another thread when Julia has one
	task = Threads.@spawn run(layer.backward, sequence; backward = true)
	y[:, 1, 1:n, 1] = permutedims(run(layer.forward, sequence))
	y[:, 1, n + 1:2n, 1] = permutedims(fetch(task)::Matrix{Float32})  # a task's result is of a type Julia does not infer
	y
end

"""
`layer` run over each column of each image `x` (sequences, steps, channels, images), the output of the same size with
the forward hidden states followed by the backward ones as its channels. The products of the inputs with the input
weights of both directions, for every step, are one product; then the columns are taken a step at a time together,
those of a thread, each step one product of their hidden states with the recurrent weights, as PyTorch takes the
sequences of a batch.
"""
function lstm_columns(layer::BidirectionalLSTM, x::Array{Float32, 4}, lengths::Union{Nothing, Vector{Int}} = nothing)
	sequences, steps, channels, batch = size(x)
	n = size(layer.forward.recurrent, 2)
	input = vcat(layer.forward.input, layer.backward.input)
	bias = vcat(layer.forward.bias, layer.backward.bias)
	# zeros after the end of each sequence of its own length
	y = lengths === nothing ? Array{Float32, 4}(undef, sequences, steps, 2n, batch) : zeros(Float32, sequences, steps, 2n, batch)
	parts = collect(Iterators.partition(1:sequences, cld(sequences, Threads.nthreads())))
	for b in 1:batch
		image = batch == 1 ? x : x[:, :, :, b]
		gates = reshape(reshape(image, sequences * steps, channels) * transpose(input), sequences, steps, 8n)
		gates .+= reshape(bias, 1, 1, 8n)
		Threads.@threads for (part, backward) in collect(Iterators.product(parts, (false, true)))
			run_columns!(y, b, backward ? layer.backward : layer.forward, gates, backward ? 4n : 0, backward ? n : 0, part, backward,
				lengths)
		end
	end
	y
end

"""
The hidden states of `direction` over the columns `part` of image `b`, written into the channels after `offset` of `y`,
from `gates` (sequences, steps, gates), the input's products with the input weights and the bias, those of `direction`
after `gate_offset`; read from the last step when `backward`. With `lengths`, each sequence has its own, the
steps after it left as they are, and read backward from its own last step.
"""
function run_columns!(y::Array{Float32, 4}, b::Int, direction::LSTMDirection, gates::Array{Float32, 3}, gate_offset::Int,
		offset::Int, part::UnitRange{Int}, backward::Bool, lengths::Union{Nothing, Vector{Int}} = nothing)
	lengths === nothing || return run_lines!(y, b, direction, gates, gate_offset, offset, part, backward, lengths)
	n, steps, m, before = size(direction.recurrent, 2), size(gates, 2), length(part), first(part) - 1
	h, c, z = zeros(Float32, m, n), zeros(Float32, m, n), Matrix{Float32}(undef, m, 4n)
	recurrent = transpose(direction.recurrent)
	for s in 1:steps
		t = backward ? steps + 1 - s : s
		LinearAlgebra.mul!(z, h, recurrent)
		@inbounds for k in 1:n
			@simd for j in 1:m
				q = before + j
				i = NNlib.sigmoid(z[j, k] + gates[q, t, gate_offset + k])
				f = NNlib.sigmoid(z[j, n + k] + gates[q, t, gate_offset + n + k])
				# NNlib's tanh_fast, within 4 units of the last place of Julia's tanh and 14 times as fast, as the
				# sequences of a step are many; PyTorch's tanh is not Julia's either
				g = NNlib.tanh_fast(z[j, 2n + k] + gates[q, t, gate_offset + 2n + k])
				o = NNlib.sigmoid(z[j, 3n + k] + gates[q, t, gate_offset + 3n + k])
				cell = f * c[j, k] + i * g
				c[j, k] = cell
				hidden = o * NNlib.tanh_fast(cell)
				h[j, k] = hidden
				y[q, t, offset + k, b] = hidden
			end
		end
	end
	nothing
end

"""
[`run_columns!`](@ref) on sequences each of its own length, `lengths`. The gates of each sequence are first laid out
from its first step to its last, read from its own end when `backward`, so that at every step all the sequences read
the same place and the loop over them is one the compiler turns into vector instructions; a sequence past its end
keeps its state, and its outputs there are not written.
"""
function run_lines!(y::Array{Float32, 4}, b::Int, direction::LSTMDirection, gates::Array{Float32, 3}, gate_offset::Int,
		offset::Int, part::UnitRange{Int}, backward::Bool, lengths::Vector{Int})
	n, m, before = size(direction.recurrent, 2), length(part), first(part) - 1
	ends = lengths[part]
	steps = maximum(ends)
	source = zeros(Float32, m, steps, 4n)
	@inbounds for k in 1:4n, j in 1:m
		len = ends[j]
		for s in 1:len
			source[j, s, k] = gates[before + j, backward ? len + 1 - s : s, gate_offset + k]
		end
	end
	out = Array{Float32, 3}(undef, m, steps, n)
	step_lines!(out, source, direction.recurrent, ends)
	@inbounds for k in 1:n, j in 1:m
		len = ends[j]
		for s in 1:len
			y[before + j, backward ? len + 1 - s : s, offset + k, b] = out[j, s, k]
		end
	end
	nothing
end

"""
The hidden states `out` (sequences, steps, hidden) of an LSTM of recurrent weights `recurrent` over the gates `source`
(sequences, steps, 4 × hidden), each sequence of its own length in `ends`, all taken a step at a time together.
"""
function step_lines!(out::Array{Float32, 3}, source::Array{Float32, 3}, recurrent::Matrix{Float32}, ends::Vector{Int})
	m, steps, _ = size(source)
	n = size(recurrent, 2)
	h, c, z = zeros(Float32, m, n), zeros(Float32, m, n), Matrix{Float32}(undef, m, 4n)
	weights = transpose(recurrent)
	for s in 1:steps
		LinearAlgebra.mul!(z, h, weights)
		@inbounds for k in 1:n
			@simd for j in 1:m
				i = NNlib.sigmoid(z[j, k] + source[j, s, k])
				f = NNlib.sigmoid(z[j, n + k] + source[j, s, n + k])
				g = NNlib.tanh_fast(z[j, 2n + k] + source[j, s, 2n + k])
				o = NNlib.sigmoid(z[j, 3n + k] + source[j, s, 3n + k])
				cell = f * c[j, k] + i * g
				hidden = o * NNlib.tanh_fast(cell)
				running = s <= ends[j]
				c[j, k] = ifelse(running, cell, c[j, k])
				h[j, k] = ifelse(running, hidden, h[j, k])
				out[j, s, k] = hidden
			end
		end
	end
	nothing
end

"""
`layer`, along the lines, run over the lines of `x` (steps, lines, channels, 1), one below the other, each of its own
length in `lengths`: the lines read together, a step at a time.
"""
lstm_lines(layer::BidirectionalLSTM, x::Array{Float32, 4}, lengths::Vector{Int}) =
	permutedims(lstm_columns(layer, permutedims(x, (2, 1, 3, 4)), lengths), (2, 1, 3, 4))

# on a device ([`lstm_sequences`](@ref))
lstm_lines(layer::BidirectionalLSTM, x::AbstractArray{<:Real, 4}, lengths::Vector{Int}) =
	lstm_sequences(layer, x, lengths; across = true)

"""
	Dropout

Kraken's dropout layer (VGSL `Do`): in training, each value (`dim` 1) or each channel of each image (`dim` 2, as
PyTorch's `Dropout2d`) is set to 0 with probability `p`, and the others are scaled by 1 / (1 - p); outside training it
passes its input on.
"""
struct Dropout
	p::Float64
	dim::Int
end

(layer::Dropout)(x::AbstractArray{<:Real, 4}) = x

"""
	Linear

Kraken's output layer (VGSL `O`): a linear map of the channels at each position, `weight` (outputs, inputs), in arrays
of types `M` and `V`.
"""
struct Linear{M <: AbstractMatrix, V <: AbstractVector}
	weight::M
	bias::V
	Linear{M, V}(weight, bias) where {M, V} = new{M, V}(weight, bias)
end

function Linear(weight::AbstractMatrix, bias::AbstractVector)
	w, b = layer_storage(weight), layer_storage(bias)
	Linear{typeof(w), typeof(b)}(w, b)
end

function (layer::Linear)(x::AbstractArray{<:Real, 4})
	width, height, channels, batch = size(x)
	y = layer.weight * reshape(permutedims(x, (3, 1, 2, 4)), channels, :) .+ layer.bias
	permutedims(reshape(y, :, width, height, batch), (2, 3, 1, 4))
end

"""An array `layer` holds, of the kind of all of its arrays, or `nothing` for a layer that holds none."""
layer_array(layer) = nothing
layer_array(layer::Union{Convolution, GroupNorm, Linear}) = layer.weight
layer_array(layer::BidirectionalLSTM) = layer.forward.input

"""Whether `layer` holds its arrays in the CPU's memory, or none."""
layer_on_host(layer) = (a = layer_array(layer); a === nothing || host_array(a))

"""`x` moved to the kind of the arrays of `layer` ([`as_kind_of`](@ref)): `x` itself when they are of one kind, or the layer holds none."""
to_layer(layer, x::AbstractArray) = (a = layer_array(layer); a === nothing ? x : as_kind_of(a, x))

"""`x` in the CPU's memory: itself when it is there, else copied back ([`to_host`](@ref))."""
on_host(x::AbstractArray) = host_array(x) ? x : to_host(x)
