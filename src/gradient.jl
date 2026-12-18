# Ported in part from PyTorch 2.14, Copyright Facebook, Inc. and the PyTorch contributors, BSD 3-Clause License: see NOTICE.md.
# The loss of Kraken 7.2's training of a recognition model and its gradient: the lines of a batch run through the network
# as Kraken runs a batch (each line padded to the widest, and cut to its own length where an LSTM packs the sequences),
# the CTC loss on the log-softmax of the output summed over the lines, both as PyTorch computes them on the CPU, and the
# gradient of every weight of the network, by Seshat's own backward pass (backward.jl) or by automatic
# differentiation through DifferentiationInterface, the LSTMs' by backpropagation through time written here, in a rule
# for Enzyme (and for Mooncake in its extension). In evaluation mode dropout is left out; in training its masks are drawn from a seed for each line, so that
# the gradient's pass through the network draws the same.

"""
	encode(model, text) -> Vector{Int}

The labels of `text` in the codec of `model`, as Kraken's codec encodes a training text: at each place the longest
text of the codec of more than one character that starts there, else the character alone. A character the codec does
not have is an error. For a model with a token separator ([`token_separator`](@ref)), the label of each token.
"""
function encode(model::AbstractRecogniser, text::AbstractString)
	labels = Dict(code => label - 1 for (label, code) in enumerate(Seshat.labels(model)) if !isempty(code))
	separator = token_separator(model)
	separator === nothing || return [get(() -> throw(ArgumentError("The token $(repr(token)) of $(repr(text)) is not in the codec of the model.")),
		labels, token) for token in text_tokens(text, separator)]
	longer = sort([code for code in keys(labels) if length(code) > 1]; by = length, rev = true)
	out = Int[]
	i = firstindex(text)
	while i <= lastindex(text)
		rest = SubString(text, i)
		k = findfirst(code -> startswith(rest, code), longer)
		if k === nothing
			c = string(text[i])
			haskey(labels, c) || throw(ArgumentError("The character $(repr(c)) of $(repr(text)) is not in the codec of the model."))
			push!(out, labels[c])
			i = nextind(text, i)
		else
			push!(out, labels[longer[k]])
			i += ncodeunits(longer[k])
		end
	end
	out
end

"""
The negative log-likelihood of the labels `targets` (counted from 1, the blank 0 left out) under the log-probabilities
`lp` (labels, steps), and the log of the forward variables (2 × targets + 1, steps), as PyTorch's ctc_loss computes
them on the CPU in single precision.
"""
function ctc_forward(lp::AbstractMatrix{Float32}, targets::AbstractVector{Int})
	steps, n = size(lp, 2), length(targets)
	# the label of position s (from 0) of the targets with blanks between them and at both ends
	prime(s) = iseven(s) ? 0 : targets[s ÷ 2 + 1]
	la = fill(-Inf32, 2n + 1, steps)
	la[1, 1] = lp[1, 1]
	n > 0 && (la[2, 1] = lp[targets[1] + 1, 1])
	@inbounds for t in 2:steps, s in 0:2n
		current = prime(s)
		la1 = la[s + 1, t - 1]
		lamax = la1
		la2 = -Inf32
		if s > 0
			la2 = la[s, t - 1]
			la2 > lamax && (lamax = la2)
		end
		la3 = -Inf32
		if s > 1 && prime(s - 2) != current
			la3 = la[s - 1, t - 1]
			la3 > lamax && (lamax = la3)
		end
		lamax == -Inf32 && (lamax = 0f0)
		la[s + 1, t] = log(exp(la1 - lamax) + exp(la2 - lamax) + exp(la3 - lamax)) + lamax + lp[current + 1, t]
	end
	n == 0 && return -la[1, steps], la
	l1, l2 = la[2n + 1, steps], la[2n, steps]
	m = max(l1, l2)
	m == -Inf32 && (m = 0f0)
	-(log(exp(l1 - m) + exp(l2 - m)) + m), la
end

"""
The gradient of the negative log-likelihood `nll` with respect to `lp` (labels, steps), from the forward variables `la`,
as PyTorch's ctc_loss_backward computes it on the CPU: the backward variables, then for each step and label the
probability less the posterior of the label, which is the gradient with respect to the logits under a log-softmax.
"""
function ctc_backward(lp::AbstractMatrix{Float32}, targets::AbstractVector{Int}, nll::Float32, la::Matrix{Float32})
	labels, steps = size(lp)
	n = length(targets)
	prime(s) = iseven(s) ? 0 : targets[s ÷ 2 + 1]
	lb = fill(-Inf32, 2n + 1, steps)
	# the log of the sum of alpha × beta over the positions of each label
	lcab = fill(-Inf32, labels, steps)
	lb[2n + 1, steps] = lp[1, steps]
	lcab[1, steps] = la[2n + 1, steps] + lb[2n + 1, steps]
	if n > 0
		current = prime(2n - 1)
		lb[2n, steps] = lp[current + 1, steps]
		lcab[current + 1, steps] = la[2n, steps] + lb[2n, steps]
	end
	@inbounds for t in steps - 1:-1:1, s in 2n:-1:0
		current = prime(s)
		lb1 = lb[s + 1, t + 1]
		lbmax = lb1
		lb2 = -Inf32
		if s < 2n
			lb2 = lb[s + 2, t + 1]
			lb2 > lbmax && (lbmax = lb2)
		end
		lb3 = -Inf32
		if s < 2n - 1 && prime(s + 2) != current
			lb3 = lb[s + 3, t + 1]
			lb3 > lbmax && (lbmax = lb3)
		end
		lbmax == -Inf32 && (lbmax = 0f0)
		lb[s + 1, t] = log(exp(lb1 - lbmax) + exp(lb2 - lbmax) + exp(lb3 - lbmax)) + lbmax + lp[current + 1, t]
		alpha_beta = la[s + 1, t] + lb[s + 1, t]
		previous = lcab[current + 1, t]
		if previous == -Inf32
			lcab[current + 1, t] = alpha_beta
		else
			m = max(previous, alpha_beta)
			lcab[current + 1, t] = log(exp(previous - m) + exp(alpha_beta - m)) + m
		end
	end
	@. exp(lp) - exp(lcab + nll - lp)
end

"""
The CTC loss of a line, and its gradient with respect to the `logits` (labels, steps) of the network, through the
log-softmax, as Kraken's training computes them with PyTorch (`zero_infinity`: a line whose targets cannot be aligned
has a loss and a gradient of 0).
"""
function ctc_loss_and_gradient(logits::AbstractMatrix{Float32}, targets::AbstractVector{Int})
	lp = NNlib.logsoftmax(logits; dims = 1)
	nll, la = ctc_forward(lp, targets)
	isinf(nll) && return 0f0, zero(logits)
	g = ctc_backward(lp, targets, nll, la)
	# PyTorch's log-softmax backward: the gradient less the probabilities times its sum at each step
	nll, g .- exp.(lp) .* sum(g; dims = 1)
end

"""The length of a sequence of `len` steps after `layer`, as Kraken's layers pass it on, and the input `x` it runs on."""
sequence_length(layer::Convolution, x, y, len) =
	max(1, floor(Int, (len + 2layer.pad[1] - (size(layer.weight, 1) - 1) - 1) / layer.stride[1] + 1))
sequence_length(layer::MaxPool, x, y, len) = floor(Int, (len - (layer.window[1] - 1) - 1) / layer.stride[1] + 1)
sequence_length(layer::Reshape, x, y, len) = trunc(Int, Float32(len) * Float32(size(x, 1) / size(y, 1)))
sequence_length(layer, x, y, len) = len

"""
The hidden states `out` (hidden, time) of `direction` over the sequence `x` (inputs, time), read from the end when
`backward`: the same values as `run`. With them, what the backward pass needs, step by step (the first step is the
first read): the hidden states `h` and the cell states `c` (hidden, steps + 1), before each step and after the last,
and the activations of the gates `a` (4 × hidden, steps), in PyTorch's order (input, forget, cell, output).
"""
function states(direction::LSTMDirection, x::AbstractMatrix{Float32}, backward::Bool)
	n, steps = size(direction.recurrent, 2), size(x, 2)
	gates = direction.input * x .+ direction.bias
	recurrent = direction.recurrent
	h = zeros(Float32, n, steps + 1)
	c = zeros(Float32, n, steps + 1)
	z = zeros(Float32, 4n, steps)
	a = Matrix{Float32}(undef, 4n, steps)
	out = Matrix{Float32}(undef, n, steps)
	for s in 1:steps
		t = backward ? steps - s + 1 : s
		@inbounds for j in 1:n
			hj = h[j, s]
			@simd for i in 1:4n
				z[i, s] += recurrent[i, j] * hj
			end
		end
		@inbounds for k in 1:n
			i = NNlib.sigmoid(z[k, s] + gates[k, t])
			f = NNlib.sigmoid(z[n + k, s] + gates[n + k, t])
			g = tanh(z[2n + k, s] + gates[2n + k, t])
			o = NNlib.sigmoid(z[3n + k, s] + gates[3n + k, t])
			a[k, s], a[n + k, s], a[2n + k, s], a[3n + k, s] = i, f, g, o
			c[k, s + 1] = f * c[k, s] + i * g
			h[k, s + 1] = o * tanh(c[k, s + 1])
			out[k, t] = h[k, s + 1]
		end
	end
	out, h, c, a
end

"""
Backpropagation through time of `direction` over `x`, read from the end when `backward`, from the states `h`, `c` and
`a` of [`states`](@ref) and `dout` (hidden, time), the gradient with respect to its hidden states: the gradients of the
weights are added to those in `grad` (an `LSTMDirection`), and the gradient with respect to `x` is returned. The
steps run from the last read to the first; the products over the whole sequence are BLAS's.
"""
function states_backward!(grad::LSTMDirection, direction::LSTMDirection, x::AbstractMatrix{Float32}, backward::Bool,
		h::Matrix{Float32}, c::Matrix{Float32}, a::Matrix{Float32}, dout::AbstractMatrix{Float32})
	n, steps = size(direction.recurrent, 2), size(x, 2)
	# the gradient with respect to the gates before their activations, by step (`da`) and by time (`dgates`)
	da = Matrix{Float32}(undef, 4n, steps)
	dgates = Matrix{Float32}(undef, 4n, steps)
	# the gradients with respect to the hidden and cell states carried from the step after
	dh = zeros(Float32, n)
	dc = zeros(Float32, n)
	for s in steps:-1:1
		t = backward ? steps - s + 1 : s
		@inbounds for k in 1:n
			i, f, g, o = a[k, s], a[n + k, s], a[2n + k, s], a[3n + k, s]
			tc = tanh(c[k, s + 1])
			dhk = dh[k] + dout[k, t]
			dck = dc[k] + dhk * o * (1f0 - tc * tc)
			da[k, s] = dck * g * i * (1f0 - i)
			da[n + k, s] = dck * c[k, s] * f * (1f0 - f)
			da[2n + k, s] = dck * i * (1f0 - g * g)
			da[3n + k, s] = dhk * tc * o * (1f0 - o)
			dc[k] = dck * f
		end
		@inbounds for k in 1:4n
			dgates[k, t] = da[k, s]
		end
		# the hidden state before this step went into the recurrent product
		LinearAlgebra.mul!(dh, transpose(direction.recurrent), view(da, :, s))
	end
	LinearAlgebra.mul!(grad.recurrent, da, transpose(view(h, :, 1:steps)), 1f0, 1f0)
	LinearAlgebra.mul!(grad.input, dgates, transpose(x), 1f0, 1f0)
	@inbounds for t in 1:steps, k in 1:4n
		grad.bias[k] += dgates[k, t]
	end
	transpose(direction.input) * dgates
end

"""
A bidirectional LSTM along the width, every row of every image one after the other: its output (width, height,
2 × hidden, images) and, for each row, the row and the states of each direction that its backward pass needs.
"""
function lstm_forward(layer::BidirectionalLSTM, x::Array{Float32, 4})
	width, height, _, batch = size(x)
	n = size(layer.forward.recurrent, 2)
	y = Array{Float32, 4}(undef, width, height, 2n, batch)
	saved = Tuple{Matrix{Float32}, NTuple{3, Matrix{Float32}}, NTuple{3, Matrix{Float32}}}[]
	for b in 1:batch, r in 1:height
		row = permutedims(x[:, r, :, b])
		forward, fh, fc, fa = states(layer.forward, row, false)
		backward, bh, bc, ba = states(layer.backward, row, true)
		y[:, r, 1:n, b] = permutedims(forward)
		y[:, r, n + 1:2n, b] = permutedims(backward)
		push!(saved, (row, (fh, fc, fa), (bh, bc, ba)))
	end
	y, saved
end

"""
The backward pass of [`lstm_forward`](@ref) on `x` of `channels` channels, from what it `saved` and `dy`, the gradient
with respect to its output: the gradients of the weights of `layer` added to those of `grad` (a `BidirectionalLSTM`),
and the gradient with respect to `x` returned.
"""
function lstm_backward!(grad::BidirectionalLSTM, layer::BidirectionalLSTM, channels::Int, saved, dy::Array{Float32, 4})
	width, height, _, batch = size(dy)
	n = size(layer.forward.recurrent, 2)
	dx = Array{Float32, 4}(undef, width, height, channels, batch)
	k = 0
	for b in 1:batch, r in 1:height
		k += 1
		row, (fh, fc, fa), (bh, bc, ba) = saved[k]
		drow = states_backward!(grad.forward, layer.forward, row, false, fh, fc, fa, permutedims(dy[:, r, 1:n, b]))
		drow .+= states_backward!(grad.backward, layer.backward, row, true, bh, bc, ba, permutedims(dy[:, r, n + 1:2n, b]))
		dx[:, r, :, b] = permutedims(drow)
	end
	dx
end

"""
A bidirectional LSTM along the width in training, every row of every image one after the other. Its gradient is
[`lstm_backward!`](@ref)'s, by Enzyme's rule below and by Mooncake's in its extension, so that neither backend
differentiates its loops.
"""
training_lstm(layer::BidirectionalLSTM, x::Array{Float32, 4}) = first(lstm_forward(layer, x))

function Enzyme.EnzymeRules.augmented_primal(config::Enzyme.EnzymeRules.RevConfigWidth{1},
		::Enzyme.Const{typeof(training_lstm)}, ::Type{<:Enzyme.Annotation}, layer::Enzyme.Annotation{BidirectionalLSTM},
		x::Enzyme.Annotation{Array{Float32, 4}})
	y, saved = lstm_forward(layer.val, x.val)
	# the gradient with respect to the output, which Enzyme adds to before the reverse pass
	dy = zero(y)
	Enzyme.EnzymeRules.AugmentedReturn(Enzyme.EnzymeRules.needs_primal(config) ? y : nothing,
		Enzyme.EnzymeRules.needs_shadow(config) ? dy : nothing, (saved, dy, size(x.val, 3)))
end

function Enzyme.EnzymeRules.reverse(::Enzyme.EnzymeRules.RevConfigWidth{1}, ::Enzyme.Const{typeof(training_lstm)},
		::Type{<:Enzyme.Annotation}, tape, layer::Enzyme.Annotation{BidirectionalLSTM}, x::Enzyme.Annotation{Array{Float32, 4}})
	saved, dy, channels = tape
	grad = layer isa Enzyme.Const ? Enzyme.make_zero(layer.val) : layer.dval
	dx = lstm_backward!(grad, layer.val, channels, saved, dy)
	x isa Enzyme.Const || (x.dval .+= dx)
	(nothing, nothing)
end

"""
A number from 0 to 1 drawn from `seed`, the position `layer` of the dropout layer and the index `i` of the value (or
channel): SplitMix64, so that a mask needs no random state and is drawn again the same.
"""
function uniform(seed::UInt64, layer::Int, i::Int)
	x = (seed ⊻ (UInt64(layer) << 48)) + UInt64(i)
	x += 0x9e3779b97f4a7c15
	x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
	x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
	x = x ⊻ (x >> 31)
	Float32(x >> 40) * Float32(2.0^-24)
end

"""
	dropout_mask!(m, p, seed, site) -> m

`m` filled with the mask of a dropout of `p` drawn from `seed` and `site`: 0 where the draw of a value's place (its
linear index, [`uniform`](@ref)) is below `p`, 1 / (1 - p) elsewhere, PyTorch's scale in single precision. The draws
are a hash of the place, with no random state, so that the mask is the same on any device, bit for bit: a loop on the
CPU's arrays, a broadcast of the hash on a device's, which Reactant can trace.
"""
function dropout_mask!(m::AbstractArray, p::Real, seed::UInt64, site::Int)
	q, keep = Float32(p), 1.0f0 / Float32(1 - p)
	if host_array(m)
		@inbounds for j in 1:length(m)
			m[j] = uniform(seed, site, j) < q ? 0.0f0 : keep
		end
	else
		m .= ifelse.(uniform.(seed, site, places(m)) .< q, 0.0f0, keep)
	end
	m
end

# the linear index of each place of `x`, in its shape, as a range a device can broadcast over
places(x::AbstractArray) = reshape(1:length(x), size(x))

"""
`layer` on `x` in training, and the length of the line after it, `len` before it. `seed` draws the masks of dropout, the
layer `k`-th of the network; without a seed (`nothing`), the network is in evaluation mode.
"""
function training_layer(layer::Dropout, x::Array{Float32, 4}, len::Int, seed, k::Int)
	seed === nothing && return x, len
	x .* dropout_mask(layer, x, seed, k), len
end

"""
The mask of the dropout `layer`, the `k`-th of the network, on `x` with `seed`: 0 for a value dropped, 1 / (1 - p) for
one kept, by channel (`dim` 2, an array of 1 × 1 × channels × images) or by value.
"""
function dropout_mask(layer::Dropout, x::AbstractArray{Float32, 4}, seed::UInt64, k::Int)
	if !host_array(x)
		w, h, c, b = size(x)
		return dropout_mask!(layer.dim == 2 ? similar(x, 1, 1, c, b) : similar(x), layer.p, seed, k)
	end
	p = Float32(layer.p)
	# PyTorch's scale: 1 divided by 1 - p, in single precision
	keep = 1f0 / Float32(1 - layer.p)
	if layer.dim == 2
		# each channel of each image, everywhere in it
		w, h, c, b = size(x)
		return reshape([uniform(seed, k, j) < p ? 0f0 : keep for j in 1:c * b], 1, 1, c, b)
	end
	reshape([uniform(seed, k, j) < p ? 0f0 : keep for j in 1:length(x)], size(x))
end

function training_layer(layer::BidirectionalLSTM, x::Array{Float32, 4}, len::Int, seed, k::Int)
	layer.vertical && return permutedims(training_lstm(layer, permutedims(x, (2, 1, 3, 4))), (2, 1, 3, 4)), len
	# Kraken packs the sequences of a batch: the LSTM reads a line up to its own length, and nothing of the padding
	size(x, 2) == 1 || throw(ArgumentError("An LSTM along the width needs a height of 1 in training, not $(size(x, 2))."))
	training_lstm(layer, len < size(x, 1) ? x[1:len, :, :, :] : x), len
end

# Kraken's GroupNorm normalises a line of a batch over its own columns, its padding set to 0
training_layer(layer::GroupNorm, x::Array{Float32, 4}, len::Int, seed, k::Int) = first(line_normalise(layer, x, len, 1)), len

function training_layer(layer, x::Array{Float32, 4}, len::Int, seed, k::Int)
	y = layer(x)
	y, sequence_length(layer, x, y, len)
end

"""
The output of the layers `layers` (a tuple), the `k`-th of the network first, on `x`, a line of `len` columns padded to
the width of its batch, with the dropout of `seed`.
"""
network(::Tuple{}, x, len, seed, k) = x, len

function network(layers::Tuple, x, len, seed, k)
	y, len = training_layer(first(layers), x, len, seed, k)
	network(Base.tail(layers), y, len, seed, k + 1)
end

"""
The logits (labels, steps) of the line `x` of `len` columns (padded), and the number of steps of the line, in training
with the dropout of `seed`, in evaluation mode without one.
"""
function training_logits(layers::Tuple, x::Array{Float32, 4}, len::Int, seed = nothing)
	y, steps = network(layers, x, len, seed, 1)
	permutedims(y[1:steps, 1, :, 1]), steps
end

"""The sum of the logits of the line times `weights`, whose gradient with respect to the network is that of the loss."""
function weighted_logits(layers::Tuple, x::Array{Float32, 4}, len::Int, seed, weights::Matrix{Float32})
	logits, _ = training_logits(layers, x, len, seed)
	LinearAlgebra.dot(logits, weights)
end

"""
The number of columns of a line as `network_input` gives it: a matrix (height, width) of a model in Kraken's format, or
an array (width, height, bands) of a model in colour, as PP-OCRv6.
"""
input_width(line::AbstractMatrix) = size(line, 2)
input_width(line::AbstractArray{<:Real, 3}) = size(line, 1)

"""
The line `line` (from `network_input`) padded with zeros to `width` columns, and below to `height` rows, as the network
takes it (width, height, bands, 1).
"""
function padded_line(line::AbstractMatrix, width::Int, height::Int = size(line, 1))
	x = zeros(Float32, width, height, 1, 1)
	x[1:size(line, 2), 1:size(line, 1), 1, 1] = permutedims(line)
	x
end

function padded_line(line::AbstractArray{<:Real, 3}, width::Int)
	x = zeros(Float32, width, size(line, 2), size(line, 3), 1)
	x[1:size(line, 1), :, :, 1] = line
	x
end

"""
The lines (from `network_input`) padded with zeros to the widest, as Kraken pads a batch, and lines of different
heights, as a PyLaia model that reads each line at its own height has them, below to the highest, as PyLaia pads a
batch; each (width, height, bands, 1).
"""
function padded_lines(lines::AbstractVector)
	width = maximum(input_width(line) for line in lines)
	all(line -> line isa AbstractMatrix, lines) || return [padded_line(line, width) for line in lines]
	height = maximum(size(line, 1) for line in lines)
	[padded_line(line, width, height) for line in lines]
end

"""The gradients `b` added to the gradients `a`, weight by weight (in layers, or tuples of layers)."""
function add!(a, b)
	if a isa Array{Float32}
		a .+= b
	elseif a isa Union{Tuple, AbstractVector}
		# a tuple of layers, or a vector of blocks
		foreach(add!, a, b)
	elseif !(a isa Number || a isa Symbol)
		for f in fieldnames(typeof(a))
			add!(getfield(a, f), getfield(b, f))
		end
	end
	a
end

"""
The gradient `a` (in layers, or tuples of layers) set to zero, weight by weight, to be used again: a line differentiated by
the backward pass written by hand adds its gradient to it ([`backpropagation`](@ref)), as to one of
`Enzyme.make_zero`.
"""
function zero_gradient!(a)
	if a isa AbstractArray{<:AbstractFloat}
		fill!(a, zero(eltype(a)))
	elseif a isa Union{Tuple, AbstractArray}
		foreach(zero_gradient!, a)
	elseif !(a isa Number || a isa Symbol)
		foreach(f -> zero_gradient!(getfield(a, f)), fieldnames(typeof(a)))
	end
	a
end

"""
The arrays of a line's backward pass written by hand, used again from line to line: `kept`, one for each array the
forward pass keeps for the backward pass, in the order it asks for them ([`kept_array`](@ref)), and `passed`, four for
the gradients the backward pass passes from layer to layer ([`passed_array`](@ref)), each as large as the largest asked
for. A layer that does not use them allocates its arrays as before.
"""
mutable struct TrainingWorkspace
	kept::Vector{Vector{Float32}}
	next::Int
	passed::Vector{Vector{Float32}}
end

TrainingWorkspace() = TrainingWorkspace(Vector{Float32}[], 1, [Float32[] for _ in 1:4])

"""
An array of size `dims` in `memory`, grown when it is too small, its values those `memory` had: the array lives as long as
`memory` does and does not grow.
"""
function array_in!(memory::Vector{Float32}, dims::Dims)
	n = prod(dims)
	length(memory) < n && resize!(memory, n)
	unsafe_wrap(Array, pointer(memory), dims)
end

"""
The next array of size `dims` the forward pass keeps for the backward pass, in `workspace`, which the line's next pass
uses again; a new array without one (`nothing`). Its values are those it had.
"""
function kept_array(workspace::TrainingWorkspace, dims::Dims)
	k = workspace.next
	workspace.next += 1
	k > length(workspace.kept) && push!(workspace.kept, Float32[])
	array_in!(workspace.kept[k], dims)
end

kept_array(::Nothing, dims::Dims) = Array{Float32}(undef, dims)

"""
The `i`-th array of size `dims` for a gradient passed from layer to layer, in `workspace`: each asked for again
when the gradient it held is no longer needed. A new array without one (`nothing`). Its values are those it had.
"""
function passed_array(workspace::TrainingWorkspace, i::Int, dims::Dims)
	while length(workspace.passed) < i
		push!(workspace.passed, Float32[])
	end
	array_in!(workspace.passed[i], dims)
end

passed_array(::Nothing, i::Int, dims::Dims) = Array{Float32}(undef, dims)

function check_batch(model::AbstractRecogniser, lines, texts)
	length(lines) == length(texts) || throw(ArgumentError("$(length(lines)) lines for $(length(texts)) texts"))
	isempty(lines) && throw(ArgumentError("No lines to compute the loss on."))
end

"""
Whether `backend` differentiates every layer of `layers`: group normalisation only by Seshat's own backward pass,
since its moments are PyTorch's sums, in an order of PyTorch's, which no automatic differentiation is given a rule for;
and PP-OCRv6 and PyLaia's models only by Seshat's own too, whose forward passes fold their batch normalisations into
their convolutions.
"""
function check_backend(layers, backend::ADTypes.AbstractADType)
	backend isa ADTypes.NoAutoDiff || !any(layer -> layer isa GroupNorm, layers) ||
		throw(ArgumentError("A model with group normalisation is trained with Seshat's own backward pass, backend = NoAutoDiff()."))
	backend isa ADTypes.NoAutoDiff || !any(layer -> layer isa PPOCRBody, layers) ||
		throw(ArgumentError("PP-OCRv6 is trained with Seshat's own backward pass, backend = NoAutoDiff()."))
	backend isa ADTypes.NoAutoDiff || !any(layer -> layer isa PyLaiaConvolution, layers) ||
		throw(ArgumentError("A PyLaia model is trained with Seshat's own backward pass, backend = NoAutoDiff()."))
end

"""
	ctc_loss(model, lines, texts) -> Float32

The loss of Kraken's training of `model` on the batch of `lines` (prepared line images, height × width, as
`network_input` makes them, as `prepare_line` for a model in Kraken's format; width × height × 3 for PP-OCRv6) and their transcriptions `texts`: the CTC loss of each line on the log-softmax of the
network's output, summed over the lines, as Kraken 7.2 computes it with PyTorch on a batch padded to its widest line,
the network in evaluation mode (without dropout). A line whose text cannot be aligned with its output adds 0.
"""
function ctc_loss(model::AbstractRecogniser, lines::AbstractVector{<:AbstractArray{<:Real}}, texts::AbstractVector{<:AbstractString})
	check_batch(model, lines, texts)
	layers = Tuple(network_layers(model))
	xs = padded_lines(lines)
	losses = zeros(Float32, length(lines))
	Threads.@threads :dynamic for i in eachindex(lines)
		logits, _ = training_logits(layers, xs[i], input_width(lines[i]))
		losses[i] = first(ctc_loss_and_gradient(logits, encode(model, texts[i])))
	end
	sum(losses)
end

"""
	ctc_gradient(model, lines, texts; backend = NoAutoDiff()) -> (loss, gradients)

The loss of [`ctc_loss`](@ref) and its gradient with respect to every weight of `model`: `gradients` has one entry for
each of the layers of `model` (`network_layers`), of the same type, holding in place of each weight its gradient (a layer without weights is
itself). The gradient of the network is computed, the lines on Julia's threads, by `backend`: `NoAutoDiff()`,
Seshat's own backward pass, written by hand for every layer; or an automatic differentiation, through
DifferentiationInterface: `AutoEnzyme()` (Enzyme) or `AutoMooncake()` (with Mooncake loaded).
"""
function ctc_gradient(model::AbstractRecogniser, lines::AbstractVector{<:AbstractArray{<:Real}}, texts::AbstractVector{<:AbstractString};
		backend::ADTypes.AbstractADType = ADTypes.NoAutoDiff())
	check_batch(model, lines, texts)
	layers = Tuple(network_layers(model))
	check_backend(layers, backend)
	loss, total = batch_gradient(layers, padded_lines(lines), [input_width(line) for line in lines], [encode(model, t) for t in texts],
		fill(nothing, length(lines)); backend)
	loss, collect(Any, total)
end

"""
The gradient `g` that a backend gives of `x` (layers, or a tuple of them), in the form of `x`: each weight replaced
by its gradient, the rest of `x` kept. Enzyme gives it in that form; Mooncake's tangents are read in its extension
as named tuples, with `nothing` for no gradient.
"""
function as_layers(x, g)
	g isa typeof(x) && return g
	x isa Union{Number, Symbol} && return x
	g === nothing && return Enzyme.make_zero(x)
	x isa Array && return convert(typeof(x), g)
	x isa Tuple && return map(as_layers, x, Tuple(g))
	g isa NamedTuple && return typeof(x)((as_layers(getfield(x, f), getfield(g, f)) for f in fieldnames(typeof(x)))...)
	throw(ArgumentError("A gradient of $(typeof(g)) for $(typeof(x)) cannot be read as $(typeof(x))."))
end

"""
The CTC loss of one line, `x` of `len` columns (padded) with the labels `target` and the dropout of `seed`, and its
gradient with respect to `layers`, in the form of `layers`, times `scale`. With `NoAutoDiff()`, by Seshat's own backward pass
([`backpropagation`](@ref)), of the layers from the `first_trained`-th on, the others' left at zero; otherwise, of
every layer, by `backend` through DifferentiationInterface, as the gradient of
`weighted_logits`, whose preparation is made under `preparing`, one line at a time, since not every backend prepares
safely on several threads at once.
"""
function line_gradient(backend::ADTypes.AbstractADType, preparing::ReentrantLock, layers::Tuple, x, len, seed, target,
		first_trained::Int, scale::Float32 = 1.0f0)
	logits, _ = training_logits(layers, x, len, seed)
	loss, weights = ctc_loss_and_gradient(logits, target)
	weights .*= scale
	DI = DifferentiationInterface
	contexts = (DI.Constant(x), DI.Constant(len), DI.Constant(seed), DI.Constant(weights))
	prep = lock(() -> DI.prepare_gradient(weighted_logits, backend, layers, contexts...), preparing)
	loss, as_layers(layers, DI.gradient(weighted_logits, prep, backend, layers, contexts...))
end

# by the backward pass written by hand: each layer prepared once for the batch, the gradient made whole once for it
line_gradient(::ADTypes.NoAutoDiff, preparing::ReentrantLock, layers::Tuple, x, len, seed, target, first_trained::Int,
	scale::Float32 = 1.0f0; prepared = map(prepare_layer, layers), guide_scale::Float32 = 0.0f0, grads = Enzyme.make_zero(layers),
	workspace = nothing) =
	backpropagation(layers, x, len, seed, target, first_trained, scale; prepared, finish = false, guide_scale, grads, workspace)

"""
The number of lines of `width` columns (padded) to differentiate at a time: one for each of Julia's threads, but no more than
`at_most`, nor than half of the computer's memory holds, at about 350 kB a column of a line (as CATMuS Medieval takes in
training: some 0.75 GB a line of 2,000 columns), and at least one. (The memory free is not a measure of what can be
used: macOS counts the memory it can take back as used.)
"""
group_size(width::Integer, at_most::Integer = Threads.nthreads()) =
	clamp(Int(Sys.total_memory() ÷ 2 ÷ (350_000 * max(width, 1))), 1, max(1, min(at_most, Threads.nthreads())))

"""Whether the products of matrices of the session are OpenBLAS's, as Julia's own library or one Seshat did not load in its place."""
function openblas_products()
	library = LinearAlgebra.BLAS.lbt_find_backing_library("sgemm_", :ilp64)
	library !== nothing && occursin("openblas", lowercase(basename(library.libname)))
end

"""
`f()`, with OpenBLAS on one thread when it is the library of the products of matrices and `lines`, more than one, are
differentiated at the same time, its threads restored after. OpenBLAS keeps one pool of threads for the whole session:
each line waiting for its part of a product keeps its core busy, and with as many lines as cores the pool's threads
wait for a core, where one thread a line computes its own products.
"""
function one_openblas_thread(f, lines::Integer)
	(lines > 1 && openblas_products()) || return f()
	threads = LinearAlgebra.BLAS.get_num_threads()
	threads == 1 && return f()
	LinearAlgebra.BLAS.set_num_threads(1)
	try
		return f()
	finally
		LinearAlgebra.BLAS.set_num_threads(threads)
	end
end

"""
The loss summed over the lines `xs` (padded, of `lens` columns) with the labels `targets`, and its gradient with respect
to `layers` (a tuple, of the same layers) by `backend` ([`line_gradient`](@ref)), each line's gradient times its
number in `scales` (by default 1, the gradient of the sum) and with the dropout of its
seed in `seeds` (`nothing` for none), on Julia's threads, in groups of [`group_size`](@ref) lines, at most `lines_at_once`, with OpenBLAS on one thread while they are more than one
([`one_openblas_thread`](@ref)). The gradients of the lines are added in their
order, so that the result does not depend on the threads nor on which line is done first. With Enzyme, the garbage
collector is off while a group is differentiated and collects after it: Enzyme 0.13's code for the network does not
always keep the arrays it passes from layer to layer alive for the collector, which then frees them in use (on Julia
1.12 and 1.13), so a collection during its pass can crash Julia. A group's memory is that of its lines, whatever the
size of the batch. By the backward pass written by hand, what a layer can compute once for the batch is computed once
([`prepare_layer`](@ref)), and the sum of the lines' gradients made whole once ([`finish_gradient!`](@ref)); and the
loss of a decoder of guided training, when the first layer has one, is added with each line's number in `guide_scales`;
each line's gradient goes to a gradient of `buffers`, one for each line of a group, set to zero
([`zero_gradient!`](@ref)), and its pass uses the arrays of a [`TrainingWorkspace`](@ref) of `workspaces`, one for each line
of a group too, both kept from group to group, and from batch to batch when the caller keeps them.
"""
function batch_gradient(layers::Tuple, xs, lens, targets, seeds; backend::ADTypes.AbstractADType = ADTypes.NoAutoDiff(),
		first_trained::Int = 1, scales::AbstractVector{Float32} = ones(Float32, length(xs)),
		guide_scales::AbstractVector{Float32} = zeros(Float32, length(xs)), lines_at_once::Integer = Threads.nthreads(),
		buffers::AbstractVector = typeof(layers)[], workspaces::AbstractVector{TrainingWorkspace} = TrainingWorkspace[])
	total = Enzyme.make_zero(layers)
	losses = zeros(Float32, length(xs))
	isempty(xs) && return 0f0, total
	preparing = ReentrantLock()
	enzyme = backend isa ADTypes.AutoEnzyme
	by_hand = backend isa ADTypes.NoAutoDiff
	prepared = by_hand ? map(prepare_layer, layers) : nothing
	lines = group_size(size(first(xs), 1), lines_at_once)
	by_hand && foreach(_ -> push!(buffers, Enzyme.make_zero(layers)), length(buffers) + 1:lines)
	by_hand && foreach(_ -> push!(workspaces, TrainingWorkspace()), length(workspaces) + 1:lines)
	one_openblas_thread(lines) do
		for group in Iterators.partition(eachindex(xs), lines)
			shadows = Vector{typeof(total)}(undef, length(group))
			collecting = enzyme ? GC.enable(false) : false
			try
				Threads.@threads :dynamic for j in eachindex(group)
					i = group[j]
					by_hand && zero_gradient!(buffers[j])
					losses[i], shadows[j] = by_hand ?
						line_gradient(backend, preparing, layers, xs[i], lens[i], seeds[i], targets[i], first_trained, scales[i];
							prepared, guide_scale = guide_scales[i], grads = buffers[j], workspace = workspaces[j]) :
						line_gradient(backend, preparing, layers, xs[i], lens[i], seeds[i], targets[i], first_trained, scales[i])
				end
			finally
				enzyme && GC.enable(collecting)
			end
			foreach(shadow -> add!(total, shadow), shadows)
			collecting && GC.gc(false)
		end
	end
	by_hand && foreach(finish_gradient!, total, layers)
	sum(losses), total
end
