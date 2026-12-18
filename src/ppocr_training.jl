# Ported from Kraken 7.2 (kraken/train/ppocr.py, kraken/lib/ppocr), Copyright Benjamin Kiessling, Apache License 2.0: see NOTICE.md.
# Ported in part from PyTorch 2.14, Copyright Facebook, Inc. and the PyTorch contributors, BSD 3-Clause License: see NOTICE.md.
# Fine-tuning PP-OCRv6: its network in training, as two layers, the backbone and the neck (`PPOCRBody`) and the head (a
# `Linear`), and the backward pass of the first written by hand. The forward pass is the network laid out for speed
# (`FastNetwork`), the batch normalisations folded into the convolutions before them with their running means and
# variances, which training keeps (Kraken's training updates them from each batch), and each `RepDepthwise` folded into
# one depthwise convolution; it keeps what the backward pass needs. The backward pass gives the gradient of each folded
# convolution, which is a function of the weights of the convolution and of its batch normalisations, so the gradient of
# those weights follows from it by the chain rule: of the convolution's weights, of each batch normalisation's weight
# and bias, and of the convolution of 1 by 1 of a `RepDepthwise`. The neck's Transformer blocks have dropout, as
# Kraken's, of 0.1 on the attention's probabilities, after the projection, and after each linear layer of the MLP.

"""
The backbone and the neck of a PP-OCRv6 network of the size `variant`, as fine-tuning trains them: the first of its two
layers in training (`network_layers`), the head, a `Linear`, being the second. In guided training of CTC, `decoder` is
the NRTR decoder that reads the backbone's output ([`NRTRDecoder`](@ref)); otherwise `nothing`.
"""
struct PPOCRBody
	variant::String
	stem::BranchStem
	blocks::Vector{LCNetBlock}
	neck::LightSVTR
	decoder::Union{Nothing, NRTRDecoder}
end

PPOCRBody(variant::String, stem::BranchStem, blocks::Vector{LCNetBlock}, neck::LightSVTR) = PPOCRBody(variant, stem, blocks, neck, nothing)

# Kraken's dropout in the neck's Transformer blocks (LightSVTRNeck's drop_rate and attn_drop_rate)
const PPOCR_DROPOUT = 0.1

"""
Each tensor of `body` as Kraken names it (after `nn.`), in the order the model is read: its array, its shape as
PyTorch's, whether the array is the transpose of PyTorch's matrix (`transposed`; otherwise its values are in PyTorch's
order), whether fine-tuning trains it (all but the running means and variances of the batch normalisations), and its
group in Kraken's AdamW+Muon (`:muon`, the weight matrices of the neck's Transformer blocks; `:decay`, the other weights
of two or more dimensions; `:no_decay`, the rest).
"""
function ppocr_parameters(body::PPOCRBody)
	out = NamedTuple{(:name, :array, :shape, :transposed, :trainable, :group),
		Tuple{String, Array{Float32}, Vector{Int}, Bool, Bool, Symbol}}[]
	add(name, array, shape; transposed = false, trainable = true, group = length(shape) >= 2 ? :decay : :no_decay) =
		push!(out, (name = name, array = array, shape = collect(Int, shape), transposed = transposed, trainable = trainable, group = group))
	function norm(n, b::BatchNorm)
		c = length(b.weight)
		add("$(n).running_mean", b.mean, (c,); trainable = false)
		add("$(n).running_var", b.variance, (c,); trainable = false)
		# a convolution's bias alone (`bias_norm`, PaddlePaddle's fused token convolutions) trains its bias, not a scale
		add("$(n).weight", b.weight, (c,); trainable = b.eps != 0)
		add("$(n).bias", b.bias, (c,))
	end
	function conv(n, layer::ConvNorm; norm_name = "bn")
		kw, kh, inputs, outputs = size(layer.weight)
		add("$(n).conv.weight", layer.weight, (outputs, inputs, kh, kw))
		norm("$(n).$(norm_name)", layer.norm)
	end
	linear(n, weight, bias; group = :decay) = (add("$(n).weight", weight, size(weight); transposed = true, group = group);
		add("$(n).bias", bias, size(bias)))
	stem = body.stem
	for (n, layer) in (("stem1", stem.stem1), ("stem2a", stem.stem2a), ("stem2b", stem.stem2b), ("stem3", stem.stem3), ("stem4", stem.stem4))
		conv("backbone.conv1.$(n)", layer)
	end
	for (spec, block) in zip(PPOCR_VARIANTS[body.variant].blocks, body.blocks)
		n = "backbone.$(spec.name)"
		if block.token isa RepDepthwise
			conv("$(n).token_mixer.rep_dw.conv", block.token.conv)
			add("$(n).token_mixer.rep_dw.conv1.weight", block.token.pointwise, (length(block.token.pointwise), 1, 1, 1))
			norm("$(n).token_mixer.rep_dw.bn", block.token.norm)
		else
			conv("$(n).token_mixer.dw_conv", block.token)
		end
		if block.se !== nothing
			se = block.se
			add("$(n).token_mixer.se.conv1.weight", se.weight1, (size(se.weight1)..., 1, 1); transposed = true)
			add("$(n).token_mixer.se.conv1.bias", se.bias1, size(se.bias1))
			add("$(n).token_mixer.se.conv2.weight", se.weight2, (size(se.weight2)..., 1, 1); transposed = true)
			add("$(n).token_mixer.se.conv2.bias", se.bias2, size(se.bias2))
		end
		conv("$(n).channel_mixer.expand", block.expand)
		conv("$(n).channel_mixer.compress", block.compress)
	end
	neck = body.neck
	conv("neck.conv_reduce", neck.reduce; norm_name = "norm")
	kernel = size(neck.local_conv.weight, 1)
	add("neck.local_conv.0.weight", neck.local_conv.weight, (size(neck.local_conv.weight, 4), 1, 1, kernel))
	norm("neck.local_conv.1", neck.local_conv.norm)
	for (k, block) in enumerate(neck.blocks)
		n = "neck.svtr_block.$(k - 1)"
		add("$(n).norm1.weight", block.norm1.weight, size(block.norm1.weight))
		add("$(n).norm1.bias", block.norm1.bias, size(block.norm1.bias))
		linear("$(n).mixer.qkv", block.qkv_weight, block.qkv_bias; group = :muon)
		linear("$(n).mixer.proj", block.proj_weight, block.proj_bias; group = :muon)
		add("$(n).norm2.weight", block.norm2.weight, size(block.norm2.weight))
		add("$(n).norm2.bias", block.norm2.bias, size(block.norm2.bias))
		linear("$(n).mlp.fc1", block.fc1_weight, block.fc1_bias; group = :muon)
		linear("$(n).mlp.fc2", block.fc2_weight, block.fc2_bias; group = :muon)
	end
	add("neck.norm.weight", neck.norm.weight, size(neck.norm.weight))
	add("neck.norm.bias", neck.norm.bias, size(neck.norm.bias))
	conv("neck.skip_conv", neck.skip; norm_name = "norm")
	out
end

"""The values of the array of a tensor of [`ppocr_parameters`](@ref) in PyTorch's order."""
torch_values(p) = p.transposed ? vec(permutedims(p.array)) : vec(p.array)

"""The network of `body` laid out for speed, with its weights as they now are."""
fast_network(body::PPOCRBody) = FastNetwork(body.stem, body.blocks, body.neck)

# The derivatives of the activations, as PyTorch's backward passes compute them: of ReLU from its output, of GELU (exact,
# gelu_with_derivative!) and SiLU from their input, of the hard sigmoid from its input
@inline function silu_derivative(v::Float32)
	s = 1.0f0 / (1.0f0 + exp32(-v))
	s * (1.0f0 + v * (1.0f0 - s))
end
@inline hardsigmoid_derivative(v::Float32) = -3.0f0 < v < 3.0f0 ? 1.0f0 / 6.0f0 : 0.0f0

"""
GELU of each value `v` of `y`, in place, as [`bias_activate!`](@ref) computes it, and its derivative, written to `d`,
(1 + erf(v / sqrt(2))) / 2 + v exp(-v^2 / 2) / sqrt(2 pi): a column at a time, in loops of few constants each, so that
they vectorise.
"""
function gelu_with_derivative!(y::Array{Float32}, d::Array{Float32})
	m = reshape(y, size(y, 1), :)
	dm = reshape(d, size(d, 1), :)
	rows = size(m, 1)
	e = Vector{Float32}(undef, rows)
	f = Vector{Float32}(undef, rows)
	density = Float32(1 / sqrt(2π))
	@inbounds for p in axes(m, 2)
		@simd ivdep for o in 1:rows
			v = m[o, p]
			a = v * INVERSE_SQRT2
			e[o] = erf_exponent(abs(a), a * a)
			f[o] = -0.5f0 * v * v
		end
		@simd ivdep for o in 1:rows
			e[o] = exp32(e[o])
		end
		@simd ivdep for o in 1:rows
			f[o] = exp32(f[o])
		end
		@simd ivdep for o in 1:rows
			v = m[o, p]
			half = 0.5f0 * (1.0f0 + erf_join(v * INVERSE_SQRT2, e[o]))
			m[o, p] = v * half
			dm[o, p] = half + v * f[o] * density
		end
	end
	y
end

# gelu_with_derivative! on a device's arrays: the derivative of each value, then its GELU, by broadcasts
function gelu_with_derivative!(y::AbstractArray, d::AbstractArray)
	d .= ppocr_gelu_derivative.(y)
	y .= fast_activation.(y, Val(:gelu))
end

"""The derivative of PyTorch's exact GELU at `v`, `(1 + erf(v / √2)) / 2 + v φ(v)`, as [`gelu_with_derivative!`](@ref) computes it."""
@inline ppocr_gelu_derivative(v) = 0.5f0 * (1.0f0 + erf32(v * INVERSE_SQRT2)) + v * exp32(-0.5f0 * v * v) * Float32(1 / sqrt(2π))

"""`layer` without its activation: its convolution and folded batch normalisation alone."""
linear_part(layer::Pointwise) = Pointwise(layer.weight, layer.bias, :none)
linear_part(layer::Depthwise) = Depthwise(layer.weight, layer.bias, layer.stride, layer.pad, :none)

"""
The gradient of the folded weight and bias of `layer` from `dz`, the gradient of its output (before its activation) on
`x` (channels, width, height), added to `g`, the gradient of the convolution it was folded from, in the form
[`keep_folded!`](@ref) keeps: the weight's multiplied straight into the layout of `g.weight` (1, 1, inputs, outputs).
Returned, when `input` is asked for, the gradient of `x`, in `into` when it is given (of the size of `x`).
"""
function pointwise_backward!(g::ConvNorm, layer::Pointwise, x::Array{Float32, 3}, dz::Array{Float32, 3}, input::Bool;
		into::Union{Nothing, Array{Float32, 3}} = nothing)
	X = reshape(x, size(x, 1), :)
	Z = reshape(dz, size(dz, 1), :)
	LinearAlgebra.mul!(reshape(g.weight, size(X, 1), size(Z, 1)), X, transpose(Z), 1.0f0, 1.0f0)
	g.norm.bias .+= vec(sum(Z; dims = 2))
	input || return nothing
	dx = into === nothing ? Array{Float32}(undef, size(x)) : into
	LinearAlgebra.mul!(reshape(dx, size(x, 1), :), transpose(layer.weight), Z)
	dx
end

function depthwise_backward(layer::Depthwise, x::Array{Float32, 3}, dz::Array{Float32, 3}, input::Bool;
		into::Union{Nothing, Array{Float32, 3}} = nothing)
	channels, width, height = size(x)
	_, kw, kh = size(layer.weight)
	sh, sw = layer.stride
	pl, _, pt, _ = layer.pad
	w = layer.weight
	dW = zeros(Float32, size(w))
	db = vec(sum(reshape(dz, channels, :); dims = 2))
	dx = !input ? nothing : into === nothing ? zeros(Float32, size(x)) : fill!(into, 0.0f0)
	@inbounds for ho in 1:size(dz, 3), wo in 1:size(dz, 2)
		hs0 = (ho - 1) * sh - pt
		ws0 = (wo - 1) * sw - pl
		for i in 1:kh
			hs = hs0 + i
			1 <= hs <= height || continue
			for j in 1:kw
				ws = ws0 + j
				1 <= ws <= width || continue
				@simd ivdep for c in 1:channels
					dW[c, j, i] = muladd(dz[c, wo, ho], x[c, ws, hs], dW[c, j, i])
				end
				if input
					@simd ivdep for c in 1:channels
						dx[c, ws, hs] = muladd(w[c, j, i], dz[c, wo, ho], dx[c, ws, hs])
					end
				end
			end
		end
	end
	dW, db, dx
end

"""The patches of the output rows `first_row` to `first_row + n - 1` of the convolution `layer` on `x`, side by side in `patch`, as [`dense!`](@ref) copies them."""
function dense_patches!(patch::AbstractMatrix{Float32}, layer::Dense, x::Array{Float32, 3}, first_row::Int, n::Int, out_width::Int)
	channels, width, height = size(x)
	kh, kw = layer.kernel
	sh, sw = layer.stride
	pl, _, pt, _ = layer.pad
	@inbounds for r in 1:n, i in 1:kh, j in 1:kw
		hs = (first_row + r - 2) * sh + i - pt
		offset = channels * ((j - 1) + kw * (i - 1))
		for wo in 1:out_width
			ws = (wo - 1) * sw + j - pl
			column = (r - 1) * out_width + wo
			if 1 <= hs <= height && 1 <= ws <= width
				copyto!(view(patch, offset + 1:offset + channels, column), view(x, :, ws, hs))
			else
				fill!(view(patch, offset + 1:offset + channels, column), 0.0f0)
			end
		end
	end
	patch
end

function dense_backward(layer::Dense, x::Array{Float32, 3}, dz::Array{Float32, 3}, input::Bool)
	channels, width, height = size(x)
	kh, kw = layer.kernel
	sh, sw = layer.stride
	pl, _, pt, _ = layer.pad
	outputs, out_width, out_height = size(dz)
	dW = zeros(Float32, size(layer.weight))
	db = vec(sum(reshape(dz, outputs, :); dims = 2))
	dx = input ? zeros(Float32, size(x)) : nothing
	rows = max(1, 1024 ÷ out_width)
	patch = Matrix{Float32}(undef, channels * kw * kh, out_width * rows)
	dpatch = input ? similar(patch) : patch
	for first_row in 1:rows:out_height
		n = min(rows, out_height - first_row + 1)
		columns = n * out_width
		dense_patches!(patch, layer, x, first_row, n, out_width)
		Z = reshape(dz[:, :, first_row:first_row + n - 1], outputs, :)
		LinearAlgebra.mul!(dW, Z, transpose(view(patch, :, 1:columns)), 1.0f0, 1.0f0)
		input || continue
		LinearAlgebra.mul!(view(dpatch, :, 1:columns), transpose(layer.weight), Z)
		@inbounds for r in 1:n, i in 1:kh, j in 1:kw
			hs = (first_row + r - 2) * sh + i - pt
			1 <= hs <= height || continue
			offset = channels * ((j - 1) + kw * (i - 1))
			for wo in 1:out_width
				ws = (wo - 1) * sw + j - pl
				1 <= ws <= width || continue
				column = (r - 1) * out_width + wo
				@simd for c in 1:channels
					dx[c, ws, hs] += dpatch[offset + c, column]
				end
			end
		end
	end
	dW, db, dx
end

"""
The gradient of the max pooling of 2 by 2 and stride 1 of `x` ([`same_maxpool!`](@ref)) from `dy`, the gradient of its
output, added to `dx`: each to the first of the largest of its window, in PyTorch's order (the row, then the next).
"""
function same_maxpool_backward!(dx::AbstractArray{Float32, 3}, x::Array{Float32, 3}, dy::AbstractArray{Float32, 3})
	channels, width, height = size(x)
	@inbounds for h in 1:height, w in 1:width, c in 1:channels
		bw, bh, best = w, h, x[c, w, h]
		if w < width && x[c, w + 1, h] > best
			bw, bh, best = w + 1, h, x[c, w + 1, h]
		end
		if h < height && x[c, w, h + 1] > best
			bw, bh, best = w, h + 1, x[c, w, h + 1]
		end
		if w < width && h < height && x[c, w + 1, h + 1] > best
			bw, bh = w + 1, h + 1
		end
		dx[c, bw, bh] += dy[c, w, h]
	end
	dx
end

"""The scale of each channel that the batch normalisation `norm` comes to, and the square root of its variance plus epsilon."""
function norm_scale(norm::BatchNorm)
	root = sqrt.(norm.variance .+ norm.eps)
	norm.weight ./ root, root
end

"""
The gradient of the folded convolution of `layer`, as [`keep_folded!`](@ref) keeps it in `g` (that of its weight in
`g.weight`, in the layout of `layer.weight`, before the scale of the batch normalisation, and that of its bias in
`g.norm.bias`), carried back in place to the weight of the convolution and the weight and bias of its batch
normalisation: the folded weight is the weight times the scale `s` of each output, and the folded bias the
normalisation's bias less its mean times `s`. One pass over the weights of each output, its sum in double precision.
"""
unfold!(g::ConvNorm, layer::ConvNorm) = (unfold!(g.weight, g.norm, layer.weight, layer.norm); g)

"""
The gradient of a folded convolution, `G` (in the layout of `weight`, the weight of the convolution, before the scale of
the batch normalisation `norm`) and that of its bias in `gnorm.bias`, carried back in place to the weight of the
convolution (`G`) and the weight of the batch normalisation (`gnorm.weight`), as [`unfold!`](@ref) of a `ConvNorm`.
"""
function unfold!(G4::Array{Float32, 4}, gnorm::BatchNorm, weight::Array{Float32, 4}, norm::BatchNorm)
	s, root = norm_scale(norm)
	G = reshape(G4, :, length(s))
	W = reshape(weight, :, length(s))
	db = gnorm.bias
	@inbounds for o in eachindex(s)
		products = 0.0
		@simd for i in axes(G, 1)
			products += Float64(G[i, o]) * Float64(W[i, o])
			G[i, o] *= s[o]
		end
		gnorm.weight[o] += (Float32(products) - norm.mean[o] * db[o]) / root[o]
	end
	G4
end

"""The gradient of a folded full convolution (outputs, place by place of the kernel) in the layout of the weight of `layer`."""
function dense_layout(layer::ConvNorm, dW::Matrix{Float32})
	kw, kh, inputs, outputs = size(layer.weight)
	permutedims(reshape(permutedims(dW), inputs, kw, kh, outputs), (2, 3, 1, 4))
end

"""The gradient of a folded depthwise convolution (channels, kernel width, kernel height) in the layout of the weight of `layer`."""
function depthwise_layout(layer::ConvNorm, dW::Array{Float32, 3})
	kw, kh, _, channels = size(layer.weight)
	reshape(permutedims(dW, (2, 3, 1)), kw, kh, 1, channels)
end

"""
The gradient of the folded `RepDepthwise` `layer`, as [`keep_folded!`](@ref) keeps it in `g` (that of its weight in
`g.conv.weight`, that of its bias in `g.norm.bias`), carried back in place to its weights: its convolution and batch
normalisation (scale `s1`, shift `t1`), the convolution of 1 by 1 `p` and the batch normalisation after (scale `s2`,
shift `t2`), whose folded weight is the kernel times `s1 s2` plus `s2 (p + 1)` at its centre, and folded bias
`s2 t1 + t2`.
"""
function unfold!(g::RepDepthwise, layer::RepDepthwise)
	conv = layer.conv
	s1, root1 = norm_scale(conv.norm)
	s2, root2 = norm_scale(layer.norm)
	t1 = conv.norm.bias .- conv.norm.mean .* s1
	kw, kh, _, channels = size(conv.weight)
	db = copy(g.norm.bias)
	centre = g.conv.weight[(kw + 1) ÷ 2, (kh + 1) ÷ 2, 1, :]
	G = reshape(g.conv.weight, :, channels)
	W = reshape(conv.weight, :, channels)
	A = [Float32(sum(Float64(G[i, c]) * Float64(W[i, c]) for i in axes(G, 1))) for c in 1:channels]
	G .*= transpose(s1 .* s2)
	g.pointwise .+= s2 .* centre
	ds1 = A .* s2 .- s2 .* conv.norm.mean .* db
	ds2 = A .* s1 .+ centre .* (layer.pointwise .+ 1.0f0) .+ (t1 .- layer.norm.mean) .* db
	g.conv.norm.weight .+= ds1 ./ root1
	g.conv.norm.bias .+= s2 .* db
	g.norm.weight .+= ds2 ./ root2
	g
end

"""
The gradient of a folded convolution from one line, `G` (in the layout of the weight of its convolution, before the
scale of its batch normalisation) and `db` (of its bias), kept in that form, added to the weight of the convolution of
`g` and the bias of its (last) batch normalisation. The form is linear in the gradient, so the lines of a batch add up
in it, and [`finish_gradient!`](@ref) carries the sum back to the weights once for the batch ([`unfold!`](@ref)).
"""
function keep_folded!(g::ConvNorm, G::Array{Float32, 4}, db::Vector{Float32})
	g.weight .+= G
	g.norm.bias .+= db
	g
end

function keep_folded!(g::RepDepthwise, G::Array{Float32, 4}, db::Vector{Float32})
	g.conv.weight .+= G
	g.norm.bias .+= db
	g
end

"""The convolutions of `body` folded with a batch normalisation for speed, in one order (the same for its gradient)."""
function folded_convolutions(body::PPOCRBody)
	stem, neck = body.stem, body.neck
	out = Union{ConvNorm, RepDepthwise}[stem.stem1, stem.stem2a, stem.stem2b, stem.stem3, stem.stem4]
	for block in body.blocks
		push!(out, block.token, block.expand, block.compress)
	end
	push!(out, neck.reduce, neck.local_conv, neck.skip)
	out
end

# The gradient of the folded convolutions, summed over the lines of a batch as keep_folded! keeps them, carried back to
# the weights of the convolutions and their batch normalisations, once for the batch
function finish_gradient!(g::PPOCRBody, body::PPOCRBody)
	for (gradient, layer) in zip(folded_convolutions(g), folded_convolutions(body))
		unfold!(gradient, layer)
	end
	g
end

"""
The mask of a dropout of `PPOCR_DROPOUT` on `n` values, drawn from `seed` and `site` (a number of its own for each place
of dropout): 0 for a value dropped, 1 / (1 - p) for one kept; `nothing` without a seed (in evaluation).
"""
function neck_dropout(seed, site::Int, dims::Vararg{Int, N}) where {N}
	seed === nothing && return nothing
	p = Float32(PPOCR_DROPOUT)
	keep = 1.0f0 / Float32(1 - PPOCR_DROPOUT)
	reshape([uniform(seed, site, j) < p ? 0.0f0 : keep for j in 1:prod(dims)], dims)
end

dropped(x, mask) = mask === nothing ? x : x .* mask

"""
Kraken's `LayerNorm` of the columns of `x` (channels, columns), as [`LayerNorm`](@ref) computes it, with the normalised
values and the inverse of their deviation; the output in `out` and the normalised values in `normed` when they are given
(of the size of `x`), with the same operations.
"""
function layer_norm_forward(norm::LayerNorm, x::AbstractMatrix; out::Union{Nothing, AbstractMatrix} = nothing,
		normed::Union{Nothing, AbstractMatrix} = nothing)
	means = sum(x; dims = 1) ./ size(x, 1)
	centred = normed === nothing ? x .- means : (normed .= x .- means)
	variances = sum(abs2, centred; dims = 1) ./ size(x, 1)
	root = sqrt.(variances .+ norm.eps)
	normed = normed === nothing ? centred ./ root : (centred ./= root)
	y = out === nothing ? normed .* norm.weight .+ norm.bias : (out .= normed .* norm.weight .+ norm.bias)
	y, normed, inv.(root)
end

"""The gradient of the input of `norm`, from `dy`, its output's, and its forward pass's normalised values and inverse deviations; its weights' added to `g`."""
function layer_norm_backward!(g::LayerNorm, norm::LayerNorm, normed::AbstractMatrix, inverse::AbstractMatrix, dy::AbstractMatrix)
	add_row_sums!(g.bias, dy)
	layer_norm_input_gradient!(similar(dy), dy, normed, inverse, norm.weight, g.weight)
end

"""
A Transformer block of the neck on `x` (channels, columns) in training, as [`SVTRBlock`](@ref) computes it, with the
dropout of `seed` (none without one), the block the `k`-th: its output and what its backward pass needs.
"""
function svtr_forward(block::SVTRBlock, x::Matrix{Float32}, seed, k::Int)
	channels, columns = size(x)
	site = 1000 + 10k
	n1, normed1, inverse1 = layer_norm_forward(block.norm1, x)
	qkv = block.qkv_weight * n1 .+ block.qkv_bias
	size_head = channels ÷ block.heads
	scale = Float32(size_head^-0.5)
	heads = similar(x)
	probabilities = Vector{Matrix{Float32}}(undef, block.heads)
	masks = Vector{Any}(undef, block.heads)
	for h in 1:block.heads
		rows = (h - 1) * size_head + 1:h * size_head
		q = qkv[rows, :] .* scale
		# the probabilities (keys, queries): the softmax runs over the keys of each query
		P = NNlib.softmax(transpose(qkv[channels .+ rows, :]) * q; dims = 1)
		probabilities[h] = P
		masks[h] = neck_dropout(seed, site + h - 1 + 100, columns, columns)
		heads[rows, :] = qkv[2channels .+ rows, :] * dropped(P, masks[h])
	end
	proj_mask = neck_dropout(seed, site + 1, channels, columns)
	x1 = x .+ dropped(block.proj_weight * heads .+ block.proj_bias, proj_mask)
	n2, normed2, inverse2 = layer_norm_forward(block.norm2, x1)
	hidden = block.fc1_weight * n2 .+ block.fc1_bias
	hidden_mask = neck_dropout(seed, site + 2, size(hidden)...)
	activated = dropped(hidden .* NNlib.sigmoid.(hidden), hidden_mask)
	out_mask = neck_dropout(seed, site + 3, channels, columns)
	x2 = x1 .+ dropped(block.fc2_weight * activated .+ block.fc2_bias, out_mask)
	x2, (n1, normed1, inverse1, qkv, probabilities, masks, heads, proj_mask, n2, normed2, inverse2, hidden, hidden_mask, activated, out_mask)
end

"""The backward pass of [`svtr_forward`](@ref) from `dx2`, its output's gradient: its weights' gradients added to `g`, its input's returned."""
function svtr_backward!(g::SVTRBlock, block::SVTRBlock, saved, dx2::Matrix{Float32})
	n1, normed1, inverse1, qkv, probabilities, masks, heads, proj_mask, n2, normed2, inverse2, hidden, hidden_mask, activated, out_mask = saved
	channels, columns = size(dx2)
	# the MLP
	dm = dropped(dx2, out_mask)
	LinearAlgebra.mul!(g.fc2_weight, dm, transpose(activated), 1.0f0, 1.0f0)
	g.fc2_bias .+= vec(sum(dm; dims = 2))
	dhidden = dropped(transpose(block.fc2_weight) * dm, hidden_mask) .* silu_exact_derivative.(hidden)
	LinearAlgebra.mul!(g.fc1_weight, dhidden, transpose(n2), 1.0f0, 1.0f0)
	g.fc1_bias .+= vec(sum(dhidden; dims = 2))
	dx1 = dx2 .+ layer_norm_backward!(g.norm2, block.norm2, normed2, inverse2, transpose(block.fc1_weight) * dhidden)
	# the attention
	dmixed = dropped(dx1, proj_mask)
	LinearAlgebra.mul!(g.proj_weight, dmixed, transpose(heads), 1.0f0, 1.0f0)
	g.proj_bias .+= vec(sum(dmixed; dims = 2))
	dheads = transpose(block.proj_weight) * dmixed
	size_head = channels ÷ block.heads
	scale = Float32(size_head^-0.5)
	dqkv = similar(qkv)
	for h in 1:block.heads
		rows = (h - 1) * size_head + 1:h * size_head
		P = probabilities[h]
		q = qkv[rows, :] .* scale
		k = qkv[channels .+ rows, :]
		v = qkv[2channels .+ rows, :]
		dO = dheads[rows, :]
		dqkv[2channels .+ rows, :] = dO * transpose(dropped(P, masks[h]))
		dP = dropped(transpose(v) * dO, masks[h])
		# the softmax over the keys of each query
		dS = P .* (dP .- sum(P .* dP; dims = 1))
		dqkv[channels .+ rows, :] = q * transpose(dS)
		dqkv[rows, :] = (k * dS) .* scale
	end
	LinearAlgebra.mul!(g.qkv_weight, dqkv, transpose(n1), 1.0f0, 1.0f0)
	g.qkv_bias .+= vec(sum(dqkv; dims = 2))
	dx1 .+ layer_norm_backward!(g.norm1, block.norm1, normed1, inverse1, transpose(block.qkv_weight) * dqkv)
end

"""The derivative of SiLU at `v`, from `NNlib.sigmoid`, as the neck's MLP computes SiLU."""
@inline function silu_exact_derivative(v::Float32)
	s = NNlib.sigmoid(v)
	s * (1.0f0 + v * (1.0f0 - s))
end

"""
`body` on the line `x` (3, width, height) in training, by its network laid out for speed `net`, with the dropout of
`seed` (none without one): the output of the neck (channels, columns) and what the backward pass needs. The outputs of
the depthwise and pointwise convolutions of its blocks and stem, and the derivatives of GELU, are arrays of `workspace`
([`kept_array`](@ref)), new ones without one.
"""
function body_forward(body::PPOCRBody, net::FastNetwork, x::Array{Float32, 3}, seed, workspace = nothing)
	stem1, stem2a, stem2b, stem3 = net.stem
	a = stem1(x)
	b = stem2a(a)
	c = stem2b(b)
	joined = Array{Float32}(undef, size(a, 1) + size(c, 1), size(a, 2), size(a, 3))
	same_maxpool!(joined, a)
	joined[size(a, 1) + 1:end, :, :] = c
	d = stem3(joined)
	y = pointwise!(kept_array(workspace, output_size(net.stem4, d)), net.stem4, d)
	stem = (x, a, b, c, joined, d, y)
	blocks = Vector{Any}(undef, length(net.blocks))
	for (k, block) in enumerate(net.blocks)
		input = y
		token = depthwise!(kept_array(workspace, output_size(block.token, input)), block.token, input)
		se = nothing
		mixed = token
		if block.se !== nothing
			s = block.se
			means = vec(sum(token; dims = (2, 3))) ./ Float32(size(token, 2) * size(token, 3))
			pre1 = s.weight1 * means .+ s.bias1
			hidden = NNlib.relu.(pre1)
			pre2 = s.weight2 * hidden .+ s.bias2
			gate = ppocr_activate(pre2, :hardsigmoid)
			mixed = token .* gate
			se = (means, pre1, hidden, pre2, gate)
		end
		# GELU in place of the expanded values, its derivative kept for the backward pass
		expand = linear_part(block.expand)
		activated = pointwise!(kept_array(workspace, output_size(expand, mixed)), expand, mixed)
		derivative = kept_array(workspace, size(activated))
		gelu_with_derivative!(activated, derivative)
		y = pointwise!(kept_array(workspace, output_size(block.compress, activated)), block.compress, activated)
		block.residual && (y .+= mixed)
		blocks[k] = (input, token, se, mixed, activated, derivative)
	end
	# the average of the whole height and 2 columns
	channels, width, height = size(y)
	features = zeros(Float32, channels, width ÷ 2, 1)
	@inbounds for t in 1:width ÷ 2, h in 1:height, j in 1:2
		@simd for ch in 1:channels
			features[ch, t, 1] += y[ch, 2(t - 1) + j, h]
		end
	end
	features ./= Float32(2height)
	neck = body.neck
	skip_pre = linear_part(net.skip)(features)
	reduce_pre = linear_part(net.reduce)(features)
	z = bias_activate!(copy(reduce_pre), zeros(Float32, size(reduce_pre, 1)), Val(:silu))
	local_pre = linear_part(net.local_conv)(z)
	seq = reshape(z .+ bias_activate!(copy(local_pre), zeros(Float32, size(local_pre, 1)), Val(:silu)), size(z, 1), size(z, 2))
	svtr = Vector{Any}(undef, length(neck.blocks))
	for (k, block) in enumerate(neck.blocks)
		seq, svtr[k] = svtr_forward(block, seq, seed, k)
	end
	out, normed, inverse = layer_norm_forward(neck.norm, seq)
	out .+= reshape(bias_activate!(copy(skip_pre), zeros(Float32, size(skip_pre, 1)), Val(:silu)), size(out))
	out, (net = net, stem = stem, blocks = blocks, size = size(y), features = features, skip_pre = skip_pre,
		reduce_pre = reduce_pre, local_pre = local_pre, z = z, svtr = svtr, normed = normed, inverse = inverse)
end

"""`dy` through ReLU, in place: zero where its output `y` is not above zero."""
function relu_back!(dy::Array{Float32}, y::Array{Float32})
	@inbounds @simd for i in eachindex(dy, y)
		dy[i] = ifelse(y[i] > 0.0f0, dy[i], 0.0f0)
	end
	dy
end

"""The sum over the places of `x` times `y` (channels, ...) for each channel, in double precision."""
function channel_dots(x::Array{Float32}, y::Array{Float32})
	X, Y = reshape(x, size(x, 1), :), reshape(y, size(y, 1), :)
	out = zeros(Float64, size(X, 1))
	@inbounds for p in axes(X, 2)
		@simd for c in axes(X, 1)
			out[c] += Float64(X[c, p]) * Float64(Y[c, p])
		end
	end
	Float32.(out)
end

"""The values of `y` through the activation `A`'s derivative, from its input `pre`, times `dy`."""
activation_back(dy, pre, ::Val{:silu}) = dy .* silu_derivative.(pre)

"""
The backward pass of [`body_forward`](@ref) from `dseq`, the gradient of its output (channels, columns): the gradients
of the weights of `body` added to those of `g`. The gradients of the inputs of the depthwise and pointwise convolutions of
its blocks and stem are arrays of `workspace` ([`passed_array`](@ref)), new ones without one.
"""
function body_backward!(g::PPOCRBody, body::PPOCRBody, saved, dseq::Matrix{Float32}, workspace = nothing)
	net = saved.net
	neck, gneck = body.neck, g.neck
	features = saved.features
	# the skip connection of the neck
	dskip = activation_back(reshape(dseq, size(saved.skip_pre)), saved.skip_pre, Val(:silu))
	dfeatures = pointwise_backward!(gneck.skip, net.skip, features, dskip, true)
	dz = layer_norm_backward!(gneck.norm, neck.norm, saved.normed, saved.inverse, dseq)
	for k in length(neck.blocks):-1:1
		dz = svtr_backward!(gneck.blocks[k], neck.blocks[k], saved.svtr[k], dz)
	end
	dz = reshape(dz, size(saved.local_pre))
	# the local convolution, added to its input
	dlocal = activation_back(dz, saved.local_pre, Val(:silu))
	dW, db, dinput = depthwise_backward(linear_part(net.local_conv), saved.z, dlocal, true)
	keep_folded!(gneck.local_conv, depthwise_layout(neck.local_conv, dW), db)
	dreduce = activation_back(dz .+ dinput, saved.reduce_pre, Val(:silu))
	dfeatures .+= pointwise_backward!(gneck.reduce, net.reduce, features, dreduce, true)
	# the gradient of guided training's decoder, which reads the backbone's output too (see guide!)
	hasproperty(saved, :guide) && (dfeatures .+= saved.guide)
	# the average of the whole height and 2 columns
	channels, width, height = saved.size
	dy = zeros(Float32, channels, width, height)
	share = 1.0f0 / Float32(2height)
	@inbounds for t in 1:width ÷ 2, h in 1:height, j in 1:2
		@simd for ch in 1:channels
			dy[ch, 2(t - 1) + j, h] = dfeatures[ch, t, 1] * share
		end
	end
	for k in length(net.blocks):-1:1
		fast, block, gblock = net.blocks[k], body.blocks[k], g.blocks[k]
		input, token, se, mixed, activated, derivative = saved.blocks[k]
		dactivated = pointwise_backward!(gblock.compress, fast.compress, activated, dy, true;
			into = passed_array(workspace, 1, size(activated)))
		# through GELU, in place
		dactivated .*= derivative
		# the block's next gradient, in the other array, which no gradient still needed is in
		dinput = pointwise_backward!(gblock.expand, fast.expand, mixed, dactivated, true; into = passed_array(workspace, 2, size(mixed)))
		# with the residual, the block's output gradient, no longer needed, takes the sum
		dmixed = fast.residual ? (dy .+= dinput) : dinput
		dtoken = dmixed
		if se !== nothing
			s, gs = block.se, gblock.se
			means, pre1, hidden, pre2, gate = se
			dgate = channel_dots(dmixed, token)
			dtoken = dmixed .*= gate
			dpre2 = dgate .* hardsigmoid_derivative.(pre2)
			LinearAlgebra.mul!(gs.weight2, dpre2, transpose(hidden), 1.0f0, 1.0f0)
			gs.bias2 .+= dpre2
			dpre1 = (transpose(s.weight2) * dpre2) .* (hidden .> 0.0f0)
			LinearAlgebra.mul!(gs.weight1, dpre1, transpose(means), 1.0f0, 1.0f0)
			gs.bias1 .+= dpre1
			dtoken .+= (transpose(s.weight1) * dpre1) ./ Float32(size(token, 2) * size(token, 3))
		end
		# the gradient of the block's input in whichever of arrays 3 and 4 dtoken, read here, is not in
		dW, db, dy = depthwise_backward(fast.token, input, dtoken, true; into = passed_array(workspace, 3 + k % 2, size(input)))
		keep_folded!(gblock.token, depthwise_layout(block.token isa RepDepthwise ? block.token.conv : block.token, dW), db)
	end
	# the stem
	x, a, b, c, joined, d, y = saved.stem
	stem, gstem = body.stem, g.stem
	stem1, stem2a, stem2b, stem3 = net.stem
	# through each ReLU, in place
	relu_back!(dy, y)
	dd = pointwise_backward!(gstem.stem4, net.stem4, d, dy, true; into = passed_array(workspace, 1, size(d)))
	dW, db, djoined = dense_backward(stem3, joined, relu_back!(dd, d), true)
	keep_folded!(gstem.stem3, dense_layout(stem.stem3, dW), db)
	da = zeros(Float32, size(a))
	same_maxpool_backward!(da, a, view(djoined, 1:size(a, 1), :, :))
	dW, db, db_ = dense_backward(stem2b, b, relu_back!(djoined[size(a, 1) + 1:end, :, :], c), true)
	keep_folded!(gstem.stem2b, dense_layout(stem.stem2b, dW), db)
	dW, db, da2 = dense_backward(stem2a, a, relu_back!(db_, b), true)
	keep_folded!(gstem.stem2a, dense_layout(stem.stem2a, dW), db)
	da .+= da2
	dW, db, _ = dense_backward(stem1, x, relu_back!(da, a), false)
	keep_folded!(gstem.stem1, dense_layout(stem.stem1, dW), db)
	g
end

function guide!(grad::PPOCRBody, layer::PPOCRBody, saved, target, seed, scale::Float32, backbone::Bool)
	layer.decoder === nothing && return saved
	features = saved.features
	dfeatures = nrtr_gradient!(grad.decoder, layer.decoder, reshape(features, size(features, 1), :), target, seed, scale)
	backbone ? merge(saved, (guide = reshape(dfeatures, size(features)),)) : saved
end

"""`layers` with a new NRTR decoder, drawn from `rng`, for guided training of their PP-OCRv6 body, the first, whose model has `labels` labels."""
function with_decoder(layers::Tuple, labels::Int, rng)
	body = first(layers)
	body isa PPOCRBody || throw(ArgumentError("gtc = true trains PP-OCRv6 models, whose training has a decoder to guide it."))
	channels = size(body.blocks[end].compress.weight, 4)
	decoder = nrtr_decoder(rng, channels, labels, NRTR_WIDTHS[body.variant])
	(PPOCRBody(body.variant, body.stem, body.blocks, body.neck, decoder), Base.tail(layers)...)
end

"""The line `x` (width, height, 3, 1), padded, cut to its own `len` columns, as the network reads it (3, width, height)."""
body_input(x::Array{Float32, 4}, len::Int) = permutedims(x[1:min(len, size(x, 1)), :, :, 1], (3, 1, 2))

"""The output of the neck (channels, columns) as the head's input (columns, 1, channels, 1)."""
head_input(seq::AbstractMatrix{Float32}) = reshape(permutedims(seq), size(seq, 2), 1, size(seq, 1), 1)

# the network laid out for speed, folded once for the lines of a batch
prepare_layer(layer::PPOCRBody) = fast_network(layer)

layer_forward(layer::PPOCRBody, x::Array{Float32, 4}, len::Int, seed, k::Int) = layer_forward(layer, x, len, seed, k, fast_network(layer))

function layer_forward(layer::PPOCRBody, x::Array{Float32, 4}, len::Int, seed, k::Int, net::FastNetwork, workspace = nothing)
	seq, saved = body_forward(layer, net, body_input(x, len), seed, workspace)
	head_input(seq), size(seq, 2), saved
end

function layer_backward!(grad::PPOCRBody, layer::PPOCRBody, saved, dy::Array{Float32, 4}, first_layer::Bool, workspace = nothing)
	body_backward!(grad, layer, saved, permutedims(dy[:, 1, :, 1]), workspace)
	nothing
end

# In evaluation, the network laid out for speed, as PP-OCRv6 reads a line; in training, with dropout
function training_layer(layer::PPOCRBody, x::Array{Float32, 4}, len::Int, seed, k::Int)
	if seed === nothing
		input = permutedims(body_input(x, len), (2, 3, 1))
		# the neck's output is in the workspace's buffers, which it holds without keeping them alive
		workspace = PPOCRWorkspace()
		return GC.@preserve workspace begin
			seq = ppocr_sequence(fast_network(layer), layer.neck, input, workspace)
			head_input(seq), size(seq, 2)
		end
	end
	y, steps, _ = layer_forward(layer, x, len, seed, k)
	y, steps
end

# PPOCRRecogniser's methods of fine-tuning (see AbstractRecogniser)

network_layers(model::PPOCRRecogniser) = Any[PPOCRBody(model.variant, model.stem, model.blocks, model.neck),
	Linear(model.head_weight, model.head_bias)]

function with_layers(model::PPOCRRecogniser, layers, labels)
	body, head = layers
	metadata = copy(model.metadata)
	metadata["num_classes"] = length(labels)
	metadata["codec"] = Dict(code => [label - 1] for (label, code) in enumerate(labels) if !isempty(code))
	tensors = map(model.tensors) do t
		t.name in ("nn.head.fc.weight", "head.head.weight") ? (; t..., shape = [size(head.weight)...], count = length(head.weight)) :
		t.name in ("nn.head.fc.bias", "head.head.bias") ? (; t..., shape = [length(head.bias)], count = length(head.bias)) : t
	end
	PPOCRRecogniser(model.variant, body.stem, body.blocks, body.neck, head.weight, head.bias, collect(String, labels),
		model.height, metadata, model.prefix, tensors, fast_network(body), PPOCRWorkspace[], ReentrantLock(), model.sha256,
		copy(model.counts), model.reading)
end

"""`model` with Kraken's metadata of a model it has trained: the validation metrics of the `epochs` (counted from 0)."""
function record_training(model::PPOCRRecogniser, epochs, lines)
	metadata = copy(model.metadata)
	metadata["metrics"] = Any[Any[e.epoch - 1, Dict{String, Any}("val_accuracy" => e.accuracy,
		"val_word_accuracy" => e.word_accuracy, "val_metric" => e.accuracy)] for e in epochs]
	PPOCRRecogniser(model.variant, model.stem, model.blocks, model.neck, model.head_weight, model.head_bias, model.codec,
		model.height, metadata, model.prefix, model.tensors, model.fast, PPOCRWorkspace[], ReentrantLock(), model.sha256,
		copy(model.counts), model.reading)
end

"""
	model_save_path(folder, name, model) -> String

The path in `folder` to save the recognition model `model` to under `name`, with [`save_model`](@ref): `name.safetensors`;
for PaddlePaddle's PP-OCRv6 recognition model ([`load_paddleocr`](@ref)), `name/model.safetensors`, in a folder of
its own, as PaddlePaddle keeps a model, its two configuration files beside its weights; for a PyLaia model, the folder
`name`, as PyLaia publishes a model; for PP-DocLayoutV4 ([`load_doclayout`](@ref)), the folder `name`, as PaddlePaddle
publishes it.

```julia
file = model_save_path(expanduser("~/.pollis/models/atr"), "my-model", tuned)
save_model(file, tuned)
```
"""
model_save_path(folder::AbstractString, name::AbstractString, model::AbstractRecogniser) = joinpath(folder, name * ".safetensors")
model_save_path(folder::AbstractString, name::AbstractString, model::PPOCRRecogniser) =
	model.reading === :paddleocr ? joinpath(folder, name, "model.safetensors") : joinpath(folder, name * ".safetensors")

"""
	save_model(path, model::PPOCRRecogniser) -> path

Writes the PP-OCRv6 model `model` to `path` as a safetensors file, as Kraken 7.2 writes it: its tensors in PyTorch's
layout, named as Kraken names them under the prefix it was read with, the running means and variances and the counts
of training batches of its batch normalisations among them, and Kraken's metadata (`kraken_meta`) with its codec and
number of labels as they now are. A model read from PaddlePaddle's files ([`load_paddleocr`](@ref)) is saved in
PaddlePaddle's format instead ([`save_paddleocr`](@ref)). A `path` ending with `.onnx` is written as an ONNX model, which ONNX Runtime
and the other runtimes of ONNX run and only Seshat reads back ([`save_onnx`](@ref)).
"""
function save_model(path::AbstractString, model::PPOCRRecogniser)
	lowercase(splitext(path)[2]) == ".onnx" && return save_onnx(path, model)
	model.reading == :paddleocr && return save_paddleocr(path, model)
	lowercase(splitext(path)[2]) == ".safetensors" ||
		throw(ArgumentError("save_model writes a PP-OCRv6 model as .safetensors or .onnx, not $(repr(basename(path)))."))
	prefix = isempty(model.prefix) ? string(UUIDs.uuid4()) : model.prefix
	tensors = Dict{String, Tensor}()
	body = PPOCRBody(model.variant, model.stem, model.blocks, model.neck)
	for p in ppocr_parameters(body)
		tensors["$(prefix).nn.$(p.name)"] = Tensor(p.shape, torch_values(p))
	end
	tensors["$(prefix).nn.head.fc.weight"] = Tensor([size(model.head_weight)...], vec(permutedims(model.head_weight)))
	tensors["$(prefix).nn.head.fc.bias"] = Tensor([length(model.head_bias)], copy(model.head_bias))
	# every batch normalisation's count, that of the file read or 0
	counts = Dict{String, Int64}()
	for name in keys(tensors)
		endswith(name, ".running_mean") || continue
		count = replace(name, r"running_mean$" => "num_batches_tracked")
		counts[count] = get(model.counts, replace(count, r"^[^.]+" => model.prefix), 0)
	end
	metadata = Dict{String, Any}(model.metadata)
	metadata["num_classes"] = length(model.codec)
	metadata["codec"] = Dict(code => [label - 1] for (label, code) in enumerate(model.codec) if !isempty(code))
	write_safetensors(path, Dict("kraken_meta" => JSON.json(Dict(prefix => metadata))), tensors, counts)
	path
end

"""The checksum of the file `model` was read from, or `""`."""
model_checksum(model::PPOCRRecogniser) = model.sha256

# PP-OCRv6's new labels, as Kraken's resize_output draws them: a normal of deviation 0.02, cut at -2 and 2
new_label_rows(::PPOCRRecogniser, rng, k::Int, inputs::Int) = clamp.(0.02f0 .* randn(rng, Float32, k, inputs), -2.0f0, 2.0f0)

# Kraken's training data of PP-OCRv6: a line wider than 2,560 columns, or whose labels, with a blank between each two the
# same, are more than its columns ÷ 8, is left out (Kraken's _check_sample_fit)
const PPOCR_MAX_WIDTH = 2560

function training_fits(model::PPOCRRecogniser, image, target::AbstractVector{Int})
	width = image_width(image)
	repeats = count(i -> target[i] == target[i - 1], 2:length(target); init = 0)
	width <= PPOCR_MAX_WIDTH && length(target) + repeats <= width ÷ 8
end

# Kraken's defaults for training PP-OCRv6 (PPOCRv6RecognitionTrainingConfig, medium and small): AdamW+Muon at 5e-4, a
# weight decay of 0.01 and a momentum of 0.95, a warmup of 1,000 steps then a cosine over the steps, 100 epochs of
# batches of 64 lines; the CTC loss of a batch is the mean of its lines' over their lengths (PyTorch's `mean`)
default_optimiser(model::PPOCRRecogniser) = KrakenMuon(model.variant == "tiny" ? 1e-3 : 5e-4)
default_warmup(model::PPOCRRecogniser) = 1000
default_schedule(model::PPOCRRecogniser) = :cosine
default_epochs(model::PPOCRRecogniser) = 100
default_batch_size(model::PPOCRRecogniser) = 64
loss_reduction(model::PPOCRRecogniser) = :label_mean

# The name of PP-OCRv6's output layer, as its file names it ([`output_layer_name`](@ref))
output_layer_name(::PPOCRRecogniser) = "nn.head.fc"
