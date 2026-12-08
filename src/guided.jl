# Ported from Kraken 7.2 (kraken/lib/ppocr/nrtr.py, kraken/train/ppocr.py), Copyright Benjamin Kiessling, Apache License 2.0: see NOTICE.md.
# Guided training of CTC (GTC) for PP-OCRv6, as Kraken 7.2's `ketos train` trains it: an attention decoder (NRTR) reads
# the backbone's output and learns to write the text of the line, one character after the other, each from the ones
# before it (teacher forcing). Its loss, the cross-entropy of its characters, is added to the CTC loss, so that its
# gradient reaches the backbone too. The decoder starts from random weights, as Kraken's does from a published model,
# and is not saved with the model, which reads with the CTC head alone. Its backward pass is written by hand, as the
# rest of PP-OCRv6's.

# the width of the decoder of each size of PP-OCRv6 (Kraken's MODEL_VARIANTS), its layers, and the label smoothing of
# its cross-entropy
const NRTR_WIDTHS = Dict("tiny" => 384, "small" => 384, "medium" => 512)
const NRTR_LAYERS = 4
const NRTR_SMOOTHING = 0.1f0
# the first number of the decoder's places of dropout (see neck_dropout)
const NRTR_SITE = 20000

"""
A block of the NRTR decoder of guided training ([`NRTRDecoder`](@ref)), as Kraken's `DecoderBlock`: attention of each
character to those before it (`qkv`, `self`), then to the backbone's output (`q`, `kv`, `cross`), then an MLP of ReLU
(`fc1`, `fc2`), each added to its input and followed by a layer normalisation (`norm1` to `norm3`). Each weight matrix
is PyTorch's (outputs, inputs).
"""
struct NRTRBlock
	heads::Int
	qkv_weight::Matrix{Float32}
	qkv_bias::Vector{Float32}
	self_weight::Matrix{Float32}
	self_bias::Vector{Float32}
	norm1::LayerNorm
	q_weight::Matrix{Float32}
	q_bias::Vector{Float32}
	kv_weight::Matrix{Float32}
	kv_bias::Vector{Float32}
	cross_weight::Matrix{Float32}
	cross_bias::Vector{Float32}
	norm2::LayerNorm
	fc1_weight::Matrix{Float32}
	fc1_bias::Vector{Float32}
	fc2_weight::Matrix{Float32}
	fc2_bias::Vector{Float32}
	norm3::LayerNorm
end

"""
The NRTR decoder of guided training of CTC (Kraken's `NRTRHead`): the projection of the backbone's output (`input`,
without bias), the embedding of the tokens (`embedding`, a column for each: 1 the padding, 2 to `n` the labels of the
model but the blank, `n + 1` the start and `n + 2` the end of a line), its blocks, and the projection to the tokens
(`output`, without bias). In a gradient, `loss` holds the loss of the lines it was computed on, times their scales.
"""
struct NRTRDecoder
	input_weight::Matrix{Float32}
	embedding::Matrix{Float32}
	blocks::Vector{NRTRBlock}
	output_weight::Matrix{Float32}
	loss::Vector{Float32}
end

"""
A new NRTR decoder for a backbone of `channels` outputs and a model of `labels` labels (the blank included), `width`
wide, of `layers` blocks, its weights drawn from `rng` as Kraken draws them: each weight matrix from Glorot's normal
distribution, the embedding from a normal of deviation 1 / sqrt(`width`) (the padding's column zero), the biases zero
and the layer normalisations' weights one. A block has an attention head for every 32 of the width, and an MLP four
times as wide.
"""
function nrtr_decoder(rng, channels::Int, labels::Int, width::Int; layers::Int = NRTR_LAYERS)
	heads = max(1, width ÷ 32)
	hidden = 4width
	glorot(outputs, inputs) = Float32(sqrt(2 / (inputs + outputs))) .* randn(rng, Float32, outputs, inputs)
	norm() = LayerNorm(ones(Float32, width), zeros(Float32, width), 1.0f-5)
	block() = NRTRBlock(heads, glorot(3width, width), zeros(Float32, 3width), glorot(width, width), zeros(Float32, width),
		norm(), glorot(width, width), zeros(Float32, width), glorot(2width, width), zeros(Float32, 2width),
		glorot(width, width), zeros(Float32, width), norm(), glorot(hidden, width), zeros(Float32, hidden),
		glorot(width, hidden), zeros(Float32, width), norm())
	tokens = labels + 2
	embedding = Float32(width^-0.5) .* randn(rng, Float32, width, tokens)
	embedding[:, 1] .= 0.0f0
	NRTRDecoder(glorot(width, channels), embedding, [block() for _ in 1:layers], glorot(tokens, width), zeros(Float32, 1))
end

"""The weights of `decoder`, in one order, each with its group in Kraken's AdamW+Muon (see [`weight_groups`](@ref))."""
function decoder_weights(decoder::NRTRDecoder)
	out = Tuple{Array{Float32}, Symbol}[(decoder.input_weight, :muon), (decoder.embedding, :decay)]
	for b in decoder.blocks
		push!(out, (b.qkv_weight, :muon), (b.qkv_bias, :no_decay), (b.self_weight, :muon), (b.self_bias, :no_decay),
			(b.norm1.weight, :no_decay), (b.norm1.bias, :no_decay), (b.q_weight, :muon), (b.q_bias, :no_decay),
			(b.kv_weight, :muon), (b.kv_bias, :no_decay), (b.cross_weight, :muon), (b.cross_bias, :no_decay),
			(b.norm2.weight, :no_decay), (b.norm2.bias, :no_decay), (b.fc1_weight, :muon), (b.fc1_bias, :no_decay),
			(b.fc2_weight, :muon), (b.fc2_bias, :no_decay), (b.norm3.weight, :no_decay), (b.norm3.bias, :no_decay))
	end
	push!(out, (decoder.output_weight, :decay))
	out
end

"""
The sinusoidal positional encoding of `n` places, `width` wide (width, n), as Kraken's `PositionalEncoding` computes it
in single precision.
"""
function positional_encoding(width::Int, n::Int)
	pe = zeros(Float32, width, n)
	factor = Float32(-log(10000.0) / width)
	for i in 0:2:width - 1
		frequency = exp(Float32(i) * factor)
		for p in 0:n - 1
			angle = Float32(p) * frequency
			pe[i + 1, p + 1] = sin(angle)
			i + 1 < width && (pe[i + 2, p + 1] = cos(angle))
		end
	end
	pe
end

"""
Multi-head attention of the queries `q` (width, queries) to the keys `k` and values `v` (width, keys), in `heads`
heads, as Kraken's `MultiheadAttention` computes it: each head's scores scaled after their product and, when `causal`,
a query seeing no key after its own place. The heads side by side, and the probabilities of each (keys, queries).
"""
function attention_forward(q::AbstractMatrix{Float32}, k::AbstractMatrix{Float32}, v::AbstractMatrix{Float32}, heads::Int, causal::Bool)
	width, queries = size(q)
	size_head = width ÷ heads
	scale = Float32(size_head^-0.5)
	out = similar(q, width, queries)
	probabilities = Vector{Matrix{Float32}}(undef, heads)
	for h in 1:heads
		rows = (h - 1) * size_head + 1:h * size_head
		scores = (transpose(k[rows, :]) * q[rows, :]) .* scale
		if causal
			for i in 1:queries, j in i + 1:size(scores, 1)
				scores[j, i] = -Inf32
			end
		end
		P = NNlib.softmax(scores; dims = 1)
		probabilities[h] = P
		out[rows, :] = v[rows, :] * P
	end
	out, probabilities
end

"""The gradients of `q`, `k` and `v` of [`attention_forward`](@ref) from `dout`, its output's, and its probabilities."""
function attention_backward(dout::Matrix{Float32}, q::AbstractMatrix{Float32}, k::AbstractMatrix{Float32}, v::AbstractMatrix{Float32},
		probabilities::Vector{Matrix{Float32}}, heads::Int)
	width = size(q, 1)
	size_head = width ÷ heads
	scale = Float32(size_head^-0.5)
	dq, dk, dv = similar(dout, size(q)), similar(dout, size(k)), similar(dout, size(v))
	for h in 1:heads
		rows = (h - 1) * size_head + 1:h * size_head
		P = probabilities[h]
		dO = dout[rows, :]
		dv[rows, :] = dO * transpose(P)
		dP = transpose(v[rows, :]) * dO
		# the softmax over the keys of each query, then the scale; masked scores have a probability of 0, and no gradient
		dS = P .* (dP .- sum(P .* dP; dims = 1)) .* scale
		dk[rows, :] = q[rows, :] * transpose(dS)
		dq[rows, :] = k[rows, :] * dS
	end
	dq, dk, dv
end

"""The mask of a dropout of the decoder's `b`-th block at its place `place` (0 for the positional encoding), as [`neck_dropout`](@ref) draws it."""
nrtr_dropout(seed, b::Int, place::Int, dims::Vararg{Int, N}) where {N} = neck_dropout(seed, NRTR_SITE + 10b + place, dims...)

"""
A block of the decoder on the characters `x` (width, characters) and the backbone's output projected, `memory` (width,
columns), with the dropout of `seed` (none without one), the block the `b`-th: its output and what its backward pass
needs. Kraken's dropout of 0.1 is after each attention and after the MLP's ReLU, and twice after the MLP (the MLP's own,
then the block's); none on the attention's probabilities.
"""
function nrtr_block_forward(block::NRTRBlock, x::Matrix{Float32}, memory::Matrix{Float32}, seed, b::Int)
	width, characters = size(x)
	qkv = block.qkv_weight * x .+ block.qkv_bias
	q1, k1, v1 = view(qkv, 1:width, :), view(qkv, width + 1:2width, :), view(qkv, 2width + 1:3width, :)
	a1, P1 = attention_forward(q1, k1, v1, block.heads, true)
	m1 = nrtr_dropout(seed, b, 1, width, characters)
	y1, normed1, inverse1 = layer_norm_forward(block.norm1, x .+ dropped(block.self_weight * a1 .+ block.self_bias, m1))
	q2 = block.q_weight * y1 .+ block.q_bias
	kv = block.kv_weight * memory .+ block.kv_bias
	k2, v2 = view(kv, 1:width, :), view(kv, width + 1:2width, :)
	a2, P2 = attention_forward(q2, k2, v2, block.heads, false)
	m2 = nrtr_dropout(seed, b, 2, width, characters)
	y2, normed2, inverse2 = layer_norm_forward(block.norm2, y1 .+ dropped(block.cross_weight * a2 .+ block.cross_bias, m2))
	hidden = block.fc1_weight * y2 .+ block.fc1_bias
	m4 = nrtr_dropout(seed, b, 4, size(hidden)...)
	activated = dropped(max.(hidden, 0.0f0), m4)
	m5 = nrtr_dropout(seed, b, 5, width, characters)
	m3 = nrtr_dropout(seed, b, 3, width, characters)
	y3, normed3, inverse3 = layer_norm_forward(block.norm3,
		y2 .+ dropped(dropped(block.fc2_weight * activated .+ block.fc2_bias, m5), m3))
	y3, (x = x, qkv = qkv, a1 = a1, P1 = P1, m1 = m1, y1 = y1, normed1 = normed1, inverse1 = inverse1, q2 = q2, kv = kv,
		a2 = a2, P2 = P2, m2 = m2, y2 = y2, normed2 = normed2, inverse2 = inverse2, hidden = hidden, m4 = m4,
		activated = activated, m5 = m5, m3 = m3, normed3 = normed3, inverse3 = inverse3)
end

"""
The backward pass of [`nrtr_block_forward`](@ref) from `dy`, its output's gradient: its weights' gradients added to
`g`; the gradient of its characters and that of `memory` returned.
"""
function nrtr_block_backward!(g::NRTRBlock, block::NRTRBlock, memory::Matrix{Float32}, s, dy::Matrix{Float32})
	width = size(dy, 1)
	# the MLP, after the second normalisation
	dx3 = layer_norm_backward!(g.norm3, block.norm3, s.normed3, s.inverse3, dy)
	dmlp = dropped(dropped(dx3, s.m3), s.m5)
	LinearAlgebra.mul!(g.fc2_weight, dmlp, transpose(s.activated), 1.0f0, 1.0f0)
	g.fc2_bias .+= vec(sum(dmlp; dims = 2))
	dhidden = dropped(transpose(block.fc2_weight) * dmlp, s.m4) .* (s.hidden .> 0.0f0)
	LinearAlgebra.mul!(g.fc1_weight, dhidden, transpose(s.y2), 1.0f0, 1.0f0)
	g.fc1_bias .+= vec(sum(dhidden; dims = 2))
	# the attention to the backbone's output
	dx2 = layer_norm_backward!(g.norm2, block.norm2, s.normed2, s.inverse2, dx3 .+ transpose(block.fc1_weight) * dhidden)
	dcross = dropped(dx2, s.m2)
	LinearAlgebra.mul!(g.cross_weight, dcross, transpose(s.a2), 1.0f0, 1.0f0)
	g.cross_bias .+= vec(sum(dcross; dims = 2))
	k2, v2 = view(s.kv, 1:width, :), view(s.kv, width + 1:2width, :)
	dq2, dk2, dv2 = attention_backward(transpose(block.cross_weight) * dcross, s.q2, k2, v2, s.P2, block.heads)
	LinearAlgebra.mul!(g.q_weight, dq2, transpose(s.y1), 1.0f0, 1.0f0)
	g.q_bias .+= vec(sum(dq2; dims = 2))
	dkv = vcat(dk2, dv2)
	LinearAlgebra.mul!(g.kv_weight, dkv, transpose(memory), 1.0f0, 1.0f0)
	g.kv_bias .+= vec(sum(dkv; dims = 2))
	dmemory = transpose(block.kv_weight) * dkv
	# the attention of each character to those before it
	dx1 = layer_norm_backward!(g.norm1, block.norm1, s.normed1, s.inverse1, dx2 .+ transpose(block.q_weight) * dq2)
	dself = dropped(dx1, s.m1)
	LinearAlgebra.mul!(g.self_weight, dself, transpose(s.a1), 1.0f0, 1.0f0)
	g.self_bias .+= vec(sum(dself; dims = 2))
	q1, k1, v1 = view(s.qkv, 1:width, :), view(s.qkv, width + 1:2width, :), view(s.qkv, 2width + 1:3width, :)
	dq1, dk1, dv1 = attention_backward(transpose(block.self_weight) * dself, q1, k1, v1, s.P1, block.heads)
	dqkv = vcat(dq1, dk1, dv1)
	LinearAlgebra.mul!(g.qkv_weight, dqkv, transpose(s.x), 1.0f0, 1.0f0)
	g.qkv_bias .+= vec(sum(dqkv; dims = 2))
	dx1 .+ transpose(block.qkv_weight) * dqkv, dmemory
end

"""
The loss of guided training of the decoder `decoder` on the backbone's output `features` (channels, columns) of a line
whose labels are `target` (the model's, from 2, the blank being 1), with the dropout of `seed` (none without one), as
Kraken's `_gtc_loss` computes it: the decoder given the start and the labels, each place to give the next label, the
last the end; the cross-entropy of each place, with a label smoothing of 0.1 over all the tokens, summed over the
places. Its gradient times `scale` (Kraken's loss is the mean over the places of the lines of a batch) added to `g`,
and the loss times `scale` to `g.loss`; the gradient of `features` returned.
"""
function nrtr_gradient!(g::NRTRDecoder, decoder::NRTRDecoder, features::AbstractMatrix{Float32}, target::AbstractVector{Int}, seed, scale::Float32)
	tokens = size(decoder.output_weight, 1)
	inputs = vcat(tokens - 1, target)
	outputs = vcat(target, tokens)
	places = length(inputs)
	width = size(decoder.embedding, 1)
	memory = decoder.input_weight * features
	pe_mask = nrtr_dropout(seed, 0, 0, width, places)
	x = dropped(decoder.embedding[:, inputs] .* Float32(sqrt(width)) .+ positional_encoding(width, places), pe_mask)
	saved = Vector{Any}(undef, length(decoder.blocks))
	for (b, block) in enumerate(decoder.blocks)
		x, saved[b] = nrtr_block_forward(block, x, memory, seed, b)
	end
	logits = decoder.output_weight * x
	logp = NNlib.logsoftmax(logits; dims = 1)
	smoothing = NRTR_SMOOTHING / Float32(tokens)
	loss = 0.0f0
	dlogits = exp.(logp) .- smoothing
	for (t, y) in enumerate(outputs)
		loss += (1.0f0 - NRTR_SMOOTHING) * -logp[y, t] - smoothing * sum(view(logp, :, t))
		dlogits[y, t] -= 1.0f0 - NRTR_SMOOTHING
	end
	dlogits .*= scale
	g.loss[1] += loss * scale
	LinearAlgebra.mul!(g.output_weight, dlogits, transpose(x), 1.0f0, 1.0f0)
	dx = transpose(decoder.output_weight) * dlogits
	dmemory = zeros(Float32, size(memory))
	for b in length(decoder.blocks):-1:1
		dx, dm = nrtr_block_backward!(g.blocks[b], decoder.blocks[b], memory, saved[b], dx)
		dmemory .+= dm
	end
	dembedding = dropped(dx, pe_mask) .* Float32(sqrt(width))
	for (t, token) in enumerate(inputs)
		view(g.embedding, :, token) .+= view(dembedding, :, t)
	end
	LinearAlgebra.mul!(g.input_weight, dmemory, transpose(features), 1.0f0, 1.0f0)
	transpose(decoder.input_weight) * dmemory
end

"""
The guided training of `layer` on the line whose forward pass kept `saved` and whose labels are `target`, with the
dropout of `seed`: for a layer without a decoder, nothing, `saved` returned as it is; for PP-OCRv6's body with one
([`PPOCRBody`](@ref)), the decoder's loss and gradient times `scale` added to `grad`, and, when the backbone is trained,
`saved` with the gradient of the backbone's output (`guide`) that the body's backward pass adds to its own.
"""
guide!(grad, layer, saved, target, seed, scale::Float32, backbone::Bool) = saved
