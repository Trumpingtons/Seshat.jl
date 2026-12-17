# The training of PaddleOCR-VL's decoder: its forward pass over a whole sequence at once, the prompt, the image's tokens
# in it and the text the decoder is to write, each token attending to those before it, as transformers 5.8.1 computes
# it in training (models/paddleocr_vl, Apache License 2.0: see NOTICE.md), with the values of each layer kept for the
# backward pass.

"""
The values of a layer of PaddleOCR-VL's decoder in a training forward pass that its backward pass reads, one column
for each token: its `input`; the inverse of the root mean square of each column of it (`inverse`) and its normalised
form (`normed`); the queries `q` and keys `k`, turned by their rotary positions, and the values `v`; the heads'
outputs before the output projection (`heads`); the layer's state after the attention (`middle`), its inverse root
mean squares (`inverse2`) and normalised form (`normed2`); and the feed-forward layer's `gate` (before its SiLU) and `up`.
"""
struct PaddleDecoderSaved
	input::Matrix{Float32}
	inverse::Vector{Float32}
	normed::Matrix{Float32}
	q::Matrix{Float32}
	k::Matrix{Float32}
	v::Matrix{Float32}
	heads::Matrix{Float32}
	middle::Matrix{Float32}
	inverse2::Vector{Float32}
	normed2::Matrix{Float32}
	gate::Matrix{Float32}
	up::Matrix{Float32}
end

"""
The RMS normalisation of each column of `x` by `weight` written into `y`, as [`paddleocrvl_rms!`](@ref) computes it,
and the inverse of each column's root mean square written into `inverse`, which its backward pass reads.
"""
function paddleocrvl_rms_saved!(y::AbstractMatrix{Float32}, inverse::AbstractVector{Float32}, weight::Vector{Float32},
		x::AbstractMatrix{Float32}, eps::Float32)
	n = Float32(size(x, 1))
	@inbounds for j in axes(x, 2)
		s = 0.0f0
		@simd for i in axes(x, 1)
			s += x[i, j] * x[i, j]
		end
		r = 1.0f0 / sqrt(s / n + eps)
		inverse[j] = r
		@simd for i in axes(x, 1)
			y[i, j] = weight[i] * (x[i, j] * r)
		end
	end
	y
end

"""
	paddleocrvl_sequence(network, prompt, image, rows, columns, text) -> (x, positions, outputs)

The sequence PaddleOCR-VL's decoder is trained on to write the tokens `text` (ids from 0, the end of the text last)
after `prompt`, its image tokens standing for `image` (the projector's output on a grid of `rows` by `columns`
blocks): the prompt and every token of `text` but the last, embedded (`x`, width by tokens), as the decoder is given
them when it writes each token of `text` after those before it; their `positions` (3, tokens), those of `text` after
the prompt counting on from its greatest, the same in the three sections, as [`paddleocrvl_generate`](@ref) gives
them; and the columns whose outputs are to be the tokens of `text` (`outputs`), the last of the prompt and each of
`text` but its last.
"""
function paddleocrvl_sequence(network::PaddleOCRVLNetwork, prompt::AbstractVector{Int}, image::AbstractMatrix{Float32},
		rows::Int, columns::Int, text::AbstractVector{Int})
	isempty(text) && throw(ArgumentError("A sequence to train on needs at least one token to write."))
	embedded, placed = paddleocrvl_embed(network, prompt, image, rows, columns)
	given = text[1:end - 1]
	x = hcat(embedded, paddleocrvl_embedding(network, collect(Int, given)))
	next = maximum(placed) + 1
	positions = hcat(placed, repeat(transpose(next:next + length(given) - 1), 3))
	x, positions, length(prompt):length(prompt) + length(given)
end

"""
	paddleocrvl_decoder_forward(network, x, positions, outputs) -> (logits, saved)

The decoder of `network` in training on the embedded tokens `x` (width, tokens) at `positions` (3, tokens), all at
once, each token attending to those before it and to itself: the `logits` (tokens of the vocabulary, one column for
each of the columns `outputs`), as [`paddleocrvl_decode!`](@ref) gives them one token at a time; and what the backward
pass reads (`saved`): the values of each layer ([`PaddleDecoderSaved`](@ref)), the rotary cosines and sines, the state
after the last layer at the columns `outputs` (`last`), its inverse root mean squares and normalised form, and `outputs`.
"""
function paddleocrvl_decoder_forward(network::PaddleOCRVLNetwork, x::AbstractMatrix{Float32}, positions::AbstractMatrix{Int},
		outputs::AbstractVector{Int})
	tokens = size(x, 2)
	size(positions, 2) == tokens || throw(DimensionMismatch("$(tokens) tokens for $(size(positions, 2)) positions."))
	all(i -> 1 <= i <= tokens, outputs) || throw(ArgumentError("The columns of the outputs are not among the $(tokens) tokens."))
	cosines, sines = paddleocrvl_angles(network, positions)
	width = size(x, 1)
	feed = size(first(network.layers).gate_weight, 2)
	rows_q, rows_kv = network.heads * network.head_size, network.kv_heads * network.head_size
	scores = Matrix{Float32}(undef, tokens, tokens)
	projected = Matrix{Float32}(undef, width, tokens)
	h = Matrix{Float32}(copy(x))
	saved = PaddleDecoderSaved[]
	for layer in network.layers
		input = copy(h)
		inverse, normed = Vector{Float32}(undef, tokens), Matrix{Float32}(undef, width, tokens)
		paddleocrvl_rms_saved!(normed, inverse, layer.input_norm, h, network.rms_eps)
		q = paddleocrvl_rotate!(paddleocrvl_project!(Matrix{Float32}(undef, rows_q, tokens), layer.q_weight, nothing, normed),
			cosines, sines, network.head_size)
		k = paddleocrvl_rotate!(paddleocrvl_project!(Matrix{Float32}(undef, rows_kv, tokens), layer.k_weight, nothing, normed),
			cosines, sines, network.head_size)
		v = paddleocrvl_project!(Matrix{Float32}(undef, rows_kv, tokens), layer.v_weight, nothing, normed)
		heads = paddleocrvl_attention!(Matrix{Float32}(undef, rows_q, tokens), q, k, v, network.heads, network.kv_heads,
			network.head_size; causal = true, first = 0, scores)
		h .+= paddleocrvl_project!(projected, layer.o_weight, nothing, heads)
		middle = copy(h)
		inverse2, normed2 = Vector{Float32}(undef, tokens), Matrix{Float32}(undef, width, tokens)
		paddleocrvl_rms_saved!(normed2, inverse2, layer.post_norm, h, network.rms_eps)
		gate = paddleocrvl_project!(Matrix{Float32}(undef, feed, tokens), layer.gate_weight, nothing, normed2)
		up = paddleocrvl_project!(Matrix{Float32}(undef, feed, tokens), layer.up_weight, nothing, normed2)
		activated = similar(gate)
		@inbounds @simd for i in eachindex(gate)
			g = gate[i]
			activated[i] = g / (1.0f0 + exp(-g)) * up[i]
		end
		h .+= paddleocrvl_project!(projected, layer.down_weight, nothing, activated)
		push!(saved, PaddleDecoderSaved(input, inverse, normed, q, k, v, heads, middle, inverse2, normed2, gate, up))
	end
	last = h[:, outputs]
	inverse, final = Vector{Float32}(undef, length(outputs)), Matrix{Float32}(undef, width, length(outputs))
	paddleocrvl_rms_saved!(final, inverse, network.norm, last, network.rms_eps)
	logits = paddleocrvl_project!(Matrix{Float32}(undef, size(network.output_weight, 2), length(outputs)), network.output_weight, nothing, final)
	logits, (layers = saved, cosines = cosines, sines = sines, last = last, inverse = inverse, final = final, outputs = collect(Int, outputs))
end
