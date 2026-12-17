# A causal decoder of the Llama family in training, the decoder of PaddleOCR-VL (ERNIE-4.5) among them, and of Llama,
# Mistral and Qwen2: in each layer an RMS normalisation, attention of the queries to the keys and values of the tokens
# before and of the token itself, the keys and values in fewer heads than the queries (grouped-query attention), the
# queries and keys turned by rotary positions, then another RMS normalisation and a SwiGLU feed-forward layer, each
# part added to its input; then a last RMS normalisation and the output layer. Its forward pass over a whole sequence
# at once, as transformers 5.8.1 computes it in training (models/llama, models/paddleocr_vl, Apache License 2.0: see
# NOTICE.md), with the values of each layer kept for the backward pass. What differs from one model to another, how a
# token's positions become rotary angles, is given by the model.

# The parts of a decoder of the Llama family that its reading and its training share: a projection by a weight held
# as PyTorch stores it, in Float32 or bfloat16; the rotary turn of queries and keys; and grouped-query attention.

"""`transpose(weight) * x .+ bias` (weight as PyTorch stores it, (inputs, outputs)), written into `y`."""
function project_transposed!(y::AbstractMatrix{Float32}, weight::Matrix{Float32}, bias::Union{Nothing, Vector{Float32}}, x::AbstractMatrix{Float32})
	LinearAlgebra.mul!(y, transpose(weight), x)
	bias === nothing || (y .+= bias)
	y
end

"""The value of the bfloat16 `h` (its bits), as a Float32: exactly, as bfloat16 is Float32 cut to its first 16 bits."""
bf16(h::UInt16) = reinterpret(Float32, UInt32(h) << 16)

"""
`transpose(weight) * x .+ bias` for a weight held as bfloat16 (its bits): for one column, each output a sum over the
weight's column, the columns shared among the threads; for more, the weight turned into Float32 a block of outputs at a
time and multiplied by BLAS.
"""
function project_transposed!(y::AbstractMatrix{Float32}, weight::Matrix{UInt16}, bias::Union{Nothing, Vector{Float32}}, x::AbstractMatrix{Float32})
	inputs, outputs = size(weight)
	if size(x, 2) == 1
		chunks = collect(Iterators.partition(1:outputs, cld(outputs, 4 * Threads.nthreads())))
		Threads.@threads for chunk in chunks
			@inbounds for j in chunk
				s = 0.0f0
				@simd for i in 1:inputs
					s = muladd(bf16(weight[i, j]), x[i, 1], s)
				end
				y[j, 1] = s
			end
		end
	else
		block = min(outputs, 512)
		widened = Matrix{Float32}(undef, inputs, block)
		for from in 1:block:outputs
			to = min(from + block - 1, outputs)
			w = view(widened, :, 1:to - from + 1)
			@inbounds for (k, j) in enumerate(from:to)
				@simd for i in 1:inputs
					w[i, k] = bf16(weight[i, j])
				end
			end
			LinearAlgebra.mul!(view(y, from:to, :), transpose(w), x)
		end
	end
	bias === nothing || (y .+= bias)
	y
end

"""
`x` (heads × size, places) turned by the rotary angles `angles` (size ÷ 2, places) in place, as `rotate_half` turns
it: in each head, the dimension `d` of the first half and `d` of the second turned together by the angle `d`.
"""
function rotate_half!(x::AbstractMatrix{Float32}, cosines::AbstractMatrix{Float32}, sines::AbstractMatrix{Float32}, size_head::Int)
	half = size_head ÷ 2
	@inbounds for j in axes(x, 2), h in 0:Base.size(x, 1) ÷ size_head - 1
		o = h * size_head
		@simd for d in 1:half
			a, b = x[o + d, j], x[o + d + half, j]
			c, s = cosines[d, j], sines[d, j]
			x[o + d, j] = a * c - b * s
			x[o + d + half, j] = b * c + a * s
		end
	end
	x
end

"""
The attention of the queries `q` (heads × size, queries) to the keys `k` and values `v` (groups × size, keys), each
group of keys and values shared by `heads ÷ groups` heads of queries, written into `out` (heads × size, queries); with
`causal`, query `i` sees the keys up to `first + i` alone.
"""
function grouped_attention!(out::AbstractMatrix{Float32}, q::AbstractMatrix{Float32}, k::AbstractMatrix{Float32},
		v::AbstractMatrix{Float32}, heads::Int, groups::Int, size_head::Int; causal::Bool = false, first::Int = 1,
		scores::Matrix{Float32} = Matrix{Float32}(undef, size(k, 2), size(q, 2)))
	scale = Float32(size_head^-0.5)
	per = heads ÷ groups
	keys, queries = size(k, 2), size(q, 2)
	s = view(scores, 1:keys, 1:queries)
	for h in 1:heads
		r = (h - 1) * size_head + 1:h * size_head
		g = ((h - 1) ÷ per) * size_head + 1:((h - 1) ÷ per + 1) * size_head
		LinearAlgebra.mul!(s, transpose(view(k, g, :)), view(q, r, :), scale, false)
		if causal
			@inbounds for j in 1:queries, i in first + j + 1:keys
				s[i, j] = -Inf32
			end
		end
		trocr_softmax!(s)
		LinearAlgebra.mul!(view(out, r, :), view(v, g, :), s)
	end
	out
end

"""
The values of a layer of a causal decoder in a training forward pass that its backward pass reads, one column for each
token: its `input`; the inverse of the root mean square of each column of it (`inverse`) and its normalised form
(`normed`); the queries `q` and keys `k`, turned by their rotary positions, and the values `v`; the heads' outputs
before the output projection (`heads`); the state after the attention (`middle`), its inverse root mean squares
(`inverse2`) and normalised form (`normed2`); and the feed-forward layer's `gate` (before its SiLU) and `up`.
"""
struct CausalDecoderSaved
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
The RMS normalisation of each column of `x` by `weight` written into `y`, each column divided by the square root of
the mean of its squares plus `eps`, then multiplied by `weight`, in `Float32`; and the inverse of each column's root
mean square written into `inverse`, which the backward pass reads.
"""
function rms_norm_saved!(y::AbstractMatrix{Float32}, inverse::AbstractVector{Float32}, weight::AbstractVector{Float32},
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

# The bias of a projection of `layer`, or nothing when the layer has none (Llama and ERNIE-4.5 have none; Qwen2 has
# those of its queries, keys and values)
decoder_bias(layer, name::Symbol) = hasproperty(layer, name) ? getproperty(layer, name) : nothing

"""
	causal_decoder_forward(layers, x, cosines, sines, outputs; heads, kv_heads, head_size, eps, norm, output_weight)
		-> (logits, saved)

A causal decoder of the Llama family in training on the embedded tokens `x` (width, tokens), all at once, each token
attending to those before it and to itself: the `logits` (one row for each token of the vocabulary, one column for each
of the columns `outputs`) and what the backward pass reads (`saved`): the values of each layer
([`CausalDecoderSaved`](@ref)), the rotary `cosines` and `sines`, the state after the last layer at the columns
`outputs` (`last`), its inverse root mean squares and normalised form (`final`), and `outputs`.

`layers` are the decoder's layers, each with the fields `input_norm` and `post_norm` (the weights of its two RMS
normalisations) and `q_weight`, `k_weight`, `v_weight`, `o_weight`, `gate_weight`, `up_weight` and `down_weight`, as
PyTorch stores them, (inputs, outputs), `Float32` or bfloat16 as its bits (`UInt16`); and, if it has them, the biases
`q_bias`, `k_bias` and `v_bias`. `cosines` and `sines` (head_size ÷ 2, tokens) are the rotary angles of each token's
position, which the model gives: of a position in each of three sections (time, row and column) for PaddleOCR-VL and
Qwen2-VL, of one position for Llama. The queries are in `heads` heads and the keys and values in `kv_heads`, each of
`head_size`; `eps` is that of the RMS normalisations, `norm` the weight of the last, and `output_weight` the output
layer's (width, vocabulary).
"""
function causal_decoder_forward(layers::AbstractVector, x::AbstractMatrix{Float32}, cosines::AbstractMatrix{Float32},
		sines::AbstractMatrix{Float32}, outputs::AbstractVector{Int}; heads::Int, kv_heads::Int, head_size::Int, eps::Float32,
		norm::AbstractVector{Float32}, output_weight::AbstractMatrix)
	tokens = size(x, 2)
	size(cosines, 2) == tokens || throw(DimensionMismatch("$(tokens) tokens for the rotary angles of $(size(cosines, 2))."))
	all(i -> 1 <= i <= tokens, outputs) || throw(ArgumentError("The columns of the outputs are not among the $(tokens) tokens."))
	width = size(x, 1)
	rows_q, rows_kv = heads * head_size, kv_heads * head_size
	scores = Matrix{Float32}(undef, tokens, tokens)
	projected = Matrix{Float32}(undef, width, tokens)
	h = Matrix{Float32}(copy(x))
	saved = CausalDecoderSaved[]
	for layer in layers
		feed = size(layer.gate_weight, 2)
		input = copy(h)
		inverse, normed = Vector{Float32}(undef, tokens), Matrix{Float32}(undef, width, tokens)
		rms_norm_saved!(normed, inverse, layer.input_norm, h, eps)
		q = project_transposed!(Matrix{Float32}(undef, rows_q, tokens), layer.q_weight, decoder_bias(layer, :q_bias), normed)
		k = project_transposed!(Matrix{Float32}(undef, rows_kv, tokens), layer.k_weight, decoder_bias(layer, :k_bias), normed)
		v = project_transposed!(Matrix{Float32}(undef, rows_kv, tokens), layer.v_weight, decoder_bias(layer, :v_bias), normed)
		rotate_half!(q, cosines, sines, head_size)
		rotate_half!(k, cosines, sines, head_size)
		attended = grouped_attention!(Matrix{Float32}(undef, rows_q, tokens), q, k, v, heads, kv_heads, head_size;
			causal = true, first = 0, scores)
		h .+= project_transposed!(projected, layer.o_weight, nothing, attended)
		middle = copy(h)
		inverse2, normed2 = Vector{Float32}(undef, tokens), Matrix{Float32}(undef, width, tokens)
		rms_norm_saved!(normed2, inverse2, layer.post_norm, h, eps)
		gate = project_transposed!(Matrix{Float32}(undef, feed, tokens), layer.gate_weight, nothing, normed2)
		up = project_transposed!(Matrix{Float32}(undef, feed, tokens), layer.up_weight, nothing, normed2)
		activated = similar(gate)
		@inbounds @simd for i in eachindex(gate)
			g = gate[i]
			activated[i] = g / (1.0f0 + exp(-g)) * up[i]
		end
		h .+= project_transposed!(projected, layer.down_weight, nothing, activated)
		push!(saved, CausalDecoderSaved(input, inverse, normed, q, k, v, attended, middle, inverse2, normed2, gate, up))
	end
	last = h[:, outputs]
	inverse, final = Vector{Float32}(undef, length(outputs)), Matrix{Float32}(undef, width, length(outputs))
	rms_norm_saved!(final, inverse, norm, last, eps)
	logits = project_transposed!(Matrix{Float32}(undef, size(output_weight, 2), length(outputs)), output_weight, nothing, final)
	logits, (layers = saved, cosines = cosines, sines = sines, last = last, inverse = inverse, final = final, outputs = collect(Int, outputs))
end
