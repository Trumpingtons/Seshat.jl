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
function project_transposed!(y::AbstractMatrix, weight::AbstractMatrix, bias::Union{Nothing, AbstractVector}, x::AbstractMatrix)
	product_transposed!(y, weight, x)
	bias === nothing || (y .+= bias)
	y
end

"""
`transpose(weight) * x` written into `y`: by the array's own product (BLAS, or a device's) when `weight` and `x` are of
one element type; for a weight of another type, such as bfloat16, by [`each_widened_block`](@ref).
"""
product_transposed!(y::AbstractMatrix, weight::AbstractMatrix{T}, x::AbstractMatrix{T}) where {T} =
	LinearAlgebra.mul!(y, transpose(weight), x)

product_transposed!(y::AbstractMatrix, weight::AbstractMatrix, x::AbstractMatrix) =
	each_widened_block((w, columns) -> LinearAlgebra.mul!(view(y, columns, :), transpose(w), x), weight, x)

"""
`transpose(weight) * x` for a weight held in bfloat16 in the CPU's memory and one column: each output a sum over the
weight's column, each weight turned into Float32 exactly (bfloat16 is Float32 cut to its first 16 bits), the columns
shared among the threads; for more columns, by [`each_widened_block`](@ref) and BLAS.
"""
function product_transposed!(y::AbstractMatrix{Float32}, weight::Matrix{BFloat16}, x::AbstractMatrix{Float32})
	size(x, 2) == 1 || return each_widened_block((w, columns) -> LinearAlgebra.mul!(view(y, columns, :), transpose(w), x), weight, x)
	inputs, outputs = size(weight)
	chunks = collect(Iterators.partition(1:outputs, cld(outputs, 4 * Threads.nthreads())))
	Threads.@threads for chunk in chunks
		@inbounds for j in chunk
			s = 0.0f0
			@simd for i in 1:inputs
				s = muladd(Float32(weight[i, j]), x[i, 1], s)
			end
			y[j, 1] = s
		end
	end
	y
end

"""
	each_widened_block(f, weight, x; block = 512)

`f(w, columns)` for each block of up to `block` columns of `weight`, `w` those columns turned into the element type of
`x`, in an array of its kind (in the CPU's memory or a device's): the products of a weight held in a narrower type, such
as bfloat16, with values of `x`'s type, by the array's own product, a block at a time, so that the whole weight is never
held widened ([`widen!`](@ref)).
"""
function each_widened_block(f, weight::AbstractMatrix, x::AbstractArray; block::Int = 512)
	inputs, outputs = size(weight)
	n = min(outputs, block)
	buffer = similar(x, inputs, n)
	for from in 1:n:outputs
		to = min(from + n - 1, outputs)
		w = to - from + 1 == n ? buffer : similar(x, inputs, to - from + 1)
		widen!(w, view(weight, :, from:to))
		f(w, from:to)
	end
	nothing
end

"""
`x` (heads × size, places) turned by the rotary angles `angles` (size ÷ 2, places) in place, as `rotate_half` turns
it: in each head, the dimension `d` of the first half and `d` of the second turned together by the angle `d`. On the
CPU by a loop; on a device by broadcasts over the heads.
"""
function rotate_half!(x::AbstractMatrix, cosines::AbstractMatrix, sines::AbstractMatrix, size_head::Int)
	half = size_head ÷ 2
	if !host_array(x)
		X = reshape(x, size_head, :, size(x, 2))
		a, b = view(X, 1:half, :, :), view(X, half + 1:size_head, :, :)
		c, s = reshape(cosines[1:half, axes(x, 2)], half, 1, :), reshape(sines[1:half, axes(x, 2)], half, 1, :)
		turned = a .* c .- b .* s
		b .= b .* c .+ a .* s
		a .= turned
		return x
	end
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
`causal`, query `i` sees the keys up to `first + i` alone ([`hide_later_keys!`](@ref) on a device). Multi-head attention
is the attention of as many groups as heads, as TrOCR's, RoBERTa's and the Vision Transformers'. The scores of each
head in turn are in `scores` (keys, queries, or more rows and columns, of which the first).
"""
function grouped_attention!(out::AbstractMatrix, q::AbstractMatrix, k::AbstractMatrix,
		v::AbstractMatrix, heads::Int, groups::Int, size_head::Int; causal::Bool = false, first::Int = 1,
		scores::AbstractMatrix = similar(q, size(k, 2), size(q, 2)))
	scale = Float32(size_head^-0.5)
	per = heads ÷ groups
	keys, queries = size(k, 2), size(q, 2)
	s = view(scores, 1:keys, 1:queries)
	for h in 1:heads
		r = (h - 1) * size_head + 1:h * size_head
		g = ((h - 1) ÷ per) * size_head + 1:((h - 1) ÷ per + 1) * size_head
		LinearAlgebra.mul!(s, transpose(view(k, g, :)), view(q, r, :), scale, false)
		if causal && !host_array(s)
			hide_later_keys!(s, first)
		elseif causal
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
	device_attention!(out, q, k, v, heads, size_head; visible = size(k, 2))

The multi-head attention of the queries `q` (heads × size, queries) to the keys `k` and values `v`, written into `out`
(heads × size, queries): `k` and `v` (heads × size, keys) shared by every query, or (heads × size, keys, groups), the
queries in as many groups of equal size, in order, each group to its own keys (one query each: a beam to its own
cache; the beams of a line each: a line's beams to its image). On a device, every head of every query at once, in
products of matrices (`NNlib.batched_mul`, the vendor's batched products on CUDA, AMD and Metal), the keys and values
in their own arrays, a cache's among them, nothing copied; where [`grouped_attention!`](@ref) launches four kernels for
each head. Each query is spread into a column for each head, zero outside the head's rows (`spread`), so that one
product gives the scores of every head (keys, heads, queries), softmax over the keys, and one more the values of every
head, of which each head's own rows are kept; the keys after the first `visible` hidden, as the places of a cache of
fixed size not yet written.
"""
function device_attention!(out::AbstractMatrix, q::AbstractMatrix, k::AbstractArray, v::AbstractArray, heads::Int, size_head::Int;
		visible::Int = size(k, 2))
	width, queries = size(q)
	places, groups = size(k, 2), size(k, 3)
	each = queries ÷ groups
	# each row of its head's column alone, the rows and heads as ranges in the broadcast, which a kernel takes
	rows, columns = reshape(1:width, :, 1, 1), reshape(1:heads, 1, :, 1)
	spread = ifelse.(cld.(rows, size_head) .== columns, reshape(q, width, 1, queries), 0.0f0)
	k3, v3 = reshape(k, width, places, groups), reshape(v, width, places, groups)
	s = reshape(NNlib.batched_mul(NNlib.batched_transpose(k3), reshape(spread, width, heads * each, groups)), places, heads, queries)
	scale = Float32(size_head^-0.5)
	s = visible < places ? ifelse.(reshape(1:places, :, 1, 1) .> visible, -Inf32, s .* scale) : s .* scale
	s = exp.(s .- maximum(s; dims = 1))
	s = s ./ sum(s; dims = 1)
	r = reshape(NNlib.batched_mul(v3, reshape(s, places, heads * each, groups)), width, heads, queries)
	out .= reshape(sum(ifelse.(cld.(rows, size_head) .== columns, r, 0.0f0); dims = 2), width, queries)
	out
end

"""
The values of a layer of a causal decoder in a training forward pass that its backward pass reads, one column for each
token: its `input`; the inverse of the root mean square of each column of it (`inverse`) and its normalised form
(`normed`); the queries `q` and keys `k`, turned by their rotary positions, and the values `v`; the heads' outputs
before the output projection (`heads`); the state after the attention (`middle`), its inverse root mean squares
(`inverse2`) and normalised form (`normed2`); and the feed-forward layer's `gate` (before its SiLU) and `up`. They
are arrays of the kind of the decoder's input (`M` and `V`).
"""
struct CausalDecoderSaved{M <: AbstractMatrix, V <: AbstractVector}
	input::M
	inverse::V
	normed::M
	q::M
	k::M
	v::M
	heads::M
	middle::M
	inverse2::V
	normed2::M
	gate::M
	up::M
end

"""`silu(g) * u`, the SwiGLU of the gate `g` and the value `u` of a feed-forward layer, `silu(g) = g σ(g)`."""
@inline swiglu(g, u) = g / (1.0f0 + exp(-g)) * u

"""
	swiglu_gradients(d, g, u) -> (dg, du)

The gradients of the gates `g` and values `u` of [`swiglu`](@ref) from `d`, that of its output, `d u σ(g) (1 + g (1 -
σ(g)))` and `d g σ(g)`, σ once for both: by one loop on the CPU, where broadcasts take 0.9% longer, and by broadcasts on
a device.
"""
function swiglu_gradients(d::AbstractArray, g::AbstractArray, u::AbstractArray)
	if all(host_array, (d, g, u))
		dg, du = similar(d), similar(d)
		@inbounds @simd for i in eachindex(d)
			v = g[i]
			σ = 1.0f0 / (1.0f0 + exp(-v))
			du[i] = d[i] * v * σ
			dg[i] = d[i] * u[i] * σ * (1.0f0 + v * (1.0f0 - σ))
		end
		return dg, du
	end
	σ = inv.(1.0f0 .+ exp.(.-g))
	d .* u .* σ .* (1.0f0 .+ g .* (1.0f0 .- σ)), d .* g .* σ
end

"""
The RMS normalisation of each column of `x` by `weight` written into `y`, each column divided by the square root of
the mean of its squares plus `eps`, then multiplied by `weight`; and the inverse of each column's root mean square
written into `inverse`, which the backward pass reads: a reduction over each column and a broadcast, on any device.
"""
function rms_norm_saved!(y::AbstractMatrix, inverse::AbstractVector, weight::AbstractVector,
		x::AbstractMatrix, eps::Real)
	r = reshape(inverse, 1, :)
	r .= inv.(sqrt.(sum(abs2, x; dims = 1) ./ size(x, 1) .+ eps))
	y .= weight .* (x .* r)
end

"""
The bias `name` of `layer`, or `nothing` when it has none: the decoders of Llama and ERNIE-4.5 have none, Qwen2's
those of its queries, keys and values.
"""
layer_bias(layer, name::Symbol) = hasproperty(layer, name) ? getproperty(layer, name) : nothing

"""
	causal_decoder_forward(layers, x, cosines, sines, outputs; heads, kv_heads, head_size, eps, norm, output_weight,
		cache = nothing, save = true) -> (logits, saved)

A causal decoder of the Llama family, in training and in reading, on the embedded tokens `x` (width, tokens), all at
once, each token attending to those before it and to itself: the `logits` (one row for each token of the vocabulary, one column for each
of the columns `outputs`) and what the backward pass reads (`saved`): the values of each layer
([`CausalDecoderSaved`](@ref)), the rotary `cosines` and `sines`, the state after the last layer at the columns
`outputs` (`last`), its inverse root mean squares and normalised form (`final`), and `outputs`.

`layers` are the decoder's layers, each with the fields `input_norm` and `post_norm` (the weights of its two RMS
normalisations) and `q_weight`, `k_weight`, `v_weight`, `o_weight`, `gate_weight`, `up_weight` and `down_weight`, as
PyTorch stores them, (inputs, outputs), in `Float32` or bfloat16; and, if it has them, the biases
`q_bias`, `k_bias` and `v_bias`. `cosines` and `sines` (head_size ÷ 2, tokens) are the rotary angles of each token's
position, which the model gives: of a position in each of three sections (time, row and column) for PaddleOCR-VL and
Qwen2-VL, of one position for Llama. The queries are in `heads` heads and the keys and values in `kv_heads`, each of
`head_size`; `eps` is that of the RMS normalisations, `norm` the weight of the last, and `output_weight` the output
layer's (width, vocabulary).
In reading, `save = false`: nothing kept (`saved` is `nothing`), the arrays of one layer those of the next; with a
`cache` ([`KeyValueCache`](@ref) of one beam), the tokens of `x` come after those it holds, attend to them too, and
their keys and values are written into it after them.
"""
function causal_decoder_forward(layers::AbstractVector, x::AbstractMatrix, cosines::AbstractMatrix,
		sines::AbstractMatrix, outputs::AbstractVector{Int}; heads::Int, kv_heads::Int, head_size::Int, eps::Float32,
		norm::AbstractVector, output_weight::AbstractMatrix, cache::Union{Nothing, KeyValueCache} = nothing, save::Bool = true)
	tokens = size(x, 2)
	size(cosines, 2) == tokens || throw(DimensionMismatch("$(tokens) tokens for the rotary angles of $(size(cosines, 2))."))
	all(i -> 1 <= i <= tokens, outputs) || throw(ArgumentError("The columns of the outputs are not among the $(tokens) tokens."))
	width = size(x, 1)
	rows_q, rows_kv = heads * head_size, kv_heads * head_size
	feed = size(first(layers).gate_weight, 2)
	# with a cache, the tokens of `x` after those it holds, their keys and values written into it
	start = cache === nothing ? 0 : cache.length
	cache === nothing || make_room!(cache, start + tokens)
	scores = similar(x, start + tokens, tokens)
	projected = similar(x, width, tokens)
	h = copyto!(similar(x), x)
	saved = save ? CausalDecoderSaved{typeof(h), typeof(similar(h, 0))}[] : nothing
	# the arrays of a layer: new ones for each layer when they are kept, else the same ones for all
	fresh(rows) = similar(h, rows, tokens)
	shared = save ? nothing : (inverse = similar(h, tokens), normed = fresh(width), q = fresh(rows_q), k = fresh(rows_kv),
		v = fresh(rows_kv), attended = fresh(rows_q), gate = fresh(feed), up = fresh(feed))
	array(name, rows) = save ? fresh(rows) : getfield(shared, name)
	for (l, layer) in enumerate(layers)
		input = save ? copy(h) : nothing
		inverse, normed = save ? similar(h, tokens) : shared.inverse, array(:normed, width)
		rms_norm_saved!(normed, inverse, layer.input_norm, h, eps)
		q = project_transposed!(array(:q, rows_q), layer.q_weight, layer_bias(layer, :q_bias), normed)
		if cache === nothing
			k, v = array(:k, rows_kv), array(:v, rows_kv)
			keys, values = k, v
		else
			all_keys, all_values = one_beam(cache, l)
			k, v = view(all_keys, :, start + 1:start + tokens), view(all_values, :, start + 1:start + tokens)
			keys, values = view(all_keys, :, 1:start + tokens), view(all_values, :, 1:start + tokens)
		end
		project_transposed!(k, layer.k_weight, layer_bias(layer, :k_bias), normed)
		project_transposed!(v, layer.v_weight, layer_bias(layer, :v_bias), normed)
		rotate_half!(q, cosines, sines, head_size)
		rotate_half!(k, cosines, sines, head_size)
		attended = grouped_attention!(array(:attended, rows_q), q, keys, values, heads, kv_heads, head_size;
			causal = true, first = start, scores)
		h .+= project_transposed!(projected, layer.o_weight, nothing, attended)
		middle = save ? copy(h) : nothing
		inverse2, normed2 = save ? similar(h, tokens) : shared.inverse, array(:normed, width)
		rms_norm_saved!(normed2, inverse2, layer.post_norm, h, eps)
		gate = project_transposed!(array(:gate, feed), layer.gate_weight, nothing, normed2)
		up = project_transposed!(array(:up, feed), layer.up_weight, nothing, normed2)
		# SwiGLU into the gate's array when nothing is kept
		activated = elementwise!(swiglu, save ? similar(gate) : gate, gate, up)
		h .+= project_transposed!(projected, layer.down_weight, nothing, activated)
		save && push!(saved, CausalDecoderSaved(input, inverse, normed, q, k, v, attended, middle, inverse2, normed2, gate, up))
	end
	cache === nothing || (cache.length = start + tokens)
	last = h[:, outputs]
	inverse, final = similar(h, length(outputs)), similar(h, width, length(outputs))
	rms_norm_saved!(final, inverse, norm, last, eps)
	logits = project_transposed!(similar(h, size(output_weight, 2), length(outputs)), output_weight, nothing, final)
	save || return logits, nothing
	logits, (layers = saved, cosines = cosines, sines = sines, last = last, inverse = inverse, final = final, outputs = collect(Int, outputs))
end

# --- Rotary angles -------------------------------------------------------------------------------------------------------

"""
	sectioned_rotary_angles(inv_freq, sections, positions) -> (cosines, sines)

The rotary cosines and sines (frequencies, tokens) of the `positions` (one row for each section, one column for each
token) by the frequencies `inv_freq`, the first `sections[1]` turned by each token's position in the first section,
the next `sections[2]` by its position in the second, and so on, as Qwen2-VL's multimodal rotary positions turn them
(time, row and column); with one section, as Llama's turn them by one position.
"""
function sectioned_rotary_angles(inv_freq::AbstractVector, sections, positions::AbstractMatrix{<:Integer})
	sum(sections) == length(inv_freq) || throw(ArgumentError("Sections of $(sum(sections)) frequencies for $(length(inv_freq))."))
	size(positions, 1) == length(sections) || throw(ArgumentError("$(size(positions, 1)) rows of positions for $(length(sections)) sections."))
	ends = cumsum(collect(sections))
	angles = Matrix{Float32}(undef, length(inv_freq), size(positions, 2))
	for j in axes(positions, 2), i in eachindex(inv_freq)
		angles[i, j] = Float32(positions[searchsortedfirst(ends, i), j]) * inv_freq[i]
	end
	cos.(angles), sin.(angles)
end

# --- The backward pass -------------------------------------------------------------------------------------------------

"""
`weight * d`, the gradient of the input of the projection `transpose(weight) * x` (weight held as PyTorch stores it,
(inputs, outputs)) whose output's gradient is `d`, written into `dx`, or added to it with `add`; a weight of another
element type than `d`, such as bfloat16, turned into it a block of outputs at a time ([`each_widened_block`](@ref)).
"""
project_transposed_backward!(dx::AbstractMatrix, weight::AbstractMatrix{T}, d::AbstractMatrix{T}; add::Bool = false) where {T} =
	LinearAlgebra.mul!(dx, weight, d, true, add)

function project_transposed_backward!(dx::AbstractMatrix, weight::AbstractMatrix, d::AbstractMatrix; add::Bool = false)
	each_widened_block(weight, d) do w, columns
		LinearAlgebra.mul!(dx, w, view(d, columns, :), true, add || first(columns) > 1)
	end
	dx
end

"""
Where the gradients of a network's parameters go in its backward pass: to an array of its own for each parameter in
`arrays` (parameter => its gradient, of its size), added to it; to the adapters of `lora`
([`LoRA`](@ref), [`lora_gradient!`](@ref)) for each weight it adapts, without the gradient of the weight itself;
and nowhere for a parameter in neither, which is not trained.
"""
struct ParameterGradients
	arrays::IdDict{Any, Any}
	adapters::IdDict{Any, Vector{LoRAAdapter}}
end

"""
	ParameterGradients(; arrays = IdDict(), lora = nothing)

The gradients of the parameters `arrays` holds a place for (parameter => an array of its size), and of the adapters
of `lora`, each found from the weight it adapts.
"""
function ParameterGradients(; arrays::IdDict = IdDict{Any, Any}(), lora = nothing)
	adapters = IdDict{Any, Vector{LoRAAdapter}}()
	if lora !== nothing
		for a in lora.adapters
			push!(get!(() -> LoRAAdapter[], adapters, a.weight), a)
		end
	end
	ParameterGradients(arrays, adapters)
end

"""
The gradient of the weight `weight` (held (inputs, outputs)) of the projection `transpose(weight) * x`, whose output's
gradient is `d`, added where `gradients` keeps it: `x * transpose(d)` to its array, or the gradients of its adapters'
A and B from their columns of it; nothing for a weight not trained.
"""
function add_projection_gradient!(gradients::ParameterGradients, weight::AbstractMatrix, d::AbstractMatrix, x::AbstractMatrix)
	g = get(gradients.arrays, weight, nothing)
	g === nothing || LinearAlgebra.mul!(g, x, transpose(d), true, true)
	for a in get(gradients.adapters, weight, ())
		lora_gradient!(a, view(d, a.rows, :), x)
	end
	gradients
end

"""The gradient `g` of the vector `v` (a bias, the weight of a normalisation) added where `gradients` keeps it."""
function add_vector_gradient!(gradients::ParameterGradients, v::AbstractVector, g::AbstractVector)
	target = get(gradients.arrays, v, nothing)
	target === nothing || (target .+= g)
	gradients
end

"""The gradient of the `bias` of a layer whose output's gradient is `d`, each row's sum, added where `gradients` keeps it."""
function add_bias_gradient!(gradients::ParameterGradients, bias::Union{Nothing, AbstractVector}, d::AbstractMatrix)
	target = bias === nothing ? nothing : get(gradients.arrays, bias, nothing)
	target === nothing || add_row_sums!(target, d)
	gradients
end

"""
The backward pass of [`rms_norm_saved!`](@ref): from `dy`, the gradient of the normalised `y = weight .* x .* r` of
each column of `x` (r its inverse root mean square, `inverse`), the gradient of `x` written into `dx`, or added to it
with `add`, `r (dy .* weight) - r³ x mean((dy .* weight) .* x)` in each column; and that of `weight`, the sum over the
columns of `dy .* x .* r`, given to `gradients`: by reductions and broadcasts on any device, a column at a time on the CPU.
"""
function rms_norm_backward!(dx::AbstractMatrix, dy::AbstractMatrix, x::AbstractMatrix,
		inverse::AbstractVector, weight::AbstractVector, gradients::ParameterGradients; add::Bool = false)
	gw = haskey(gradients.arrays, weight) ? zeros_like(dy, length(weight)) : nothing
	if all(host_array, (dx, dy, x, inverse, weight))
		rms_norm_backward_columns!(dx, dy, x, inverse, weight, gw, add)
	else
		r = reshape(inverse, 1, :)
		gw === nothing || (gw .+= vec(sum(dy .* x .* r; dims = 2)))
		c = r .* r .* r .* sum(dy .* weight .* x; dims = 1) ./ size(x, 1)
		add ? (dx .+= r .* dy .* weight .- c .* x) : (dx .= r .* dy .* weight .- c .* x)
	end
	gw === nothing || add_vector_gradient!(gradients, weight, gw)
	dx
end

# rms_norm_backward! on the CPU, a column at a time, the weight's gradient added to `gw` (unless `nothing`) in the same
# pass: four times as fast there as the reductions and broadcasts, which make arrays of the size of `dy`
function rms_norm_backward_columns!(dx, dy, x, inverse, weight, gw, add::Bool)
	n = Float32(size(x, 1))
	@inbounds for j in axes(x, 2)
		r = inverse[j]
		s = 0.0f0
		@simd for i in axes(x, 1)
			s += dy[i, j] * weight[i] * x[i, j]
		end
		c = r * r * r * s / n
		if add
			@simd for i in axes(x, 1)
				dx[i, j] += r * dy[i, j] * weight[i] - c * x[i, j]
			end
		else
			@simd for i in axes(x, 1)
				dx[i, j] = r * dy[i, j] * weight[i] - c * x[i, j]
			end
		end
		if gw !== nothing
			@simd for i in axes(x, 1)
				gw[i] += dy[i, j] * x[i, j] * r
			end
		end
	end
	dx
end

"""
The backward pass of [`grouped_attention!`](@ref), with `causal` from its start (each query sees the keys up to its
own), else each query seeing every key: from `dout` (heads × size, queries), the gradients of the queries `q` written
into `dq` and of the keys `k` and values `v` into `dk` and `dv` (groups × size, keys), each head's softmax computed
again from `q` and `k`. Each head's products by the array's own (BLAS, or a device's); its mask, softmax and the
softmax's backward pass by loops on the CPU and by reductions and broadcasts on a device.
"""
function grouped_attention_backward!(dq::AbstractMatrix, dk::AbstractMatrix, dv::AbstractMatrix,
		dout::AbstractMatrix, q::AbstractMatrix, k::AbstractMatrix, v::AbstractMatrix,
		heads::Int, groups::Int, size_head::Int; causal::Bool = true)
	scale = Float32(size_head^-0.5)
	per = heads ÷ groups
	keys, queries = size(k, 2), size(q, 2)
	P = similar(q, keys, queries)
	dP = similar(P)
	fill!(dk, 0.0f0)
	fill!(dv, 0.0f0)
	for h in 1:heads
		r = (h - 1) * size_head + 1:h * size_head
		g = ((h - 1) ÷ per) * size_head + 1:((h - 1) ÷ per + 1) * size_head
		LinearAlgebra.mul!(P, transpose(view(k, g, :)), view(q, r, :), scale, false)
		if causal && !host_array(P)
			hide_later_keys!(P, 0)
		elseif causal
			@inbounds for j in 1:queries, i in j + 1:keys
				P[i, j] = -Inf32
			end
		end
		trocr_softmax!(P)
		d = view(dout, r, :)
		LinearAlgebra.mul!(view(dv, g, :), d, transpose(P), 1.0f0, 1.0f0)
		LinearAlgebra.mul!(dP, transpose(view(v, g, :)), d)
		# the softmax's backward pass, column by column: dS = P (dP - Σ P dP)
		if host_array(P)
			@inbounds for j in 1:queries
				s = 0.0f0
				@simd for i in 1:keys
					s += P[i, j] * dP[i, j]
				end
				@simd for i in 1:keys
					dP[i, j] = P[i, j] * (dP[i, j] - s)
				end
			end
		else
			softmax_backward!(dP, P)
		end
		LinearAlgebra.mul!(view(dq, r, :), view(k, g, :), dP, scale, false)
		LinearAlgebra.mul!(view(dk, g, :), view(q, r, :), transpose(dP), scale, 1.0f0)
	end
	dq, dk, dv
end

"""
	causal_decoder_backward!(gradients, dlogits, saved, layers; heads, kv_heads, head_size, norm, output_weight) -> dx

The backward pass of [`causal_decoder_forward`](@ref) from `dlogits`, the gradient of its logits (as
[`token_cross_entropy!`](@ref) leaves them), with what it kept (`saved`): the gradients of the parameters given to
`gradients` ([`ParameterGradients`](@ref)), each weight's in full, or its LoRA adapters' alone, or none; and the
gradient of the embedded tokens `x` returned (width, tokens), which goes on to what made them, as the image's tokens
go to PaddleOCR-VL's encoder. Weights held as bfloat16 are multiplied by in `Float32`, a block at a time.
"""
function causal_decoder_backward!(gradients::ParameterGradients, dlogits::AbstractMatrix, saved, layers::AbstractVector;
		heads::Int, kv_heads::Int, head_size::Int, norm::AbstractVector, output_weight::AbstractMatrix)
	first_saved = first(saved.layers)
	width, tokens = size(first_saved.input)
	# the output layer and the last normalisation, at the columns of the outputs
	dfinal = project_transposed_backward!(similar(dlogits, width, length(saved.outputs)), output_weight, dlogits)
	add_projection_gradient!(gradients, output_weight, dlogits, saved.final)
	dlast = rms_norm_backward!(similar(dfinal), dfinal, saved.last, saved.inverse, norm, gradients)
	dh = zeros_like(dlogits, width, tokens)
	for (c, j) in enumerate(saved.outputs)
		view(dh, :, j) .+= view(dlast, :, c)
	end
	negative = -saved.sines
	dnormed = similar(dlogits, width, tokens)
	for l in length(layers):-1:1
		layer, s = layers[l], saved.layers[l]
		feed = size(s.gate, 1)
		# the feed-forward layer: out = middle + downᵀ (silu(gate) .* up)
		activated = elementwise!(swiglu, similar(s.gate), s.gate, s.up)
		dactivated = project_transposed_backward!(similar(s.gate), layer.down_weight, dh)
		add_projection_gradient!(gradients, layer.down_weight, dh, activated)
		dgate, dup = swiglu_gradients(dactivated, s.gate, s.up)
		project_transposed_backward!(dnormed, layer.gate_weight, dgate)
		project_transposed_backward!(dnormed, layer.up_weight, dup; add = true)
		add_projection_gradient!(gradients, layer.gate_weight, dgate, s.normed2)
		add_projection_gradient!(gradients, layer.up_weight, dup, s.normed2)
		# dh is now the gradient of `middle`: its own, and through the second normalisation
		rms_norm_backward!(dh, dnormed, s.middle, s.inverse2, layer.post_norm, gradients; add = true)
		# the attention: middle = input + oᵀ attention(q, k, v)
		dattended = project_transposed_backward!(similar(s.heads), layer.o_weight, dh)
		add_projection_gradient!(gradients, layer.o_weight, dh, s.heads)
		dq, dk, dv = similar(s.q), similar(s.k), similar(s.v)
		grouped_attention_backward!(dq, dk, dv, dattended, s.q, s.k, s.v, heads, kv_heads, head_size)
		# the rotary turn undone on the gradients: turned back by the same angles
		rotate_half!(dq, saved.cosines, negative, head_size)
		rotate_half!(dk, saved.cosines, negative, head_size)
		for (weight, bias, d) in ((layer.q_weight, layer_bias(layer, :q_bias), dq), (layer.k_weight, layer_bias(layer, :k_bias), dk),
				(layer.v_weight, layer_bias(layer, :v_bias), dv))
			add_projection_gradient!(gradients, weight, d, s.normed)
			bias === nothing || add_vector_gradient!(gradients, bias, vec(sum(d; dims = 2)))
		end
		project_transposed_backward!(dnormed, layer.q_weight, dq)
		project_transposed_backward!(dnormed, layer.k_weight, dk; add = true)
		project_transposed_backward!(dnormed, layer.v_weight, dv; add = true)
		# dh becomes the gradient of the layer's input: its own, and through the first normalisation
		rms_norm_backward!(dh, dnormed, s.input, s.inverse, layer.input_norm, gradients; add = true)
	end
	dh
end

"""
	causal_decoder_gradient!(gradients, layers, x, cosines, sines, outputs, targets; scale = 1, smoothing = 0, kwargs...)
		-> (loss, dx)

The loss of a causal decoder of the Llama family on the embedded tokens `x`, the cross-entropy of the tokens
`targets` (rows from 1, 0 for a place left out) at the columns `outputs` ([`token_cross_entropy!`](@ref)), and its
gradients times `scale`: those of the parameters given to `gradients` ([`ParameterGradients`](@ref)), and that of
`x`, returned. `kwargs` are those of [`causal_decoder_forward`](@ref): `heads`, `kv_heads`, `head_size`, `eps`,
`norm` and `output_weight`.
"""
function causal_decoder_gradient!(gradients::ParameterGradients, layers::AbstractVector, x::AbstractMatrix,
		cosines::AbstractMatrix, sines::AbstractMatrix, outputs::AbstractVector{Int},
		targets::AbstractVector{<:Integer}; scale::Real = 1, smoothing::Real = 0, heads::Int, kv_heads::Int, head_size::Int,
		eps::Float32, norm::AbstractVector, output_weight::AbstractMatrix)
	logits, saved = causal_decoder_forward(layers, x, cosines, sines, outputs; heads, kv_heads, head_size, eps, norm, output_weight)
	loss = token_cross_entropy!(logits, targets; scale, smoothing)
	loss, causal_decoder_backward!(gradients, logits, saved, layers; heads, kv_heads, head_size, norm, output_weight)
end

"""
	causal_decoder_linear_layers(layers; prefix = "model.layers.") -> Vector

The linear layers of the decoder's `layers` as [`lora`](@ref) takes them, `(name, weight, columns, true)`, the weight
held (inputs, outputs), its columns the layer's outputs: the attention's `q_proj`, `k_proj`, `v_proj` and `o_proj`
and the feed-forward layer's `gate_proj`, `up_proj` and `down_proj` of each layer, named as transformers names them
after `prefix` and the layer's number from 0, as peft names its adapters. The weights adapted are those the network
reads, in `Float32`.
"""
function causal_decoder_linear_layers(layers::AbstractVector; prefix::AbstractString = "model.layers.")
	named = Tuple{String, AbstractMatrix, UnitRange{Int}, Bool}[]
	for (l, layer) in enumerate(layers)
		for (part, field) in (("self_attn.q_proj", :q_weight), ("self_attn.k_proj", :k_weight), ("self_attn.v_proj", :v_weight),
				("self_attn.o_proj", :o_weight), ("mlp.gate_proj", :gate_weight), ("mlp.up_proj", :up_weight), ("mlp.down_proj", :down_weight))
			push!(named, transposed_linear_layer("$(prefix)$(l - 1).$(part)", getproperty(layer, field)))
		end
	end
	named
end

"""A linear layer `(name, weight, columns, true)` as [`lora`](@ref) takes it, of a weight held (inputs, outputs)."""
transposed_linear_layer(name::AbstractString, w::AbstractMatrix) = (String(name), w, 1:size(w, 2), true)
