# One block of a Transformer encoder normalised before each of its two parts, read and trained: that of the Vision
# Transformers (ViT, DINOv2, DINOv3, vit.jl) and that of the vision encoders of the SigLIP family (PaddleOCR-VL's,
# vision_encoder.jl). Each kind of block says how its weights are applied, through the methods below; the caller gives
# the arrays the block writes into, the rotary turn of its queries and keys, and the spans of tokens that attend to
# each other.

"""
`x` (rows, columns) through the linear layer `part` of the block `b` (`:q`, `:k`, `:v`, `:out` or `:fc2`), written into
`y`. Of a layer of the SigLIP family, its weight held as PyTorch stores it, (inputs, outputs), in `Float32` or bfloat16,
and its bias, when it has one ([`project_transposed!`](@ref)).
"""
block_project!(y::AbstractMatrix, b, part::Symbol, x::AbstractMatrix) =
	project_transposed!(y, getproperty(b, Symbol(part, :_weight)), layer_bias(b, Symbol(part, :_bias)), x)

"""The outputs of the linear layer `part` of the block `b`."""
block_rows(b, part::Symbol) = size(getproperty(b, Symbol(part, :_weight)), 2)

"""The first layer of the feed-forward layer of the block `b` on `x`, written into `hidden`."""
block_first!(hidden::AbstractMatrix, b, x::AbstractMatrix) = project_transposed!(hidden, b.fc1_weight, layer_bias(b, :fc1_bias), x)

"""The outputs of the first layer of the feed-forward layer of the block `b`, and of its activation."""
block_widths(b) = (n = size(b.fc1_weight, 2); (n, n))

"""Whether the feed-forward layer of the block `b` is SwiGLU, SiLU of a gate times the rest ([`vit_swiglu!`](@ref))."""
block_swiglu(b) = false

"""The LayerScale of the attention (`part` 1) or of the feed-forward layer (2) of the block `b`; `nothing` for none."""
block_scale(b, part::Int) = nothing

"""`x`, times `scale` when there is one, added to the running sum `h`."""
add_part!(h::AbstractMatrix, scale, x::AbstractMatrix) = scale === nothing || isempty(scale) ? (h .+= x) : (h .+= scale .* x)

"""
	spans_attention!(out, q, k, v, heads, size_head, spans)

The multi-head attention of the tokens of each of `spans` (ranges of columns of `q`, `k` and `v`, heads × size, tokens,
in a vector or a tuple, as PaddleOCR-VL's vision encoder gives its one span) to each other, written into `out`, on a device whose `encoder_attention` is `:batched` ([`device_tuning`](@ref)): every
head of a span at once, and every span at once when they are of one length and follow each other from the first
column, as a TrOCR group's lines; in batched products of matrices ([`batched_product`](@ref)), each head of each span its own
matrix (size, tokens), where [`grouped_attention!`](@ref) launches four kernels for each head of each span.
"""
function spans_attention!(out::AbstractMatrix, q::AbstractMatrix, k::AbstractMatrix, v::AbstractMatrix, heads::Int, size_head::Int,
		spans::Union{AbstractVector{<:AbstractUnitRange}, Tuple{Vararg{AbstractUnitRange}}})
	together = allequal(length.(spans)) && first(first(spans)) == 1 && all(i -> first(spans[i]) == last(spans[i - 1]) + 1, 2:length(spans))
	if together
		columns = 1:last(last(spans))
		attend_spans!(view(out, :, columns), view(q, :, columns), view(k, :, columns), view(v, :, columns), heads, size_head,
			length(first(spans)))
	else
		for r in spans
			attend_spans!(view(out, :, r), view(q, :, r), view(k, :, r), view(v, :, r), heads, size_head, length(r))
		end
	end
	out
end

# the attention of spans of `tokens` columns each, one after the other, to themselves, every head of every span at once:
# each head of each span a matrix (size, tokens) of its own, the scores (keys, queries) of each, softmax over the keys
function attend_spans!(out, q, k, v, heads::Int, size_head::Int, tokens::Int)
	spans = size(q, 2) ÷ tokens
	by_head(x) = reshape(permutedims(reshape(x, size_head, heads, tokens, spans), (1, 3, 2, 4)), size_head, tokens, heads * spans)
	qh, kh, vh = by_head(q), by_head(k), by_head(v)
	scale = Float32(size_head^-0.5)
	s = batched_product(kh, qh; transpose_a = true)
	s .= exp.((s .- maximum(s; dims = 1)) .* scale)
	s ./= sum(s; dims = 1)
	o = batched_product(vh, s)
	out .= reshape(permutedims(reshape(o, size_head, tokens, heads, spans), (1, 3, 2, 4)), size_head * heads, tokens * spans)
	out
end

"""
	encoder_block_forward!(h, b, array; heads, kv_heads = heads, spans, scores, rotate! = nothing, activation, keep, threads = false)

The block `b` of a Transformer encoder on the running sum `h` (width, tokens), in place: `h` normalised by `b.norm1`;
its queries, keys and values, the queries in `heads` heads and the keys and values in `kv_heads`, turned by `rotate!`
when the encoder has rotary positions; the attention of the tokens of each of `spans` (ranges of columns) to each
other ([`grouped_attention!`](@ref)), the scores of span `l` in `scores(l)`, the spans on threads of their own with
`threads`; the output projection, times its LayerScale, added to `h`; then `h` normalised by `b.norm2`, the
feed-forward layer, its activation `activation` (or SwiGLU, [`block_swiglu`](@ref)), and its output, times its
LayerScale, added to `h`.

Each array is `array(name, rows)` (rows, tokens), which the caller makes or takes from its buffers: `:n1` and `:n2`,
the normalisations' outputs; `:normed1`, `:normed2` (with `keep`) their normalised values; `:q`, `:k`, `:v`, `:heads`;
`:attended` and `:fed`, the outputs of the two parts before they are added; `:hidden`, the input of the activation; and,
with `keep`, `:activated`, its output. With `keep`, as in training, returns what the backward pass reads: `normed1`,
`inverse1` (the inverse deviations), `q`, `k` and `v` (turned), `heads`, `normed2`, `inverse2`, `hidden`, and `attended`
and `fed` of a part with LayerScale (else `nothing`); without, as in reading, `nothing`, the activation computed in place.
"""
function encoder_block_forward!(h::AbstractMatrix, b, array::Function; heads::Int, kv_heads::Int = heads, spans,
		scores::Function, rotate! = nothing, activation::Symbol, keep::Bool, threads::Bool = false)
	width = size(h, 1)
	n1 = array(:n1, width)
	normed1 = keep ? array(:normed1, width) : nothing
	inverse1 = keep ? last(layer_norm_forward(b.norm1, h; out = n1, normed = normed1)) : (layer_norm!(n1, b.norm1, h); nothing)
	rows_q, rows_kv = block_rows(b, :q), block_rows(b, :k)
	size_head = rows_q ÷ heads
	q = block_project!(array(:q, rows_q), b, :q, n1)
	k = block_project!(array(:k, rows_kv), b, :k, n1)
	v = block_project!(array(:v, rows_kv), b, :v, n1)
	if rotate! !== nothing
		rotate!(q)
		rotate!(k)
	end
	attended_heads = array(:heads, rows_q)
	attend(l) = (r = spans[l]; grouped_attention!(view(attended_heads, :, r), view(q, :, r), view(k, :, r), view(v, :, r),
		heads, kv_heads, size_head; scores = scores(l)))
	if !host_array(q) && kv_heads == heads && device_tuning(q).encoder_attention === :batched
		spans_attention!(attended_heads, q, k, v, heads, size_head, spans)
	elseif threads
		Threads.@threads for l in eachindex(spans)
			attend(l)
		end
	else
		foreach(attend, eachindex(spans))
	end
	attended = block_project!(array(:attended, width), b, :out, attended_heads)
	add_part!(h, block_scale(b, 1), attended)
	n2 = array(:n2, width)
	normed2 = keep ? array(:normed2, width) : nothing
	inverse2 = keep ? last(layer_norm_forward(b.norm2, h; out = n2, normed = normed2)) : (layer_norm!(n2, b.norm2, h); nothing)
	first_width, inner = block_widths(b)
	hidden = block_first!(array(:hidden, first_width), b, n2)
	# the activation in place in reading; in training into an array of its own, its input kept
	activated = if block_swiglu(b)
		vit_swiglu!(keep ? array(:activated, inner) : view(hidden, 1:inner, :), hidden)
	else
		activate!(keep ? copyto!(array(:activated, inner), hidden) : hidden, activation)
	end
	fed = block_project!(array(:fed, width), b, :fc2, activated)
	add_part!(h, block_scale(b, 2), fed)
	keep || return nothing
	(normed1 = normed1, inverse1 = inverse1, q = q, k = k, v = v, heads = attended_heads, normed2 = normed2, inverse2 = inverse2,
		hidden = hidden, attended = block_scale(b, 1) === nothing || isempty(block_scale(b, 1)) ? nothing : attended,
		fed = block_scale(b, 2) === nothing || isempty(block_scale(b, 2)) ? nothing : fed)
end
