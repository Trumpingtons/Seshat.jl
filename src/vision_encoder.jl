# A vision encoder of the SigLIP family, read and trained: SigLIP's, SigLIP 2's and PaddleOCR-VL's, an image's patches
# embedded and given their positions, then in each layer a layer normalisation, attention of every patch to every
# other, its queries and keys turned by rotary positions when the encoder has them, then another layer normalisation
# and a feed-forward layer of two linear layers and an activation between them, each part added to its input; then a
# last layer normalisation; and the projector that joins its patches into a language model's tokens, each block of
# patches side by side (a patch merger), then a layer, an activation and another. Its forward pass, as transformers
# 5.27.1 computes it (models/siglip, models/paddleocr_vl, Apache License 2.0: see NOTICE.md), and its backward pass,
# whose gradients go to a [`ParameterGradients`](@ref) as those of a causal decoder do (causal_decoder.jl), weights,
# biases and normalisations in full, or a weight's LoRA adapters alone. What differs from one model to another, how its
# patches are embedded and placed, is given by the model.
#
# An encoder's layers are any structures with the fields these functions read: `norm1` and `norm2` (each a
# [`LayerNorm`](@ref)); `q_weight`, `k_weight`, `v_weight`, `out_weight`, `fc1_weight` and `fc2_weight`, as PyTorch
# stores them, (inputs, outputs), `Float32` or bfloat16 as its bits (`UInt16`); and, those it has, the biases
# `q_bias`... `fc2_bias`.

# --- Activations ---------------------------------------------------------------------------------------------------------

"""GELU of the tanh approximation, as PyTorch's `gelu(approximate = "tanh")`, in place."""
function gelu_tanh!(y::AbstractArray{Float32})
	@inbounds for i in eachindex(y)
		x = y[i]
		y[i] = 0.5f0 * x * (1.0f0 + tanh(0.7978846f0 * (x + 0.044715f0 * x * x * x)))
	end
	y
end

"""
The gradient `d` of the output of the activation `kind` (`:gelu_tanh`, `:gelu` or `:quick_gelu`, [`activate!`](@ref)) turned, in place, into that of its
input `x`: each times the activation's derivative at `x`.
"""
function activation_backward!(d::AbstractArray{Float32}, x::AbstractArray{Float32}, kind::Symbol)
	if kind === :gelu_tanh
		@inbounds for i in eachindex(d)
			v = x[i]
			t = tanh(0.7978846f0 * (v + 0.044715f0 * v * v * v))
			d[i] *= 0.5f0 * (1.0f0 + t) + 0.5f0 * v * (1.0f0 - t * t) * 0.7978846f0 * (1.0f0 + 3.0f0 * 0.044715f0 * v * v)
		end
	elseif kind === :gelu
		density = Float32(1 / sqrt(2π))
		@inbounds for i in eachindex(d)
			v = x[i]
			d[i] *= 0.5f0 * (1.0f0 + trocr_erf(v * 0.70710677f0)) + v * density * exp(-0.5f0 * v * v)
		end
	elseif kind === :quick_gelu
		@inbounds @simd for i in eachindex(d)
			v = x[i]
			s = 1.0f0 / (1.0f0 + exp(-1.702f0 * v))
			d[i] *= s + 1.702f0 * v * s * (1.0f0 - s)
		end
	else
		throw(ArgumentError("The activation is :gelu_tanh, :gelu or :quick_gelu, not $(repr(kind))."))
	end
	d
end

# --- Layer normalisation -------------------------------------------------------------------------------------------------

"""
The backward pass of a layer normalisation `norm` ([`layer_norm_forward`](@ref)): from `dy`, the gradient of its
output, and its normalised values `normed` and inverse deviations `inverse` (one for each column), the gradient of its
input written into `dx`, or added to it with `add`, `r (dy w - mean(dy w) - normed mean(dy w normed))` in each column;
and those of its weight, the sum over the columns of `dy .* normed`, and of its bias, of `dy`, given to `gradients`.
"""
function layer_norm_backward!(dx::AbstractMatrix{Float32}, dy::AbstractMatrix{Float32}, normed::AbstractMatrix{Float32},
		inverse::AbstractArray{Float32}, norm::LayerNorm, gradients::ParameterGradients; add::Bool = false)
	n = Float32(size(dy, 1))
	w = norm.weight
	weighted, biased = haskey(gradients.arrays, norm.weight), haskey(gradients.arrays, norm.bias)
	gw = weighted ? zeros(Float32, length(w)) : Float32[]
	@inbounds for j in axes(dy, 2)
		s1, s2 = 0.0f0, 0.0f0
		@simd for i in axes(dy, 1)
			d = dy[i, j] * w[i]
			s1 += d
			s2 += d * normed[i, j]
		end
		m1, m2, r = s1 / n, s2 / n, inverse[j]
		if add
			@simd for i in axes(dy, 1)
				dx[i, j] += r * (dy[i, j] * w[i] - m1 - normed[i, j] * m2)
			end
		else
			@simd for i in axes(dy, 1)
				dx[i, j] = r * (dy[i, j] * w[i] - m1 - normed[i, j] * m2)
			end
		end
		if weighted
			@simd for i in axes(dy, 1)
				gw[i] += dy[i, j] * normed[i, j]
			end
		end
	end
	weighted && add_vector_gradient!(gradients, norm.weight, gw)
	biased && add_bias_gradient!(gradients, norm.bias, dy)
	dx
end

# --- The encoder ---------------------------------------------------------------------------------------------------------

"""
The values of a layer of a vision encoder in a training forward pass that its backward pass reads, one column for
each patch: the normalised values of its first layer normalisation (`normed1`, before its weight and bias) and their
inverse deviations (`inverse1`); the queries `q` and keys `k`, turned by their rotary positions, and the values `v`;
the heads' outputs before the output projection (`heads`); the second normalisation's (`normed2`, `inverse2`); and
the input of the feed-forward layer's activation (`hidden`). The attention's probabilities and the activation are
computed again in the backward pass.
"""
struct VisionEncoderSaved
	normed1::Matrix{Float32}
	inverse1::Matrix{Float32}
	q::Matrix{Float32}
	k::Matrix{Float32}
	v::Matrix{Float32}
	heads::Matrix{Float32}
	normed2::Matrix{Float32}
	inverse2::Matrix{Float32}
	hidden::Matrix{Float32}
end

"""
	vision_encoder_forward(layers, x; heads, kv_heads = heads, cosines = nothing, sines = nothing, activation = :gelu_tanh,
		norm = nothing, keep = true) -> (out, saved)

A vision encoder of the SigLIP family on the embedded patches `x` (width, patches) of one image, each attending to
every other: its output `out` (width, patches), after the last layer normalisation `norm` when there is one, and, with
`keep`, what the backward pass ([`vision_encoder_backward!`](@ref)) reads (`saved`): the values of each layer
([`VisionEncoderSaved`](@ref)), the rotary `cosines` and `sines`, and the last normalisation's normalised values and
inverse deviations; without `keep`, as in reading, `nothing`, its arrays used again from one layer to the next.

`layers` are the encoder's layers (see the top of this file). The queries are in `heads` heads and the keys and values
in `kv_heads`; `cosines` and `sines` (head size ÷ 2, patches) turn the queries and keys of each patch, as
`rotate_half` turns them: PaddleOCR-VL's, of its row and column ([`sectioned_rotary_angles`](@ref) with two sections);
`nothing` for an encoder whose positions are added to its patches alone, as SigLIP's. `activation` is that of the
feed-forward layer ([`activate!`](@ref)).
"""
function vision_encoder_forward(layers::AbstractVector, x::AbstractMatrix{Float32}; heads::Int, kv_heads::Int = heads,
		cosines::Union{Nothing, AbstractMatrix{Float32}} = nothing, sines::Union{Nothing, AbstractMatrix{Float32}} = nothing,
		activation::Symbol = :gelu_tanh, norm::Union{Nothing, LayerNorm} = nothing, keep::Bool = true)
	width, tokens = size(x)
	(cosines === nothing) == (sines === nothing) || throw(ArgumentError("Rotary positions need both their cosines and their sines."))
	cosines === nothing || size(cosines, 2) == tokens ||
		throw(DimensionMismatch("$(tokens) patches for the rotary angles of $(size(cosines, 2))."))
	h = Matrix{Float32}(copy(x))
	scores = Matrix{Float32}(undef, tokens, tokens)
	n, projected = Matrix{Float32}(undef, width, tokens), Matrix{Float32}(undef, width, tokens)
	# the arrays of a layer, made anew for each when they are kept, else used again
	made = Dict{Symbol, Matrix{Float32}}()
	array(name, rows, columns = tokens) = keep ? Matrix{Float32}(undef, rows, columns) :
		(m = get!(() -> Matrix{Float32}(undef, rows, columns), made, name); size(m) == (rows, columns) ? m : (made[name] = Matrix{Float32}(undef, rows, columns)))
	saved = VisionEncoderSaved[]
	for layer in layers
		rows_q, rows_kv = size(layer.q_weight, 2), size(layer.k_weight, 2)
		size_head = rows_q ÷ heads
		_, normed1, inverse1 = layer_norm_forward(layer.norm1, h; out = n, normed = array(:normed1, width))
		q = project_transposed!(array(:q, rows_q), layer.q_weight, layer_bias(layer, :q_bias), n)
		k = project_transposed!(array(:k, rows_kv), layer.k_weight, layer_bias(layer, :k_bias), n)
		v = project_transposed!(array(:v, rows_kv), layer.v_weight, layer_bias(layer, :v_bias), n)
		if cosines !== nothing
			rotate_half!(q, cosines, sines, size_head)
			rotate_half!(k, cosines, sines, size_head)
		end
		attended = grouped_attention!(array(:heads, rows_q), q, k, v, heads, kv_heads, size_head; scores)
		h .+= project_transposed!(projected, layer.out_weight, layer_bias(layer, :out_bias), attended)
		_, normed2, inverse2 = layer_norm_forward(layer.norm2, h; out = n, normed = array(:normed2, width))
		hidden = project_transposed!(array(:hidden, size(layer.fc1_weight, 2)), layer.fc1_weight, layer_bias(layer, :fc1_bias), n)
		if keep
			activated = activate!(copy(hidden), activation)
			push!(saved, VisionEncoderSaved(normed1, inverse1, q, k, v, attended, normed2, inverse2, hidden))
		else
			activated = activate!(hidden, activation)
		end
		h .+= project_transposed!(projected, layer.fc2_weight, layer_bias(layer, :fc2_bias), activated)
	end
	norm === nothing && return h, keep ? (layers = saved, cosines = cosines, sines = sines, normed = nothing, inverse = nothing) : nothing
	out = Matrix{Float32}(undef, width, tokens)
	_, normed, inverse = layer_norm_forward(norm, h; out, normed = keep ? Matrix{Float32}(undef, width, tokens) : h)
	out, keep ? (layers = saved, cosines = cosines, sines = sines, normed = normed, inverse = inverse) : nothing
end

"""
	vision_encoder_backward!(gradients, dout, saved, layers; heads, kv_heads = heads, activation = :gelu_tanh, norm = nothing) -> dx

The backward pass of [`vision_encoder_forward`](@ref) from `dout`, the gradient of its output, with what it kept
(`saved`): the gradients of the parameters given to `gradients` ([`ParameterGradients`](@ref)), each weight's in full,
or its LoRA adapters' alone, or none; and the gradient of the embedded patches `x` returned (width, patches), which goes
on to what made them, the patches' embedding and their positions. Weights held as bfloat16 are multiplied by in
`Float32`, a block at a time.
"""
function vision_encoder_backward!(gradients::ParameterGradients, dout::AbstractMatrix{Float32}, saved, layers::AbstractVector;
		heads::Int, kv_heads::Int = heads, activation::Symbol = :gelu_tanh, norm::Union{Nothing, LayerNorm} = nothing)
	width, tokens = size(dout)
	dh = norm === nothing ? Matrix{Float32}(copy(dout)) :
		layer_norm_backward!(Matrix{Float32}(undef, width, tokens), dout, saved.normed, saved.inverse, norm, gradients)
	negative = saved.sines === nothing ? nothing : -saved.sines
	n, dn = Matrix{Float32}(undef, width, tokens), Matrix{Float32}(undef, width, tokens)
	for l in length(layers):-1:1
		layer, s = layers[l], saved.layers[l]
		size_head = size(s.q, 1) ÷ heads
		# the feed-forward layer: out = middle + fc2ᵀ act(fc1ᵀ norm2(middle))
		activated = activate!(copy(s.hidden), activation)
		dhidden = project_transposed_backward!(similar(s.hidden), layer.fc2_weight, dh)
		add_projection_gradient!(gradients, layer.fc2_weight, dh, activated)
		add_bias_gradient!(gradients, layer_bias(layer, :fc2_bias), dh)
		activation_backward!(dhidden, s.hidden, activation)
		renormed!(n, layer.norm2, s.normed2)
		add_projection_gradient!(gradients, layer.fc1_weight, dhidden, n)
		add_bias_gradient!(gradients, layer_bias(layer, :fc1_bias), dhidden)
		project_transposed_backward!(dn, layer.fc1_weight, dhidden)
		# dh is now the gradient of `middle`: its own, and through the second normalisation
		layer_norm_backward!(dh, dn, s.normed2, s.inverse2, layer.norm2, gradients; add = true)
		# the attention: middle = input + outᵀ attention(q, k, v)
		dattended = project_transposed_backward!(similar(s.heads), layer.out_weight, dh)
		add_projection_gradient!(gradients, layer.out_weight, dh, s.heads)
		add_bias_gradient!(gradients, layer_bias(layer, :out_bias), dh)
		dq, dk, dv = similar(s.q), similar(s.k), similar(s.v)
		grouped_attention_backward!(dq, dk, dv, dattended, s.q, s.k, s.v, heads, kv_heads, size_head; causal = false)
		# the rotary turn undone on the gradients: turned back by the same angles
		if negative !== nothing
			rotate_half!(dq, saved.cosines, negative, size_head)
			rotate_half!(dk, saved.cosines, negative, size_head)
		end
		renormed!(n, layer.norm1, s.normed1)
		for (weight, bias, d) in ((layer.q_weight, layer_bias(layer, :q_bias), dq), (layer.k_weight, layer_bias(layer, :k_bias), dk),
				(layer.v_weight, layer_bias(layer, :v_bias), dv))
			add_projection_gradient!(gradients, weight, d, n)
			add_bias_gradient!(gradients, bias, d)
		end
		project_transposed_backward!(dn, layer.q_weight, dq)
		project_transposed_backward!(dn, layer.k_weight, dk; add = true)
		project_transposed_backward!(dn, layer.v_weight, dv; add = true)
		# dh becomes the gradient of the layer's input: its own, and through the first normalisation
		layer_norm_backward!(dh, dn, s.normed1, s.inverse1, layer.norm1, gradients; add = true)
	end
	dh
end

"""
	vision_encoder_linear_layers(layers; prefix = "vision_model.encoder.layers.") -> Vector

The linear layers of the encoder's `layers` as [`lora`](@ref) takes them, `(name, weight, columns, true)`, the weight
held (inputs, outputs), its columns the layer's outputs: the attention's `q_proj`, `k_proj`, `v_proj` and `out_proj`
and the feed-forward layer's `fc1` and `fc2` of each layer, named as transformers names SigLIP's after `prefix` and
the layer's number from 0, as peft names its adapters. The weights adapted, those the network reads, are to be
`Float32`; those of a model's own weights may be bfloat16 too.
"""
function vision_encoder_linear_layers(layers::AbstractVector; prefix::AbstractString = "vision_model.encoder.layers.")
	named = Tuple{String, AbstractMatrix, UnitRange{Int}, Bool}[]
	for (l, layer) in enumerate(layers)
		for (part, field) in (("self_attn.q_proj", :q_weight), ("self_attn.k_proj", :k_weight), ("self_attn.v_proj", :v_weight),
				("self_attn.out_proj", :out_weight), ("mlp.fc1", :fc1_weight), ("mlp.fc2", :fc2_weight))
			push!(named, transposed_linear_layer("$(prefix)$(l - 1).$(part)", getproperty(layer, field)))
		end
	end
	named
end

# --- Patches and their positions -----------------------------------------------------------------------------------------

"""
The patches, `p` pixels square, of the image `x` (width, height, bands), one column for each, row by row, each
patch's values by band, row and column, as PyTorch flattens the weights of a convolution of stride `p` (bands, p, p).
"""
function image_patches(x::AbstractArray{Float32, 3}, p::Int)
	columns, rows = size(x, 1) ÷ p, size(x, 2) ÷ p
	patches = Matrix{Float32}(undef, p * p * size(x, 3), rows * columns)
	for row in 0:rows - 1, column in 0:columns - 1
		patches[:, row * columns + column + 1] = vec(view(x, column * p + 1:column * p + p, row * p + 1:row * p + p, :))
	end
	patches
end

"""
The sources of each of `out` values interpolated from `n` by PyTorch's bilinear `interpolate` without aligned
corners: for each, the two inputs (from 1) and their weights.
"""
function bilinear_sources(n::Int, out::Int)
	scale = Float32(n) / Float32(out)
	map(0:out - 1) do i
		real = max(scale * (Float32(i) + 0.5f0) - 0.5f0, 0.0f0)
		i0 = unsafe_trunc(Int, real)
		lambda1 = min(max(real - Float32(i0), 0.0f0), 1.0f0)
		(i0 + 1, i0 + (i0 < n - 1 ? 1 : 0) + 1, 1.0f0 - lambda1, lambda1)
	end
end

"""
The grid `table` (width, columns, rows) interpolated to a grid of `rows` by `columns`, as PyTorch's bilinear
`interpolate` without aligned corners computes it: one column for each place, row by row; the learned positions of an
encoder's patches made those of an image's grid, as PaddleOCR-VL's are.
"""
function bilinear_grid(table::AbstractArray{Float32, 3}, rows::Int, columns::Int)
	width, across, down = size(table)
	ys, xs = bilinear_sources(down, rows), bilinear_sources(across, columns)
	out = Matrix{Float32}(undef, width, rows * columns)
	@inbounds for r in 1:rows, c in 1:columns
		y0, y1, h0, h1 = ys[r]
		x0, x1, w0, w1 = xs[c]
		j = (r - 1) * columns + c
		@simd for d in 1:width
			out[d, j] = h0 * (w0 * table[d, x0, y0] + w1 * table[d, x1, y0]) + h1 * (w0 * table[d, x0, y1] + w1 * table[d, x1, y1])
		end
	end
	out
end

"""The gradient of the grid of [`bilinear_grid`](@ref) from `dout`, that of its output (width, rows × columns), added to `dtable`."""
function bilinear_grid_backward!(dtable::AbstractArray{Float32, 3}, dout::AbstractMatrix{Float32}, rows::Int, columns::Int)
	width, across, down = size(dtable)
	ys, xs = bilinear_sources(down, rows), bilinear_sources(across, columns)
	@inbounds for r in 1:rows, c in 1:columns
		y0, y1, h0, h1 = ys[r]
		x0, x1, w0, w1 = xs[c]
		j = (r - 1) * columns + c
		@simd for d in 1:width
			g = dout[d, j]
			dtable[d, x0, y0] += h0 * w0 * g
			dtable[d, x1, y0] += h0 * w1 * g
			dtable[d, x0, y1] += h1 * w0 * g
			dtable[d, x1, y1] += h1 * w1 * g
		end
	end
	dtable
end

# --- The projector -------------------------------------------------------------------------------------------------------

"""
The patches of a grid of `rows` by `columns` (row by row) in the order a patch merger joins them, each block of `m` by
`m` patches, row by row, its patches row by row: the columns of the encoder's output whose values, one after another,
are those of each token the merger makes.
"""
function merge_order(rows::Int, columns::Int, m::Int)
	rows % m == 0 && columns % m == 0 || throw(ArgumentError("A grid of $(rows) by $(columns) is not one of blocks of $(m) by $(m)."))
	[(r * m + i) * columns + c * m + j + 1 for j in 0:m - 1, i in 0:m - 1, c in 0:columns ÷ m - 1, r in 0:rows ÷ m - 1] |> vec
end

"""
	patch_merger_forward(merger, x, rows, columns; activation = :gelu, keep = true) -> (out, saved)

The projector of a vision-language model on the encoder's output `x` (width, patches of a grid of `rows` by `columns`,
row by row), as PaddleOCR-VL's and Qwen2-VL's join an image's patches into the language model's tokens: normalised by
`merger.pre_norm`, each block of `merger.merge` by `merger.merge` patches side by side ([`merge_order`](@ref)), then
`merger.linear1_weight` and `linear1_bias`, the activation `activation` ([`activate!`](@ref)), and
`merger.linear2_weight` and `linear2_bias`, weights held (inputs, outputs): one column for each block, row by row; and,
with `keep`, what the backward pass reads (`saved`).
"""
function patch_merger_forward(merger, x::AbstractMatrix{Float32}, rows::Int, columns::Int; activation::Symbol = :gelu, keep::Bool = true)
	width, patches = size(x)
	patches == rows * columns || throw(DimensionMismatch("$(patches) patches for a grid of $(rows) by $(columns)."))
	m = merger.merge
	order = merge_order(rows, columns, m)
	n = Matrix{Float32}(undef, width, patches)
	_, normed, inverse = layer_norm_forward(merger.pre_norm, x; out = n, normed = Matrix{Float32}(undef, width, patches))
	joined = reshape(n[:, order], width * m * m, :)
	hidden = project_transposed!(Matrix{Float32}(undef, size(merger.linear1_weight, 2), size(joined, 2)), merger.linear1_weight,
		layer_bias(merger, :linear1_bias), joined)
	activated = activate!(keep ? copy(hidden) : hidden, activation)
	out = project_transposed!(Matrix{Float32}(undef, size(merger.linear2_weight, 2), size(joined, 2)), merger.linear2_weight,
		layer_bias(merger, :linear2_bias), activated)
	out, keep ? (normed = normed, inverse = inverse, joined = joined, hidden = hidden, order = order) : nothing
end

"""
	patch_merger_backward!(gradients, merger, dout, saved; activation = :gelu) -> dx

The backward pass of [`patch_merger_forward`](@ref) from `dout`, the gradient of its output: the gradients of its
parameters given to `gradients` ([`ParameterGradients`](@ref)), and that of the encoder's output returned.
"""
function patch_merger_backward!(gradients::ParameterGradients, merger, dout::AbstractMatrix{Float32}, saved; activation::Symbol = :gelu)
	activated = activate!(copy(saved.hidden), activation)
	dhidden = project_transposed_backward!(similar(saved.hidden), merger.linear2_weight, dout)
	add_projection_gradient!(gradients, merger.linear2_weight, dout, activated)
	add_bias_gradient!(gradients, layer_bias(merger, :linear2_bias), dout)
	activation_backward!(dhidden, saved.hidden, activation)
	add_projection_gradient!(gradients, merger.linear1_weight, dhidden, saved.joined)
	add_bias_gradient!(gradients, layer_bias(merger, :linear1_bias), dhidden)
	djoined = project_transposed_backward!(similar(saved.joined), merger.linear1_weight, dhidden)
	width = size(saved.normed, 1)
	dn = similar(saved.normed)
	dn[:, saved.order] = reshape(djoined, width, :)
	layer_norm_backward!(similar(dn), dn, saved.normed, saved.inverse, merger.pre_norm, gradients)
end

"""
	patch_merger_linear_layers(merger; prefix = "model.projector.") -> Vector

The two linear layers of the patch merger `merger` as [`lora`](@ref) takes them, named `linear_1` and `linear_2` after
`prefix`, as transformers names PaddleOCR-VL's.
"""
patch_merger_linear_layers(merger; prefix::AbstractString = "model.projector.") =
	[transposed_linear_layer("$(prefix)linear_1", merger.linear1_weight), transposed_linear_layer("$(prefix)linear_2", merger.linear2_weight)]
