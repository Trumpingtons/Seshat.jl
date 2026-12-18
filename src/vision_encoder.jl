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
# stores them, (inputs, outputs), in `Float32` or bfloat16; and, those it has, the biases
# `q_bias`... `fc2_bias`.

# --- Activations ---------------------------------------------------------------------------------------------------------

# Each activation is a function of one value, applied by `elementwise!`, on any device; its derivative too.

"""GELU of the tanh approximation of `x`, as PyTorch's `gelu(approximate = "tanh")`."""
@inline gelu_tanh(x) = 0.5f0 * x * (1.0f0 + tanh(0.7978846f0 * (x + 0.044715f0 * x * x * x)))

"""The derivative of [`gelu_tanh`](@ref) at `v`."""
@inline function gelu_tanh_derivative(v)
	t = tanh(0.7978846f0 * (v + 0.044715f0 * v * v * v))
	0.5f0 * (1.0f0 + t) + 0.5f0 * v * (1.0f0 - t * t) * 0.7978846f0 * (1.0f0 + 3.0f0 * 0.044715f0 * v * v)
end

"""The derivative of GELU of erf ([`trocr_gelu`](@ref)) at `v`, its erf by `trocr_erf`."""
@inline gelu_derivative(v) = 0.5f0 * (1.0f0 + trocr_erf(v * 0.70710677f0)) + v * Float32(1 / sqrt(2π)) * exp(-0.5f0 * v * v)

"""CLIP's quick GELU of `x`, `x σ(1.702 x)`."""
@inline quick_gelu(x) = x / (1.0f0 + exp(-1.702f0 * x))

"""The derivative of [`quick_gelu`](@ref) at `v`."""
@inline function quick_gelu_derivative(v)
	s = 1.0f0 / (1.0f0 + exp(-1.702f0 * v))
	s + 1.702f0 * v * s * (1.0f0 - s)
end

# the gradient `g` of an activation's output at `v` turned into that of its input
@inline gelu_tanh_backward(g, v) = g * gelu_tanh_derivative(v)
@inline gelu_backward(g, v) = g * gelu_derivative(v)
@inline quick_gelu_backward(g, v) = g * quick_gelu_derivative(v)

"""
GELU of the tanh approximation, as PyTorch's `gelu(approximate = "tanh")`, of each value of `y`, in place: by a
broadcast of [`gelu_tanh`](@ref) on a device; on the CPU by a loop with the formula written in it, 3% faster there
than `elementwise!`.
"""
function gelu_tanh!(y::AbstractArray)
	host_array(y) || return (y .= gelu_tanh.(y))
	@inbounds for i in eachindex(y)
		x = y[i]
		y[i] = 0.5f0 * x * (1.0f0 + tanh(0.7978846f0 * (x + 0.044715f0 * x * x * x)))
	end
	y
end

# the backward pass of gelu_tanh! on the CPU, the derivative written in the loop, as fast as before there
function gelu_tanh_backward_cpu!(d::AbstractArray, x::AbstractArray)
	@inbounds for i in eachindex(d)
		v = x[i]
		t = tanh(0.7978846f0 * (v + 0.044715f0 * v * v * v))
		d[i] *= 0.5f0 * (1.0f0 + t) + 0.5f0 * v * (1.0f0 - t * t) * 0.7978846f0 * (1.0f0 + 3.0f0 * 0.044715f0 * v * v)
	end
	d
end

"""
The gradient `d` of the output of the activation `kind` (`:gelu_tanh`, `:gelu` or `:quick_gelu`, [`activate!`](@ref))
turned, in place, into that of its input `x`: each times the activation's derivative at `x`.
"""
function activation_backward!(d::AbstractArray, x::AbstractArray, kind::Symbol)
	kind === :gelu_tanh && return host_array(d) && host_array(x) ? gelu_tanh_backward_cpu!(d, x) : (d .= gelu_tanh_backward.(d, x))
	kind === :gelu && return elementwise!(gelu_backward, d, d, x)
	kind === :quick_gelu && return elementwise!(quick_gelu_backward, d, d, x)
	throw(ArgumentError("The activation is :gelu_tanh, :gelu or :quick_gelu, not $(repr(kind))."))
end

# --- Layer normalisation -------------------------------------------------------------------------------------------------

"""
The backward pass of a layer normalisation `norm` ([`layer_norm_forward`](@ref)): from `dy`, the gradient of its
output, and its normalised values `normed` and inverse deviations `inverse` (one for each column), the gradient of its
input written into `dx`, or added to it with `add`, `r (dy w - mean(dy w) - normed mean(dy w normed))` in each column;
and those of its weight, the sum over the columns of `dy .* normed`, and of its bias, of `dy`, given to `gradients`.
"""
function layer_norm_backward!(dx::AbstractMatrix, dy::AbstractMatrix, normed::AbstractMatrix,
		inverse::AbstractArray, norm::LayerNorm, gradients::ParameterGradients; add::Bool = false)
	gw = haskey(gradients.arrays, norm.weight) ? zeros_like(dy, length(norm.weight)) : nothing
	layer_norm_input_gradient!(dx, dy, normed, inverse, norm.weight, gw; add)
	gw === nothing || add_vector_gradient!(gradients, norm.weight, gw)
	haskey(gradients.arrays, norm.bias) && add_bias_gradient!(gradients, norm.bias, dy)
	dx
end

"""
	layer_norm_input_gradient!(dx, dy, normed, inverse, weight, gw; add = false)

The gradient of the input of a layer normalisation of weight `weight`, from `dy`, the gradient of its output, and its
forward pass's normalised values `normed` and inverse deviations `inverse` (one for each column, as a vector or a row),
`r (d - mean(d) - normed mean(d normed))` in each column, `d = dy .* weight`, written into `dx`, or added to it with
`add`; and the weight's gradient, the sum over the columns of `dy .* normed`, added to `gw` unless it is `nothing`. By
reductions over the columns and broadcasts on any device; on the CPU, a column at a time, four times as fast there.
"""
function layer_norm_input_gradient!(dx::AbstractMatrix, dy::AbstractMatrix, normed::AbstractMatrix, inverse::AbstractArray,
		weight::AbstractVector, gw::Union{Nothing, AbstractVector}; add::Bool = false)
	all(host_array, (dx, dy, normed, inverse, weight)) && return layer_norm_input_gradient_columns!(dx, dy, normed, inverse, weight, gw, add)
	gw === nothing || (gw .+= vec(sum(dy .* normed; dims = 2)))
	n = size(dy, 1)
	d = dy .* weight
	m1 = sum(d; dims = 1) ./ n
	m2 = sum(d .* normed; dims = 1) ./ n
	r = reshape(inverse, 1, :)
	add ? (dx .+= r .* (d .- m1 .- normed .* m2)) : (dx .= r .* (d .- m1 .- normed .* m2))
	dx
end

function layer_norm_input_gradient_columns!(dx, dy, normed, inverse, w, gw, add::Bool)
	n = Float32(size(dy, 1))
	@inbounds for j in axes(dy, 2)
		s1, s2 = 0.0f0, 0.0f0
		@simd for i in axes(dy, 1)
			d = dy[i, j] * w[i]
			s1 += d
			s2 += d * normed[i, j]
		end
		m1, m2, r = s1 / n, s2 / n, inverse[j]
		if gw !== nothing
			@simd for i in axes(dy, 1)
				gw[i] += dy[i, j] * normed[i, j]
			end
		end
		if add
			@simd for i in axes(dy, 1)
				dx[i, j] += r * (dy[i, j] * w[i] - m1 - normed[i, j] * m2)
			end
		else
			@simd for i in axes(dy, 1)
				dx[i, j] = r * (dy[i, j] * w[i] - m1 - normed[i, j] * m2)
			end
		end
	end
	dx
end

# --- The encoder ---------------------------------------------------------------------------------------------------------

"""
The values of a layer of a vision encoder in a training forward pass that its backward pass reads, one column for
each patch: the normalised values of its first layer normalisation (`normed1`, before its weight and bias) and their
inverse deviations (`inverse1`); the queries `q` and keys `k`, turned by their rotary positions, and the values `v`;
the heads' outputs before the output projection (`heads`); the second normalisation's (`normed2`, `inverse2`); and
the input of the feed-forward layer's activation (`hidden`). The attention's probabilities and the activation are
computed again in the backward pass. They are arrays of the kind of the encoder's input (`M`).
"""
struct VisionEncoderSaved{M <: AbstractMatrix}
	normed1::M
	inverse1::M
	q::M
	k::M
	v::M
	heads::M
	normed2::M
	inverse2::M
	hidden::M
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
function vision_encoder_forward(layers::AbstractVector, x::AbstractMatrix; heads::Int, kv_heads::Int = heads,
		cosines::Union{Nothing, AbstractMatrix} = nothing, sines::Union{Nothing, AbstractMatrix} = nothing,
		activation::Symbol = :gelu_tanh, norm::Union{Nothing, LayerNorm} = nothing, keep::Bool = true)
	width, tokens = size(x)
	(cosines === nothing) == (sines === nothing) || throw(ArgumentError("Rotary positions need both their cosines and their sines."))
	cosines === nothing || size(cosines, 2) == tokens ||
		throw(DimensionMismatch("$(tokens) patches for the rotary angles of $(size(cosines, 2))."))
	h = copyto!(similar(x), x)
	scores = similar(h, tokens, tokens)
	n, projected = similar(h, width, tokens), similar(h, width, tokens)
	# the arrays of a layer, made anew for each when they are kept, else used again
	made = Dict{Symbol, typeof(h)}()
	array(name, rows, columns = tokens) = keep ? similar(h, rows, columns) :
		(m = get!(() -> similar(h, rows, columns), made, name); size(m) == (rows, columns) ? m : (made[name] = similar(h, rows, columns)))
	saved = VisionEncoderSaved{typeof(h)}[]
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
	out = similar(h, width, tokens)
	_, normed, inverse = layer_norm_forward(norm, h; out, normed = keep ? similar(h, width, tokens) : h)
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
function vision_encoder_backward!(gradients::ParameterGradients, dout::AbstractMatrix, saved, layers::AbstractVector;
		heads::Int, kv_heads::Int = heads, activation::Symbol = :gelu_tanh, norm::Union{Nothing, LayerNorm} = nothing)
	width, tokens = size(dout)
	dh = norm === nothing ? copyto!(similar(dout), dout) :
		layer_norm_backward!(similar(dout, width, tokens), dout, saved.normed, saved.inverse, norm, gradients)
	negative = saved.sines === nothing ? nothing : -saved.sines
	n, dn = similar(dh, width, tokens), similar(dh, width, tokens)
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
function image_patches(x::AbstractArray{<:Any, 3}, p::Int)
	columns, rows = size(x, 1) ÷ p, size(x, 2) ÷ p
	patches = similar(x, p * p * size(x, 3), rows * columns)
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
encoder's patches made those of an image's grid, as PaddleOCR-VL's are. On the CPU by a loop, in PyTorch's order; on a
device by two products ([`interpolate_grid`](@ref)).
"""
function bilinear_grid(table::AbstractArray{<:Any, 3}, rows::Int, columns::Int)
	width, across, down = size(table)
	ys, xs = bilinear_sources(down, rows), bilinear_sources(across, columns)
	host_array(table) || return interpolate_grid(table, interpolation_matrix(table, xs, across), interpolation_matrix(table, ys, down))
	out = similar(table, width, rows * columns)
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
function bilinear_grid_backward!(dtable::AbstractArray{<:Any, 3}, dout::AbstractMatrix, rows::Int, columns::Int)
	width, across, down = size(dtable)
	ys, xs = bilinear_sources(down, rows), bilinear_sources(across, columns)
	host_array(dtable) || return (dtable .+= interpolate_grid_backward(dout, width, interpolation_matrix(dtable, xs, across),
		interpolation_matrix(dtable, ys, down)))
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

"""
	interpolation_matrix(like, taps, n)

The interpolation of an axis of `n` values by `taps` as a matrix (outputs, inputs), in an array of the kind and element
type of `like`: for each output, the weight of each input it is made of, those of an input it takes twice added. `taps`
are those of [`bilinear_sources`](@ref) (two inputs and their weights) or of `cubic_taps` (the inputs and a vector of
their weights).
"""
function interpolation_matrix(like::AbstractArray, taps, n::Int)
	M = zeros(Float32, length(taps), n)
	for (o, t) in enumerate(taps)
		if length(t) == 4
			M[o, t[1]] += t[3]
			M[o, t[2]] += t[4]
		else
			for (i, w) in zip(t...)
				M[o, i] += w
			end
		end
	end
	copyto!(similar(like, eltype(like), size(M)...), M)
end

"""
	interpolate_grid(grid, across, down) -> (width, columns × rows)

The grid `grid` (width, its columns, its rows) interpolated by the matrices `across` (columns, its columns) and `down`
(rows, its rows): one column for each place, row by row. Two products and two permutations, on any device; the
interpolations of learned positions on a device, of `bilinear_grid` and of `vit_positions!`.
"""
function interpolate_grid(grid::AbstractArray{<:Any, 3}, across::AbstractMatrix, down::AbstractMatrix)
	width, n, m = size(grid)
	columns = size(across, 1)
	along = across * reshape(permutedims(grid, (2, 1, 3)), n, width * m)
	placed = reshape(permutedims(reshape(along, columns, width, m), (2, 1, 3)), width * columns, m)
	reshape(placed * transpose(down), width, :)
end

"""
The gradient of the grid of [`interpolate_grid`](@ref) (width, its columns, its rows) from `dout`, that of its output
(width, columns × rows): the products by the transposes of `across` and `down`, in reverse.
"""
function interpolate_grid_backward(dout::AbstractMatrix, width::Int, across::AbstractMatrix, down::AbstractMatrix)
	columns, n = size(across)
	m = size(down, 2)
	placed = reshape(dout, width * columns, :) * down
	along = transpose(across) * reshape(permutedims(reshape(placed, width, columns, m), (2, 1, 3)), columns, width * m)
	permutedims(reshape(along, n, width, m), (2, 1, 3))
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
function patch_merger_forward(merger, x::AbstractMatrix, rows::Int, columns::Int; activation::Symbol = :gelu, keep::Bool = true)
	width, patches = size(x)
	patches == rows * columns || throw(DimensionMismatch("$(patches) patches for a grid of $(rows) by $(columns)."))
	m = merger.merge
	order = merge_order(rows, columns, m)
	n = similar(x, width, patches)
	_, normed, inverse = layer_norm_forward(merger.pre_norm, x; out = n, normed = similar(x, width, patches))
	joined = reshape(n[:, order], width * m * m, :)
	hidden = project_transposed!(similar(joined, size(merger.linear1_weight, 2), size(joined, 2)), merger.linear1_weight,
		layer_bias(merger, :linear1_bias), joined)
	activated = activate!(keep ? copy(hidden) : hidden, activation)
	out = project_transposed!(similar(joined, size(merger.linear2_weight, 2), size(joined, 2)), merger.linear2_weight,
		layer_bias(merger, :linear2_bias), activated)
	out, keep ? (normed = normed, inverse = inverse, joined = joined, hidden = hidden, order = order) : nothing
end

"""
	patch_merger_backward!(gradients, merger, dout, saved; activation = :gelu) -> dx

The backward pass of [`patch_merger_forward`](@ref) from `dout`, the gradient of its output: the gradients of its
parameters given to `gradients` ([`ParameterGradients`](@ref)), and that of the encoder's output returned.
"""
function patch_merger_backward!(gradients::ParameterGradients, merger, dout::AbstractMatrix, saved; activation::Symbol = :gelu)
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
