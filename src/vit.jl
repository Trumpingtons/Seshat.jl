# A Vision Transformer encoder, read and trained, one for the variants that differ only in their options: ViT
# (models/vit/modeling_vit.py), TrOCR's encoder; DINOv2 (models/dinov2/modeling_dinov2.py), with biases of its queries,
# keys and values, LayerScale, its positions interpolated to the image, and a feed-forward layer of GELU or SwiGLU;
# DINOv2 with registers (models/dinov2_with_registers/modeling_dinov2_with_registers.py), with its register tokens and
# its positions interpolated with antialiasing; and DINOv3 (models/dinov3_vit/modeling_dinov3_vit.py), whose positions
# are rotary (RoPE), the queries and keys of the patches rotated by angles of their place in the image. Ported from Hugging Face's transformers 5.27.1, Copyright 2018-2026 The
# Hugging Face Team, Apache License 2.0; the bicubic interpolation of the positions, with and without antialiasing, from
# PyTorch's `interpolate` (aten/src/ATen/native/UpSample.h and cpu/UpSampleKernel.cpp, Copyright Facebook, Inc. and its
# affiliates, BSD-3-Clause); changed in being written in Julia: see NOTICE.md.
#
# An encoder is any structure with the fields these functions read, as TrOCRNetwork has them: the side in pixels of a
# patch (`patch`), the image's `width` and `height` in pixels, the patches' embedding (`patch_weight`, (width, 3 patch²),
# and `patch_bias`), the `cls` token, the register tokens (`registers`, (width, count), none in ViT), the positions as
# published (`table`, the cls token's then those of a square of patches, row by row; none, (width, 0), of DINOv3) and as
# they are added (`position`, the same array as `table` when the image is that square, else `table` interpolated by
# `taps`, those of the rows and of the columns, `nothing` when it is not interpolated), its rotary positions (`rope`, a
# [`ViTRope`](@ref), `nothing` but in DINOv3), the `blocks` ([`ViTBlock`](@ref)), the last `norm`, and how its tensors
# are named (`kind`: `:vit`, `:dinov2` or `:dinov3`). A line's tokens are the cls token, the registers, then the patches.

"""
A block of a Vision Transformer, normalised before each of its two parts. The attention: `norm1`, then `attention`, its
queries, keys and values each with a bias of its own when `biases` says so (query, key, value: all of DINOv2's, the
queries' and values' of DINOv3's), else a bias of zeros, which is not trained (ViT's). The feed-forward layer: `norm2`,
then `fc1_weight` and `fc1_bias`, then GELU, or, with `swiglu`, SiLU of the gate times the rest, then `fc2_weight` and
`fc2_bias`: the gate the first half of the outputs of `fc1_weight`, as DINOv2 holds SwiGLU's two layers in one, or,
when `gate_weight` is not empty, as DINOv3 holds them, the outputs of `gate_weight` and `gate_bias`. The output of each
part, times its LayerScale (`scale1`, `scale2`, empty when it has none), is added to the part's input.
"""
struct ViTBlock{T, M <: AbstractMatrix{T}, V <: AbstractVector{T}}
	norm1::LayerNorm{T, V}
	attention::PARSeqAttention{T, M, V}
	biases::NTuple{3, Bool}
	scale1::V
	norm2::LayerNorm{T, V}
	fc1_weight::M
	fc1_bias::V
	fc2_weight::M
	fc2_bias::V
	scale2::V
	swiglu::Bool
	gate_weight::M
	gate_bias::V
end

"""
DINOv3's rotary positions (RoPE), as transformers' `DINOv3ViTRotaryEmbedding` computes them: the `frequencies` (a quarter
of the width of a head), the cosines and sines of the angles of the image's `down` by `across` patches (`cos`, `sin`,
(width of a head, patches)), each patch's coordinates its centre's, from -1 to 1, and the ranges of the random shift,
jitter and rescaling of those coordinates in training (`shift`, `jitter`, `rescale`, `nothing` for none). The angles are
computed in `Float32`; the cosines and sines are held in arrays of the type `M` of the encoder's.
"""
struct ViTRope{M <: AbstractMatrix}
	frequencies::Vector{Float32}
	down::Int
	across::Int
	cos::M
	sin::M
	shift::Union{Nothing, Float32}
	jitter::Union{Nothing, Float32}
	rescale::Union{Nothing, Float32}
end

"""
The rotary positions of an encoder of heads `head` wide, of base `theta`, for an image of `down` by `across` patches,
with the ranges of their random changes in training.
"""
function ViTRope(head::Int, theta::Real, down::Int, across::Int; shift = nothing, jitter = nothing, rescale = nothing)
	head % 4 == 0 || error("A head of $(head) values is not one of rotary positions, a multiple of 4.")
	frequencies = [1.0f0 / Float32(theta)^Float32(i * (4 / head)) for i in 0:head ÷ 4 - 1]
	f(x) = x === nothing ? nothing : Float32(x)
	rope = ViTRope(frequencies, down, across, zeros(Float32, 0, 0), zeros(Float32, 0, 0), f(shift), f(jitter), f(rescale))
	cos, sin = vit_rope_tables(rope)
	ViTRope(frequencies, down, across, cos, sin, rope.shift, rope.jitter, rope.rescale)
end

"""
The cosines and sines of `rope`'s angles, (width of a head, patches): of each patch, row by row, the angles of its row's
coordinate times each frequency, then of its column's, twice over, each times 2π; with `rng`, as in training, the
coordinates first shifted, jittered and rescaled at random, as transformers does in training mode, one draw for all
the lines (`augment_patches_center_coordinates`).
"""
function vit_rope_tables(rope::ViTRope; rng = nothing)
	down, across, f = rope.down, rope.across, rope.frequencies
	quarter = length(f)
	ys = [2.0f0 * ((Float32(y) + 0.5f0) / Float32(down)) - 1.0f0 for y in 0:down - 1]
	xs = [2.0f0 * ((Float32(x) + 0.5f0) / Float32(across)) - 1.0f0 for x in 0:across - 1]
	shift, stretch, scale = (0.0f0, 0.0f0), (1.0f0, 1.0f0), 1.0f0
	if rng !== nothing
		draw(r) = (2rand(rng, Float32) - 1) * r
		rope.shift === nothing || (shift = (draw(rope.shift), draw(rope.shift)))
		rope.jitter === nothing || (stretch = (exp(draw(log(rope.jitter))), exp(draw(log(rope.jitter)))))
		rope.rescale === nothing || (scale = exp(draw(log(rope.rescale))))
	end
	cos, sin = Matrix{Float32}(undef, 4quarter, down * across), Matrix{Float32}(undef, 4quarter, down * across)
	for y in 1:down, x in 1:across
		patch = (y - 1) * across + x
		cy = (ys[y] + shift[1]) * stretch[1] * scale
		cx = (xs[x] + shift[2]) * stretch[2] * scale
		for (k, c) in ((0, cy), (quarter, cx)), d in 1:quarter
			angle = Float32(2π) * c * f[d]
			for row in (k + d, 2quarter + k + d)
				cos[row, patch], sin[row, patch] = Base.cos(angle), Base.sin(angle)
			end
		end
	end
	cos, sin
end

"""
The queries or keys `x` (width, tokens of `lines` lines, each `places`, its patches after its first `prefix`), each
head's of each patch rotated by `cos` and `sin`, in place, as transformers' `apply_rotary_pos_emb`: the first half of a
head's values `a` and the second `b` become `a cos - b sin` and `b cos + a sin`; with `transpose`, rotated back, as the
backward pass takes a gradient through the rotation.
"""
function vit_rotate!(x::AbstractMatrix, heads::Int, lines::Int, places::Int, prefix::Int, cos::AbstractMatrix,
		sin::AbstractMatrix; transpose::Bool = false)
	head = size(x, 1) ÷ heads
	half = head ÷ 2
	host_array(x) || return vit_rotate_device!(x, heads, lines, places, prefix, cos, sin, transpose)
	@inbounds for l in 1:lines, j in axes(cos, 2)
		column = (l - 1) * places + prefix + j
		for h in 0:heads - 1, d in 1:half
			o = h * head
			a, b = x[o + d, column], x[o + half + d, column]
			c1, s1, c2, s2 = cos[d, j], sin[d, j], cos[half + d, j], sin[half + d, j]
			if transpose
				x[o + d, column] = a * c1 + b * s2
				x[o + half + d, column] = b * c2 - a * s1
			else
				x[o + d, column] = a * c1 - b * s1
				x[o + half + d, column] = b * c2 + a * s2
			end
		end
	end
	x
end

# vit_rotate! on a device: broadcasts over the heads, patches and lines, the tables' halves copied into arrays of their own
function vit_rotate_device!(x::AbstractMatrix, heads::Int, lines::Int, places::Int, prefix::Int, cos::AbstractMatrix,
		sin::AbstractMatrix, transpose::Bool)
	head = size(x, 1) ÷ heads
	half, patches = head ÷ 2, size(cos, 2)
	P = view(reshape(x, head, heads, places, lines), :, :, prefix + 1:prefix + patches, :)
	a, b = view(P, 1:half, :, :, :), view(P, half + 1:head, :, :, :)
	table(t, rows) = reshape(t[rows, :], half, 1, patches, 1)
	c1, s1, c2, s2 = table(cos, 1:half), table(sin, 1:half), table(cos, half + 1:head), table(sin, half + 1:head)
	if transpose
		turned = a .* c1 .+ b .* s2
		b .= b .* c2 .- a .* s1
	else
		turned = a .* c1 .- b .* s1
		b .= b .* c2 .+ a .* s2
	end
	a .= turned
	x
end

"""The patches of an image of `encoder`."""
vit_patches(encoder) = (encoder.height ÷ encoder.patch) * (encoder.width ÷ encoder.patch)

"""The tokens of a line in the output of `encoder`: the cls token, the registers and the patches."""
vit_places(encoder) = 1 + size(encoder.registers, 2) + vit_patches(encoder)

"""The width of the feed-forward layer of `b` after its activation: half the outputs of `fc1_weight` with SwiGLU in one layer."""
vit_hidden(b::ViTBlock) = b.swiglu && isempty(b.gate_weight) ? size(b.fc1_weight, 1) ÷ 2 : size(b.fc1_weight, 1)

"""The outputs of the first layer of the feed-forward layer of `b`: with SwiGLU, its gate's then the rest."""
vit_first_width(b::ViTBlock) = b.swiglu ? 2vit_hidden(b) : vit_hidden(b)

"""The first layer of the feed-forward layer of `b` on `x`, written into `hidden` (`vit_first_width(b)`, columns)."""
function vit_first!(hidden::AbstractMatrix, b::ViTBlock, x::AbstractMatrix)
	if isempty(b.gate_weight)
		LinearAlgebra.mul!(hidden, b.fc1_weight, x)
		hidden .+= b.fc1_bias
	else
		n = size(b.fc1_weight, 1)
		gate, rest = view(hidden, 1:n, :), view(hidden, n + 1:2n, :)
		LinearAlgebra.mul!(gate, b.gate_weight, x)
		gate .+= b.gate_bias
		LinearAlgebra.mul!(rest, b.fc1_weight, x)
		rest .+= b.fc1_bias
	end
	hidden
end

"""
The patches of the image `x` (width, height, 3) on the device of `like`, each a column of `p` × `p` × 3 values, row by
row, as [`vit_encode`](@ref) lays them out on the CPU: the image moved once (its bytes counted in
[`transfers`](@ref)) when it is the CPU's, then one reshape and one permutation.
"""
function device_patches(like::AbstractMatrix, x::AbstractArray{<:Real, 3}, p::Int, across::Int, down::Int)
	image = view(x, 1:across * p, 1:down * p, :)
	if host_array(x)
		seconds = @elapsed image = copyto!(similar(like, size(image)), convert(Array{eltype(like)}, image))
		count_transfer(seconds, image)
	end
	reshape(permutedims(reshape(image, p, across, p, down, 3), (1, 3, 5, 2, 4)), p * p * 3, across * down)
end

"""SiLU, `x` times its sigmoid, computed as PyTorch's CPU kernel computes it, `x / (1 + exp(-x))`."""
vit_silu(x::T) where {T <: AbstractFloat} = x / (one(T) + exp(-x))

"""SwiGLU of the outputs `hidden` of the first layer (2n, columns), written into `a` (n, columns): SiLU of the first n times the last n."""
function vit_swiglu!(a::AbstractMatrix, hidden::AbstractMatrix)
	host_array(hidden) || return vit_swiglu_device!(a, hidden)
	n = size(a, 1)
	@inbounds for j in axes(a, 2)
		@simd for i in 1:n
			a[i, j] = vit_silu(hidden[i, j]) * hidden[n + i, j]
		end
	end
	a
end

# vit_swiglu! on a device, by a broadcast
function vit_swiglu_device!(a::AbstractMatrix, hidden::AbstractMatrix)
	n = size(a, 1)
	a .= vit_silu.(view(hidden, 1:n, :)) .* view(hidden, n + 1:2n, :)
end

"""The gradient of `hidden` (2n, columns) from `da`, that of SwiGLU's output (n, columns), written into `dhidden`."""
function vit_swiglu_backward!(dhidden::AbstractMatrix, da::AbstractMatrix, hidden::AbstractMatrix)
	n = size(da, 1)
	@inbounds for j in axes(da, 2)
		@simd for i in 1:n
			g, u = hidden[i, j], hidden[n + i, j]
			s = 1.0f0 / (1.0f0 + exp(-g))
			dhidden[n + i, j] = da[i, j] * g * s
			dhidden[i, j] = da[i, j] * u * s * (1.0f0 + g * (1.0f0 - s))
		end
	end
	dhidden
end

"""The sum over its columns of `a .* b`, each row's, added to `g`."""
function add_row_products!(g::AbstractVector, a::AbstractMatrix, b::AbstractMatrix)
	@inbounds for j in axes(a, 2)
		@simd for i in axes(a, 1)
			g[i] += a[i, j] * b[i, j]
		end
	end
	g
end

"""
PyTorch's weights of the bicubic interpolation (A = -0.75, `align_corners = false`) of an axis of `n` values to `m`, for
each output: the four inputs it is made of, clamped to the axis, and their weights, in `Float32` as PyTorch computes
them on the CPU (`HelperInterpCubic`).
"""
function cubic_taps(n::Int, m::Int)
	a = -0.75f0
	near(x) = ((a + 2) * x - (a + 3)) * x * x + 1
	far(x) = ((a * x - 5a) * x + 8a) * x - 4a
	scale = Float32(n) / Float32(m)
	map(0:m - 1) do o
		real = scale * (Float32(o) + 0.5f0) - 0.5f0
		index = min(floor(Int, real), n - 1)
		t = clamp(real - index, 0.0f0, 1.0f0)
		(clamp.(index - 1:index + 2, 0, n - 1) .+ 1, Float32[far(t + 1), near(t), near(1 - t), far((1 - t) + 1)])
	end
end

"""
PyTorch's weights of the bicubic interpolation with antialiasing (`antialias = true`, `align_corners = false`) of an
axis of `n` values to `m`, as Pillow scales: Keys' kernel of A = -0.5, stretched by the scale when the axis shrinks,
over the inputs it covers, its weights divided by their sum (`_compute_weights_aa` of UpSampleKernel.cpp).
"""
function antialiased_cubic_taps(n::Int, m::Int)
	a = -0.5f0
	function kernel(x::Float32)
		x = abs(x)
		x < 1 && return ((a + 2) * x - (a + 3)) * x * x + 1
		x < 2 && return ((a * x - 5a) * x + 8a) * x - 4a
		0.0f0
	end
	scale = Float32(n) / Float32(m)
	support = scale >= 1 ? 2.0 * scale : 2.0
	inverse = scale >= 1 ? 1.0f0 / scale : 1.0f0
	most = ceil(Int, support) * 2 + 1
	map(0:m - 1) do o
		centre = Float32(scale * (o + 0.5))
		low = max(trunc(Int, centre - support + 0.5), 0)
		count = clamp(min(trunc(Int, centre + support + 0.5), n) - low, 0, most)
		w = Float32[kernel(Float32(((j + low - centre) + 0.5) * inverse)) for j in 0:count - 1]
		total = 0.0f0
		foreach(x -> total += x, w)
		total == 0 || (w ./= total)
		(collect(low + 1:low + count), w)
	end
end

"""
The positions `table` (width, the cls token's then those of a square of patches, row by row) interpolated by `taps`
(those of the rows, then of the columns: each output's inputs and their weights), written into `position`: each the
sum over its rows of the sum over its columns of the inputs, each times its weight, in `Float32`, in PyTorch's order;
the cls token's as it is. On a device, by two products ([`interpolate_grid`](@ref)).
"""
function vit_positions!(position::AbstractMatrix, table::AbstractMatrix, taps)
	rows, columns = taps
	width, side = size(table, 1), isqrt(size(table, 2) - 1)
	if !host_array(table)
		position[:, 1:1] .= view(table, :, 1:1)
		grid = reshape(table[:, 2:size(table, 2)], width, side, side)
		position[:, 2:end] .= interpolate_grid(grid, interpolation_matrix(grid, columns, side), interpolation_matrix(grid, rows, side))
		return position
	end
	grid = reshape(view(table, :, 2:size(table, 2)), width, side, side)
	position[:, 1] = view(table, :, 1)
	@inbounds for y in eachindex(rows), x in eachindex(columns)
		(ys, wy), (xs, wx) = rows[y], columns[x]
		place = 1 + (y - 1) * length(columns) + x
		for c in 1:width
			total = 0.0f0
			for i in eachindex(ys)
				t = grid[c, xs[1], ys[i]] * wx[1]
				for j in 2:length(xs)
					t += grid[c, xs[j], ys[i]] * wx[j]
				end
				total = i == 1 ? t * wy[1] : total + t * wy[i]
			end
			position[c, place] = total
		end
	end
	position
end

"""The gradient of the table of [`vit_positions!`](@ref) from `dposition`, that of its output, added to `dtable`."""
function vit_positions_backward!(dtable::AbstractMatrix, dposition::AbstractMatrix, taps)
	rows, columns = taps
	width, side = size(dtable, 1), isqrt(size(dtable, 2) - 1)
	view(dtable, :, 1:1) .+= view(dposition, :, 1:1)
	if !host_array(dtable)
		dgrid = interpolate_grid_backward(dposition[:, 2:end], width, interpolation_matrix(dtable, columns, side),
			interpolation_matrix(dtable, rows, side))
		view(dtable, :, 2:size(dtable, 2)) .+= reshape(dgrid, width, :)
		return dtable
	end
	grid = reshape(view(dtable, :, 2:size(dtable, 2)), width, side, side)
	@inbounds for y in eachindex(rows), x in eachindex(columns)
		(ys, wy), (xs, wx) = rows[y], columns[x]
		place = 1 + (y - 1) * length(columns) + x
		for i in eachindex(ys), j in eachindex(xs)
			w = wy[i] * wx[j]
			for c in 1:width
				grid[c, xs[j], ys[i]] += w * dposition[c, place]
			end
		end
	end
	dtable
end

"""
The positions of the encoder whose table (as published) is `table`, a square of `side` patches, for an image of `down`
rows of `across` patches: the table itself when the image is that square, else the table interpolated, by PyTorch's
bicubic interpolation, with antialiasing when `antialias` (DINOv2 with registers) and without (DINOv2). Returns the
positions and the taps, `nothing` when they are the table.
"""
function vit_positions(table::AbstractMatrix, down::Int, across::Int; antialias::Bool = false)
	side = isqrt(size(table, 2) - 1)
	side^2 + 1 == size(table, 2) || error("A table of $(size(table, 2)) positions is not that of a square of patches.")
	down == side && across == side && return table, nothing
	f = antialias ? antialiased_cubic_taps : cubic_taps
	taps = (f(side, down), f(side, across))
	vit_positions!(similar(table, size(table, 1), 1 + down * across), table, taps), taps
end

"""The tokens of `lines` lines, the patches' embeddings `embedded` among them, with their positions, written into `h` (width, tokens)."""
function vit_embed!(h::AbstractMatrix, embedded::AbstractMatrix, encoder, lines::Int)
	places, registers, n = vit_places(encoder), size(encoder.registers, 2), vit_patches(encoder)
	positions = !isempty(encoder.position)
	for l in 1:lines
		start = (l - 1) * places
		h[:, start + 1] = encoder.cls
		positions && (view(h, :, start + 1) .+= view(encoder.position, :, 1))
		patches = view(h, :, start + registers + 2:start + places)
		patches .= view(embedded, :, (l - 1) * n + 1:l * n)
		positions && (patches .+= view(encoder.position, :, 2:n + 1))
		registers > 0 && (view(h, :, start + 2:start + registers + 1) .= encoder.registers)
	end
	h
end

"""
The images `xs` (width, height, 3) encoded by `encoder`, as in reading, in the arrays of `buffers`
([`TrOCREncoderBuffers`](@ref)): each line's output (width, tokens), a view of them. `rope`, the cosines and sines of
rotary positions, those of reading by default ([`vit_rope_tables`](@ref)).
"""
function vit_encode(encoder, xs::AbstractVector{<:AbstractArray{<:Real, 3}}, buffers;
		rope = encoder.rope === nothing ? nothing : (encoder.rope.cos, encoder.rope.sin))
	p = encoder.patch
	across, down = encoder.width ÷ p, encoder.height ÷ p
	n, places, lines = across * down, vit_places(encoder), length(xs)
	first_columns(m, c) = view(m, :, 1:c)
	patches, embedded = first_columns(buffers.patches, n * lines), first_columns(buffers.embedded, n * lines)
	h, normed, q, k, v, heads, projected, all_hidden = (first_columns(m, places * lines) for m in (buffers.h, buffers.normed,
		buffers.q, buffers.k, buffers.v, buffers.heads, buffers.projected, buffers.hidden))
	for (l, x) in enumerate(xs)
		if host_array(patches)
			# the patches row by row, as the convolution's output is flattened
			for row in 0:down - 1, column in 0:across - 1
				patches[:, (l - 1) * n + row * across + column + 1] = vec(view(x, column * p + 1:column * p + p, row * p + 1:row * p + p, :))
			end
		else
			view(patches, :, (l - 1) * n + 1:l * n) .= device_patches(patches, x, p, across, down)
		end
	end
	project!(embedded, encoder.patch_weight, encoder.patch_bias, patches)
	vit_embed!(h, embedded, encoder, lines)
	for b in encoder.blocks
		a = b.attention
		size_head = size(q, 1) ÷ a.heads
		layer_norm!(normed, b.norm1, h)
		# the biases of the queries, keys and values, DINOv2's; ViT has none, its biases zeros
		project!(q, a.q_weight, a.q_bias, normed)
		project!(k, a.k_weight, a.k_bias, normed)
		project!(v, a.v_weight, a.v_bias, normed)
		if rope !== nothing
			vit_rotate!(q, a.heads, lines, places, 1 + size(encoder.registers, 2), rope...)
			vit_rotate!(k, a.heads, lines, places, 1 + size(encoder.registers, 2), rope...)
		end
		for l in 1:lines
			r = (l - 1) * places + 1:l * places
			grouped_attention!(view(heads, :, r), view(q, :, r), view(k, :, r), view(v, :, r), a.heads, a.heads, size_head; buffers.scores)
		end
		project!(projected, a.out_weight, a.out_bias, heads)
		isempty(b.scale1) ? (h .+= projected) : (h .+= b.scale1 .* projected)
		layer_norm!(normed, b.norm2, h)
		hidden = view(all_hidden, 1:vit_first_width(b), :)
		vit_first!(hidden, b, normed)
		if b.swiglu
			activated = vit_swiglu!(view(hidden, 1:vit_hidden(b), :), hidden)
			project!(projected, b.fc2_weight, b.fc2_bias, activated)
		else
			project!(projected, b.fc2_weight, b.fc2_bias, trocr_gelu!(hidden))
		end
		isempty(b.scale2) ? (h .+= projected) : (h .+= b.scale2 .* projected)
	end
	layer_norm!(normed, encoder.norm, h)
	[view(normed, :, (l - 1) * places + 1:l * places) for l in 1:lines]
end

"""
The forward pass of `encoder` in training, on the images `xs` (width, height, 3), in the arrays of `workspace`: its
output (width, tokens of all lines), and what its backward pass ([`vit_backward!`](@ref)) needs: of each block, the
normalised values of its normalisations, its queries, keys and values, the output of its heads, the input of its
activation, and, of a part with LayerScale, the output it scales. The attention's probabilities, the activation and
its derivative are computed again in the backward pass. `rope`, the cosines and sines of rotary positions, those of
reading by default.
"""
function vit_forward(encoder, xs::AbstractVector{<:AbstractArray{<:Real, 3}}; workspace = nothing,
		rope = encoder.rope === nothing ? nothing : (encoder.rope.cos, encoder.rope.sin))
	lines, places = length(xs), vit_places(encoder)
	n = vit_patches(encoder)
	width, columns = size(encoder.patch_weight, 1), places * lines
	patches = trocr_patches!(kept_array(workspace, (size(encoder.patch_weight, 2), n * lines)), encoder, xs)
	embedded = passed_array(workspace, 1, (width, n * lines))
	LinearAlgebra.mul!(embedded, encoder.patch_weight, patches)
	embedded .+= encoder.patch_bias
	# the encoder's running sum, in place
	h = vit_embed!(passed_array(workspace, 2, (width, columns)), embedded, encoder, lines)
	span(l) = (l - 1) * places + 1:l * places
	scores = [kept_array(workspace, (places, places)) for _ in 1:lines]
	saved = Vector{Any}(undef, length(encoder.blocks))
	for (i, b) in enumerate(encoder.blocks)
		a = b.attention
		n1 = passed_array(workspace, 3, (width, columns))
		normed1 = kept_array(workspace, (width, columns))
		_, _, inverse1 = layer_norm_forward(b.norm1, h; out = n1, normed = normed1)
		q, k, v, heads = (kept_array(workspace, (width, columns)) for _ in 1:4)
		for (y, weight, bias) in ((q, a.q_weight, a.q_bias), (k, a.k_weight, a.k_bias), (v, a.v_weight, a.v_bias))
			LinearAlgebra.mul!(y, weight, n1)
			y .+= bias
		end
		# the queries and keys of the patches rotated, as the attention reads them and its backward pass keeps them
		if rope !== nothing
			vit_rotate!(q, a.heads, lines, places, 1 + size(encoder.registers, 2), rope...)
			vit_rotate!(k, a.heads, lines, places, 1 + size(encoder.registers, 2), rope...)
		end
		Threads.@threads for l in 1:lines
			r = span(l)
			trocr_attention!(view(heads, :, r), view(q, :, r), view(k, :, r), view(v, :, r), a.heads, false, scores[l])
		end
		attended = isempty(b.scale1) ? n1 : kept_array(workspace, (width, columns))
		LinearAlgebra.mul!(attended, a.out_weight, heads)
		if isempty(b.scale1)
			h .+= attended .+ a.out_bias
		else
			attended .+= a.out_bias
			h .+= b.scale1 .* attended
		end
		n2 = passed_array(workspace, 3, (width, columns))
		normed2 = kept_array(workspace, (width, columns))
		_, _, inverse2 = layer_norm_forward(b.norm2, h; out = n2, normed = normed2)
		hidden = vit_first!(kept_array(workspace, (vit_first_width(b), columns)), b, n2)
		activated = passed_array(workspace, 4, (vit_hidden(b), columns))
		if b.swiglu
			vit_swiglu!(activated, hidden)
		else
			gelu_with_derivative!(copyto!(activated, hidden), passed_array(workspace, 1, (vit_hidden(b), columns)))
		end
		fed = isempty(b.scale2) ? passed_array(workspace, 3, (width, columns)) : kept_array(workspace, (width, columns))
		LinearAlgebra.mul!(fed, b.fc2_weight, activated)
		if isempty(b.scale2)
			h .+= fed .+ b.fc2_bias
		else
			fed .+= b.fc2_bias
			h .+= b.scale2 .* fed
		end
		saved[i] = (normed1 = normed1, inverse1 = inverse1, q = q, k = k, v = v, heads = heads, normed2 = normed2,
			inverse2 = inverse2, hidden = hidden, attended = isempty(b.scale1) ? nothing : attended, fed = isempty(b.scale2) ? nothing : fed)
	end
	out, normed = kept_array(workspace, (width, columns)), kept_array(workspace, (width, columns))
	_, _, inverse = layer_norm_forward(encoder.norm, h; out, normed)
	out, (patches = patches, blocks = saved, normed = normed, inverse = inverse, lines = lines, scores = scores, rope = rope)
end

"""
The backward pass of [`vit_forward`](@ref) from `dout`, the gradient of its output, in the arrays of `workspace`: the
gradients of the encoder's weights added to `g`, an encoder of its sizes. The gradient of the positions goes to their
table (`g.table`), through the interpolation when they are interpolated; those of the weights of the layers `lora`
adapts, to their adapters ([`add_weight_gradient!`](@ref)).
"""
function vit_backward!(g, encoder, s, dout::AbstractMatrix; workspace = nothing, lora = nothing)
	lines, places = s.lines, vit_places(encoder)
	registers, n = size(encoder.registers, 2), vit_patches(encoder)
	width, columns = size(dout)
	span(l) = (l - 1) * places + 1:l * places
	dscores = [kept_array(workspace, (places, places)) for _ in 1:lines]
	dh = trocr_norm_backward!(passed_array(workspace, 1, (width, columns)), g.norm, encoder.norm, s.normed, s.inverse, dout)
	for i in reverse(eachindex(encoder.blocks))
		b, gb, t = encoder.blocks[i], g.blocks[i], s.blocks[i]
		inner = vit_hidden(b)
		# the feed-forward layer, after the second normalisation, its activation computed again from its input
		dfed = dh
		if !isempty(b.scale2)
			add_row_products!(gb.scale2, dh, t.fed)
			dfed = passed_array(workspace, 6, (width, columns))
			dfed .= b.scale2 .* dh
		end
		activated = passed_array(workspace, 2, (inner, columns))
		derivative = b.swiglu ? nothing : passed_array(workspace, 3, (inner, columns))
		b.swiglu ? vit_swiglu!(activated, t.hidden) : gelu_with_derivative!(copyto!(activated, t.hidden), derivative)
		add_weight_gradient!(gb.fc2_weight, dfed, activated, lora)
		add_row_sums!(gb.fc2_bias, dfed)
		dactivated = LinearAlgebra.mul!(activated, transpose(b.fc2_weight), dfed)
		dhidden = b.swiglu ? vit_swiglu_backward!(passed_array(workspace, 7, size(t.hidden)), dactivated, t.hidden) : (dactivated .*= derivative)
		n2 = renormed!(passed_array(workspace, 3, (width, columns)), b.norm2, t.normed2)
		dn2 = passed_array(workspace, 4, (width, columns))
		if isempty(b.gate_weight)
			add_weight_gradient!(gb.fc1_weight, dhidden, n2, lora)
			add_row_sums!(gb.fc1_bias, dhidden)
			LinearAlgebra.mul!(dn2, transpose(b.fc1_weight), dhidden)
		else
			dgate, drest = view(dhidden, 1:inner, :), view(dhidden, inner + 1:2inner, :)
			add_weight_gradient!(gb.gate_weight, dgate, n2, lora)
			add_row_sums!(gb.gate_bias, dgate)
			add_weight_gradient!(gb.fc1_weight, drest, n2, lora)
			add_row_sums!(gb.fc1_bias, drest)
			LinearAlgebra.mul!(dn2, transpose(b.gate_weight), dgate)
			LinearAlgebra.mul!(dn2, transpose(b.fc1_weight), drest, 1.0f0, 1.0f0)
		end
		trocr_norm_backward!(dh, gb.norm2, b.norm2, t.normed2, t.inverse2, dn2; add = true)
		# the attention, after the first normalisation, its probabilities computed again
		a, ga = b.attention, gb.attention
		dattended = dh
		if !isempty(b.scale1)
			add_row_products!(gb.scale1, dh, t.attended)
			dattended = passed_array(workspace, 6, (width, columns))
			dattended .= b.scale1 .* dh
		end
		add_weight_gradient!(ga.out_weight, dattended, t.heads, lora)
		add_row_sums!(ga.out_bias, dattended)
		dheads = LinearAlgebra.mul!(passed_array(workspace, 2, (width, columns)), transpose(a.out_weight), dattended)
		dq, dk, dv = (passed_array(workspace, j, (width, columns)) for j in 3:5)
		Threads.@threads for l in 1:lines
			r = span(l)
			trocr_attention_backward!(view(dq, :, r), view(dk, :, r), view(dv, :, r), view(dheads, :, r), view(t.q, :, r),
				view(t.k, :, r), view(t.v, :, r), a.heads, false, s.scores[l], dscores[l])
		end
		# through the rotation of the queries and keys, back to their projections
		if s.rope !== nothing
			vit_rotate!(dq, a.heads, lines, places, 1 + registers, s.rope...; transpose = true)
			vit_rotate!(dk, a.heads, lines, places, 1 + registers, s.rope...; transpose = true)
		end
		b.biases[1] && add_row_sums!(ga.q_bias, dq)
		b.biases[2] && add_row_sums!(ga.k_bias, dk)
		b.biases[3] && add_row_sums!(ga.v_bias, dv)
		n1 = renormed!(passed_array(workspace, 2, (width, columns)), b.norm1, t.normed1)
		add_weight_gradient!(ga.q_weight, dq, n1, lora)
		add_weight_gradient!(ga.k_weight, dk, n1, lora)
		add_weight_gradient!(ga.v_weight, dv, n1, lora)
		dn1 = LinearAlgebra.mul!(n1, transpose(a.q_weight), dq)
		LinearAlgebra.mul!(dn1, transpose(a.k_weight), dk, 1.0f0, 1.0f0)
		LinearAlgebra.mul!(dn1, transpose(a.v_weight), dv, 1.0f0, 1.0f0)
		trocr_norm_backward!(dh, gb.norm1, b.norm1, t.normed1, t.inverse1, dn1; add = true)
	end
	# the cls token, the registers, the positions (into their table, through the interpolation when there is one) and
	# the patches' embedding
	positions = !isempty(encoder.position)
	dposition = encoder.taps === nothing ? g.table : fill!(passed_array(workspace, 6, size(encoder.position)), 0.0f0)
	dembedded = passed_array(workspace, 2, (width, n * lines))
	for l in 1:lines
		start = (l - 1) * places
		g.cls .+= view(dh, :, start + 1)
		positions && (view(dposition, :, 1) .+= view(dh, :, start + 1))
		registers > 0 && (g.registers .+= view(dh, :, start + 2:start + registers + 1))
		patches = view(dh, :, start + registers + 2:start + places)
		positions && (view(dposition, :, 2:n + 1) .+= patches)
		view(dembedded, :, (l - 1) * n + 1:l * n) .= patches
	end
	encoder.taps === nothing || vit_positions_backward!(g.table, dposition, encoder.taps)
	LinearAlgebra.mul!(g.patch_weight, dembedded, transpose(s.patches), 1.0f0, 1.0f0)
	add_row_sums!(g.patch_bias, dembedded)
	g
end

"""
The weights of `encoder` that training changes, each given to `add!(name, array, transposed)` with its name in
transformers' file of the model, after `prefix` (`"encoder."` in a `VisionEncoderDecoderModel`), and whether it is
held as the transpose of the file's tensor: the patches' embedding, the cls token, the registers, the table of
positions, and of each block its normalisations, its queries, keys and values (with the biases it has), the output of
its attention, its LayerScale and its feed-forward layer (of SwiGLU, `mlp.weights_in` and `mlp.weights_out` in DINOv2,
`mlp.gate_proj`, `mlp.up_proj` and `mlp.down_proj` in DINOv3), named as ViT's, DINOv2's or DINOv3's (`encoder.kind`); and
the last normalisation.
"""
function vit_named_parameters!(add!, encoder; prefix::AbstractString = "encoder.")
	linear!(name, weight, bias) = (add!("$(name).weight", weight, true); add!("$(name).bias", bias, false))
	norm!(name, n::LayerNorm) = (add!("$(name).weight", n.weight, false); add!("$(name).bias", n.bias, false))
	kind = encoder.kind
	linear!(kind == :dinov3 ? "$(prefix)embeddings.patch_embeddings" : "$(prefix)embeddings.patch_embeddings.projection",
		encoder.patch_weight, encoder.patch_bias)
	add!("$(prefix)embeddings.cls_token", encoder.cls, false)
	isempty(encoder.registers) || add!("$(prefix)embeddings.register_tokens", encoder.registers, false)
	isempty(encoder.table) || add!("$(prefix)embeddings.position_embeddings", encoder.table, false)
	for (i, b) in enumerate(encoder.blocks)
		e, a = vit_block_name(encoder, i; prefix), b.attention
		norm!(kind == :vit ? "$(e).layernorm_before" : "$(e).norm1", b.norm1)
		parts = kind == :dinov3 ? ("attention.q_proj", "attention.k_proj", "attention.v_proj") :
			("attention.attention.query", "attention.attention.key", "attention.attention.value")
		for (part, weight, bias, has) in zip(parts, (a.q_weight, a.k_weight, a.v_weight), (a.q_bias, a.k_bias, a.v_bias), b.biases)
			add!("$(e).$(part).weight", weight, true)
			has && add!("$(e).$(part).bias", bias, false)
		end
		linear!(kind == :dinov3 ? "$(e).attention.o_proj" : "$(e).attention.output.dense", a.out_weight, a.out_bias)
		isempty(b.scale1) || add!("$(e).layer_scale1.lambda1", b.scale1, false)
		norm!(kind == :vit ? "$(e).layernorm_after" : "$(e).norm2", b.norm2)
		isempty(b.gate_weight) || linear!("$(e).mlp.gate_proj", b.gate_weight, b.gate_bias)
		first, second = kind == :dinov3 ? ("mlp.up_proj", "mlp.down_proj") : b.swiglu ? ("mlp.weights_in", "mlp.weights_out") :
			kind == :dinov2 ? ("mlp.fc1", "mlp.fc2") : ("intermediate.dense", "output.dense")
		linear!("$(e).$(first)", b.fc1_weight, b.fc1_bias)
		linear!("$(e).$(second)", b.fc2_weight, b.fc2_bias)
		isempty(b.scale2) || add!("$(e).layer_scale2.lambda1", b.scale2, false)
	end
	norm!(vit_norm_name(encoder; prefix), encoder.norm)
end

"""The name of block `i` of `encoder` in its file, after `prefix`: `encoder.layer.i - 1`, or `layer.i - 1` in DINOv3."""
vit_block_name(encoder, i::Int; prefix::AbstractString = "encoder.") =
	encoder.kind == :dinov3 ? "$(prefix)layer.$(i - 1)" : "$(prefix)encoder.layer.$(i - 1)"

"""The name of the last normalisation of `encoder` in its file, after `prefix`: `layernorm`, or `norm` in DINOv3."""
vit_norm_name(encoder; prefix::AbstractString = "encoder.") = encoder.kind == :dinov3 ? "$(prefix)norm" : "$(prefix)layernorm"
