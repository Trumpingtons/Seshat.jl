# A Vision Transformer encoder, read and trained, one for the variants that differ only in their options: ViT
# (models/vit/modeling_vit.py), TrOCR's encoder; DINOv2 (models/dinov2/modeling_dinov2.py), with biases of its queries,
# keys and values, LayerScale, its positions interpolated to the image, and a feed-forward layer of GELU or SwiGLU; and
# DINOv2 with registers (models/dinov2_with_registers/modeling_dinov2_with_registers.py), with its register tokens and
# its positions interpolated with antialiasing. Ported from Hugging Face's transformers 5.27.1, Copyright 2018-2026 The
# Hugging Face Team, Apache License 2.0; the bicubic interpolation of the positions, with and without antialiasing, from
# PyTorch's `interpolate` (aten/src/ATen/native/UpSample.h and cpu/UpSampleKernel.cpp, Copyright Facebook, Inc. and its
# affiliates, BSD-3-Clause); changed in being written in Julia: see NOTICE.md.
#
# An encoder is any structure with the fields these functions read, as TrOCRNetwork has them: the side in pixels of a
# patch (`patch`), the image's `width` and `height` in pixels, the patches' embedding (`patch_weight`, (width, 3 patch²),
# and `patch_bias`), the `cls` token, the register tokens (`registers`, (width, count), none in ViT), the positions as
# published (`table`, the cls token's then those of a square of patches, row by row) and as they are added (`position`,
# the same array as `table` when the image is that square, else `table` interpolated by `taps`, those of the rows and of
# the columns, `nothing` when it is not interpolated), the `blocks` ([`ViTBlock`](@ref)), the last `norm`, and whether
# its tensors are named as DINOv2's (`dinov2`). A line's tokens are the cls token, the registers, then the patches.

"""
A block of a Vision Transformer, normalised before each of its two parts. The attention: `norm1`, then `attention`, its
queries, keys and values with biases of their own when `biases` (DINOv2's), else biases of zeros, which are not
trained (ViT's). The feed-forward layer: `norm2`, then `fc1_weight` and `fc1_bias`, then GELU, or, with `swiglu`, SiLU
of the first half of their outputs times the second half, then `fc2_weight` and `fc2_bias`. The output of each part,
times its LayerScale (`scale1`, `scale2`, empty when it has none), is added to the part's input.
"""
struct ViTBlock
	norm1::LayerNorm
	attention::PARSeqAttention
	biases::Bool
	scale1::Vector{Float32}
	norm2::LayerNorm
	fc1_weight::Matrix{Float32}
	fc1_bias::Vector{Float32}
	fc2_weight::Matrix{Float32}
	fc2_bias::Vector{Float32}
	scale2::Vector{Float32}
	swiglu::Bool
end

"""The tokens of a line in the output of `encoder`: the cls token, the registers and the patches."""
vit_places(encoder) = size(encoder.position, 2) + size(encoder.registers, 2)

"""The width of the feed-forward layer of `b` after its activation: half the outputs of `fc1_weight` with SwiGLU."""
vit_hidden(b::ViTBlock) = b.swiglu ? size(b.fc1_weight, 1) ÷ 2 : size(b.fc1_weight, 1)

"""SiLU, `x` times its sigmoid, computed as PyTorch's CPU kernel computes it, `x / (1 + exp(-x))`."""
vit_silu(x::Float32) = x / (1.0f0 + exp(-x))

"""SwiGLU of the outputs `hidden` of the first layer (2n, columns), written into `a` (n, columns): SiLU of the first n times the last n."""
function vit_swiglu!(a::AbstractMatrix{Float32}, hidden::AbstractMatrix{Float32})
	n = size(a, 1)
	@inbounds for j in axes(a, 2)
		@simd for i in 1:n
			a[i, j] = vit_silu(hidden[i, j]) * hidden[n + i, j]
		end
	end
	a
end

"""The gradient of `hidden` (2n, columns) from `da`, that of SwiGLU's output (n, columns), written into `dhidden`."""
function vit_swiglu_backward!(dhidden::AbstractMatrix{Float32}, da::AbstractMatrix{Float32}, hidden::AbstractMatrix{Float32})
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
function add_row_products!(g::AbstractVector{Float32}, a::AbstractMatrix{Float32}, b::AbstractMatrix{Float32})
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
the cls token's as it is.
"""
function vit_positions!(position::AbstractMatrix{Float32}, table::AbstractMatrix{Float32}, taps)
	rows, columns = taps
	width, side = size(table, 1), isqrt(size(table, 2) - 1)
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
function vit_positions_backward!(dtable::AbstractMatrix{Float32}, dposition::AbstractMatrix{Float32}, taps)
	rows, columns = taps
	width, side = size(dtable, 1), isqrt(size(dtable, 2) - 1)
	view(dtable, :, 1) .+= view(dposition, :, 1)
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
function vit_positions(table::Matrix{Float32}, down::Int, across::Int; antialias::Bool = false)
	side = isqrt(size(table, 2) - 1)
	side^2 + 1 == size(table, 2) || error("A table of $(size(table, 2)) positions is not that of a square of patches.")
	down == side && across == side && return table, nothing
	f = antialias ? antialiased_cubic_taps : cubic_taps
	taps = (f(side, down), f(side, across))
	vit_positions!(Matrix{Float32}(undef, size(table, 1), 1 + down * across), table, taps), taps
end

"""The tokens of `lines` lines, the patches' embeddings `embedded` among them, with their positions, written into `h` (width, tokens)."""
function vit_embed!(h::AbstractMatrix{Float32}, embedded::AbstractMatrix{Float32}, encoder, lines::Int)
	places, registers, n = vit_places(encoder), size(encoder.registers, 2), size(encoder.position, 2) - 1
	for l in 1:lines
		start = (l - 1) * places
		h[:, start + 1] = encoder.cls
		view(h, :, start + 1) .+= view(encoder.position, :, 1)
		patches = view(h, :, start + registers + 2:start + places)
		patches .= view(embedded, :, (l - 1) * n + 1:l * n)
		patches .+= view(encoder.position, :, 2:n + 1)
		registers > 0 && (view(h, :, start + 2:start + registers + 1) .= encoder.registers)
	end
	h
end

"""
The images `xs` (width, height, 3) encoded by `encoder`, as in reading, in the arrays of `buffers`
([`TrOCREncoderBuffers`](@ref)): each line's output (width, tokens), a view of them.
"""
function vit_encode(encoder, xs::AbstractVector{Array{Float32, 3}}, buffers)
	p = encoder.patch
	across, down = encoder.width ÷ p, encoder.height ÷ p
	n, places, lines = across * down, vit_places(encoder), length(xs)
	first_columns(m, c) = view(m, :, 1:c)
	patches, embedded = first_columns(buffers.patches, n * lines), first_columns(buffers.embedded, n * lines)
	h, normed, q, k, v, heads, projected, hidden = (first_columns(m, places * lines) for m in (buffers.h, buffers.normed,
		buffers.q, buffers.k, buffers.v, buffers.heads, buffers.projected, buffers.hidden))
	for (l, x) in enumerate(xs)
		# the patches row by row, as the convolution's output is flattened
		for row in 0:down - 1, column in 0:across - 1
			patches[:, (l - 1) * n + row * across + column + 1] = vec(view(x, column * p + 1:column * p + p, row * p + 1:row * p + p, :))
		end
	end
	project!(embedded, encoder.patch_weight, encoder.patch_bias, patches)
	vit_embed!(h, embedded, encoder, lines)
	for b in encoder.blocks
		a = b.attention
		layer_norm!(normed, b.norm1, h)
		# the biases of the queries, keys and values, DINOv2's; ViT has none, its biases zeros
		project!(q, a.q_weight, a.q_bias, normed)
		project!(k, a.k_weight, a.k_bias, normed)
		project!(v, a.v_weight, a.v_bias, normed)
		for l in 1:lines
			r = (l - 1) * places + 1:l * places
			trocr_heads!(view(heads, :, r), a, view(q, :, r), view(k, :, r), view(v, :, r); buffers.scores)
		end
		project!(projected, a.out_weight, a.out_bias, heads)
		isempty(b.scale1) ? (h .+= projected) : (h .+= b.scale1 .* projected)
		layer_norm!(normed, b.norm2, h)
		project!(hidden, b.fc1_weight, b.fc1_bias, normed)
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
its derivative are computed again in the backward pass.
"""
function vit_forward(encoder, xs::AbstractVector{Array{Float32, 3}}; workspace = nothing)
	lines, places = length(xs), vit_places(encoder)
	n = size(encoder.position, 2) - 1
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
		hidden = kept_array(workspace, (size(b.fc1_weight, 1), columns))
		LinearAlgebra.mul!(hidden, b.fc1_weight, n2)
		hidden .+= b.fc1_bias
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
	out, (patches = patches, blocks = saved, normed = normed, inverse = inverse, lines = lines, scores = scores)
end

"""
The backward pass of [`vit_forward`](@ref) from `dout`, the gradient of its output, in the arrays of `workspace`: the
gradients of the encoder's weights added to `g`, an encoder of its sizes. The gradient of the positions goes to their
table (`g.table`), through the interpolation when they are interpolated.
"""
function vit_backward!(g, encoder, s, dout::AbstractMatrix{Float32}; workspace = nothing)
	lines, places = s.lines, vit_places(encoder)
	registers, n = size(encoder.registers, 2), size(encoder.position, 2) - 1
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
		LinearAlgebra.mul!(gb.fc2_weight, dfed, transpose(activated), 1.0f0, 1.0f0)
		add_row_sums!(gb.fc2_bias, dfed)
		dactivated = LinearAlgebra.mul!(activated, transpose(b.fc2_weight), dfed)
		dhidden = b.swiglu ? vit_swiglu_backward!(passed_array(workspace, 7, size(t.hidden)), dactivated, t.hidden) : (dactivated .*= derivative)
		n2 = renormed!(passed_array(workspace, 3, (width, columns)), b.norm2, t.normed2)
		LinearAlgebra.mul!(gb.fc1_weight, dhidden, transpose(n2), 1.0f0, 1.0f0)
		add_row_sums!(gb.fc1_bias, dhidden)
		dn2 = LinearAlgebra.mul!(passed_array(workspace, 4, (width, columns)), transpose(b.fc1_weight), dhidden)
		trocr_norm_backward!(dh, gb.norm2, b.norm2, t.normed2, t.inverse2, dn2; add = true)
		# the attention, after the first normalisation, its probabilities computed again
		a, ga = b.attention, gb.attention
		dattended = dh
		if !isempty(b.scale1)
			add_row_products!(gb.scale1, dh, t.attended)
			dattended = passed_array(workspace, 6, (width, columns))
			dattended .= b.scale1 .* dh
		end
		LinearAlgebra.mul!(ga.out_weight, dattended, transpose(t.heads), 1.0f0, 1.0f0)
		add_row_sums!(ga.out_bias, dattended)
		dheads = LinearAlgebra.mul!(passed_array(workspace, 2, (width, columns)), transpose(a.out_weight), dattended)
		dq, dk, dv = (passed_array(workspace, j, (width, columns)) for j in 3:5)
		Threads.@threads for l in 1:lines
			r = span(l)
			trocr_attention_backward!(view(dq, :, r), view(dk, :, r), view(dv, :, r), view(dheads, :, r), view(t.q, :, r),
				view(t.k, :, r), view(t.v, :, r), a.heads, false, s.scores[l], dscores[l])
		end
		if b.biases
			add_row_sums!(ga.q_bias, dq)
			add_row_sums!(ga.k_bias, dk)
			add_row_sums!(ga.v_bias, dv)
		end
		n1 = renormed!(passed_array(workspace, 2, (width, columns)), b.norm1, t.normed1)
		LinearAlgebra.mul!(ga.q_weight, dq, transpose(n1), 1.0f0, 1.0f0)
		LinearAlgebra.mul!(ga.k_weight, dk, transpose(n1), 1.0f0, 1.0f0)
		LinearAlgebra.mul!(ga.v_weight, dv, transpose(n1), 1.0f0, 1.0f0)
		dn1 = LinearAlgebra.mul!(n1, transpose(a.q_weight), dq)
		LinearAlgebra.mul!(dn1, transpose(a.k_weight), dk, 1.0f0, 1.0f0)
		LinearAlgebra.mul!(dn1, transpose(a.v_weight), dv, 1.0f0, 1.0f0)
		trocr_norm_backward!(dh, gb.norm1, b.norm1, t.normed1, t.inverse1, dn1; add = true)
	end
	# the cls token, the registers, the positions (into their table, through the interpolation when there is one) and
	# the patches' embedding
	dposition = encoder.taps === nothing ? g.table : fill!(passed_array(workspace, 6, size(encoder.position)), 0.0f0)
	dembedded = passed_array(workspace, 2, (width, n * lines))
	for l in 1:lines
		start = (l - 1) * places
		g.cls .+= view(dh, :, start + 1)
		view(dposition, :, 1) .+= view(dh, :, start + 1)
		registers > 0 && (g.registers .+= view(dh, :, start + 2:start + registers + 1))
		patches = view(dh, :, start + registers + 2:start + places)
		view(dposition, :, 2:n + 1) .+= patches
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
positions, and of each block its normalisations, its queries, keys and values (their biases when it has them), the
output of its attention, its LayerScale and its feed-forward layer (`mlp.weights_in` and `mlp.weights_out` of SwiGLU),
named as ViT's or DINOv2's; and the last normalisation.
"""
function vit_named_parameters!(add!, encoder; prefix::AbstractString = "encoder.")
	linear!(name, weight, bias) = (add!("$(name).weight", weight, true); add!("$(name).bias", bias, false))
	norm!(name, n::LayerNorm) = (add!("$(name).weight", n.weight, false); add!("$(name).bias", n.bias, false))
	dinov2 = encoder.dinov2
	add!("$(prefix)embeddings.patch_embeddings.projection.weight", encoder.patch_weight, true)
	add!("$(prefix)embeddings.patch_embeddings.projection.bias", encoder.patch_bias, false)
	add!("$(prefix)embeddings.cls_token", encoder.cls, false)
	isempty(encoder.registers) || add!("$(prefix)embeddings.register_tokens", encoder.registers, false)
	add!("$(prefix)embeddings.position_embeddings", encoder.table, false)
	for (i, b) in enumerate(encoder.blocks)
		e, a = "$(prefix)encoder.layer.$(i - 1)", b.attention
		norm!(dinov2 ? "$(e).norm1" : "$(e).layernorm_before", b.norm1)
		for (part, weight, bias) in (("query", a.q_weight, a.q_bias), ("key", a.k_weight, a.k_bias), ("value", a.v_weight, a.v_bias))
			add!("$(e).attention.attention.$(part).weight", weight, true)
			b.biases && add!("$(e).attention.attention.$(part).bias", bias, false)
		end
		linear!("$(e).attention.output.dense", a.out_weight, a.out_bias)
		isempty(b.scale1) || add!("$(e).layer_scale1.lambda1", b.scale1, false)
		norm!(dinov2 ? "$(e).norm2" : "$(e).layernorm_after", b.norm2)
		first, second = b.swiglu ? ("mlp.weights_in", "mlp.weights_out") : dinov2 ? ("mlp.fc1", "mlp.fc2") : ("intermediate.dense", "output.dense")
		linear!("$(e).$(first)", b.fc1_weight, b.fc1_bias)
		linear!("$(e).$(second)", b.fc2_weight, b.fc2_bias)
		isempty(b.scale2) || add!("$(e).layer_scale2.lambda1", b.scale2, false)
	end
	norm!("$(prefix)layernorm", encoder.norm)
end
