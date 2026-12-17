# Ported in part from PaddleDetection (github.com/PaddlePaddle/PaddleDetection at 65e6435:
# ppdet/modeling/transformers/mask_rtdetr_transformer.py), Copyright the PaddlePaddle Authors, Apache License 2.0; and
# from Transformers 5.27 (models/pp_doclayout_v4), Copyright The PaddlePaddle Team and The HuggingFace Team, Apache
# License 2.0, with PyTorch's grid_sample as it calls it (BSD 3-Clause): see NOTICE.md.
# Fine-tuning PP-DocLayoutV4's decoder and heads, its backbone and hybrid encoder kept as they are: what the decoder
# reads of each page is computed once (`layout_memory`), and each step runs the encoder's proposals and the six layers
# of the decoder in training, as PaddleDetection runs those of PP-DocLayoutV3: the proposals' kinds and quadrilaterals
# scored as an output of their own; each layer's quadrilaterals refined from the last's, the gradient stopped at the
# quadrilaterals each layer starts from, except in the output of the layer after it, which refines them again; each
# layer's kinds, quadrilaterals and reading order scored, the reading order on its own projections of the queries; the
# global pointers' dropout of 0.1 on their queries and keys; S2R with its gradient stopped at the successor logits, as
# the report gives it (section 2.2.3). The backward pass of each part is written by hand.

"""
The parts of PP-DocLayoutV4 that fine-tuning trains: the encoder's proposals (`enc_output` and `enc_norm`, their kinds
`enc_score` and quadrilaterals `enc_box`), the queries' position embedding (`query_pos`), the decoder's layers, the head
of each that moves the quadrilaterals (`box_heads`), the head of kinds of each (`classes`), the projections of the
queries of each layer for the successor and relative order heads (`successor_proj`, `relative_proj`), the global
pointers of the two (`successor_q`, `successor_k`, `relative_q`, `relative_k`), and the weight of the successor chains
in the relative order (`closure_weight`, one value).
"""
struct DocLayoutDecoder
	enc_output::Affine
	enc_norm::LayerNorm32
	enc_score::Affine
	enc_box::Vector{Affine}
	query_pos::Vector{Affine}
	layers::Vector{DecoderLayer}
	box_heads::Vector{Vector{Affine}}
	classes::Vector{Affine}
	successor_proj::Vector{Affine}
	relative_proj::Vector{Affine}
	successor_q::Affine
	successor_k::Affine
	relative_q::Affine
	relative_k::Affine
	closure_weight::Vector{Float32}
end

"""The dropout of the global pointers in training (`gp_dropout_value`)."""
const POINTER_DROPOUT = 0.1

"""
The parts of `model` (PP-DocLayoutV4) that fine-tuning trains, a [`DocLayoutDecoder`](@ref): those the model computes
with, and the heads of kinds and of the reading order of the decoder's other layers, which only training uses, read
from the model's file, or, after fine-tuning, as it left them (`training_tensors`).
"""
function layout_decoder(model::DocLayoutSegmenter)
	net = model.network
	_, tensors = read_safetensors(read(model.path), model.path)
	merge!(tensors, model.training_tensors)
	_, get_tensor, _, _ = paddle_reader(tensors, model.path)
	d = size(net.enc_output.weight, 1)
	labels = size(net.classes.weight, 1)
	affine(n, in, out) = Affine(permutedims(reshape(get_tensor("$(n).weight", (out, in)), in, out)), copy(get_tensor("$(n).bias", (out,))))
	layers = length(net.layers)
	DocLayoutDecoder(deepcopy(net.enc_output), deepcopy(net.enc_norm), deepcopy(net.enc_score), deepcopy(net.enc_box),
		deepcopy(net.query_pos), deepcopy(net.layers), deepcopy(net.box_heads),
		[[affine("model.decoder.class_embed.$(l)", d, labels) for l in 0:layers - 2]; deepcopy(net.classes)],
		[[affine("model.decoder_roor_order_head.$(l)", d, d) for l in 0:layers - 2]; deepcopy(net.successor_proj)],
		[[affine("model.decoder_order_head.$(l)", d, d) for l in 0:layers - 2]; deepcopy(net.relative_proj)],
		deepcopy(net.successor_q), deepcopy(net.successor_k), deepcopy(net.relative_q), deepcopy(net.relative_k),
		[net.closure_weight])
end

"""
	LayoutMemory

What the decoder of PP-DocLayoutV4 reads of a page, computed once by [`layout_memory`](@ref), as the backbone and the
hybrid encoder are not trained: the projections of the encoder's three maps (`memory`, channels × positions), their
sizes (`shapes`) and starts (`starts`), and the anchors of the proposals (`anchors`) and whether each is valid (`valid`).
"""
struct LayoutMemory
	memory::Matrix{Float32}
	shapes::Vector{NTuple{2, Int}}
	starts::Vector{Int}
	anchors::Matrix{Float32}
	valid::Vector{Bool}
end

"""What the decoder of `model` reads of the page `image` (bands, width, height), a [`LayoutMemory`](@ref)."""
function layout_memory(model::DocLayoutSegmenter, image::AbstractArray{UInt8, 3})
	_, memory, shapes, starts = decoder_memory(model.network, doclayout_input(Array(image)))
	anchors, valid = quad_anchors(shapes)
	LayoutMemory(memory, shapes, starts, anchors, valid)
end

# --- The forward pass in training --------------------------------------------------------------------------------------

"""
[`mlp`](@ref) of `layers` on `x`, the output of each layer but the last in the arrays `slots` of `workspace` in turn
([`passed_array`](@ref)), its ReLU in place: the same operations.
"""
function mlp_in!(workspace, slots::NTuple{2, Int}, layers::Vector{Affine}, x::AbstractMatrix{Float32})
	for (i, layer) in enumerate(layers)
		i == length(layers) && return layer(x)
		y = affine!(passed_array(workspace, slots[mod1(i, 2)], (size(layer.weight, 1), size(x, 2))), layer, x)
		x = (y .= NNlib.relu.(y))
	end
	x
end

"""The layers `layers` on `x`, a ReLU after each but the last (`mlp`), with the input of each layer, for its backward pass."""
function mlp_forward(layers::Vector{Affine}, x::AbstractMatrix{Float32})
	inputs = Matrix{Float32}[]
	for (i, layer) in enumerate(layers)
		push!(inputs, x)
		x = layer(x)
		i < length(layers) && (x = NNlib.relu.(x))
	end
	x, inputs
end

"""
The backward pass of [`mlp_forward`](@ref) from `dy`, its output's gradient: the gradients of the layers' weights added
to `g`, the input's returned. A layer's input after the first is the ReLU of the layer before, positive where it passes.
"""
function mlp_backward!(g::Vector{Affine}, layers::Vector{Affine}, inputs::Vector{Matrix{Float32}}, dy::AbstractMatrix{Float32})
	for i in length(layers):-1:1
		affine_backward_weights!(g[i], dy, inputs[i])
		dy = transpose(layers[i].weight) * dy
		i > 1 && (dy .*= inputs[i] .> 0.0f0)
	end
	dy
end

"""The gradients of the weights and bias of a linear layer from its output's `dy` and its input `x`, added to `g`."""
function affine_backward_weights!(g::Affine, dy::AbstractMatrix{Float32}, x::AbstractMatrix{Float32})
	LinearAlgebra.mul!(g.weight, dy, transpose(x), 1.0f0, 1.0f0)
	g.bias .+= vec(sum(dy; dims = 2))
	g
end

"""A mask of the global pointers' dropout, of `dims`, drawn from `seed` at `site`, or `nothing` without one."""
function pointer_dropout(seed, site::Int, dims::Vararg{Int, N}) where {N}
	seed === nothing && return nothing
	keep = 1.0f0 / Float32(1 - POINTER_DROPOUT)
	reshape([uniform(seed, site, j) < Float32(POINTER_DROPOUT) ? 0.0f0 : keep for j in 1:prod(dims)], dims)
end

"""
A decoder layer on the queries `hidden` with their position embedding `position`, in training, sampling `value` (the
layer's projection of the memory) around the rectangles `rects`: its output and what its backward pass needs.
"""
function decoder_layer_forward(layer::DecoderLayer, hidden::Matrix{Float32}, position::Matrix{Float32}, memory::Matrix{Float32},
		shapes::Vector{NTuple{2, Int}}, starts::Vector{Int}, rects::Matrix{Float32}, heads::Int, points::Int, workspace = nothing)
	channels, queries = size(hidden)
	# self-attention of the queries
	qk = hidden .+ position
	q, k, v = layer.attention.q(qk), layer.attention.k(qk), layer.attention.v(hidden)
	d = channels ÷ heads
	scale = Float32(d^-0.5)
	# the scores of each head kept in `workspace`, its arrays asked for here, before the heads' threads
	probabilities = [kept_array(workspace, (queries, queries)) for _ in 1:heads]
	mixed = similar(q)
	Threads.@threads for h in 1:heads
		rows = (h - 1) * d + 1:h * d
		scores = probabilities[h]
		LinearAlgebra.mul!(scores, transpose(k[rows, :]), q[rows, :])
		scores .*= scale
		NNlib.softmax!(scores; dims = 1)
		mixed[rows, :] = v[rows, :] * scores
	end
	h1, normed1, inverse1 = layer_norm_forward(layer.norm1, hidden .+ layer.attention.o(mixed))
	# deformable attention to the memory
	q2 = h1 .+ position
	offsets = layer.offsets(q2)
	logits = layer.weights(q2)
	# the memory's values, in an array of `workspace` kept for the backward pass
	value = affine!(kept_array(workspace, (size(layer.value.weight, 1), size(memory, 2))), layer.value, memory)
	levels = length(shapes)
	samples = levels * points
	weights = Matrix{Float32}(undef, heads * samples, queries)
	sampled = zeros(Float32, channels, queries)
	Threads.@threads for query in 1:queries
		cx, cy, w, hh = rects[1, query], rects[2, query], rects[3, query], rects[4, query]
		for head in 1:heads
			rows = (head - 1) * d + 1:head * d
			wh = NNlib.softmax(logits[(head - 1) * samples + 1:head * samples, query])
			weights[(head - 1) * samples + 1:head * samples, query] = wh
			acc = zeros(Float32, d)
			for level in 1:levels, point in 1:points
				kk = ((head - 1) * levels + level - 1) * points + point
				lx = cx + offsets[2kk - 1, query] / Float32(points) * w * 0.5f0
				ly = cy + offsets[2kk, query] / Float32(points) * hh * 0.5f0
				width, height = shapes[level]
				sample_bilinear!(acc, value, rows, starts[level], width, height, lx, ly, wh[(level - 1) * points + point])
			end
			sampled[rows, query] = acc
		end
	end
	h2, normed2, inverse2 = layer_norm_forward(layer.norm2, h1 .+ layer.output(sampled))
	# the feed-forward
	pre = layer.fc1(h2)
	activated = NNlib.relu.(pre)
	h3, normed3, inverse3 = layer_norm_forward(layer.norm3, h2 .+ layer.fc2(activated))
	h3, (hidden = hidden, qk = qk, q = q, k = k, v = v, probabilities = probabilities, mixed = mixed, normed1 = normed1,
		inverse1 = inverse1, q2 = q2, offsets = offsets, weights = weights, value = value, sampled = sampled, rects = rects,
		normed2 = normed2, inverse2 = inverse2, h2 = h2, pre = pre, activated = activated, normed3 = normed3, inverse3 = inverse3)
end

"""
The outputs of the decoder of PP-DocLayoutV4 in training on the page of `m` (a [`LayoutMemory`](@ref)), its trained parts
`dec` and the rest of the network `net`, with the dropout of `seed` (none without one): the kinds (`enc_logits`) and
quadrilaterals (`enc_boxes`) of the encoder's proposals chosen as queries, and, for each layer of the decoder, its
kinds (`logits`), quadrilaterals (`boxes`), successor logits (`successor`) and fused relative order logits
(`relative`); and what the backward pass needs.
"""
function layout_decoder_forward(dec::DocLayoutDecoder, net::DocLayoutNetwork, m::LayoutMemory, seed = nothing, workspace = nothing)
	# the encoder's proposals
	# over all the positions of the memory: the masked memory, which the backward pass reads, kept in `workspace`, and what
	# only this pass reads in its four arrays of gradients, which the backward pass has not begun to use
	masked = kept_array(workspace, size(m.memory))
	masked .= m.memory .* transpose(Float32.(m.valid))
	encoded = affine!(passed_array(workspace, 1, (size(dec.enc_output.weight, 1), size(masked, 2))), dec.enc_output, masked)
	proposals, enc_normed, enc_inverse = layer_norm_forward(dec.enc_norm, encoded; out = passed_array(workspace, 2, size(encoded)),
		normed = passed_array(workspace, 3, size(encoded)))
	scores = dec.enc_score(proposals)
	coords = mlp_in!(workspace, (1, 4), dec.enc_box, proposals) .+ m.anchors
	best = vec(maximum(scores; dims = 1))
	chosen = partialsortperm(best, 1:net.queries; rev = true)
	# the chosen columns of the arrays of the workspace copied before the next page uses them
	chosen_normed, chosen_inverse = enc_normed[:, chosen], enc_inverse[:, chosen]
	enc_logits = scores[:, chosen]
	enc_box_out, enc_box_inputs = mlp_forward(dec.enc_box, proposals[:, chosen])
	enc_boxes = NNlib.sigmoid.(coords[:, chosen])
	hidden = proposals[:, chosen]
	reference = enc_boxes
	layers = length(dec.layers)
	logits, boxes = Matrix{Float32}[], Matrix{Float32}[]
	successors, relatives, closures = Matrix{Float32}[], Matrix{Float32}[], Matrix{Float32}[]
	saved = []
	scale = Float32(size(dec.successor_q.weight, 1)^-0.5)
	for i in 1:layers
		position, position_inputs = mlp_forward(dec.query_pos, reference)
		h3, layer_saved = decoder_layer_forward(dec.layers[i], hidden, position, m.memory, m.shapes, m.starts, quad_rects(reference),
			net.heads, net.points, workspace)
		head_out, head_inputs = mlp_forward(dec.box_heads[i], h3)
		inter = NNlib.sigmoid.(head_out .+ inverse_sigmoid.(reference))
		push!(boxes, inter)
		push!(logits, dec.classes[i](h3))
		# the successor and relative order heads, on the layer's own projections
		site = 100i
		hs = dec.successor_proj[i](h3)
		masks = (pointer_dropout(seed, site + 1, size(dec.successor_q.weight, 1), net.queries),
			pointer_dropout(seed, site + 2, size(dec.successor_k.weight, 1), net.queries),
			pointer_dropout(seed, site + 3, size(dec.relative_q.weight, 1), net.queries),
			pointer_dropout(seed, site + 4, size(dec.relative_k.weight, 1), net.queries))
		qs, ks = dropped(dec.successor_q(hs), masks[1]), dropped(dec.successor_k(hs), masks[2])
		successor = (transpose(qs) * ks) .* scale
		successor[LinearAlgebra.diagind(successor)] .-= 1.0f4
		hr = dec.relative_proj[i](h3)
		qr, kr = dropped(dec.relative_q(hr), masks[3]), dropped(dec.relative_k(hr), masks[4])
		raw = (transpose(qr) * kr) .* scale
		closure = s2r_closure(successor, net.s2r_steps, net.s2r_damping)
		push!(successors, successor)
		push!(closures, closure)
		push!(relatives, dec.closure_weight[1] .* (closure .- transpose(closure)) .+ (raw .- transpose(raw)))
		push!(saved, (layer = layer_saved, position_inputs = position_inputs, h3 = h3, head_inputs = head_inputs, reference = reference,
			hs = hs, qs = qs, ks = ks, hr = hr, qr = qr, kr = kr, masks = masks))
		hidden, reference = h3, inter
	end
	outputs = (enc_logits = enc_logits, enc_boxes = enc_boxes, logits = logits, boxes = boxes, successor = successors,
		relative = relatives)
	outputs, (masked = masked, chosen = chosen, enc_normed = chosen_normed, enc_inverse = chosen_inverse,
		proposals = proposals[:, chosen], enc_box_inputs = enc_box_inputs, closures = closures, layers = saved, scale = scale)
end

# --- The backward pass ---------------------------------------------------------------------------------------------------

"""
The derivative of [`inverse_sigmoid`](@ref) at `x`: `1 / x + 1 / (1 - x)` where neither clamp holds, else 0.
"""
inverse_sigmoid_derivative(x::Float32) = 1.0f-5 <= x <= 1.0f0 - 1.0f-5 ? 1.0f0 / x + 1.0f0 / (1.0f0 - x) : 0.0f0

"""
The backward pass of the deformable attention of a decoder layer (`decoder_layer_forward`), from `dsampled`, the
gradient of its sampled values (channels × queries): the gradients of the layer's values (channels × positions), of
its sampling offsets and of the logits of its attention weights. Each head is done on its own thread, as the heads
read and write rows of their own.
"""
function deformable_backward(saved, dsampled::Matrix{Float32}, shapes::Vector{NTuple{2, Int}}, starts::Vector{Int}, heads::Int,
		points::Int; into::Union{Nothing, Matrix{Float32}} = nothing)
	value, offsets, weights, rects = saved.value, saved.offsets, saved.weights, saved.rects
	channels, queries = size(dsampled)
	d = channels ÷ heads
	levels = length(shapes)
	samples = levels * points
	dvalue = into === nothing ? zeros(Float32, size(value)) : fill!(into, 0.0f0)
	doffsets = zeros(Float32, size(offsets))
	dlogits = zeros(Float32, size(weights))
	Threads.@threads for head in 1:heads
		rows = (head - 1) * d + 1:head * d
		dw = zeros(Float32, samples)
		@inbounds for query in 1:queries
			cx, cy, w, hh = rects[1, query], rects[2, query], rects[3, query], rects[4, query]
			fill!(dw, 0.0f0)
			for level in 1:levels, point in 1:points
				kk = ((head - 1) * levels + level - 1) * points + point
				s = (level - 1) * points + point
				a = weights[(head - 1) * samples + s, query]
				lx = cx + offsets[2kk - 1, query] / Float32(points) * w * 0.5f0
				ly = cy + offsets[2kk, query] / Float32(points) * hh * 0.5f0
				width, height = shapes[level]
				gx, gy = 2.0f0 * lx - 1.0f0, 2.0f0 * ly - 1.0f0
				ix = ((gx + 1.0f0) * Float32(width) - 1.0f0) / 2.0f0
				iy = ((gy + 1.0f0) * Float32(height) - 1.0f0) / 2.0f0
				x0, y0 = floor(ix), floor(iy)
				x1, y1 = x0 + 1.0f0, y0 + 1.0f0
				# each corner: its place, its weight and the weight's derivatives along x and y
				corners = ((x0, y0, (x1 - ix) * (y1 - iy), -(y1 - iy), -(x1 - ix)), (x1, y0, (ix - x0) * (y1 - iy), y1 - iy, -(ix - x0)),
					(x0, y1, (x1 - ix) * (iy - y0), -(iy - y0), x1 - ix), (x1, y1, (ix - x0) * (iy - y0), iy - y0, ix - x0))
				dot_value = 0.0f0
				dix = diy = 0.0f0
				for (px, py, cw, cdx, cdy) in corners
					0.0f0 <= px < width && 0.0f0 <= py < height || continue
					column = starts[level] + 1 + Int(px) + width * Int(py)
					dotted = 0.0f0
					for (o, r) in enumerate(rows)
						g = dsampled[r, query]
						dotted = muladd(g, value[r, column], dotted)
						dvalue[r, column] = muladd(a * cw, g, dvalue[r, column])
					end
					dot_value += cw * dotted
					dix += cdx * dotted
					diy += cdy * dotted
				end
				dw[s] = dot_value
				# ix = lx * width - 0.5, lx = cx + offset / points * w / 2
				doffsets[2kk - 1, query] = a * dix * Float32(width) * w * 0.5f0 / Float32(points)
				doffsets[2kk, query] = a * diy * Float32(height) * hh * 0.5f0 / Float32(points)
			end
			# the softmax over the head's samples
			block = (head - 1) * samples + 1:head * samples
			total = 0.0f0
			for s in 1:samples
				total += weights[block[s], query] * dw[s]
			end
			for s in 1:samples
				dlogits[block[s], query] = weights[block[s], query] * (dw[s] - total)
			end
		end
	end
	dvalue, doffsets, dlogits
end

"""
The backward pass of a decoder layer (`decoder_layer_forward`) from `dh3`, its output's gradient: the gradients of its
weights added to `g`, those of its input queries and of their position embedding returned.
"""
function decoder_layer_backward!(g::DecoderLayer, layer::DecoderLayer, s, dh3::Matrix{Float32}, memory::Matrix{Float32},
		shapes::Vector{NTuple{2, Int}}, starts::Vector{Int}, heads::Int, points::Int, workspace = nothing)
	# the feed-forward
	dx3 = layer_norm_backward!(g.norm3, layer.norm3, s.normed3, s.inverse3, dh3)
	affine_backward_weights!(g.fc2, dx3, s.activated)
	dpre = (transpose(layer.fc2.weight) * dx3) .* (s.pre .> 0.0f0)
	affine_backward_weights!(g.fc1, dpre, s.h2)
	dh2 = dx3 .+ transpose(layer.fc1.weight) * dpre
	# the deformable attention
	dx2 = layer_norm_backward!(g.norm2, layer.norm2, s.normed2, s.inverse2, dh2)
	affine_backward_weights!(g.output, dx2, s.sampled)
	dsampled = transpose(layer.output.weight) * dx2
	# the gradient of the memory's values in an array of `workspace`, of no use once its weights' gradient is added
	dvalue, doffsets, dlogits = deformable_backward(s, dsampled, shapes, starts, heads, points; into = passed_array(workspace, 1, size(s.value)))
	affine_backward_weights!(g.value, dvalue, memory)
	affine_backward_weights!(g.offsets, doffsets, s.q2)
	affine_backward_weights!(g.weights, dlogits, s.q2)
	dq2 = transpose(layer.offsets.weight) * doffsets .+ transpose(layer.weights.weight) * dlogits
	dh1 = dx2 .+ dq2
	dposition = copy(dq2)
	# the self-attention
	dx1 = layer_norm_backward!(g.norm1, layer.norm1, s.normed1, s.inverse1, dh1)
	affine_backward_weights!(g.attention.o, dx1, s.mixed)
	dmixed = transpose(layer.attention.o.weight) * dx1
	channels = size(dx1, 1)
	d = channels ÷ heads
	scale = Float32(d^-0.5)
	dq, dk, dv = similar(s.q), similar(s.k), similar(s.v)
	# two arrays of `workspace` for each head, asked for here, before the heads' threads
	queries = size(dx1, 2)
	scratch = [(kept_array(workspace, (queries, queries)), kept_array(workspace, (queries, queries))) for _ in 1:heads]
	Threads.@threads for h in 1:heads
		rows = (h - 1) * d + 1:h * d
		P = s.probabilities[h]
		dO = dmixed[rows, :]
		dv[rows, :] = dO * transpose(P)
		dP, dS = scratch[h]
		LinearAlgebra.mul!(dP, transpose(s.v[rows, :]), dO)
		dS .= P .* dP
		totals = sum(dS; dims = 1)
		dS .= P .* (dP .- totals) .* scale
		# scores (keys, queries) = k' q
		dk[rows, :] = s.q[rows, :] * transpose(dS)
		dq[rows, :] = s.k[rows, :] * dS
	end
	affine_backward_weights!(g.attention.q, dq, s.qk)
	affine_backward_weights!(g.attention.k, dk, s.qk)
	affine_backward_weights!(g.attention.v, dv, s.hidden)
	dqk = transpose(layer.attention.q.weight) * dq .+ transpose(layer.attention.k.weight) * dk
	dhidden = dx1 .+ dqk .+ transpose(layer.attention.v.weight) * dv
	dposition .+= dqk
	dhidden, dposition
end

"""
The backward pass of a global pointer's scores `(q' k) * scale` from `dscores`, the pointer's queries `x` projected by
`proj` (the layer's) then by `pq` and `pk` (the pointer's), with their dropout masks: the gradients of the weights added
to `gproj`, `gq` and `gk`, that of `x` returned.
"""
function pointer_backward!(gproj::Affine, gq::Affine, gk::Affine, proj::Affine, pq::Affine, pk::Affine, x::Matrix{Float32},
		h::Matrix{Float32}, q::Matrix{Float32}, k::Matrix{Float32}, mq, mk, dscores::Matrix{Float32}, scale::Float32)
	dq = dropped((k * transpose(dscores)) .* scale, mq)
	dk = dropped((q * dscores) .* scale, mk)
	affine_backward_weights!(gq, dq, h)
	affine_backward_weights!(gk, dk, h)
	dh = transpose(pq.weight) * dq .+ transpose(pk.weight) * dk
	affine_backward_weights!(gproj, dh, x)
	transpose(proj.weight) * dh
end

"""
The backward pass of [`layout_decoder_forward`](@ref) from `douts`, the gradients of its outputs (as [`layout_loss`](@ref)
gives them): the gradients of the trained parts added to `g`, a [`DocLayoutDecoder`](@ref) of zeros at first.
"""
function layout_decoder_backward!(g::DocLayoutDecoder, dec::DocLayoutDecoder, net::DocLayoutNetwork, m::LayoutMemory, outputs, saved, douts,
		workspace = nothing)
	layers = length(dec.layers)
	scale = saved.scale
	# the gradient of each layer's quadrilaterals before their sigmoid, as the layer's own output, and as the quadrilaterals
	# the next layer's output refines again
	dout = [douts.boxes[i] .* outputs.boxes[i] .* (1.0f0 .- outputs.boxes[i]) for i in 1:layers]
	dh = nothing
	for i in layers:-1:1
		s = saved.layers[i]
		b = outputs.boxes[i]
		dhead = copy(dout[i])
		if i < layers
			dhead .+= dout[i + 1] .* inverse_sigmoid_derivative.(b) .* b .* (1.0f0 .- b)
		end
		dh3 = mlp_backward!(g.box_heads[i], dec.box_heads[i], s.head_inputs, dhead)
		# the kinds
		affine_backward_weights!(g.classes[i], douts.logits[i], s.h3)
		dh3 .+= transpose(dec.classes[i].weight) * douts.logits[i]
		# the relative order: R = a (C - C') + raw - raw', the closure C taken as fixed
		dR = douts.relative[i]
		closure = saved.closures[i]
		g.closure_weight[1] += sum(dR .* (closure .- transpose(closure)))
		draw = dR .- transpose(dR)
		dh3 .+= pointer_backward!(g.relative_proj[i], g.relative_q, g.relative_k, dec.relative_proj[i], dec.relative_q, dec.relative_k,
			s.h3, s.hr, s.qr, s.kr, s.masks[3], s.masks[4], draw, scale)
		# the successor order
		dh3 .+= pointer_backward!(g.successor_proj[i], g.successor_q, g.successor_k, dec.successor_proj[i], dec.successor_q, dec.successor_k,
			s.h3, s.hs, s.qs, s.ks, s.masks[1], s.masks[2], douts.successor[i], scale)
		dh === nothing || (dh3 .+= dh)
		dh, dposition = decoder_layer_backward!(g.layers[i], dec.layers[i], s.layer, dh3, m.memory, m.shapes, m.starts, net.heads, net.points, workspace)
		mlp_backward!(g.query_pos, dec.query_pos, s.position_inputs, dposition)
	end
	# the first layer's queries are the proposals, taken as fixed; the proposals' own kinds and quadrilaterals
	affine_backward_weights!(g.enc_score, douts.enc_logits, saved.proposals)
	dproposals = transpose(dec.enc_score.weight) * douts.enc_logits
	dcoords = douts.enc_boxes .* outputs.enc_boxes .* (1.0f0 .- outputs.enc_boxes)
	dproposals .+= mlp_backward!(g.enc_box, dec.enc_box, saved.enc_box_inputs, dcoords)
	dpre = layer_norm_backward!(g.enc_norm, dec.enc_norm, saved.enc_normed, saved.enc_inverse, dproposals)
	affine_backward_weights!(g.enc_output, dpre, saved.masked[:, saved.chosen])
	g
end

"""
	layout_gradient(dec, model, pages, memories; seed = nothing, order_layers = :last) -> (losses, gradient)

The loss of the decoder and heads `dec` ([`layout_decoder`](@ref)) of `model` on the batch `pages` ([`LayoutPage`](@ref)s,
with what the decoder reads of each, `memories`, [`layout_memory`](@ref)), with the dropout of `seed`, and its gradient,
a [`DocLayoutDecoder`](@ref): each page through the decoder in training, the loss of the batch ([`layout_loss`](@ref),
the reading order scored on the layers `order_layers`), then each page back. The gradient is `gradient`, set to zero
([`zero_gradient!`](@ref)), when one is given, which a caller can keep from batch to batch; the values of the memory
that each layer keeps for the backward pass, and their gradient, are arrays of `workspace` ([`TrainingWorkspace`](@ref)),
new ones without one.
"""
function layout_gradient(dec::DocLayoutDecoder, model::DocLayoutSegmenter, pages::AbstractVector{LayoutPage},
		memories::AbstractVector{LayoutMemory}; seed = nothing, order_layers::Symbol = :last,
		gradient::Union{Nothing, DocLayoutDecoder} = nothing, workspace::Union{Nothing, TrainingWorkspace} = nothing)
	net = model.network
	workspace === nothing || (workspace.next = 1)
	runs = [layout_decoder_forward(dec, net, m, seed === nothing ? nothing : seed + UInt64(b), workspace) for (b, m) in enumerate(memories)]
	losses, douts, _ = layout_loss([r[1] for r in runs], pages; order_layers = order_layers)
	g = gradient === nothing ? Enzyme.make_zero(dec) : zero_gradient!(gradient)
	for (b, (outputs, saved)) in enumerate(runs)
		layout_decoder_backward!(g, dec, net, memories[b], outputs, saved, douts[b], workspace)
	end
	losses, g
end
