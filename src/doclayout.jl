# Ported from Transformers 5.27 (models/pp_doclayout_v4, models/hgnet_v2), Copyright The PaddlePaddle Team and The
# HuggingFace Team, Apache License 2.0, with PyTorch's grid_sample and linspace as it calls them (BSD 3-Clause); and
# from OpenCV 4.10 (modules/imgproc/src/resize.cpp), Apache License 2.0: see NOTICE.md. PaddleX's post-processing is
# in doclayoutpost.jl.
#
# PaddlePaddle's PP-DocLayoutV4 (the layout model of PaddleOCR-VL-1.8), which finds the regions of a page, a kind of
# each (25: text, vertical text, a title, a table, an image, a formula, a header, a page number...), their reading
# order and the page's geometry, as PaddleOCR's layout detection finds them. The page, in red, green and blue, scaled
# to 800 by 800 pixels by OpenCV's bicubic `resize`, goes through an HGNetV2 backbone, whose last three stages see it at
# an eighth, a sixteenth and a thirty-second of its size; RT-DETR's hybrid encoder lets the positions of the coarsest
# scale attend to each other, then passes what each scale finds to the others, from the coarsest down and back up. Each
# position of the three scales proposes a region, a quadrilateral around it, and the 300 most likely become the
# queries of a decoder of six layers, each query attending to the others and sampling the three scales at points
# around its quadrilateral (deformable attention), which each layer moves. The last layer gives each query a score
# for each kind, and two heads read the order: which query comes directly after which (successor), and which comes
# before which, anywhere on the page (relative), the second strengthened by the chains the first makes (S2R). A head
# on the encoder's middle scale gives the page's roll, shear and perspective. PaddleX then keeps the queries whose
# score passes a threshold and orders them: the successor links above zero, rid of cycles, join the regions into
# chains, each read in its order, and the chains are read in the order the relative head votes for.

# --- The page as PP-DocLayoutV4 takes it -------------------------------------------------------------------------------

"""OpenCV's bicubic weights of `interpolateCubic` (A = -0.75) for the fraction `x`, in its order of operations."""
function opencv_cubic(x::Float32)
	A = -0.75f0
	c0 = ((A * (x + 1.0f0) - 5.0f0 * A) * (x + 1.0f0) + 8.0f0 * A) * (x + 1.0f0) - 4.0f0 * A
	c1 = ((A + 2.0f0) * x - (A + 3.0f0)) * x * x + 1.0f0
	c2 = ((A + 2.0f0) * (1.0f0 - x) - (A + 3.0f0)) * (1.0f0 - x) * (1.0f0 - x) + 1.0f0
	(c0, c1, c2, 1.0f0 - c0 - c1 - c2)
end

"""
The coefficients of OpenCV's `resize` of an axis of `n` pixels to `m` by bicubic interpolation (`INTER_CUBIC`), for each
output pixel: the first of the four input pixels it reads (from 0, before they are kept inside the image) and their
weights, in 2048ths, rounded from single precision as `saturate_cast<short>` rounds them. The scale is `1 / (m / n)`
in double precision, as OpenCV computes it from the sizes.
"""
function opencv_cubic_coefficients(n::Int, m::Int)
	scale = 1.0 / (m / n)
	start = Vector{Int}(undef, m)
	weights = Matrix{Int}(undef, 4, m)
	for d in 0:m - 1
		f = Float32((d + 0.5) * scale - 0.5)
		s = floor(Int, f)
		f -= Float32(s)
		start[d + 1] = s - 1
		for (k, c) in enumerate(opencv_cubic(f))
			weights[k, d + 1] = clamp(round(Int, c * 2048.0f0), -32768, 32767)
		end
	end
	start, weights
end

"""
The image `image` (bands, width, height) of bytes scaled to `width` by `height` as OpenCV 4.10 scales an image of bytes
by bicubic interpolation on arm64: along the rows first, in integers, each pixel outside the image the nearest inside;
then along the columns, the four rows nearest (kept inside the image) weighed in single precision, by NEON's fused
multiply-adds, eight values at a time, and rounded to the nearest, ties to even; the values left over at the end of a
row, fewer than eight, in integers, rounded up from a half.
"""
function opencv_resize_cubic(image::AbstractArray{UInt8, 3}, width::Int, height::Int)
	bands, w, h = size(image)
	(w, h) == (width, height) && return Array{UInt8}(image)
	xs, a = opencv_cubic_coefficients(w, width)
	ys, b = opencv_cubic_coefficients(h, height)
	rows = Array{Int32}(undef, bands, width, h)
	@inbounds for y in 1:h, x in 1:width
		s = xs[x]
		for c in 1:bands
			v = 0
			for k in 1:4
				v += Int(image[c, clamp(s + k, 1, w), y]) * a[k, x]
			end
			rows[c, x, y] = v
		end
	end
	out = Array{UInt8}(undef, bands, width, height)
	n = bands * width
	vectorised = n - n % 8
	scale = 1.0f0 / (2048.0f0 * 2048.0f0)
	flat = reshape(rows, n, h)
	@inbounds for y in 1:height
		r = ntuple(k -> clamp(ys[y] + k, 1, h), 4)
		w0, w1, w2, w3 = (Float32(b[k, y]) * scale for k in 1:4)
		for i in 1:vectorised
			v = fma(Float32(flat[i, r[1]]), w0, fma(Float32(flat[i, r[2]]), w1, fma(Float32(flat[i, r[3]]), w2, Float32(flat[i, r[4]]) * w3)))
			out[i + n * (y - 1)] = clamp(round(Int, v), 0, 255)
		end
		for i in vectorised + 1:n
			v = flat[i, r[1]] * b[1, y] + flat[i, r[2]] * b[2, y] + flat[i, r[3]] * b[3, y] + flat[i, r[4]] * b[4, y]
			out[i + n * (y - 1)] = clamp((v + (1 << 21)) >> 22, 0, 255)
		end
	end
	out
end

"""
The page `image` (bands, width, height) as PaddleX prepares it for PP-DocLayoutV4 (`ReadImage` in RGB, `Resize` to
`side` by `side` pixels with OpenCV's bicubic interpolation, `NormalizeImage` without a mean or a deviation): in red,
green and blue, a grey page's band in all three, each value x times 1 / 255 in single precision (3, side, side).
"""
function doclayout_input(image::AbstractArray{UInt8, 3}; side::Int = 800)
	colour = size(image, 1) == 3 ? image : repeat(image[1:1, :, :], 3, 1, 1)
	resized = opencv_resize_cubic(colour, side, side)
	Float32.(resized) .* Float32(1 / 255)
end

# --- The network -----------------------------------------------------------------------------------------------------
# Laid out as PP-OCRv6's detection is (paddledet.jl): the maps channels first (channels, width, height), each batch
# normalisation folded into the convolution before it; the positions of a map, as the encoder and decoder read them,
# columns of a matrix (channels, positions), row by row, as PyTorch flattens them.

"""A linear layer: `weight` (outputs, inputs) and `bias`."""
struct Affine
	weight::Matrix{Float32}
	bias::Vector{Float32}
end

(layer::Affine)(x::AbstractMatrix{Float32}) = layer.weight * x .+ layer.bias
(layer::Affine)(x::AbstractVector{Float32}) = layer.weight * x .+ layer.bias

"""The layers `layers` in turn, a ReLU after each but the last: Transformers' `MLPPredictionHead`."""
function mlp(layers::Vector{Affine}, x::AbstractMatrix{Float32})
	for (i, layer) in enumerate(layers)
		x = layer(x)
		i < length(layers) && (x = NNlib.relu.(x))
	end
	x
end

"""
A layer of a block of HGNetV2: a convolution of `kernel` by `kernel` with its batch normalisation and ReLU (`conv`), or,
in a light block, a convolution of 1 by 1 with its batch normalisation (`pointwise`), then a depthwise convolution
with its batch normalisation and ReLU (`depthwise`).
"""
struct HGLayer
	conv::Union{Dense, Nothing}
	pointwise::Union{Pointwise, Nothing}
	depthwise::Union{Depthwise, Nothing}
end

(layer::HGLayer)(x::Array{Float32, 3}, workspace::PPOCRWorkspace) =
	layer.conv === nothing ? layer.depthwise(layer.pointwise(x)) : run_dense(layer.conv, x, workspace)

"""
A block of HGNetV2 (`HGNetV2BasicLayer`): its layers in turn, the input and each layer's output side by side, then a
convolution of 1 by 1 to half the block's channels (`squeeze`) and one to all of them (`excite`), each with its batch
normalisation and ReLU, added to the input after the first block of a stage (`residual`).
"""
struct HGBlock
	layers::Vector{HGLayer}
	squeeze::Pointwise
	excite::Pointwise
	residual::Bool
end

function (block::HGBlock)(x::Array{Float32, 3}, workspace::PPOCRWorkspace)
	outputs = Array{Float32, 3}[x]
	h = x
	for layer in block.layers
		h = layer(h, workspace)
		push!(outputs, h)
	end
	y = block.excite(block.squeeze(cat(outputs...; dims = 1)))
	block.residual ? (y .+= x) : y
end

"""A stage of HGNetV2: a depthwise convolution of stride 2 with its batch normalisation (`downsample`, or none), then its blocks."""
struct HGStage
	downsample::Union{Depthwise, Nothing}
	blocks::Vector{HGBlock}
end

function (stage::HGStage)(x::Array{Float32, 3}, workspace::PPOCRWorkspace)
	stage.downsample === nothing || (x = stage.downsample(x))
	for block in stage.blocks
		x = block(x, workspace)
	end
	x
end

"""
RT-DETR's `CSPRepLayer`: two convolutions of 1 by 1 with their batch normalisations and SiLU, the first followed by
three RepVGG blocks (`bottlenecks`, each a convolution of 3 by 3 and one of 1 by 1, with their batch normalisations,
added and through SiLU, here one convolution of 3 by 3, the other added at its centre), the two added.
"""
struct CSPRep
	conv1::Pointwise
	conv2::Pointwise
	bottlenecks::Vector{Dense}
end

function (layer::CSPRep)(x::Array{Float32, 3}, workspace::PPOCRWorkspace)
	h = layer.conv1(x)
	for b in layer.bottlenecks
		h = run_dense(b, h, workspace)
	end
	h .+ layer.conv2(x)
end

"""The weights of a multi-head attention: the queries (`q`), keys (`k`), values (`v`) and output (`o`)."""
struct Attention
	q::Affine
	k::Affine
	v::Affine
	o::Affine
end

"""
Multi-head attention of `heads` heads over the columns of `x` (channels, positions), the position embedding `position`
(or `nothing`) added to the queries and keys but not the values, each head's scores scaled by the inverse square root
of its channels and turned into weights by a softmax over the keys.
"""
function (attention::Attention)(x::AbstractMatrix{Float32}, position, heads::Int)
	qk = position === nothing ? x : x .+ position
	q, k, v = attention.q(qk), attention.k(qk), attention.v(x)
	d = size(q, 1) ÷ heads
	scale = Float32(d^-0.5)
	out = similar(q)
	Threads.@threads for h in 1:heads
		rows = (h - 1) * d + 1:h * d
		scores = (transpose(k[rows, :]) * q[rows, :]) .* scale
		NNlib.softmax!(scores; dims = 1)
		out[rows, :] = v[rows, :] * scores
	end
	attention.o(out)
end

"""An encoder layer of the hybrid encoder (AIFI): self-attention, then a feed-forward of GELU, each added and normalised."""
struct EncoderLayer
	attention::Attention
	norm1::LayerNorm
	fc1::Affine
	fc2::Affine
	norm2::LayerNorm
end

function (layer::EncoderLayer)(x::Matrix{Float32}, position::Matrix{Float32}, heads::Int)
	x = layer.norm1(x .+ layer.attention(x, position, heads))
	h = bias_activate!(layer.fc1.weight * x, layer.fc1.bias, :gelu)
	layer.norm2(x .+ layer.fc2(h))
end

"""
A decoder layer: self-attention of the queries, deformable attention of each to the three scales of the encoder's
output (`offsets` gives where it samples, `weights` how much each sample counts, `value` and `output` project the
values and the result), then a feed-forward of ReLU, each added and normalised.
"""
struct DecoderLayer
	attention::Attention
	norm1::LayerNorm
	offsets::Affine
	weights::Affine
	value::Affine
	output::Affine
	norm2::LayerNorm
	fc1::Affine
	fc2::Affine
	norm3::LayerNorm
end

"""
The network of PP-DocLayoutV4: HGNetV2's stem (`stem`, `stem4`) and stages (`stages`); the hybrid encoder's projections
of the last three stages (`encoder_input`), its encoder layer on the coarsest (`aifi`), its top-down (`lateral`, `fpn`)
and bottom-up (`downsample`, `pan`) paths; the decoder's projections of the three scales (`decoder_input`), the
encoder's proposals (`enc_output`, `enc_norm`, `enc_score`, `enc_box`), the queries' position embedding (`query_pos`),
the decoder's layers, the head of each that moves the quadrilaterals (`box_heads`) and the last layer's head of kinds
(`classes`); the heads of the reading order (`successor_proj`, `successor_q`, `successor_k`, `relative_proj`,
`relative_q`, `relative_k`), the weight of the successor chains in the relative order (`closure_weight`); the head of the
page's geometry (`deform`, its convolutions' weights, biases and dilations, and `bin_centers`); the heads of attention
of the encoder and of the decoder, the points each head of the decoder samples on each scale, the queries, the steps
and damping of S2R and the scale the head of geometry reads (from 1, the finest).
"""
struct DocLayoutNetwork
	stem::NTuple{4, Dense}
	stem4::Pointwise
	stages::Vector{HGStage}
	encoder_input::Vector{Pointwise}
	aifi::Vector{EncoderLayer}
	lateral::Vector{Pointwise}
	fpn::Vector{CSPRep}
	downsample::Vector{Dense}
	pan::Vector{CSPRep}
	decoder_input::Vector{Pointwise}
	enc_output::Affine
	enc_norm::LayerNorm
	enc_score::Affine
	enc_box::Vector{Affine}
	query_pos::Vector{Affine}
	layers::Vector{DecoderLayer}
	box_heads::Vector{Vector{Affine}}
	classes::Affine
	successor_proj::Affine
	successor_q::Affine
	successor_k::Affine
	relative_proj::Affine
	relative_q::Affine
	relative_k::Affine
	closure_weight::Float32
	deform::Vector{NamedTuple{(:weight, :bias, :dilation), Tuple{Array{Float32, 4}, Vector{Float32}, Int}}}
	bin_centers::Vector{Float32}
	encoder_heads::Int
	heads::Int
	points::Int
	queries::Int
	s2r_steps::Int
	s2r_damping::Float32
	deform_level::Int
end

"""
The three maps of HGNetV2's last three stages on the prepared page `x` (3, width, height): the stem, whose two branches
side by side, a max pooling and two convolutions of 2 by 2 padded at the right and the bottom, quarter the page; then
the four stages, each but the first halving the size.
"""
function backbone_features(net::DocLayoutNetwork, x::Array{Float32, 3}, workspace::PPOCRWorkspace)
	stem1, stem2a, stem2b, stem3 = net.stem
	a = run_dense(stem1, x, workspace)
	c = run_dense(stem2b, run_dense(stem2a, a, workspace), workspace)
	# a max pooling of 2 by 2 and stride 1 of the map padded with zeros at the right and the bottom, as the map is never
	# negative after ReLU, the edge repeated
	joined = same_maxpool!(Array{Float32}(undef, size(a, 1) + size(c, 1), size(a, 2), size(a, 3)), a)
	joined[size(a, 1) + 1:end, :, :] = c
	y = net.stem4(run_dense(stem3, joined, workspace))
	features = Array{Float32, 3}[]
	for stage in net.stages
		y = stage(y, workspace)
		push!(features, y)
	end
	features[2:end]
end

"""
The 2D sine position embedding of a map of `width` by `height` (channels, positions): for the position in row `h` and
column `w`, the sines and cosines of `h` and of `w` times frequencies falling by powers of `temperature`, each a
quarter of the channels, computed in double precision.
"""
function sine_position_embedding(width::Int, height::Int, channels::Int; temperature::Float64 = 10000.0)
	quarter = channels ÷ 4
	omega = [1.0 / temperature^(i / quarter) for i in 0:quarter - 1]
	out = Matrix{Float32}(undef, channels, width * height)
	for h in 0:height - 1, w in 0:width - 1
		p = w + width * h + 1
		for i in 1:quarter
			out[i, p] = Float32(sin(h * omega[i]))
			out[quarter + i, p] = Float32(cos(h * omega[i]))
			out[2quarter + i, p] = Float32(sin(w * omega[i]))
			out[3quarter + i, p] = Float32(cos(w * omega[i]))
		end
	end
	out
end

"""
The hybrid encoder on the backbone's maps `features`: each projected to the encoder's channels; the coarsest through
the encoder layer, its positions attending to each other; then from the coarsest down, each map, through a
convolution of 1 by 1, doubled in size by repeating its pixels and joined to the next (`CSPRep`), and back up, each
through a convolution of stride 2 and joined to the next. The three maps, the finest first.
"""
function hybrid_encoder(net::DocLayoutNetwork, features::Vector{Array{Float32, 3}}, workspace::PPOCRWorkspace)
	maps = [net.encoder_input[i](features[i]) for i in eachindex(features)]
	coarsest = maps[end]
	channels, width, height = size(coarsest)
	x = reshape(copy(coarsest), channels, width * height)
	position = sine_position_embedding(width, height, channels)
	for layer in net.aifi
		x = layer(x, position, net.encoder_heads)
	end
	maps[end] = reshape(x, channels, width, height)
	n = length(maps)
	# the top-down path: each map's lateral convolution replaces it on the path, before it is doubled and joined
	top = maps[n]
	laterals = Vector{Array{Float32, 3}}(undef, n)
	for i in 1:n - 1
		top = net.lateral[i](top)
		laterals[n - i + 1] = top
		top = net.fpn[i](cat(upsample(top, 2), maps[n - i]; dims = 1), workspace)
	end
	laterals[1] = top
	outputs = [laterals[1]]
	for i in 1:n - 1
		down = run_dense(net.downsample[i], outputs[end], workspace)
		push!(outputs, net.pan[i](cat(down, laterals[i + 1]; dims = 1), workspace))
	end
	outputs
end

"""
The anchors of the encoder's proposals (10, positions) on maps of `shapes` ((width, height) of each, the finest first),
in inverse-sigmoid space: for each position, its centre and the corners of a square of 0.05 of the page, doubled at
each coarser scale, as offsets from 0.5; and whether each is valid, all its values strictly between 0.01 and 0.99. An
invalid anchor is the largest single-precision number.
"""
function quad_anchors(shapes::Vector{NTuple{2, Int}}; grid_size::Float64 = 0.05)
	total = sum(w * h for (w, h) in shapes)
	anchors = Matrix{Float32}(undef, 10, total)
	valid = Vector{Bool}(undef, total)
	p = 0
	for (level, (width, height)) in enumerate(shapes)
		half = grid_size * 2.0^(level - 1) / 2.0
		corners = Float32.((0.5 - half, 0.5 - half, 0.5 + half, 0.5 - half, 0.5 + half, 0.5 + half, 0.5 - half, 0.5 + half))
		for h in 0:height - 1, w in 0:width - 1
			p += 1
			a = (Float32(w) + 0.5f0) / Float32(width), (Float32(h) + 0.5f0) / Float32(height), corners...
			valid[p] = all(v -> 0.01f0 < v < 0.99f0, a)
			for k in 1:10
				anchors[k, p] = valid[p] ? log(a[k] / (1.0f0 - a[k])) : floatmax(Float32)
			end
		end
	end
	anchors, valid
end

"""`log(x / (1 - x))` of each value of `x`, kept within [0, 1] and each side at least 1e-5, as Transformers' `inverse_sigmoid`."""
inverse_sigmoid(x::Float32) = (x = clamp(x, 0.0f0, 1.0f0); log(max(x, 1.0f-5) / max(1.0f0 - x, 1.0f-5)))

"""
The value at (`x`, `y`) of the map `values` (channels, positions) of `width` by `height` after column `start`, sampled
by bilinear interpolation, as PyTorch's `grid_sample` does with `align_corners = false` and zeros outside the map,
from the location (`lx`, `ly`) in [0, 1], added times `weight` into `out` (channels) at `rows`.
"""
@inline function sample_bilinear!(out::AbstractVector{Float32}, values::AbstractMatrix{Float32}, rows::UnitRange{Int},
		start::Int, width::Int, height::Int, lx::Float32, ly::Float32, weight::Float32)
	gx, gy = 2.0f0 * lx - 1.0f0, 2.0f0 * ly - 1.0f0
	ix = ((gx + 1.0f0) * Float32(width) - 1.0f0) / 2.0f0
	iy = ((gy + 1.0f0) * Float32(height) - 1.0f0) / 2.0f0
	x0, y0 = floor(ix), floor(iy)
	x1, y1 = x0 + 1.0f0, y0 + 1.0f0
	corners = ((x0, y0, (x1 - ix) * (y1 - iy)), (x1, y0, (ix - x0) * (y1 - iy)), (x0, y1, (x1 - ix) * (iy - y0)),
		(x1, y1, (ix - x0) * (iy - y0)))
	@inbounds for (cx, cy, w) in corners
		0.0f0 <= cx < width && 0.0f0 <= cy < height || continue
		column = start + 1 + Int(cx) + width * Int(cy)
		f = w * weight
		for (o, r) in enumerate(rows)
			out[o] = muladd(values[r, column], f, out[o])
		end
	end
	out
end

"""
Multi-scale deformable attention: each query of `hidden` (channels, queries), with its position embedding `position`,
samples the projected values of the three scales (`value`, (channels, positions), the scales of `shapes` from
`starts`) at points around the rectangle `rects` (cx, cy, width, height) of its quadrilateral, each head and each
scale at `layer.points` points, weighed by a softmax over its samples.
"""
function deformable_attention(layer::DecoderLayer, hidden::Matrix{Float32}, position::Matrix{Float32}, value::Matrix{Float32},
		shapes::Vector{NTuple{2, Int}}, starts::Vector{Int}, rects::Matrix{Float32}, heads::Int, points::Int)
	q = hidden .+ position
	offsets = layer.offsets(q)
	logits = layer.weights(q)
	levels = length(shapes)
	d = size(value, 1) ÷ heads
	out = zeros(Float32, size(value, 1), size(hidden, 2))
	Threads.@threads for query in axes(hidden, 2)
		cx, cy, w, h = rects[1, query], rects[2, query], rects[3, query], rects[4, query]
		for head in 1:heads
			samples = levels * points
			weights = NNlib.softmax(logits[(head - 1) * samples + 1:head * samples, query])
			rows = (head - 1) * d + 1:head * d
			acc = zeros(Float32, d)
			for level in 1:levels, point in 1:points
				k = ((head - 1) * levels + level - 1) * points + point
				lx = cx + offsets[2k - 1, query] / Float32(points) * w * 0.5f0
				ly = cy + offsets[2k, query] / Float32(points) * h * 0.5f0
				width, height = shapes[level]
				sample_bilinear!(acc, value, rows, starts[level], width, height, lx, ly, weights[(level - 1) * points + point])
			end
			out[rows, query] = acc
		end
	end
	layer.output(out)
end

"""
The rectangle around the quadrilateral of each column of `quads` (10, queries), as the decoder samples around it: its
predicted centre, and the widths of its corners' offsets along x and y.
"""
function quad_rects(quads::Matrix{Float32})
	rects = Matrix{Float32}(undef, 4, size(quads, 2))
	for q in axes(quads, 2)
		xs = (quads[3, q], quads[5, q], quads[7, q], quads[9, q]) .- 0.5f0
		ys = (quads[4, q], quads[6, q], quads[8, q], quads[10, q]) .- 0.5f0
		rects[:, q] .= (quads[1, q], quads[2, q], maximum(xs) - minimum(xs), maximum(ys) - minimum(ys))
	end
	rects
end

"""
What the decoder of PP-DocLayoutV4 reads of the prepared page `x` (3, side, side): the three maps of the hybrid
encoder (`encoded`, the finest first); their projections to the decoder's channels, side by side (`memory`, channels ×
positions, each map row by row); the size of each map (`shapes`, (width, height)) and where each starts among the
positions (`starts`, from 0).
"""
function decoder_memory(net::DocLayoutNetwork, x::Array{Float32, 3})
	workspace = PPOCRWorkspace()
	encoded = hybrid_encoder(net, backbone_features(net, x, workspace), workspace)
	sources = [net.decoder_input[i](encoded[i]) for i in eachindex(encoded)]
	shapes = [(size(s, 2), size(s, 3)) for s in sources]
	starts = cumsum([0; [w * h for (w, h) in shapes[1:end - 1]]])
	memory = reduce(hcat, [reshape(s, size(s, 1), :) for s in sources])
	encoded, memory, shapes, starts
end

"""
The raw outputs of PP-DocLayoutV4 on the prepared page `x` (3, side, side): for each of its queries, the score of each
kind (`logits`, kinds × queries, before the sigmoid) and its quadrilateral (`boxes`, 10 × queries: its centre, then
the offsets of its four corners from it, plus 0.5, as fractions of the page); the order logits (`successor`, whether
query j comes directly after i, and `relative`, whether i comes before j, queries × queries); the page's geometry
(`geometry`: roll, its confidence, shear, kx and ky); and the queries' indices in the encoder's proposals
(`proposals`).
"""
function doclayout_outputs(net::DocLayoutNetwork, x::Array{Float32, 3})
	encoded, memory, shapes, starts = decoder_memory(net, x)
	anchors, valid = quad_anchors(shapes)
	proposals = net.enc_norm(net.enc_output(memory .* transpose(Float32.(valid))))
	scores = net.enc_score(proposals)
	coords = mlp(net.enc_box, proposals) .+ anchors
	best = vec(maximum(scores; dims = 1))
	chosen = partialsortperm(best, 1:net.queries; rev = true)
	hidden = proposals[:, chosen]
	quads = NNlib.sigmoid.(coords[:, chosen])
	value = net.layers[1].value(memory)
	for (i, layer) in enumerate(net.layers)
		i > 1 && (value = layer.value(memory))
		position = mlp(net.query_pos, quads)
		hidden = layer.norm1(hidden .+ layer.attention(hidden, position, net.heads))
		hidden = layer.norm2(hidden .+ deformable_attention(layer, hidden, position, value, shapes, starts, quad_rects(quads), net.heads, net.points))
		h = NNlib.relu.(layer.fc1(hidden))
		hidden = layer.norm3(hidden .+ layer.fc2(h))
		quads = NNlib.sigmoid.(mlp(net.box_heads[i], hidden) .+ inverse_sigmoid.(quads))
	end
	logits = net.classes(hidden)
	successor = order_pointer(net.successor_q, net.successor_k, net.successor_proj(hidden))
	successor[LinearAlgebra.diagind(successor)] .-= 1.0f4
	relative = order_pointer(net.relative_q, net.relative_k, net.relative_proj(hidden))
	relative = s2r_fusion(relative .- transpose(relative), successor, net.closure_weight, net.s2r_steps, net.s2r_damping)
	(logits = logits, boxes = quads, successor = successor, relative = relative,
		geometry = page_geometry(net, encoded[net.deform_level]), proposals = chosen)
end

"""The pairwise scores of the queries `x` (channels, queries) of a global pointer: the products of their queries and keys, scaled."""
function order_pointer(q::Affine, k::Affine, x::Matrix{Float32})
	queries, keys = q(x), k(x)
	(transpose(queries) * keys) .* Float32(size(queries, 1)^-0.5)
end

"""
S2R: the relative order logits `relative` strengthened by the chains of the successor logits `successor`: the soft
adjacency of the successor links (their sigmoids, the diagonal zero, each row divided by its sum when above 1), its
powers summed `steps` deep, each damped by `damping`, made antisymmetric and weighed by `closure_weight`.
"""
function s2r_fusion(relative::Matrix{Float32}, successor::Matrix{Float32}, closure_weight::Float32, steps::Int, damping::Float32)
	closure = s2r_closure(successor, steps, damping)
	closure_weight .* (closure .- transpose(closure)) .+ relative
end

"""
The soft closure of the successor logits `successor` that S2R adds to the relative order: the soft adjacency of the
successor links (their sigmoids, the diagonal zero, each row divided by its sum when above 1) and its powers, `steps`
deep, each damped by `damping`, summed.
"""
function s2r_closure(successor::Matrix{Float32}, steps::Int, damping::Float32)
	adjacency = NNlib.sigmoid.(successor)
	adjacency[LinearAlgebra.diagind(adjacency)] .= 0.0f0
	adjacency ./= max.(sum(adjacency; dims = 2), 1.0f0)
	closure, power = copy(adjacency), adjacency
	for _ in 1:steps - 1
		power = damping .* (adjacency * power)
		closure .+= power
	end
	closure
end

"""
`n` values from -`a` to `a` evenly spaced in single precision, as PyTorch's `linspace` computes them: the first half
from the start, the second from the end.
"""
function torch_linspace(a::Float32, b::Float32, n::Int)
	step = (b - a) / Float32(n - 1)
	[i < n ÷ 2 ? a + step * Float32(i) : b - step * Float32(n - 1 - i) for i in 0:n - 1]
end

"""
The page's geometry from the encoder's map `features` (channels, width, height): the map with the coordinates of its
positions, from -1 to 1, through four convolutions (the middle two dilated), pooled by a softmax over the positions of
the first output; the most likely quarter turn and the roll within it, the shear, and the expected perspective along
x and y over their bins: (roll in degrees in [-180, 180), the quarter's probability, shear in degrees, kx, ky).
"""
function page_geometry(net::DocLayoutNetwork, features::Array{Float32, 3})
	channels, width, height = size(features)
	xs, ys = torch_linspace(-1.0f0, 1.0f0, width), torch_linspace(-1.0f0, 1.0f0, height)
	x = Array{Float32}(undef, width, height, channels + 2, 1)
	x[:, :, 1:channels, 1] = permutedims(features, (2, 3, 1))
	x[:, :, channels + 1, 1] .= xs
	x[:, :, channels + 2, 1] .= transpose(ys)
	for (i, conv) in enumerate(net.deform)
		pad = conv.dilation * (size(conv.weight, 1) - 1) ÷ 2
		x = NNlib.conv(x, conv.weight; pad = pad, dilation = conv.dilation, flipped = true) .+ reshape(conv.bias, 1, 1, :, 1)
		i < length(net.deform) && (x .= NNlib.relu.(x))
	end
	out = reshape(x, width * height, size(x, 3))
	attention = NNlib.softmax(out[:, 1])
	pooled = vec(sum(attention .* out[:, 2:end]; dims = 1))
	bins = length(net.bin_centers)
	probabilities = NNlib.softmax(pooled[1:4])
	quadrant = argmax(probabilities) - 1
	roll = 90.0f0 * Float32(quadrant) + 45.0f0 * pooled[5]
	roll = mod(roll + 180.0f0, 360.0f0) - 180.0f0
	kx = sum(NNlib.softmax(pooled[7:6 + bins]) .* net.bin_centers)
	ky = sum(NNlib.softmax(pooled[7 + bins:6 + 2bins]) .* net.bin_centers)
	(roll = roll, confidence = maximum(probabilities), shear = 45.0f0 * pooled[6], kx = kx, ky = ky)
end

# --- Reading the model -----------------------------------------------------------------------------------------------

"""
The network of PP-DocLayoutV4 from the tensors `tensors` of `source`, as PaddlePaddle names them in its safetensors
repository, and its configuration `config` (`config.json`); and the list of the tensors read.
"""
function doclayout_network(tensors::AbstractDict{String, Tensor}, config::AbstractDict, source::AbstractString)
	# the architecture Seshat computes: AIFI on the coarsest scale, after its normalisations, three scales, quadrilaterals,
	# both order heads with S2R and the geometry head
	expected = ("model_type" => "pp_doclayout_v4", "normalize_before" => false, "encode_proj_layers" => [2],
		"num_feature_levels" => 3, "num_coords" => 10, "encoder_activation_function" => "gelu",
		"decoder_activation_function" => "relu", "hidden_expansion" => 1.0, "use_s2r" => true, "s2r_learnable_b" => false,
		"s2r_b_init" => 1.0, "deform_pred" => true)
	for (key, value) in expected
		get(config, key, nothing) == value ||
			error("$(source) has $(key) = $(repr(get(config, key, nothing))); Seshat computes PP-DocLayoutV4 with $(repr(value)).")
	end
	listed, get_tensor, norm, conv = paddle_reader(tensors, source)
	affine(n, in, out) = Affine(permutedims(reshape(get_tensor("$(n).weight", (out, in)), in, out)), copy(get_tensor("$(n).bias", (out,))))
	layernorm(n, c) = LayerNorm(copy(get_tensor("$(n).weight", (c,))), copy(get_tensor("$(n).bias", (c,))), Float32(config["layer_norm_eps"]))
	# a convolution of RT-DETR's encoder (`ConvNormLayer`), its weight `conv` and its batch normalisation `norm`
	function rtconv(n, in, out, k; stride = 1, activation = :none)
		weight = reshape(get_tensor("$(n).conv.weight", (out, in, k, k)), k, k, in, out)
		p = (k - 1) ÷ 2
		ConvNorm(weight, (stride, stride), (p, p, p, p), 1, norm("$(n).norm", out), activation)
	end
	# a convolution of 1 by 1 without bias and its batch normalisation, numbered 0 and 1 in a `Sequential`
	function projection(n, in, out)
		weight = reshape(get_tensor("$(n).0.weight", (out, in, 1, 1)), 1, 1, in, out)
		Pointwise(ConvNorm(weight, (1, 1), (0, 0, 0, 0), 1, norm("$(n).1", out), :none))
	end
	backbone = config["backbone_config"]
	stem_in, stem_mid, stem_out = Int.(backbone["stem_channels"])
	b = "model.backbone.model"
	stem1 = conv("$(b).embedder.stem1", stem_in, stem_mid, 3; stride = (2, 2), activation = :relu)
	stem2a = conv("$(b).embedder.stem2a", stem_mid, stem_mid ÷ 2, 2; pad = (0, 1, 0, 1), activation = :relu)
	stem2b = conv("$(b).embedder.stem2b", stem_mid ÷ 2, stem_mid, 2; pad = (0, 1, 0, 1), activation = :relu)
	stem3 = conv("$(b).embedder.stem3", 2stem_mid, stem_mid, 3; stride = (2, 2), activation = :relu)
	stem4 = conv("$(b).embedder.stem4", stem_mid, stem_out, 1; activation = :relu)
	stages = map(eachindex(backbone["stage_in_channels"])) do s
		in, mid, out = (Int(backbone[k][s]) for k in ("stage_in_channels", "stage_mid_channels", "stage_out_channels"))
		kernel, light, layers = Int(backbone["stage_kernel_size"][s]), Bool(backbone["stage_light_block"][s]), Int(backbone["stage_numb_of_layers"][s])
		n = "$(b).encoder.stages.$(s - 1)"
		stride = Int(backbone["stage_downsample_strides"][s])
		downsample = Bool(backbone["stage_downsample"][s]) ?
			Depthwise(conv("$(n).downsample", in, in, 3; stride = (stride, stride), groups = in)) : nothing
		blocks = map(1:Int(backbone["stage_num_blocks"][s])) do k
			first_in = k == 1 ? in : out
			m = "$(n).blocks.$(k - 1)"
			hl = map(1:layers) do l
				c_in = l == 1 ? first_in : mid
				ln = "$(m).layers.$(l - 1)"
				light ? HGLayer(nothing, Pointwise(conv("$(ln).conv1", c_in, mid, 1)),
						Depthwise(conv("$(ln).conv2", mid, mid, kernel; groups = mid, activation = :relu))) :
					HGLayer(Dense(conv(ln, c_in, mid, kernel; activation = :relu)), nothing, nothing)
			end
			total = first_in + layers * mid
			HGBlock(hl, Pointwise(conv("$(m).aggregation.0", total, out ÷ 2, 1; activation = :relu)),
				Pointwise(conv("$(m).aggregation.1", out ÷ 2, out, 1; activation = :relu)), k > 1)
		end
		HGStage(downsample, blocks)
	end
	channels = Int(config["encoder_hidden_dim"])
	d = Int(config["hidden_size"])
	# the maps of the last three stages (numbered from 1, after the stem, 0), which `backbone_features` gives
	Int.(backbone["out_indices"]) == [2, 3, 4] && length(backbone["stage_out_channels"]) == 4 ||
		error("$(source) takes the maps of the stages $(backbone["out_indices"]) of HGNetV2; Seshat reads models of the last three of four.")
	stage_out = Int.(backbone["stage_out_channels"])[2:4]
	encoder_input = [projection("model.encoder_input_proj.$(i - 1)", stage_out[i], channels) for i in eachindex(stage_out)]
	attention(n, c) = Attention(affine("$(n).q_proj", c, c), affine("$(n).k_proj", c, c), affine("$(n).v_proj", c, c), affine("$(n).out_proj", c, c))
	aifi = map(0:Int(config["encoder_layers"]) - 1) do l
		n = "model.encoder.encoder.0.layers.$(l)"
		ffn = Int(config["encoder_ffn_dim"])
		EncoderLayer(attention("$(n).self_attn", channels), layernorm("$(n).self_attn_layer_norm", channels),
			affine("$(n).fc1", channels, ffn), affine("$(n).fc2", ffn, channels), layernorm("$(n).final_layer_norm", channels))
	end
	act = Symbol(config["activation_function"])
	function csprep(n)
		bottlenecks = map(0:2) do k
			m = "$(n).bottlenecks.$(k)"
			c3 = Dense(rtconv("$(m).conv1", channels, channels, 3))
			c1 = Pointwise(rtconv("$(m).conv2", channels, channels, 1))
			weight = copy(c3.weight)
			centre = channels * 4
			weight[:, centre + 1:centre + channels] .+= c1.weight
			Dense(weight, c3.bias .+ c1.bias, (3, 3), (1, 1), (1, 1, 1, 1), act)
		end
		CSPRep(Pointwise(rtconv("$(n).conv1", 2channels, channels, 1; activation = act)),
			Pointwise(rtconv("$(n).conv2", 2channels, channels, 1; activation = act)), bottlenecks)
	end
	stages_fpn = length(stage_out) - 1
	lateral = [Pointwise(rtconv("model.encoder.lateral_convs.$(i - 1)", channels, channels, 1; activation = act)) for i in 1:stages_fpn]
	fpn = [csprep("model.encoder.fpn_blocks.$(i - 1)") for i in 1:stages_fpn]
	downsample = [Dense(rtconv("model.encoder.downsample_convs.$(i - 1)", channels, channels, 3; stride = 2, activation = act)) for i in 1:stages_fpn]
	pan = [csprep("model.encoder.pan_blocks.$(i - 1)") for i in 1:stages_fpn]
	decoder_input = [projection("model.decoder_input_proj.$(i - 1)", Int(c), d) for (i, c) in enumerate(config["decoder_in_channels"])]
	coords, labels = Int(config["num_coords"]), length(config["id2label"])
	enc_box = [affine("model.enc_bbox_head.layers.$(k)", d, k == 2 ? coords : d) for k in 0:2]
	query_pos = [affine("model.decoder.query_pos_head.layers.0", coords, 2d), affine("model.decoder.query_pos_head.layers.1", 2d, d)]
	heads, points, levels = Int(config["decoder_attention_heads"]), Int(config["decoder_n_points"]), Int(config["num_feature_levels"])
	ffn = Int(config["decoder_ffn_dim"])
	nlayers = Int(config["decoder_layers"])
	layers = map(0:nlayers - 1) do l
		n = "model.decoder.layers.$(l)"
		DecoderLayer(attention("$(n).self_attn", d), layernorm("$(n).self_attn_layer_norm", d),
			affine("$(n).encoder_attn.sampling_offsets", d, heads * levels * points * 2),
			affine("$(n).encoder_attn.attention_weights", d, heads * levels * points),
			affine("$(n).encoder_attn.value_proj", d, d), affine("$(n).encoder_attn.output_proj", d, d),
			layernorm("$(n).encoder_attn_layer_norm", d), affine("$(n).fc1", d, ffn), affine("$(n).fc2", ffn, d),
			layernorm("$(n).final_layer_norm", d))
	end
	box_heads = [[affine("model.decoder.bbox_embed.$(l).layers.$(k)", d, k == 2 ? coords : d) for k in 0:2] for l in 0:nlayers - 1]
	# the heads of kinds and order of the last layer, which alone PP-DocLayoutV4 scores in inference; those of the other
	# layers and the embedding of the kinds of the denoising queries serve only in training, and are read to check their
	# shapes
	last = nlayers - 1
	for l in 0:last - 1
		get_tensor("model.decoder.class_embed.$(l).weight", (labels, d)); get_tensor("model.decoder.class_embed.$(l).bias", (labels,))
		for head in ("decoder_order_head", "decoder_roor_order_head")
			get_tensor("model.$(head).$(l).weight", (d, d)); get_tensor("model.$(head).$(l).bias", (d,))
		end
	end
	get_tensor("model.denoising_class_embed.weight", (labels, d))
	pointer = Int(config["global_pointer_head_size"])
	width = Int(config["deform_conv_width"])
	bins = Int(config["deform_kbins"])
	deform = map(zip((0, 2, 4, 6), (channels + 2, width, width, width), (width, width, width, 1 + 4 + 2 + 2bins), (3, 3, 3, 1), (1, 2, 4, 1))) do (k, in, out, kernel, dilation)
		weight = reshape(get_tensor("model.deform_head.body.$(k).weight", (out, in, kernel, kernel)), kernel, kernel, in, out)
		(weight = copy(weight), bias = copy(get_tensor("model.deform_head.body.$(k).bias", (out,))), dilation = dilation)
	end
	network = DocLayoutNetwork((Dense(stem1), Dense(stem2a), Dense(stem2b), Dense(stem3)), Pointwise(stem4), stages,
		encoder_input, aifi, lateral, fpn, downsample, pan, decoder_input,
		affine("model.enc_output.0", d, d), layernorm("model.enc_output.1", d), affine("model.enc_score_head", d, labels), enc_box,
		query_pos, layers, box_heads, affine("model.decoder.class_embed.$(last)", d, labels),
		affine("model.decoder_roor_order_head.$(last)", d, d), affine("model.decoder_roor_global_pointer.q_proj", d, pointer),
		affine("model.decoder_roor_global_pointer.k_proj", d, pointer),
		affine("model.decoder_order_head.$(last)", d, d), affine("model.decoder_global_pointer.q_proj", d, pointer),
		affine("model.decoder_global_pointer.k_proj", d, pointer), get_tensor("model.s2r_fusion.a", (1,))[1],
		deform, copy(get_tensor("model.deform_head.bin_centers", (bins,))),
		Int(config["encoder_attention_heads"]), heads, points, Int(config["num_queries"]), Int(config["s2r_steps"]), Float32(config["s2r_damping"]), Int(config["deform_level"]) + 1)
	network, listed
end
