# Ported from RTMDet (MMDetection, github.com/open-mmlab/mmdetection at v3.3.0: mmdet/models/backbones/cspnext.py,
# mmdet/models/necks/cspnext_pafpn.py, mmdet/models/dense_heads/rtmdet_head.py, mmdet/models/layers/csp_layer.py and
# mmdet/models/task_modules/coders/distance_point_bbox_coder.py), Copyright OpenMMLab, Apache License 2.0; the
# non-maximum suppression of ONNX Runtime 1.32 (onnxruntime/core/providers/cpu/object_detection/non_max_suppression.cc),
# Copyright Microsoft Corporation, MIT License; and from NDLkotenOCR-Lite (github.com/ndl-lab/ndlkotenocr-lite at
# 0f80dce: src/rtmdet.py), the National Diet Library, CC BY 4.0, changed in being written in Julia: see NOTICE.md.
#
# RTMDet finds objects on an image as boxes, each with a score for each of its classes: a backbone of convolutions
# (CSPNeXt) looks at the image at three scales, a neck (a path aggregation network) passes what each scale finds to the
# others, and a head predicts, at each point of a grid at each scale, how likely an object of each class is to be
# there and how far its box reaches to the left, top, right and bottom. NDLkotenOCR-Lite, the National Diet Library's
# OCR of classical Japanese, finds the lines of a page with an RTMDet of one class, saved by MMDeploy as an ONNX file
# whose graph also keeps the best boxes and drops those that overlap them (non-maximum suppression); Seshat reads its
# weights (onnx.jl) and computes the network, the boxes and the suppression itself, as the file does.

"""
A convolution of an RTMDet network, as an ONNX `Conv` node holds it: `weight` (kernel width, kernel height, input
channels of a group, output channels), its `bias`, and the `stride`, `pad` (the same on every side) and `groups` of
the node, as many groups as channels for a depthwise convolution. Its arrays are of types `W` and `V`
(`Array{Float32, 4}` and `Vector{Float32}` as it is read).
"""
struct RTMDetConv{W <: AbstractArray{<:Real, 4}, V <: AbstractVector}
	weight::W
	bias::V
	stride::Int
	pad::Int
	groups::Int
	RTMDetConv{W, V}(weight, bias, stride, pad, groups) where {W, V} = new{W, V}(weight, bias, stride, pad, groups)
end

function RTMDetConv(weight::AbstractArray{<:Real, 4}, bias::AbstractVector, stride::Integer, pad::Integer, groups::Integer)
	w, b = layer_storage(weight), layer_storage(bias)
	RTMDetConv{typeof(w), typeof(b)}(w, b, stride, pad, groups)
end

"""The type of an RTMDet convolution in the CPU's memory, as a network is read."""
const RTMDetConv32 = RTMDetConv{Array{Float32, 4}, Vector{Float32}}

function (c::RTMDetConv)(x::Array{Float32, 4})
	y = if c.groups == 1
		NNlib.conv(x, c.weight; stride = c.stride, pad = c.pad, flipped = true)
	elseif c.groups == size(x, 3) && size(c.weight, 3) == 1
		NNlib.depthwiseconv(x, c.weight; stride = c.stride, pad = c.pad, flipped = true)
	else
		NNlib.conv(x, c.weight; stride = c.stride, pad = c.pad, groups = c.groups, flipped = true)
	end
	y .+= reshape(c.bias, 1, 1, :, 1)
	y
end

# on a device, by image_operations.jl's convolution
(c::RTMDetConv)(x::AbstractArray{Float32, 4}) =
	convolution(x, c.weight; stride = (c.stride, c.stride), pad = c.pad, groups = c.groups) .+ reshape(c.bias, 1, 1, :, 1)

"""
An RTMDet network, read from an ONNX file exported by MMDeploy: the side of the square image it takes (`side`), its
convolutions (`convs`) by the modules of MMDetection that hold them (`"backbone.stage1.1.blocks.0.conv1"`), the CSP
layers whose blocks add their input to their output (`residual`), the `strides` of the head's three scales, its number
of `classes`, the names of its convolutions in the order of the graph (`order`), and the settings of the graph's selection of boxes: the boxes kept by score before the suppression
(`pre_top`), the overlap (intersection over union) above which a box is dropped (`iou`), the score a box must exceed
(`score`), and the most boxes kept of each class (`keep`). Its convolutions are of type `C`, of the arrays of one device.
"""
struct RTMDetNetwork{C <: RTMDetConv}
	side::Int
	convs::Dict{String, C}
	residual::Set{String}
	strides::Vector{Int}
	classes::Int
	order::Vector{String}
	pre_top::Int
	iou::Float32
	score::Float32
	keep::Int
	RTMDetNetwork{C}(fields...) where {C} = new{C}(fields...)
end

RTMDetNetwork(side, convs::AbstractDict{String, <:RTMDetConv}, residual, strides, classes, order, pre_top, iou, score, keep) =
	RTMDetNetwork{valtype(convs)}(side, convs, residual, strides, classes, order, pre_top, iou, score, keep)

"""
The module of MMDetection that the node named `name` belongs to, from the name MMDeploy's export gives it
(`/backbone/stage1/stage1.1/blocks/blocks.0/conv1/conv/Conv` → `backbone.stage1.1.blocks.0.conv1`): a part that
repeats the one before it with an index (`stage1/stage1.1`) is kept once, and the operator and the `conv` of a
`ConvModule` are left out.
"""
function rtmdet_module(name::AbstractString)
	parts = String[]
	for p in split(strip(name, '/'), '/')[1:end - 1]
		if !isempty(parts) && startswith(p, parts[end] * ".")
			parts[end] = p
		else
			push!(parts, p)
		end
	end
	!isempty(parts) && parts[end] == "conv" && pop!(parts)
	join(parts, '.')
end

"""
	rtmdet_network(path) -> RTMDetNetwork

The RTMDet network of the ONNX file at `path`, as MMDeploy exports it with its decoding and non-maximum suppression:
its convolutions with their weights, strides, padding and groups, as the file's nodes give them, and the constants of
its selection of boxes.
"""
function rtmdet_network(path::AbstractString)
	graph = read_onnx(path)
	any(n -> n.op == "NonMaxSuppression", graph.nodes) && any(n -> startswith(n.name, "/bbox_head/rtm_cls."), graph.nodes) ||
		error("$(path) is not an RTMDet network exported with its non-maximum suppression.")
	isempty(graph.inputs) && error("$(path) has no input.")
	dims = last(graph.inputs[1])
	length(dims) == 4 && dims[3] == dims[4] > 0 || error("$(path) does not take a square image of a fixed size.")
	constants = Dict(n.outputs[1] => n.value for n in graph.nodes if n.op == "Constant" && n.value !== nothing)
	value(name) = haskey(constants, name) ? constants[name] : get(graph.file_tensors, name, nothing)
	convs = Dict{String, RTMDetConv32}()
	order = String[]
	for n in graph.nodes
		n.op == "Conv" || continue
		weight, bias = graph.file_tensors[n.inputs[2]], graph.file_tensors[n.inputs[3]]
		strides, pads = get(n.ints, "strides", [1, 1]), get(n.ints, "pads", [0, 0, 0, 0])
		all(==(1), get(n.ints, "dilations", [1, 1])) && allequal(strides) && allequal(pads) ||
			error("$(path): the convolution $(n.name) is not one Seshat computes.")
		push!(order, rtmdet_module(n.name))
		convs[order[end]] = RTMDetConv(weight, vec(bias), strides[1], pads[1], get(n.ints, "group", [1])[1])
	end
	residual = Set{String}()
	for n in graph.nodes
		m = match(r"^/(.*)/blocks/blocks\.\d+/Add$", n.name)
		m === nothing || push!(residual, rtmdet_module("/" * m[1] * "/x"))
	end
	levels = count(k -> startswith(k, "bbox_head.rtm_cls."), keys(convs))
	strides = zeros(Int, levels)
	for n in graph.nodes, l in 0:levels - 1
		n.op == "Mul" && startswith(n.name, "/bbox_head/") && n.inputs[1] == "/bbox_head/rtm_reg.$(l)/Conv_output_0" &&
			(strides[l + 1] = Int(only(value(n.inputs[2]))))
	end
	all(>(0), strides) || error("$(path): the strides of the head are not constants of the graph.")
	topk = findfirst(n -> n.op == "TopK", graph.nodes)
	nms = graph.nodes[findfirst(n -> n.op == "NonMaxSuppression", graph.nodes)]
	scalar(name) = only(value(name))
	RTMDetNetwork(dims[3], convs, residual, strides, size(convs["bbox_head.rtm_cls.0"].weight, 4), order,
		Int(scalar(graph.nodes[topk].inputs[2])), scalar(nms.inputs[4]), scalar(nms.inputs[5]), Int(scalar(nms.inputs[3])))
end

"""SiLU, `x σ(x)`, as the graph computes it, a `Sigmoid` and a `Mul`."""
silu(x::AbstractArray{Float32, 4}) = x .* NNlib.sigmoid.(x)

"""The convolution `name` of `network` on `x`, then SiLU: MMDetection's `ConvModule` with its batch normalisation folded in."""
conv_silu(network::RTMDetNetwork, name::AbstractString, x::AbstractArray{Float32, 4}) = silu(network.convs[name](x))

"""An array the network holds, of the kind of all of its arrays."""
layer_array(network::RTMDetNetwork) = first(values(network.convs)).weight

"""
The largest of each window of `k` by `k` pixels around each pixel of `x`, by stride 1, the window cut at the edges
(ONNX's `MaxPool` with a padding of `k ÷ 2`, which no padded place wins): by rows, then by columns.
"""
function max_window(x::Array{Float32, 4}, k::Int)
	r = k ÷ 2
	W, H = size(x, 1), size(x, 2)
	rows, out = similar(x), similar(x)
	@inbounds for i in CartesianIndices(axes(x)[3:4]), y in 1:H, j in 1:W
		m = -Inf32
		for jj in max(1, j - r):min(W, j + r)
			m = max(m, x[jj, y, i])
		end
		rows[j, y, i] = m
	end
	@inbounds for i in CartesianIndices(axes(x)[3:4]), y in 1:H, j in 1:W
		m = -Inf32
		for yy in max(1, y - r):min(H, y + r)
			m = max(m, rows[j, yy, i])
		end
		out[j, y, i] = m
	end
	out
end

"""
`max_window` on a device: each value the larger of itself and the values 1 to `k ÷ 2` places from it along the rows,
then along the columns, by broadcasts; the same values, the largest of the same window.
"""
function max_window(x::AbstractArray{Float32, 4}, k::Int)
	rows = copy(x)
	W, H = size(x, 1), size(x, 2)
	for d in 1:min(k ÷ 2, W - 1)
		view(rows, 1:W - d, :, :, :) .= max.(view(rows, 1:W - d, :, :, :), view(x, 1 + d:W, :, :, :))
		view(rows, 1 + d:W, :, :, :) .= max.(view(rows, 1 + d:W, :, :, :), view(x, 1:W - d, :, :, :))
	end
	out = copy(rows)
	for d in 1:min(k ÷ 2, H - 1)
		view(out, :, 1:H - d, :, :) .= max.(view(out, :, 1:H - d, :, :), view(rows, :, 1 + d:H, :, :))
		view(out, :, 1 + d:H, :, :) .= max.(view(out, :, 1 + d:H, :, :), view(rows, :, 1:H - d, :, :))
	end
	out
end

"""`x` (width, height, channels, images) twice as wide and high, each pixel repeated, as nearest interpolation does."""
nearest_twice(x::Array{Float32, 4}) = repeat(x; inner = (2, 2, 1, 1))

# on a device, one broadcast into the dimensions of the repeats
function nearest_twice(x::AbstractArray{Float32, 4})
	W, H, C, N = size(x)
	y = similar(x, Float32, 2, W, 2, H, C, N)
	y .= reshape(x, 1, W, 1, H, C, N)
	reshape(y, 2W, 2H, C, N)
end

"""
MMDetection's `CSPLayer` named `name` of `network` on `x`: two convolutions of 1 by 1 split it into a main and a short
path, the main through its `CSPNeXtBlock`s (a convolution of 3 by 3, then a depthwise convolution of 5 by 5 and one of
1 by 1, each with SiLU, added to the block's input when the layer is `residual`), the two paths joined, scaled by the
channel attention when the layer has it (the mean of each channel through a convolution of 1 by 1 and a hard sigmoid),
then a last convolution.
"""
function csp_layer(network::RTMDetNetwork, name::AbstractString, x::AbstractArray{Float32, 4})
	main = conv_silu(network, "$(name).main_conv", x)
	short = conv_silu(network, "$(name).short_conv", x)
	residual = name in network.residual
	k = 0
	while haskey(network.convs, "$(name).blocks.$(k).conv1")
		block = "$(name).blocks.$(k)"
		y = conv_silu(network, "$(block).conv1", main)
		y = conv_silu(network, "$(block).conv2.depthwise_conv", y)
		y = conv_silu(network, "$(block).conv2.pointwise_conv", y)
		main = residual ? y .+ main : y
		k += 1
	end
	joined = cat(main, short; dims = 3)
	if haskey(network.convs, "$(name).attention.fc")
		means = sum(joined; dims = (1, 2)) ./ Float32(size(joined, 1) * size(joined, 2))
		gate = clamp.(network.convs["$(name).attention.fc"](means) .* Float32(1 / 6) .+ 0.5f0, 0.0f0, 1.0f0)
		joined = joined .* gate
	end
	conv_silu(network, "$(name).final_conv", joined)
end

"""
The features of the backbone of `network`, CSPNeXt, on the image `x` (width, height, 3, 1): a stem of three
convolutions, then stages, each a convolution of stride 2, a spatial pyramid pooling in the last (a convolution, its
output beside its largest values in windows of 5, 9 and 13, and a convolution), and a CSP layer; the outputs of the
last three stages.
"""
function rtmdet_backbone(network::RTMDetNetwork, x::AbstractArray{Float32, 4})
	k = 0
	while haskey(network.convs, "backbone.stem.$(k)")
		x = conv_silu(network, "backbone.stem.$(k)", x)
		k += 1
	end
	features = typeof(x)[]
	s = 1
	while haskey(network.convs, "backbone.stage$(s).0")
		x = conv_silu(network, "backbone.stage$(s).0", x)
		layer = 1
		if haskey(network.convs, "backbone.stage$(s).1.conv1")
			y = conv_silu(network, "backbone.stage$(s).1.conv1", x)
			x = conv_silu(network, "backbone.stage$(s).1.conv2", cat(y, max_window(y, 5), max_window(y, 9), max_window(y, 13); dims = 3))
			layer = 2
		end
		x = csp_layer(network, "backbone.stage$(s).$(layer)", x)
		push!(features, x)
		s += 1
	end
	features[end - 2:end]
end

"""
The neck of `network`, MMDetection's `CSPNeXtPAFPN`, on the backbone's `features`, from the finest: from the coarsest
down, each reduced by a convolution of 1 by 1, doubled in size (nearest) and joined to the next through a CSP layer;
then back up, each brought down by a convolution of stride 2 and joined to the reduced one of its scale through
another; and a convolution of 3 by 3 on each scale.
"""
function rtmdet_neck(network::RTMDetNetwork, features::AbstractVector{<:AbstractArray{Float32, 4}})
	n = length(features)
	inner = [features[end]]
	for i in n - 1:-1:1
		high = conv_silu(network, "neck.reduce_layers.$(n - 1 - i)", inner[1])
		inner[1] = high
		up = nearest_twice(high)
		pushfirst!(inner, csp_layer(network, "neck.top_down_blocks.$(n - 1 - i)", cat(up, features[i]; dims = 3)))
	end
	outs = [inner[1]]
	for i in 1:n - 1
		down = conv_silu(network, "neck.downsamples.$(i - 1)", outs[end])
		push!(outs, csp_layer(network, "neck.bottom_up_blocks.$(i - 1)", cat(down, inner[i + 1]; dims = 3)))
	end
	[conv_silu(network, "neck.out_convs.$(i - 1)", outs[i]) for i in 1:n]
end

"""
The boxes and scores of `network` on the image `x` (width, height, 3, 1), as the graph decodes them before its
selection: at each point of each scale (x, then y, at its stride, the finest scale first), the box (left, top, right,
bottom, in pixels of the image) reaching from the point by the head's distances times the stride, and the score of
each class, a sigmoid; a matrix (4, points) and one (classes, points). On the device of `network`'s arrays, the image
moved there, the head's outputs brought back to the CPU, where the boxes are decoded.
"""
function rtmdet_boxes(network::RTMDetNetwork, x::AbstractArray{Float32, 4})
	features = rtmdet_neck(network, rtmdet_backbone(network, as_kind_of(layer_array(network), x)))
	boxes, scores = Matrix{Float32}[], Matrix{Float32}[]
	for (l, f) in enumerate(features)
		name(kind, i) = "bbox_head.$(kind)_convs.$(l - 1).$(i)"
		cls = conv_silu(network, name("cls", 1), conv_silu(network, name("cls", 0), f))
		reg = conv_silu(network, name("reg", 1), conv_silu(network, name("reg", 0), f))
		cls = on_host(network.convs["bbox_head.rtm_cls.$(l - 1)"](cls))
		reg = on_host(network.convs["bbox_head.rtm_reg.$(l - 1)"](reg) .* Float32(network.strides[l]))
		W, H = size(cls, 1), size(cls, 2)
		stride = Float32(network.strides[l])
		b = Matrix{Float32}(undef, 4, W * H)
		for y in 1:H, xx in 1:W
			i = xx + (y - 1) * W
			px, py = (xx - 1) * stride, (y - 1) * stride
			b[1, i] = px - reg[xx, y, 1, 1]
			b[2, i] = py - reg[xx, y, 2, 1]
			b[3, i] = px + reg[xx, y, 3, 1]
			b[4, i] = py + reg[xx, y, 4, 1]
		end
		push!(boxes, b)
		push!(scores, NNlib.sigmoid.(permutedims(reshape(cls, W * H, :))))
	end
	reduce(hcat, boxes), reduce(hcat, scores)
end

"""
Whether the boxes `a` and `b` (left, top, right, bottom) overlap by more than `threshold` of their union, as ONNX
Runtime's `SuppressByIOU` computes it, in `Float32`.
"""
function overlaps(a, b, threshold::Float32)
	ax1, ax2 = minmax(a[1], a[3]); ay1, ay2 = minmax(a[2], a[4])
	bx1, bx2 = minmax(b[1], b[3]); by1, by2 = minmax(b[2], b[4])
	ix1, iy1, ix2, iy2 = max(ax1, bx1), max(ay1, by1), min(ax2, bx2), min(ay2, by2)
	area = max(0.0f0, ix2 - ix1) * max(0.0f0, iy2 - iy1)
	area <= 0 && return false
	area_a, area_b = (ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1)
	union = area_a + area_b - area
	(area_a <= 0 || area_b <= 0 || union <= 0) && return false
	area / union > threshold
end

"""
	rtmdet_detect(network, x) -> (boxes, scores, labels)

The boxes `network` keeps on the image `x` (width, height, 3, 1), as its graph selects them: the points of the
`pre_top` best scores (the best class of each), then, for each class, its boxes by score, each kept that scores above
`score` and overlaps none kept before it by more than `iou`, `keep` at most (ONNX's `NonMaxSuppression`, as ONNX Runtime
computes it), and all of them by score; the boxes (4, kept, in pixels of `x`), their scores and their classes, from 0.
"""
function rtmdet_detect(network::RTMDetNetwork, x::AbstractArray{Float32, 4})
	boxes, scores = rtmdet_boxes(network, x)
	best = vec(maximum(scores; dims = 1))
	top = sortperm(best; rev = true, alg = Base.Sort.DEFAULT_STABLE)[1:min(network.pre_top, length(best))]
	boxes, scores = boxes[:, top], scores[:, top]
	kept = Tuple{Int, Int}[]
	for c in 1:network.classes
		candidates = [i for i in axes(scores, 2) if scores[c, i] > network.score]
		sort!(candidates; by = i -> -scores[c, i], alg = Base.Sort.DEFAULT_STABLE)
		chosen = Int[]
		for i in candidates
			length(chosen) >= network.keep && break
			any(j -> overlaps(view(boxes, :, i), view(boxes, :, j), network.iou), chosen) || push!(chosen, i)
		end
		append!(kept, ((c, i) for i in chosen))
	end
	kept_scores = [scores[c, i] for (c, i) in kept]
	order = sortperm(kept_scores; rev = true, alg = Base.Sort.DEFAULT_STABLE)
	kept = kept[order]
	boxes[:, last.(kept)], kept_scores[order], first.(kept) .- 1
end

"""
The page `image` (bands, width, height) as NDLkotenOCR-Lite gives it to RTMDet: padded with black to a square at its
right or bottom, resized to the network's side by Pillow's bicubic filter, its channels in the order blue, green, red,
each less its mean and divided by its standard deviation (MMDetection's); (width, height, 3, 1).
"""
function rtmdet_input(network::RTMDetNetwork, image::Array{UInt8, 3})
	bands, width, height = size(image)
	side, n = max(width, height), network.side
	mean, std = (103.53f0, 116.28f0, 123.675f0), (57.375f0, 57.12f0, 58.395f0)
	x = Array{Float32}(undef, n, n, 3, 1)
	padded = zeros(UInt8, side, side)
	for band in 1:3
		padded[1:width, 1:height] = view(image, min(band, bands), :, :)
		channel = 4 - band
		x[:, :, channel, 1] = (Float32.(resize(padded, n, n; filter = :bicubic)) .- mean[channel]) ./ std[channel]
	end
	x
end

"""
	RTMDetSegmenter

A layout analysis model that finds the lines of a page with an RTMDet network, as NDLkotenOCR-Lite does: the boxes the
network keeps that score above `threshold`, scaled to the page and made taller by `grow` of their height above and
below. `path` is the file it was read from and `sha256` its checksum. Its network, of type `N`, may be held on a
device, whole.
"""
struct RTMDetSegmenter{N <: RTMDetNetwork} <: AbstractSegmenter
	network::N
	threshold::Float32
	grow::Float32
	path::String
	sha256::String
	RTMDetSegmenter{N}(fields...) where {N} = new{N}(fields...)
end

function Base.show(io::IO, model::RTMDetSegmenter)
	n = model.network
	print(io, "RTMDetSegmenter(", basename(model.path), ", ", n.side, "×", n.side, ", ", n.classes,
		n.classes == 1 ? " class)" : " classes)")
end

RTMDetSegmenter(network::RTMDetNetwork, threshold, grow, path, sha256) =
	RTMDetSegmenter{typeof(network)}(network, threshold, grow, path, sha256)

"""
	load_rtmdet(path; threshold = 0.3, grow = 0.02) -> RTMDetSegmenter

The RTMDet model of the ONNX file at `path`, exported by MMDeploy with its non-maximum suppression, as NDLkotenOCR-Lite's
`rtmdet-s-1280x1280.onnx`, to find the lines of a page with [`segment`](@ref): the boxes it keeps that score above
`threshold`, each made taller by `grow` of its height above and below, as NDLkotenOCR-Lite's `ocr.py` takes them.
"""
function load_rtmdet(path::AbstractString; threshold::Real = 0.3, grow::Real = 0.02)
	RTMDetSegmenter(rtmdet_network(path), Float32(threshold), Float32(grow), String(path), bytes2hex(open(SHA.sha256, path)))
end

segmentation_input(model::RTMDetSegmenter, image::Array{UInt8, 3}) =
	(input = rtmdet_input(model.network, image), side = max(size(image, 2), size(image, 3)))

network_output(model::RTMDetSegmenter, prepared::NamedTuple; kwargs...) = rtmdet_detect(model.network, prepared.input)

"""
The boxes `boxes` (4, n, in pixels of the network's image) that score above the threshold of `model`, in pixels of the
page as NDLkotenOCR-Lite scales them: divided by the network's side and times the side of the padded page, each made
taller by `grow` of its height above and below, truncated to integers; (left, top, right, bottom) and the score of each.
"""
function rtmdet_page_boxes(model::RTMDetSegmenter, boxes::Matrix{Float32}, scores::Vector{Float32}, side::Int)
	out = NTuple{4, Int}[]
	kept = Float32[]
	for i in eachindex(scores)
		scores[i] > model.threshold || continue
		x1, y1, x2, y2 = (boxes[k, i] / model.network.side * side for k in 1:4)
		delta = (y2 - y1) * model.grow
		push!(out, (trunc(Int, x1), trunc(Int, y1 - delta), trunc(Int, x2), trunc(Int, y2 + delta)))
		push!(kept, scores[i])
	end
	out, kept
end

"""
The lines of the page `image` from the boxes `output` that `model` keeps (`network_output`): each box scaled to the
page (`rtmdet_page_boxes`), the lines put in NDLkotenOCR-Lite's reading order, a line dropped that overlaps the one
before it (`ndl_reading_order`), then each box cut to the page's edges, its outline the box and its baseline down its
middle when it is taller than wide, as the lines of vertical writing, else along its foot. The reading order finds
for itself whether a block's lines are vertical, so `text_direction` does not change it. There are no regions.
"""
function segment_output(model::RTMDetSegmenter, output::Tuple, prepared::NamedTuple, image::Array{UInt8, 3};
		path::AbstractString = "", text_direction::AbstractString = "horizontal-lr")
	text_direction in ("horizontal-lr", "horizontal-rl", "vertical-lr", "vertical-rl") ||
		throw(ArgumentError("The text direction is \"horizontal-lr\", \"horizontal-rl\", \"vertical-lr\" or \"vertical-rl\", not \"$(text_direction)\"."))
	width, height = size(image, 2), size(image, 3)
	boxes, scores = rtmdet_page_boxes(model, output[1], output[2], prepared.side)
	matrix = isempty(boxes) ? zeros(Int, 0, 4) : permutedims(reduce(hcat, [collect(b) for b in boxes]))
	boxes = boxes[ndl_reading_order(matrix, scores)]
	boxes = [(clamp(b[1], 0, width), clamp(b[2], 0, height), clamp(b[3], 0, width), clamp(b[4], 0, height)) for b in boxes]
	filter!(b -> b[3] > b[1] && b[4] > b[2], boxes)
	lines = map(enumerate(boxes)) do (i, (x1, y1, x2, y2))
		baseline = y2 - y1 > x2 - x1 ? [((x1 + x2) ÷ 2, y1), ((x1 + x2) ÷ 2, y2)] : [(x1, y2), (x2, y2)]
		TextLine("line_$(i)", baseline, [(x1, y1), (x2, y1), (x2, y2), (x1, y2)], "")
	end
	Segmentation(path, width, height, lines, fill("default", length(lines)), Region[], [Int[] for _ in lines])
end

# What Seshat tells of an RTMDet model before it runs, as of a model in Kraken's format: its architecture and what it
# takes and gives, read from its file (model_specification, write_rules_summary), the operators of its ONNX graph
# (show_graph), its parts and tensors (write_model_summary, weight_tensors), its row of the table of models
# (model_record), and its tensors against the shapes RTMDet's architecture implies (check_model).

"""
The names of the kinds of object of an RTMDet network of `classes` classes: for one, NDLkotenOCR-Lite's, a line of
the main text (`line_main`, as NDLkotenOCR-Lite names it); for more, `class_0`, `class_1`...
"""
rtmdet_class_names(classes::Int) = classes == 1 ? ["line_main"] : ["class_$(i)" for i in 0:classes - 1]

"""
The architecture of the RTMDet model of the ONNX file at `path` (`model_specification`): a segmentation model of the
architecture `"RTMDet"`, without a VGSL specification, whose `height` is the `side` of the square it scales a page
to, in colour, the `strides` of its three scales, and as its `classes` the kinds of object it finds, in the group
`"boxes"`, each a channel of the scores of its head.
"""
function rtmdet_specification(path::AbstractString)
	n = rtmdet_network(path)
	names = rtmdet_class_names(n.classes)
	(task = "segmentation", architecture = "RTMDet", vgsl = "", height = n.side, channels = 3, layers = vgsl_layer.(SubString{String}[]),
		alphabet = String[], normalisation = nothing, classes = Dict("boxes" => sort(names)),
		class_mapping = Dict("boxes" => Dict(name => i - 1 for (i, name) in enumerate(names))), topline = nothing,
		bounding_regions = String[], widths = Int[], side = n.side, strides = copy(n.strides))
end

"""
The operators of ONNX in the graph of an RTMDet network as MMDeploy exports it, with its decoding and non-maximum
suppression, each with its role and what Seshat computes for it. Seshat does not run the graph operator by operator:
it computes RTMDet's layers in Julia, from the weights of the graph (`rtmdet_network`), and these are the operators
those layers stand for. A graph with an operator not listed is not one Seshat computes.
"""
const RTMDET_OPERATORS = [
	("Conv", "Convolutions", "The convolutions of the backbone, the neck and the head, their batch normalisations folded in; depthwise ones in the CSP blocks"),
	("Sigmoid", "Convolutions", "SiLU, the sigmoid of a convolution's output times that output, and the scores of the boxes"),
	("Mul", "Convolutions", "SiLU's product; the channel attention's scaling; the distances of the head times the stride of their scale"),
	("Add", "Convolutions", "The residual connections of the backbone's CSP blocks; the right and bottom edges of a box, a point plus its distances"),
	("Concat", "Convolutions", "The two paths of a CSP layer joined, the pooled maps of the spatial pyramid, the scales of the neck, and the boxes of the three scales"),
	("GlobalAveragePool", "Channel attention", "The mean of each channel, in the channel attention of the backbone's CSP layers"),
	("HardSigmoid", "Channel attention", "The weight of each channel, a hard sigmoid of a convolution of the means"),
	("MaxPool", "Spatial pyramid and neck", "The largest value in windows of 5, 9 and 13 around each point, in the spatial pyramid pooling of the last stage"),
	("Resize", "Spatial pyramid and neck", "A scale doubled in size, each point repeated (nearest), on its way down the neck"),
	("Sub", "Boxes", "The left and top edges of a box: a point less its distances"),
	("Expand", "Boxes", "The points of the grid of each scale, at its stride"),
	("Cast", "Boxes", "The points of each grid turned into numbers"),
	("ReduceMax", "Selection of the boxes", "The best score of each point, over the classes"),
	("TopK", "Selection of the boxes", "The points of the 3000 best scores, and the boxes kept sorted by score"),
	("NonMaxSuppression", "Selection of the boxes", "The boxes of each class by score, each dropped that overlaps one kept by more than 0.65 of their union or scores 0.001 or less, 200 kept at most"),
	("Gather", "Selection of the boxes", "Parts of tensors taken by their indices: the edges of the boxes, and the boxes and scores kept"),
	("Less", "Selection of the boxes", "Whether there are fewer boxes kept than the most sorted"),
	("Where", "Selection of the boxes", "The number of boxes sorted at the end, the smaller of the two"),
	("Reshape", "Shapes", "No arithmetic: the layout of a tensor, which Seshat keeps in Julia's arrays"),
	("Transpose", "Shapes", "No arithmetic: the layout of a tensor, which Seshat keeps in Julia's arrays"),
	("Flatten", "Shapes", "No arithmetic: the scores of all classes in one list"),
	("Shape", "Shapes", "No arithmetic: the dimensions of a tensor"),
	("Unsqueeze", "Shapes", "No arithmetic: a dimension of size 1 added"),
	("Squeeze", "Shapes", "No arithmetic: a dimension of size 1 taken away"),
	("Constant", "Shapes", "No arithmetic: the constants of the graph, its shapes, indices and the settings of the selection"),
]

"""
The ONNX graph of the RTMDet network of the file at `path`, read without its weights, as `parseq_graph` reads those of
PARSeq: the network, with its input and nodes, its operators of `RTMDET_OPERATORS` with their nodes, and the operators
Seshat does not compute.
"""
rtmdet_graph(path::AbstractString) = onnx_graph([path], RTMDET_OPERATORS)

"""
The parts of the network of `model`, in order, each with what it is, its weights and its output (height, channels and
how many times smaller than the page scaled it is), for `write_model_summary` and the checks: the three convolutions
of the stem, the stages of the backbone, the neck, the head and the selection of the boxes.
"""
function rtmdet_layers(model::RTMDetSegmenter)
	n = model.network
	tensors = weight_tensors(model)
	count(prefix) = sum(t -> t.count, (t for t in tensors if startswith(t.name, prefix)); init = 0)
	output(divisor, channels) = Dict("height" => n.side ÷ divisor, "channels" => channels, "width_divisor" => divisor)
	layers = Dict{String, Any}[]
	divisor = 1
	k = 0
	while haskey(n.convs, "backbone.stem.$(k)")
		c = n.convs["backbone.stem.$(k)"]
		divisor *= c.stride
		push!(layers, Dict{String, Any}("kind" => "convolution", "name" => "backbone.stem.$(k)", "kernel" => [size(c.weight, 2), size(c.weight, 1)],
			"filters" => size(c.weight, 4), "stride" => c.stride, "activation" => "SiLU", "weights" => count("backbone.stem.$(k)."),
			"output" => output(divisor, size(c.weight, 4))))
		k += 1
	end
	s = 1
	while haskey(n.convs, "backbone.stage$(s).0")
		divisor *= n.convs["backbone.stage$(s).0"].stride
		spp = haskey(n.convs, "backbone.stage$(s).1.conv1")
		csp = "backbone.stage$(s).$(spp ? 2 : 1)"
		blocks = Base.count(name -> startswith(name, "$(csp).blocks.") && endswith(name, ".conv1"), keys(n.convs))
		channels = size(n.convs["backbone.stage$(s).0"].weight, 4)
		push!(layers, Dict{String, Any}("kind" => "csp", "name" => "backbone.stage$(s)", "blocks" => blocks, "spp" => spp,
			"residual" => csp in n.residual, "attention" => haskey(n.convs, "$(csp).attention.fc"), "filters" => channels,
			"weights" => count("backbone.stage$(s)."), "output" => output(divisor, channels)))
		s += 1
	end
	finest = first(n.strides)
	channels = size(n.convs["neck.out_convs.0"].weight, 4)
	push!(layers, Dict{String, Any}("kind" => "neck", "name" => "neck", "scales" => length(n.strides), "strides" => n.strides, "filters" => channels,
		"weights" => count("neck."), "output" => output(finest, channels)))
	push!(layers, Dict{String, Any}("kind" => "head", "name" => "bbox_head", "scales" => length(n.strides), "strides" => n.strides,
		"classes" => n.classes, "weights" => count("bbox_head."), "output" => output(finest, n.classes + 4)))
	push!(layers, Dict{String, Any}("kind" => "selection", "name" => "selection", "pre_top" => n.pre_top, "iou" => n.iou,
		"score" => n.score, "keep" => n.keep, "threshold" => model.threshold, "weights" => 0))
	layers
end

"""
The weights of the RTMDet model `model` as the tensors of its file, convolution by convolution in the order of its
graph: each convolution's `weight` (output channels, input channels of a group, kernel height, kernel width, PyTorch's
layout) and `bias`, named after the module of MMDetection that holds it (`backbone.stem.0.weight`), as the nodes of
the graph name it, its batch normalisation folded into it; `F32`.
"""
function weight_tensors(model::RTMDetSegmenter)
	tensors = NamedTuple{(:name, :shape, :dtype, :count), Tuple{String, Vector{Int}, String, Int}}[]
	for name in model.network.order
		c = model.network.convs[name]
		shape = collect(Int, reverse(size(c.weight)))
		push!(tensors, (name = "$(name).weight", shape = shape, dtype = "F32", count = prod(shape)))
		push!(tensors, (name = "$(name).bias", shape = [length(c.bias)], dtype = "F32", count = length(c.bias)))
	end
	tensors
end

# The settings of an RTMDet model worth reading: the side of the square it scales a page to, the strides of its scales,
# the score of a box kept, the height added to a line, and the graph's selection of boxes
metadata_entries(model::RTMDetSegmenter) = Pair{String, Any}["input_side" => model.network.side,
	"strides" => join(model.network.strides, ", "), "threshold" => model.threshold, "grow" => model.grow,
	"selection" => "the $(model.network.pre_top) best points, an overlap above $(model.network.iou) dropped, $(model.network.keep) boxes kept at most"]

model_vgsl(model::RTMDetSegmenter) = nothing
model_architecture(model::RTMDetSegmenter) = "RTMDet"
record_metadata(model::RTMDetSegmenter) = Dict{String, Any}()
segmenter_topline(model::RTMDetSegmenter) = nothing
segmenter_kinds(model::RTMDetSegmenter) = join(rtmdet_class_names(model.network.classes), ", ")

function model_summary(model::RTMDetSegmenter, name::AbstractString)
	n = model.network
	classes = [Dict("group" => "boxes", "name" => class, "channel" => i - 1) for (i, class) in enumerate(rtmdet_class_names(n.classes))]
	Dict("name" => name, "model_type" => "segmentation", "vgsl" => nothing, "architecture" => model_architecture(model),
		"input" => Dict("height" => n.side, "channels" => 3, "side" => n.side), "layers" => rtmdet_layers(model),
		"weights" => sum(t -> t.count, weight_tensors(model); init = 0), "classes" => classes, "topline" => nothing,
		"bounding_regions" => String[], "lines" => "boxes", "metadata" => metadata_summary(model), "tensors" => tensors_summary(model))
end

"""
	write_model_summary(path, model::RTMDetSegmenter; name = "", code = "", checks = nothing, source = nothing) -> path

Write to `path` a JSON description of the RTMDet model `model`, as of a segmentation model in Kraken's format:
`architecture`, RTMDet, in place of a VGSL specification, the parts of its network in `layers`, the side of the
square its input is, its kinds of object in the group `boxes`, `lines`, `"boxes"`, as it finds each line as a box,
and its tensors, named after the modules that hold them.
"""
function write_model_summary(path::AbstractString, model::RTMDetSegmenter; name::AbstractString = "", code::AbstractString = "", checks = nothing,
		source::Union{Nothing, AbstractString} = nothing)
	summary = model_summary(model, name)
	summary["record"] = model_record(model; name, code, source, weights = summary["weights"])
	checks === nothing || (summary["checks"] = checks_summary(checks))
	write(path, JSON.json(summary))
	path
end

"""
The shape, in PyTorch's layout, of each tensor of `network` that RTMDet's architecture implies, by its name, given the
channels of its stem, those of its neck's outputs, the blocks of each CSP layer, the convolutions of the head and its
classes: a stem of three convolutions of 3 by 3, to half its channels then to all; stages doubling the channels, each
a convolution of stride 2 and a CSP layer with channel attention, the last with a spatial pyramid pooling before it; a
neck (CSPNeXtPAFPN) on the last three stages, its CSP layers without attention; and a head of convolutions of 3 by 3 at
each scale, then one of 1 by 1 for the scores of the classes and one for the four distances of the box. A CSP layer
halves its output's channels on its two paths, each block a convolution of 3 by 3, a depthwise one of 5 by 5 and one of
1 by 1, as MMDetection's `CSPLayer` with `CSPNeXtBlock`s.
"""
function rtmdet_expected(network::RTMDetNetwork)
	convs = network.convs
	shapes = Dict{String, Vector{Int}}()
	function conv!(name, in, out, k; groups = 1)
		shapes["$(name).weight"] = [out, in ÷ groups, k, k]
		shapes["$(name).bias"] = [out]
	end
	blocks(name) = count(k -> startswith(k, "$(name).blocks.") && endswith(k, ".conv1"), keys(convs))
	function csp!(name, in, out; attention)
		mid = out ÷ 2
		conv!("$(name).main_conv", in, mid, 1)
		conv!("$(name).short_conv", in, mid, 1)
		for b in 0:blocks(name) - 1
			conv!("$(name).blocks.$(b).conv1", mid, mid, 3)
			conv!("$(name).blocks.$(b).conv2.depthwise_conv", mid, mid, 5; groups = mid)
			conv!("$(name).blocks.$(b).conv2.pointwise_conv", mid, mid, 1)
		end
		attention && conv!("$(name).attention.fc", 2mid, 2mid, 1)
		conv!("$(name).final_conv", 2mid, out, 1)
	end
	c = size(convs["backbone.stem.2"].weight, 4)
	conv!("backbone.stem.0", 3, c ÷ 2, 3)
	conv!("backbone.stem.1", c ÷ 2, c ÷ 2, 3)
	conv!("backbone.stem.2", c ÷ 2, c, 3)
	stages = count(s -> haskey(convs, "backbone.stage$(s).0"), 1:9)
	for s in 1:stages
		in, out = c * 2^(s - 1), c * 2^s
		conv!("backbone.stage$(s).0", in, out, 3)
		if s == stages
			conv!("backbone.stage$(s).1.conv1", out, out ÷ 2, 1)
			conv!("backbone.stage$(s).1.conv2", 2out, out, 1)
		end
		csp!("backbone.stage$(s).$(s == stages ? 2 : 1)", out, out; attention = true)
	end
	ins = [c * 2^s for s in stages - 2:stages]
	o = size(convs["neck.out_convs.0"].weight, 4)
	n = length(ins)
	for i in n:-1:2
		conv!("neck.reduce_layers.$(n - i)", ins[i], ins[i - 1], 1)
		csp!("neck.top_down_blocks.$(n - i)", 2ins[i - 1], ins[i - 1]; attention = false)
	end
	for i in 1:n - 1
		conv!("neck.downsamples.$(i - 1)", ins[i], ins[i], 3)
		csp!("neck.bottom_up_blocks.$(i - 1)", 2ins[i], ins[i + 1]; attention = false)
	end
	for i in 1:n
		conv!("neck.out_convs.$(i - 1)", ins[i], o, 3)
	end
	stacked = count(k -> startswith(k, "bbox_head.cls_convs.0."), keys(convs))
	for l in 0:length(network.strides) - 1
		for kind in ("cls", "reg"), i in 0:stacked - 1
			conv!("bbox_head.$(kind)_convs.$(l).$(i)", o, o, 3)
		end
		conv!("bbox_head.rtm_cls.$(l)", o, length(rtmdet_class_names(network.classes)), 1)
		conv!("bbox_head.rtm_reg.$(l)", o, 4, 1)
	end
	shapes
end

"""
	check_model(model::RTMDetSegmenter; source = nothing) -> NamedTuple

The checks of the RTMDet model `model`, as [`check_model`](@ref) makes them of PARSeq: its tensors, as its file holds
them, against the shapes RTMDet's architecture implies (`rtmdet_expected`), tensor by tensor; its kinds of object
against the scores of its head at each scale, one channel for each; and its settings. `source` is the file it was
loaded from.
"""
function check_model(model::RTMDetSegmenter; source::Union{AbstractString, Nothing} = nothing)
	n = model.network
	expected = rtmdet_expected(n)
	found = Dict(t.name => t.shape for t in weight_tensors(model))
	names = [[t.name for t in weight_tensors(model)]; sort!([name for name in keys(expected) if !haskey(found, name)])]
	rows = Any[]
	for name in names
		e, f = get(expected, name, nothing), get(found, name, nothing)
		push!(rows, (index = length(rows) + 1, expected = e === nothing ? "" : join(e, "×"), found = f === nothing ? "" : join(f, "×"),
			layer = name, expected_weights = e === nothing ? Vector{Int}[] : [e], found_weights = f === nothing ? Vector{Int}[] : [f],
			matches = e !== nothing && e == f))
	end
	kinds = length(rtmdet_class_names(n.classes))
	outputs = [size(n.convs["bbox_head.rtm_cls.$(l)"].weight, 4) for l in 0:length(n.strides) - 1]
	(architecture = rows, architecture_matches = all(row -> row.matches, rows), outputs = maximum(outputs), normalisation = nothing,
		coverage = nothing, metadata = metadata_entries(model), source = source === nothing ? nothing : String(source),
		same_file = false, expected_layers = rtmdet_layers(model), expected_input = (height = n.side, channels = 3),
		network = "the network of RTMDet", unit = "tensor", task = "segmentation", output_kind = maximum(outputs) == 1 ? "channel of the scores of its head" : "channels of the scores of its head", classes = kinds,
		classes_match = all(==(kinds), outputs))
end

# The checks of the models whose network has no VGSL specification, called as those of a VGSL model are: here, after
# all their types (PP-OCRv6, PaddlePaddle's detection model, PARSeq and RTMDet) are defined
"""
	check_model(model, vgsl; text = nothing, source = nothing, architecture = nothing) -> NamedTuple

For a model whose network has no VGSL specification, as PP-OCRv6, PARSeq, TrOCR and RTMDet, and PaddlePaddle's detection
model: with `vgsl` empty, as [`model_specification`](@ref) gives it for such a model, its own checks,
`check_model(model; text, source)`, so that one call checks any model; `architecture` is not read. A VGSL
specification given is an error, as such a network cannot be checked against one.
"""
function check_model(model::Union{PPOCRRecogniser, PPOCRV5Recogniser, PARSeqRecogniser, TrOCRRecogniser, PaddleOCRVLRecogniser}, vgsl::AbstractString; text::Union{AbstractString, Nothing} = nothing,
		source::Union{AbstractString, Nothing} = nothing, architecture::Union{AbstractString, Nothing} = nothing)
	isempty(strip(vgsl)) || throw(ArgumentError("$(model_architecture(model)) has no VGSL specification to check its weights against."))
	check_model(model; text, source)
end

function check_model(model::Union{RTMDetSegmenter, PaddleDetSegmenter}, vgsl::AbstractString; source::Union{AbstractString, Nothing} = nothing,
		architecture::Union{AbstractString, Nothing} = nothing)
	isempty(strip(vgsl)) || throw(ArgumentError("$(model_architecture(model)) has no VGSL specification to check its weights against."))
	check_model(model; source)
end
