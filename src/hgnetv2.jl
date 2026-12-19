# Ported from Transformers 5.8.1 (models/hgnet_v2/modeling_hgnet_v2.py), Copyright The HuggingFace Team, Apache License
# 2.0: see NOTICE.md.
#
# HGNetV2, the backbone of PP-DocLayoutV4 (doclayout.jl) and of PP-OCRv5's server recognition model (ppocrv5.jl). A
# stem of two branches side by side, a max pooling and two convolutions of 2 by 2, then stages, each a depthwise
# convolution that shrinks the map (`downsample`), then blocks of several convolutions in a row whose outputs, with the
# block's input, are joined and brought back to the block's channels by two convolutions of 1 by 1. A page model
# shrinks its map by 2 in each direction at each step; a line model, as PP-OCRv5's server recognition, by 2 down its
# height at most steps and along the line at fewer, so that the line keeps a column of features for every 4 pixels of
# its width. Laid out as PP-OCRv6's recognition is (ppocr.jl): the maps channels first (channels, width, height), each
# batch normalisation folded into the convolution before it.

"""
A layer of a block of HGNetV2: a convolution of `kernel` by `kernel` with its batch normalisation and ReLU (`conv`), or,
in a light block, a convolution of 1 by 1 with its batch normalisation (`pointwise`), then a depthwise convolution
with its batch normalisation and ReLU (`depthwise`), of types `C`, `P` and `D` of the same arrays, so that the light
and the full layers of a network are of one type.
"""
struct HGLayer{C <: Dense, P <: Pointwise, D <: Depthwise}
	conv::Union{C, Nothing}
	pointwise::Union{P, Nothing}
	depthwise::Union{D, Nothing}
	HGLayer{C, P, D}(conv, pointwise, depthwise) where {C, P, D} = new{C, P, D}(conv, pointwise, depthwise)
end

function HGLayer(conv::Union{Dense, Nothing}, pointwise::Union{Pointwise, Nothing}, depthwise::Union{Depthwise, Nothing})
	present = something(conv, pointwise)
	types = fast_layer_types(present.weight, present.bias)
	HGLayer{types.dense, types.pointwise, types.depthwise}(conv, pointwise, depthwise)
end

(layer::HGLayer)(x::AbstractArray{Float32, 3}, workspace::Workspace) =
	layer.conv === nothing ? layer.depthwise(layer.pointwise(x)) : run_dense(layer.conv, x, workspace)

"""
A block of HGNetV2 (`HGNetV2BasicLayer`): its layers in turn, the input and each layer's output side by side, then a
convolution of 1 by 1 to half the block's channels (`squeeze`) and one to all of them (`excite`), each with its batch
normalisation and ReLU, added to the input after the first block of a stage (`residual`).
"""
struct HGBlock{L <: HGLayer, P <: Pointwise}
	layers::Vector{L}
	squeeze::P
	excite::P
	residual::Bool
end

function (block::HGBlock)(x::AbstractArray{Float32, 3}, workspace::Workspace)
	outputs = typeof(x)[x]
	h = x
	for layer in block.layers
		h = layer(h, workspace)
		push!(outputs, h)
	end
	y = block.excite(block.squeeze(cat(outputs...; dims = 1)))
	block.residual ? (y .+= x) : y
end

"""
A stage of HGNetV2: a depthwise convolution of its stride with its batch normalisation (`downsample`, of type `D`, or
none), then its blocks (of type `B`).
"""
struct HGStage{D <: Depthwise, B <: HGBlock}
	downsample::Union{D, Nothing}
	blocks::Vector{B}
	HGStage{D, B}(downsample, blocks) where {D, B} = new{D, B}(downsample, blocks)
end

function HGStage(downsample::Union{Depthwise, Nothing}, blocks::Vector{<:HGBlock})
	squeeze = first(blocks).squeeze
	HGStage{fast_layer_types(squeeze.weight, squeeze.bias).depthwise, eltype(blocks)}(downsample, blocks)
end

function (stage::HGStage)(x::AbstractArray{Float32, 3}, workspace::Workspace)
	stage.downsample === nothing || (x = stage.downsample(x))
	for block in stage.blocks
		x = block(x, workspace)
	end
	x
end

"""
An HGNetV2: its stem, `stem` (the convolutions stem1, stem2a, stem2b and stem3) and `stem4`, and its `stages`; and its
strides, the stem's (`stem_strides`, of its five convolutions) and each stage's (`stage_strides`, or (1, 1) for a stage
that keeps its size), each (height, width), which describe its layers ([`hgnet_v2_layers`](@ref)). Its stem's
convolutions are of types `C` and `P` and its stages of type `S`.
"""
struct HGNetV2{C <: Dense, P <: Pointwise, S <: HGStage}
	stem::NTuple{4, C}
	stem4::P
	stages::Vector{S}
	stem_strides::Vector{NTuple{2, Int}}
	stage_strides::Vector{NTuple{2, Int}}
end

"""A stride of an HGNetV2 configuration, `s`, as (height, width): a number, the same both ways, or a pair."""
hgnet_stride(s) = s isa AbstractVector ? (Int(s[1]), Int(s[2])) : (Int(s), Int(s))

"""
The HGNetV2 of the tensors whose names start with `prefix` (as `model.backbone.model` in PP-DocLayoutV4,
`model.backbone` in PP-OCRv5's server recognition model), read by `conv` ([`paddle_reader`](@ref)), of the
configuration `backbone`, the `backbone_config` of the model's `config.json`, as Transformers' `HGNetV2Config` gives
its defaults: the stem's channels and strides, and each stage's input, middle and output channels, number of blocks,
of layers of a block, kernel, whether its blocks are light and whether it shrinks the map, and by what stride.
"""
function hgnet_v2(conv, prefix::AbstractString, backbone::AbstractDict)
	stem_in, stem_mid, stem_out = Int.(get(backbone, "stem_channels", [3, 32, 48]))
	stem_strides = hgnet_stride.(get(backbone, "stem_strides", [2, 1, 1, 2, 1]))
	stem_strides[2] == stem_strides[3] == stem_strides[5] == (1, 1) ||
		error("The stem of the HGNetV2 of $(prefix) has strides $(stem_strides); Seshat reads stems whose stem2a, stem2b and stem4 keep the size.")
	e = "$(prefix).embedder"
	stem1 = conv("$(e).stem1", stem_in, stem_mid, 3; stride = stem_strides[1], activation = :relu)
	stem2a = conv("$(e).stem2a", stem_mid, stem_mid ÷ 2, 2; pad = (0, 1, 0, 1), activation = :relu)
	stem2b = conv("$(e).stem2b", stem_mid ÷ 2, stem_mid, 2; pad = (0, 1, 0, 1), activation = :relu)
	stem3 = conv("$(e).stem3", 2stem_mid, stem_mid, 3; stride = stem_strides[4], activation = :relu)
	stem4 = conv("$(e).stem4", stem_mid, stem_out, 1; activation = :relu)
	setting(key, default) = get(backbone, key, default)
	ins, mids, outs = setting("stage_in_channels", [48, 128, 512, 1024]), setting("stage_mid_channels", [48, 96, 192, 384]),
		setting("stage_out_channels", [128, 512, 1024, 2048])
	numbers, downsamples = setting("stage_num_blocks", [1, 1, 3, 1]), setting("stage_downsample", [false, true, true, true])
	lights, kernels = setting("stage_light_block", [false, false, true, true]), setting("stage_kernel_size", [3, 3, 5, 5])
	layer_counts, strides = setting("stage_numb_of_layers", [6, 6, 6, 6]), setting("stage_downsample_strides", [2, 2, 2, 2])
	Bool(setting("use_learnable_affine_block", false)) &&
		error("The HGNetV2 of $(prefix) has learnable affine blocks, which Seshat does not compute.")
	stage_strides = NTuple{2, Int}[]
	stages = map(eachindex(ins)) do s
		in, mid, out = Int(ins[s]), Int(mids[s]), Int(outs[s])
		kernel, light, layers = Int(kernels[s]), Bool(lights[s]), Int(layer_counts[s])
		n = "$(prefix).encoder.stages.$(s - 1)"
		stride = Bool(downsamples[s]) ? hgnet_stride(strides[s]) : (1, 1)
		push!(stage_strides, stride)
		downsample = Bool(downsamples[s]) ? Depthwise(conv("$(n).downsample", in, in, 3; stride, groups = in)) : nothing
		blocks = map(1:Int(numbers[s])) do k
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
	HGNetV2((Dense(stem1), Dense(stem2a), Dense(stem2b), Dense(stem3)), Pointwise(stem4), stages, stem_strides, stage_strides)
end

"""
The maps of each stage of `net` on `x` (channels, width, height): the stem, whose two branches side by side, a max
pooling and two convolutions of 2 by 2 padded at the right and the bottom, follow its first convolution; then the
stages, each the input of the next.
"""
function hgnet_v2_stages(net::HGNetV2, x::AbstractArray{Float32, 3}, workspace::Workspace)
	stem1, stem2a, stem2b, stem3 = net.stem
	a = run_dense(stem1, x, workspace)
	c = run_dense(stem2b, run_dense(stem2a, a, workspace), workspace)
	# a max pooling of 2 by 2 and stride 1 of the map padded with zeros at the right and the bottom, as the map is never
	# negative after ReLU, the edge repeated
	joined = same_maxpool!(similar(a, Float32, size(a, 1) + size(c, 1), size(a, 2), size(a, 3)), a)
	joined[size(a, 1) + 1:end, :, :] = c
	y = net.stem4(run_dense(stem3, joined, workspace))
	features = typeof(y)[]
	for stage in net.stages
		y = stage(y, workspace)
		push!(features, y)
	end
	features
end

"""
The parts of `net`, the stem and each stage, for a model's summary: what each is, its weights (`count`, the weights of
the tensors whose names start with a prefix, given the stem's and the stages' prefixes, `stem_prefix` and
`stage_prefix`), its stride (height, width) and its output, `output(height, channels, divisor)` with the height and
how many times narrower than the input it is, from `height` and `divisor`; and the height and divisor after it.
"""
function hgnet_v2_layers(net::HGNetV2, count, stem_prefix::AbstractString, stage_prefix::AbstractString, output, height::Int, divisor::Int)
	# the stem shrinks the map by its first convolution and its fourth (stem3)
	stride = net.stem_strides[1] .* net.stem_strides[4]
	height ÷= stride[1]
	divisor *= stride[2]
	stem_filters = size(net.stem4.weight, 1)
	layers = Dict{String, Any}[Dict{String, Any}("kind" => "hgnet stem", "name" => "backbone.stem", "stride" => collect(stride),
		"filters" => stem_filters, "weights" => count("$(stem_prefix)."), "output" => output(height, stem_filters, divisor))]
	for (s, stage) in enumerate(net.stages)
		stride = net.stage_strides[s]
		height ÷= stride[1]
		divisor *= stride[2]
		filters = size(last(stage.blocks).excite.weight, 1)
		push!(layers, Dict{String, Any}("kind" => "hgnet stage", "name" => "backbone.stage$(s)", "stride" => collect(stride),
			"blocks" => length(stage.blocks), "filters" => filters, "weights" => count("$(stage_prefix).$(s - 1)."),
			"output" => output(height, filters, divisor)))
	end
	layers, height, divisor
end
