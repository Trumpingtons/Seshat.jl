# Ported from PaddleOCR 3.8 (ppocr/modeling/backbones/rec_lcnetv3.py, ppocr/modeling/necks/rnn.py), Copyright
# PaddlePaddle Authors, Apache License 2.0, and from Transformers 5.8.1 (models/pp_lcnet_v3/modeling_pp_lcnet_v3.py,
# models/pp_ocrv5_mobile_rec/modeling_pp_ocrv5_mobile_rec.py, models/pp_ocrv5_server_rec/modeling_pp_ocrv5_server_rec.py),
# Copyright The HuggingFace Team, Apache License 2.0: see NOTICE.md.
# PP-OCRv5's recognition models, as safetensors files with the names of the Transformers port, in PaddlePaddle's own
# format (paddle_inference.jl), or as ONNX files exported from PyTorch (ppocrv5_onnx.jl). Its mobile models, those PaddlePaddle trained for one script each
# (devanagari_PP-OCRv5_mobile_rec, th_PP-OCRv5_mobile_rec, te_PP-OCRv5_mobile_rec, ta_PP-OCRv5_mobile_rec...), have a
# backbone, PP-LCNetV3, of depthwise separable convolutions; its server model, PP-OCRv5_server_rec, and the models
# fine-tuned from it, an HGNetV2 (hgnetv2.jl) of ordinary convolutions in dense blocks, five times as many weights.
# Either turns the line, in colour and 48 pixels high, into features 3 rows high with a column for every 4 pixels of
# its width, which an average over each 3 rows and 2 columns makes one row with a column for every 8 pixels; a neck
# (EncoderWithSVTR) of convolutions along the line and two Transformer blocks follows, the same in both, and a linear
# head, read by CTC. Each layer of PP-LCNetV3 sums, in training, several convolutions and its
# input (a `LearnableRepLayer`); they are added here into one convolution with a bias, as PaddleOCR reparametrises them
# for inference, each batch normalisation folded in. The lines are prepared as PaddleOCR prepares them
# (`paddleocr_input`).

"""
The configuration of a PP-OCRv5 recognition model, from its `config.json`: for a mobile model, each layer of its
backbone, PP-LCNetV3, with its kernel, input and output channels (scaled, as PP-LCNetV3 scales them,
`make_divisible`), stride (height, width) and whether it has a squeeze-and-excitation, and the channels of its stem;
for a server model, the `backbone_config` of its HGNetV2 (`hgnet`, empty for a mobile model); the channels of the
backbone's output (`features`); and its neck's channels, Transformer blocks, heads of attention, hidden channels of
their MLP and kernel along the line, and its outputs.
"""
struct PPOCRV5Config
	stem::Int
	blocks::Vector{NamedTuple{(:name, :kernel, :in, :out, :stride, :se), Tuple{String, Int, Int, Int, NTuple{2, Int}, Bool}}}
	hgnet::Dict{String, Any}
	features::Int
	dims::Int
	depth::Int
	heads::Int
	mlp::Int
	kernel::Int
	outputs::Int
end

"""`value` scaled channels rounded to a multiple of `divisor`, never more than a tenth below it: PP-LCNetV3's `make_divisible`."""
function make_divisible(value::Real, divisor::Int)
	rounded = max(divisor, trunc(Int, value + divisor / 2) ÷ divisor * divisor)
	rounded < 0.9 * value ? rounded + divisor : rounded
end

"""
The settings of the HGNetV2 of PP-OCRv5's server recognition model that are not those of `HGNetV2Config`'s defaults,
as `PPOCRV5ServerRecConfig` gives them when its configuration names none: the strides of a line, every stage shrinking
it, its first, third and fourth down its height, its second along it.
"""
const PPOCRV5_SERVER_BACKBONE = Dict{String, Any}("stem_strides" => [2, 1, 1, 1, 1], "stage_downsample" => [true, true, true, true],
	"stage_downsample_strides" => [[2, 1], [1, 2], [2, 1], [2, 1]])

"""
The configuration of the PP-OCRv5 recognition model of `config`, the parsed `config.json` of `source`: a mobile model
(`model_type` pp_ocrv5_mobile_rec) or a server model (pp_ocrv5_server_rec), whose settings left out are those of
Transformers' `PPOCRV5ServerRecConfig` and `HGNetV2Config`.
"""
function ppocrv5_config(config::AbstractDict, source::AbstractString)
	kind = get(config, "model_type", "")
	kind in ("pp_ocrv5_mobile_rec", "pp_ocrv5_server_rec") ||
		error("$(source) is not the configuration of a PP-OCRv5 recognition model (model_type pp_ocrv5_mobile_rec or pp_ocrv5_server_rec).")
	kernel = Int.(get(config, "conv_kernel_size", [1, 3]))
	kernel[1] == 1 || error("The neck of $(source) has a kernel of $(kernel[1]) rows; PP-OCRv5's has one.")
	dims = Int(get(config, "hidden_size", 120))
	get(config, "hidden_act", "silu") == "silu" || error("The neck of $(source) is not of SiLU, as PP-OCRv5's.")
	neck = (dims, Int(get(config, "depth", 2)), Int(get(config, "num_attention_heads", 8)),
		trunc(Int, dims * Float64(get(config, "mlp_ratio", 2.0))), kernel[2], Int(config["head_out_channels"]))
	if kind == "pp_ocrv5_server_rec"
		hgnet = merge(PPOCRV5_SERVER_BACKBONE, Dict{String, Any}(String(k) => v for (k, v) in get(config, "backbone_config", Dict{String, Any}())))
		get(hgnet, "hidden_act", "relu") == "relu" || error("The HGNetV2 of $(source) is not of ReLU, as PP-OCRv5's server model.")
		features = Int(last(get(hgnet, "stage_out_channels", [128, 512, 1024, 2048])))
		return PPOCRV5Config(0, NamedTuple{(:name, :kernel, :in, :out, :stride, :se), Tuple{String, Int, Int, Int, NTuple{2, Int}, Bool}}[],
			hgnet, features, neck...)
	end
	backbone = config["backbone_config"]
	scale, divisor = Float64(get(backbone, "scale", 0.95)), Int(get(backbone, "divisor", 16))
	get(backbone, "hidden_act", "hardswish") == "hardswish" && get(backbone, "conv_symmetric_num", 4) == 4 &&
		get(backbone, "stem_stride", 2) == 2 && get(backbone, "reduction", 4) == 4 && get(config, "hidden_act", "silu") == "silu" ||
		error("The backbone of $(source) is not PP-LCNetV3 as PP-OCRv5's mobile recognition models have it.")
	stride(s) = s isa AbstractVector ? (Int(s[1]), Int(s[2])) : (Int(s), Int(s))
	blocks = [(name = "$(i - 1).$(j - 1)", kernel = Int(b[1]), in = make_divisible(b[2] * scale, divisor),
		out = make_divisible(b[3] * scale, divisor), stride = stride(b[4]), se = Bool(b[5]))
		for (i, stage) in enumerate(backbone["block_configs"]) for (j, b) in enumerate(stage)]
	PPOCRV5Config(make_divisible(Int(get(backbone, "stem_channels", 16)) * scale, divisor), blocks, Dict{String, Any}(), blocks[end].out, neck...)
end

"""
A layer of PP-LCNetV3, `LearnableRepLayer`, as PaddleOCR reparametrises it for inference: its convolutions, the
input when it keeps its size, and the affine of the sum (`lab`), added into one convolution with a bias (`conv`), then
hardswish, then the affine after it, `scale` times each value plus `shift`.
"""
struct LearnableRep{L <: Union{Depthwise, Pointwise}}
	conv::L
	scale::Float32
	shift::Float32
end

"""Each value of `y` times `layer`'s `scale` plus its `shift`, in place, as PaddleOCR's `LearnableAffineBlock` computes it."""
function affine!(y::Array{Float32}, layer::LearnableRep)
	s, t = layer.scale, layer.shift
	@inbounds @simd for i in eachindex(y)
		y[i] = s * y[i] + t
	end
	y
end

affine!(y::AbstractArray{Float32}, layer::LearnableRep) = (y .= layer.scale .* y .+ layer.shift)

output_size(layer::LearnableRep, x::AbstractArray{Float32, 3}) = output_size(layer.conv, x)

rep!(y::AbstractArray{Float32, 3}, layer::LearnableRep{<:Depthwise}, x::AbstractArray{Float32, 3}) = affine!(depthwise!(y, layer.conv, x), layer)
rep!(y::AbstractArray{Float32, 3}, layer::LearnableRep{<:Pointwise}, x::AbstractArray{Float32, 3}) = affine!(pointwise!(y, layer.conv, x), layer)

"""
The `LearnableRepLayer` `n` (its tensors' names) of `in` and `out` channels, of `kernel` and `stride` (height, width),
depthwise when `groups` is its channels, read by `get_tensor`, `norm` and `conv` (`paddle_reader`): its four
convolutions of `kernel`, its convolution of 1 by 1 when `kernel` is larger, and its input, normalised, when it keeps
its size (`identity`), each with its batch normalisation folded in, added into one; then the affine of the sum (`lab`).
"""
function learnable_rep(get_tensor, norm, conv, n::AbstractString, in::Int, out::Int, kernel::Int, stride::NTuple{2, Int}, depthwise::Bool)
	groups = depthwise ? in : 1
	branches = [conv("$(n).conv_symmetric.$(k)", in, out, kernel; stride, groups, activation = :hardswish) for k in 0:3]
	small = kernel > 1 ? conv("$(n).conv_small_symmetric", in, out, 1; stride, groups) : nothing
	identity = in == out && stride == (1, 1) ? folded(norm("$(n).identity", in)) : nothing
	a, b = only(get_tensor("$(n).lab.scale", (1,))), only(get_tensor("$(n).lab.bias", (1,)))
	scale, shift = only(get_tensor("$(n).act.lab.scale", (1,))), only(get_tensor("$(n).act.lab.bias", (1,)))
	if depthwise
		layers = Depthwise.(branches)
		weight, bias = sum(l -> l.weight, layers), sum(l -> l.bias, layers)
		centre = ((kernel + 1) ÷ 2, (kernel + 1) ÷ 2)
		if small !== nothing
			s = Depthwise(small)
			weight[:, centre...] .+= s.weight[:, 1, 1]
			bias .+= s.bias
		end
		if identity !== nothing
			weight[:, centre...] .+= identity[1]
			bias .+= identity[2]
		end
		LearnableRep(Depthwise(a .* weight, a .* bias .+ b, stride, first(layers).pad, :hardswish), scale, shift)
	else
		layers = Pointwise.(branches)
		weight, bias = sum(l -> l.weight, layers), sum(l -> l.bias, layers)
		if identity !== nothing
			for c in 1:in
				weight[c, c] += identity[1][c]
			end
			bias .+= identity[2]
		end
		LearnableRep(Pointwise(a .* weight, a .* bias .+ b, :hardswish), scale, shift)
	end
end

"""
A layer of PP-LCNetV3, `DepthwiseSeparableConvLayer`: a depthwise `LearnableRep` (of type `D`), a
squeeze-and-excitation (of type `S`) or none, and a pointwise one (of type `P`).
"""
struct LCNetV3Block{D <: LearnableRep{<:Depthwise}, S <: SqueezeExcitation, P <: LearnableRep{<:Pointwise}}
	depthwise::D
	se::Union{S, Nothing}
	pointwise::P
	LCNetV3Block{D, S, P}(depthwise, se, pointwise) where {D, S, P} = new{D, S, P}(depthwise, se, pointwise)
end

function LCNetV3Block(depthwise::LearnableRep{<:Depthwise}, se::Union{SqueezeExcitation, Nothing}, pointwise::LearnableRep{<:Pointwise})
	S = fast_layer_types(pointwise.conv.weight, pointwise.conv.bias).se
	LCNetV3Block{typeof(depthwise), S, typeof(pointwise)}(depthwise, se, pointwise)
end

"""The backbone of PP-OCRv5's mobile recognition models, PP-LCNetV3: its stem (`stem`, of type `C`) and its layers (`blocks`, of type `B`)."""
struct LCNetV3Backbone{C <: Dense, B <: LCNetV3Block}
	stem::C
	blocks::Vector{B}
end

"""
The map of the backbone `backbone` on the prepared line `input` (channels, width, height), in the buffers of
`workspace`: PP-LCNetV3's stem and layers, or the last stage of an HGNetV2.
"""
function backbone_map(backbone::LCNetV3Backbone, input::AbstractArray{Float32, 3}, workspace::Workspace)
	y = dense!(buffer(workspace, :stem, output_size(backbone.stem, input)...), backbone.stem, input, workspace)
	for block in backbone.blocks
		token = rep!(buffer(workspace, :token, output_size(block.depthwise, y)...), block.depthwise, y)
		block.se === nothing || squeeze_excite!(token, block.se)
		y = rep!(buffer(workspace, :features, output_size(block.pointwise, token)...), block.pointwise, token)
	end
	y
end

backbone_map(backbone::HGNetV2, input::AbstractArray{Float32, 3}, workspace::Workspace) = last(hgnet_v2_stages(backbone, input, workspace))

"""
The neck of PP-OCRv5's mobile recognition models, `EncoderWithSVTR`: the backbone's features reduced by a convolution
along the line (`conv1`) and one of 1 by 1 (`conv2`), the Transformer blocks over the columns, a layer normalisation,
a convolution of 1 by 1 back to the backbone's channels (`conv3`), then, the backbone's features beside them, a
convolution along the line (`conv4`) and one of 1 by 1 (`conv5`), each with SiLU. Its convolutions are of types `C`
and `P`, its Transformer blocks of type `B` and its layer normalisation of type `L`.
"""
struct SVTREncoder{C <: Dense, P <: Pointwise, B <: SVTRBlock, L <: LayerNorm}
	conv1::C
	conv2::P
	blocks::Vector{B}
	norm::L
	conv3::P
	conv4::C
	conv5::P
end

"""
	PPOCRV5Recogniser

A recognition model of PP-OCRv5: one of its mobile models that PaddlePaddle trained for one script, as
devanagari_PP-OCRv5_mobile_rec, th_PP-OCRv5_mobile_rec, te_PP-OCRv5_mobile_rec or ta_PP-OCRv5_mobile_rec, or its server
model, PP-OCRv5_server_rec, or a model fine-tuned from it, read from the folder PaddlePaddle publishes it in, or a
folder of PaddlePaddle's own format, or an ONNX file ([`load_paddleocr`](@ref)): its name, as PaddlePaddle names it (`name`); its
configuration (`config`); its backbone (PP-LCNetV3 or HGNetV2), neck and head (`head_weight`, `head_bias`, an output
for each label, the blank first); its `codec` (the text of each label); the `height` it reads its lines at, 48 pixels,
in colour, as PaddleOCR prepares them; the `metadata` Seshat keeps of it; the tensors it was read from (`tensors`), as
[`weight_tensors`](@ref) gives them; the workspaces its readings reuse (`workspaces`, one for each thread reading at a
time, guarded by `workspaces_lock`), kept from page to page until [`free_buffers!`](@ref) releases them; and the
checksum of the file it was read from (`sha256`). Its backbone is of type `K`, its neck of type `N` and its head's
arrays of types `M` and `V`, which a device holds when the model reads there.
"""
struct PPOCRV5Recogniser{K <: Union{LCNetV3Backbone, HGNetV2}, N <: SVTREncoder, M <: AbstractMatrix, V <: AbstractVector} <: AbstractRecogniser
	name::String
	config::PPOCRV5Config
	backbone::K
	neck::N
	head_weight::M
	head_bias::V
	codec::Vector{String}
	height::Int
	metadata::Dict{String, Any}
	tensors::Vector{NamedTuple{(:name, :shape, :dtype, :count), Tuple{String, Vector{Int}, String, Int}}}
	workspaces::Vector{PPOCRWorkspace}
	workspaces_lock::ReentrantLock
	sha256::String
	PPOCRV5Recogniser{K, N, M, V}(fields...) where {K, N, M, V} = new{K, N, M, V}(fields...)
end

function PPOCRV5Recogniser(name, config, backbone::Union{LCNetV3Backbone, HGNetV2}, neck::SVTREncoder, head_weight::AbstractMatrix,
		head_bias::AbstractVector, codec, height, metadata, tensors, workspaces, workspaces_lock, sha256)
	w, b = layer_storage(head_weight), layer_storage(head_bias)
	PPOCRV5Recogniser{typeof(backbone), typeof(neck), typeof(w), typeof(b)}(name, config, backbone, neck, w, b, codec, height, metadata,
		tensors, workspaces, workspaces_lock, sha256)
end

Base.show(io::IO, model::PPOCRV5Recogniser) = print(io, "PPOCRV5Recogniser(", model.name, ", ", length(model.codec), " labels, height ", model.height, ")")

"""
The backbone of a PP-OCRv5 mobile recognition model of the configuration `config`, PP-LCNetV3, read by `get_tensor`,
`norm` and `conv` ([`paddle_reader`](@ref)): its stem and its layers, each a depthwise `LearnableRep`, a
squeeze-and-excitation or none, and a pointwise one.
"""
function lcnet_v3(get_tensor, norm, conv, config::PPOCRV5Config)
	stem = Dense(conv("model.backbone.encoder.convolution", 3, config.stem, 3; stride = (2, 2)))
	blocks = map(config.blocks) do b
		stage, k = split(b.name, '.')
		n = "model.backbone.encoder.blocks.$(stage).layers.$(k)"
		depthwise = learnable_rep(get_tensor, norm, conv, "$(n).depthwise_convolution", b.in, b.in, b.kernel, b.stride, true)
		se = if b.se
			e = "$(n).squeeze_excitation_module.convolutions"
			reduced = b.in ÷ 4
			SqueezeExcitation(permutedims(reshape(get_tensor("$(e).0.weight", (reduced, b.in, 1, 1)), b.in, reduced)), get_tensor("$(e).0.bias", (reduced,)),
				permutedims(reshape(get_tensor("$(e).2.weight", (b.in, reduced, 1, 1)), reduced, b.in)), get_tensor("$(e).2.bias", (b.in,)))
		else
			nothing
		end
		LCNetV3Block(depthwise, se, learnable_rep(get_tensor, norm, conv, "$(n).pointwise_convolution", b.in, b.out, 1, (1, 1), false))
	end
	LCNetV3Backbone(stem, blocks)
end

"""
The PP-OCRv5 recognition model of the tensors `tensors` of `source`, with the names of the Transformers port, as
PaddlePaddle publishes it in safetensors files (or as [`paddle_inference_tensors`](@ref) names those of its own
format), of the configuration `config` ([`ppocrv5_config`](@ref)), mobile or server, named
`name`, with the labels `labels` (the blank first, as `""`), the checksum `sha256` of the file and the `metadata` Seshat
keeps of it. The layer normalisations of its Transformer blocks have PaddleOCR's epsilon, 1e-5, that after them 1e-6.
"""
function ppocrv5_model(tensors::AbstractDict{String, Tensor}, config::PPOCRV5Config, name::AbstractString, labels::Vector{String},
		source::AbstractString; sha256::AbstractString = "", metadata::AbstractDict = Dict{String, Any}())
	length(labels) == config.outputs ||
		error("$(source) has $(config.outputs) outputs, and $(length(labels)) characters with the blank.")
	read, get_tensor, norm, conv = paddle_reader(tensors, source)
	linear(n, in, out) = (permutedims(reshape(get_tensor("$(n).weight", (out, in)), in, out)), get_tensor("$(n).bias", (out,)))
	backbone = isempty(config.hgnet) ? lcnet_v3(get_tensor, norm, conv, config) : hgnet_v2(conv, "model.backbone", config.hgnet)
	features, dims, reduced = config.features, config.dims, config.features ÷ 8
	svtr = map(0:config.depth - 1) do k
		n = "head.encoder.svtr_block.$(k)"
		qkv, proj, fc1, fc2 = linear("$(n).self_attn.qkv", dims, 3dims), linear("$(n).self_attn.projection", dims, dims),
			linear("$(n).mlp.fc1", dims, config.mlp), linear("$(n).mlp.fc2", config.mlp, dims)
		SVTRBlock(LayerNorm(get_tensor("$(n).layer_norm1.weight", (dims,)), get_tensor("$(n).layer_norm1.bias", (dims,)), 1.0f-5),
			qkv..., proj..., config.heads,
			LayerNorm(get_tensor("$(n).layer_norm2.weight", (dims,)), get_tensor("$(n).layer_norm2.bias", (dims,)), 1.0f-5), fc1..., fc2...)
	end
	c = "head.encoder.conv_block"
	neck = SVTREncoder(Dense(conv("$(c).0", features, reduced, (1, config.kernel); activation = :silu)),
		Pointwise(conv("$(c).1", reduced, dims, 1; activation = :silu)), svtr,
		LayerNorm(get_tensor("head.encoder.norm.weight", (dims,)), get_tensor("head.encoder.norm.bias", (dims,)), 1.0f-6),
		Pointwise(conv("$(c).2", dims, features, 1; activation = :silu)),
		Dense(conv("$(c).3", 2features, reduced, (1, config.kernel); activation = :silu)),
		Pointwise(conv("$(c).4", reduced, dims, 1; activation = :silu)))
	head_weight, head_bias = linear("head.head", dims, config.outputs)
	PPOCRV5Recogniser(String(name), config, backbone, neck, head_weight, head_bias, labels, 48, Dict{String, Any}(metadata), read,
		PPOCRWorkspace[], ReentrantLock(), String(sha256))
end

"""
The probability of each label of `model` (rows, the blank first) at each column of the output (columns), for the
prepared line `x` (width, height, 3): the backbone, the average pooling of 3 rows and 2 columns, which halves the
width, the neck, the head and a softmax over the labels, in the buffers of `workspace`, the neck's and the head's in
those of `neck_workspace` (the same, unless they are on another device than the backbone).
"""
function ppocrv5_probabilities(model::PPOCRV5Recogniser, x::AbstractArray{Float32, 3}, workspace::Workspace = PPOCRWorkspace(),
		neck_workspace::Workspace = workspace)
	input = permutedims!(buffer(workspace, :input, size(x, 3), size(x, 1), size(x, 2)), x, (3, 1, 2))
	y = backbone_map(model.backbone, input, workspace)
	# the average of 3 rows and 2 columns, without padding, as PaddleOCR's `avg_pool2d` in inference
	channels, width, height = size(y)
	height ÷ 3 == 1 || error("A line of PP-OCRv5 is $(height) rows high after its backbone, where its neck reads 3.")
	features = column_pair_means(y, 3, workspace)
	# the neck and the head on a device of their own: the backbone's features moved there
	neck_workspace === workspace || (features = as_kind_of(model.head_weight, features))
	neck = model.neck
	a = dense!(buffer(neck_workspace, :neck1, output_size(neck.conv1, features)...), neck.conv1, features, neck_workspace)
	z = pointwise!(buffer(neck_workspace, :neck2, output_size(neck.conv2, a)...), neck.conv2, a)
	seq = reshape(z, size(z, 1), size(z, 2))
	for block in neck.blocks
		svtr_block!(seq, block, neck_workspace)
	end
	normed = layer_norm!(buffer(neck_workspace, :norm, size(seq)...), neck.norm, seq)
	back = pointwise!(buffer(neck_workspace, :neck3, output_size(neck.conv3, reshape(normed, size(normed)..., 1))...), neck.conv3,
		reshape(normed, size(normed)..., 1))
	# the backbone's features, then the neck's, one above the other
	joined = buffer(neck_workspace, :joined, 2channels, width ÷ 2, 1)
	joined[1:channels, :, :] = features
	joined[channels + 1:end, :, :] = back
	b = dense!(buffer(neck_workspace, :neck4, output_size(neck.conv4, joined)...), neck.conv4, joined, neck_workspace)
	out = pointwise!(buffer(neck_workspace, :neck5, output_size(neck.conv5, b)...), neck.conv5, b)
	logits = LinearAlgebra.mul!(buffer(neck_workspace, :logits, size(model.head_weight, 1), size(out, 2)), model.head_weight,
		reshape(out, size(out, 1), size(out, 2)))
	logits .+= model.head_bias
	NNlib.softmax!(similar(logits), logits; dims = 1)
end

# PPOCRV5Recogniser's methods of the interface of a recognition model (see AbstractRecogniser): it reads as PaddleOCR
# reads, as PaddlePaddle's PP-OCRv6 does (paddleocr.jl)

line_image(model::PPOCRV5Recogniser, cut::Array{UInt8, 3}) = size(cut, 2) == 0 || size(cut, 3) == 0 ? nothing : cut

network_input(model::PPOCRV5Recogniser, image::Array{UInt8, 3}) = paddleocr_input(image, model.height)

line_cut(model::PPOCRV5Recogniser, image::Array{UInt8, 3}, line::TextLine) = paddle_line_cut(image, line)

take_workspace(model::PPOCRV5Recogniser) =
	lock(() -> isempty(model.workspaces) ? PPOCRWorkspace() : pop!(model.workspaces), model.workspaces_lock)

give_back(model::PPOCRV5Recogniser, workspace::PPOCRWorkspace) = lock(() -> push!(model.workspaces, workspace), model.workspaces_lock)

function network_output(model::PPOCRV5Recogniser, input::AbstractArray{Float32, 3})
	if !reads_on_host(model)
		backbone, neck = workspace_for(layer_array(model.backbone)), workspace_for(model.head_weight)
		return GC.@preserve backbone neck on_host(ppocrv5_probabilities(model, as_kind_of(layer_array(model.backbone), input), backbone, neck))
	end
	workspace = take_workspace(model)
	try
		ppocrv5_probabilities(model, input, workspace)
	finally
		give_back(model, workspace)
	end
end

"""Whether `model` reads wholly in the CPU's memory, its backbone and its neck and head."""
reads_on_host(model::PPOCRV5Recogniser) = host_array(layer_array(model.backbone)) && host_array(model.head_weight)

"""An array a backbone holds, of the kind of all of its arrays."""
layer_array(backbone::LCNetV3Backbone) = backbone.stem.weight
layer_array(backbone::HGNetV2) = backbone.stem4.weight

# on the CPU on Julia's threads, on a device one line after another
network_outputs(model::PPOCRV5Recogniser, inputs::AbstractVector) = reads_on_host(model) ?
	invoke(network_outputs, Tuple{AbstractRecogniser, AbstractVector}, model, inputs) : Any[network_output(model, x) for x in inputs]

free_buffers!(model::PPOCRV5Recogniser) = (lock(() -> empty!(model.workspaces), model.workspaces_lock); model)

decode(model::PPOCRV5Recogniser, probabilities::AbstractMatrix{Float32}) = ctc_greedy(model.codec, probabilities)

labels(model::PPOCRV5Recogniser) = model.codec

step_position(model::PPOCRV5Recogniser, cut::Array{UInt8, 3}, steps::Integer, step::Integer) =
	paddleocr_step_position(model.height, cut, steps, step)

ctc_trained(model::PPOCRV5Recogniser) = true

model_checksum(model::PPOCRV5Recogniser) = model.sha256

weight_tensors(model::PPOCRV5Recogniser) = copy(model.tensors)

# The entries of the metadata worth reading of a PP-OCRv5 model: the form of its characters, and its name
metadata_entries(model::PPOCRV5Recogniser) =
	Pair{String, Any}["normalization" => "NFC, as PaddlePaddle's characters are written (none named)", "model_name" => model.name]

"""
The parts of the network of `model`, in order, each with what it is, its weights and its output (height, channels and
how many times narrower than the line it is), for `write_model_summary` and the checks.
"""
function ppocrv5_layers(model::PPOCRV5Recogniser)
	count(prefix) = sum(t -> t.count, (t for t in model.tensors if startswith(t.name, prefix)); init = 0)
	config = model.config
	output(h, c, d) = Dict("height" => h, "channels" => c, "width_divisor" => d)
	layers = if model.backbone isa HGNetV2
		first(hgnet_v2_layers(model.backbone, count, "model.backbone.embedder", "model.backbone.encoder.stages", output, model.height, 1))
	else
		height, divisor = model.height ÷ 2, 2
		lcnet = Dict{String, Any}[Dict{String, Any}("kind" => "convolution", "name" => "backbone.stem", "kernel" => [3, 3], "filters" => config.stem,
			"stride" => [2, 2], "weights" => count("model.backbone.encoder.convolution."), "output" => output(height, config.stem, divisor))]
		for b in config.blocks
			height ÷= b.stride[1]
			divisor *= b.stride[2]
			stage, k = split(b.name, '.')
			push!(lcnet, Dict{String, Any}("kind" => "lcnet block", "name" => "backbone.blocks.$(b.name)", "kernel" => [b.kernel, b.kernel],
				"filters" => b.out, "stride" => collect(b.stride), "squeeze_excitation" => b.se,
				"weights" => count("model.backbone.encoder.blocks.$(stage).layers.$(k)."), "output" => output(height, b.out, divisor)))
		end
		lcnet
	end
	divisor = last(layers)["output"]["width_divisor"]
	features, dims, reduced = config.features, config.dims, config.features ÷ 8
	divisor *= 2
	push!(layers, Dict{String, Any}("kind" => "avgpool", "window" => [3, 2], "weights" => 0, "output" => output(1, features, divisor)))
	neck(k, kernel, filters) = Dict{String, Any}("kind" => "convolution", "name" => "neck.conv_block.$(k)", "kernel" => kernel,
		"filters" => filters, "activation" => "silu", "weights" => count("head.encoder.conv_block.$(k)."), "output" => output(1, filters, divisor))
	push!(layers, neck(0, [1, config.kernel], reduced), neck(1, [1, 1], dims))
	for k in 0:config.depth - 1
		push!(layers, Dict{String, Any}("kind" => "transformer", "name" => "neck.svtr_block.$(k)", "heads" => config.heads, "units" => dims,
			"mlp" => config.mlp, "weights" => count("head.encoder.svtr_block.$(k)."), "output" => output(1, dims, divisor)))
	end
	push!(layers, Dict{String, Any}("kind" => "layernorm", "name" => "neck.norm", "weights" => count("head.encoder.norm."), "output" => output(1, dims, divisor)))
	push!(layers, neck(2, [1, 1], features), neck(3, [1, config.kernel], reduced), neck(4, [1, 1], dims))
	push!(layers, Dict{String, Any}("kind" => "linear", "outputs" => length(model.codec), "weights" => count("head.head."),
		"output" => output(1, length(model.codec), divisor)))
	layers
end

function model_summary(model::PPOCRV5Recogniser, name::AbstractString)
	Dict("name" => name, "model_type" => "recognition", "vgsl" => nothing, "architecture" => model.name,
		"input" => Dict("height" => model.height, "channels" => 3), "layers" => ppocrv5_layers(model),
		"weights" => sum(t -> t.count, model.tensors; init = 0),
		"labels" => [label_summary(index - 1, text) for (index, text) in enumerate(model.codec)],
		"metadata" => metadata_summary(model), "tensors" => tensors_summary(model))
end

"""
	write_model_summary(path, model::PPOCRV5Recogniser; name = "", code = "", checks = nothing, source = nothing) -> path

Write to `path` a JSON description of the PP-OCRv5 model `model`, as for PP-OCRv6: `architecture`, the name
PaddlePaddle gives the model (as devanagari_PP-OCRv5_mobile_rec), in place of a VGSL specification, and the parts of its
network in `layers`.
"""
function write_model_summary(path::AbstractString, model::PPOCRV5Recogniser; name::AbstractString = "", code::AbstractString = "", checks = nothing,
		source::Union{Nothing, AbstractString} = nothing)
	summary = model_summary(model, name)
	summary["record"] = model_record(model; name, code, source, weights = summary["weights"])
	checks === nothing || (summary["checks"] = checks_summary(checks))
	write(path, JSON.json(summary))
	path
end

"""
	check_model(model::PPOCRV5Recogniser; text = nothing, source = nothing) -> NamedTuple

The checks of the PP-OCRv5 model `model`, as [`check_model`](@ref) makes them of PP-OCRv6: with `source`, the folder it
was loaded from (in PaddlePaddle's format, its tensors as Seshat names them; as an ONNX file, its tensors as the file names them) or its safetensors file, its weights against the network of its configuration, tensor by tensor (each
of the file's tensors read, by its name and shape, and none left over); its characters against its output layer; with
`text`, the characters of `text` it lacks, in NFC, as PaddlePaddle writes its characters; and the entries of its metadata.
"""
function check_model(model::PPOCRV5Recogniser; text::Union{AbstractString, Nothing} = nothing, source::Union{AbstractString, Nothing} = nothing)
	rows = Any[]
	if source !== nothing
		found = if isdir(source) && is_paddle_inference_folder(source) && !is_paddleocr_folder(source)
			# a model in PaddlePaddle's format: its tensors as Seshat names them, the shape of each as the program gives it
			Dict{String, Vector{Int}}(k => t.shape for (k, t) in paddle_inference_tensors(source).tensors)
		elseif isdir(source) && is_ppocrv5_onnx_folder(source)
			# a model as an ONNX file: its tensors by their names in the file, the shape of each in the file's order
			Dict{String, Vector{Int}}(k => reverse(collect(size(t))) for (k, t) in read_onnx(joinpath(source, "inference.onnx")).file_tensors)
		else
			bytes = read(isdir(source) ? joinpath(source, "model.safetensors") : source)
			n = Int(ltoh(reinterpret(UInt64, bytes[1:8])[1]))
			header = JSON.parse(String(bytes[9:8 + n]))
			Dict{String, Vector{Int}}(String(k) => Int.(e["shape"]) for (k, e) in header
				if k != "__metadata__" && !endswith(k, "num_batches_tracked"))
		end
		expected = Dict(t.name => t.shape for t in model.tensors)
		for (index, name) in enumerate(sort!(collect(union(keys(found), keys(expected)))))
			e, f = get(expected, name, nothing), get(found, name, nothing)
			push!(rows, (index = index, expected = e === nothing ? "" : join(e, "×"), found = f === nothing ? "" : join(f, "×"),
				layer = name, expected_weights = e === nothing ? Vector{Int}[] : [e], found_weights = f === nothing ? Vector{Int}[] : [f],
				matches = e !== nothing && e == f))
		end
	end
	outputs = size(model.head_weight, 1)
	codec = model.codec
	blank_free = isempty(codec[1])
	unlabelled = [unit for unit in 1:outputs - 1 if unit + 1 > length(codec) || isempty(codec[unit + 1])]
	beyond = [unit for unit in outputs:length(codec) - 1 if !isempty(codec[unit + 1])]
	coverage = nothing
	if text !== nothing
		wanted = count_characters(text, :NFC)
		held = Set(codec)
		lacking = filter(((character, _),) -> !(string(character) in held), wanted)
		coverage = (form = :NFC, characters = length(wanted), lacking = lacking,
			share = isempty(wanted) ? 0.0 : sum(last, lacking; init = 0) / sum(last, wanted))
	end
	(architecture = rows, architecture_matches = all(row -> row.matches, rows), outputs = outputs, normalisation = nothing,
		coverage = coverage, metadata = metadata_entries(model), source = source === nothing ? nothing : String(source),
		same_file = false, expected_layers = ppocrv5_layers(model), expected_input = (height = model.height, channels = 3),
		network = "the network of $(model.name)", unit = "tensor", task = "recognition",
		labels = count(!isempty, codec), alphabet_matches = blank_free && isempty(unlabelled) && isempty(beyond),
		blank_free = blank_free, unlabelled = unlabelled, beyond = beyond)
end

model_vgsl(model::PPOCRV5Recogniser) = nothing
model_architecture(model::PPOCRV5Recogniser) = model.name

"""
Whether the safetensors tensors `tensors` are those of a PP-OCRv5 recognition model, by the name of its stem: of
PP-LCNetV3 for a mobile model, of HGNetV2 for a server model.
"""
is_ppocrv5(tensors::AbstractDict) = haskey(tensors, "model.backbone.encoder.convolution.convolution.weight") ||
	haskey(tensors, "model.backbone.embedder.stem1.convolution.weight")

"""
The name PaddlePaddle gives the model in `folder`, the `model_name` of its `inference.yml`, as
devanagari_PP-OCRv5_mobile_rec or PP-OCRv5_server_rec; `default` when it has none.
"""
function ppocrv5_name(folder, default::AbstractString = "PP-OCRv5_mobile_rec")
	file = folder === nothing ? "" : joinpath(folder, "inference.yml")
	isfile(file) || return String(default)
	m = match(r"^\s*model_name:\s*(?<name>\S+)\s*$"m, read(file, String))
	m === nothing ? String(default) : String(m[:name])
end
