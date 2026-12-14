# Ported in part from PaddleOCR 3.8 and PaddleX 3.8 (paddlex/inference/models/text_recognition/processors.py), Copyright
# PaddlePaddle Authors, Apache License 2.0, and from OpenCV 4.10 (modules/imgproc/src/resize.cpp), Apache License 2.0:
# see NOTICE.md.
# The PP-OCRv6 recognition models PaddlePaddle publishes, as safetensors files with the names of the Transformers port
# (huggingface.co/PaddlePaddle, PP-OCRv6_medium_rec_safetensors), read into Seshat's port of PP-OCRv6 (ppocr.jl), whose
# network is the same: the token mixer of each block that keeps its size is there one depthwise convolution with a
# bias, the three branches of Kraken's `RepDepthwise` added into one, as PaddleOCR reparametrises it for inference.
# The lines are prepared as PaddleOCR prepares them (`OCRReisizeNormImg`): in blue, green and red, scaled to 48 pixels
# high by OpenCV's bilinear `resize`, each value x / 255 less 0.5 and divided by 0.5, and padded with zeros at the right
# to 320 columns at least, or on the canvas the model card of a published model gives (`PADDLEOCR_CANVASES`).

"""
The coefficients of OpenCV's `resize` of an axis of `n` pixels to `m` by bilinear interpolation (`INTER_LINEAR`), for
each output pixel: the two input pixels it reads (from 1) and their weights, in 2048ths, each rounded from single
precision as OpenCV rounds it. At the ends of a row (`ends`), a pixel outside the image takes the weight of the
nearest pixel alone; along a column, the weights are kept and the rows read are those of the image nearest, as OpenCV
4.10 computes them.
"""
function opencv_coefficients(n::Int, m::Int, ends::Bool)
	scale = n / m
	first, second, w0, w1 = (Vector{Int}(undef, m) for _ in 1:4)
	for d in 0:m - 1
		f = Float32((d + 0.5) * scale - 0.5)
		s = floor(Int, f)
		f -= Float32(s)
		if ends
			s < 0 && ((f, s) = (0.0f0, 0))
			s >= n - 1 && ((f, s) = (0.0f0, n - 1))
		end
		first[d + 1], second[d + 1] = clamp(s, 0, n - 1) + 1, clamp(s + 1, 0, n - 1) + 1
		w0[d + 1], w1[d + 1] = round(Int, (1.0f0 - f) * 2048.0f0), round(Int, f * 2048.0f0)
	end
	first, second, w0, w1
end

"""
The image `image` (bands, width, height) of bytes scaled to `width` by `height` as OpenCV's `resize` scales an image of
bytes in colour by bilinear interpolation: the rows first, in integers, then the columns, each sum rounded as its
vectorised code rounds it, `((r0 >> 4) w0 >> 16) + ((r1 >> 4) w1 >> 16) + 2 >> 2`.
"""
function opencv_resize(image::AbstractArray{UInt8, 3}, width::Int, height::Int)
	bands, w, h = size(image)
	x0, x1, a0, a1 = opencv_coefficients(w, width, true)
	y0, y1, b0, b1 = opencv_coefficients(h, height, false)
	rows = Array{Int}(undef, bands, width, h)
	@inbounds for y in 1:h, x in 1:width, b in 1:bands
		rows[b, x, y] = Int(image[b, x0[x], y]) * a0[x] + Int(image[b, x1[x], y]) * a1[x]
	end
	out = Array{UInt8}(undef, bands, width, height)
	@inbounds for y in 1:height, x in 1:width, b in 1:bands
		v = (((rows[b, x, y0[y]] >> 4) * b0[y]) >> 16) + (((rows[b, x, y1[y]] >> 4) * b1[y]) >> 16) + 2
		out[b, x, y] = clamp(v >> 2, 0, 255)
	end
	out
end

"""
The canvases of the published PP-OCRv6 recognition models whose model cards prepare a line otherwise than PaddleOCR,
by the SHA-256 checksum of their weights: the least width of the network's input, in columns at the height of 48
pixels, and how much wider than the line scaled it is at least. PP-OCRv6 Medium Cyrillic, of Metrika Labs, prepares a
line with PaddleX's `resize_norm_img` at the ratio `min(max(640 / 48, 1.5 * w / h), 3200 / 48)`, as its model card
does: on a canvas of at least 640 columns and half as wide again as the line, which is not stretched. Its checksum is that
of `inference.pdiparams` of its folder in PaddlePaddle's format, which Seshat reads.
"""
const PADDLEOCR_CANVASES = Dict(
	"b10372a208371b2555144e5c0d7e46334b505c4a7306e3a5e3d1be7f2330c33a" => Dict{String, Any}("least" => 640, "widen" => 1.5))

"""
The canvas on which `model`, a PP-OCRv6 recognition model that reads as PaddleOCR reads, prepares a line: its least
width and how much wider than the line it is at least (`PADDLEOCR_CANVASES`), as its metadata keeps them
(`paddleocr_canvas`), else PaddleOCR's, 320 columns and the line's own width.
"""
function paddleocr_canvas(model)
	canvas = get(model.metadata, "paddleocr_canvas", nothing)
	canvas isa AbstractDict || return (least = 320, widen = 1.0)
	(least = Int(canvas["least"]), widen = Float64(canvas["widen"]))
end

"""
The widths PaddleOCR gives the line `image` of `width` by `height` pixels, read alone at the height `model_height`
(48): that of the line scaled, and that of the network's input, at least `least` columns (320, the line padded at the
right) and `widen` times as wide as the line scaled (1), at most 3,200.
"""
function paddleocr_widths(width::Int, height::Int, model_height::Int; least::Int = 320, widen::Real = 1.0)
	ratio = width / height
	# the ratio of the canvas, widen * width / height, as PaddleOCR and the model cards compute it
	input = trunc(Int, model_height * max(least / 48, widen * width / height))
	input > 3200 && return 3200, 3200
	scaled = ceil(Int, model_height * ratio)
	min(scaled, input), input
end

"""
The line image `image` (bands, width, height) as PaddleOCR prepares it for its recognition model (`OCRReisizeNormImg`),
read alone: scaled to `height` pixels high (48) by OpenCV's bilinear `resize`, keeping its proportions, each value
x / 255 less 0.5 and divided by 0.5, in blue, green and red (a grey line's band in all three), and padded with zeros
at the right to `least` columns at least (320) and `widen` times its width (1) (width, height, 3).
"""
function paddleocr_input(image::AbstractArray{UInt8, 3}, height::Int; least::Int = 320, widen::Real = 1.0)
	bands, w, h = size(image)
	scaled, width = paddleocr_widths(w, h, height; least, widen)
	colour = bands == 3 ? image : repeat(image[1:1, :, :], 3, 1, 1)
	resized = opencv_resize(colour, scaled, height)
	x = zeros(Float32, width, height, 3)
	@inbounds for c in 1:3, y in 1:height, col in 1:scaled
		# blue, green and red, as OpenCV reads an image
		x[col, y, c] = (Float32(resized[4 - c, col, y]) / 255.0f0 - 0.5f0) / 0.5f0
	end
	x
end

"""
The column of the line image `cut` (bands, width, height) at the step `step` (from 1) of the network's output, of
`steps` in all, as PaddleOCR prepares it: the step scaled to the network's input, then to the line, which the input
holds scaled from its first column, on a canvas of at least `least` columns and `widen` times its width.
"""
function paddleocr_step_position(model_height::Integer, cut::Array{UInt8, 3}, steps::Integer, step::Integer;
		least::Int = 320, widen::Real = 1.0)
	width, height = size(cut, 2), size(cut, 3)
	scaled, input = paddleocr_widths(width, height, Int(model_height); least, widen)
	round(Int, clamp((step - 1) * input / steps * width / scaled, 0, width - 1))
end

"""
The name of the tensors of a PP-OCRv6 model `model` that Kraken names `prefix` (as `nn.neck.conv_reduce.`): the same
for a model Kraken saved, PaddlePaddle's names of the Transformers port for one PaddlePaddle published.
"""
function tensor_prefix(model::PPOCRRecogniser, prefix::AbstractString)
	model.reading === :paddleocr || return prefix
	m = match(r"^nn\.backbone\.blocks(?<stage>\d)\.(?<block>\d+)\.$", prefix)
	m === nothing || return "model.backbone.encoder.blocks.$(parse(Int, m[:stage]) - 2).blocks.$(m[:block])."
	m = match(r"^nn\.neck\.svtr_block\.(?<block>\d+)\.$", prefix)
	m === nothing || return "head.encoder.svtr_block.$(m[:block])."
	names = Dict("nn.backbone.conv1." => "model.backbone.encoder.convolution.", "nn.neck.conv_reduce." => "head.encoder.conv_block.1.",
		"nn.neck.local_conv." => "head.encoder.conv_block.2.", "nn.neck.norm." => "head.encoder.norm.",
		"nn.neck.skip_conv." => "head.encoder.conv_block.0.", "nn.head." => "head.head.")
	get(names, prefix, prefix)
end

"""
The reading of the tensors `tensors` of the file `source`, as PaddlePaddle names them in the Transformers port: the list
of the tensors read, in order (`read`, as [`weight_tensors`](@ref) gives them), and functions that read a tensor of a
shape (`get_tensor`), a batch normalisation (`norm`) and a convolution with its batch normalisation (`conv`, the
normalisation named `normalization` or as `norm_name` says).
"""
function paddle_reader(tensors::AbstractDict{String, Tensor}, source::AbstractString)
	read = NamedTuple{(:name, :shape, :dtype, :count), Tuple{String, Vector{Int}, String, Int}}[]
	function get_tensor(n, shape)
		push!(read, (name = n, shape = collect(Int, shape), dtype = "F32", count = prod(shape)))
		tensor(tensors, n, shape, source)
	end
	norm(n, channels) = BatchNorm(get_tensor("$(n).running_mean", (channels,)), get_tensor("$(n).running_var", (channels,)),
		get_tensor("$(n).weight", (channels,)), get_tensor("$(n).bias", (channels,)), 1.0f-5)
	function conv(n, in, out, kernel; stride = (1, 1), pad = nothing, groups = 1, activation = :none, norm_name = "normalization")
		kh, kw = kernel isa Tuple ? kernel : (kernel, kernel)
		weight = reshape(get_tensor("$(n).convolution.weight", (out, in ÷ groups, kh, kw)), kw, kh, in ÷ groups, out)
		pad = something(pad, ((kw - 1) ÷ 2, (kw - 1) ÷ 2, (kh - 1) ÷ 2, (kh - 1) ÷ 2))
		ConvNorm(weight, stride, pad, groups, norm("$(n).$(norm_name)", out), activation)
	end
	read, get_tensor, norm, conv
end

"""
A batch normalisation of `bias` alone: its mean 0, its variance 1, its scale 1 and no epsilon, so that a convolution
with a bias, and no normalisation, is a `ConvNorm`.
"""
bias_norm(bias::Vector{Float32}) = BatchNorm(zeros(Float32, length(bias)), ones(Float32, length(bias)), ones(Float32, length(bias)), bias, 0.0f0)

"""The stem of PaddlePaddle's PP-LCNetV4, of `middle` and `out` channels, read by `conv` (`paddle_reader`)."""
function paddle_stem(conv, middle::Int, out::Int)
	s = "model.backbone.encoder.convolution"
	BranchStem(conv("$(s).stem1", 3, middle, 3; stride = (2, 2), activation = :relu),
		conv("$(s).stem2a", middle, middle ÷ 2, 2; pad = (0, 1, 0, 1), activation = :relu),
		conv("$(s).stem2b", middle ÷ 2, middle, 2; pad = (0, 1, 0, 1), activation = :relu),
		conv("$(s).stem3", 2middle, middle, 3; stride = (2, 2), activation = :relu),
		conv("$(s).stem4", middle, out, 1; activation = :relu))
end

"""
The block `n` of PaddlePaddle's PP-LCNetV4 of the specification `b` (its kernel, input and output channels, stride and
squeeze-and-excitation), read by `get_tensor` and `conv` (`paddle_reader`). The token mixer of a block that keeps its
size is one depthwise convolution with a bias, the three branches of Kraken's `RepDepthwise` fused into one.
"""
function paddle_block(get_tensor, conv, b, n::AbstractString)
	residual = b.in == b.out && b.stride == (1, 1)
	token = if residual
		weight = reshape(get_tensor("$(n).token_conv.weight", (b.in, 1, b.kernel, b.kernel)), b.kernel, b.kernel, 1, b.in)
		p = (b.kernel - 1) ÷ 2
		ConvNorm(weight, (1, 1), (p, p, p, p), b.in, bias_norm(copy(get_tensor("$(n).token_conv.bias", (b.in,)))), :none)
	else
		conv("$(n).token_conv", b.in, b.in, b.kernel; stride = b.stride, groups = b.in)
	end
	se = if b.se
		e = "$(n).token_squeeze_excitation.convolutions"
		reduced = b.in ÷ 4
		SqueezeExcitation(permutedims(reshape(get_tensor("$(e).0.weight", (reduced, b.in, 1, 1)), b.in, reduced)), get_tensor("$(e).0.bias", (reduced,)),
			permutedims(reshape(get_tensor("$(e).2.weight", (b.in, reduced, 1, 1)), reduced, b.in)), get_tensor("$(e).2.bias", (b.in,)))
	else
		nothing
	end
	LCNetBlock(token, se, conv("$(n).channel_conv1", b.in, 2b.in, 1; activation = :gelu), conv("$(n).channel_conv2", 2b.in, b.out, 1), residual)
end

"""
The PP-OCRv6 recognition model of the tensors `tensors` of the safetensors file `source`, as PaddlePaddle publishes it
with the names of the Transformers port, with the labels `labels` (the blank first, as `""`), the checksum `sha256` of
the file and the `metadata` Seshat keeps of it; its size, small or medium, read from its stem. It reads its lines
48 pixels high, as PaddleOCR reads them.
"""
function paddleocr_model(tensors::AbstractDict{String, Tensor}, labels::Vector{String}, source::AbstractString;
		sha256::AbstractString = "", metadata::AbstractDict = Dict{String, Any}())
	middle = tensor_shape(tensors, "model.backbone.encoder.convolution.stem1.convolution.weight", source)[1]
	variant = findfirst(==(middle), Dict(v => spec.stem[1] for (v, spec) in PPOCR_VARIANTS))
	variant === nothing &&
		error("The PP-OCRv6 model of $(source) has a stem of $(middle) channels; Seshat reads the sizes small (48) and medium (64).")
	spec = PPOCR_VARIANTS[variant]
	read, get_tensor, norm, conv = paddle_reader(tensors, source)
	linear(n, in, out) = (permutedims(reshape(get_tensor("$(n).weight", (out, in)), in, out)), get_tensor("$(n).bias", (out,)))
	stem = paddle_stem(conv, spec.stem...)
	blocks = map(spec.blocks) do b
		stage, k = split(b.name, '.')
		paddle_block(get_tensor, conv, b, "model.backbone.encoder.blocks.$(parse(Int, stage[end:end]) - 2).blocks.$(k)")
	end
	features = spec.blocks[end].out
	dims, kernel = spec.neck.dims, spec.neck.kernel
	hidden = round(Int, dims * spec.neck.mlp_ratio)
	svtr = map(0:spec.neck.depth - 1) do k
		n = "head.encoder.svtr_block.$(k)"
		qkv, proj, fc1, fc2 = linear("$(n).self_attn.qkv", dims, 3dims), linear("$(n).self_attn.projection", dims, dims),
			linear("$(n).mlp.fc1", dims, hidden), linear("$(n).mlp.fc2", hidden, dims)
		SVTRBlock(LayerNorm(get_tensor("$(n).layer_norm1.weight", (dims,)), get_tensor("$(n).layer_norm1.bias", (dims,)), 1.0f-5),
			qkv..., proj..., PPOCR_HEADS,
			LayerNorm(get_tensor("$(n).layer_norm2.weight", (dims,)), get_tensor("$(n).layer_norm2.bias", (dims,)), 1.0f-5), fc1..., fc2...)
	end
	local_weight = reshape(get_tensor("head.encoder.conv_block.2.convolution.weight", (dims, 1, 1, kernel)), kernel, 1, 1, dims)
	neck = LightSVTR(conv("head.encoder.conv_block.1", features, dims, 1; activation = :silu),
		ConvNorm(local_weight, (1, 1), (kernel ÷ 2, kernel ÷ 2, 0, 0), dims, norm("head.encoder.conv_block.2.normalization", dims), :silu),
		svtr, LayerNorm(get_tensor("head.encoder.norm.weight", (dims,)), get_tensor("head.encoder.norm.bias", (dims,)), 1.0f-6),
		conv("head.encoder.conv_block.0", features, dims, 1; activation = :silu))
	head_weight, head_bias = linear("head.head", dims, length(labels))
	PPOCRRecogniser(variant, stem, blocks, neck, head_weight, head_bias, labels, 48, Dict{String, Any}(metadata), "", read,
		FastNetwork(stem, blocks, neck), PPOCRWorkspace[], ReentrantLock(), String(sha256), Dict{String, Int64}(), :paddleocr)
end

"""Whether `folder` holds a recognition model of PP-OCRv6 as PaddlePaddle publishes it: its weights and its characters."""
is_paddleocr_folder(folder::AbstractString) =
	isfile(joinpath(folder, "model.safetensors")) && isfile(joinpath(folder, "preprocessor_config.json")) && !is_paddledet_folder(folder) &&
		!is_doclayout_folder(folder)

"""The metadata of the safetensors file `path`, read from its header alone; empty for a file of another kind."""
function safetensors_metadata(path::AbstractString)
	isfile(path) && endswith(lowercase(path), ".safetensors") || return Dict{String, String}()
	open(path) do io
		filesize(path) >= 8 || return Dict{String, String}()
		n = Int(ltoh(read(io, UInt64)))
		0 < n <= filesize(path) - 8 || return Dict{String, String}()
		header = try JSON.parse(String(read(io, n))) catch; return Dict{String, String}() end
		metadata = header isa AbstractDict ? get(header, "__metadata__", nothing) : nothing
		metadata isa AbstractDict ? Dict{String, String}(String(k) => string(v) for (k, v) in metadata) : Dict{String, String}()
	end
end

"""
Whether `path` is a safetensors file of a PP-OCRv6 recognition model saved by Seshat in PaddlePaddle's format, which
holds its characters and configuration in its own metadata (`paddle_characters`, `paddle_config`), and so is read
without the files beside it.
"""
is_paddleocr_file(path::AbstractString) = haskey(safetensors_metadata(path), "paddle_characters")

"""
The folder or file of a PP-OCRv6 recognition model of PaddlePaddle's at `path`, as [`load_paddleocr`](@ref) reads it:
a folder as PaddlePaddle publishes it, its `model.safetensors`, or a file Seshat saved; or a folder of a model in
PaddlePaddle's own format (its `inference.pdiparams` the weights), or of a PP-OCRv5 mobile model as an ONNX file (its
`inference.onnx`); `nothing` for another path.
"""
function paddleocr_source(path::AbstractString)
	isdir(path) && is_ppocrv5_onnx_folder(path) && return (weights = joinpath(path, "inference.onnx"), folder = String(path))
	isdir(path) && is_paddle_inference_folder(path) && !is_paddleocr_folder(path) &&
		return (weights = joinpath(path, "inference.pdiparams"), folder = String(path))
	isdir(path) && return is_paddleocr_folder(path) ? (weights = joinpath(path, "model.safetensors"), folder = String(path)) : nothing
	is_paddleocr_file(path) && return (weights = String(path), folder = nothing)
	basename(path) == "model.safetensors" && is_paddleocr_folder(dirname(abspath(path))) &&
		return (weights = String(path), folder = dirname(abspath(path)))
	nothing
end

"""
The characters of a PP-OCRv6 recognition model of PaddlePaddle's, the blank first, written as `""`: from the metadata
`stored` of its file when Seshat saved it, else from the `character_list` of the `preprocessor_config.json` of `folder`.
"""
function paddleocr_labels(stored::AbstractDict, folder, source::AbstractString)
	labels = if haskey(stored, "paddle_characters")
		String.(JSON.parse(stored["paddle_characters"]))
	else
		folder === nothing && error("$(source) holds no characters, and has no preprocessor_config.json beside it.")
		config = JSON.parse(read(joinpath(folder, "preprocessor_config.json"), String))
		haskey(config, "character_list") || error("The preprocessor_config.json of $(folder) has no character_list.")
		String.(config["character_list"])
	end
	(isempty(labels) || labels[1] != "blank") && error("The characters of $(source) do not start with the blank.")
	labels[1] = ""
	labels
end

"""
	load_paddleocr(path) -> Union{PPOCRRecogniser, PPOCRV5Recogniser}

The PP-OCRv6 recognition model PaddlePaddle publishes in the folder `path`, as its safetensors repositories hold it (as
`model_path(:pp_ocrv6_medium_rec)` gives it): its weights, `model.safetensors`, with the names of the Transformers
port, and its characters, the `character_list` of `preprocessor_config.json`, the blank first. `path` may also be the
`model.safetensors` of such a folder, or a safetensors file Seshat saved such a model to ([`save_paddleocr`](@ref)),
which holds its characters itself. The model reads its lines as PaddleOCR reads them, one at a time. A folder of one of
PP-OCRv5's recognition models, a mobile model of one script, as devanagari_PP-OCRv5_mobile_rec, or the server model,
PP-OCRv5_server_rec, with its `config.json` beside them, gives a [`PPOCRV5Recogniser`](@ref), named as its
`inference.yml` names it; and so does a folder of PP-OCRv5_server_rec, or of a model fine-tuned from it, in
PaddlePaddle's own format (`inference.json`, `inference.pdiparams` and `inference.yml`, its characters listed there),
as PaddleOCR exports the models it trains ([`paddle_inference_tensors`](@ref)); and so does a folder of a PP-OCRv5
mobile model as an ONNX file exported from PyTorch with PaddleOCR's names of its modules, `inference.onnx`, its
characters listed in the `inference.yml` beside it, as korean-handwriting-rec ([`ppocrv5_onnx_model`](@ref)).
"""
function load_paddleocr(path::AbstractString)
	source = paddleocr_source(path)
	source === nothing &&
		throw(ArgumentError("$(path) does not hold model.safetensors and preprocessor_config.json, as PaddlePaddle publishes a PP-OCRv6 recognition model, nor a model in PaddlePaddle's format."))
	endswith(source.weights, ".onnx") && return ppocrv5_onnx_model(source.folder)
	if endswith(source.weights, ".pdiparams")
		paddle = paddle_inference_tensors(source.folder)
		if paddle.config === nothing
			# PP-OCRv6_medium_rec, or a model fine-tuned from it, its convolutions folded with their batch normalisations
			metadata = Dict{String, Any}()
			haskey(PADDLEOCR_CANVASES, paddle.sha256) && (metadata["paddleocr_canvas"] = copy(PADDLEOCR_CANVASES[paddle.sha256]))
			return paddleocr_model(paddle.tensors, paddle.labels, source.weights; sha256 = paddle.sha256, metadata)
		end
		return ppocrv5_model(paddle.tensors, ppocrv5_config(paddle.config, source.folder), ppocrv5_name(source.folder), paddle.labels,
			source.weights; sha256 = paddle.sha256)
	end
	bytes = read(source.weights)
	stored, tensors = read_safetensors(bytes, source.weights)
	labels = paddleocr_labels(stored, source.folder, path)
	# where the model comes from: for a model Seshat fine-tuned, the metadata it saved with it (save_paddleocr); else
	# found by the checksum of its weights, among the published models (model_origin)
	metadata = haskey(stored, "seshat_meta") ? Dict{String, Any}(JSON.parse(stored["seshat_meta"])) : Dict{String, Any}()
	sha256 = bytes2hex(SHA.sha256(bytes))
	# a published model whose card prepares its lines on a canvas of its own (PADDLEOCR_CANVASES), kept with the model
	haskey(PADDLEOCR_CANVASES, sha256) && !haskey(metadata, "paddleocr_canvas") && (metadata["paddleocr_canvas"] = copy(PADDLEOCR_CANVASES[sha256]))
	if is_ppocrv5(tensors)
		config = source.folder === nothing ? "" : joinpath(source.folder, "config.json")
		isfile(config) || error("$(path) is a PP-OCRv5 recognition model, and has no config.json beside it.")
		return ppocrv5_model(tensors, ppocrv5_config(JSON.parse(read(config, String)), config), ppocrv5_name(source.folder), labels,
			source.weights; sha256, metadata)
	end
	paddleocr_model(tensors, labels, source.weights; sha256, metadata)
end

"""
The line `line` of `image` as `model` cuts it: for a model that reads as PaddleOCR reads, a line whose outline has
four corners, as PP-OCRv6's detection gives them, straightened from the rectangle around them as PaddleOCR cuts it
(`paddle_crop`); else along its baseline within its outline, as Kraken cuts it.
"""
line_cut(model::PPOCRRecogniser, image::Array{UInt8, 3}, line::TextLine) =
	model.reading === :paddleocr ? paddle_line_cut(image, line) : cut_line(image, line.baseline, line.boundary)

"""
The line `line` of `image` as PaddleOCR cuts it: a line whose outline has four corners, as PP-OCRv6's detection gives
them, straightened from the rectangle around them (`paddle_crop`); else along its baseline within its outline.
"""
function paddle_line_cut(image::Array{UInt8, 3}, line::TextLine)
	if line.boundary !== nothing && length(line.boundary) == 4
		cut = paddle_crop(image, line.boundary)
		cut === nothing || return cut
	end
	cut_line(image, line.baseline, line.boundary)
end

"""
The architecture of the PP-OCRv6 recognition model in `folder`, as [`model_specification`](@ref) gives it, read without
building its network: a recognition model of the architecture PaddlePaddle names it by (`PP-OCRv6_medium_rec`, its
size read from its stem), with no VGSL specification, lines 48 pixels high in colour, and as its `alphabet` the labels
of its `preprocessor_config.json` after the blank.
"""
function paddleocr_specification(path::AbstractString)
	source = paddleocr_source(path)
	source === nothing && throw(ArgumentError("$(path) holds no PP-OCRv6 recognition model of PaddlePaddle's."))
	labels, architecture = if endswith(source.weights, ".pdiparams") || endswith(source.weights, ".onnx")
		paddle_inference_labels(source.folder), ppocrv5_name(source.folder, "")
	else
		bytes = read(source.weights)
		n = Int(ltoh(reinterpret(UInt64, bytes[1:8])[1]))
		header = JSON.parse(String(bytes[9:8 + n]))
		stored = Dict{String, Any}(String(k) => v for (k, v) in get(header, "__metadata__", Dict{String, Any}()))
		paddleocr_labels(stored, source.folder, path), if is_ppocrv5(header)
			ppocrv5_name(source.folder)
		else
			middle = Int(header["model.backbone.encoder.convolution.stem1.convolution.weight"]["shape"][1])
			"PP-OCRv6_$(only(v for (v, spec) in PPOCR_VARIANTS if spec.stem[1] == middle))_rec"
		end
	end
	(task = "recognition", architecture = architecture, vgsl = "", height = 48, channels = 3,
		layers = vgsl_layer.(SubString{String}[]), alphabet = labels[2:end], normalisation = nothing,
		classes = Dict{String, Vector{String}}(), class_mapping = Dict{String, Dict{String, Int}}(), topline = nothing,
		bounding_regions = String[], widths = Int[])
end

# Fine-tuning PaddlePaddle's PP-OCRv6 recognition model, and saving it in PaddlePaddle's format: as the port to
# Transformers trains it, each fused token convolution a weight and a bias (its `bias_norm` trains its bias alone)

"""
Whether the training of `model` keeps the line `image` (bands, width, height, as cut) with the labels `target`: for a
model that reads as PaddleOCR reads, when its labels, with a blank between each two the same, are no more than the
columns of its output, a line scaled to 48 pixels high and padded to at least 320 wide (or on the model's own canvas,
`paddleocr_canvas`) having one for each 8 of its columns, as PaddleOCR's training of CTC needs; else as Kraken's training of PP-OCRv6 keeps it.
"""
function training_fits(model::PPOCRRecogniser, image::Array{UInt8, 3}, target::AbstractVector{Int})
	model.reading === :paddleocr || return invoke(training_fits, Tuple{PPOCRRecogniser, Any, AbstractVector{Int}}, model, image, target)
	_, input = paddleocr_widths(size(image, 2), size(image, 3), model.height; paddleocr_canvas(model)...)
	repeats = count(i -> target[i] == target[i - 1], 2:length(target); init = 0)
	length(target) + repeats <= input ÷ 8
end

"""
A line `x` (width, height, 3) as PaddleOCR's network takes it (blue, green and red, from -1 to 1), distorted as Kraken's
training distorts the lines of PP-OCRv6: turned into Kraken's input (red, green and blue from 0 to 1, ink high),
distorted (`augment`), and turned back.
"""
function augment_input(model::PPOCRRecogniser, rng, x::Array{Float32, 3})
	model.reading === :paddleocr || return Augmentation.augment(rng, x)
	kraken = 0.5f0 .- 0.5f0 .* x[:, :, 3:-1:1]
	y = Augmentation.augment(rng, kraken)
	y === kraken ? x : 1.0f0 .- 2.0f0 .* y[:, :, 3:-1:1]
end

"""
The tensors of the PP-OCRv6 recognition model `model`, read from PaddlePaddle's files, by the names PaddlePaddle gives
them in the port to Transformers, each its values in PyTorch's order: as `paddleocr_model` reads them, the other way.
A fused token convolution's weight and bias take the scale and shift of its `bias_norm`.
"""
function paddleocr_arrays(model::PPOCRRecogniser)
	out = Dict{String, Vector{Float32}}()
	# a matrix (outputs, inputs) in PyTorch's order, row by row
	torch(w::AbstractMatrix) = vec(permutedims(w))
	function norm!(n, b::BatchNorm)
		out["$(n).running_mean"], out["$(n).running_var"], out["$(n).weight"], out["$(n).bias"] = b.mean, b.variance, b.weight, b.bias
	end
	conv!(n, c::ConvNorm) = (out["$(n).convolution.weight"] = vec(c.weight); norm!("$(n).normalization", c.norm))
	linear!(n, w, b) = (out["$(n).weight"] = torch(w); out["$(n).bias"] = b)
	layernorm!(n, l::LayerNorm) = (out["$(n).weight"] = l.weight; out["$(n).bias"] = l.bias)
	s = "model.backbone.encoder.convolution"
	for field in (:stem1, :stem2a, :stem2b, :stem3, :stem4)
		conv!("$(s).$(field)", getfield(model.stem, field))
	end
	for (b, block) in zip(PPOCR_VARIANTS[model.variant].blocks, model.blocks)
		stage, k = split(b.name, '.')
		n = "model.backbone.encoder.blocks.$(parse(Int, stage[end:end]) - 2).blocks.$(k)"
		if block.residual
			t = block.token
			scale = t.norm.weight ./ sqrt.(t.norm.variance .+ t.norm.eps)
			out["$(n).token_conv.weight"] = vec(t.weight .* reshape(scale, 1, 1, 1, :))
			out["$(n).token_conv.bias"] = t.norm.bias .- t.norm.mean .* scale
		else
			conv!("$(n).token_conv", block.token)
		end
		if block.se !== nothing
			e = "$(n).token_squeeze_excitation.convolutions"
			linear!("$(e).0", block.se.weight1, block.se.bias1)
			linear!("$(e).2", block.se.weight2, block.se.bias2)
		end
		conv!("$(n).channel_conv1", block.expand)
		conv!("$(n).channel_conv2", block.compress)
	end
	neck = model.neck
	for (k, block) in enumerate(neck.blocks)
		n = "head.encoder.svtr_block.$(k - 1)"
		layernorm!("$(n).layer_norm1", block.norm1)
		linear!("$(n).self_attn.qkv", block.qkv_weight, block.qkv_bias)
		linear!("$(n).self_attn.projection", block.proj_weight, block.proj_bias)
		layernorm!("$(n).layer_norm2", block.norm2)
		linear!("$(n).mlp.fc1", block.fc1_weight, block.fc1_bias)
		linear!("$(n).mlp.fc2", block.fc2_weight, block.fc2_bias)
	end
	conv!("head.encoder.conv_block.1", neck.reduce)
	conv!("head.encoder.conv_block.2", neck.local_conv)
	layernorm!("head.encoder.norm", neck.norm)
	conv!("head.encoder.conv_block.0", neck.skip)
	linear!("head.head", model.head_weight, model.head_bias)
	out
end

"""
The configuration of the PP-OCRv6 recognition model `model` as the port to Transformers reads it (`config.json`): its
backbone's stem and blocks, stage by stage, its neck and its number of outputs.
"""
function paddleocr_config(model::PPOCRRecogniser)
	spec = PPOCR_VARIANTS[model.variant]
	stages = Dict{Int, Vector{Any}}()
	for b in spec.blocks
		stage = parse(Int, split(b.name, '.')[1][end:end])
		push!(get!(stages, stage, Any[]), Any[b.kernel, b.in, b.out, b.stride == (1, 1) ? 1 : collect(b.stride), b.se])
	end
	Dict{String, Any}("model_type" => "pp_ocrv6_small_rec",
		"backbone_config" => Dict{String, Any}("model_type" => "pp_lcnet_v4", "stem_channels" => [3, spec.stem...], "stem_type" => "large",
			"out_features" => ["stage1", "stage2", "stage3", "stage4"], "out_indices" => [1, 2, 3, 4],
			"block_configs" => [stages[k] for k in sort!(collect(keys(stages)))]),
		"hidden_act" => "silu", "hidden_size" => spec.neck.dims, "mlp_ratio" => spec.neck.mlp_ratio, "depth" => spec.neck.depth,
		"head_out_channels" => length(model.codec), "conv_kernel_size" => [1, spec.neck.kernel])
end

"""
	save_paddleocr(path, model::PPOCRRecogniser) -> path

Writes the PP-OCRv6 recognition model `model`, read from PaddlePaddle's files and perhaps fine-tuned, in PaddlePaddle's
format, as its safetensors repositories hold it: its weights to `path`, a `.safetensors` file, with the names of the
port to Transformers, in PyTorch's layout. Named `model.safetensors`, as PaddlePaddle names it, it has beside it, in
its folder (made if need be), `preprocessor_config.json`, how PaddleOCR prepares a line and its characters
(`character_list`, the blank first, then the labels as they now are), and `config.json`, the network's configuration,
so that Transformers reads the folder. The file also keeps both in its own metadata (`paddle_characters`,
`paddle_config`), with what Seshat knows of the model, where it comes from and its training (`seshat_meta`), so that
[`load_model`](@ref) reads it by any name, alone. [`save_model`](@ref) calls it.
"""
function save_paddleocr(path::AbstractString, model::PPOCRRecogniser)
	model.reading === :paddleocr || throw(ArgumentError("save_paddleocr saves a model read from PaddlePaddle's files; save this one with save_model."))
	lowercase(splitext(path)[2]) == ".safetensors" ||
		throw(ArgumentError("save_paddleocr writes the weights as .safetensors (model.safetensors), not $(repr(basename(path)))."))
	arrays = paddleocr_arrays(model)
	Set(keys(arrays)) == Set(t.name for t in model.tensors) || error("The tensors of the model do not match those it was read from.")
	tensors = Dict{String, Tensor}(t.name => Tensor(t.shape, arrays[t.name]) for t in model.tensors)
	characters = ["blank"; model.codec[2:end]]
	config = paddleocr_config(model)
	metadata = Dict{String, String}("format" => "pt", "paddle_characters" => JSON.json(characters), "paddle_config" => JSON.json(config))
	kept = filter(((key, _),) -> !(key in ("codec", "num_classes")), model.metadata)
	isempty(kept) || (metadata["seshat_meta"] = JSON.json(kept))
	folder = mkpath(dirname(abspath(path)))
	write_safetensors(path, metadata, tensors)
	if basename(path) == "model.safetensors"
		preprocessor = Dict{String, Any}("size" => Dict("height" => model.height, "width" => 320),
			"pad_size" => Dict("height" => model.height, "width" => 320), "do_resize" => true, "do_rescale" => true,
			"do_convert_rgb" => true, "do_normalize" => true, "do_pad" => true, "max_image_width" => 3200,
			"character_list" => characters)
		write(joinpath(folder, "preprocessor_config.json"), JSON.json(preprocessor))
		write(joinpath(folder, "config.json"), JSON.json(config))
	end
	path
end
