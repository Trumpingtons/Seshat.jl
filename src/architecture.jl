# The architecture of a model in Kraken's format read from its file without building its network: its VGSL specification, each
# of its layers with what it computes, and its alphabet or the kinds of object it finds.

const VGSL_ACTIVATIONS = Dict("r" => "ReLU", "t" => "tanh", "s" => "sigmoid", "l" => "no activation", "lr" => "leaky ReLU",
	"m" => "softmax")

"""
Whether Seshat computes the parsed VGSL block `block`, as `load_model` and `load_segmenter` build it: a
convolution neither transposed nor dilated, with ReLU, tanh, sigmoid or no activation; max-pooling, reshape, group
normalisation and dropout; a bidirectional LSTM, neither summarising nor legacy; and the outputs of labels with the CTC
loss (`O1c`) and of maps (`O2l`).
"""
function vgsl_computed(block::VGSLBlock)
	p = block.parameters
	block.kind === :conv && return !p.transposed && p.dilation == (1, 1) && haskey(CONV_ACTIVATIONS, p.activation)
	block.kind === :lstm && return p.type == "L" && p.direction == "b" && !p.summarize && !p.legacy
	block.kind === :output && return (p.dim == 1 && p.activation == "c" && !p.augmented) || (p.dim == 2 && p.activation == "l")
	block.kind in (:maxpool, :reshape, :groupnorm, :dropout)
end

"""What the block `block` of a VGSL specification computes, in words, and whether Seshat computes it."""
function vgsl_layer(block::AbstractString)
	parsed = try
		only(vgsl_blocks("[1,1,0,1 $(block)]", "the specification"))
	catch
		nothing
	end
	computed = parsed !== nothing && vgsl_computed(parsed)
	described = if (m = match(r"^C(?<trans>T)?(?<nl>lr|s|t|r|l|m)(\{\w+\})?(?<kh>\d+),(?<kw>\d+),(?<out>\d+)(,(?<sh>\d+),(?<sw>\d+))?(,(?<dh>\d+),(?<dw>\d+))?", block)) !== nothing
		stride = m[:sh] === nothing || (m[:sh] == "1" && m[:sw] == "1") ? "" : ", stride $(m[:sh]) by $(m[:sw])"
		dilation = m[:dh] === nothing || (m[:dh] == "1" && m[:dw] == "1") ? "" : ", dilation $(m[:dh]) by $(m[:dw])"
		"$(m[:trans] === nothing ? "Convolution" : "Transposed convolution") of $(m[:out]) filters of $(m[:kh]) by $(m[:kw])$(stride)$(dilation), " *
			VGSL_ACTIVATIONS[m[:nl]]
	elseif (m = match(r"^Mp(\{\w+\})?(?<kh>\d+),(?<kw>\d+)", block)) !== nothing
		"Max-pooling over windows of $(m[:kh]) by $(m[:kw])"
	elseif (m = match(r"^Do(\{\w+\})?(?<p>(\d+(\.\d*)?|\.\d+))?(,(?<dim>\d+))?", block)) !== nothing
		"Dropout, in training only, probability $(something(m[:p], "0.5"))$(m[:dim] == "2" ? ", whole channels" : "")"
	elseif (m = match(r"^S(\{\w+\})?(?<dim>\d+)\((?<a>\d+)x(?<b>\d+)\)(?<high>\d+),(?<low>\d+)", block)) !== nothing
		"Reshape: dimension $(m[:dim]) split into $(m[:a]) by $(m[:b]) and folded into dimensions $(m[:high]) and $(m[:low])"
	elseif (m = match(r"^(?<type>L|G)(?<dir>f|r|b)(?<dim>x|y)(?<sum>s)?(?<legacy>c|o)?(\{\w+\})?(?<out>\d+)", block)) !== nothing
		kind = m[:type] == "L" ? "LSTM" : "GRU"
		direction = Dict("f" => "Forward", "r" => "Backward", "b" => "Bidirectional")[m[:dir]]
		along = m[:dim] == "x" ? "the width" : "the height"
		"$(direction) $(kind) along $(along), $(m[:out]) units$(m[:dir] == "b" ? " in each direction" : "")$(m[:sum] === nothing ? "" : ", summarising")"
	elseif (m = match(r"^Gn(\{\w+\})?(?<groups>\d+)", block)) !== nothing
		"Group normalisation in $(m[:groups]) groups"
	elseif (m = match(r"^O(\{\w+\})?(?<dim>2|1|0)(?<nl>l|s|c)(?<aug>a)?(?<out>\d+)", block)) !== nothing
		m[:dim] == "1" && m[:nl] == "c" ? "Output: $(m[:out]) labels at each step, trained with the CTC loss" :
			m[:dim] == "2" ? "Output: $(m[:out]) maps of the page" : "Output of $(m[:out]) values"
	else
		"A layer of a kind Seshat does not read"
	end
	return (vgsl = String(block), layer = described, computed = computed)
end

"""
	model_specification(path) -> NamedTuple
	model_specification(name::Symbol)

The architecture of the model saved at `path`, a Core ML (`.mlmodel`) or safetensors (`.safetensors`) file, or
of the published model `name` (`:catmus_medieval`, `:default_segmentation`), read without building its network or loading
its weights into it: its `task`, `"recognition"` or `"segmentation"`; its `architecture`, `"VGSL"`, or the name of a
network of another kind, as `"PP-OCRv6 [Medium]"`; its VGSL specification, `vgsl`, empty for a network of another kind;
the `height` its input is scaled to (0 for none) and its `channels`; its `layers`, each with its block of the
specification (`vgsl`), what it computes (`layer`), and whether Seshat computes it (`computed`), none for a network of
another kind; and for a recognition model its
`alphabet`, the text of each output label after the blank, in the order of the labels, and its `normalisation`, the
Unicode normalisation form its training texts were put in and its alphabet is written in (`:NFD`, `:NFC`, `:NFKD`,
`:NFKC`, or `nothing` when the file names none), as [`default_normalisation`](@ref) gives it for a model loaded; or for
a segmentation model its `classes`, the kinds of object it finds by group, and `normalisation` `nothing`. For a
segmentation model, `class_mapping` gives the channel of the network's output of each kind of object, by group, and
`topline` and `bounding_regions` how its lines are traced, as [`load_segmenter`](@ref) reads them. A folder of
PARSeq networks, as NDLOCR-Lite's, has the architecture `"PARSeq"`, the `widths` its networks scale a line to (empty
for the others), and as its `alphabet` the text of each output after the end of the line. An ONNX file of an RTMDet
network, as NDLkotenOCR-Lite's, is a segmentation model of the architecture `"RTMDet"`, whose `height` is the `side`
of the square it scales a page to, with the `strides` of its scales and its kinds of object in the group `"boxes"`.
A folder of PaddlePaddle's PP-OCRv6, or its `model.safetensors`, holds a recognition model of the architecture
`"PP-OCRv6_medium_rec"`, its input 48 pixels high, as does a file Seshat saved such a model to; or a segmentation
model of the architecture `"PP-OCRv6_medium_det"`, its input a page of any height (0) whose sides are rounded to a
`multiple` of 32, with the one kind of object `text` in the group `"boxes"`; or PP-DocLayoutV4, a segmentation model
of the architecture `"PP-DocLayoutV4"`, whose `height` is the `side` of the square of 800 pixels it scales a page to,
with its 25 kinds of region in the group `"regions"`. A folder of a TrOCR model, as TRIDIS v2's, or NDLkotenOCR's folder
`model-ver2`, has the architecture `"TrOCR"`, its `height` the side of the square it scales a line to, and as its `alphabet` the text of each of its tokens. A folder
of PaddleOCR-VL has the architecture `"PaddleOCR-VL"`, its input of any `height` (0), and as its `alphabet` the text of each of
its tokens. A folder of a PyLaia model, or an ONNX file Seshat saved one to, has the architecture `"LaiaCRNN"`, and one of Achim
Rabus's CRNNs `"CRNN"`, its input
grey, as high as its convolutions take it (0 for a folder whose sequencer pools the height), and as its `alphabet` the
text of each of its labels after the blank.
"""
function model_specification(path::AbstractString)
	endswith(lowercase(path), ".traineddata") && return tesseract_file_specification(path)
	(is_pylaia_folder(path) || is_pylaia_onnx(path)) && return pylaia_specification(path)
	is_crnn_folder(path) && return crnn_specification(path)
	(is_trocr_folder(path) || is_ndlkotenocr_folder(path)) && return trocr_specification(path)
	is_paddleocrvl_folder(path) && return paddleocrvl_specification(path)
	is_paddleocrvl_adapter_folder(path) && return paddleocrvl_specification(model_path(:paddleocr_vl))
	isdir(path) && is_doclayout_folder(path) && return doclayout_specification(path)
	basename(path) == "model.safetensors" && is_doclayout_folder(dirname(abspath(path))) && return doclayout_specification(dirname(abspath(path)))
	isdir(path) && is_paddledet_folder(path) && return paddledet_specification(path)
	basename(path) == "model.safetensors" && is_paddledet_folder(dirname(abspath(path))) && return paddledet_specification(dirname(abspath(path)))
	paddleocr_source(path) === nothing || return paddleocr_specification(path)
	isdir(path) && return parseq_specification(path)
	endswith(lowercase(path), ".onnx") && return rtmdet_specification(path)
	bytes = read(path)
	if is_safetensors(bytes)
		metadata, _ = read_safetensors(bytes, path)
		models = JSON.parse(get(metadata, "kraken_meta", "{}"))
		tasks = [task for (_, m) in models for task in something(get(m, "_tasks", nothing), Any[])]
		task = "recognition" in tasks ? "recognition" : "segmentation" in tasks ? "segmentation" : error("$(path) holds no model in Kraken's format.")
		_, kraken = kraken_model(metadata, path, task; kinds = ("TorchVGSLModel", "PPOCRv6Model"))
		ppocr = get(kraken, "_model", nothing) == "PPOCRv6Model"
		architecture = ppocr ? "PP-OCRv6 [$(uppercasefirst(String(get(kraken, "variant", "medium"))))]" : "VGSL"
		vgsl = ppocr ? "" : String(kraken["vgsl"])
		codec = task == "recognition" && haskey(kraken, "codec") ? json_value(kraken["codec"]) : nothing
		mapping = task == "segmentation" ? json_value(get(kraken, "class_mapping", Dict())) : nothing
		parameters = json_value(get(kraken, "hyper_params", Dict()))
		meta = kraken
	else
		user, meta, _, _ = read_kraken_file(path)
		task = get(meta, "model_type", "recognition") in ("segmentation", ["segmentation"]) ? "segmentation" : "recognition"
		architecture, ppocr = "VGSL", false
		vgsl = String(user["vgsl"])
		codec = task == "recognition" && haskey(user, "codec") ? JSON.parse(user["codec"]) : nothing
		mapping = task == "segmentation" ? json_value(get(meta, "class_mapping", Dict())) : nothing
		parameters = get(meta, "hyper_params", Dict())
	end
	form = task == "recognition" && parameters isa AbstractDict ? get(parameters, "normalization", nothing) : nothing
	normalisation = form isa AbstractString && !isempty(form) ? Symbol(form) : nothing
	# PP-OCRv6 reads each line in colour, at the height its metadata gives
	height, _, channels = ppocr ? (Int(get(meta, "height", 96)), 0, 3) : input_shape(vgsl, path)
	spec = strip(vgsl)
	blocks = ppocr ? SubString{String}[] : split(spec[2:end - 1], ' '; keepempty = false)[2:end]
	alphabet = String[]
	if codec !== nothing
		labels = fill("", maximum(maximum, values(codec)) + 1)
		for (code, label) in codec
			labels[first(label) + 1] = code
		end
		alphabet = labels[2:end]
	end
	classes = mapping === nothing ? Dict{String, Vector{String}}() :
		Dict{String, Vector{String}}(String(group) => sort!([String(k) for k in keys(names)]) for (group, names) in mapping)
	class_mapping = mapping === nothing ? Dict{String, Dict{String, Int}}() :
		Dict{String, Dict{String, Int}}(String(group) => Dict{String, Int}(String(k) => Int(v) for (k, v) in names) for (group, names) in mapping)
	topline = task == "segmentation" ? get(meta, "topline", false) : nothing
	bounding = task == "segmentation" ? get(meta, "bounding_regions", nothing) : nothing
	bounding_regions = bounding === nothing ? String[] : String.(json_value(bounding))
	return (task = task, architecture = architecture, vgsl = vgsl, height = height, channels = channels, layers = vgsl_layer.(blocks), alphabet = alphabet,
		normalisation = normalisation, classes = classes, class_mapping = class_mapping, topline = topline, bounding_regions = bounding_regions,
		widths = Int[])
end

model_specification(name::Symbol) = model_specification(model_path(name))
