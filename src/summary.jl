# A description of a model in Kraken's format, for a reader that does not run Julia: its layers in their order, each with what it
# computes, its number of weights and the shape of what it gives; for a recognition model every label of its output with
# its text, its code points and its Unicode category, for a segmentation model every kind of object it finds.

"""
	write_model_summary(path, model; name = "", code = "", checks = nothing, source = nothing) -> path

Write to `path` a JSON description of the recognition model `model`: its VGSL specification, the height and channels of
the line image it reads, its layers in their order, and its alphabet, every label of its output; with `checks`, those
of [`check_model`](@ref), the layers that do not match listed and the characters the alphabet lacks. A layer gives its kind
(`convolution`, `groupnorm`, `maxpool`, `dropout`, `reshape`, `lstm` or `linear`), what it computes (the kernel and
filters of a convolution, the window of a pooling, the units of an LSTM...), its number of weights and the height and
channels of its output, and by how much it divides the width of the line. A label gives its number (0 is the blank),
its text, its code points, the Unicode category of its first character, and its kind: `blank`, `latin` (a letter of
a to z, upper or lower case), `letter` (any other letter), `mark` (a combining mark, written after the letter it
stands on), `digit` (a number of any script) or `sign` (punctuation, symbols and spaces). `metadata` has the entries of
its metadata worth reading, as [`check_model`](@ref) gives them, each a `key` and a `value`. `record` describes the model
in one row, for a table of models: see [`model_record`](@ref); with `source`, the path of the file its weights were
read from, it has the file's SHA-256 checksum, by which the same weights are known again. With `code`, a short code
given to the model, as Pollis shows it beside its name, the record has it too.

```julia
model = load_model(:catmus_medieval)
write_model_summary("catmus_medieval.model.json", model; name = "CATMuS Medieval 1.6.2", source = model_path(:catmus_medieval))
```
"""
function write_model_summary(path::AbstractString, model::LineRecogniser; name::AbstractString = "", code::AbstractString = "", checks = nothing,
		source::Union{Nothing, AbstractString} = nothing)
	summary = model_summary(model, name)
	summary["record"] = model_record(model; name, code, source, weights = summary["weights"])
	checks === nothing || (summary["checks"] = checks_summary(checks))
	write(path, JSON.json(summary))
	path
end

"""
	write_model_summary(path, segmenter; name = "", code = "", checks = nothing, source = nothing) -> path

Write to `path` a JSON description of the segmentation model `segmenter`, as for a recognition model, with its
`checks` when given, with `classes` in
place of the alphabet: every kind of object the model finds, with the channel of the network's output that maps it and
its group, `aux` (the starts and ends of the lines), `baselines` (a kind of line) or `regions` (a kind of region); and
whether its lines are toplines and the regions that bound the outlines of the lines; its `metadata`; and its `record`,
with the SHA-256 checksum of the file `source`. Its layers are run on a page of the height it scales pages to, so the
height of each layer's output is that of the page scaled, divided as the layers divide it.

```julia
segmenter = load_segmenter(:default_segmentation)
write_model_summary("default_segmentation.model.json", segmenter; name = "Default Segmentation Model",
	source = model_path(:default_segmentation))
```
"""
function write_model_summary(path::AbstractString, model::BaselineSegmenter; name::AbstractString = "", code::AbstractString = "", checks = nothing,
		source::Union{Nothing, AbstractString} = nothing)
	summary = model_summary(model, name)
	summary["record"] = model_record(model; name, code, source, weights = summary["weights"])
	checks === nothing || (summary["checks"] = checks_summary(checks))
	write(path, JSON.json(summary))
	path
end

"""
	write_vgsl_summary(path, vgsl; name = "") -> path

Write to `path` a JSON description of the network that the VGSL specification `vgsl` describes, as
`write_model_summary` describes a model's, but from the specification alone, without a model file: its layers in their
order, each with what it computes, its number of weights and the shape of its output, the network being built with
weights of zeros and run on an empty image; `model_type` is `"segmentation"` for a network whose output is maps of the
page (`O2l`), `"recognition"` otherwise; and `architecture_only` is `true`, with no alphabet nor kinds of object, which
come with the weights. An input of any height (0) is run 120 pixels high. A block of a kind Seshat does not
compute is an error that names it, so the description also checks that a model of this specification can be loaded.

```julia
write_vgsl_summary("architecture.json", "[1,120,0,1 Cr3,13,32 Mp2,2 S1(1x0)1,3 Lbx200 O1c100]"; name = "My Network")
```
"""
function write_vgsl_summary(path::AbstractString, vgsl::AbstractString; name::AbstractString = "")
	write(path, JSON.json(vgsl_summary(vgsl, name)))
	path
end

"""The description of the network of the VGSL specification `vgsl` that `write_vgsl_summary` writes, as a dictionary."""
function vgsl_summary(vgsl::AbstractString, name::AbstractString)
	source = "this network"
	given_height, _, channels = input_shape(strip(vgsl), source)
	height = given_height > 0 ? given_height : 120
	blocks = vgsl_blocks(vgsl, source)
	isempty(blocks) && error("The VGSL specification of $(source) has no layers after its input.")
	segmentation = blocks[end].kind === :output && blocks[end].parameters.dim == 2
	width = segmentation ? 64 : 512
	layers = layers_summary(vgsl_network(blocks, channels, height, width, source), height, channels, width)
	Dict("name" => name, "model_type" => segmentation ? "segmentation" : "recognition", "vgsl" => String(strip(vgsl)),
		"input" => Dict("height" => given_height, "channels" => channels), "layers" => layers,
		"weights" => sum(layer -> layer["weights"], layers; init = 0), "architecture_only" => true,
		"labels" => Dict{String, Any}[], "classes" => Dict{String, Any}[])
end

"""
The network of the VGSL blocks `blocks`, for an input of `channels` channels, with weights of zeros: each layer built
as `load_model` and `load_segmenter` build it, its input channels those of the layer before it, found by running an
empty image `height` by `width` through the layers built so far.
"""
function vgsl_network(blocks::Vector{VGSLBlock}, channels::Int, height::Int, width::Int, source::AbstractString)
	layers = Any[]
	x = zeros(Float32, width, height, channels, 1)
	# whether the channels are last at this point, as after an LSTM along the height (see safetensors_layers)
	channels_last = false
	for block in blocks
		vgsl_computed(block) || error("The block $(block.name) of the VGSL specification of $(source) is of a kind Seshat does not compute.")
		p = block.parameters
		in = size(x, 3)
		layer = if block.kind === :conv
			(kh, kw), (sh, sw) = p.kernel, p.stride
			Convolution(zeros(Float32, kw, kh, in, p.out), zeros(Float32, p.out), ((kw - 1) ÷ 2, (kh - 1) ÷ 2), (sw, sh), CONV_ACTIVATIONS[p.activation])
		elseif block.kind === :output && p.dim == 2
			# maps of the page: a 1 × 1 convolution with a sigmoid
			Convolution(zeros(Float32, 1, 1, in, p.out), zeros(Float32, p.out), (0, 0), (1, 1), :sigmoid)
		elseif block.kind === :output
			channels_last = false
			Linear(zeros(Float32, p.out, in), zeros(Float32, p.out))
		elseif block.kind === :maxpool
			(kh, kw), (sh, sw) = p.kernel, p.stride
			MaxPool((kw, kh), (sw, sh))
		elseif block.kind === :reshape
			channels_last = false
			Reshape(p.src_dim, p.part_a, p.part_b, p.high, p.low)
		elseif block.kind === :groupnorm
			in % p.groups == 0 || error("The block $(block.name) of the VGSL specification of $(source) makes $(p.groups) groups of $(in) channels, which they do not divide.")
			GroupNorm(p.groups, ones(Float32, in), zeros(Float32, in), channels_last)
		elseif block.kind === :dropout
			Dropout(p.p, p.dim)
		else
			h = p.hidden
			direction() = LSTMDirection(zeros(Float32, 4h, in), zeros(Float32, 4h, h), zeros(Float32, 4h))
			channels_last = p.vertical
			BidirectionalLSTM(direction(), direction(), p.vertical)
		end
		x = layer(x)
		push!(layers, layer)
	end
	layers
end

"""The description of `model` that `write_model_summary` writes, as a dictionary."""
function model_summary(model::LineRecogniser, name::AbstractString)
	layers = layers_summary(model.layers, model.height, model.channels, 512)
	labels = [label_summary(index - 1, text) for (index, text) in enumerate(model.codec)]
	Dict("name" => name, "model_type" => "recognition", "vgsl" => model.vgsl,
		"input" => Dict("height" => model.height, "channels" => model.channels),
		"layers" => layers, "weights" => sum(layer -> layer["weights"], layers; init = 0), "labels" => labels,
		"metadata" => metadata_summary(model), "tensors" => tensors_summary(model))
end

function model_summary(model::BaselineSegmenter, name::AbstractString)
	layers = layers_summary(model.layers, model.height, model.channels, 64)
	classes = [Dict("group" => group, "name" => class, "channel" => channel)
		for group in ("aux", "baselines", "regions") if haskey(model.class_mapping, group)
		for (class, channel) in model.class_mapping[group]]
	sort!(classes; by = class -> class["channel"])
	Dict("name" => name, "model_type" => "segmentation", "vgsl" => model.vgsl,
		"input" => Dict("height" => model.height, "channels" => model.channels),
		"layers" => layers, "weights" => sum(layer -> layer["weights"], layers; init = 0), "classes" => classes,
		"topline" => model.topline, "bounding_regions" => model.bounding_regions, "metadata" => metadata_summary(model),
		"tensors" => tensors_summary(model))
end

"""
	weight_tensors(model) -> Vector{NamedTuple}

The weights of the recognition or segmentation model `model` as the tensors of its file, layer by layer in the order of
its network: each with its `name`, as Kraken names it (without the prefix of the model), its `shape`, in PyTorch's
layout, its `dtype`, `"F32"` (32-bit floating point numbers, as both Kraken's file formats keep them), and its `count`
of numbers. A layer without weights (a pooling, a reshape, a dropout) has none.

```julia
model = load_model(:catmus_medieval)
foreach(t -> println(rpad(t.name, 36), join(t.shape, " × ")), weight_tensors(model))
```
"""
function weight_tensors(model::Union{LineRecogniser, BaselineSegmenter})
	tensors = NamedTuple{(:name, :shape, :dtype, :count), Tuple{String, Vector{Int}, String, Int}}[]
	add(name, shape) = push!(tensors, (name = name, shape = collect(Int, shape), dtype = "F32", count = prod(shape)))
	for (block, layer) in zip(vgsl_blocks(model.vgsl, "the model"), model.layers)
		prefix = "nn.$(block.name)"
		if layer isa Convolution
			kw, kh, in, out = size(layer.weight)
			add("$(prefix).co.weight", (out, in, kh, kw))
			add("$(prefix).co.bias", (out,))
		elseif layer isa Linear
			add("$(prefix).lin.weight", size(layer.weight))
			add("$(prefix).lin.bias", (length(layer.bias),))
		elseif layer isa GroupNorm
			add("$(prefix).layer.weight", (length(layer.weight),))
			add("$(prefix).layer.bias", (length(layer.bias),))
		elseif layer isa BidirectionalLSTM
			for (reverse, direction) in ((false, layer.forward), (true, layer.backward))
				s = reverse ? "_reverse" : ""
				add("$(prefix).layer.weight_ih_l0$(s)", size(direction.input))
				add("$(prefix).layer.weight_hh_l0$(s)", size(direction.recurrent))
				ih_name, hh_name = lstm_bias_names(block.name, reverse)
				add(ih_name, (length(direction.bias),))
				add(hh_name, (length(direction.bias),))
			end
		end
	end
	tensors
end

# The tensors of a model, for a reader that does not run Julia
tensors_summary(model) = [Dict{String, Any}("name" => t.name, "shape" => t.shape, "dtype" => t.dtype, "count" => t.count) for t in weight_tensors(model)]

"""
	write_rules_summary(path, file; name = "") -> path

Write to `path` a JSON description of what the model saved at `file` takes and gives, read from the file without loading
its weights (see [`model_specification`](@ref)): its `model_type`; its `input`, the `height` it scales a page or a line
to and its `channels` (3 for colour, 1 for shades of grey); and its output: for a recognition model its `labels`, every
label of its output with its text, as [`write_model_summary`](@ref) gives them, the blank first, and its `normalization`,
the Unicode form its alphabet is written in; for a segmentation model its `classes`, every kind of object it finds with
the channel of the output that maps it, and `topline` and `bounding_regions`, how it traces its lines; for an RTMDet
network, the `side` of the square it scales a page to, its kinds of object in the group `boxes`, and `lines`,
`"boxes"`, as it finds each line as a box; for PaddlePaddle's PP-OCRv6 detection model, the `multiple` its page's
sides are rounded to, the `shortest` and `longest` they may be, and `lines`, `"boxes"`; for PP-DocLayoutV4, the `side`
of the square it scales a page to, its kinds of region in the group `regions`, and `regions`, `"quadrilaterals"`.

```julia
write_rules_summary("recognition.rules.json", model_path(:catmus_medieval); name = "CATMuS Medieval 1.6.2")
```
"""
function write_rules_summary(path::AbstractString, file::AbstractString; name::AbstractString = "")
	spec = model_specification(file)
	segmentation = spec.task == "segmentation"
	labels = segmentation ? Dict{String, Any}[] : spec.architecture == "PARSeq" ? parseq_label_summaries(spec.alphabet) :
		spec.architecture == "Tesseract" ? tesseract_label_summaries(spec.labels) :
		[label_summary(index - 1, text) for (index, text) in enumerate(["", spec.alphabet...])]
	classes = [Dict{String, Any}("group" => group, "name" => class, "channel" => channel)
		for group in ("aux", "baselines", "regions", "boxes") if haskey(spec.class_mapping, group)
		for (class, channel) in spec.class_mapping[group]]
	sort!(classes; by = class -> class["channel"])
	rtmdet = spec.architecture == "RTMDet"
	# PP-DocLayoutV4, which finds regions, each a quadrilateral, and no lines
	doclayout = spec.architecture == "PP-DocLayoutV4"
	# PaddlePaddle's PP-OCRv6 detection model, which keeps a page at its size, its sides rounded to a multiple
	paddledet = segmentation && hasproperty(spec, :multiple)
	summary = Dict{String, Any}("name" => name, "model_type" => spec.task, "vgsl" => isempty(spec.vgsl) ? nothing : spec.vgsl,
		"architecture" => spec.architecture,
		"input" => rtmdet || doclayout ? Dict("height" => spec.height, "channels" => spec.channels, "side" => spec.side) :
			paddledet ? Dict("height" => nothing, "channels" => spec.channels, "multiple" => spec.multiple, "shortest" => spec.shortest,
				"longest" => spec.longest) :
			isempty(spec.widths) ? Dict("height" => spec.height, "channels" => spec.channels) :
			Dict("height" => spec.height, "channels" => spec.channels, "widths" => spec.widths), "labels" => labels, "classes" => classes,
		"normalization" => spec.normalisation === nothing ? nothing : string(spec.normalisation))
	spec.architecture == "Tesseract" && (summary["blank"] = spec.blank)
	if segmentation
		summary["topline"] = spec.topline
		summary["bounding_regions"] = spec.bounding_regions
		(rtmdet || paddledet) && (summary["lines"] = "boxes")
		doclayout && (summary["regions"] = "quadrilaterals")
	end
	write(path, JSON.json(summary))
	path
end

# The entries of a model's metadata worth reading, as check_model gives them, for a reader that does not run Julia
metadata_summary(model) = [Dict{String, Any}("key" => key, "value" => value) for (key, value) in metadata_entries(model)]

"""
	model_record(model; name = "", code = "", source = nothing, weights = nothing) -> Dict

`model`, a recognition or segmentation model, in one row of a table of models, every entry of its metadata kept, an
entry it lacks `nothing`:

- where it comes from: `label`, a short name, `catmus-medieval-1.6.2` for CATMuS Medieval, `catmus-medieval-1.6.2:czech`
  for a model fine-tuned from it with the label `czech`, else the name of its file without its extension, else `name`;
  `name`, the name given; `code`, the short code given to tell it apart from other models, as `IBNQ`, or `nothing`;
  `file`, the path `source`; `sha256`, the SHA-256 checksum of that file; `base_model`, the
  label of the model it was fine-tuned from; `languages` and `training_data`, the languages and the transcribed lines it
  was trained on; and `references`, the keys of the works that describe it, in the Pollis library of references,
  separated by `; `; for a model of several files in a folder, as NDLOCR-Lite's, the folder and the checksum of the
  checksums of its files (`folder_sha256`). A published model Seshat installs (`model_path`) is known by its checksum; a model saved after
  [`fine_tune`](@ref) by the entry `seshat` of its metadata; another file says none of these;
- its network: `vgsl`, its VGSL specification, the layers it is built of, and `architecture`, `VGSL`; or, for a
  network of another kind, its name, as PP-OCRv6 [Medium], and no `vgsl`;
- how it reads: `model_type`; for a recognition model `normalization` (the Unicode normalisation form of its texts),
  `normalize_whitespace`, `seg_type` (the kind of line it reads) and `labels` (the labels of its output, the blank left
  out); for a segmentation model `topline` (whether it finds toplines, `nothing` for an RTMDet network, which finds
  boxes) and `kinds` (the kinds of line and region it finds); `one_channel_mode` (its colour mode), `legacy_polygons` and `weights`, the number of its weights;
- its training: `best_accuracy` and `best_word_accuracy`, the best character and word accuracies on the lines set aside
  to check it, `checkpoints`, the times they were measured, `last_train_loss`, the loss on the training lines at the
  last of them, and `hyper_params`, every setting of its training as its metadata keeps it.
"""
function model_record(model::Union{AbstractRecogniser, AbstractSegmenter}; name::AbstractString = "",
		code::AbstractString = "", source::Union{Nothing, AbstractString} = nothing, weights = nothing)
	metadata = record_metadata(model)
	sha = source === nothing ? "" : isdir(source) ? folder_sha256(source) : bytes2hex(open(SHA.sha256, source))
	origin = model_origin(metadata, sha)
	label = !isempty(origin.label) ? origin.label : source !== nothing ? first(splitext(basename(source))) : name
	parameters = json_value(get(metadata, "hyper_params", nothing))
	training = training_measures(metadata)
	text(key) = (value = get(metadata, key, nothing); value isa AbstractString ? value : nothing)
	flag(key) = (value = get(metadata, key, nothing); value isa Bool ? value : nothing)
	record = Dict{String, Any}("label" => label, "name" => name, "code" => blank_nothing(String(strip(code))), "file" => source, "sha256" => isempty(sha) ? nothing : sha,
		"base_model" => blank_nothing(origin.base_model), "languages" => blank_nothing(origin.languages),
		"training_data" => blank_nothing(origin.training_data),
		"references" => isempty(origin.references) ? nothing : join(origin.references, "; "),
		"model_type" => model isa AbstractRecogniser ? "recognition" : "segmentation",
		"vgsl" => model_vgsl(model), "architecture" => model_architecture(model), "one_channel_mode" => text("one_channel_mode"), "legacy_polygons" => flag("legacy_polygons"),
		"weights" => weights,
		"best_accuracy" => training.best_accuracy, "best_word_accuracy" => training.best_word_accuracy,
		"checkpoints" => training.checkpoints, "last_train_loss" => training.last_train_loss,
		"hyper_params" => parameters isa AbstractDict ? parameters : nothing)
	if model isa AbstractRecogniser
		record["normalization"] = (form = default_normalisation(model); form === nothing ? nothing : string(form))
		record["normalize_whitespace"] = parameters isa AbstractDict ? get(parameters, "normalize_whitespace", nothing) : nothing
		record["seg_type"] = text("seg_type")
		record["labels"] = count(!isempty, labels(model))
	else
		record["topline"] = segmenter_topline(model)
		record["kinds"] = segmenter_kinds(model)
	end
	record
end

blank_nothing(text::AbstractString) = isempty(text) ? nothing : text

# The metadata of a model, which an RTMDet network's file does not have; whether a segmentation model finds toplines,
# and the kinds of line and region it finds
record_metadata(model) = model.metadata
segmenter_topline(model::BaselineSegmenter) = model.topline
segmenter_kinds(model::BaselineSegmenter) = join([class for group in ("baselines", "regions") if haskey(model.class_mapping, group)
	for class in sort!(collect(keys(model.class_mapping[group])))], ", ")

# The VGSL specification of a model's network, and the name of its network: VGSL for a model of Kraken's VGSL format
model_vgsl(model) = model.vgsl
model_architecture(model) = "VGSL"

# Where a model comes from: the entry `seshat` of its metadata, which fine_tune writes, else the published model whose
# file has the SHA-256 checksum `sha`, else nothing known
function model_origin(metadata::AbstractDict, sha::AbstractString)
	own = get(metadata, "seshat", nothing)
	own isa AbstractString && (own = JSON.parse(own))
	if own isa AbstractDict
		field(key) = (value = get(own, key, ""); value isa AbstractString ? value : "")
		references = get(own, "references", String[])
		return (label = field("label"), base_model = field("base_model"), languages = field("languages"),
			training_data = field("training_data"), references = String[string(r) for r in references if r isa AbstractString])
	end
	for published in values(MODELS)
		published.sha256 == sha && return (label = published.label, base_model = "", languages = published.languages,
			training_data = published.training_data, references = copy(published.references))
	end
	(label = "", base_model = "", languages = "", training_data = "", references = String[])
end

# The measures of a model's training in its metadata: the best character and word accuracies on the lines set aside,
# from `accuracy` (Kraken's) or the `metrics` of each checkpoint (Kraken's and fine_tune's), how many checkpoints, and
# the training loss at the last
function training_measures(metadata::AbstractDict)
	accuracy = json_value(get(metadata, "accuracy", Any[]))
	metrics = json_value(get(metadata, "metrics", Any[]))
	accuracy isa AbstractVector || (accuracy = Any[])
	metrics isa AbstractVector || (metrics = Any[])
	measured = [m[2] for m in metrics if m isa AbstractVector && length(m) >= 2 && m[2] isa AbstractDict]
	measure(key) = Float64[m[key] for m in measured if get(m, key, nothing) isa Real]
	characters = isempty(accuracy) ? measure("val_accuracy") : Float64[last(a) for a in accuracy if a isa AbstractVector && !isempty(a) && last(a) isa Real]
	words = measure("val_word_accuracy")
	loss = isempty(measured) ? nothing : get(measured[end], "train_loss", nothing)
	(best_accuracy = isempty(characters) ? nothing : maximum(characters), best_word_accuracy = isempty(words) ? nothing : maximum(words),
		checkpoints = max(length(accuracy), length(metrics)), last_train_loss = loss isa Real ? Float64(loss) : nothing)
end

# The layers of a network that reads images `height` high in `channels` channels, run on an empty image `width` wide
# (wide enough that the poolings and strides divide it exactly) for the shapes of their outputs
function layers_summary(network::AbstractVector, height::Int, channels::Int, width::Int)
	x = zeros(Float32, width, height, channels, 1)
	layers = Dict{String, Any}[]
	for layer in network
		x = layer(x)
		description = layer_summary(layer)
		description["output"] = Dict("height" => size(x, 2), "channels" => size(x, 3), "width_divisor" => max(1, round(Int, width / size(x, 1))))
		push!(layers, description)
	end
	layers
end

# What each kind of layer computes, and its number of weights; NNlib's (width, height) read as (height, width)
layer_summary(layer::Convolution) = Dict{String, Any}("kind" => "convolution", "kernel" => [size(layer.weight, 2), size(layer.weight, 1)],
	"filters" => size(layer.weight, 4), "stride" => [layer.stride[2], layer.stride[1]], "activation" => String(layer.activation),
	"weights" => length(layer.weight) + length(layer.bias))
layer_summary(layer::GroupNorm) = Dict{String, Any}("kind" => "groupnorm", "groups" => layer.groups, "weights" => length(layer.weight) + length(layer.bias))
layer_summary(layer::MaxPool) = Dict{String, Any}("kind" => "maxpool", "window" => [layer.window[2], layer.window[1]],
	"stride" => [layer.stride[2], layer.stride[1]], "weights" => 0)
layer_summary(layer::Dropout) = Dict{String, Any}("kind" => "dropout", "probability" => layer.p, "weights" => 0)
layer_summary(::Reshape) = Dict{String, Any}("kind" => "reshape", "weights" => 0)
layer_summary(layer::BidirectionalLSTM) = Dict{String, Any}("kind" => "lstm", "units" => minimum(size(layer.forward.recurrent)),
	"directions" => 2, "vertical" => layer.vertical,
	"weights" => sum(d -> length(d.input) + length(d.recurrent) + length(d.bias), (layer.forward, layer.backward)))
layer_summary(layer::Linear) = Dict{String, Any}("kind" => "linear", "outputs" => size(layer.weight, 1), "weights" => length(layer.weight) + length(layer.bias))
layer_summary(layer) = Dict{String, Any}("kind" => lowercase(string(nameof(typeof(layer)))), "weights" => 0)

"""The label `label` of an alphabet, whose text is `text` ("" for the blank)."""
function label_summary(label::Integer, text::AbstractString)
	codepoints = ["U+" * uppercase(string(UInt32(c); base = 16, pad = 4)) for c in text]
	isempty(text) && return Dict("label" => label, "text" => "", "codepoints" => codepoints, "category" => "", "kind" => "blank")
	first_character = first(text)
	category = Base.Unicode.category_abbrev(first_character)
	kind = all(c -> 'a' <= c <= 'z' || 'A' <= c <= 'Z', text) ? "latin" :
		startswith(category, 'L') ? "letter" :
		startswith(category, 'M') ? "mark" :
		startswith(category, 'N') ? "digit" : "sign"
	Dict("label" => label, "text" => text, "codepoints" => codepoints, "category" => Base.Unicode.category_string(first_character), "kind" => kind)
end
