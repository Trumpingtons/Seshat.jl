# The checks of a model before it is used: its weights against a VGSL specification, layer by layer; a recognition
# model's alphabet against its output layer, and against the characters of a text; a segmentation model's kinds of
# object against the maps of its output; and the entries of its metadata worth reading.

# The shapes of the weights of a layer, in their order; none for a layer without weights
weight_shapes(layer::Convolution) = [collect(size(layer.weight)), collect(size(layer.bias))]
weight_shapes(layer::GroupNorm) = [collect(size(layer.weight)), collect(size(layer.bias))]
weight_shapes(layer::Linear) = [collect(size(layer.weight)), collect(size(layer.bias))]
weight_shapes(layer::BidirectionalLSTM) = [collect(size(array)) for direction in (layer.forward, layer.backward)
	for array in (direction.input, direction.recurrent, direction.bias)]
weight_shapes(layer) = Vector{Int}[]

# A VGSL specification without the names of its layers ({C_0}...) and with single spaces, so that one written by hand
# is the same as a model's own when it describes the same network
vgsl_unnamed(vgsl::AbstractString) = join(split(replace(strip(vgsl), r"\{[^}]*\}" => "")), ' ')

# The blocks of a VGSL specification after its input, as text
vgsl_block_texts(vgsl::AbstractString) = split(strip(vgsl)[2:end - 1], ' '; keepempty = false)[2:end]

"""
	check_model(model, vgsl = model.vgsl; text = nothing, source = nothing, architecture = nothing) -> NamedTuple

Check the recognition or segmentation model `model`, loaded with [`load_model`](@ref) or [`load_segmenter`](@ref),
before it is used:

- `architecture`: its weights against the network of the VGSL specification `vgsl`, by default its own, layer by layer:
  each layer's block of the specification (`expected`) and of the model (`found`), what it computes, the shapes of its
  weights in each, and whether they `match`, of the same kind, computing the same and with weights of the same shapes;
  the input's height and channels first. `architecture_matches` is whether every layer matches.
- for a recognition model, `labels`, the number of characters of its alphabet, `outputs`, the units of its output
  layer, and `alphabet_matches`, whether each unit has one character and one only, the first, unit 0, being the blank:
  `blank_free`, whether no character is given unit 0, `unlabelled`, the units from 1 with no character, and `beyond`,
  the units the alphabet names beyond the last of the output layer ([`load_model`](@ref) refuses two characters given
  one unit); for a segmentation model, `classes`, the channels its kinds of object are mapped to, `outputs`, the maps of its output, and
  `classes_match`, whether those channels are 0 to `outputs - 1`, each once.
- `normalisation`: the Unicode normalisation form of its alphabet (`:NFD`, `:NFC`...), or `nothing`.
- `coverage`, with `text` given, for a recognition model: the characters of `text` counted in that form (NFD when the
  model names none) with [`count_characters`](@ref), and those the alphabet lacks, with their counts and their share
  of the text; otherwise `nothing`.
- `metadata`: the entries of its metadata worth reading, as pairs of a key and a value.
- `source`: the file its weights were loaded from, as given, which may be another than that of the architecture
  checked against, as a model fine-tuned from it with [`fine_tune`](@ref) is; or `nothing`.
- `same_file`: whether the weights and the architecture come from one file, `source` the file `architecture` that
  `vgsl` was read from and `vgsl` that file's own: the checks of the weights against the architecture then hold by
  construction, and [`show_checks`](@ref) says so in their place; the alphabet or the kinds of object against the
  output, both read from the file of the weights, are checked all the same.
- `expected_layers` and `expected_input`: the layers of the network of `vgsl`, built without weights, as
  [`write_vgsl_summary`](@ref) describes them, and its input, for a drawing of the two networks side by side.

[`show_checks`](@ref) prints them; [`write_model_summary`](@ref) writes them with `checks`.

```julia
model = load_model(:catmus_medieval)
checks = check_model(model; text = transcription_text("ground_truth"), source = model_path(:catmus_medieval))
show_checks(checks)
```
"""
function check_model(model::Union{LineRecogniser, BaselineSegmenter}, vgsl::AbstractString = model.vgsl; text::Union{AbstractString, Nothing} = nothing,
		source::Union{AbstractString, Nothing} = nothing, architecture::Union{AbstractString, Nothing} = nothing)
	described = "the VGSL specification checked"
	spec = String(strip(vgsl))
	given_height, _, channels = input_shape(spec, described)
	segmentation = model isa BaselineSegmenter
	expected = vgsl_network(vgsl_blocks(spec, described), channels, given_height > 0 ? given_height : 120, segmentation ? 64 : 512, described)
	expected_blocks, found_blocks = vgsl_block_texts(spec), vgsl_block_texts(model.vgsl)
	input_matches = given_height == model.height && channels == model.channels
	layers = Any[(index = 0, expected = "$(given_height) pixels high, $(channels) channels", found = "$(model.height) pixels high, $(model.channels) channels",
		layer = "Input", expected_weights = Vector{Int}[], found_weights = Vector{Int}[], matches = input_matches)]
	for index in 1:max(length(expected), length(model.layers))
		e = get(expected, index, nothing)
		f = get(model.layers, index, nothing)
		matches = e !== nothing && f !== nothing && typeof(e) == typeof(f) && weight_shapes(e) == weight_shapes(f) && layer_summary(e) == layer_summary(f)
		block = index <= length(found_blocks) ? found_blocks[index] : expected_blocks[index]
		push!(layers, (index = index, expected = index <= length(expected_blocks) ? String(expected_blocks[index]) : "",
			found = index <= length(found_blocks) ? String(found_blocks[index]) : "", layer = vgsl_layer(block).layer,
			expected_weights = e === nothing ? Vector{Int}[] : weight_shapes(e), found_weights = f === nothing ? Vector{Int}[] : weight_shapes(f),
			matches = matches))
	end
	outputs = segmentation ? size(model.layers[end].weight, 4) : size(model.layers[end].weight, 1)
	same_file = source !== nothing && architecture !== nothing && isfile(source) && isfile(architecture) &&
		Base.samefile(source, architecture) && vgsl_unnamed(spec) == vgsl_unnamed(model.vgsl)
	run_height = given_height > 0 ? given_height : 120
	expected_layers = layers_summary(expected, run_height, channels, segmentation ? 64 : 512)
	normalisation = segmentation ? nothing : default_normalisation(model)
	coverage = nothing
	if !segmentation && text !== nothing
		form = something(normalisation, :NFD)
		wanted = count_characters(text, form)
		labels = Set(model.codec)
		lacking = filter(((character, _),) -> !(string(character) in labels), wanted)
		coverage = (form = form, characters = length(wanted), lacking = lacking,
			share = isempty(wanted) ? 0.0 : sum(last, lacking; init = 0) / sum(last, wanted))
	end
	common = (architecture = layers, architecture_matches = all(layer -> layer.matches, layers), outputs = outputs,
		normalisation = normalisation, coverage = coverage, metadata = metadata_entries(model),
		source = source === nothing ? nothing : String(source), same_file = same_file, expected_layers = expected_layers,
		expected_input = (height = given_height, channels = channels))
	if segmentation
		channels_mapped = sort!([channel for group in values(model.class_mapping) for channel in values(group)])
		return (; common..., task = "segmentation", classes = length(channels_mapped), classes_match = channels_mapped == collect(0:outputs - 1))
	end
	# One character for each unit of the output layer but the blank's: unit 0 left to the blank, every other unit given
	# a character, and none named beyond the last
	codec = model.codec
	blank_free = isempty(codec[1])
	unlabelled = [unit for unit in 1:outputs - 1 if unit + 1 > length(codec) || isempty(codec[unit + 1])]
	beyond = [unit for unit in outputs:length(codec) - 1 if !isempty(codec[unit + 1])]
	(; common..., task = "recognition", labels = count(!isempty, codec), alphabet_matches = blank_free && isempty(unlabelled) && isempty(beyond),
		blank_free = blank_free, unlabelled = unlabelled, beyond = beyond)
end

# The entries of a model's metadata worth reading, those it has, as pairs of a key and a value: for a recognition model
# its normalisation form, whether runs of whitespace are made one space, the kind of line it reads, its colour mode and
# its best accuracy on the validation lines (from Kraken's accuracy, or the metrics fine_tune writes) with the number of
# checkpoints it was measured at; for a segmentation model
# whether it finds baselines or toplines and its colour mode
function metadata_entries(model::Union{LineRecogniser, BaselineSegmenter})
	metadata = model.metadata
	entries = Pair{String, Any}[]
	parameters = json_value(get(metadata, "hyper_params", Dict{String, Any}()))
	if model isa LineRecogniser
		push!(entries, "normalization" => string(something(default_normalisation(model), "none")))
		parameters isa AbstractDict && haskey(parameters, "normalize_whitespace") && push!(entries, "normalize_whitespace" => parameters["normalize_whitespace"])
		seg_type = get(metadata, "seg_type", nothing)
		seg_type isa AbstractString && push!(entries, "seg_type" => seg_type)
	else
		push!(entries, "topline" => model.topline)
	end
	mode = get(metadata, "one_channel_mode", nothing)
	mode isa AbstractString && push!(entries, "one_channel_mode" => mode)
	training = training_measures(metadata)
	if training.best_accuracy !== nothing
		push!(entries, "best_accuracy" => training.best_accuracy)
		push!(entries, "checkpoints" => training.checkpoints)
	end
	entries
end

"""
	show_checks([io,] checks)

Print the checks of [`check_model`](@ref): the file the weights were loaded from; whether the weights match the
architecture and the layers that do not, or, when the weights and the architecture come from the same file, that
there is nothing to check of the one against the other; the model's character set (its alphabet) or its kinds of object
against the output layer, a check of the file of the weights alone; the characters of the text the character set holds
and those it lacks; and the entries of the metadata that describe how the model reads, its accuracy in training left
out, a measure of its validation lines and not of the text it reads.
"""
function show_checks(io::IO, checks)
	mark(ok) = ok ? "✓" : "✗"
	checks.source === nothing || println(io, "  Parameter weights from ", checks.source)
	if checks.same_file
		println(io, "  The architecture and the weights come from the same file: nothing to check of the one against the other.")
		show_output(io, checks)
		show_coverage(io, checks)
		show_metadata(io, checks)
		return nothing
	end
	network = haskey(checks, :network) ? checks.network : "the VGSL specification"
	unit = haskey(checks, :unit) ? checks.unit : "layer"
	println(io, mark(checks.architecture_matches), " Architecture: ", checks.architecture_matches ? "the weights match $(network), $(unit) by $(unit)" :
		(n = count(layer -> !layer.matches, checks.architecture); "the weights do not match $(network) in $(n) $(unit)$(n == 1 ? "" : "s")"))
	for layer in checks.architecture
		layer.matches && continue
		if unit == "tensor"
			println(io, "    ", layer.layer, ": ", isempty(layer.found) ? "not in the file" : isempty(layer.expected) ?
				"$(layer.found) in the file, not in the network" : "$(layer.found) in the file, $(layer.expected) in the network")
			continue
		end
		println(io, "    ", layer.index == 0 ? "Input" : "Layer $(layer.index)", ": specification ", isempty(layer.expected) ? "none" : layer.expected,
			", model ", isempty(layer.found) ? "none" : layer.found, layer.expected_weights == layer.found_weights ? "" :
			"; weights $(join(join.(layer.expected_weights, "×"), ", ")) against $(join(join.(layer.found_weights, "×"), ", "))")
	end
	show_output(io, checks)
	show_coverage(io, checks)
	show_metadata(io, checks)
	nothing
end

# The characters of the text the model's character set holds, and those it lacks
function show_coverage(io::IO, checks)
	coverage = checks.coverage
	if coverage !== nothing
		covered = coverage.characters - length(coverage.lacking)
		println(io, isempty(coverage.lacking) ? "✓" : "⚠", " Coverage: the character set holds ", covered, " of the ", coverage.characters,
			" characters of the text, ", coverage.form === nothing ? "as written" : "in $(coverage.form)", isempty(coverage.lacking) ? "" : string(", lacking ", round(100coverage.share; digits = 1), "% of the text:"))
		for (character, count) in coverage.lacking
			println(io, "    ", character, "  ", code_point(character), "  ", count)
		end
	end
	nothing
end

# The entries of the metadata worth reading, in words, but for the model's accuracy in training, measured on its
# validation lines: write_model_summary keeps it
function show_metadata(io::IO, checks)
	for (key, value) in checks.metadata
		key in ("best_accuracy", "checkpoints") && continue
		println(io, "  ", get(METADATA_NAMES, key, key), ": ", check_metadata_text(key, value))
	end
	nothing
end

# The entries of the metadata in words, and their values
const METADATA_NAMES = Dict("normalization" => "Normalisation form", "normalize_whitespace" => "Runs of whitespace made one space",
	"seg_type" => "Lines read", "one_channel_mode" => "Colour mode", "best_accuracy" => "Best accuracy on the validation lines",
	"checkpoints" => "Checkpoints of the training", "topline" => "Lines found", "variant" => "Size",
	"input_side" => "Page scaled to a square of (pixels)", "strides" => "Strides of the scales", "threshold" => "Score of a line kept, above",
	"grow" => "Height added to a line above and below", "selection" => "Selection of the boxes", "queries" => "Queries",
	"layout_threshold" => "Score of a region kept, above", "layout_nms" => "Non-maximum suppression",
	"layout_unclip_ratio" => "Boxes widened by (width, height)", "layout_merge_bboxes_mode" => "Regions within others",
	"layout_shape_mode" => "Shape of the regions", "filter_overlap_boxes" => "Overlapping regions dropped",
	"skip_order_labels" => "Kinds of region outside the reading order")
function check_metadata_text(key::AbstractString, value)
	key == "normalization" && return value == "none" ? "none named (NFD assumed)" :
		value == "as written" ? "none, the characters as written" : string(value)
	key == "best_accuracy" && return string(round(100value; digits = 2), "%")
	key == "topline" && return value ? "toplines" : "baselines"
	key == "one_channel_mode" && return get(Dict("L" => "greyscale (L)", "1" => "black and white (1)", "RGB" => "colour (RGB)"), value, string(value))
	value isa Bool && return value ? "yes" : "no"
	value === nothing && return "none"
	value isa AbstractVector && return join(value, ", ")
	key == "layout_merge_bboxes_mode" && value isa AbstractDict &&
		return join(["$(k): $(v)" for (k, v) in sort!(collect(value); by = first)], ", ")
	string(value)
end
show_checks(checks) = show_checks(stdout, checks)

# What the first output of a recognition model stands for: the blank of CTC, or the end of the line for PARSeq
first_output(checks) = haskey(checks, :first_output) ? checks.first_output : "the blank"

# The character set or the kinds of object against the output layer, both read from the file of the weights
function show_output(io::IO, checks)
	mark(ok) = ok ? "✓" : "✗"
	if checks.task == "recognition"
		println(io, mark(checks.alphabet_matches), " Character set: ", checks.alphabet_matches ?
			"one character for each of the $(checks.outputs - 1) units of the output layer, and $(first_output(checks))" :
			"$(checks.labels) characters for the $(checks.outputs - 1) units of the output layer besides that of $(first_output(checks))")
		checks.blank_free || println(io, "    Unit 0, that of $(first_output(checks)), is given a character")
		isempty(checks.unlabelled) || println(io, "    Units with no character: ", join(checks.unlabelled, ", "))
		isempty(checks.beyond) || println(io, "    Units named beyond the last of the output layer: ", join(checks.beyond, ", "))
	else
		maps = haskey(checks, :output_kind) ? checks.output_kind : "maps of the output"
		println(io, mark(checks.classes_match), " Kinds of object: ", checks.classes, checks.classes == 1 ? " channel " : " channels ",
			checks.classes_match ? (checks.classes == 1 ? "matches" : "match") : (checks.classes == 1 ? "does not match" : "do not match"),
			" the ", checks.outputs, " ", maps)
	end
end

# The checks as write_model_summary writes them, for a reader that does not run Julia
function checks_summary(checks)
	layers = [Dict{String, Any}("index" => layer.index, "layer" => layer.layer, "expected" => layer.expected, "found" => layer.found,
		"expected_weights" => layer.expected_weights, "found_weights" => layer.found_weights, "matches" => layer.matches) for layer in checks.architecture]
	summary = Dict{String, Any}("task" => checks.task, "architecture_matches" => checks.architecture_matches,
		"mismatches" => filter(layer -> !layer["matches"], layers), "compared" => layers, "layers" => length(layers) - 1, "outputs" => checks.outputs,
		"same_file" => checks.same_file, "expected_layers" => checks.expected_layers,
		"expected_input" => Dict("height" => checks.expected_input.height, "channels" => checks.expected_input.channels),
		"normalization" => checks.normalisation === nothing ? nothing : string(checks.normalisation), "source" => checks.source,
		"metadata" => [Dict{String, Any}("key" => key, "value" => value) for (key, value) in checks.metadata])
	if checks.task == "recognition"
		# what its first output stands for: the blank of CTC, or the end of the line of PARSeq
		summary["first_output"] = haskey(checks, :first_output) ? "end" : "blank"
		summary["labels"] = checks.labels
		summary["alphabet_matches"] = checks.alphabet_matches
		summary["blank_free"] = checks.blank_free
		summary["unlabelled"] = checks.unlabelled
		summary["beyond"] = checks.beyond
	else
		summary["classes"] = checks.classes
		summary["classes_match"] = checks.classes_match
	end
	coverage = checks.coverage
	summary["coverage"] = coverage === nothing ? nothing : Dict{String, Any}("form" => coverage.form === nothing ? "" : string(coverage.form), "characters" => coverage.characters,
		"share" => coverage.share, "lacking" => [Dict{String, Any}("text" => string(character), "codepoints" => [code_point(character)], "count" => count)
			for (character, count) in coverage.lacking])
	summary
end
