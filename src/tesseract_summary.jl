# What a model of Tesseract is, for the Transcribe a Document panel's Steps 4.1 to 4.6, as for the other models Seshat runs: its
# specification read from its .traineddata file, its VGSL specification with its layers apart, the layers and tensors of
# its network, the character or mark each output stands for, its row of the table of models, and the checks of its weights.

const TESS_GATES = ("CI", "GI", "GF1", "GO", "GFS")

"""
	tesseract_vgsl(spec; outputs = nothing) -> String

The VGSL specification `spec` of a network of Tesseract, its layers apart, as Seshat and Kraken write VGSL: Tesseract
writes them joined, as `[1,48,0,1Ct3,3,16Mp3,3Lfys64Lfx96Lrx96Lfx192O1c1]`. With `outputs`, the outputs of its last
layer, which the specification gives as 1, the number Tesseract's training fills in from the characters of the model.

```julia
tesseract_vgsl("[1,48,0,1Ct3,3,16Mp3,3Lfys64Lfx96Lrx96Lfx192O1c1]"; outputs = 212)
# "[1,48,0,1 Ct3,3,16 Mp3,3 Lfys64 Lfx96 Lrx96 Lfx192 O1c212]"
```
"""
function tesseract_vgsl(spec::AbstractString; outputs::Union{Integer, Nothing} = nothing)
	text = replace(String(strip(spec)), r"(?<=\d)(?=[A-Z])" => " ")
	outputs === nothing ? text : replace(text, r"O1c\d+\]$" => "O1c$(outputs)]")
end

"""
	tesseract_layers(vgsl) -> Vector{Dict}

The layers of the network of Tesseract that the VGSL specification `vgsl` describes (joined as Tesseract writes it, or
apart), as Tesseract's NetworkBuilder builds them, each with what it is (`kind`: `convolution`, `maxpool`, `reshape`,
`lstm` or `linear`), its block of the specification (`vgsl`), its name in the model's file, its number of weights, the
shape of each of its weight matrices as Tesseract keeps it (`tensors`: outputs by inputs and a bias, the four gates
CI, GI, GF1 and GO of an LSTM apart), and the height, channels and width divisor of its output. A convolution
`C<y>,<x>,<d>` takes each point with its neighbours, `y` by `x`, and a fully connected layer gives `d` channels of
them; an LSTM's gates each take its input and its own output with a bias; a summarising LSTM along the height leaves a
height of 1. A block of another kind, as a two-dimensional LSTM, is an error that names it.
"""
function tesseract_layers(vgsl::AbstractString)
	spec = tesseract_vgsl(vgsl)
	(startswith(spec, "[") && endswith(spec, "]")) || throw(ArgumentError("$(repr(vgsl)) is not a VGSL specification of Tesseract, written in brackets."))
	blocks = split(spec[2:end - 1], ' '; keepempty = false)
	input = tryparse.(Int, split(first(blocks), ','))
	(length(input) == 4 && all(!isnothing, input)) || throw(ArgumentError("$(repr(vgsl)) does not begin with the shape of its input, as [1,48,0,1."))
	height, channels, divisor = input[2], input[4], 1
	layers = Dict{String, Any}[]
	output() = Dict("height" => height, "channels" => channels, "width_divisor" => divisor)
	for block in blocks[2:end]
		if (m = match(r"^C(?<nl>[tsrlm])(?<y>\d+),(?<x>\d+),(?<d>\d+)$", block)) !== nothing
			y, x, d = parse(Int, m[:y]), parse(Int, m[:x]), parse(Int, m[:d])
			inputs = channels * x * y
			channels = d
			push!(layers, Dict{String, Any}("kind" => "convolution", "vgsl" => String(block), "name" => "ConvNL", "kernel" => [y, x], "filters" => d,
				"stride" => [1, 1], "activation" => VGSL_ACTIVATIONS[m[:nl]], "tensors" => [("ConvNL", [d, inputs + 1])],
				"weights" => d * (inputs + 1), "output" => output()))
		elseif (m = match(r"^Mp(?<y>\d+),(?<x>\d+)$", block)) !== nothing
			y, x = parse(Int, m[:y]), parse(Int, m[:x])
			height ÷= y
			divisor *= x
			push!(layers, Dict{String, Any}("kind" => "maxpool", "vgsl" => String(block), "name" => "Maxpool", "window" => [y, x], "stride" => [y, x],
				"tensors" => Tuple{String, Vector{Int}}[], "weights" => 0, "output" => output()))
		elseif (m = match(r"^S(?<y>\d+),(?<x>\d+)$", block)) !== nothing
			y, x = parse(Int, m[:y]), parse(Int, m[:x])
			height ÷= y
			divisor *= x
			channels *= x * y
			push!(layers, Dict{String, Any}("kind" => "reshape", "vgsl" => String(block), "name" => "Reconfig", "tensors" => Tuple{String, Vector{Int}}[],
				"weights" => 0, "output" => output()))
		elseif (m = match(r"^L(?<dir>[frb])(?<dim>[xy])(?<sum>s)?(?<n>\d+)$", block)) !== nothing
			(m[:dim] == "x" && m[:sum] !== nothing) && throw(ArgumentError("Seshat does not describe the block $(block) of Tesseract, an LSTM summarising along the width."))
			n = parse(Int, m[:n])
			inputs = m[:dim] == "y" ? channels : channels * height
			directions = m[:dir] == "b" ? ("f", "r") : (m[:dir],)
			tensors = [("L$(d)$(m[:dim])$(something(m[:sum], ""))$(n).$(gate)", [n, inputs + n + 1]) for d in directions for gate in TESS_GATES[1:4]]
			channels = n * length(directions)
			m[:dim] == "y" && m[:sum] !== nothing && (height = 1)
			m[:dim] == "x" && (height = 1)
			push!(layers, Dict{String, Any}("kind" => "lstm", "vgsl" => String(block), "name" => String(block), "units" => n,
				"directions" => length(directions), "vertical" => m[:dim] == "y", "summarising" => m[:sum] !== nothing, "reversed" => m[:dir] == "r",
				"tensors" => tensors, "weights" => sum(prod, last.(tensors)), "output" => output()))
		elseif (m = match(r"^O1c(?<n>\d+)$", block)) !== nothing
			n = parse(Int, m[:n])
			inputs = channels * height
			channels, height = n, 1
			push!(layers, Dict{String, Any}("kind" => "linear", "vgsl" => String(block), "name" => "Output", "outputs" => n, "activation" => "softmax",
				"tensors" => [("Output", [n, inputs + 1])], "weights" => n * (inputs + 1), "output" => output()))
		else
			throw(ArgumentError("Seshat does not describe the block $(block) of Tesseract's VGSL specification."))
		end
	end
	layers
end

# The layers as write_model_summary writes them, their weight matrices left out, which the tensors give
tesseract_layer_summaries(layers) = [Dict{String, Any}(k => v for (k, v) in layer if k != "tensors") for layer in layers]

"""
The weight matrices of the network `layer` of a model of Tesseract, in their order, each with its name, its shape as
Tesseract keeps it (outputs by inputs and a bias) and its number of weights: a fully connected layer's, under its name,
and each gate of an LSTM, under the LSTM's name and the gate's (`Lfx96.CI`).
"""
function tesseract_matrices(layer::TessLayer)
	found = Tuple{String, Vector{Int}}[]
	shape(w::TessWeights) = [size(w.weights, 2), size(w.weights, 1)]
	walk(l::TessFullyConnected) = push!(found, (l.header.name, shape(l.weights)))
	function walk(l::TessLSTM)
		for (gate, w) in zip(TESS_GATES, l.gates)
			push!(found, ("$(l.header.name).$(gate)", shape(w)))
		end
		l.softmax === nothing || push!(found, ("$(l.header.name).softmax", shape(l.softmax.weights)))
	end
	walk(l::TessPlumbing) = foreach(walk, l.layers)
	walk(l::TessReversed) = walk(l.layer)
	walk(::TessLayer) = nothing
	walk(layer)
	found
end

"""
	tesseract_labels(model::TessModel) -> Vector{String}

The character or mark each output of the network of `model` stands for, in the order of its outputs: the text of the
character whose code is that output alone, and for an output that comes only after another in the codes of some
characters, as a breathing or an accent after a Greek capital, the text those characters add to that of the outputs
before it. The output of the blank, which Tesseract calls its null character, is "".
"""
function tesseract_labels(model::TessModel)
	recoder = model.recoder
	labels = fill("", recoder.code_range)
	known = falses(recoder.code_range)
	marks = ("Joined", "|Broken|0|1")
	for (character, code) in zip(model.characters, recoder.codes)
		if length(code) == 1 && 0 <= code[1] < recoder.code_range && !(character.text in marks) && code[1] != model.null_char
			labels[code[1] + 1], known[code[1] + 1] = character.text, true
		end
	end
	# An output known only as the last of a code: the text it adds to the outputs before it
	changed = true
	while changed
		changed = false
		for (character, code) in zip(model.characters, recoder.codes)
			length(code) > 1 && all(c -> 0 <= c < recoder.code_range, code) || continue
			last_unit = code[end] + 1
			(known[last_unit] || !all(c -> known[c + 1], code[1:end - 1])) && continue
			before = join(labels[c + 1] for c in code[1:end - 1])
			if startswith(character.text, before) && length(character.text) > length(before)
				labels[last_unit], known[last_unit] = character.text[nextind(character.text, lastindex(before)):end], true
				changed = true
			end
		end
	end
	labels
end

labels(model::TesseractRecogniser) = tesseract_labels(first(model.models))
model_vgsl(model::TesseractRecogniser) = tesseract_vgsl(first(model.models).spec; outputs = first(model.models).recoder.code_range)
model_architecture(model::TesseractRecogniser) = "Tesseract"

# The type of the weights as the file keeps them: doubles, or 8-bit integers for a model saved in Tesseract's integer mode
tesseract_dtype(model::TessModel) = model.training_flags & TESS_INT_MODE != 0 ? "I8" : "F64"

# The tensors of a model of several models of Tesseract (lat+ita) are named after the language of each
function weight_tensors(model::TesseractRecogniser)
	prefix(language) = length(model.models) == 1 ? "" : "$(language)/"
	[(name = prefix(language) * name, shape = shape, dtype = tesseract_dtype(m), count = prod(shape))
		for (language, m) in zip(model.languages, model.models) for (name, shape) in tesseract_matrices(m.network)]
end

# The string Tesseract writes in a model's file of its version, its language and the data it was trained on
tesseract_version(model::TessModel) = haskey(model.parts, 23) ? String(copy(model.parts[23])) : ""

# The entries of a model of Tesseract worth reading: the language and version of each model, its network, how long it
# was trained, and whether it holds a lexicon
function metadata_entries(model::TesseractRecogniser)
	entries = Pair{String, Any}["normalization" => "as written", "languages" => join(model.languages, "+")]
	for (language, m, lexicon) in zip(model.languages, model.models, model.lexicons)
		key(name) = length(model.models) == 1 ? name : "$(language).$(name)"
		push!(entries, key("version") => tesseract_version(m), key("network") => m.spec, key("training_iteration") => Int(m.training_iteration),
			key("lexicon") => lexicon !== nothing)
	end
	entries
end

# A model of Tesseract in the table of models: its label and languages as Tesseract names them, its training as its file keeps it
function record_metadata(model::TesseractRecogniser)
	m = first(model.models)
	Dict{String, Any}("model_type" => "recognition", "one_channel_mode" => "L",
		"seshat" => Dict{String, Any}("label" => "Tesseract $(join(model.languages, '+'))", "languages" => join(model.languages, "+")),
		"hyper_params" => Dict{String, Any}("version" => tesseract_version(m), "training_iteration" => Int(m.training_iteration),
			"sample_iteration" => Int(m.sample_iteration), "learning_rate" => Float64(m.learning_rate), "momentum" => Float64(m.momentum),
			"adam_beta" => Float64(m.adam_beta), "training_flags" => Int(m.training_flags)))
end

"""
The architecture of the model of Tesseract in the `.traineddata` file `path` (`model_specification`): its VGSL
specification, its layers apart and its outputs those of its network; the height and channels of the line it reads;
each layer with what it computes, all computed by Seshat; and its `alphabet`, the character or mark of each output of
its network but the blank, whose output is `blank`.
"""
function tesseract_file_specification(path::AbstractString)
	model = read_tesseract_model(path)
	vgsl = tesseract_vgsl(model.spec; outputs = model.recoder.code_range)
	blocks = split(vgsl[2:end - 1], ' '; keepempty = false)
	input = parse.(Int, split(first(blocks), ','))
	layers = [(vgsl = String(block), layer = vgsl_layer(block).layer, computed = true) for block in blocks[2:end]]
	labels = tesseract_labels(model)
	(task = "recognition", architecture = "Tesseract", vgsl = vgsl, height = input[2], channels = input[4], layers = layers,
		alphabet = [labels[i] for i in eachindex(labels) if i != model.null_char + 1], normalisation = nothing,
		classes = Dict{String, Vector{String}}(), class_mapping = Dict{String, Dict{String, Int}}(), topline = nothing,
		bounding_regions = String[], widths = Int[], blank = Int(model.null_char), outputs = model.recoder.code_range,
		labels = labels, language = first(splitext(basename(path))))
end

# The labels of the outputs of a model of Tesseract, its blank at its own output
tesseract_label_summaries(labels::AbstractVector{<:AbstractString}) = [label_summary(i - 1, text) for (i, text) in enumerate(labels)]

function model_summary(model::TesseractRecogniser, name::AbstractString)
	m = first(model.models)
	layers = tesseract_layers(tesseract_vgsl(m.spec; outputs = m.recoder.code_range))
	input = parse.(Int, split(split(tesseract_vgsl(m.spec)[2:end - 1], ' ')[1], ','))
	Dict("name" => name, "model_type" => "recognition", "vgsl" => model_vgsl(model), "architecture" => model_architecture(model),
		"input" => Dict("height" => input[2], "channels" => input[4]), "layers" => tesseract_layer_summaries(layers),
		"weights" => sum(t -> t.count, weight_tensors(model); init = 0), "blank" => Int(m.null_char),
		"labels" => tesseract_label_summaries(labels(model)), "metadata" => metadata_summary(model), "tensors" => tensors_summary(model))
end

"""
	write_model_summary(path, model::TesseractRecogniser; name = "", code = "", checks = nothing, source = nothing) -> path

Write to `path` a JSON description of the model of Tesseract `model`, as of the other models: its VGSL specification,
its layers apart and its outputs those of its network, the layers of its network as Tesseract builds them, the
character or mark of each output, its blank at its own output (`blank`, the last, where the models Kraken runs keep it
first), and its weight matrices as its file keeps them. For a model of several languages (`lat+ita`), the network and
outputs are those of the first, and the tensors those of all.
"""
function write_model_summary(path::AbstractString, model::TesseractRecogniser; name::AbstractString = "", code::AbstractString = "", checks = nothing,
		source::Union{Nothing, AbstractString} = nothing)
	summary = model_summary(model, name)
	summary["record"] = model_record(model; name, code, source, weights = summary["weights"])
	checks === nothing || (summary["checks"] = checks_summary(checks))
	write(path, JSON.json(summary))
	path
end

"""
	check_model(model::TesseractRecogniser; text = nothing, source = nothing) -> NamedTuple

The checks of the model of Tesseract `model`, as of the other models: the weight matrices of its file, in their order,
against the shapes its VGSL specification implies (`tesseract_layers`), matrix by matrix; its outputs against its
characters, each output but the blank standing for one character or mark (`tesseract_labels`), no two the same, and
the blank given to none; with `text`, the characters of `text` it cannot write, compared as written, its characters
being in no one Unicode form; and the entries of its metadata. `source` is the file it was loaded from.
"""
function check_model(model::TesseractRecogniser; text::Union{AbstractString, Nothing} = nothing, source::Union{AbstractString, Nothing} = nothing)
	rows = Any[]
	for (language, m) in zip(model.languages, model.models)
		prefix = length(model.models) == 1 ? "" : "$(language)/"
		expected = [t for layer in tesseract_layers(tesseract_vgsl(m.spec; outputs = m.recoder.code_range)) for t in layer["tensors"]]
		found = tesseract_matrices(m.network)
		for k in 1:max(length(expected), length(found))
			e = k <= length(expected) ? last(expected[k]) : nothing
			f = k <= length(found) ? last(found[k]) : nothing
			name = k <= length(found) ? first(found[k]) : first(expected[k])
			push!(rows, (index = length(rows) + 1, expected = e === nothing ? "" : join(e, "×"), found = f === nothing ? "" : join(f, "×"),
				layer = prefix * name, expected_weights = e === nothing ? Vector{Int}[] : [e], found_weights = f === nothing ? Vector{Int}[] : [f],
				matches = e !== nothing && e == f))
		end
	end
	m = first(model.models)
	outputs = m.recoder.code_range
	labels = tesseract_labels(m)
	blank = m.null_char + 1
	marks = ("Joined", "|Broken|0|1")
	given = [labels[i] for i in eachindex(labels) if i != blank && !isempty(labels[i])]
	unlabelled = [i - 1 for i in eachindex(labels) if i != blank && isempty(labels[i])]
	beyond = sort!(unique([c for code in m.recoder.codes for c in code if !(0 <= c < outputs)]))
	blank_free = !any(((character, code),) -> code == [m.null_char] && !(character.text in marks), zip(m.characters, m.recoder.codes))
	coverage = nothing
	if text !== nothing
		wanted = count_characters(text, nothing)
		held = Set(c for mm in model.models for t in tesseract_labels(mm) for c in t)
		lacking = filter(((character, _),) -> !(character in held), wanted)
		coverage = (form = nothing, characters = length(wanted), lacking = lacking,
			share = isempty(wanted) ? 0.0 : sum(last, lacking; init = 0) / sum(last, wanted))
	end
	layers = tesseract_layers(tesseract_vgsl(m.spec; outputs))
	input = parse.(Int, split(split(tesseract_vgsl(m.spec)[2:end - 1], ' ')[1], ','))
	(architecture = rows, architecture_matches = all(row -> row.matches, rows), outputs = outputs, normalisation = nothing,
		coverage = coverage, metadata = metadata_entries(model), source = source === nothing ? nothing : String(source),
		same_file = false, expected_layers = tesseract_layer_summaries(layers), expected_input = (height = input[2], channels = input[4]),
		network = "the network its VGSL specification describes", unit = "weight matrix", task = "recognition",
		labels = length(given), alphabet_matches = isempty(unlabelled) && isempty(beyond) && blank_free && allunique(given),
		blank_free = blank_free, unlabelled = unlabelled, beyond = beyond)
end
