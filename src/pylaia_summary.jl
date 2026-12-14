# The descriptions of a PyLaia model that the steps of a transcription show for every model: its layers, its weights
# as the tensors of its checkpoint, its record in PollisATR and the checks of its weights, as for the models of the
# other engines.

model_vgsl(::PyLaiaRecogniser) = nothing
model_architecture(::PyLaiaRecogniser) = "LaiaCRNN"

# PyLaia's files keep no metadata of Kraken's kind; a model fine-tuned by Seshat keeps where it comes from in `"seshat"`
record_metadata(model::PyLaiaRecogniser) = haskey(model.kept, "seshat") ? Dict{String, Any}("seshat" => model.kept["seshat"]) : Dict{String, Any}()

# The entries worth reading of a PyLaia model: how it writes its characters, how its sequencer takes the columns of a
# line, and the epoch and step of training its checkpoint was saved at
function metadata_entries(model::PyLaiaRecogniser)
	entries = Pair{String, Any}["normalization" => "as written", "image_sequencer" => string(get(model.settings, "image_sequencer", "")),
		"height" => model.height == 0 ? "each line at its own height" : model.height]
	for key in ("epoch", "global_step")
		haskey(model.kept, key) && push!(entries, key => model.kept[key])
	end
	entries
end

"""
	weight_tensors(model::PyLaiaRecogniser) -> Vector{NamedTuple}

The weights of the PyLaia model `model` as the tensors of its checkpoint, in the order of its network, each with its
`name` as PyLaia's `state_dict` names it (without `model.`), its `shape` in PyTorch's layout, its `dtype`, `"F32"`, and
its `count` of numbers: each convolution's weights, and its bias or its batch normalisation's weight, bias, running
mean and running variance; each LSTM layer's input and recurrent weights and biases, in both directions; the output
layer's weight and bias.
"""
function weight_tensors(model::PyLaiaRecogniser)
	tensors = NamedTuple{(:name, :shape, :dtype, :count), Tuple{String, Vector{Int}, String, Int}}[]
	add(name, shape) = push!(tensors, (name = name, shape = collect(Int, shape), dtype = "F32", count = prod(shape)))
	block, lstm = 0, 0
	for layer in model.network
		if layer isa PyLaiaConvolution
			kw, kh, inputs, outputs = size(layer.weight)
			prefix = "conv.$(block)."
			add(prefix * "conv.weight", (outputs, inputs, kh, kw))
			if layer.norm === nothing
				add(prefix * "conv.bias", (outputs,))
			else
				foreach(part -> add(prefix * "batchnorm." * part, (outputs,)), ("weight", "bias", "running_mean", "running_var"))
			end
			block += 1
		elseif layer isa BidirectionalLSTM
			for (direction, suffix) in ((layer.forward, ""), (layer.backward, "_reverse"))
				add("rnn.weight_ih_l$(lstm)$(suffix)", size(direction.input))
				add("rnn.weight_hh_l$(lstm)$(suffix)", size(direction.recurrent))
				add("rnn.bias_ih_l$(lstm)$(suffix)", size(direction.bias))
				add("rnn.bias_hh_l$(lstm)$(suffix)", size(direction.bias))
			end
			lstm += 1
		elseif layer isa Linear
			add("linear.weight", size(layer.weight))
			add("linear.bias", size(layer.bias))
		end
	end
	tensors
end

# The weights PyLaia trains: every tensor but the running statistics of the batch normalisations
trained_weights(model::PyLaiaRecogniser) =
	sum(t -> t.count, (t for t in weight_tensors(model) if !endswith(t.name, "running_mean") && !endswith(t.name, "running_var")); init = 0)

"""
The layers of the PyLaia model `model`, in order, each with what it computes, its weights and its output (height,
channels and how many times narrower than the line it is), for a line of the model's height (128 pixels for a model
that reads each line at its own height) and 512 pixels wide: each convolution with its batch normalisation, counted
with it; each pooling; the sequencer, which takes each column of the features as one vector; each LSTM layer; the
output layer.
"""
function pylaia_layers(model::PyLaiaRecogniser)
	width, height = 512, model.height > 0 ? model.height : 128
	x = zeros(Float32, width, height, 1, 1)
	layers = Dict{String, Any}[]
	for (network_layer, layer) in zip([l for l in model.network if !(l isa Dropout)], model.layers)
		x = layer(x)
		description = if network_layer isa PyLaiaConvolution
			kw, kh, _, outputs = size(network_layer.weight)
			Dict{String, Any}("kind" => "convolution", "kernel" => [kh, kw], "filters" => outputs,
				"stride" => [network_layer.stride[2], network_layer.stride[1]], "activation" => String(network_layer.activation),
				"batch_normalisation" => network_layer.norm !== nothing,
				"weights" => length(network_layer.weight) + (network_layer.norm === nothing ? outputs : 2outputs))
		elseif network_layer isa ColumnFeatures
			Dict{String, Any}("kind" => "reshape", "rows" => network_layer.rows, "pooling" => String(network_layer.pooling), "weights" => 0)
		else
			layer_summary(layer)
		end
		description["output"] = Dict("height" => size(x, 2), "channels" => size(x, 3), "width_divisor" => max(1, round(Int, width / size(x, 1))))
		push!(layers, description)
	end
	layers
end

function model_summary(model::PyLaiaRecogniser, name::AbstractString)
	Dict("name" => name, "model_type" => "recognition", "vgsl" => nothing, "architecture" => "LaiaCRNN",
		"input" => Dict("height" => model.height, "channels" => 1), "layers" => pylaia_layers(model),
		"weights" => trained_weights(model),
		"labels" => [label_summary(index - 1, text) for (index, text) in enumerate(model.codec)],
		"metadata" => metadata_summary(model), "tensors" => tensors_summary(model))
end

"""
	write_model_summary(path, model::PyLaiaRecogniser; name = "", code = "", checks = nothing, source = nothing) -> path

Write to `path` a JSON description of the PyLaia model `model`, as for a model of Kraken's VGSL format, with
`architecture`, LaiaCRNN, in place of a VGSL specification, its layers in `layers`, and as its `weights` those PyLaia
trains, the running statistics of its batch normalisations left out.
"""
function write_model_summary(path::AbstractString, model::PyLaiaRecogniser; name::AbstractString = "", code::AbstractString = "", checks = nothing,
		source::Union{Nothing, AbstractString} = nothing)
	summary = model_summary(model, name)
	summary["record"] = model_record(model; name, code, source, weights = summary["weights"])
	checks === nothing || (summary["checks"] = checks_summary(checks))
	write(path, JSON.json(summary))
	path
end

"""
	check_model(model::PyLaiaRecogniser; text = nothing, source = nothing) -> NamedTuple

The checks of the PyLaia model `model`, as [`check_model`](@ref) makes them of a VGSL model: with `source`, its folder,
the tensors of its `weights.ckpt` against those of the network its file `model` describes, tensor by tensor, by name
and shape (the counts of batches of its batch normalisations left out); its character set, from `syms.txt`, against
its output layer; with `text`, the characters of `text` it lacks, in NFC, as Teklia's transcriptions write letters
with their accents; and the entries of its settings.
"""
function check_model(model::PyLaiaRecogniser; text::Union{AbstractString, Nothing} = nothing, source::Union{AbstractString, Nothing} = nothing)
	rows = Any[]
	if source !== nothing
		folder = isdir(source) ? source : dirname(source)
		found = if is_crnn_folder(folder)
			# one of Achim Rabus's CRNNs, its tensors by PyLaia's names
			crnn_shapes(folder)
		else
			checkpoint = read_pytorch_object(joinpath(folder, "weights.ckpt"))
			state = checkpoint isa AbstractDict && haskey(checkpoint, "state_dict") ? checkpoint["state_dict"] : checkpoint
			Dict{String, Vector{Int}}(replace(String(k), r"^model\." => "") => collect(Int, v.shape) for (k, v) in state
				if v isa Tensor && !endswith(String(k), "num_batches_tracked"))
		end
		expected = Dict(t.name => t.shape for t in weight_tensors(model))
		for (index, name) in enumerate(sort!(collect(union(keys(found), keys(expected)))))
			e, f = get(expected, name, nothing), get(found, name, nothing)
			push!(rows, (index = index, expected = e === nothing ? "" : join(e, "×"), found = f === nothing ? "" : join(f, "×"),
				layer = name, expected_weights = e === nothing ? Vector{Int}[] : [e], found_weights = f === nothing ? Vector{Int}[] : [f],
				matches = e !== nothing && e == f))
		end
	end
	output = model.layers[end]
	outputs = size(output.weight, 1)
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
		same_file = false, expected_layers = pylaia_layers(model), expected_input = (height = model.height, channels = 1),
		network = "the network its file model describes", unit = "tensor", task = "recognition",
		labels = count(!isempty, codec), alphabet_matches = blank_free && isempty(unlabelled) && isempty(beyond),
		blank_free = blank_free, unlabelled = unlabelled, beyond = beyond)
end
