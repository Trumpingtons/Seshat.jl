# Ported from Kraken 7.2 (kraken/lib/vgsl/layers.py, kraken/lib/ctc_decoder.py), Copyright Benjamin Kiessling, Apache License 2.0: see NOTICE.md.
# A recognition model in Kraken's format, read from the Core ML file (.mlmodel) in which Kraken saves it: the layers in the order of
# the file, with their weights laid out as Kraken's layers.py loads them, the codec and Kraken's metadata.

"""
	LineRecogniser

A recognition model in Kraken's format, read from either of the formats Kraken saves (Core ML, `.mlmodel`, or safetensors,
`.safetensors`): its layers, the text of each output label (`codec[label + 1]`, "" for the blank, label 0), the height
its line images are scaled to (0 for none), its number of channels, its VGSL specification, Kraken's metadata
(`seg_type`, `one_channel_mode`, `hyper_params`...), the bytes of the Core ML file it was read from (none for one read
from safetensors), which `save_model` writes again with the model as it now is, the prefix of its tensors in the
safetensors file it was read from ("" for one read from Core ML), and the input and recurrent biases of each direction
of each LSTM as they were read (by the name of the input bias's tensor), whose sum its layers hold.
"""
struct LineRecogniser <: AbstractRecogniser
	layers::Vector{Any}
	codec::Vector{String}
	height::Int
	channels::Int
	vgsl::String
	metadata::Dict{String, Any}
	file::Vector{UInt8}
	prefix::String
	biases::Dict{String, NTuple{2, Vector{Float32}}}
end

function Base.show(io::IO, model::LineRecogniser)
	print(io, "LineRecogniser(", length(model.codec), " labels, height ", model.height, ", ", length(model.layers), " layers)")
end

# The numbers of the fields of Core ML's .proto files (Model.proto, NeuralNetwork.proto) that a model in Kraken's format uses.
const DESCRIPTION, METADATA, USER_DEFINED, NEURAL_NETWORK, LAYERS = 2, 100, 100, 500, 1
const KINDS = Dict(100 => :convolution, 120 => :pooling, 130 => :activation, 140 => :inner_product, 175 => :softmax,
	310 => :permute, 430 => :bidirectional_lstm, 500 => :custom)
const ACTIVATIONS = Dict(5 => :linear, 10 => :relu, 30 => :tanh, 40 => :sigmoid)

"""The kind of the layer `layer` of a Core ML network and the message of its parameters."""
function layerkind(layer::Bytes)
	for f in fields(layer)
		haskey(KINDS, f.number) && return KINDS[f.number], f.bytes
	end
	error("The layer $(text(layer, 1)) is of a kind Seshat does not read.")
end

"""The weights of field `number` of the parameters `params` (a WeightParams message, its floats in field 1)."""
function weights(params::Bytes, number::Int)
	found = message(params, number)
	found === nothing ? Float32[] : floats(found, 1)
end

"""
A matrix of `rows` rows from `values`, stored row by row as PyTorch stores a weight (rows, columns).
"""
rowmajor(values::Vector{Float32}, rows::Int) = permutedims(reshape(values, :, rows))

"""One direction of a Core ML LSTM (an LSTMWeightParams message) as Kraken loads it into PyTorch."""
function lstmdirection(params::Bytes, hidden::Int)
	input = reduce(vcat, rowmajor(weights(params, n), hidden) for n in (1, 2, 3, 4))
	recurrent = reduce(vcat, rowmajor(weights(params, n), hidden) for n in (20, 21, 22, 23))
	bias = reduce(vcat, weights(params, n) for n in (40, 41, 42, 43))
	isempty(bias) && (bias = zeros(Float32, 4hidden))
	LSTMDirection(input, recurrent, bias)
end

"""The parameters of a Core ML custom layer (a map of names to CustomLayerParamValue messages) as integers and floats."""
function customparameters(params::Bytes)
	found = Dict{String, Any}()
	for entry in messages(params, 30)
		value = message(entry, 2)
		found[text(entry, 1)] = any(f.number == 10 for f in fields(value)) ? double(value, 10) : integer(value, 30)
	end
	found
end

"""
The layers of the Core ML network `network`, in the order of the file, with their weights laid out as Kraken's
layers.py loads them: convolutions (with their stride and activation), max-pooling, reshape, group normalisation,
bidirectional LSTMs along the width or, after a permutation of the height and width, along the height, dropout and the
output layer. Another kind of layer is an error; `source` names the file in the error.
"""
function read_layers(network::Bytes, source::AbstractString)
	layers = Any[]
	vertical = false
	# whether PyTorch's tensor is channels-last at this point of Kraken's network: an LSTM along the height leaves it so,
	# a convolution, a group normalisation and a max-pooling keep it, other layers make it contiguous again
	channels_last = false
	for layer in messages(network, LAYERS)
		kind, params = layerkind(layer)
		name = text(layer, 1)
		if kind === :convolution
			integer(params, 60) == 0 || error("Layer $(name) of $(source) is a transposed convolution, which Seshat does not compute.")
			all(==(1), integers(params, 40)) ||
				error("Layer $(name) of $(source) is a dilated convolution, which Seshat does not compute.")
			out, in = integer(params, 1), integer(params, 2)
			kh, kw = integers(params, 20)
			strides = integers(params, 30)
			sh, sw = isempty(strides) ? (1, 1) : strides
			weight = reshape(weights(params, 90), kw, kh, in, out)
			bias = integer(params, 70) == 1 ? weights(params, 91) : zeros(Float32, out)
			push!(layers, Convolution(weight, bias, ((kw - 1) ÷ 2, (kh - 1) ÷ 2), (sw, sh), :linear))
		elseif kind === :activation
			# Kraken writes a convolution's activation as the layer after it
			activation = first(ACTIVATIONS[f.number] for f in fields(params) if haskey(ACTIVATIONS, f.number))
			previous = last(layers)
			previous isa Convolution || error("Layer $(name) of $(source) is an activation that does not follow a convolution.")
			layers[end] = Convolution(previous.weight, previous.bias, previous.pad, previous.stride, activation)
		elseif kind === :pooling
			integer(params, 1) == 0 || error("Layer $(name) of $(source) is a pooling other than max-pooling.")
			kh, kw = integers(params, 10)
			sh, sw = integers(params, 20)
			push!(layers, MaxPool((kw, kh), (sw, sh)))
		elseif kind === :permute
			# Kraken permutes the height and width before an LSTM along the height (VGSL `Lby`), and only there
			integers(params, 1) == [0, 1, 3, 2] || error("Layer $(name) of $(source) is a permutation other than Kraken's of the height and width.")
			vertical = true
		elseif kind === :custom
			class = text(params, 10)
			parameters = customparameters(params)
			if class == "reshape"
				push!(layers, Reshape(parameters["src_dim"], parameters["part_a"], parameters["part_b"], parameters["high"], parameters["low"]))
				channels_last = false
			elseif class == "groupnorm"
				scale, shift = (floats(w, 1) for w in messages(params, 20))
				push!(layers, GroupNorm(parameters["num_groups"], scale, shift, channels_last))
			elseif class == "dropout"
				push!(layers, Dropout(parameters["p"], parameters["dim"]))
			else
				error("Layer $(name) of $(source) is a custom layer $(class), which Seshat does not compute.")
			end
		elseif kind === :bidirectional_lstm
			hidden = integer(params, 2)
			directions = messages(params, 20)
			push!(layers, BidirectionalLSTM(lstmdirection(directions[1], hidden), lstmdirection(directions[2], hidden), vertical))
			channels_last = vertical
			vertical = false
		elseif kind === :inner_product
			out = integer(params, 2)
			bias = integer(params, 10) == 1 ? weights(params, 21) : zeros(Float32, out)
			push!(layers, Linear(rowmajor(weights(params, 20), out), bias))
			channels_last = false
		end
		# a softmax layer is not computed here: probabilities applies it, as Kraken's recogniser does
		vertical && kind !== :permute && error("Layer $(name) of $(source) follows a permutation but is not an LSTM.")
	end
	layers
end

"""
The VGSL specification, Kraken's metadata, the Core ML network and the bytes of the file of the model saved at
`path`.
"""
function read_kraken_file(path::AbstractString)
	bytes = read(path)
	root = view(bytes, 1:length(bytes))
	description = message(root, DESCRIPTION)
	user = Dict(text(entry, 1) => text(entry, 2) for entry in messages(message(description, METADATA), USER_DEFINED))
	haskey(user, "vgsl") || error("$(path) has no VGSL specification: it is not a model Kraken saved.")
	network = message(root, NEURAL_NETWORK)
	network === nothing && error("$(path) holds no neural network.")
	metadata = haskey(user, "kraken_meta") ? JSON.parse(user["kraken_meta"]) : Dict{String, Any}()
	user, metadata, network, bytes
end

"""The height, width and channels of the input of the VGSL specification `vgsl` of the model at `path`."""
function input_shape(vgsl::AbstractString, path::AbstractString)
	shape = match(r"^\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)", vgsl)
	shape === nothing && error("The VGSL specification of $(path) does not start with its input shape.")
	parse(Int, shape[2]), parse(Int, shape[3]), parse(Int, shape[4])
end

"""
	load_model(path; device = :auto) -> LineRecogniser

The recognition model in Kraken's format saved at `path`, in either of the formats Kraken saves: a Core ML file (.mlmodel), with
its VGSL specification, codec and metadata, or a safetensors file (.safetensors, Kraken 7.2's default), whose
recognition model, the only one of the file, is built from its VGSL specification, with its codec and metadata.
Convolutions, max-pooling, reshape, group normalisation, bidirectional LSTMs, dropout and the output layer are read;
another kind of layer is an error. A model of Tesseract (.traineddata) is loaded as [`load_tesseract`](@ref) loads it,
a folder of the ONNX files of PARSeq networks with their characters in `NDLmoji.yaml`, as NDLOCR-Lite's, as a
[`PARSeqRecogniser`](@ref), PaddlePaddle's PP-OCRv6 recognition model, its folder or a file Seshat saved it to, or
the folder of one of its mobile recognition models of PP-OCRv5, as [`load_paddleocr`](@ref) loads it, a folder of a
TrOCR model, as transformers saves it, as [`load_trocr`](@ref) loads it,
a folder of a PaddleOCR-VL model, as PaddlePaddle publishes it, as [`load_paddleocr_vl`](@ref) loads it,
the folder of a PyLaia model (`model`, `weights.ckpt`, `syms.txt`) as [`load_pylaia`](@ref) loads it, and an ONNX file
Seshat wrote of a PyLaia model, of a recognition model in Kraken's format or of a PP-OCRv6 model ([`save_onnx`](@ref)) as the model it was
written from. `device` is the device the model is held and read on: `:auto` or `:cpu`, the CPU; `:gpu`, the computer's
GPU, whichever it is, its package loaded beforehand (`using CUDA`, `using Metal`); or another of
[`Seshat.devices`](@ref), for a model that runs there ([`seshat_device`](@ref)). For a model of several components, a
device for each, as `device = (encoder = :gpu, decoder = :cpu)` for a TrOCR model ([`components`](@ref)).
"""
function load_model(path::AbstractString; device = :auto)
	device = seshat_device(device)
	on_device(read_model_file(path), device)
end

# the recognition model saved at path, on the CPU
function read_model_file(path::AbstractString)
	# A model of Tesseract, which Tesseract reads and runs
	endswith(lowercase(path), ".traineddata") && return load_tesseract(path)
	# A PP-OCRv6 recognition model of PaddlePaddle's: its folder, the model.safetensors of the folder, or a file Seshat
	# saved it to, which holds its characters itself
	# A TrOCR model, as transformers saves a VisionEncoderDecoderModel, as TRIDIS v2's
	is_trocr_folder(path) && return load_trocr(path; published_trocr(path)...)
	# NDLkotenOCR's folder model-ver2, as its archive holds it
	is_ndlkotenocr_folder(path) && return load_ndlkotenocr(path)
	# A PaddleOCR-VL model, as PaddlePaddle publishes it
	is_paddleocrvl_folder(path) && return load_paddleocr_vl(path)
	# A LoRA adapter of PaddleOCR-VL, as PEFT saves one, merged into PaddleOCR-VL-1.8
	is_paddleocrvl_adapter_folder(path) && return load_paddleocr_vl(model_path(:paddleocr_vl); adapter = path)
	paddleocr_source(path) === nothing || return load_paddleocr(path)
	# A PyLaia model's folder, as PyLaia publishes them
	is_pylaia_folder(path) && return load_pylaia(path)
	# One of Achim Rabus's CRNNs, as he publishes them
	is_crnn_folder(path) && return load_crnn(path)
	# A folder of PARSeq networks, as NDLOCR-Lite's
	isdir(path) && return load_parseq_folder(path)
	# A PyLaia model Seshat wrote as ONNX
	is_pylaia_onnx(path) && return load_pylaia_onnx(path)
	# A PP-OCRv6 model Seshat wrote as ONNX
	is_ppocr_onnx(path) && return load_ppocr_onnx(path)
	# A recognition model in Kraken's format Seshat wrote as ONNX
	task = kraken_onnx_task(path)
	task == "segmentation" && error("$(path) is a segmentation model: load it with load_segmenter.")
	task === nothing || return load_kraken_onnx(path)
	# An ONNX file of PARSeq, whose characters are given apart
	endswith(lowercase(path), ".onnx") &&
		throw(ArgumentError("$(path) is an ONNX file: load a PARSeq model with load_parseq(path; characters), or NDLOCR-Lite's with load_model(:ndlocr_lite)."))
	bytes = read(path)
	if is_safetensors(bytes)
		metadata, tensors = read_safetensors(bytes, path)
		prefix, kraken = kraken_model(metadata, path, "recognition"; kinds = ("TorchVGSLModel", "PPOCRv6Model"))
		kraken["_model"] == "PPOCRv6Model" &&
			return ppocr_model(kraken, tensors, prefix, codec_labels(json_value(kraken["codec"]), path), path;
				sha256 = bytes2hex(SHA.sha256(bytes)), counts = batch_counts(bytes, prefix))
		vgsl = String(kraken["vgsl"])
		layers, biases = safetensors_layers(vgsl_blocks(vgsl, path), tensors, prefix, path)
		codec = haskey(kraken, "codec") ? json_value(kraken["codec"]) : nothing
		metadata = Dict{String, Any}(String(k) => v for (k, v) in kraken)
		file = UInt8[]
	else
		user, metadata, network, file = read_kraken_file(path)
		get(metadata, "model_type", "recognition") in ("segmentation", ["segmentation"]) &&
			error("$(path) is a segmentation model: load it with load_segmenter.")
		vgsl = user["vgsl"]
		layers = read_layers(network, path)
		biases = coreml_biases(vgsl_blocks(vgsl, path), layers)
		codec = haskey(user, "codec") ? JSON.parse(user["codec"]) : nothing
		prefix = ""
	end
	codec === nothing && error("$(path) has no codec: it is not a recognition model.")
	height, _, channels = input_shape(vgsl, path)
	LineRecogniser(layers, codec_labels(codec, path), height, channels, vgsl, metadata, file, prefix, biases)
end

"""The text of each output label (the blank, label 0, first, as `""`) of Kraken's `codec` (texts to labels) of the model at `path`."""
function codec_labels(codec::AbstractDict, path::AbstractString)
	labels = fill("", maximum(maximum, values(codec)) + 1)
	for (code, label) in codec
		length(label) == 1 || error("The codec of $(path) maps a text to several labels, which Seshat does not decode.")
		# Two characters on one output could not be told apart: refused, as Kraken refuses such a codec
		isempty(labels[label[1] + 1]) || error("The codec of $(path) gives output $(label[1]) to two characters, ",
			repr(labels[label[1] + 1]), " and ", repr(code), ": the file is damaged or badly made.")
		labels[label[1] + 1] = String(code)
	end
	labels
end

"""
	probabilities(model, line) -> Matrix{Float32}

The probability of each label (rows, label 0 the blank first) at each step along the line (columns), for `line`, a
prepared line image (height, width) with values from 0 to 1, ink high, as Kraken's input transforms make it.
"""
function probabilities(model::LineRecogniser, line::AbstractMatrix{<:Real})
	x = run_layers(model.layers, reshape(Float32.(permutedims(line)), size(line, 2), size(line, 1), 1, 1))
	logits = permutedims(x[:, 1, :, 1])
	# in the CPU's memory, where the line is decoded
	on_host(NNlib.softmax(logits; dims = 1))
end

"""
	Character

A character of a decoded line: its text, the first and last step (column) of the network output it was read from, and its
confidence (the highest probability of its label over those steps).
"""
struct Character
	text::String
	first::Int
	last::Int
	confidence::Float32
end

"""
	decode(model, probabilities) -> Vector{Character}

The characters of the line, by greedy (best path) CTC decoding as Kraken's `greedy_decoder`: the most probable label
at each step, runs of the same label merged, blanks dropped.
"""
decode(model::LineRecogniser, probabilities::AbstractMatrix{Float32}) = ctc_greedy(model.codec, probabilities)

"""Greedy CTC decoding of `probabilities` (labels, steps) into characters, the text of each label from `codec`."""
function ctc_greedy(codec::Vector{String}, probabilities::AbstractMatrix{Float32})
	characters = Character[]
	steps = size(probabilities, 2)
	t = 1
	while t <= steps
		best = argmax(view(probabilities, :, t))
		label, start, confidence = best - 1, t, probabilities[best, t]
		while t < steps && argmax(view(probabilities, :, t + 1)) == best
			t += 1
			confidence = max(confidence, probabilities[best, t])
		end
		label == 0 || push!(characters, Character(codec[label + 1], start, t, confidence))
		t += 1
	end
	characters
end

"""The text of the decoded `characters`."""
transcription(characters::Vector{Character}) = join(c.text for c in characters)

"""The text `model` reads as the decoded `characters`: joined by its token separator ([`token_separator`](@ref)), when it has one."""
function transcription(model::AbstractRecogniser, characters::Vector{Character})
	separator = token_separator(model)
	separator === nothing ? transcription(characters) : join((c.text for c in characters), separator)
end

token_separator(model::LineRecogniser) = get(model.metadata, "token_separator", nothing)

function with_token_separator(model::LineRecogniser, separator::Union{Nothing, AbstractString})
	separator === nothing || !isempty(separator) || throw(ArgumentError("A token separator is a text of one character or more, not \"\"."))
	metadata = copy(model.metadata)
	separator === nothing ? delete!(metadata, "token_separator") : (metadata["token_separator"] = String(separator))
	LineRecogniser(model.layers, model.codec, model.height, model.channels, model.vgsl, metadata, model.file, model.prefix, model.biases)
end

# LineRecogniser's methods of the interface of a recognition model (see AbstractRecogniser)

"""
The line image `cut` (bands, width, height) in grey, scaled to the height of `model` by Pillow's Lanczos filter and
padded with 16 white columns on each side, as Kraken prepares it, or `nothing` for a line Pillow cannot scale (a width
or height of 0, or one that would scale to a width of 0). A model that does not scale its lines to a height is an
error.
"""
function line_image(model::LineRecogniser, cut::Array{UInt8, 3})
	model.height > 0 || error("The model does not scale its lines to a height, which Seshat requires.")
	w, h = size(cut, 2), size(cut, 3)
	(w == 0 || h == 0 || trunc(Int, w * model.height / h) == 0) && return nothing
	scaled_line(cut, model.height)
end

network_input(model::LineRecogniser, image::AbstractMatrix{UInt8}) = line_input(image)

network_output(model::LineRecogniser, input::AbstractMatrix{<:Real}) = probabilities(model, input)

"""
The probabilities of `model` on each of `inputs`, the prepared lines of a page. The layers before the first LSTM layer,
the convolutions and poolings, run on each line, on Julia's threads; from there, where the network is LSTM layers
along the line, dropouts and the output layer, the lines run together, a step at a time, each with its own length
(`lstm_lines`), each step of an LSTM layer one product for all of them, as PyTorch reads a batch.
"""
function network_outputs(model::LineRecogniser, inputs::AbstractVector)
	outputs = lines_together(model.layers, inputs)
	outputs === nothing || return outputs
	# on a device, the lines one after another, each read in parallel there
	all(layer_on_host, model.layers) ? invoke(network_outputs, Tuple{AbstractRecogniser, AbstractVector}, model, inputs) :
		Any[network_output(model, input) for input in inputs]
end

"""
The probabilities of the network `layers` on each of `inputs` (each a matrix, height by width), read together as
`network_outputs` of a `LineRecogniser` reads them, or `nothing` when they cannot be: a single line, a network without
LSTM layers along the line, or one whose layers before them leave more than one row.
"""
function lines_together(layers::AbstractVector, inputs::AbstractVector)
	first_lstm = findfirst(layer -> layer isa BidirectionalLSTM, layers)
	together = length(inputs) > 1 && first_lstm !== nothing &&
		all(layer -> (layer isa BidirectionalLSTM && !layer.vertical) || layer isa Dropout || layer isa Linear, layers[first_lstm:end])
	together || return nothing
	all(layer_on_host, layers) || return device_lines_together(layers, inputs, first_lstm)
	features = Vector{Array{Float32, 4}}(undef, length(inputs))
	Threads.@threads :dynamic for i in eachindex(inputs)
		line = inputs[i]
		features[i] = run_layers(layers[1:first_lstm - 1], reshape(Float32.(permutedims(line)), size(line, 2), size(line, 1), 1, 1))
	end
	all(f -> size(f, 2) == 1 && size(f, 4) == 1, features) || return nothing
	# the lines one below the other, each from the first column, zeros after its end
	lengths = [size(f, 1) for f in features]
	x = zeros(Float32, maximum(lengths), length(features), size(features[1], 3), 1)
	for (i, f) in enumerate(features)
		x[1:lengths[i], i, :, 1] = view(f, :, 1, :, 1)
	end
	for layer in layers[first_lstm:end]
		x = layer isa BidirectionalLSTM ? lstm_lines(layer, x, lengths) : layer(x)
	end
	[NNlib.softmax(permutedims(x[1:lengths[i], i, :, 1]); dims = 1) for i in eachindex(features)]
end

"""
[`lines_together`](@ref) with layers on a device, or on two: each line's layers before the first LSTM layer, the
convolutions and poolings, one line after another; then the lines one below the other in an array of the kind of the
first LSTM layer's, and the LSTM layers along the line, dropouts and the output layer on all of them together
([`lstm_lines`](@ref)); each line's probabilities brought back to the CPU's memory, where it is decoded. `nothing`
when the layers before leave more than one row.
"""
function device_lines_together(layers::AbstractVector, inputs::AbstractVector, first_lstm::Int)
	before = layers[1:first_lstm - 1]
	features = [run_layers(before, reshape(Float32.(permutedims(line)), size(line, 2), size(line, 1), 1, 1)) for line in inputs]
	all(f -> size(f, 2) == 1 && size(f, 4) == 1, features) || return nothing
	lengths = [size(f, 1) for f in features]
	like = layer_array(layers[first_lstm])
	x = fill!(similar(like, maximum(lengths), length(features), size(features[1], 3), 1), 0.0f0)
	for (i, f) in enumerate(features)
		view(x, 1:lengths[i], i, :, 1) .= view(as_kind_of(like, f), :, 1, :, 1)
	end
	for layer in layers[first_lstm:end]
		x = to_layer(layer, x)
		x = layer isa BidirectionalLSTM ? lstm_lines(layer, x, lengths) : layer(x)
	end
	[on_host(NNlib.softmax(permutedims(x[1:lengths[i], i, :, 1]); dims = 1)) for i in eachindex(features)]
end

labels(model::LineRecogniser) = model.codec

network_layers(model::LineRecogniser) = model.layers

"""
`model` with the network `layers` and the output labels `labels`, its VGSL specification giving the output layer that
number of labels.
"""
with_layers(model::LineRecogniser, layers::AbstractVector, labels::AbstractVector{String}) =
	LineRecogniser(collect(Any, layers), labels, model.height, model.channels, output_labels(model.vgsl, length(labels)),
		model.metadata, model.file, model.prefix, model.biases)
