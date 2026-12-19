# Ported from PyLaia 1.1.2 (laia/models/htr/laia_crnn.py, conv_block.py, laia/nn/image_pooling_sequencer.py,
# laia/data/transforms/vision/transforms.py), Copyright 2017 Joan Puigcerver, MIT License: see NOTICE.md.
# A recognition model of PyLaia, its network LaiaCRNN: convolution blocks (a convolution, batch normalisation, an
# activation and max pooling), the features of each column of the image made one step of a sequence, a bidirectional
# LSTM of several layers and a linear output, read with CTC. Read from its folder as PyLaia publishes its models (as
# Teklia's on Hugging Face): its settings in `model`, its weights in `weights.ckpt`, the checkpoint PyTorch Lightning
# writes, and its symbols in `syms.txt`, without Python or PyTorch, no code of its files run.

"""
A convolution block of PyLaia as fine-tuning trains it: its convolution, `weight` (kernel width, kernel height, inputs,
outputs, as a `Convolution`'s) and `bias` (empty with a batch normalisation, as PyLaia's convolution then has none),
the batch normalisation after it (`norm`, or `nothing`), PyTorch's padding and stride (along the width, then the
height) and its activation. Recognition folds the batch normalisation into the convolution ([`folded`](@ref)).
"""
struct PyLaiaConvolution
	weight::Array{Float32, 4}
	bias::Vector{Float32}
	norm::Union{Nothing, BatchNorm}
	pad::NTuple{2, Int}
	stride::NTuple{2, Int}
	activation::Symbol
end

"""
The convolution block `layer` as recognition computes it: a `Convolution` whose weights are those of the convolution
times the scale of each output of its batch normalisation, with the running mean and variance of its training, and
whose bias is the normalisation's bias less the mean times that scale.
"""
function folded(layer::PyLaiaConvolution)
	layer.norm === nothing && return Convolution(layer.weight, layer.bias, layer.pad, layer.stride, layer.activation)
	scale, _ = norm_scale(layer.norm)
	Convolution(layer.weight .* reshape(scale, 1, 1, 1, :), layer.norm.bias .- layer.norm.mean .* scale, layer.pad,
		layer.stride, layer.activation)
end

"""
	PyLaiaRecogniser

A recognition model of PyLaia (LaiaCRNN): its network as fine-tuning trains it (`network`: its convolution blocks
with their batch normalisations, its dropouts, as PyLaia's training has them), its layers as recognition computes them,
as Seshat computes Kraken's (`layers`: each batch normalisation folded into the convolution before it, no dropout), the
text of each output label (`codec[label + 1]`, "" for the blank, PyLaia's `<ctc>`, label 0), the height its line images
are scaled to (0 for a model whose sequencer pools the height, which reads each line at its own height, unscaled), its settings as its file `model` gives them, its name, and what its checkpoint holds that Seshat does
not compute with, kept to be written back ([`save_model`](@ref)): the input and recurrent biases of each direction of
each LSTM as they were read (`"biases"`, by the name of the input bias), which Seshat adds into one, the number of
batches each batch normalisation has counted (`"tracked"`, by name), and the epoch and step of its training
(`"epoch"`, `"global_step"`). Loaded with `load_pylaia(folder)` or `load_model(folder)`.
"""
struct PyLaiaRecogniser <: AbstractRecogniser
	network::Vector{Any}
	layers::Vector{Any}
	codec::Vector{String}
	height::Int
	settings::Dict{String, Any}
	name::String
	kept::Dict{String, Any}
end

PyLaiaRecogniser(network::AbstractVector, codec::Vector{String}, height::Int, settings::Dict{String, Any}, name::String,
		kept::Dict{String, Any} = Dict{String, Any}()) =
	PyLaiaRecogniser(collect(Any, network), Any[layer isa PyLaiaConvolution ? folded(layer) : layer for layer in network if !(layer isa Dropout)],
		codec, height, settings, name, kept)

Base.show(io::IO, model::PyLaiaRecogniser) =
	print(io, "PyLaiaRecogniser(", repr(model.name), ", ", length(model.codec), " labels, ",
		model.height == 0 ? "lines at their own height" : "height $(model.height)", ")")

"""
PyLaia's `ImagePoolingSequencer` along the width: the features of each column, `rows` high, as one vector, channel
after channel, each channel's rows in order; the height pooled to `rows` first, as PyTorch's adaptive pooling pools it,
by `pooling` `:avg` or `:max`, or, with `:none`, the height `rows` already.
"""
struct ColumnFeatures
	rows::Int
	pooling::Symbol
end

function (layer::ColumnFeatures)(x::Array{Float32, 4})
	width, height, channels, batch = size(x)
	if layer.pooling === :none
		height == layer.rows || throw(ArgumentError("The network takes lines $(layer.rows) rows high after its convolutions, not $(height)."))
	else
		pooled = Array{Float32, 4}(undef, width, layer.rows, channels, batch)
		for r in 1:layer.rows
			rows = pooled_rows(r, height, layer.rows)
			slab = view(x, :, rows, :, :)
			pooled[:, r, :, :] = layer.pooling === :avg ? dropdims(sum(slab; dims = 2); dims = 2) ./ length(rows) :
				dropdims(maximum(slab; dims = 2); dims = 2)
		end
		x = pooled
	end
	reshape(x, width, 1, layer.rows * channels, batch)
end

# The rows of a height of `height` that the `r`-th of `rows` pools, as PyTorch's adaptive pooling takes them
pooled_rows(r::Int, height::Int, rows::Int) = fld((r - 1) * height, rows) + 1:cld(r * height, rows)

# A value of PyLaia's settings as it is: jsonargparse's types of numbers (PositiveInt, ClosedUnitInterval...) unwrapped,
# lists and tuples value by value
function pylaia_value(x)
	x isa PickleObject && x.callable isa PickleGlobal && x.callable.mod == "jsonargparse.typing" && return pylaia_value(only(x.arguments))
	x isa Union{AbstractVector, Tuple} && return Any[pylaia_value(v) for v in x]
	x
end

# A setting of one or two dimensions as PyTorch's order (height, width)
pylaia_pair(x) = x isa Integer ? (Int(x), Int(x)) : (Int(x[1]), Int(x[2]))

# The activations of PyLaia's convolution blocks Seshat computes
const PYLAIA_ACTIVATIONS = Dict("LeakyReLU" => :leaky_relu, "ReLU" => :relu, "Tanh" => :tanh)

"""
The activation `activation` of a convolution block, as Seshat computes it: a leaky ReLU of the slope of the setting
`cnn_leaky_slope`, which PyLaia does not have, of Achim Rabus's CRNNs (0.2), or else of PyTorch's default (0.01).
"""
function pylaia_activation(activation::PickleGlobal, settings::AbstractDict, source::AbstractString)
	name = PYLAIA_ACTIVATIONS[activation.name]
	name === :leaky_relu || return name
	slope = Float32(get(settings, "cnn_leaky_slope", LEAKY_SLOPE))
	leaky = findfirst(==(slope), LEAKY_SLOPES)
	leaky === nothing && error("$(source) has leaky ReLUs of slope $(slope), which Seshat does not compute: only $(join(sort(collect(values(LEAKY_SLOPES))), " and ")).")
	leaky
end

"""
	read_syms(path) -> Vector{String}

The output labels of a PyLaia model from its `syms.txt`, a symbol and its number on each line: the text of each label
by its number (from 0), `<ctc>`, the blank, as "", `<space>` as a space.
"""
read_syms(path::AbstractString) = open(io -> read_syms(io, path), path)

# The labels of the lines of `io`, a syms.txt read from `path`
function read_syms(io::IO, path::AbstractString)
	entries = Tuple{String, Int}[]
	for line in eachline(io)
		isempty(strip(line)) && continue
		parts = rsplit(rstrip(line), ' '; limit = 2)
		length(parts) == 2 || throw(ArgumentError("$(path): the line $(repr(line)) is not a symbol and its number."))
		push!(entries, (String(parts[1]), parse(Int, parts[2])))
	end
	codec = fill("", maximum(last, entries) + 1)
	for (symbol, number) in entries
		codec[number + 1] = symbol == "<ctc>" ? "" : symbol == "<space>" ? " " : symbol
	end
	any(((symbol, number),) -> symbol == "<ctc>" && number == 0, entries) ||
		throw(ArgumentError("$(path) does not give the blank, <ctc>, the number 0."))
	codec
end

"""
	is_pylaia_folder(path) -> Bool

Whether `path` is the folder of a PyLaia model, as PyLaia publishes them: `model`, `weights.ckpt` and `syms.txt`.
"""
is_pylaia_folder(path::AbstractString) = isdir(path) && all(f -> isfile(joinpath(path, f)), ("model", "weights.ckpt", "syms.txt"))

"""
The height of the lines of a PyLaia model of the settings `settings`, as its convolutions and sequencer take them: the
rows of its sequencer `none-` times the height its strides and poolings divide by; `nothing` for a sequencer that pools
the height (`avgpool`, `maxpool`), which takes lines of any height.
"""
function pylaia_input_height(settings::AbstractDict)
	sequencer = match(r"^none-(?<rows>[1-9][0-9]*)$", string(get(settings, "image_sequencer", "")))
	sequencer === nothing && return nothing
	at(key, i) = (v = settings[key]; v isa AbstractVector ? v[i] : v)
	divided = prod(1:length(settings["cnn_num_features"])) do i
		(sh, _), (ph, pw) = pylaia_pair(at("cnn_stride", i)), pylaia_pair(at("cnn_poolsize", i))
		sh * (ph * pw >= 2 ? ph : 1)
	end
	parse(Int, sequencer[:rows]) * divided
end

"""
The architecture of the PyLaia model of `path`, its folder or an ONNX file Seshat saved it to, as
[`model_specification`](@ref) gives it, read without its weights: a recognition model of the architecture `"LaiaCRNN"`,
its input grey (one channel), as high as its convolutions and sequencer take it, or 0 for a folder whose sequencer
pools the height, which reads each line at its own height, and as its `alphabet` the text of each of its labels after the blank, from `syms.txt`.
"""
function pylaia_specification(path::AbstractString)
	if is_pylaia_folder(path)
		description = read_pytorch_object(joinpath(path, "model"))
		description isa AbstractDict && haskey(description, "kwargs") || error("$(joinpath(path, "model")) gives no settings of a network.")
		settings = Dict{String, Any}(String(k) => pylaia_value(v) for (k, v) in description["kwargs"])
		codec = read_syms(joinpath(path, "syms.txt"))
		height = something(pylaia_input_height(settings), 0)
	else
		bytes = read(path)
		metadata = onnx_metadata(view(bytes, 1:length(bytes)))
		codec = read_syms(IOBuffer(metadata["labels"]), path)
		height = Int(JSON.parse(metadata["seshat_pylaia"])["height"])
	end
	(task = "recognition", architecture = "LaiaCRNN", vgsl = "", height = height, channels = 1,
		layers = vgsl_layer.(SubString{String}[]), alphabet = codec[2:end], normalisation = nothing,
		classes = Dict{String, Vector{String}}(), class_mapping = Dict{String, Dict{String, Int}}(), topline = nothing,
		bounding_regions = String[], widths = Int[])
end

"""
	load_pylaia(folder; height = nothing, name = basename(folder)) -> PyLaiaRecogniser

The PyLaia model of `folder`: LaiaCRNN built from the settings of its file `model` (as PyLaia's `torch.save` writes
them), its weights from `weights.ckpt` (PyTorch Lightning's checkpoint, its `state_dict`), its labels from `syms.txt`.
Each batch normalisation, with the running mean and variance of its training and PyTorch's epsilon of 1e-5, is folded
into the weights and bias of the convolution before it for recognition, and kept apart for fine-tuning, with dropout
where PyLaia's training has it: before each convolution (`cnn_dropout`), before each LSTM layer (`rnn_dropout`) and
before the output layer (`lin_dropout`). Its lines are scaled to the height at which its convolutions
leave the rows its sequencer takes (`none-16` after pooling by 8 in height: 128); with a sequencer that pools the
height (`avgpool`, `maxpool`), which takes lines of any height, to `height` when it is given, else not at all: each
line is then read at its own height, as PyLaia reads it (its model's height 0). Read are grey lines (one input channel), lines along the width (not `vertical_text`),
convolutions without dilation, LSTMs, and LeakyReLU, ReLU and tanh activations; others are an error.
"""
function load_pylaia(folder::AbstractString; height::Union{Nothing, Integer} = nothing, name::AbstractString = basename(rstrip(folder, '/')))
	is_pylaia_folder(folder) || throw(ArgumentError("$(folder) is not the folder of a PyLaia model: it needs model, weights.ckpt and syms.txt."))
	source = joinpath(folder, "model")
	description = read_pytorch_object(source)
	description isa AbstractDict && get(description, "name", nothing) == "LaiaCRNN" ||
		error("$(source) does not describe a LaiaCRNN network, the only one of PyLaia Seshat reads.")
	isempty(get(description, "args", ())) || error("$(source) gives its settings by position, which Seshat does not read.")
	settings = Dict{String, Any}(String(k) => pylaia_value(v) for (k, v) in description["kwargs"])
	checkpoint = read_pytorch_object(joinpath(folder, "weights.ckpt"))
	state = checkpoint isa AbstractDict && haskey(checkpoint, "state_dict") ? checkpoint["state_dict"] : checkpoint
	state isa AbstractDict || error("$(joinpath(folder, "weights.ckpt")) holds no weights.")
	tensors = Dict{String, Tensor}(replace(String(k), r"^model\." => "") => v for (k, v) in state if v isa Tensor)
	tracked = Dict{String, Int64}(replace(String(k), r"^model\." => "") => only(v.values) for (k, v) in state
		if v isa LongTensor && endswith(String(k), "num_batches_tracked") && length(v.values) == 1)
	kept = Dict{String, Any}("tracked" => tracked)
	for key in ("epoch", "global_step")
		checkpoint isa AbstractDict && get(checkpoint, key, nothing) isa Integer && (kept[key] = Int(checkpoint[key]))
	end
	pylaia_model(settings, tensors, read_syms(joinpath(folder, "syms.txt")), kept, height, String(name), source,
		joinpath(folder, "weights.ckpt"))
end

"""
The PyLaia model of the settings `settings` (as its file `model` gives them, read from `source`), of the weights
`tensors` (by PyTorch's names, without `model.`, read from `weights_source`), of the labels `codec`, keeping `kept`
([`PyLaiaRecogniser`](@ref)), to which the input and recurrent biases of its LSTMs are added as they are read.
"""
function pylaia_model(settings::Dict{String, Any}, tensors::AbstractDict{String, Tensor}, codec::Vector{String},
		kept::Dict{String, Any}, height::Union{Nothing, Integer}, name::String, source::AbstractString, weights_source::AbstractString)
	setting(key) = haskey(settings, key) ? settings[key] : error("$(source) does not give the setting $(key).")
	setting("num_input_channels") == 1 || error("$(source) is a model of lines in colour, which Seshat does not read: only grey ones.")
	get(settings, "vertical_text", false) === false || error("$(source) is a model of vertical lines, which Seshat does not read.")
	setting("num_output_labels") == length(codec) ||
		error("$(source) gives $(setting("num_output_labels")) output labels, its symbols $(length(codec)).")
	biases = Dict{String, NTuple{2, Vector{Float32}}}()
	kept = merge(kept, Dict{String, Any}("biases" => biases))
	layers = Any[]
	channels = 1
	pooled_height = 1
	blocks = length(setting("cnn_num_features"))
	for i in 0:blocks - 1
		at(key) = (v = setting(key); v isa AbstractVector ? v[i + 1] : v)
		out = Int(at("cnn_num_features"))
		(kh, kw), (sh, sw), dilation, (ph, pw) = pylaia_pair(at("cnn_kernel_size")), pylaia_pair(at("cnn_stride")),
			pylaia_pair(at("cnn_dilation")), pylaia_pair(at("cnn_poolsize"))
		dilation == (1, 1) || error("Block $(i) of $(source) is a dilated convolution, which Seshat does not compute.")
		activation = at("cnn_activation")
		activation isa PickleGlobal && haskey(PYLAIA_ACTIVATIONS, activation.name) ||
			error("Block $(i) of $(source) has an activation ($(activation)) Seshat does not compute.")
		prefix = "conv.$(i)."
		weight = reshape(tensor(tensors, prefix * "conv.weight", (out, channels, kh, kw), weights_source), kw, kh, channels, out)
		if at("cnn_batchnorm") === true
			norm = BatchNorm(tensor(tensors, prefix * "batchnorm.running_mean", (out,), weights_source),
				tensor(tensors, prefix * "batchnorm.running_var", (out,), weights_source),
				tensor(tensors, prefix * "batchnorm.weight", (out,), weights_source),
				tensor(tensors, prefix * "batchnorm.bias", (out,), weights_source), 1.0f-5)
			bias = Float32[]
		else
			norm = nothing
			bias = tensor(tensors, prefix * "conv.bias", (out,), weights_source)
		end
		add_dropout!(layers, at("cnn_dropout"))
		push!(layers, PyLaiaConvolution(weight, bias, norm, ((kw - 1) ÷ 2, (kh - 1) ÷ 2), (sw, sh), pylaia_activation(activation, settings, source)))
		pooled_height *= sh
		if ph * pw >= 2
			push!(layers, MaxPool((pw, ph), (pw, ph)))
			pooled_height *= ph
		end
		channels = out
	end
	sequencer = match(r"^(?<pooling>avgpool|maxpool|none)-(?<rows>[1-9][0-9]*)$", string(setting("image_sequencer")))
	sequencer === nothing && error("$(source) has a sequencer ($(setting("image_sequencer"))) Seshat does not read.")
	rows = parse(Int, sequencer[:rows])
	pooling = Dict("avgpool" => :avg, "maxpool" => :max, "none" => :none)[sequencer[:pooling]]
	push!(layers, ColumnFeatures(rows, pooling))
	if pooling === :none
		height === nothing || height == rows * pooled_height ||
			throw(ArgumentError("$(source) takes lines $(rows * pooled_height) pixels high, not $(height)."))
		height = rows * pooled_height
	else
		# lines of any height: scaled to `height` when it is given, else each read at its own height (0)
		height = something(height, 0)
		height >= 0 || throw(ArgumentError("The height of the lines is 0 (their own) or more, not $(height)."))
	end
	rnn = setting("rnn_type")
	rnn isa PickleGlobal && rnn.name == "LSTM" || error("$(source) has a recurrent network ($(rnn)) Seshat does not compute: only an LSTM.")
	hidden = Int(setting("rnn_units"))
	inputs = rows * channels
	for l in 0:Int(setting("rnn_layers")) - 1
		directions = map(("", "_reverse")) do suffix
			input = rowmajor(tensor(tensors, "rnn.weight_ih_l$(l)$(suffix)", (4hidden, inputs), weights_source), 4hidden)
			recurrent = rowmajor(tensor(tensors, "rnn.weight_hh_l$(l)$(suffix)", (4hidden, hidden), weights_source), 4hidden)
			ih = tensor(tensors, "rnn.bias_ih_l$(l)$(suffix)", (4hidden,), weights_source)
			hh = tensor(tensors, "rnn.bias_hh_l$(l)$(suffix)", (4hidden,), weights_source)
			biases["rnn.bias_ih_l$(l)$(suffix)"] = (copy(ih), copy(hh))
			bias = ih .+ hh
			LSTMDirection(input, recurrent, bias)
		end
		# PyLaia's dropout before the LSTM, and PyTorch's between its layers
		add_dropout!(layers, setting("rnn_dropout"))
		push!(layers, BidirectionalLSTM(directions[1], directions[2]))
		inputs = 2hidden
	end
	add_dropout!(layers, setting("lin_dropout"))
	push!(layers, Linear(rowmajor(tensor(tensors, "linear.weight", (length(codec), 2hidden), weights_source), length(codec)),
		tensor(tensors, "linear.bias", (length(codec),), weights_source)))
	PyLaiaRecogniser(layers, codec, Int(height), settings, name, kept)
end

"""
The line `line` of `image` as a PyLaia model reads it: the pixels of the box from the least to less than the greatest x
and y of its outline, cut to the page, as Teklia's lines are cut from their pages.
"""
line_cut(model::PyLaiaRecogniser, image::Array{UInt8, 3}, line::TextLine) = outline_box_cut(image, line)

# A dropout of `p` (of each value, as PyTorch's `F.dropout`) after the layers, unless `p` is 0
add_dropout!(layers::Vector{Any}, p) = (0 < p < 1 && push!(layers, Dropout(Float64(p), 1)); layers)

# The narrowest line the network reads: as many columns as its poolings and strides take together
pylaia_minimum_width(model::PyLaiaRecogniser) =
	prod((layer isa MaxPool ? layer.window[1] : layer isa Convolution ? layer.stride[1] : 1) for layer in model.layers)

# The lowest line the network reads: as many rows as its poolings and strides take together
pylaia_minimum_height(model::PyLaiaRecogniser) =
	prod((layer isa MaxPool ? layer.window[2] : layer isa Convolution ? layer.stride[2] : 1) for layer in model.layers)

"""
The line image `cut` (bands, width, height) in grey (Pillow's `convert("L")`), scaled to the model's height by Pillow's
Lanczos filter, its width in proportion, rounded down, as PyLaia's `ToImageTensor` scales a line to a fixed height, or
for a model of height 0 not scaled, as PyLaia reads a line of a model whose sequencer pools the height; a line narrower
than the network reads padded with white on both sides, as PyLaia pads it, and a line of a model of height 0 lower than
the network reads padded with white above and below; `nothing` for a line of no width or height.
"""
function line_image(model::PyLaiaRecogniser, cut::Array{UInt8, 3})
	w, h = size(cut, 2), size(cut, 3)
	(w == 0 || h == 0 || (model.height > 0 && trunc(Int, w * model.height / h) == 0)) && return nothing
	scaled = model.height == 0 ? grey(cut) : scaled_line(cut, model.height; pad = 0)
	narrowest, lowest = pylaia_minimum_width(model), model.height == 0 ? pylaia_minimum_height(model) : 0
	size(scaled, 1) >= narrowest && size(scaled, 2) >= lowest && return scaled
	padded = fill(0xff, max(narrowest, size(scaled, 1)), max(lowest, size(scaled, 2)))
	left, top = (size(padded, 1) - size(scaled, 1)) ÷ 2, (size(padded, 2) - size(scaled, 2)) ÷ 2
	padded[left + 1:left + size(scaled, 1), top + 1:top + size(scaled, 2)] = scaled
	padded
end

"""
The prepared line `image` (width, height) as PyLaia's network takes it (height, width): inverted, 1 - x/255; or, for a
model of centred input, as Achim Rabus's CRNNs take it, from −1 to 1, (x/255 − 0.5)/0.5, as torchvision's `ToTensor`
and `Normalize(0.5, 0.5)` compute it.
"""
network_input(model::PyLaiaRecogniser, image::AbstractMatrix{UInt8}) = centred_input(model) ?
	permutedims((Float32.(image) ./ 255.0f0 .- 0.5f0) ./ 0.5f0) : permutedims((255 .- Float32.(image)) ./ 255)

# Whether the model takes its lines from −1 to 1, not inverted (its setting `input_normalisation`, `"centred"`), as
# Achim Rabus's CRNNs do, or, as PyLaia's models, inverted from 0 to 1
centred_input(model::PyLaiaRecogniser) = get(model.settings, "input_normalisation", "inverted") == "centred"

function network_output(model::PyLaiaRecogniser, input::AbstractMatrix{<:Real})
	x = run_layers(model.layers, reshape(Float32.(permutedims(input)), size(input, 2), size(input, 1), 1, 1))
	# in the CPU's memory, where the line is decoded
	on_host(NNlib.softmax(permutedims(x[:, 1, :, 1]); dims = 1))
end

function network_outputs(model::PyLaiaRecogniser, inputs::AbstractVector)
	outputs = lines_together(model.layers, inputs)
	outputs === nothing || return outputs
	# on a device, the lines one after another, each read in parallel there
	all(layer_on_host, model.layers) ? invoke(network_outputs, Tuple{AbstractRecogniser, AbstractVector}, model, inputs) :
		Any[network_output(model, input) for input in inputs]
end

decode(model::PyLaiaRecogniser, probabilities::AbstractMatrix{Float32}) = ctc_greedy(model.codec, probabilities)

labels(model::PyLaiaRecogniser) = model.codec

"""
The input and recurrent biases of the direction `direction` of an LSTM of `model`, whose input bias is named `name`: as
they were read, each with half of the change of their sum, as PyTorch, which gives both the same gradient, changes
each; for a model with no biases read, the sum as the recurrent bias, the input's 0.
"""
function lstm_biases(model::PyLaiaRecogniser, name::AbstractString, direction::LSTMDirection)
	biases = get(model.kept, "biases", Dict{String, NTuple{2, Vector{Float32}}}())
	ih, hh = get(biases, name, (zeros(Float32, length(direction.bias)), copy(direction.bias)))
	change = (direction.bias .- (ih .+ hh)) ./ 2
	ih .+ change, hh .+ change
end

"""
The `syms.txt` of `model`: each output label and its number, one a line, `<ctc>` the blank, the first, and `<space>`
the space.
"""
function pylaia_syms(model::PyLaiaRecogniser)
	first(model.codec) == "" || throw(ArgumentError("The first label of a PyLaia model is the blank."))
	symbols = map(enumerate(model.codec)) do (k, label)
		k == 1 && return "<ctc>"
		label == " " && return "<space>"
		(isempty(label) || any(isspace, label)) &&
			throw(ArgumentError("The label $(k - 1), $(repr(label)), cannot be written in syms.txt: it is empty or has a space in it."))
		label
	end
	join(("$(symbol) $(k - 1)\n" for (k, symbol) in enumerate(symbols)))
end

# The settings of LaiaCRNN in the order of its arguments, as PyLaia writes them in `model`
const LAIA_SETTINGS = ("num_input_channels", "num_output_labels", "cnn_num_features", "cnn_kernel_size", "cnn_stride",
	"cnn_dilation", "cnn_activation", "cnn_poolsize", "cnn_dropout", "cnn_batchnorm", "image_sequencer", "rnn_units",
	"rnn_layers", "rnn_dropout", "lin_dropout", "rnn_type", "vertical_text", "use_masks")

"""
The `state_dict` of `model` as PyLaia's LaiaCRNN names its tensors in PyTorch Lightning's checkpoint (`model.` before
each name), in PyTorch's order and layout: each convolution block's convolution and batch normalisation, with the
running mean and variance of its training and the batches it counted; each LSTM's input and recurrent weights and
biases, the biases split as they were read, each with half of the change of their sum, as PyTorch, which gives both the
same gradient, changes each (a model with no biases read keeps their sum as the recurrent bias, the input's 0); and
the output layer.
"""
function pylaia_state(model::PyLaiaRecogniser)
	entries = Pair{Any, Any}[]
	add(name, x) = push!(entries, "model." * name => x)
	tracked = get(model.kept, "tracked", Dict{String, Int64}())
	block, lstm = 0, 0
	for layer in model.network
		if layer isa PyLaiaConvolution
			prefix = "conv.$(block)."
			kw, kh, in, out = size(layer.weight)
			add(prefix * "conv.weight", Tensor([out, in, kh, kw], vec(layer.weight)))
			if layer.norm === nothing
				add(prefix * "conv.bias", Tensor([out], copy(layer.bias)))
			else
				norm = layer.norm
				add(prefix * "batchnorm.weight", Tensor([out], copy(norm.weight)))
				add(prefix * "batchnorm.bias", Tensor([out], copy(norm.bias)))
				add(prefix * "batchnorm.running_mean", Tensor([out], copy(norm.mean)))
				add(prefix * "batchnorm.running_var", Tensor([out], copy(norm.variance)))
				add(prefix * "batchnorm.num_batches_tracked", LongTensor(Int[], [get(tracked, prefix * "batchnorm.num_batches_tracked", 0)]))
			end
			block += 1
		elseif layer isa BidirectionalLSTM
			for (suffix, direction) in (("", layer.forward), ("_reverse", layer.backward))
				add("rnn.weight_ih_l$(lstm)$(suffix)", Tensor(collect(size(direction.input)), row_major(direction.input)))
				add("rnn.weight_hh_l$(lstm)$(suffix)", Tensor(collect(size(direction.recurrent)), row_major(direction.recurrent)))
				ih, hh = lstm_biases(model, "rnn.bias_ih_l$(lstm)$(suffix)", direction)
				add("rnn.bias_ih_l$(lstm)$(suffix)", Tensor([length(ih)], ih))
				add("rnn.bias_hh_l$(lstm)$(suffix)", Tensor([length(hh)], hh))
			end
			lstm += 1
		elseif layer isa Linear
			add("linear.weight", Tensor(collect(size(layer.weight)), row_major(layer.weight)))
			add("linear.bias", Tensor([length(layer.bias)], copy(layer.bias)))
		end
	end
	entries
end

"""
	save_model(folder, model::PyLaiaRecogniser) -> folder

Writes the PyLaia model `model` to the folder `folder` (made if it is not there) as PyLaia publishes its models, so
that PyLaia 1.1.2 reads it (`pylaia-htr-decode-ctc`) and trains it further (`pylaia-htr-train-ctc`, with
`--train.pretrain` and the checkpoint), and [`load_model`](@ref) reads it:

- `model`: LaiaCRNN's settings, as PyLaia writes them with `torch.save` (`module`, `name`, `args` and `kwargs`), its
  number of output labels as the model now has them;
- `weights.ckpt`: a checkpoint of PyTorch Lightning, in PyTorch's ZIP format, with the weights of the network
  ([`pylaia_state`](@ref)), the epoch and step of the model's training as they were read, no state of an optimiser or
  a schedule, and the entries of the callbacks of PyLaia's training (`ModelCheckpoint`, `EarlyStopping`, at its
  patience of 20) which its training from a checkpoint reads;
- `syms.txt`: each output label and its number, `<ctc>` the blank and `<space>` the space.

A file of the folder of the same name is replaced; its other files (as a language model) are left as they are. A
`folder` ending with `.onnx` is written as an ONNX file instead ([`save_onnx`](@ref)).
"""
function save_model(folder::AbstractString, model::PyLaiaRecogniser)
	endswith(lowercase(folder), ".onnx") && return save_onnx(folder, model)
	isfile(folder) && throw(ArgumentError("$(folder) is a file: a PyLaia model is saved as a folder."))
	length(model.codec) == length(last(model.network).bias) ||
		throw(ArgumentError("The model has $(length(model.codec)) labels but its output layer $(length(last(model.network).bias))."))
	symbols = pylaia_syms(model)
	settings = copy(model.settings)
	settings["num_output_labels"] = length(model.codec)
	names = vcat([k for k in LAIA_SETTINGS if haskey(settings, k)], sort([k for k in keys(settings) if !(k in LAIA_SETTINGS)]))
	description = PickleDict(Pair{Any, Any}["module" => "laia.models.htr.laia_crnn", "name" => "LaiaCRNN", "args" => (),
		"kwargs" => PickleDict(Pair{Any, Any}[k => settings[k] for k in names], false)], false)
	infinite = Tensor(Int[], [Inf32])
	callbacks = PickleDict(Pair{Any, Any}[
		PickleGlobal("pytorch_lightning.callbacks.model_checkpoint", "ModelCheckpoint") => PickleDict(Pair{Any, Any}[
			"monitor" => "va_cer", "best_model_score" => infinite, "best_model_path" => "", "current_score" => infinite,
			"dirpath" => nothing], false),
		PickleGlobal("pytorch_lightning.callbacks.early_stopping", "EarlyStopping") => PickleDict(Pair{Any, Any}[
			"wait_count" => 0, "stopped_epoch" => 0, "best_score" => infinite, "patience" => 20], false)], false)
	checkpoint = PickleDict(Pair{Any, Any}["epoch" => get(model.kept, "epoch", 0), "global_step" => get(model.kept, "global_step", 0),
		"pytorch-lightning_version" => "1.4.2", "state_dict" => PickleDict(pylaia_state(model), true), "callbacks" => callbacks,
		"optimizer_states" => Any[], "lr_schedulers" => Any[]], false)
	mkpath(folder)
	save_pytorch_object(joinpath(folder, "model"), description)
	save_pytorch_object(joinpath(folder, "weights.ckpt"), checkpoint)
	write(joinpath(folder, "syms.txt"), symbols)
	folder
end

saved_name(model::PyLaiaRecogniser, stem::AbstractString) = stem
model_save_path(folder::AbstractString, name::AbstractString, model::PyLaiaRecogniser) = joinpath(folder, name)
