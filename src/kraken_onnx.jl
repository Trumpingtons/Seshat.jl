# A model in Kraken's format, for recognition or for segmentation, as an ONNX graph (opset 17), which ONNX Runtime and
# the other runtimes of ONNX run, written with pylaia_onnx.jl's builder, and read back by Seshat as the model it was
# written from. The graph is the network as Seshat computes it after Kraken 7.2 (kraken/lib/vgsl/layers.py): the
# convolutions, max-poolings, group normalisations, reshapes, bidirectional LSTMs along the width or the height, and
# the output layer; for recognition, lines padded to the widest read as each is read alone, with Kraken's softmax; for
# segmentation, one page, its maps upsampled to the page as PyTorch's nearest interpolation upsamples them, then put
# through a sigmoid (kraken/lib/vgsl/spred.py). Kraken has no ONNX export of its own.

"""The dimension `j` (from 0) of `x`, a tensor of one 64-bit integer, added to the graph; its name."""
dimension!(b::ONNXBuilder, x::String, j::Int) = node!(b, "Gather", [node!(b, "Shape", [x]), integers!(b, [j])])

"""A constant of 32-bit floats of the dimensions `dims` added to the graph; its name."""
floats!(b::ONNXBuilder, dims::AbstractVector{<:Integer}, values::AbstractVector{<:Real}) =
	initializer!(b, "constant_$(length(b.initializers))", dims, Float32.(values))

"""
The size, in PyTorch's order, of a tensor of the size `shape` after Kraken's reshape `layer`, as `reshape_layer`
computes it.
"""
function reshaped_size(shape::NTuple{4, Int}, layer::Reshape)
	split = reshape_split(shape, layer.source, layer.part_a, layer.part_b)
	known = prod(s for s in split if s != -1; init = 1)
	split = map(s -> s == -1 ? prod(shape) ÷ known : s, split)
	perm, dest = reshape_permutation(layer)
	reshape_merge(ntuple(i -> split[perm[i] + 1], 5), dest)
end

"""The permutation (from 0, in PyTorch's order) of the five dimensions of Kraken's reshape `layer`, and the first of the two it merges."""
function reshape_permutation(layer::Reshape)
	src, dest = layer.source, layer.low
	if layer.high != src
		dest = layer.high
	else
		src += 1
	end
	perm = collect(0:4)
	step = dest > src ? 1 : -1
	for k in src:step:dest - step
		perm[k + 1], perm[k + step + 1] = perm[k + step + 1], perm[k + 1]
	end
	perm, dest
end

"""`x` (lines, channels, height, width) reshaped as Kraken's reshape `layer` reshapes it, as `reshape_layer`; the name of the output."""
function onnx_reshape!(b::ONNXBuilder, x::String, layer::Reshape)
	parts = String[]
	for i in 0:3
		i == layer.source ? push!(parts, integers!(b, [layer.part_a]), integers!(b, [layer.part_b])) : push!(parts, dimension!(b, x, i))
	end
	y = node!(b, "Reshape", [x, node!(b, "Concat", parts, "axis" => 0)])
	perm, dest = reshape_permutation(layer)
	perm == 0:4 || (y = node!(b, "Transpose", [y], "perm" => perm))
	merged = [i == dest ? node!(b, "Mul", [dimension!(b, y, i), dimension!(b, y, i + 1)]) : dimension!(b, y, i) for i in 0:4 if i != dest + 1]
	node!(b, "Reshape", [y, node!(b, "Concat", merged, "axis" => 0)])
end

"""
`x` (lines, channels, height, width) normalised by the group normalisation `layer`, as PyTorch normalises each line
alone: the mean and variance of each group of channels of each line over its rows and the columns before its width `w`
(the padding left out), with PyTorch's epsilon of 1e-5; then scaled and shifted, channel by channel, by the tensors
`name.weight` and `name.bias`. `rows` is the height of `x`.
"""
function onnx_group_norm!(b::ONNXBuilder, x::String, w::String, layer::GroupNorm, rows::Int, name::AbstractString)
	channels = length(layer.weight)
	inside = node!(b, "Less", [positions!(b, x, 3), node!(b, "Unsqueeze", [w, integers!(b, [1])])])
	mask = node!(b, "Expand", [node!(b, "Unsqueeze", [node!(b, "Cast", [inside], "to" => ONNX_FLOAT), integers!(b, [1, 2])]), node!(b, "Shape", [x])])
	grouped(t) = node!(b, "Reshape", [t, integers!(b, [0, layer.groups, -1])])
	mask = grouped(mask)
	# the values of each group of each line: its channels × rows × its width
	count = node!(b, "Unsqueeze", [node!(b, "Mul", [node!(b, "Cast", [w], "to" => ONNX_FLOAT),
		floats!(b, Int[], [channels ÷ layer.groups * rows])]), integers!(b, [1, 2])])
	total(t) = node!(b, "ReduceSum", [t, integers!(b, [2])], "keepdims" => 1)
	values = grouped(x)
	mean = node!(b, "Div", [total(node!(b, "Mul", [values, mask])), count])
	centred = node!(b, "Sub", [values, mean])
	inside_centred = node!(b, "Mul", [centred, mask])
	variance = node!(b, "Div", [total(node!(b, "Mul", [inside_centred, inside_centred])), count])
	y = node!(b, "Div", [centred, node!(b, "Sqrt", [node!(b, "Add", [variance, floats!(b, Int[], [1e-5])])])])
	y = node!(b, "Reshape", [y, node!(b, "Shape", [x])])
	y = node!(b, "Mul", [y, initializer!(b, name * ".weight", [channels, 1, 1], layer.weight)])
	node!(b, "Add", [y, initializer!(b, name * ".bias", [channels, 1, 1], layer.bias)])
end

"""
`x` (pages, channels, height, width) normalised by the group normalisation `layer` over all its columns, as PyTorch
normalises a page: an instance normalisation of each group of channels, with PyTorch's epsilon of 1e-5, then scaled
and shifted, channel by channel, by the tensors `name.weight` and `name.bias`.
"""
function onnx_group_norm!(b::ONNXBuilder, x::String, ::Nothing, layer::GroupNorm, rows::Int, name::AbstractString)
	channels, groups = length(layer.weight), layer.groups
	y = node!(b, "Reshape", [x, integers!(b, [0, groups, -1])])
	y = node!(b, "InstanceNormalization", [y, floats!(b, [groups], ones(groups)), floats!(b, [groups], zeros(groups))], "epsilon" => 1f-5)
	y = node!(b, "Reshape", [y, node!(b, "Shape", [x])])
	y = node!(b, "Mul", [y, initializer!(b, name * ".weight", [channels, 1, 1], layer.weight)])
	node!(b, "Add", [y, initializer!(b, name * ".bias", [channels, 1, 1], layer.bias)])
end

"""
`x` (lines, channels, height, width) through the bidirectional LSTM `layer`, whose tensors ONNX joins as `name.W`,
`name.R` and `name.B` (each direction's input and recurrent biases apart, `ih` and `hh` of the forward direction then
`ih_reverse` and `hh_reverse` of the backward one, in PyTorch's order of the gates): along the width, each row of each
line read to its width `w` (each row read whole for `w` nothing), as a line is read alone, or along the height
(`layer.vertical`), each column read whole; (lines, 2 × units, height, width), the forward hidden state before the
backward one.
"""
function onnx_lstm!(b::ONNXBuilder, x::String, w::Union{String, Nothing}, layer::BidirectionalLSTM, name::AbstractString, biases)
	h, inputs = size(layer.forward.recurrent, 2), size(layer.forward.input, 2)
	gates = onnx_gates(h)
	directions = (layer.forward, layer.backward)
	weights = reduce(vcat, [row_major(d.input[gates, :]) for d in directions])
	recurrent = reduce(vcat, [row_major(d.recurrent[gates, :]) for d in directions])
	joined = reduce(vcat, [vcat(ih[gates], hh[gates]) for (ih, hh) in biases])
	tensors = [initializer!(b, name * ".W", [2, 4h, inputs], weights), initializer!(b, name * ".R", [2, 4h, h], recurrent),
		initializer!(b, name * ".B", [2, 8h], joined)]
	if layer.vertical
		# each column of each line a sequence along the height: (height, lines × width, channels)
		sequences = node!(b, "Reshape", [node!(b, "Transpose", [x], "perm" => [2, 0, 3, 1]), integers!(b, [0, -1, inputs])])
		y = node!(b, "LSTM", [sequences; tensors], "hidden_size" => h, "direction" => "bidirectional")
		y = node!(b, "Transpose", [y], "perm" => [0, 2, 1, 3])
		y = node!(b, "Reshape", [y, node!(b, "Concat", [integers!(b, [0]), dimension!(b, x, 0), dimension!(b, x, 3), integers!(b, [2h])], "axis" => 0)])
		return node!(b, "Transpose", [y], "perm" => [1, 3, 0, 2])
	end
	# each row of each line a sequence along the width, as long as the line: (width, lines × height, channels)
	sequences = node!(b, "Reshape", [node!(b, "Transpose", [x], "perm" => [3, 0, 2, 1]), integers!(b, [0, -1, inputs])])
	if w !== nothing
		rows = node!(b, "Concat", [dimension!(b, x, 0), dimension!(b, x, 2)], "axis" => 0)
		lengths = node!(b, "Reshape", [node!(b, "Expand", [node!(b, "Unsqueeze", [w, integers!(b, [1])]), rows]), integers!(b, [-1])])
		push!(tensors, node!(b, "Cast", [lengths], "to" => ONNX_INT32))
	end
	y = node!(b, "LSTM", [sequences; tensors], "hidden_size" => h, "direction" => "bidirectional")
	y = node!(b, "Transpose", [y], "perm" => [0, 2, 1, 3])
	y = node!(b, "Reshape", [y, node!(b, "Concat", [integers!(b, [0]), dimension!(b, x, 0), dimension!(b, x, 2), integers!(b, [2h])], "axis" => 0)])
	node!(b, "Transpose", [y], "perm" => [1, 3, 2, 0])
end

"""
The activation `activation` of a convolution of Seshat's on `x` as an ONNX node; the name of its output. A sigmoid is
not applied, as Seshat's `activate` does not apply it: Kraken keeps the outputs of a convolution with a sigmoid as logits.
"""
function onnx_activation!(b::ONNXBuilder, x::String, activation::Symbol)
	activation in (:linear, :sigmoid) && return x
	op = get(Dict(:relu => "Relu", :tanh => "Tanh"), activation, nothing)
	op === nothing && error("ONNX export does not take the activation $(activation).")
	node!(b, op, [x])
end

"""
The network of a model in Kraken's format, its layers `layers` of the VGSL blocks `blocks` and the input and recurrent
biases `biases` of its LSTMs, added to the graph on `x`, whose size, in PyTorch's order, is `shape` for one column: with
`w` the width of each line, the columns of each line from it on set to zero before each convolution and left out of
each group normalisation, so that each line is read as it is read alone; with `w` nothing, one page read whole. The
name of its output, the width of each line after it (nothing for a page), the size of the output for one column, and
whether it ends with an output layer of labels, whose softmax is the graph's output `probabilities`. Its tensors are
named as Kraken names them (`nn.C_0.co.weight`), but for each LSTM's, which ONNX joins (`nn.L_12.layer.W`, `.R`, `.B`),
and the output layer's weight, transposed (`nn.O_18.lin.weight_t`).
"""
function onnx_network!(b::ONNXBuilder, blocks::Vector{VGSLBlock}, layers::Vector{Any}, biases::AbstractDict, x::String,
		w::Union{String, Nothing}, shape::NTuple{4, Int})
	length(blocks) == length(layers) ||
		error("The model has $(length(layers)) layers but its VGSL specification $(length(blocks)) blocks.")
	# the input and recurrent biases of each LSTM as safetensors_layers reads them and save_model writes them (for a model
	# read from a Core ML file, which keeps their sum, as Kraken loads them)
	isempty(biases) && (biases = coreml_biases(blocks, layers))
	tensors = layer_tensors(blocks, layers, biases, "m")
	output = false
	for (block, layer) in zip(blocks, layers)
		name = "nn.$(block.name)"
		if layer isa Convolution
			kw, kh, in, out = size(layer.weight)
			(pw, ph), (sw, sh) = layer.pad, layer.stride
			w === nothing || (x = masked!(b, x, w))
			x = node!(b, "Conv", [x, initializer!(b, name * ".co.weight", [out, in, kh, kw], vec(layer.weight)),
				initializer!(b, name * ".co.bias", [out], layer.bias)], "kernel_shape" => [kh, kw], "pads" => [ph, pw, ph, pw],
				"strides" => [sh, sw], "dilations" => [1, 1])
			x = onnx_activation!(b, x, layer.activation)
			w === nothing || (w = onnx_width!(b, w, kw, pw, sw))
			shape = (1, out, fld(shape[3] + 2ph - kh, sh) + 1, 1)
		elseif layer isa MaxPool
			(pw, ph), (sw, sh) = layer.window, layer.stride
			x = node!(b, "MaxPool", [x], "kernel_shape" => [ph, pw], "strides" => [sh, sw])
			w === nothing || (w = onnx_width!(b, w, pw, 0, sw))
			shape = (1, shape[2], fld(shape[3] - ph, sh) + 1, 1)
		elseif layer isa GroupNorm
			x = onnx_group_norm!(b, x, w, layer, shape[3], name * ".layer")
		elseif layer isa Reshape
			x = onnx_reshape!(b, x, layer)
			shape = reshaped_size(shape, layer)
		elseif layer isa BidirectionalLSTM
			pairs = [(tensors["m.$(ih)"].values, tensors["m.$(hh)"].values)
				for (ih, hh) in (lstm_bias_names(block.name, false), lstm_bias_names(block.name, true))]
			x = onnx_lstm!(b, x, w, layer, name * ".layer", pairs)
			shape = (1, 2 * size(layer.forward.recurrent, 2), shape[3], 1)
		elseif layer isa Linear
			shape[3] == 1 || error("The network's output is $(shape[3]) rows high; Seshat reads a line from an output of one row.")
			labels, inputs = size(layer.weight)
			# each column a step: (width, lines, channels)
			x = node!(b, "Reshape", [node!(b, "Transpose", [x], "perm" => [3, 0, 2, 1]), integers!(b, [0, 0, -1])])
			x = node!(b, "MatMul", [x, initializer!(b, name * ".lin.weight_t", [inputs, labels], vec(layer.weight))])
			x = node!(b, "Add", [x, initializer!(b, name * ".lin.bias", [labels], layer.bias)])
			x = node!(b, "Softmax", [x], "axis" => 2; output = "probabilities")
			output = true
		elseif !(layer isa Dropout)
			error("ONNX export does not take a layer $(typeof(layer)) of a Kraken model.")
		end
	end
	x, w, shape, output
end

"""The graph (a GraphProto) of the nodes and tensors of `b`, named `name`, with the inputs and outputs `inputs` and `outputs`."""
function onnx_graph_message(b::ONNXBuilder, name::AbstractString, inputs::AbstractVector, outputs::AbstractVector)
	protobuf_message() do io
		foreach(n -> write_field(io, 1, n), b.nodes)
		write_field(io, 2, codeunits(name))
		foreach(t -> write_field(io, 5, t), b.initializers)
		foreach(i -> write_field(io, 11, i), inputs)
		foreach(o -> write_field(io, 12, o), outputs)
	end
end

"""
The ONNX graph of the recognition model `model` (a GraphProto): its inputs `image`, the lines (lines, channels, the
model's height, width), each as the network takes it (scaled to the model's height, 16 columns of paper on each side,
its values 1 − x/255, ink near 1, paper 0) and padded to the widest with 0, and `widths`, the width of each line before
the padding, from which on the columns of each line are set to zero before each convolution and left out of each group
normalisation, so that each line is read as it is read alone; its outputs `probabilities` (steps, lines, labels), the
softmax of the network's output, and `lengths`, the steps of each line, after which its values are those of the padding.
"""
function kraken_onnx_graph(model::LineRecogniser)
	b = ONNXBuilder()
	_, w, _, output = onnx_network!(b, vgsl_blocks(model.vgsl, "the model"), model.layers, model.biases, "image", "widths",
		(1, model.channels, model.height, 1))
	output || error("The model has no output layer: it is not a recognition model.")
	node!(b, "Identity", [w]; output = "lengths")
	onnx_graph_message(b, "TorchVGSLModel",
		[onnx_value_info("image", ONNX_FLOAT, Any["lines", model.channels, model.height, "width"]),
			onnx_value_info("widths", ONNX_INT64, Any["lines"])],
		[onnx_value_info("probabilities", ONNX_FLOAT, Any["steps", "lines", length(model.codec)]),
			onnx_value_info("lengths", ONNX_INT64, Any["lines"])])
end

"""
The ONNX graph of the segmentation model `model` (a GraphProto): its input `image`, the page (1, channels, the model's
height, width) as the network takes it (scaled to the model's height, its values from 0 to 1 with ink high), and its
output `heatmaps` (1, classes, the model's height, width), the network's output upsampled to the size of `image` as
PyTorch's nearest interpolation upsamples it (each row and column of the output that of the network's output at its
position times the ratio of their sizes, in single precision, rounded down), then put through a sigmoid, as Kraken
computes its heatmaps; the map of each kind of object at the index of `model.class_mapping`.
"""
function kraken_onnx_graph(model::BaselineSegmenter)
	any(l -> l isa Linear, model.layers) && error("The model has an output layer of labels: it is not a segmentation model.")
	b = ONNXBuilder()
	x, _, shape, _ = onnx_network!(b, vgsl_blocks(model.vgsl, "the model"), model.layers, model.biases, "image", nothing,
		(1, model.channels, model.height, 1))
	classes, rows = shape[2], shape[3]
	x = node!(b, "Sigmoid", [x])
	# the rows, of a known number, as Seshat's nearest computes them
	x = node!(b, "Gather", [x, integers!(b, [nearest(j, rows, model.height) for j in 0:model.height - 1])], "axis" => 2)
	# the columns: floor(position × (network's width / page's width)), in single precision, at most the last
	columns = dimension!(b, x, 3)
	scale = node!(b, "Div", [node!(b, "Cast", [columns], "to" => ONNX_FLOAT), node!(b, "Cast", [dimension!(b, "image", 3)], "to" => ONNX_FLOAT)])
	positions = node!(b, "Cast", [positions!(b, "image", 3)], "to" => ONNX_FLOAT)
	index = node!(b, "Cast", [node!(b, "Floor", [node!(b, "Mul", [positions, scale])])], "to" => ONNX_INT64)
	index = node!(b, "Min", [index, node!(b, "Sub", [columns, integers!(b, [1])])])
	node!(b, "Gather", [x, index], "axis" => 3; output = "heatmaps")
	onnx_graph_message(b, "TorchVGSLModel",
		[onnx_value_info("image", ONNX_FLOAT, Any[1, model.channels, model.height, "width"])],
		[onnx_value_info("heatmaps", ONNX_FLOAT, Any[1, classes, model.height, "width"])])
end

"""
	save_onnx(path, model::LineRecogniser) -> path
	save_onnx(path, model::BaselineSegmenter) -> path

Writes the model `model`, in Kraken's format, to `path` as an ONNX model (IR version 8, opset 17), which ONNX Runtime
and the other runtimes of ONNX run, and [`load_model`](@ref) (a recognition model) or [`load_segmenter`](@ref) (a
segmentation model) reads back as `model`; `save_model(path, model)` writes it so when `path` ends with `.onnx`.

The graph of a recognition model ([`kraken_onnx_graph`](@ref)) takes `image`, the lines (lines, channels, height,
width), each as Kraken prepares it, scaled to the model's height, with 16 columns of paper on each side, its grey values
inverted and scaled, 1 − x/255, and padded to the widest with 0, and `widths`, the width of each before the padding,
from which on the graph sets each line to zero before each convolution and leaves it out of each group normalisation,
so that a line is read as it is read alone; it gives `probabilities` (steps, lines, labels), the probability of each
label at each step, label 0 the blank, read with CTC, and `lengths`, the steps of each line.

The graph of a segmentation model, such as BLLA, takes `image`, the page (1, channels, height, width) as Kraken prepares
it, scaled to the model's height and the width in proportion, its values from 0 to 1 with ink high (the largest value
of the page less each value), as [`segmentation_input`](@ref) gives it; it gives `heatmaps` (1, classes, height,
width), the probability of each kind of object at each pixel of the scaled page, as Kraken computes its heatmaps, the
maps from which Seshat finds the lines and regions.

The model's metadata (`metadata_props`) say so, and hold its VGSL specification (`vgsl`), Kraken's metadata
(`kraken_meta`), with a segmentation model's class mapping, and the prefix of its tensors (`seshat_kraken`), and a
recognition model's codec as Kraken keeps it (`codec`). A model read from a Core ML file is read back without that
file, so that it is saved again as `.safetensors`.
"""
function save_onnx(path::AbstractString, model::LineRecogniser)
	length(model.codec) == length(last(l for l in model.layers if l isa Linear).bias) ||
		throw(ArgumentError("The model has $(length(model.codec)) labels but its output layer a different number."))
	metadata = [
		"model" => "Kraken TorchVGSLModel, recognition",
		"input" => "image: lines, (lines, $(model.channels), $(model.height), width), each scaled to $(model.height) rows, with " *
			"16 columns of paper on each side, 1 - x/255 (ink near 1, paper 0), and padded to the widest with 0; widths: the " *
			"width of each line before the padding, each line read as it is read alone",
		"output" => "probabilities: (steps, lines, labels), the softmax of the network's output, read with CTC, label 0 the " *
			"blank; lengths: the steps of each line",
		"vgsl" => model.vgsl,
		"codec" => JSON.json(codec_map(model)),
		"kraken_meta" => JSON.json(model.metadata),
		"seshat_kraken" => JSON.json(Dict("task" => "recognition", "prefix" => model.prefix))]
	write(path, onnx_model_bytes(kraken_onnx_graph(model), metadata))
	path
end

function save_onnx(path::AbstractString, model::BaselineSegmenter)
	kraken = Dict{String, Any}(model.metadata)
	kraken["class_mapping"] = model.class_mapping
	kraken["topline"] = model.topline
	kraken["bounding_regions"] = model.bounding_regions
	kraken["vgsl"] = model.vgsl
	metadata = [
		"model" => "Kraken TorchVGSLModel, segmentation",
		"input" => "image: the page, (1, $(model.channels), $(model.height), width), scaled to $(model.height) rows and the " *
			"width in proportion, from 0 to 1 with ink high (the largest value of the page less each value)",
		"output" => "heatmaps: (1, classes, $(model.height), width), the probability of each kind of object at each pixel of " *
			"the scaled page, its index in class_mapping",
		"vgsl" => model.vgsl,
		"class_mapping" => JSON.json(model.class_mapping),
		"kraken_meta" => JSON.json(kraken),
		"seshat_kraken" => JSON.json(Dict("task" => "segmentation", "prefix" => model.prefix))]
	write(path, onnx_model_bytes(kraken_onnx_graph(model), metadata))
	path
end

"""The task, `"recognition"` or `"segmentation"`, of the model in Kraken's format that Seshat wrote to the ONNX file `path` ([`save_onnx`](@ref)), or nothing for another file."""
function kraken_onnx_task(path::AbstractString)
	(isfile(path) && endswith(lowercase(path), ".onnx")) || return nothing
	bytes = read(path)
	metadata = onnx_metadata(view(bytes, 1:length(bytes)))
	haskey(metadata, "seshat_kraken") ? String(JSON.parse(metadata["seshat_kraken"])["task"]) : nothing
end

"""Whether the file `path` is a model in Kraken's format that Seshat wrote as ONNX ([`save_onnx`](@ref))."""
is_kraken_onnx(path::AbstractString) = kraken_onnx_task(path) !== nothing

"""
	load_kraken_onnx(path) -> Union{LineRecogniser, BaselineSegmenter}

The model in Kraken's format that Seshat wrote to the ONNX file `path` ([`save_onnx`](@ref)): its layers built from its
VGSL specification, as from a safetensors file, their weights from the tensors of its graph, put back in PyTorch's
layouts, each LSTM's gates in PyTorch's order and its input and recurrent biases as they were written; Kraken's
metadata and the prefix of its tensors from the file's metadata, with a recognition model's codec and a segmentation
model's class mapping.
"""
function load_kraken_onnx(path::AbstractString)
	bytes = read(path)
	file = view(bytes, 1:length(bytes))
	metadata = onnx_metadata(file)
	haskey(metadata, "seshat_kraken") || error("$(path) is not a Kraken model written by Seshat: it has no seshat_kraken in its metadata.")
	record = JSON.parse(metadata["seshat_kraken"])
	vgsl = metadata["vgsl"]
	tensors = Dict{String, Tensor}()
	for t in messages(message(file, 7), 5)
		values = onnx_tensor(t)
		values === nothing && continue
		name, dims, values = text(t, 8), integers(t, 1), vec(values)
		startswith(name, "nn.") || continue
		if endswith(name, ".lin.weight_t")
			inputs, labels = dims
			tensors["onnx." * replace(name, r"_t$" => "")] = Tensor([labels, inputs], row_major(reshape(values, labels, inputs)))
		elseif (m = match(r"^nn\.(?<block>.+)\.layer\.(?<kind>[WRB])$", name)) !== nothing
			for (d, reverse) in enumerate((false, true))
				s = reverse ? "_reverse" : ""
				if m[:kind] == "B"
					h = dims[2] ÷ 8
					v = values[(d - 1) * 8h + 1:d * 8h]
					ih, hh = lstm_bias_names(m[:block], reverse)
					tensors["onnx.$(ih)"] = Tensor([4h], v[1:4h][pytorch_gates(h)])
					tensors["onnx.$(hh)"] = Tensor([4h], v[4h + 1:8h][pytorch_gates(h)])
				else
					rows, columns = dims[2], dims[3]
					block = values[(d - 1) * rows * columns + 1:d * rows * columns]
					matrix = permutedims(reshape(block, columns, rows))[pytorch_gates(rows ÷ 4), :]
					kind = m[:kind] == "W" ? "ih" : "hh"
					tensors["onnx.nn.$(m[:block]).layer.weight_$(kind)_l0$(s)"] = Tensor([rows, columns], row_major(matrix))
				end
			end
		else
			# a group normalisation's scale and shift were written (channels, 1, 1)
			tensors["onnx." * name] = Tensor(endswith(name, ".co.weight") ? dims : [prod(dims)], values)
		end
	end
	layers, biases = safetensors_layers(vgsl_blocks(vgsl, path), tensors, "onnx", path)
	kraken = Dict{String, Any}(String(k) => v for (k, v) in JSON.parse(metadata["kraken_meta"]))
	record["task"] == "segmentation" && return baseline_segmenter(layers, vgsl, kraken, String(record["prefix"]), biases, path)
	codec = JSON.parse(metadata["codec"])
	height, _, channels = input_shape(vgsl, path)
	LineRecogniser(layers, codec_labels(codec, path), height, channels, vgsl, kraken, UInt8[], String(record["prefix"]), biases)
end
