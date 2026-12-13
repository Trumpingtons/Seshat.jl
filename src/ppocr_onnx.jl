# A PP-OCRv6 recognition model as an ONNX graph (opset 17), which ONNX Runtime and the other runtimes of ONNX run,
# written with pylaia_onnx.jl's builder, and read back by Seshat as the model it was written from: the network as
# ppocr.jl computes it after Kraken 7.2 (kraken/lib/ppocr), each batch normalisation with its running mean and variance,
# lines padded to the widest read as each is read alone. PaddleOCR exports its models to ONNX with paddle2onnx, from
# PaddlePaddle's own files; this is Seshat's own writing, of a model Seshat reads or fine-tunes.

"""
The width of each line (`w`) after an operation of `kernel` columns, `pads` columns of padding (left, right) and a
stride of `stride` along the width, added to the graph; `w` itself when the operation keeps the width.
"""
function ppocr_width!(b::ONNXBuilder, w::String, kernel::Int, pads::NTuple{2, Int}, stride::Int)
	sum(pads) == kernel - 1 && stride == 1 && return w
	w = node!(b, "Add", [w, integers!(b, [sum(pads) - kernel])])
	node!(b, "Add", [node!(b, "Div", [w, integers!(b, [stride])]), integers!(b, [1])])
end

"""The height of the features after an operation of `kernel` rows, `pads` rows of padding (top, bottom) and a stride of `stride` along the height."""
ppocr_height(height::Int, kernel::Int, pads::NTuple{2, Int}, stride::Int) = (height + sum(pads) - kernel) ÷ stride + 1

"""The activation `name` of PP-OCRv6 (`:none`, `:relu`, `:gelu`, PyTorch's exact GELU, `:silu`, `:hardsigmoid`) on `x`, as `ppocr_activate` computes it; the name of its output."""
function ppocr_onnx_activation!(b::ONNXBuilder, x::String, name::Symbol)
	name === :none && return x
	name === :relu && return node!(b, "Relu", [x])
	name === :silu && return node!(b, "Mul", [x, node!(b, "Sigmoid", [x])])
	if name === :gelu
		half = node!(b, "Mul", [x, floats!(b, Int[], [0.5f0])])
		return node!(b, "Mul", [half, node!(b, "Add", [floats!(b, Int[], [1.0f0]),
			node!(b, "Erf", [node!(b, "Mul", [x, floats!(b, Int[], [INVERSE_SQRT2])])])])])
	end
	if name === :hardsigmoid
		clipped = node!(b, "Clip", [node!(b, "Add", [x, floats!(b, Int[], [3.0f0])]), floats!(b, Int[], [0.0f0]), floats!(b, Int[], [6.0f0])])
		return node!(b, "Div", [clipped, floats!(b, Int[], [6.0f0])])
	end
	error("ONNX export does not take the activation $(name).")
end

"""The batch normalisation `norm`, whose tensors are named `name` (`.weight`, `.bias`, `.running_mean`, `.running_var`), on `x`."""
ppocr_onnx_norm!(b::ONNXBuilder, x::String, norm::BatchNorm, name::AbstractString) =
	node!(b, "BatchNormalization", [x, "$(name).weight", "$(name).bias", "$(name).running_mean", "$(name).running_var"],
		"epsilon" => norm.eps)

"""
The convolution `layer` with its batch normalisation and activation on `x` (lines, channels, height, width), its
tensors named after `name` (`name.conv.weight`, and the normalisation's `name.norm_name`), each line's columns from
its width `w` on set to zero first when the convolution reads more than one column; the name of its output, the width
of each line after it and the height of its output.
"""
function ppocr_onnx_conv!(b::ONNXBuilder, x::String, w::String, height::Int, layer::ConvNorm, name::AbstractString;
		norm_name::AbstractString = "bn", weight::AbstractString = "$(name).conv.weight")
	kw, kh, _, _ = size(layer.weight)
	left, right, top, bottom = layer.pad
	sh, sw = layer.stride
	kw > 1 && (x = masked!(b, x, w))
	y = node!(b, "Conv", [x, weight], "kernel_shape" => [kh, kw], "pads" => [top, left, bottom, right], "strides" => [sh, sw],
		"group" => layer.groups, "dilations" => [1, 1])
	y = ppocr_onnx_activation!(b, ppocr_onnx_norm!(b, y, layer.norm, "$(name).$(norm_name)"), layer.activation)
	y, ppocr_width!(b, w, kw, (left, right), sw), ppocr_height(height, kh, (top, bottom), sh)
end

"""`x` (…, inputs) times the transpose of the linear layer's weight `name.weight` (outputs, inputs), plus its bias `name.bias`."""
ppocr_onnx_linear!(b::ONNXBuilder, x::String, name::AbstractString) =
	node!(b, "Add", [node!(b, "MatMul", [x, node!(b, "Transpose", ["$(name).weight"], "perm" => [1, 0])]), "$(name).bias"])

"""
The squeeze-and-excitation `layer`, named `name`, on `x` (lines, channels, `height`, width): each channel of each
line scaled by a gate computed from the means of its channels over its rows and the columns before its width `w`.
"""
function ppocr_onnx_se!(b::ONNXBuilder, x::String, w::String, height::Int, name::AbstractString)
	total = node!(b, "ReduceSum", [masked!(b, x, w), integers!(b, [2, 3])], "keepdims" => 1)
	count = node!(b, "Mul", [node!(b, "Cast", [w], "to" => ONNX_FLOAT), floats!(b, Int[], [height])])
	means = node!(b, "Div", [total, node!(b, "Reshape", [count, integers!(b, [-1, 1, 1, 1])])])
	gate = node!(b, "Relu", [node!(b, "Conv", [means, "$(name).conv1.weight", "$(name).conv1.bias"], "kernel_shape" => [1, 1])])
	gate = node!(b, "Conv", [gate, "$(name).conv2.weight", "$(name).conv2.bias"], "kernel_shape" => [1, 1])
	node!(b, "Mul", [x, ppocr_onnx_activation!(b, gate, :hardsigmoid)])
end

"""
The Transformer `block`, named `name`, on `x` (lines, columns, channels): its multi-head self-attention over the
columns, each query attending to the columns of its line alone (`mask`, 0 for them and -∞ for the padding, added to
the scores), then its MLP of SiLU, each after a layer normalisation and added to its input.
"""
function ppocr_onnx_svtr!(b::ONNXBuilder, x::String, mask::String, block::SVTRBlock, name::AbstractString)
	channels = size(block.proj_weight, 1)
	size_head = channels ÷ block.heads
	normed = node!(b, "LayerNormalization", [x, "$(name).norm1.weight", "$(name).norm1.bias"], "axis" => -1, "epsilon" => block.norm1.eps)
	qkv = node!(b, "Reshape", [ppocr_onnx_linear!(b, normed, "$(name).mixer.qkv"), integers!(b, [0, 0, 3, block.heads, size_head])])
	# (3, lines, heads, columns, channels of a head)
	qkv = node!(b, "Transpose", [qkv], "perm" => [2, 0, 3, 1, 4])
	part(k) = node!(b, "Gather", [qkv, scalar!(b, k)], "axis" => 0)
	q = node!(b, "Mul", [part(0), floats!(b, Int[], [Float32(size_head^-0.5)])])
	scores = node!(b, "Add", [node!(b, "MatMul", [q, node!(b, "Transpose", [part(1)], "perm" => [0, 1, 3, 2])]), mask])
	heads = node!(b, "MatMul", [node!(b, "Softmax", [scores], "axis" => -1), part(2)])
	heads = node!(b, "Reshape", [node!(b, "Transpose", [heads], "perm" => [0, 2, 1, 3]), integers!(b, [0, 0, channels])])
	x = node!(b, "Add", [x, ppocr_onnx_linear!(b, heads, "$(name).mixer.proj")])
	normed = node!(b, "LayerNormalization", [x, "$(name).norm2.weight", "$(name).norm2.bias"], "axis" => -1, "epsilon" => block.norm2.eps)
	hidden = ppocr_onnx_activation!(b, ppocr_onnx_linear!(b, normed, "$(name).mlp.fc1"), :silu)
	node!(b, "Add", [x, ppocr_onnx_linear!(b, hidden, "$(name).mlp.fc2")])
end

"""
The ONNX graph of the PP-OCRv6 recognition model `model` (a GraphProto): its inputs `image`, the lines (lines, 3, the
model's height, width), each as the network takes it ([`network_input`](@ref)) and padded to the widest with 0, and
`widths`, the width of each line before the padding; its outputs `probabilities` (steps, lines, labels), the softmax
of the head's output, and `lengths`, the steps of each line. Each line is read as it is read alone: its columns from
its width on are set to zero before each convolution and max pooling that reads more than one column, left out of the
means of each squeeze-and-excitation, and left out of the keys of each attention. Its tensors are named and laid out
as Kraken names and lays them out (`nn.backbone.conv1.stem1.conv.weight`, …), the batch normalisations with their
running means and variances.
"""
function ppocr_onnx_graph(model::PPOCRRecogniser)
	b = ONNXBuilder()
	body = PPOCRBody(model.variant, model.stem, model.blocks, model.neck)
	for p in ppocr_parameters(body)
		initializer!(b, "nn.$(p.name)", p.shape, torch_values(p))
	end
	initializer!(b, "nn.head.fc.weight", [size(model.head_weight)...], vec(permutedims(model.head_weight)))
	initializer!(b, "nn.head.fc.bias", [length(model.head_bias)], model.head_bias)
	x, w, height = "image", "widths", model.height
	# the stem: a convolution of stride 2, then a max pooling of 2 by 2 beside two convolutions of 2 by 2, then a convolution
	# of stride 2 and one of 1 by 1
	stem = model.stem
	x, w, height = ppocr_onnx_conv!(b, x, w, height, stem.stem1, "nn.backbone.conv1.stem1")
	x2, w2, h2 = ppocr_onnx_conv!(b, x, w, height, stem.stem2a, "nn.backbone.conv1.stem2a")
	x2, _, _ = ppocr_onnx_conv!(b, x2, w2, h2, stem.stem2b, "nn.backbone.conv1.stem2b")
	# padded at the right and the bottom: the padding of a line read alone never wins, the values being at least 0 after ReLU
	x1 = node!(b, "MaxPool", [masked!(b, x, w)], "kernel_shape" => [2, 2], "strides" => [1, 1], "pads" => [0, 0, 1, 1])
	x = node!(b, "Concat", [x1, x2], "axis" => 1)
	x, w, height = ppocr_onnx_conv!(b, x, w, height, stem.stem3, "nn.backbone.conv1.stem3")
	x, w, height = ppocr_onnx_conv!(b, x, w, height, stem.stem4, "nn.backbone.conv1.stem4")
	for (spec, block) in zip(PPOCR_VARIANTS[model.variant].blocks, model.blocks)
		n = "nn.backbone.$(spec.name)"
		if block.token isa RepDepthwise
			mixer = "$(n).token_mixer.rep_dw"
			y, _, _ = ppocr_onnx_conv!(b, x, w, height, block.token.conv, "$(mixer).conv")
			pointwise = node!(b, "Conv", [x, "$(mixer).conv1.weight"], "kernel_shape" => [1, 1], "group" => length(block.token.pointwise))
			x = ppocr_onnx_norm!(b, node!(b, "Add", [node!(b, "Add", [y, pointwise]), x]), block.token.norm, "$(mixer).bn")
		else
			x, w, height = ppocr_onnx_conv!(b, x, w, height, block.token, "$(n).token_mixer.dw_conv")
		end
		block.se === nothing || (x = ppocr_onnx_se!(b, x, w, height, "$(n).token_mixer.se"))
		y, _, _ = ppocr_onnx_conv!(b, x, w, height, block.expand, "$(n).channel_mixer.expand")
		y, _, _ = ppocr_onnx_conv!(b, y, w, height, block.compress, "$(n).channel_mixer.compress")
		x = block.residual ? node!(b, "Add", [x, y]) : y
	end
	# the average of the whole height and 2 columns: one column of features for every 8 pixels of the line
	features = node!(b, "AveragePool", [x], "kernel_shape" => [height, 2], "strides" => [height, 2])
	w = node!(b, "Div", [w, integers!(b, [2])])
	neck = model.neck
	skip, _, _ = ppocr_onnx_conv!(b, features, w, 1, neck.skip, "nn.neck.skip_conv"; norm_name = "norm")
	z, _, _ = ppocr_onnx_conv!(b, features, w, 1, neck.reduce, "nn.neck.conv_reduce"; norm_name = "norm")
	local_mix, _, _ = ppocr_onnx_conv!(b, z, w, 1, neck.local_conv, "nn.neck.local_conv"; norm_name = "1",
		weight = "nn.neck.local_conv.0.weight")
	z = node!(b, "Add", [z, local_mix])
	# (lines, columns, channels)
	columns(t) = node!(b, "Transpose", [node!(b, "Reshape", [t, integers!(b, [0, 0, -1])])], "perm" => [0, 2, 1])
	seq = columns(z)
	# 0 for the columns of each line, -∞ for its padding: (lines, 1, 1, columns)
	inside = node!(b, "Less", [positions!(b, z, 3), node!(b, "Unsqueeze", [w, integers!(b, [1])])])
	mask = node!(b, "Unsqueeze", [node!(b, "Where", [inside, floats!(b, Int[], [0.0f0]), floats!(b, Int[], [-Inf32])]), integers!(b, [1, 2])])
	for (k, block) in enumerate(neck.blocks)
		seq = ppocr_onnx_svtr!(b, seq, mask, block, "nn.neck.svtr_block.$(k - 1)")
	end
	seq = node!(b, "LayerNormalization", [seq, "nn.neck.norm.weight", "nn.neck.norm.bias"], "axis" => -1, "epsilon" => neck.norm.eps)
	seq = node!(b, "Add", [seq, columns(skip)])
	probabilities = node!(b, "Softmax", [ppocr_onnx_linear!(b, seq, "nn.head.fc")], "axis" => -1)
	node!(b, "Transpose", [probabilities], "perm" => [1, 0, 2]; output = "probabilities")
	node!(b, "Identity", [w]; output = "lengths")
	onnx_graph_message(b, "PPOCRv6Model",
		[onnx_value_info("image", ONNX_FLOAT, Any["lines", 3, model.height, "width"]), onnx_value_info("widths", ONNX_INT64, Any["lines"])],
		[onnx_value_info("probabilities", ONNX_FLOAT, Any["steps", "lines", length(model.codec)]), onnx_value_info("lengths", ONNX_INT64, Any["lines"])])
end

"""
	save_onnx(path, model::PPOCRRecogniser) -> path

Writes the PP-OCRv6 recognition model `model` to `path` as an ONNX model (IR version 8, opset 17), which ONNX Runtime
and the other runtimes of ONNX run, and [`load_model`](@ref) reads back as `model`; `save_model(path, model)` writes it
so when `path` ends with `.onnx`. Its graph ([`ppocr_onnx_graph`](@ref)) takes `image`, the lines (lines, 3, height,
width), each as Seshat prepares it for the model ([`network_input`](@ref)): for a model Kraken saved, scaled to its
height with 16 columns of paper on each side, 1 − x/255 (ink near 1, paper 0); for one PaddlePaddle published, as
PaddleOCR prepares it, (x/255 − 0.5)/0.5 in the order blue, green, red; each padded to the widest with 0, and `widths`,
the width of each before the padding, so that a line is read as it is read alone; it gives `probabilities` (steps,
lines, labels), the probability of each label at each step, label 0 the blank, read with CTC, and `lengths`, the steps
of each line. The model's metadata (`metadata_props`) say so, and hold its labels (`labels`), Kraken's metadata
(`kraken_meta`), and what Seshat needs to read it back (`seshat_ppocr`): its size, height, way of reading, the prefix and
names of its tensors and the counts of training batches of its batch normalisations.
"""
function save_onnx(path::AbstractString, model::PPOCRRecogniser)
	reading = model.reading === :paddleocr ?
		"(x/255 - 0.5)/0.5, in the order blue, green, red, as PaddleOCR prepares a line, scaled to $(model.height) rows" :
		"scaled to $(model.height) rows, with 16 columns of paper on each side, 1 - x/255 (ink near 1, paper 0)"
	record = Dict("variant" => model.variant, "height" => model.height, "reading" => String(model.reading), "prefix" => model.prefix,
		"counts" => model.counts, "tensors" => [Dict("name" => t.name, "shape" => t.shape, "dtype" => t.dtype) for t in model.tensors])
	metadata = [
		"model" => "PP-OCRv6 [$(uppercasefirst(model.variant))], recognition",
		"input" => "image: lines, (lines, 3, $(model.height), width), each $(reading), and padded to the widest with 0; widths: " *
			"the width of each line before the padding, each line read as it is read alone",
		"output" => "probabilities: (steps, lines, labels), the softmax of the head's output, read with CTC, label 0 the blank; " *
			"lengths: the steps of each line",
		"labels" => JSON.json(model.codec),
		"kraken_meta" => JSON.json(model.metadata),
		"seshat_ppocr" => JSON.json(record)]
	write(path, onnx_model_bytes(ppocr_onnx_graph(model), metadata))
	path
end

"""Whether the file `path` is a PP-OCRv6 recognition model that Seshat wrote as ONNX ([`save_onnx`](@ref))."""
is_ppocr_onnx(path::AbstractString) =
	isfile(path) && endswith(lowercase(path), ".onnx") && (bytes = read(path); haskey(onnx_metadata(view(bytes, 1:length(bytes))), "seshat_ppocr"))

"""
	load_ppocr_onnx(path) -> PPOCRRecogniser

The PP-OCRv6 recognition model that Seshat wrote to the ONNX file `path` ([`save_onnx`](@ref)): its layers read from the
tensors of its graph, named and laid out as Kraken's, as from a safetensors file Kraken saved; its labels, Kraken's
metadata, size, height, way of reading, the prefix and names of its tensors and the counts of its batch normalisations
from the file's metadata.
"""
function load_ppocr_onnx(path::AbstractString)
	bytes = read(path)
	file = view(bytes, 1:length(bytes))
	metadata = onnx_metadata(file)
	haskey(metadata, "seshat_ppocr") || error("$(path) is not a PP-OCRv6 model written by Seshat: it has no seshat_ppocr in its metadata.")
	record = JSON.parse(metadata["seshat_ppocr"])
	tensors = Dict{String, Tensor}()
	for t in messages(message(file, 7), 5)
		values = onnx_tensor(t)
		values === nothing && continue
		name = text(t, 8)
		startswith(name, "nn.") && (tensors["onnx." * name] = Tensor(integers(t, 1), vec(values)))
	end
	kraken = Dict{String, Any}(String(k) => v for (k, v) in JSON.parse(metadata["kraken_meta"]))
	kraken["variant"] = record["variant"]
	m = ppocr_model(kraken, tensors, "onnx", String.(JSON.parse(metadata["labels"])), path)
	names = [(name = String(t["name"]), shape = Int.(t["shape"]), dtype = String(t["dtype"]), count = prod(Int.(t["shape"]))) for t in record["tensors"]]
	PPOCRRecogniser(m.variant, m.stem, m.blocks, m.neck, m.head_weight, m.head_bias, m.codec, Int(record["height"]),
		Dict{String, Any}(String(k) => v for (k, v) in JSON.parse(metadata["kraken_meta"])), String(record["prefix"]), names, m.fast,
		PPOCRWorkspace[], ReentrantLock(), "", Dict{String, Int64}(String(k) => Int64(v) for (k, v) in record["counts"]),
		Symbol(record["reading"]))
end
