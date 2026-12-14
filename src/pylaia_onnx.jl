# A PyLaia model as an ONNX graph (opset 17), which ONNX Runtime and the other runtimes of ONNX run, written with
# protobuf.jl and save.jl's writing of protobuf fields, and read back by Seshat as the model it was written from. The
# graph is LaiaCRNN's network as PyLaia computes it in evaluation, its padded lines read as PyTorch's packed sequences
# read them: the convolution blocks (a convolution, a batch normalisation, an activation, a max pooling), the
# sequencer, the bidirectional LSTMs, each line read to its own length, and the output layer, with a log-softmax.

# ONNX's data types of the tensors written: 1 float, 6 int32, 7 int64; and its types of attributes: 1 FLOAT, 2 INT,
# 3 STRING, 7 INTS
const ONNX_INT32 = 6

"""The bytes of the protobuf message that `f` writes to the stream it is given."""
protobuf_message(f) = (io = IOBuffer(); f(io); take!(io))

"""The float `x` as the field `number` (wire type 5), written to `io`."""
write_float_field(io::IO, number::Int, x::Real) = (write_varint(io, UInt64(number) << 3 | 5); write(io, htol(Float32(x))))

"""An AttributeProto of ONNX: an integer, integers, a float or a text, by the type of `value`."""
function onnx_attribute(name::AbstractString, value)
	protobuf_message() do io
		write_field(io, 1, codeunits(name))
		if value isa Integer
			write_field(io, 3, value)
			write_field(io, 20, 2)
		elseif value isa AbstractVector{<:Integer}
			foreach(v -> write_field(io, 8, v), value)
			write_field(io, 20, 7)
		elseif value isa AbstractFloat
			write_float_field(io, 2, value)
			write_field(io, 20, 1)
		else
			write_field(io, 4, codeunits(String(value)))
			write_field(io, 20, 3)
		end
	end
end

"""A TensorProto of ONNX: its dimensions, in ONNX's order, and its values, in that order, as raw data."""
function onnx_tensor_proto(name::AbstractString, dims::AbstractVector{<:Integer}, values::AbstractVector{T}) where {T <: Union{Float32, Int64}}
	length(values) == prod(dims; init = 1) || error("The tensor $(name) has $(length(values)) values for the dimensions $(dims).")
	protobuf_message() do io
		foreach(d -> write_field(io, 1, d), dims)
		write_field(io, 2, T === Float32 ? ONNX_FLOAT : ONNX_INT64)
		write_field(io, 8, codeunits(name))
		write_field(io, 9, collect(reinterpret(UInt8, htol.(values))))
	end
end

"""A ValueInfoProto of ONNX: a tensor's name, its type and its dimensions, each a number or a name (a free dimension)."""
function onnx_value_info(name::AbstractString, type::Int, dims::AbstractVector)
	shape = protobuf_message() do io
		for d in dims
			write_field(io, 1, protobuf_message(dim -> d isa Integer ? write_field(dim, 1, d) : write_field(dim, 2, codeunits(String(d)))))
		end
	end
	tensor = protobuf_message(io -> (write_field(io, 1, type); write_field(io, 2, shape)))
	protobuf_message(io -> (write_field(io, 1, codeunits(name)); write_field(io, 2, protobuf_message(t -> write_field(t, 1, tensor)))))
end

"""The nodes and the tensors of an ONNX graph as it is built."""
mutable struct ONNXBuilder
	nodes::Vector{Vector{UInt8}}
	initializers::Vector{Vector{UInt8}}
	count::Int
end

ONNXBuilder() = ONNXBuilder(Vector{UInt8}[], Vector{UInt8}[], 0)

"""The tensor `name` added to the graph, its dimensions in ONNX's order; its name."""
function initializer!(b::ONNXBuilder, name::AbstractString, dims::AbstractVector{<:Integer}, values::AbstractVector)
	push!(b.initializers, onnx_tensor_proto(name, dims, values))
	String(name)
end

"""A node of the operator `op` on `inputs` added to the graph, with the attributes `attributes`; the name of its output."""
function node!(b::ONNXBuilder, op::AbstractString, inputs::AbstractVector{<:AbstractString}, attributes::Pair...;
		output::AbstractString = "")
	b.count += 1
	isempty(output) && (output = "$(op)_$(b.count)")
	push!(b.nodes, protobuf_message() do io
		foreach(i -> write_field(io, 1, codeunits(i)), inputs)
		write_field(io, 2, codeunits(output))
		write_field(io, 3, codeunits("$(op)_$(b.count)"))
		write_field(io, 4, codeunits(op))
		foreach(((k, v),) -> write_field(io, 5, onnx_attribute(k, v)), attributes)
	end)
	output
end

"""A constant of 64-bit integers added to the graph; its name."""
integers!(b::ONNXBuilder, values::AbstractVector{<:Integer}) =
	initializer!(b, "constant_$(length(b.initializers))", [length(values)], Int64.(values))

"""A 64-bit integer as a constant of no dimensions (a scalar) added to the graph; its name."""
scalar!(b::ONNXBuilder, value::Integer) = initializer!(b, "constant_$(length(b.initializers))", Int[], [Int64(value)])

"""The positions 0, 1, … along the axis `axis` of `x` (a range of 64-bit integers) added to the graph; its name."""
positions!(b::ONNXBuilder, x::String, axis::Int) =
	node!(b, "Range", [scalar!(b, 0), node!(b, "Gather", [node!(b, "Shape", [x]), scalar!(b, axis)]), scalar!(b, 1)])

"""
`x` (lines, channels, height, width) with the columns of each line from its width `w` on set to zero, and with `h` (for
a model that reads each line at its own height) its rows from its height `h` on, as the padding of a line read alone
has them, so that a convolution reads a line padded to the widest and highest of its batch as it reads it alone.
"""
function masked!(b::ONNXBuilder, x::String, w::String, h::String = "")
	inside = node!(b, "Less", [positions!(b, x, 3), node!(b, "Unsqueeze", [w, integers!(b, [1])])])
	x = node!(b, "Mul", [x, node!(b, "Unsqueeze", [node!(b, "Cast", [inside], "to" => ONNX_FLOAT), integers!(b, [1, 2])])])
	isempty(h) && return x
	inside = node!(b, "Less", [positions!(b, x, 2), node!(b, "Unsqueeze", [h, integers!(b, [1])])])
	node!(b, "Mul", [x, node!(b, "Unsqueeze", [node!(b, "Cast", [inside], "to" => ONNX_FLOAT), integers!(b, [1, 3])])])
end

"""
`x` (lines, channels, height, width) pooled along the height to `rows` by `pooling` (`:avg`, `:max`), each line over
its own rows, those before its height `h`, as PyTorch's adaptive pooling pools a line alone: its row `r` (from 0) over
the rows from floor(r h / rows) to less than ceil((r + 1) h / rows); (lines, channels, rows, width).
"""
function pooled_lines!(b::ONNXBuilder, x::String, h::String, rows::Int, pooling::Symbol)
	high = node!(b, "Unsqueeze", [h, integers!(b, [1])])
	window(offset) = node!(b, "Unsqueeze", [node!(b, "Div", [node!(b, "Add", [node!(b, "Mul", [integers!(b, collect(0:rows - 1) .+ offset),
		high]), scalar!(b, offset * (rows - 1))]), scalar!(b, rows)]), integers!(b, [2])])
	start, stop = window(0), window(1)  # (lines, rows, 1)
	row = positions!(b, x, 2)
	inside = node!(b, "And", [node!(b, "GreaterOrEqual", [row, start]), node!(b, "Less", [row, stop])])  # (lines, rows, height)
	if pooling === :avg
		share = node!(b, "Div", [node!(b, "Cast", [inside], "to" => ONNX_FLOAT), node!(b, "Cast", [node!(b, "Sub", [stop, start])], "to" => ONNX_FLOAT)])
		node!(b, "MatMul", [node!(b, "Unsqueeze", [share, integers!(b, [1])]), x])
	else
		lowest = initializer!(b, "constant_$(length(b.initializers))", Int[], [-Inf32])
		chosen = node!(b, "Where", [node!(b, "Unsqueeze", [inside, integers!(b, [1, 4])]), node!(b, "Unsqueeze", [x, integers!(b, [2])]), lowest])
		node!(b, "ReduceMax", [chosen], "axes" => [3], "keepdims" => 0)
	end
end

# The rows of an LSTM's gates in ONNX's order (input, output, forget, cell) from PyTorch's (input, forget, cell,
# output), and back
onnx_gates(h::Int) = vcat(1:h, 3h + 1:4h, h + 1:2h, 2h + 1:3h)
pytorch_gates(h::Int) = vcat(1:h, 2h + 1:3h, 3h + 1:4h, h + 1:2h)

# The width of a line after a convolution or a pooling, as PyLaia computes it: floor((w + 2 pad - (kernel - 1) - 1)
# / stride) + 1, and a pooling's floor(w / pool); `nothing` when it leaves the width as it is
function onnx_width!(b::ONNXBuilder, w::String, kernel::Int, pad::Int, stride::Int)
	kernel - 1 == 2pad && stride == 1 && return w
	w = node!(b, "Add", [w, integers!(b, [2pad - kernel])])
	w = node!(b, "Div", [w, integers!(b, [stride])])
	node!(b, "Add", [w, integers!(b, [1])])
end

"""
The ONNX graph of `model` (a GraphProto): its inputs `image`, the lines (lines, 1, the model's height, width), each as
the network takes it (inverted, 1 − x/255, or, for a model of centred input, x/127.5 − 1) and padded to the widest, and `widths`, the width of each line before the
padding, from which on the columns of each line are set to zero before each convolution, so that each line is read as it
is read alone; for a model of height 0, which reads each line at its own height, the lines padded below to the highest
too, and `heights`, the height of each before the padding, its rows from which on are set to zero before each
convolution and left out of the pooling of the height; its outputs `log_probabilities` (steps, lines, labels), the log-softmax of the network's output, and
`lengths`, the steps of each line, after which its values are those of the padding. Its tensors are named as PyLaia's
`state_dict` names them, but for each LSTM's, which ONNX joins (`rnn.l0.W`, `rnn.l0.R`, `rnn.l0.B`), and the output
layer's weight, transposed (`linear.weight_t`).
"""
function pylaia_onnx_graph(model::PyLaiaRecogniser)
	b = ONNXBuilder()
	x, w = "image", "widths"
	height = model.height
	h = height == 0 ? "heights" : ""
	block, lstm, lengths = 0, 0, ""
	for layer in model.network
		if layer isa PyLaiaConvolution
			kw, kh, in, out = size(layer.weight)
			(pw, ph), (sw, sh) = layer.pad, layer.stride
			prefix = "conv.$(block)."
			x = masked!(b, x, w, h)
			inputs = [x, initializer!(b, prefix * "conv.weight", [out, in, kh, kw], vec(layer.weight))]
			layer.norm === nothing && push!(inputs, initializer!(b, prefix * "conv.bias", [out], layer.bias))
			x = node!(b, "Conv", inputs, "kernel_shape" => [kh, kw], "pads" => [ph, pw, ph, pw], "strides" => [sh, sw],
				"dilations" => [1, 1])
			if layer.norm !== nothing
				norm = layer.norm
				x = node!(b, "BatchNormalization", [x, initializer!(b, prefix * "batchnorm.weight", [out], norm.weight),
					initializer!(b, prefix * "batchnorm.bias", [out], norm.bias), initializer!(b, prefix * "batchnorm.running_mean", [out], norm.mean),
					initializer!(b, prefix * "batchnorm.running_var", [out], norm.variance)], "epsilon" => Float64(norm.eps))
			end
			x = haskey(LEAKY_SLOPES, layer.activation) ? node!(b, "LeakyRelu", [x], "alpha" => Float64(LEAKY_SLOPES[layer.activation])) :
				layer.activation === :relu ? node!(b, "Relu", [x]) : layer.activation === :tanh ? node!(b, "Tanh", [x]) :
				error("ONNX has no activation $(layer.activation) of Seshat's.")
			w = onnx_width!(b, w, kw, pw, sw)
			isempty(h) || (h = onnx_width!(b, h, kh, ph, sh))
			height = fld(height + 2ph - (kh - 1) - 1, sh) + 1
			block += 1
		elseif layer isa MaxPool
			(pw, ph), (sw, sh) = layer.window, layer.stride
			x = node!(b, "MaxPool", [x], "kernel_shape" => [ph, pw], "strides" => [sh, sw])
			w = onnx_width!(b, w, pw, 0, sw)
			isempty(h) || (h = onnx_width!(b, h, ph, 0, sh))
			height = fld(height - ph, sh) + 1
		elseif layer isa ColumnFeatures
			if layer.pooling !== :none && !isempty(h)
				x = pooled_lines!(b, x, h, layer.rows, layer.pooling)
			elseif layer.pooling !== :none
				# PyTorch's adaptive pooling of the height to `rows`, row by row, over the rows each takes
				pooled = map(1:layer.rows) do r
					rows = pooled_rows(r, height, layer.rows)
					slab = node!(b, "Slice", [x, integers!(b, [first(rows) - 1]), integers!(b, [last(rows)]), integers!(b, [2])])
					node!(b, layer.pooling === :avg ? "ReduceMean" : "ReduceMax", [slab], "axes" => [2], "keepdims" => 1)
				end
				x = length(pooled) == 1 ? only(pooled) : node!(b, "Concat", pooled, "axis" => 2)
			end
			# each column a step, its features the rows of each channel in turn: (width, lines, channels × rows)
			x = node!(b, "Transpose", [x], "perm" => [3, 0, 1, 2])
			x = node!(b, "Reshape", [x, integers!(b, [0, 0, -1])])
		elseif layer isa BidirectionalLSTM
			isempty(lengths) && (lengths = node!(b, "Cast", [w], "to" => ONNX_INT32))
			h = size(layer.forward.recurrent, 2)
			directions = ((layer.forward, ""), (layer.backward, "_reverse"))
			gates = onnx_gates(h)
			weights = reduce(vcat, [row_major(d.input[gates, :]) for (d, _) in directions])
			recurrent = reduce(vcat, [row_major(d.recurrent[gates, :]) for (d, _) in directions])
			biases = reduce(vcat, [(pair = lstm_biases(model, "rnn.bias_ih_l$(lstm)$(s)", d); vcat(pair[1][gates], pair[2][gates]))
				for (d, s) in directions])
			prefix = "rnn.l$(lstm)."
			y = node!(b, "LSTM", [x, initializer!(b, prefix * "W", [2, 4h, size(layer.forward.input, 2)], weights),
				initializer!(b, prefix * "R", [2, 4h, h], recurrent), initializer!(b, prefix * "B", [2, 8h], biases), lengths],
				"hidden_size" => h, "direction" => "bidirectional")
			# (steps, 2, lines, units) as PyTorch's (steps, lines, 2 × units), the forward direction first
			x = node!(b, "Transpose", [y], "perm" => [0, 2, 1, 3])
			x = node!(b, "Reshape", [x, integers!(b, [0, 0, -1])])
			lstm += 1
		elseif layer isa Linear
			labels, inputs = size(layer.weight)
			x = node!(b, "MatMul", [x, initializer!(b, "linear.weight_t", [inputs, labels], vec(layer.weight))])
			x = node!(b, "Add", [x, initializer!(b, "linear.bias", [labels], layer.bias)])
			node!(b, "LogSoftmax", [x], "axis" => 2; output = "log_probabilities")
		elseif !(layer isa Dropout)
			error("ONNX export does not take a layer $(typeof(layer)) of a PyLaia model.")
		end
	end
	node!(b, "Identity", [w]; output = "lengths")
	labels = length(model.codec)
	protobuf_message() do io
		foreach(n -> write_field(io, 1, n), b.nodes)
		write_field(io, 2, codeunits("LaiaCRNN"))
		foreach(t -> write_field(io, 5, t), b.initializers)
		write_field(io, 11, onnx_value_info("image", ONNX_FLOAT, Any["lines", 1, model.height == 0 ? "height" : model.height, "width"]))
		write_field(io, 11, onnx_value_info("widths", ONNX_INT64, Any["lines"]))
		model.height == 0 && write_field(io, 11, onnx_value_info("heights", ONNX_INT64, Any["lines"]))
		write_field(io, 12, onnx_value_info("log_probabilities", ONNX_FLOAT, Any["steps", "lines", labels]))
		write_field(io, 12, onnx_value_info("lengths", ONNX_INT64, Any["lines"]))
	end
end

# A setting of PyLaia as JSON writes it, a class (an activation, the LSTM) as its module and name; and back
json_setting(x) = x isa PickleGlobal ? Dict("module" => x.mod, "name" => x.name) : x isa AbstractVector ? Any[json_setting(v) for v in x] : x
setting_from_json(x) = x isa AbstractDict && Set(keys(x)) == Set(["module", "name"]) ? PickleGlobal(x["module"], x["name"]) :
	x isa AbstractVector ? Any[setting_from_json(v) for v in x] : x

"""
	save_onnx(path, model::PyLaiaRecogniser) -> path

Writes the PyLaia model `model` to `path` as an ONNX model (IR version 8, opset 17), which ONNX Runtime and the other
runtimes of ONNX run, and [`load_model`](@ref) reads back as `model`; `save_model(path, model)` writes it so when `path`
ends with `.onnx`. Its graph ([`pylaia_onnx_graph`](@ref)) takes `image`, the lines (lines, 1, height, width), each as
the network takes it, its grey values inverted and scaled, 1 − x/255 (or, for a model of centred input, such as Achim
Rabus's CRNNs, taken to −1 to 1, x/127.5 − 1), padded to the widest, and `widths`, the width
of each before the padding, from which on the graph sets each line to zero before each convolution, so that a line is
read in a batch as it is read alone; for a model of height 0, which reads each line at its own height, the lines are
padded below to the highest as well, and `heights` gives the height of each, whose rows from it on are set to zero and
left out of the pooling of the height; it gives `log_probabilities` (steps, lines, labels) and `lengths`, the
steps of each line. The batch normalisations are nodes of their own, which a runtime may fold into the convolutions.
The model's metadata (`metadata_props`) say so, and hold its labels as PyLaia's `syms.txt` (`labels`), its settings,
height and name, and what its checkpoint held that Seshat keeps (`seshat_pylaia`).
"""
function save_onnx(path::AbstractString, model::PyLaiaRecogniser)
	length(model.codec) == length(last(model.network).bias) ||
		throw(ArgumentError("The model has $(length(model.codec)) labels but its output layer $(length(last(model.network).bias))."))
	settings = copy(model.settings)
	settings["num_output_labels"] = length(model.codec)
	values = centred_input(model) ? "x/127.5 - 1 (paper near 1, ink near -1)" : "1 - x/255 (ink near 1, paper near 0)"
	metadata = [
		"model" => "PyLaia LaiaCRNN, $(model.name)",
		"input" => model.height == 0 ?
			"image: lines in grey, (lines, 1, height, width), each at its own height, $(values) and " *
			"padded to the widest and below to the highest; widths and heights: the width and height of each line before the " *
			"padding, each line read as it is read alone" :
			"image: lines in grey, (lines, 1, $(model.height), width), each $(values) and padded " *
			"to the widest; widths: the width of each line before the padding, each line read as it is read alone",
		"output" => "log_probabilities: (steps, lines, labels), the log-softmax of the network's output, read with CTC, label 0 " *
			"the blank; lengths: the steps of each line",
		"labels" => pylaia_syms(model),
		"seshat_pylaia" => JSON.json(Dict("settings" => Dict(k => json_setting(v) for (k, v) in settings),
			"height" => model.height, "name" => model.name, "tracked" => get(model.kept, "tracked", Dict{String, Int64}()),
			"epoch" => get(model.kept, "epoch", nothing), "global_step" => get(model.kept, "global_step", nothing)))]
	write(path, onnx_model_bytes(pylaia_onnx_graph(model), metadata))
	path
end

"""
The bytes of an ONNX model (a ModelProto, IR version 8, opset 17) of the graph `graph` (a GraphProto's bytes), made
by Seshat at its version, with the metadata `metadata` (pairs of texts) as its `metadata_props`.
"""
function onnx_model_bytes(graph::Vector{UInt8}, metadata)
	protobuf_message() do io
		write_field(io, 1, 8)
		write_field(io, 2, codeunits("Seshat.jl"))
		write_field(io, 3, codeunits(string(pkgversion(@__MODULE__))))
		write_field(io, 7, graph)
		write_field(io, 8, protobuf_message(o -> (write_field(o, 1, codeunits("")); write_field(o, 2, 17))))
		for (k, v) in metadata
			write_field(io, 14, protobuf_message(e -> (write_field(e, 1, codeunits(k)); write_field(e, 2, codeunits(v)))))
		end
	end
end

"""The metadata of the ONNX model `bytes` (its `metadata_props`), by key."""
onnx_metadata(bytes::Bytes) = Dict(text(entry, 1) => text(entry, 2) for entry in messages(bytes, 14))

"""Whether the file `path` is a PyLaia model Seshat wrote as ONNX ([`save_onnx`](@ref))."""
is_pylaia_onnx(path::AbstractString) =
	isfile(path) && endswith(lowercase(path), ".onnx") && (bytes = read(path); haskey(onnx_metadata(view(bytes, 1:length(bytes))), "seshat_pylaia"))

"""
	load_pylaia_onnx(path) -> PyLaiaRecogniser

The PyLaia model Seshat wrote to the ONNX file `path` ([`save_onnx`](@ref)): its settings, height, name and labels from
the file's metadata, its weights from the tensors of its graph, put back in PyTorch's names and layouts, each LSTM's
gates in PyTorch's order and its two biases as they were written.
"""
function load_pylaia_onnx(path::AbstractString)
	bytes = read(path)
	file = view(bytes, 1:length(bytes))
	metadata = onnx_metadata(file)
	haskey(metadata, "seshat_pylaia") || error("$(path) is not a PyLaia model written by Seshat: it has no seshat_pylaia in its metadata.")
	record = JSON.parse(metadata["seshat_pylaia"])
	settings = Dict{String, Any}(String(k) => setting_from_json(v) for (k, v) in record["settings"])
	graph = message(file, 7)
	stored = Dict{String, Tuple{Vector{Int}, Vector{Float32}}}()
	for t in messages(graph, 5)
		values = onnx_tensor(t)
		values === nothing || (stored[text(t, 8)] = (integers(t, 1), vec(values)))
	end
	tensors = Dict{String, Tensor}()
	for (name, (dims, values)) in stored
		if startswith(name, "conv.") || name == "linear.bias"
			tensors[name] = Tensor(dims, values)
		elseif name == "linear.weight_t"
			inputs, labels = dims
			tensors["linear.weight"] = Tensor([labels, inputs], row_major(reshape(values, labels, inputs)))
		elseif (m = match(r"^rnn\.l(?<layer>[0-9]+)\.(?<kind>[WRB])$", name)) !== nothing
			l = m[:layer]
			for (d, suffix) in enumerate(("", "_reverse"))
				if m[:kind] == "B"
					h = dims[2] ÷ 8
					v = values[(d - 1) * 8h + 1:d * 8h]
					tensors["rnn.bias_ih_l$(l)$(suffix)"] = Tensor([4h], v[1:4h][pytorch_gates(h)])
					tensors["rnn.bias_hh_l$(l)$(suffix)"] = Tensor([4h], v[4h + 1:8h][pytorch_gates(h)])
				else
					rows, columns = dims[2], dims[3]
					block = values[(d - 1) * rows * columns + 1:d * rows * columns]
					matrix = permutedims(reshape(block, columns, rows))[pytorch_gates(rows ÷ 4), :]
					tensors["rnn.weight_$(m[:kind] == "W" ? "ih" : "hh")_l$(l)$(suffix)"] = Tensor([rows, columns], row_major(matrix))
				end
			end
		end
	end
	kept = Dict{String, Any}("tracked" => Dict{String, Int64}(String(k) => Int64(v) for (k, v) in record["tracked"]))
	for key in ("epoch", "global_step")
		record[key] === nothing || (kept[key] = Int(record[key]))
	end
	codec = read_syms(IOBuffer(metadata["labels"]), path)
	pylaia_model(settings, tensors, codec, kept, Int(record["height"]), String(record["name"]), path, path)
end
