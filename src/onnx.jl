# A reader of the weights of an ONNX file, with protobuf.jl: the tensors of its graph, by their names, and its nodes,
# enough for a model whose network Seshat computes itself (parseq.jl) to take its weights from the file. A tensor
# that PyTorch's export left without a name of its own (`onnx::MatMul_40490`) is named after the first node that uses
# it, as the export names its nodes after the modules of the network (`encoder.blocks.0.attn.qkv.MatMul`).

"""
A node of an ONNX graph: its operator (`op`, as `"MatMul"`), its `name`, the names of its `inputs` and `outputs`, for a
`Constant` of numbers its value (`value`), else `nothing`, and its attributes of integers (`ints`, as `"strides" =>
[2, 2]`, an attribute of one integer as a vector of one).
"""
struct ONNXNode
	op::String
	name::String
	inputs::Vector{String}
	outputs::Vector{String}
	value::Union{Nothing, Array{Float32}}
	ints::Dict{String, Vector{Int}}
end

"""
The graph of an ONNX file as Seshat reads it: its tensors of numbers (`tensors`), by the names `onnx_weights` gives
them, each laid out as Julia lays out an array, its dimensions in the reverse order of the file's (a weight of
PyTorch's `Linear`, (outputs, inputs) in PyTorch, is (outputs, inputs) here too when the file has it as a `MatMul`'s
(inputs, outputs)); its `nodes`, in the order of the file; and its `inputs`, each its name and its dimensions in the
file's order, 0 for one the file leaves free; and the same tensors by their names in the file (`file_tensors`), as
the nodes name their inputs.
"""
struct ONNXGraph
	tensors::Dict{String, Array{Float32}}
	nodes::Vector{ONNXNode}
	inputs::Vector{Pair{String, Vector{Int}}}
	file_tensors::Dict{String, Array{Float32}}
end

# ONNX's numbers of fields: ModelProto.graph 7; GraphProto.node 1, .initializer 5, .input 11; ValueInfoProto.name 1,
# .type 2; TypeProto.tensor_type 1; TypeProto.Tensor.shape 2; TensorShapeProto.dim 1; Dimension.dim_value 1; NodeProto.input 1, .output 2, .name 3,
# .op_type 4, .attribute 5; AttributeProto.name 1, .i 3, .t 5, .ints 8, .type 20 (2 INT, 7 INTS); TensorProto.dims 1, .data_type 2, .float_data 4, .name 8,
# .raw_data 9, .data_location 14; and the data types of numbers Seshat reads: 1 float, 7 int64, 9 bool, 11 double
const ONNX_FLOAT, ONNX_INT64, ONNX_BOOL, ONNX_DOUBLE = 1, 7, 9, 11

"""The numbers of the tensor `tensor` (a TensorProto) as `Float32`, laid out as Julia lays out an array, or `nothing` for one of another type or held outside the file."""
function onnx_tensor(tensor::Bytes)
	integer(tensor, 14) == 1 && return nothing
	dims = Tuple(reverse(integers(tensor, 1)))
	kind = integer(tensor, 2)
	raw = message(tensor, 9)
	values = if kind == ONNX_FLOAT
		raw === nothing ? floats(tensor, 4) : ltoh.(reinterpret(Float32, copy(raw)))
	elseif raw === nothing
		return nothing
	elseif kind == ONNX_DOUBLE
		Float32.(ltoh.(reinterpret(Float64, copy(raw))))
	elseif kind == ONNX_INT64
		Float32.(ltoh.(reinterpret(Int64, copy(raw))))
	elseif kind == ONNX_BOOL
		Float32.(raw .!= 0x00)
	else
		return nothing
	end
	length(values) == prod(dims; init = 1) || error("A tensor of the ONNX file has $(length(values)) numbers for the dimensions $(reverse(dims)).")
	reshape(values, dims)
end

"""
	read_onnx(path) -> ONNXGraph

The graph of the ONNX file at `path`: its tensors of numbers held in the file, named as `onnx_weights` names them, and
its nodes.
"""
function read_onnx(path::AbstractString)
	bytes = read(path)
	model = view(bytes, 1:length(bytes))
	graph = message(model, 7)
	graph === nothing && error("$(path) has no graph: it is not an ONNX model.")
	tensors = Pair{String, Array{Float32}}[]
	for t in messages(graph, 5)
		values = onnx_tensor(t)
		values === nothing || push!(tensors, text(t, 8) => values)
	end
	nodes = ONNXNode[]
	for n in messages(graph, 1)
		inputs, outputs, value, ints = String[], String[], nothing, Dict{String, Vector{Int}}()
		op = text(n, 4)
		for f in fields(n)
			f.number == 1 && push!(inputs, String(copy(f.bytes)))
			f.number == 2 && push!(outputs, String(copy(f.bytes)))
			f.number == 5 || continue
			name, kind = text(f.bytes, 1), integer(f.bytes, 20)
			if op == "Constant" && name == "value"
				t = message(f.bytes, 5)
				t === nothing || (value = onnx_tensor(t))
			elseif kind == 2
				ints[name] = [integer(f.bytes, 3)]
			elseif kind == 7
				ints[name] = integers(f.bytes, 8)
			end
		end
		push!(nodes, ONNXNode(op, text(n, 3), inputs, outputs, value, ints))
	end
	ONNXGraph(onnx_weights(tensors, nodes), nodes, graph_inputs(graph, Set(first.(tensors))), Dict(tensors))
end

"""
The inputs of the ONNX graph `graph`, each its name and its dimensions in the file's order, 0 for one the file leaves
free; an input named in `weights` is one of its weights, as older exports list them, and left out.
"""
function graph_inputs(graph::Bytes, weights::AbstractSet{String})
	inputs = Pair{String, Vector{Int}}[]
	for value in messages(graph, 11)
		name = text(value, 1)
		name in weights && continue
		kind = message(value, 2)
		tensor = kind === nothing ? nothing : message(kind, 1)
		shape = tensor === nothing ? nothing : message(tensor, 2)
		push!(inputs, name => (shape === nothing ? Int[] : [integer(d, 1) for d in messages(shape, 1)]))
	end
	inputs
end

"""The inputs of the graph of the ONNX file at `path`, as `graph_inputs` gives them, without reading its nodes or tensors."""
function onnx_inputs(path::AbstractString)
	bytes = read(path)
	graph = message(view(bytes, 1:length(bytes)), 7)
	graph === nothing && error("$(path) has no graph: it is not an ONNX model.")
	graph_inputs(graph, Set{String}())
end

"""
The tensors `tensors` of an ONNX graph of the nodes `nodes`, each its name in the file and its numbers, in the order of
the file, named: a tensor named after a module of the network
(`model.encoder.pos_embed`) keeps its name, less the prefix `model.`; one left without a name of its own is named after
the first node that uses it, directly or through an `Identity`, that node's name without the numbers PyTorch's export
adds to a module called more than once (`/decoder/layers.0/self_attn_101/MatMul_1`, the 102nd call of the decoder's
self-attention, names `decoder.layers.0.self_attn.MatMul_1`). A tensor no node uses, or whose name another took first,
is left out.
"""
function onnx_weights(tensors::Vector{Pair{String, Array{Float32}}}, nodes::Vector{ONNXNode})
	held = Set(first.(tensors))
	identity = Dict(n.outputs[1] => n.inputs[1] for n in nodes if n.op == "Identity" && !isempty(n.inputs) && !isempty(n.outputs))
	first_user = Dict{String, String}()
	for n in nodes
		n.op == "Identity" && continue
		for input in n.inputs
			source = get(identity, input, input)
			source in held && !haskey(first_user, source) && (first_user[source] = n.name)
		end
	end
	named = Dict{String, Array{Float32}}()
	for (name, values) in tensors
		startswith(name, "model.") && (named[name[7:end]] = values)
	end
	for (name, values) in tensors
		(startswith(name, "model.") || !haskey(first_user, name)) && continue
		parts = split(strip(first_user[name], '/'), '/')
		modules = [replace(p, r"_\d+$" => "") for p in parts[1:end - 1]]
		key = join(vcat(modules, parts[end]), '.')
		# timm's blocks are named twice by the export, as /encoder/blocks/blocks.0/
		key = replace(key, r"\bblocks\.blocks\." => "blocks.")
		haskey(named, key) || (named[key] = values)
	end
	named
end

"""
	onnx_operators(path) -> (opset, nodes, counts)

The operators of the graph of the ONNX file at `path`, read without its tensors: the version of ONNX's operators it
uses (`opset`, of the default domain; ModelProto.opset_import 8, OperatorSetIdProto.domain 1, .version 2), its number of
nodes, and how many nodes there are of each operator (`counts`, as `"MatMul" => 523`).
"""
function onnx_operators(path::AbstractString)
	bytes = read(path)
	model = view(bytes, 1:length(bytes))
	graph = message(model, 7)
	graph === nothing && error("$(path) has no graph: it is not an ONNX model.")
	opset = 0
	for o in messages(model, 8)
		isempty(text(o, 1)) && (opset = integer(o, 2))
	end
	counts = Dict{String, Int}()
	nodes = 0
	for n in messages(graph, 1)
		op = text(n, 4)
		counts[op] = get(counts, op, 0) + 1
		nodes += 1
	end
	opset, nodes, counts
end
