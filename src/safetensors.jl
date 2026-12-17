# Ported from Kraken 7.2 (kraken/models/loaders.py, kraken/models/writers.py, kraken/lib/vgsl/model.py), Copyright Benjamin Kiessling, Apache License 2.0: see NOTICE.md.
# Models in safetensors, the format Kraken 7.2 saves them in by default: a header in JSON, with Kraken's
# metadata of each model of the file (`kraken_meta`, by a prefix of its own) and the name, type, shape and place of each
# tensor, then the tensors, each in PyTorch's layout (row by row). A model's layers are built from its VGSL
# specification, as Kraken's TorchVGSLModel builds them, and their weights read from the tensors it names
# (`<prefix>.nn.<layer name>.<module>.<weight>`).

"""Whether `bytes` are those of a safetensors file: a length of 8 bytes, then the header, which opens with `{`."""
is_safetensors(bytes::AbstractVector{UInt8}) = length(bytes) > 8 && bytes[9] == UInt8('{')

"""A tensor of a safetensors file: its shape, as PyTorch's (rows first), and its values in PyTorch's order."""
struct Tensor
	shape::Vector{Int}
	values::Vector{Float32}
end

"""
The values of a tensor of the type `dtype` from its bytes `raw`, as `Float32`s: 32-bit floats, or bfloat16, each
value's 16 bits the upper half of a 32-bit float, which holds it exactly.
"""
function tensor_values(raw::AbstractVector{UInt8}, dtype::AbstractString)
	if dtype == "F32"
		values = Vector{Float32}(undef, length(raw) ÷ 4)
		copyto!(values, reinterpret(Float32, raw))
		return values .= ltoh.(values)
	end
	dtype == "BF16" || error("Seshat reads tensors of F32 and BF16, not $(dtype).")
	[reinterpret(Float32, UInt32(ltoh(h)) << 16) for h in reinterpret(UInt16, raw)]
end

"""
The metadata (`__metadata__`, names to texts) and the tensors (names to `Tensor`s) of the safetensors file `bytes`,
read from `source`. Tensors of 32-bit floats and of bfloat16 are read (`tensor_values`); another type is an error.
"""
function read_safetensors(bytes::Vector{UInt8}, source::AbstractString)
	length(bytes) >= 8 || error("$(source) is too short to be a safetensors file.")
	n = Int(ltoh(reinterpret(UInt64, bytes[1:8])[1]))
	8 + n <= length(bytes) || error("The header of $(source) runs past the end of the file.")
	header = JSON.parse(String(bytes[9:8 + n]))
	start = 8 + n
	metadata = Dict{String, String}(String(k) => String(v) for (k, v) in get(header, "__metadata__", Dict{String, Any}()))
	tensors = Dict{String, Tensor}()
	for (name, entry) in header
		name == "__metadata__" && continue
		# the count of a batch normalisation's training batches, which inference does not use
		entry["dtype"] == "I64" && endswith(name, "num_batches_tracked") && continue
		dtype = entry["dtype"]
		dtype in ("F32", "BF16") || error("The tensor $(name) of $(source) is of type $(dtype); Seshat reads F32 and BF16.")
		from, to = entry["data_offsets"]
		tensors[String(name)] = Tensor(Int.(entry["shape"]), tensor_values(view(bytes, start + from + 1:start + to), dtype))
	end
	metadata, tensors
end

"""
The counts of training batches of the batch normalisations of the model `prefix` of the safetensors file `bytes`
(`num_batches_tracked`, a 64-bit integer each), by the names of their tensors.
"""
function batch_counts(bytes::Vector{UInt8}, prefix::AbstractString)
	n = Int(ltoh(reinterpret(UInt64, bytes[1:8])[1]))
	header = JSON.parse(String(bytes[9:8 + n]))
	counts = Dict{String, Int64}()
	for (name, entry) in header
		name == "__metadata__" && continue
		startswith(name, prefix * ".") && endswith(name, "num_batches_tracked") && entry["dtype"] == "I64" || continue
		from, to = entry["data_offsets"]
		to - from == 8 || continue
		counts[String(name)] = ltoh(reinterpret(Int64, bytes[8 + n + from + 1:8 + n + to])[1])
	end
	counts
end

"""
Writes the safetensors file `path` with the metadata `metadata` (names to texts), the tensors `tensors` (names to
`Tensor`s) and the 64-bit integers `counts` (names to numbers, each a tensor of no dimensions, as the counts of training
batches of batch normalisations), as the safetensors library writes it: the tensors in the order of their names, the
header padded with spaces to a multiple of 8 bytes.
"""
function write_safetensors(path::AbstractString, metadata::AbstractDict, tensors::AbstractDict{String, Tensor},
		counts::AbstractDict{String, Int64} = Dict{String, Int64}())
	names = sort!(collect(union(keys(tensors), keys(counts))))
	header = Dict{String, Any}("__metadata__" => Dict{String, String}(metadata))
	offset = 0
	for name in names
		if haskey(counts, name)
			header[name] = Dict{String, Any}("dtype" => "I64", "shape" => Int[], "data_offsets" => [offset, offset + 8])
			offset += 8
			continue
		end
		t = tensors[name]
		length(t.values) == prod(t.shape; init = 1) || error("The tensor $(name) has $(length(t.values)) values for the shape $(t.shape).")
		header[name] = Dict{String, Any}("dtype" => "F32", "shape" => t.shape, "data_offsets" => [offset, offset + 4length(t.values)])
		offset += 4length(t.values)
	end
	text = JSON.json(header)
	text *= " "^(mod(-ncodeunits(text), 8))
	open(path, "w") do io
		write(io, htol(UInt64(ncodeunits(text))))
		write(io, text)
		for name in names
			haskey(counts, name) ? write(io, htol(counts[name])) : write(io, htol.(tensors[name].values))
		end
	end
	path
end

"""
A block of a VGSL specification, as Kraken's TorchVGSLModel parses it: its kind (`:conv`, `:dropout`, `:maxpool`,
`:reshape`, `:lstm`, `:groupnorm`, `:output`), its name (that of its tensors) and its parameters.
"""
struct VGSLBlock
	kind::Symbol
	name::String
	parameters::NamedTuple
end

const VGSL_BLOCKS = [
	(:lstm, r"^(?<type>L|G)(?<dir>f|r|b)(?<dim>x|y)(?<sum>s)?(?<legacy>c|o)?(?<name>\{\w+\})?(?<out>\d+)"),
	(:dropout, r"^(?<type>Do)(?<name>\{\w+\})?(?<p>(\d+(\.\d*)?|\.\d+))?(,(?<dim>\d+))?"),
	(:maxpool, r"^(?<type>Mp)(?<name>\{\w+\})?(?<kh>\d+),(?<kw>\d+)(?:,(?<sh>\d+),(?<sw>\d+))?"),
	(:conv, r"^(?<type>C)(?<trans>T)?(?<nl>lr|s|t|r|l|m)(?<name>\{\w+\})?(?<kh>\d+),(?<kw>\d+),(?<out>\d+)(,(?<sh>\d+),(?<sw>\d+))?(,(?<dh>\d+),(?<dw>\d+))?"),
	(:output, r"^(?<type>O)(?<name>\{\w+\})?(?<dim>2|1|0)(?<nl>l|s|c)(?<aug>a)?(?<out>\d+)"),
	(:reshape, r"^(?<type>S)(?<name>\{\w+\})?(?<dim>\d+)\((?<a>\d+)x(?<b>\d+)\)(?<high>\d+),(?<low>\d+)"),
	(:groupnorm, r"^(?<type>Gn)(?<name>\{\w+\})?(?<groups>\d+)"),
]

# Kraken's map of VGSL's dimensions (batch, height, width, depth) to PyTorch's (batch, channels, height, width)
const VGSL_DIMENSIONS = Dict(0 => 0, 1 => 2, 2 => 3, 3 => 1)

number(m::RegexMatch, key::Symbol, default) = m[key] === nothing ? default : parse(typeof(default), m[key])

"""
The blocks of the VGSL specification `vgsl` (of the model at `source`) after its input, as Kraken parses them, each
named as Kraken names it (its own name, or the kind and its index). Networks in series or in parallel within the
specification are an error.
"""
function vgsl_blocks(vgsl::AbstractString, source::AbstractString)
	spec = strip(vgsl)
	startswith(spec, "[") && endswith(spec, "]") || error("The VGSL specification of $(source) is not a network in series.")
	blocks = split(spec[2:end - 1], ' '; keepempty = false)[2:end]
	map(enumerate(blocks)) do (index, block)
		for (kind, pattern) in VGSL_BLOCKS
			m = match(pattern, block)
			m === nothing && continue
			# a block without a name of its own is named as Kraken names it, by its type and number: an output of two
			# dimensions, a convolution, by its activation (`l_16`), as Kraken's build_output names it
			type = kind === :output && m[:dim] == "2" ? m[:nl] : m[:type]
			name = m[:name] === nothing ? replace(type, r"\W+" => "_") * "_$(index - 1)" : m[:name][2:end - 1]
			parameters = if kind === :conv
				(activation = m[:nl], kernel = (parse(Int, m[:kh]), parse(Int, m[:kw])), out = parse(Int, m[:out]),
					stride = (number(m, :sh, 1), number(m, :sw, 1)), dilation = (number(m, :dh, 1), number(m, :dw, 1)),
					transposed = m[:trans] !== nothing)
			elseif kind === :dropout
				(p = number(m, :p, 0.5), dim = number(m, :dim, 1))
			elseif kind === :maxpool
				kernel = (parse(Int, m[:kh]), parse(Int, m[:kw]))
				(kernel = kernel, stride = (number(m, :sh, kernel[1]), number(m, :sw, kernel[2])))
			elseif kind === :reshape
				a, b = parse(Int, m[:a]), parse(Int, m[:b])
				a == 0 ? (a = -1) : b == 0 && (b = -1)
				(src_dim = VGSL_DIMENSIONS[parse(Int, m[:dim])], part_a = a, part_b = b,
					high = VGSL_DIMENSIONS[parse(Int, m[:high])], low = VGSL_DIMENSIONS[parse(Int, m[:low])])
			elseif kind === :lstm
				(type = m[:type], direction = m[:dir], vertical = m[:dim] == "y", summarize = m[:sum] !== nothing,
					legacy = m[:legacy] !== nothing, hidden = parse(Int, m[:out]))
			elseif kind === :groupnorm
				(groups = parse(Int, m[:groups]),)
			else
				(dim = parse(Int, m[:dim]), activation = m[:nl], augmented = m[:aug] !== nothing, out = parse(Int, m[:out]))
			end
			return VGSLBlock(kind, name, parameters)
		end
		error("The block $(block) of the VGSL specification of $(source) is of a kind Seshat does not compute.")
	end
end

const CONV_ACTIVATIONS = Dict("r" => :relu, "t" => :tanh, "s" => :sigmoid, "l" => :linear)

"""The shape of the tensor `name` of `tensors`, of the model at `source`."""
function tensor_shape(tensors::AbstractDict{String, Tensor}, name::AbstractString, source::AbstractString)
	haskey(tensors, name) || error("$(source) has no tensor $(name).")
	tensors[name].shape
end

"""The tensor `name` of `tensors`, of the shape `shape`, for the model at `source`."""
function tensor(tensors::AbstractDict{String, Tensor}, name::AbstractString, shape, source::AbstractString)
	haskey(tensors, name) || error("$(source) has no tensor $(name).")
	t = tensors[name]
	t.shape == collect(shape) || error("The tensor $(name) of $(source) has the shape $(t.shape), not $(collect(shape)).")
	t.values
end

"""The names of the tensors of the input and recurrent biases of one direction of the LSTM `name`."""
lstm_bias_names(name::AbstractString, reverse::Bool) =
	(s = reverse ? "_reverse" : ""; ("nn.$(name).layer.bias_ih_l0$(s)", "nn.$(name).layer.bias_hh_l0$(s)"))

"""
The layers of the network of the VGSL blocks `blocks`, with their weights from the tensors `tensors` of the model
`prefix` (of the file `source`), laid out as `read_layers` lays out those of a Core ML file, and the input and recurrent
biases of each direction of each LSTM, which Seshat adds into one (by the name of the input bias's tensor).
"""
function safetensors_layers(blocks::Vector{VGSLBlock}, tensors::AbstractDict{String, Tensor}, prefix::AbstractString,
		source::AbstractString)
	layers = Any[]
	biases = Dict{String, NTuple{2, Vector{Float32}}}()
	# whether PyTorch's tensor is channels-last at this point, as in read_layers
	channels_last = false
	key(block, rest) = "$(prefix).nn.$(block.name).$(rest)"
	for block in blocks
		p = block.parameters
		if block.kind === :conv || (block.kind === :output && p.dim == 2)
			if block.kind === :conv
				p.transposed && error("Layer $(block.name) of $(source) is a transposed convolution, which Seshat does not compute.")
				p.dilation == (1, 1) || error("Layer $(block.name) of $(source) is a dilated convolution, which Seshat does not compute.")
				haskey(CONV_ACTIVATIONS, p.activation) ||
					error("Layer $(block.name) of $(source) has an activation ($(p.activation)) Seshat does not compute.")
				activation, (kh, kw), (sh, sw) = CONV_ACTIVATIONS[p.activation], p.kernel, p.stride
			else
				# Kraken's heatmap output: a 1 × 1 convolution with a sigmoid
				p.activation == "l" || error("Layer $(block.name) of $(source) is an output Seshat does not compute.")
				activation, (kh, kw), (sh, sw) = :sigmoid, (1, 1), (1, 1)
			end
			out, in = tensor_shape(tensors, key(block, "co.weight"), source)[1:2]
			weight = reshape(tensor(tensors, key(block, "co.weight"), (out, in, kh, kw), source), kw, kh, in, out)
			bias = tensor(tensors, key(block, "co.bias"), (out,), source)
			push!(layers, Convolution(weight, bias, ((kw - 1) ÷ 2, (kh - 1) ÷ 2), (sw, sh), activation))
		elseif block.kind === :output
			p.activation == "c" && p.dim == 1 && !p.augmented ||
				error("Layer $(block.name) of $(source) is an output Seshat does not compute.")
			in = tensor_shape(tensors, key(block, "lin.weight"), source)[2]
			weight = rowmajor(tensor(tensors, key(block, "lin.weight"), (p.out, in), source), p.out)
			push!(layers, Linear(weight, tensor(tensors, key(block, "lin.bias"), (p.out,), source)))
			channels_last = false
		elseif block.kind === :maxpool
			(kh, kw), (sh, sw) = p.kernel, p.stride
			push!(layers, MaxPool((kw, kh), (sw, sh)))
		elseif block.kind === :reshape
			push!(layers, Reshape(p.src_dim, p.part_a, p.part_b, p.high, p.low))
			channels_last = false
		elseif block.kind === :groupnorm
			channels = tensor_shape(tensors, key(block, "layer.weight"), source)[1]
			push!(layers, GroupNorm(p.groups, tensor(tensors, key(block, "layer.weight"), (channels,), source),
				tensor(tensors, key(block, "layer.bias"), (channels,), source), channels_last))
		elseif block.kind === :dropout
			push!(layers, Dropout(p.p, p.dim))
		else
			p.type == "L" && p.direction == "b" && !p.summarize && !p.legacy ||
				error("Layer $(block.name) of $(source) is an LSTM Seshat does not compute (only bidirectional ones, Lbx and Lby).")
			h = p.hidden
			directions = map((false, true)) do reverse
				s = reverse ? "_reverse" : ""
				in = tensor_shape(tensors, key(block, "layer.weight_ih_l0$(s)"), source)[2]
				input = rowmajor(tensor(tensors, key(block, "layer.weight_ih_l0$(s)"), (4h, in), source), 4h)
				recurrent = rowmajor(tensor(tensors, key(block, "layer.weight_hh_l0$(s)"), (4h, h), source), 4h)
				ih_name, hh_name = lstm_bias_names(block.name, reverse)
				ih = tensor(tensors, "$(prefix).$(ih_name)", (4h,), source)
				hh = tensor(tensors, "$(prefix).$(hh_name)", (4h,), source)
				biases[ih_name] = (ih, hh)
				LSTMDirection(input, recurrent, ih .+ hh)
			end
			push!(layers, BidirectionalLSTM(directions..., p.vertical))
			channels_last = p.vertical
		end
	end
	layers, biases
end

"""
The input and recurrent biases of each direction of each LSTM of `layers`, the network of the VGSL blocks `blocks`,
read from a Core ML file, which keeps their sum: as Kraken loads it, the recurrent bias is the sum and the input bias 0.
"""
function coreml_biases(blocks::Vector{VGSLBlock}, layers::Vector{Any})
	biases = Dict{String, NTuple{2, Vector{Float32}}}()
	for (block, layer) in zip(blocks, layers)
		layer isa BidirectionalLSTM || continue
		for (reverse, direction) in ((false, layer.forward), (true, layer.backward))
			ih_name, _ = lstm_bias_names(block.name, reverse)
			biases[ih_name] = (zeros(Float32, length(direction.bias)), copy(direction.bias))
		end
	end
	biases
end

"""
The tensors of the network `layers` (of the VGSL blocks `blocks`) under `prefix`, in PyTorch's layout, as Kraken saves
them. The bias of each direction of an LSTM is split into the input and recurrent biases as they were read (`biases`),
each with half of its change since, as PyTorch, which gives both the same gradient, changes each.
"""
function layer_tensors(blocks::Vector{VGSLBlock}, layers::Vector{Any}, biases::AbstractDict, prefix::AbstractString)
	length(blocks) == length(layers) ||
		error("The model has $(length(layers)) layers but its VGSL specification $(length(blocks)) blocks.")
	tensors = Dict{String, Tensor}()
	add(block, rest, shape, values) = (tensors["$(prefix).nn.$(block.name).$(rest)"] = Tensor(collect(shape), values))
	for (block, layer) in zip(blocks, layers)
		if layer isa Convolution
			kw, kh, in, out = size(layer.weight)
			add(block, "co.weight", (out, in, kh, kw), vec(layer.weight))
			add(block, "co.bias", (out,), copy(layer.bias))
		elseif layer isa Linear
			add(block, "lin.weight", size(layer.weight), row_major(layer.weight))
			add(block, "lin.bias", (length(layer.bias),), copy(layer.bias))
		elseif layer isa GroupNorm
			add(block, "layer.weight", (length(layer.weight),), copy(layer.weight))
			add(block, "layer.bias", (length(layer.bias),), copy(layer.bias))
		elseif layer isa BidirectionalLSTM
			for (reverse, direction) in ((false, layer.forward), (true, layer.backward))
				s = reverse ? "_reverse" : ""
				add(block, "layer.weight_ih_l0$(s)", size(direction.input), row_major(direction.input))
				add(block, "layer.weight_hh_l0$(s)", size(direction.recurrent), row_major(direction.recurrent))
				ih_name, hh_name = lstm_bias_names(block.name, reverse)
				ih, hh = biases[ih_name]
				change = (direction.bias .- (ih .+ hh)) ./ 2
				tensors["$(prefix).$(ih_name)"] = Tensor([length(ih)], ih .+ change)
				tensors["$(prefix).$(hh_name)"] = Tensor([length(hh)], hh .+ change)
			end
		end
	end
	tensors
end

"""
The prefix and Kraken's metadata of the model of the safetensors file `path` (read as `metadata`) for the task `task`
(`"recognition"` or `"segmentation"`), which must be the only one for it, and a Kraken VGSL model.
"""
function kraken_model(metadata::AbstractDict, path::AbstractString, task::AbstractString; kinds = ("TorchVGSLModel",))
	haskey(metadata, "kraken_meta") || error("$(path) has no Kraken metadata (kraken_meta): it is not a model Kraken saved.")
	models = JSON.parse(metadata["kraken_meta"])
	found = [(String(prefix), m) for (prefix, m) in models if task in something(get(m, "_tasks", nothing), Any[])]
	isempty(found) && error("$(path) holds no $(task) model.")
	length(found) == 1 || error("$(path) holds $(length(found)) $(task) models; Seshat reads a file with one.")
	prefix, model = only(found)
	kind = get(model, "_model", nothing)
	kind in kinds || error("The $(task) model of $(path) is a $(kind), which Seshat does not read.")
	kind == "TorchVGSLModel" && !haskey(model, "vgsl") && error("The $(task) model of $(path) has no VGSL specification.")
	prefix, model
end

"""A value of Kraken's metadata that may be kept as JSON text, parsed."""
json_value(value) = value isa AbstractString ? JSON.parse(value) : value
