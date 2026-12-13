# Saving a recognition model in Kraken's format, which Kraken and Seshat read, in either of Kraken's formats: a Core ML file
# (.mlmodel), the file the model was read from, field by field, with the weights of its network, the number of its output
# labels, its codec, its VGSL specification and Kraken's metadata as they now are (a model saved as it was read gives that
# file again, byte for byte); or a safetensors file (.safetensors), as Kraken 7.2 writes it.

"""The varint `x` written to `io`."""
function write_varint(io::IO, x::UInt64)
	while x >= 0x80
		write(io, UInt8(x & 0x7f) | 0x80)
		x >>= 7
	end
	write(io, UInt8(x))
end

"""The field `f`, as it was read, written to `io`."""
function write_field(io::IO, f::Field)
	write_varint(io, UInt64(f.number) << 3 | UInt64(f.wire))
	if f.wire == 0
		write_varint(io, f.value)
	elseif f.wire == 1
		write(io, htol(f.value))
	elseif f.wire == 2
		write_varint(io, UInt64(length(f.bytes)))
		write(io, f.bytes)
	else
		write(io, htol(UInt32(f.value)))
	end
end

"""The field `number` holding `bytes` (wire type 2), written to `io`."""
function write_field(io::IO, number::Int, bytes::AbstractVector{UInt8})
	write_varint(io, UInt64(number) << 3 | 2)
	write_varint(io, UInt64(length(bytes)))
	write(io, bytes)
end

"""The field `number` holding the varint `value`, written to `io`."""
function write_field(io::IO, number::Int, value::Integer)
	write_varint(io, UInt64(number) << 3)
	write_varint(io, reinterpret(UInt64, Int64(value)))
end

"""
The bytes of `message` with its fields in their order, each as `edit` returns it for the field: `nothing` for the field as
it was, bytes for a field of wire type 2, an integer for a varint.
"""
function rewrite(edit, message::Bytes)
	io = IOBuffer()
	for f in fields(message)
		replacement = edit(f)
		replacement === nothing ? write_field(io, f) : write_field(io, f.number, replacement)
	end
	take!(io)
end

rewrite(edit, bytes::Vector{UInt8}) = rewrite(edit, view(bytes, 1:length(bytes)))

"""
A WeightParams message with its floats (field 1, packed) replaced by `values`, as many as it held unless `resized` (the
output layer, to which labels may have been added).
"""
function weight_params(f::Field, values::AbstractArray{Float32}; resized::Bool = false)
	rewrite(f.bytes) do g
		g.number == 1 || return nothing
		g.wire == 2 && (resized || length(g.bytes) == 4length(values)) ||
			error("A weight of the model is stored in a form Seshat does not write ($(length(g.bytes)) bytes for $(length(values)) numbers).")
		collect(reinterpret(UInt8, htol.(vec(values))))
	end
end

"""Row by row, as PyTorch stores a weight (rows, columns) and Core ML keeps it."""
row_major(m::AbstractMatrix{Float32}) = vec(permutedims(m))

"""The parameters of a Core ML layer of `kind` with the weights of `layer`."""
function layer_params(kind::Symbol, params::Bytes, layer)
	if kind === :convolution
		return rewrite(params) do g
			g.number == 90 ? weight_params(g, layer.weight) : g.number == 91 ? weight_params(g, layer.bias) : nothing
		end
	elseif kind === :inner_product
		return rewrite(params) do g
			g.number == 2 ? size(layer.weight, 1) : g.number == 20 ? weight_params(g, row_major(layer.weight); resized = true) :
				g.number == 21 ? weight_params(g, layer.bias; resized = true) : nothing
		end
	elseif kind === :bidirectional_lstm
		directions = (layer.forward, layer.backward)
		k = 0
		return rewrite(params) do g
			g.number == 20 || return nothing
			k += 1
			d = directions[k]
			n = size(d.recurrent, 2)
			gate(i) = (i - 1) * n + 1:i * n
			rewrite(g.bytes) do h
				h.number in 1:4 && return weight_params(h, row_major(d.input[gate(h.number), :]))
				h.number in 20:23 && return weight_params(h, row_major(d.recurrent[gate(h.number - 19), :]))
				h.number in 40:43 && return weight_params(h, d.bias[gate(h.number - 39)])
				nothing
			end
		end
	elseif kind === :custom && layer isa GroupNorm
		# the weight and the bias, the custom layer's two weights, in that order
		k = 0
		return rewrite(params) do g
			g.number == 20 || return nothing
			k += 1
			weight_params(g, k == 1 ? layer.weight : layer.bias)
		end
	end
	nothing
end

"""The layers of a Core ML network with the weights of `layers`, which are in the order `read_layers` reads them."""
function network_bytes(network::Bytes, layers::Vector{Any})
	k = 0
	rewrite(network) do f
		f.number == LAYERS || return nothing
		kind, params = layerkind(f.bytes)
		# an activation, a permutation and a softmax are no layer of their own in `layers`
		kind in (:activation, :permute, :softmax) && return nothing
		k += 1
		layer = layers[k]
		replaced = layer_params(kind, params, layer)
		replaced === nothing && return nothing
		number = first(n for (n, kinds) in KINDS if kinds === kind)
		rewrite(h -> h.number == number ? replaced : nothing, f.bytes)
	end
end

"""
The JSON text of Kraken's metadata entry `key` in the file, kept as it was when its value has not changed, so that a
model saved as it was read gives the same file.
"""
function metadata_text(old::AbstractString, new)
	JSON.parse(old) == new ? old : JSON.json(new)
end

"""
	save_model(path, model)

Writes the recognition model `model` to `path`, in the format of its extension, as Kraken saves a recognition
model; Kraken and [`load_model`](@ref) read it:

- `.safetensors`, Kraken 7.2's default: its tensors in PyTorch's layout, named as Kraken names them, with Kraken's
  metadata (`kraken_meta`), its codec and its VGSL specification as they now are, whatever the format the model was
  read from, so that a model read from a Core ML file is converted, as Kraken's `convert_models` converts it;
- `.mlmodel`, for a model read from a Core ML file: that file, with the weights of its network, its output labels, its
  codec (`codec`), its VGSL specification (`vgsl`) and Kraken's metadata (`kraken_meta`) as they now are. A model
  saved as it was read gives that file again, byte for byte;
- `.onnx`, an ONNX model, which ONNX Runtime and the other runtimes of ONNX run and only Seshat reads back, not
  Kraken ([`save_onnx`](@ref)).
"""
function save_model(path::AbstractString, model::LineRecogniser)
	extension = lowercase(splitext(path)[2])
	extension == ".safetensors" && return save_safetensors(path, model)
	extension == ".onnx" && return save_onnx(path, model)
	extension == ".mlmodel" || throw(ArgumentError("save_model writes a .safetensors, .mlmodel or .onnx file, not $(repr(basename(path)))."))
	isempty(model.file) && throw(ArgumentError("The model was read from safetensors; Seshat writes a Core ML file " *
		"only from the one a model was read from. Save it as .safetensors."))
	save_coreml(path, model)
end

"""
Writes the recognition model `model` to `path` as a safetensors file, as Kraken 7.2's `write_safetensors`
writes it: one model, under the prefix it was read with (a new one, as Kraken's, for a model read from Core ML), its
metadata Kraken's (`_kraken_min_version`, `_tasks`, `_model`, then the model's own, with its codec and VGSL
specification as they now are).
"""
function save_safetensors(path::AbstractString, model::LineRecogniser)
	prefix = isempty(model.prefix) ? string(UUIDs.uuid4()) : model.prefix
	metadata = Dict{String, Any}(model.metadata)
	tasks = get(metadata, "model_type", ["recognition"])
	tasks isa AbstractString && (tasks = [tasks])
	metadata["model_type"] = tasks
	metadata["_tasks"] = tasks
	metadata["_model"] = "TorchVGSLModel"
	haskey(metadata, "_kraken_min_version") || (metadata["_kraken_min_version"] = "5.0.0")
	metadata["codec"] = codec_map(model)
	metadata["vgsl"] = model.vgsl
	tensors = layer_tensors(vgsl_blocks(model.vgsl, path), model.layers, model.biases, prefix)
	write_safetensors(path, Dict("kraken_meta" => JSON.json(Dict(prefix => metadata))), tensors)
end

"""
Writes the recognition model `model`, read from a Core ML file, to `path` as a Core ML file: that file, with the
weights of its network, its output labels, its codec, its VGSL specification and Kraken's metadata as they now are.
"""
function save_coreml(path::AbstractString, model::LineRecogniser)
	root = view(model.file, 1:length(model.file))
	labels = length(model.codec)
	codec = codec_map(model)
	# Kraken's metadata, with the codec and VGSL specification it keeps there as the model now has them
	metadata = copy(model.metadata)
	haskey(metadata, "codec") && (metadata["codec"] = codec)
	haskey(metadata, "vgsl") && (metadata["vgsl"] = model.vgsl)
	bytes = rewrite(root) do f
		if f.number == NEURAL_NETWORK
			return network_bytes(f.bytes, model.layers)
		elseif f.number == DESCRIPTION
			return rewrite(f.bytes) do g
				if g.number == 10
					# the output's shape (batch, labels, height, width)
					return rewrite(g.bytes) do h
						h.number == 3 || return nothing
						rewrite(h.bytes) do t
							t.number == 5 || return nothing
							rewrite(t.bytes) do a
								a.number == 1 || return nothing
								a.wire == 2 || error("The output shape of the model is stored in a form Seshat does not write.")
								shape = integers(t.bytes, 1)
								length(shape) == 4 || error("The output of the model has the shape $(shape), not (batch, labels, height, width).")
								shape[2] = labels
								io = IOBuffer()
								foreach(x -> write_varint(io, reinterpret(UInt64, Int64(x))), shape)
								take!(io)
							end
						end
					end
				end
				g.number == METADATA || return nothing
				rewrite(g.bytes) do entry
					entry.number == USER_DEFINED || return nothing
					key, value = text(entry.bytes, 1), text(entry.bytes, 2)
					new = key == "codec" ? metadata_text(value, codec) : key == "vgsl" ? model.vgsl :
						key == "kraken_meta" ? metadata_text(value, metadata) : value
					new == value && return nothing
					rewrite(e -> e.number == 2 ? Vector{UInt8}(codeunits(new)) : nothing, entry.bytes)
				end
			end
		end
		nothing
	end
	write(path, bytes)
	path
end
