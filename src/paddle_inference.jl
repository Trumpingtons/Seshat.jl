# PaddlePaddle's own format of a model for inference, as PaddleOCR exports a model it trained and as many fine-tuned
# models are published: a folder of three files. `inference.json` is the program, in PaddlePaddle's intermediate
# representation (PIR), whose parameters each name a tensor (as conv2d_12.w_0) and give its shape; `inference.pdiparams`
# holds the tensors, one after another in the order of their names, each a header (a version, the levels of its LoD,
# a version and a `TensorDesc` of protobuf: its data type and dimensions) then its values; `inference.yml` names the
# model and lists its characters. PaddlePaddle numbers the tensors of each kind of layer (conv2d, batch_norm2d, linear,
# layer_norm) in the order the network builds its layers, a number left out for each layer the export drops (those
# that serve only in training). Read without PaddlePaddle or Python.

"""Whether `path` is a folder of a model in PaddlePaddle's format for inference: `inference.json`, `inference.pdiparams` and `inference.yml`."""
is_paddle_inference_folder(path::AbstractString) =
	isdir(path) && all(f -> isfile(joinpath(path, f)), ("inference.json", "inference.pdiparams", "inference.yml"))

"""
The parameters of the program `inference.json` of `folder`, each its name and shape, from the operations of
PaddlePaddle's intermediate representation that declare a parameter (`"#": "p"`).
"""
function pir_parameters(folder::AbstractString)
	program = JSON.parse(read(joinpath(folder, "inference.json"), String))
	found = Tuple{String, Vector{Int}}[]
	function walk(x)
		if x isa AbstractDict
			if get(x, "#", nothing) == "p"
				push!(found, (String(x["A"][4]), Int.(x["O"]["TT"]["D"][2])))
			end
			foreach(walk, values(x))
		elseif x isa AbstractVector
			foreach(walk, x)
		end
	end
	walk(program)
	found
end

"""
The tensors of `inference.pdiparams` of `folder`, in their order in the file, each its dimensions and its values,
32-bit floats; `bytes` the file.
"""
function pdiparams_tensors(bytes::Vector{U}, source::AbstractString) where {U <: UInt8}
	tensors = Tensor[]
	i = 1
	read_int(T) = (v = ltoh(reinterpret(T, bytes[i:i + sizeof(T) - 1])[1]); i += sizeof(T); v)
	while i <= length(bytes)
		read_int(UInt32)
		for _ in 1:read_int(UInt64)
			i += Int(read_int(UInt64))
		end
		read_int(UInt32)
		n = Int(read_int(Int32))
		desc = view(bytes, i:i + n - 1)
		i += n
		dtype, dims = integer(desc, 1), integers(desc, 2)
		# PaddlePaddle's VarType: 5 is a 32-bit float
		dtype == 5 || error("A tensor of $(source) is of PaddlePaddle's data type $(dtype); Seshat reads 32-bit floats.")
		count = prod(dims; init = 1)
		push!(tensors, Tensor(dims, Vector{Float32}(reinterpret(Float32, bytes[i:i + 4count - 1]))))
		i += 4count
	end
	tensors
end

"""
The tensors of the model in PaddlePaddle's format in `folder`, by PaddlePaddle's names: the parameters of its program,
sorted by name, as `inference.pdiparams` holds them, each checked against the shape the program gives it. A name
PaddlePaddle gave a parameter of a copy of the network (`conv2d_7.w_0_deepcopy_35`, as in a model exported after a
deep copy) is read without its suffix (`conv2d_7.w_0`), once the file's order is taken from the names as they are.
"""
function paddle_inference_raw(folder::AbstractString)
	source = joinpath(folder, "inference.pdiparams")
	parameters = sort!(pir_parameters(folder); by = first)
	tensors = pdiparams_tensors(read(source), source)
	length(parameters) == length(tensors) ||
		error("$(source) holds $(length(tensors)) tensors, and the program of $(folder) $(length(parameters)) parameters.")
	raw = Dict{String, Tensor}()
	for ((name, shape), tensor) in zip(parameters, tensors)
		shape == tensor.shape || error("The tensor $(name) of $(source) is $(tensor.shape), and the program gives it $(shape).")
		key = replace(name, r"_deepcopy_\d+$" => "")
		haskey(raw, key) && error("The program of $(folder) has two parameters $(key).")
		raw[key] = tensor
	end
	raw
end

"""
The layers of `kind` of `raw` (as conv2d, linear), PaddlePaddle's tensors by name, in the order of their numbers, which
is the order the network builds them: each its number.
"""
function paddle_layer_numbers(raw::AbstractDict, kind::AbstractString)
	pattern = Regex("^$(kind)_(?<number>\\d+)\\.")
	sort!(unique!([parse(Int, m[:number]) for m in (match(pattern, k) for k in keys(raw)) if m !== nothing]))
end

"""
The names of the layers of a PP-OCRv5 server recognition model, as the port to Transformers names them, each kind in
the order PaddleOCR builds the network: its convolutions with their batch normalisations (the HGNetV2 of `hgnet`, the
`backbone_config` of [`ppocrv5_config`](@ref), then the five of the neck), its linear layers (those of each of
`depth` Transformer blocks, then the head) and its layer normalisations (two of each block, then the neck's).
"""
function ppocrv5_server_layer_names(hgnet::AbstractDict, depth::Int)
	convs = String["model.backbone.embedder.stem$(k)" for k in ("1", "2a", "2b", "3", "4")]
	setting(key, default) = get(hgnet, key, default)
	for s in eachindex(setting("stage_in_channels", [48, 128, 512, 1024]))
		n = "model.backbone.encoder.stages.$(s - 1)"
		Bool(setting("stage_downsample", [false, true, true, true])[s]) && push!(convs, "$(n).downsample")
		light = Bool(setting("stage_light_block", [false, false, true, true])[s])
		for k in 1:Int(setting("stage_num_blocks", [1, 1, 3, 1])[s])
			m = "$(n).blocks.$(k - 1)"
			for l in 1:Int(setting("stage_numb_of_layers", [6, 6, 6, 6])[s])
				light ? push!(convs, "$(m).layers.$(l - 1).conv1", "$(m).layers.$(l - 1).conv2") : push!(convs, "$(m).layers.$(l - 1)")
			end
			push!(convs, "$(m).aggregation.0", "$(m).aggregation.1")
		end
	end
	append!(convs, ["head.encoder.conv_block.$(k)" for k in 0:4])
	linears = String[]
	norms = String[]
	for k in 0:depth - 1
		n = "head.encoder.svtr_block.$(k)"
		push!(linears, "$(n).self_attn.qkv", "$(n).self_attn.projection", "$(n).mlp.fc1", "$(n).mlp.fc2")
		push!(norms, "$(n).layer_norm1", "$(n).layer_norm2")
	end
	push!(linears, "head.head")
	push!(norms, "head.encoder.norm")
	(convs = convs, linears = linears, norms = norms)
end

"""
The tensors of a PP-OCRv5 server recognition model in PaddlePaddle's format, `raw` from `source`, named as the port to
Transformers names them, of the configuration `config` (its `backbone_config` and `depth`): the k-th convolution of
PaddlePaddle's numbering is the k-th the network builds, with its batch normalisation (its scale `w_0`, shift `b_0`,
mean `w_1` and variance `w_2`), and so are its linear layers, whose weights PaddlePaddle keeps (inputs, outputs) and
Transformers (outputs, inputs), and its layer normalisations. Every tensor of `raw` is named, or it is an error.
"""
function ppocrv5_server_tensors(raw::AbstractDict{String, Tensor}, config::AbstractDict, source::AbstractString)
	names = ppocrv5_server_layer_names(merge(PPOCRV5_SERVER_BACKBONE, get(config, "backbone_config", Dict{String, Any}())), Int(get(config, "depth", 2)))
	tensors = Dict{String, Tensor}()
	function assign(kind, numbers, expected, parts)
		length(numbers) == length(expected) ||
			error("$(source) has $(length(numbers)) layers $(kind), and PP-OCRv5's server recognition model $(length(expected)).")
		for (number, name) in zip(numbers, expected), (suffix, part, transpose) in parts
			tensor = raw["$(kind)_$(number).$(suffix)"]
			tensors["$(name).$(part)"] = transpose ?
				Tensor(reverse(tensor.shape), vec(permutedims(reshape(tensor.values, reverse(tensor.shape)...)))) : tensor
		end
	end
	assign("conv2d", paddle_layer_numbers(raw, "conv2d"), names.convs, (("w_0", "convolution.weight", false),))
	assign("batch_norm2d", paddle_layer_numbers(raw, "batch_norm2d"), names.convs,
		(("w_0", "normalization.weight", false), ("b_0", "normalization.bias", false),
			("w_1", "normalization.running_mean", false), ("w_2", "normalization.running_var", false)))
	assign("linear", paddle_layer_numbers(raw, "linear"), names.linears, (("w_0", "weight", true), ("b_0", "bias", false)))
	assign("layer_norm", paddle_layer_numbers(raw, "layer_norm"), names.norms, (("w_0", "weight", false), ("b_0", "bias", false)))
	length(tensors) == length(raw) || error("$(source) has $(length(raw) - length(tensors)) tensors PP-OCRv5's server recognition model lacks.")
	tensors
end

"""
The names of the convolutions of a PP-OCRv6 recognition model of the size `variant` (of `PPOCR_VARIANTS`), as the port
to Transformers names them, in the order PaddleOCR's export for inference numbers them: first those it keeps as they
are, the two convolutions of each block's squeeze and excitation, with their biases (`excitation`), then the three of
the neck, `conv_block.1`, `conv_block.2` and `conv_block.0`, each with its batch normalisation (`neck`); then, in the
order the network builds them, those it folds with their batch normalisations, each a weight and a bias (`folded`):
the five of the stem, then each block's token convolution and its two convolutions of channels. A folded token
convolution of a block that keeps the size of its input is, in the port to Transformers too, one convolution with a
bias (`plain`); the others are a convolution and a batch normalisation there.
"""
function ppocrv6_layer_names(variant::AbstractString)
	spec = PPOCR_VARIANTS[variant]
	excitation, folded, plain = String[], String["model.backbone.encoder.convolution.stem$(s)" for s in ("1", "2a", "2b", "3", "4")], Set{String}()
	for b in spec.blocks
		stage, k = split(b.name, '.')
		n = "model.backbone.encoder.blocks.$(parse(Int, stage[end:end]) - 2).blocks.$(k)"
		b.se && push!(excitation, "$(n).token_squeeze_excitation.convolutions.0", "$(n).token_squeeze_excitation.convolutions.2")
		push!(folded, "$(n).token_conv", "$(n).channel_conv1", "$(n).channel_conv2")
		b.in == b.out && b.stride == (1, 1) && push!(plain, "$(n).token_conv")
	end
	(excitation = excitation, neck = ["head.encoder.conv_block.$(k)" for k in (1, 2, 0)], folded = folded, plain = plain)
end

"""
The tensors of a PP-OCRv6 recognition model of the size `variant` in PaddlePaddle's format for inference, `raw` from
`source`, named as the port to Transformers names them ([`ppocrv6_layer_names`](@ref)): the k-th convolution of
PaddlePaddle's numbering is the k-th of those names, and its batch normalisations, linear layers (whose weights
PaddlePaddle keeps as inputs by outputs, and Transformers as outputs by inputs) and layer normalisations are those of
the neck, of each of its Transformer blocks and of its head, in their order. A convolution the export folded with its
batch normalisation is given one that changes nothing, a mean of 0, a variance of 1 and a weight of `sqrt(1 + eps)`
(eps 1e-5, as Seshat reads it), so that its scale is exactly 1 and its shift the folded bias. Every tensor of `raw` is
named, or it is an error.
"""
function ppocrv6_paddle_tensors(raw::AbstractDict{String, Tensor}, variant::AbstractString, source::AbstractString)
	names = ppocrv6_layer_names(variant)
	depth = PPOCR_VARIANTS[variant].neck.depth
	tensors = Dict{String, Tensor}()
	used = Set{String}()
	take(key) = (push!(used, key); raw[key])
	numbers(kind, expected) = (found = paddle_layer_numbers(raw, kind); length(found) == expected ? found :
		error("$(source) has $(length(found)) layers $(kind), and PP-OCRv6's $(variant) recognition model $(expected)."))
	convs = numbers("conv2d", length(names.excitation) + length(names.neck) + length(names.folded))
	for (number, name) in zip(convs, [names.excitation; names.neck; names.folded])
		weight = take("conv2d_$(number).w_0")
		if name in names.excitation
			tensors["$(name).weight"], tensors["$(name).bias"] = weight, take("conv2d_$(number).b_0")
		elseif name in names.neck
			tensors["$(name).convolution.weight"] = weight
		elseif name in names.plain
			tensors["$(name).weight"], tensors["$(name).bias"] = weight, take("conv2d_$(number).b_0")
		else
			bias = take("conv2d_$(number).b_0")
			c = length(bias.values)
			tensors["$(name).convolution.weight"] = weight
			for (part, values) in (("running_mean", zeros(Float32, c)), ("running_var", ones(Float32, c)),
					("weight", fill(sqrt(1.0f0 + 1.0f-5), c)), ("bias", bias.values))
				tensors["$(name).normalization.$(part)"] = Tensor([c], values)
			end
		end
	end
	for (number, name) in zip(numbers("batch_norm2d", length(names.neck)), names.neck), (suffix, part) in
			(("w_0", "weight"), ("b_0", "bias"), ("w_1", "running_mean"), ("w_2", "running_var"))
		tensors["$(name).normalization.$(part)"] = take("batch_norm2d_$(number).$(suffix)")
	end
	linears, norms = String[], String[]
	for k in 0:depth - 1
		n = "head.encoder.svtr_block.$(k)"
		push!(linears, "$(n).self_attn.qkv", "$(n).self_attn.projection", "$(n).mlp.fc1", "$(n).mlp.fc2")
		push!(norms, "$(n).layer_norm1", "$(n).layer_norm2")
	end
	push!(linears, "head.head")
	push!(norms, "head.encoder.norm")
	for (number, name) in zip(numbers("linear", length(linears)), linears)
		weight = take("linear_$(number).w_0")
		tensors["$(name).weight"] = Tensor(reverse(weight.shape), vec(permutedims(reshape(weight.values, reverse(weight.shape)...))))
		tensors["$(name).bias"] = take("linear_$(number).b_0")
	end
	for (number, name) in zip(numbers("layer_norm", length(norms)), norms)
		tensors["$(name).weight"], tensors["$(name).bias"] = take("layer_norm_$(number).w_0"), take("layer_norm_$(number).b_0")
	end
	length(used) == length(raw) || error("$(source) has $(length(raw) - length(used)) tensors PP-OCRv6's $(variant) recognition model lacks.")
	tensors
end

"""
A scalar of a block list of YAML as PyYAML writes it, `value` (after the `- `): quoted in single quotes (a quote
written twice), in double quotes (with its escapes), or plain, only spaces and tabs around it trimmed (not other white
space, as the ideographic space, a character of PaddleOCR's lists).
"""
function yaml_scalar(value::AbstractString)
	if startswith(value, "'")
		inner = rstrip(value, [' ', '\t'])
		endswith(inner, "'") && length(inner) >= 2 || error("An unclosed quoted value in YAML: $(value)")
		return replace(inner[nextind(inner, 1):prevind(inner, lastindex(inner))], "''" => "'")
	elseif startswith(value, "\"")
		inner = rstrip(value, [' ', '\t'])
		return unescape_string(inner[nextind(inner, 1):prevind(inner, lastindex(inner))])
	end
	strip(value, [' ', '\t'])
end

"""
The characters of the model in PaddlePaddle's format in `folder`, as PaddleOCR's `CTCLabelDecode` reads them: the
blank, written as `""`, then the `character_dict` of its `inference.yml`, then the space.
"""
function paddle_inference_labels(folder::AbstractString)
	lines = readlines(joinpath(folder, "inference.yml"))
	start = findfirst(l -> occursin(r"^\s*character_dict:\s*$", l), lines)
	start === nothing && error("The inference.yml of $(folder) lists no characters (character_dict).")
	indent = length(lines[start]) - length(lstrip(lines[start], ' '))
	characters = String[]
	for line in lines[start + 1:end]
		m = match(r"^(?<indent> *)- (?<value>.*)$", line)
		(m === nothing || length(m[:indent]) < indent) && break
		push!(characters, yaml_scalar(m[:value]))
	end
	vcat([""], characters, [" "])
end

"""
	paddle_inference_tensors(folder) -> (tensors, config, labels, sha256)

The PP-OCRv5 server recognition model or the PP-OCRv6 medium recognition model in PaddlePaddle's format in `folder`,
as PaddleOCR exports it: its tensors, named as the port to Transformers names them; its configuration, that of
PP-OCRv5_server_rec, its outputs those of its head, or `nothing` for PP-OCRv6 ([`ppocrv6_paddle_tensors`](@ref)); its
characters, the blank first; and the checksum of `inference.pdiparams`. Its `inference.yml` must name it
PP-OCRv5_server_rec or PP-OCRv6_medium_rec, as PaddleOCR names the models it fine-tunes from them.
"""
function paddle_inference_tensors(folder::AbstractString)
	name = ppocrv5_name(folder, "")
	name in ("PP-OCRv5_server_rec", "PP-OCRv6_medium_rec") ||
		error("$(folder) holds $(isempty(name) ? "a model with no name" : name) in PaddlePaddle's format; Seshat reads PP-OCRv5_server_rec and PP-OCRv6_medium_rec, and the models fine-tuned from them, in that format.")
	raw = paddle_inference_raw(folder)
	pdiparams = joinpath(folder, "inference.pdiparams")
	name == "PP-OCRv6_medium_rec" && return (tensors = ppocrv6_paddle_tensors(raw, "medium", folder), config = nothing,
		labels = paddle_inference_labels(folder), sha256 = bytes2hex(open(SHA.sha256, pdiparams)))
	config = Dict{String, Any}("model_type" => "pp_ocrv5_server_rec", "backbone_config" => Dict{String, Any}(), "depth" => 2)
	tensors = ppocrv5_server_tensors(raw, config, folder)
	config["head_out_channels"] = tensors["head.head.weight"].shape[1]
	(tensors = tensors, config = config, labels = paddle_inference_labels(folder), sha256 = bytes2hex(open(SHA.sha256, pdiparams)))
end
