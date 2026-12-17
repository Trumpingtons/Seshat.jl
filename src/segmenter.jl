# Ported from Kraken 7.2 (kraken/lib/vgsl/spred.py), Copyright Benjamin Kiessling, Apache License 2.0: see NOTICE.md.
# A segmentation model in Kraken's format, such as BLLA, and its network computed as Kraken 7.2 computes it
# (kraken/lib/vgsl/spred.py): the page scaled to the model's height, the network's output upsampled to that size and
# turned into probabilities, one map for each kind of object the model finds.

"""
	BaselineSegmenter

A segmentation model in Kraken's format, read from either of the formats Kraken saves (Core ML or safetensors): its layers, the height its pages are scaled to, its number of channels (3 for colour,
1 for grey), the map of its output that holds each kind of object (`class_mapping["aux"]` the starts and ends of the
lines, `["baselines"]` each kind of baseline, `["regions"]` each kind of region), whether its lines are toplines
(`nothing` for centre lines), the kinds of region that bound the outlines of the lines, its VGSL specification and
Kraken's metadata; and, for a model read from safetensors, the prefix of its tensors and the input and recurrent biases
of its LSTMs, which [`save_model`](@ref) writes again.
"""
struct BaselineSegmenter <: AbstractSegmenter
	layers::Vector{Any}
	height::Int
	channels::Int
	class_mapping::Dict{String, Dict{String, Int}}
	topline::Union{Bool, Nothing}
	bounding_regions::Vector{String}
	vgsl::String
	metadata::Dict{String, Any}
	prefix::String
	biases::Dict{String, NTuple{2, Vector{Float32}}}
end

BaselineSegmenter(layers, height, channels, class_mapping, topline, bounding_regions, vgsl, metadata) =
	BaselineSegmenter(layers, height, channels, class_mapping, topline, bounding_regions, vgsl, metadata, "",
		Dict{String, NTuple{2, Vector{Float32}}}())

function Base.show(io::IO, model::BaselineSegmenter)
	kinds = sum(length(model.class_mapping[k]) for k in ("baselines", "regions") if haskey(model.class_mapping, k); init = 0)
	print(io, "BaselineSegmenter(height ", model.height, ", ", kinds, " kinds of object, ", length(model.layers), " layers)")
end

"""
	load_segmenter(path; device = :auto) -> Union{BaselineSegmenter, RTMDetSegmenter, PaddleDetSegmenter, DocLayoutSegmenter}

The segmentation model in Kraken's format saved at `path`, in either of the formats Kraken saves: a Core ML file (.mlmodel), such
as blla.mlmodel, the file of BLLA, or a safetensors file (.safetensors), whose segmentation model, the only one of the
file, is built from its VGSL specification. Its layers are read as `load_model` reads them, and its class mapping from
Kraken's metadata. An ONNX file (.onnx) that Seshat wrote of a segmentation model in Kraken's format ([`save_onnx`](@ref)) is read
as the model it was written from, and another as an RTMDet network, with [`load_rtmdet`](@ref) and its defaults. A
folder of PaddlePaddle's safetensors repository, or its `model.safetensors`, is read as PP-DocLayoutV4 with
[`load_doclayout`](@ref), or as PP-OCRv6's detection model with [`load_paddledet`](@ref), with their defaults. `device` is the device the model is held and run on: `:auto` or `:cpu`, the CPU, or another of
[`Seshat.devices`](@ref), for a model that runs there.
"""
function load_segmenter(path::AbstractString; device = :auto)
	device = seshat_device(device)
	on_device(read_segmenter_file(path), device)
end

# the segmentation model saved at path, on the CPU
function read_segmenter_file(path::AbstractString)
	# a model in Kraken's format Seshat wrote as ONNX, or else an RTMDet network
	endswith(lowercase(path), ".onnx") && return kraken_onnx_task(path) == "segmentation" ? load_kraken_onnx(path) : load_rtmdet(path)
	# a folder of PaddlePaddle's PP-DocLayoutV4, or its model.safetensors
	isdir(path) && is_doclayout_folder(path) && return load_doclayout(path)
	basename(path) == "model.safetensors" && is_doclayout_folder(dirname(abspath(path))) && return load_doclayout(dirname(abspath(path)))
	# a folder of PaddlePaddle's PP-OCRv6 detection model, or its model.safetensors
	isdir(path) && return load_paddledet(path)
	basename(path) == "model.safetensors" && is_paddledet_folder(dirname(abspath(path))) && return load_paddledet(dirname(abspath(path)))
	bytes = read(path)
	prefix, biases = "", Dict{String, NTuple{2, Vector{Float32}}}()
	if is_safetensors(bytes)
		header, tensors = read_safetensors(bytes, path)
		prefix, kraken = kraken_model(header, path, "segmentation")
		vgsl = String(kraken["vgsl"])
		metadata = Dict{String, Any}(String(k) => v for (k, v) in kraken)
		layers, biases = safetensors_layers(vgsl_blocks(vgsl, path), tensors, prefix, path)
	else
		user, metadata, network, _ = read_kraken_file(path)
		get(metadata, "model_type", nothing) in ("segmentation", ["segmentation"]) || error("$(path) is not a segmentation model.")
		vgsl = user["vgsl"]
		layers = nothing
	end
	layers === nothing && (layers = read_layers(network, path))
	baseline_segmenter(layers, vgsl, metadata, String(prefix), biases, path)
end

"""
The segmentation model in Kraken's format of the network `layers` of the VGSL specification `vgsl`, with Kraken's
metadata `metadata`, from which its class mapping, toplines and bounding regions, the prefix of its tensors `prefix`
and the input and recurrent biases of its LSTMs `biases`, read from `path`.
"""
function baseline_segmenter(layers::AbstractVector, vgsl::AbstractString, metadata::AbstractDict, prefix::String,
		biases::Dict{String, NTuple{2, Vector{Float32}}}, path::AbstractString)
	height, width, channels = input_shape(vgsl, path)
	height > 1 && width == 0 || error("$(path) does not scale its pages to a fixed height, which Seshat requires.")
	channels in (1, 3) || error("$(path) takes $(channels) channels; Seshat reads models of 1 or 3.")
	mapping = Dict{String, Dict{String, Int}}(String(kind) => Dict{String, Int}(String(name) => Int(index) for (name, index) in names)
		for (kind, names) in json_value(metadata["class_mapping"]))
	bounding = get(metadata, "bounding_regions", nothing)
	BaselineSegmenter(layers, height, channels, mapping, get(metadata, "topline", false),
		bounding === nothing ? String[] : String.(json_value(bounding)), vgsl, metadata, prefix, biases)
end

"""
	binarised(model) -> Bool

Whether the segmentation model `model` takes binarised pages: its `one_channel_mode` is `"1"`.
"""
binarised(model::BaselineSegmenter) = get(model.metadata, "one_channel_mode", nothing) == "1"

"""
	segmentation_input(model, image) -> (; input, scaled)

The page `image` (bytes, bands × width × height) as Kraken's input transforms prepare it for `model`: binarised first
by [`nlbin`](@ref) when the model takes binarised pages (its `one_channel_mode` is `"1"`, as it is for the models of
Sofer Mahir), as their users binarise a page with Kraken before Kraken segments it; then in the model's colour mode,
resized by Pillow's Lanczos filter to the model's height and the width in proportion, then as the network takes it,
(width, height, channels, 1), from 0 to 1 with ink high (the largest value of the page less each value). `scaled` is
the resized page in grey (width, height), on which the outlines of the lines are computed.
"""
function segmentation_input(model::BaselineSegmenter, image::Array{UInt8, 3})
	binarised(model) && (image = nlbin(image))
	bands, w, h = size(image)
	page = model.channels == 3 ? (bands == 3 ? image : repeat(image, 3, 1, 1)) : reshape(grey(image), 1, w, h)
	height = model.height
	# Kraken's _fixed_resize: int(w * oh / h), in double precision
	width = unsafe_trunc(Int, w * height / h)
	resized = Array{UInt8, 3}(undef, size(page, 1), width, height)
	Threads.@threads for b in 1:size(page, 1)
		resized[b, :, :] = resize(page[b, :, :], width, height)
	end
	x = Float32.(resized) .* Float32(1 / 255)
	x = maximum(x) .- x
	(input = reshape(permutedims(x, (2, 3, 1)), width, height, size(page, 1), 1), scaled = grey(resized))
end

"""
	network_output(model, input; torch_threads=1) -> Array{Float32, 3}

The output of the network of `model` on `input` (the `input` of what `segmentation_input` makes, or all of it): one map of logits (width, height)
for each class, at the network's own resolution, as PyTorch computes it with `torch_threads` threads.
"""
function network_output(model::BaselineSegmenter, input::Array{Float32, 4}; torch_threads::Int = 1)
	x = input
	for layer in model.layers
		x = layer isa GroupNorm ? layer(x; torch_threads) : layer(x)
	end
	x[:, :, :, 1]
end

network_output(model::BaselineSegmenter, prepared::NamedTuple; torch_threads::Int = 1) =
	network_output(model, prepared.input; torch_threads)

"""
PyTorch's nearest index (`F.interpolate`, mode "nearest") of output `index` (from 0) when `insize` values are
upsampled to `outsize`, computed in single precision as PyTorch computes it.
"""
function nearest(index::Int, insize::Int, outsize::Int)
	outsize == insize && return index
	outsize == 2insize && return index >> 1
	scale = Float32(insize) / Float32(outsize)
	min(unsafe_trunc(Int, floor(Float32(index) * scale)), insize - 1)
end

"""
	heatmaps(output, width, height) -> Array{Float32, 3}

The probability maps of the classes (width, height, class), the network's `output` upsampled to `width` and `height`
by PyTorch's nearest interpolation, then put through a sigmoid, as Kraken computes its heatmaps.
"""
function heatmaps(output::Array{Float32, 3}, width::Int, height::Int)
	w, h, classes = size(output)
	columns = [nearest(i, w, width) + 1 for i in 0:width - 1]
	rows = [nearest(j, h, height) + 1 for j in 0:height - 1]
	maps = Array{Float32, 3}(undef, width, height, classes)
	Threads.@threads for k in 1:classes
		@inbounds for j in 1:height, i in 1:width
			maps[i, j, k] = NNlib.sigmoid(output[columns[i], rows[j], k])
		end
	end
	maps
end
