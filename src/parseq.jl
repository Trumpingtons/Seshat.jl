# Ported from PARSeq (github.com/baudm/parseq at 1902db0: strhub/models/parseq/model.py and modules.py), Copyright 2022
# Darwin Bautista, Apache License 2.0, whose encoder is timm's VisionTransformer, Copyright 2019 Ross Wightman, Apache
# License 2.0; and from NDLOCR-Lite (github.com/ndl-lab/ndlocr-lite at 339d8e4: src/parseq.py and src/ocr.py), the
# National Diet Library, CC BY 4.0, and from NDLkotenOCR-Lite (github.com/ndl-lab/ndlkotenocr-lite at 0f80dce:
# src/parseq.py and src/ocr.py), the National Diet Library, CC BY 4.0, changed in being written in Julia: see NOTICE.md.
#
# PARSeq reads a line as a whole, not step by step along it as a CTC model does: a Vision Transformer encodes the line
# image, scaled to a fixed size, and a decoder of one layer writes its characters one after the other, each from the
# image and the characters before it, then reads them all again once or more, each from the others before and after it
# (refinement). NDLOCR-Lite, the National Diet Library's OCR of Japanese, has three PARSeq models, of 30, 50 and 100
# characters at most, saved as ONNX files with the decoding written out step by step, whose weights Seshat reads
# (onnx.jl) to compute the network itself, as the files do; NDLkotenOCR-Lite, its OCR of classical Japanese, has one,
# of 100 characters, which reads each line cut as its box.

"""
The attention of a PARSeq layer: the projections of the queries, keys and values (each (outputs, inputs), as PyTorch's
`Linear` holds them, with its bias), the projection of the heads' outputs, and the number of `heads`.
"""
struct PARSeqAttention{T, M <: AbstractMatrix{T}, V <: AbstractVector{T}}
	q_weight::M
	q_bias::V
	k_weight::M
	k_bias::V
	v_weight::M
	v_bias::V
	out_weight::M
	out_bias::V
	heads::Int
	PARSeqAttention{T, M, V}(fields...) where {T, M <: AbstractMatrix{T}, V <: AbstractVector{T}} = new{T, M, V}(fields...)
end

"""
	PARSeqAttention(q_weight, q_bias, k_weight, k_bias, v_weight, v_bias, out_weight, out_bias, heads)

The attention of the weights and biases given, held as they are when the weights are of one type and the biases of
another of the same element type, else in `Matrix{Float32}`s and `Vector{Float32}`s.
"""
PARSeqAttention(q::M, qb::V, k::M, kb::V, v::M, vb::V, o::M, ob::V, heads::Integer) where {T, M <: DenseMatrix{T}, V <: DenseVector{T}} =
	PARSeqAttention{T, M, V}(q, qb, k, kb, v, vb, o, ob, heads)
PARSeqAttention(q::AbstractMatrix, qb::AbstractVector, k::AbstractMatrix, kb::AbstractVector, v::AbstractMatrix, vb::AbstractVector,
		o::AbstractMatrix, ob::AbstractVector, heads::Integer) =
	PARSeqAttention(Matrix{Float32}(q), Vector{Float32}(qb), Matrix{Float32}(k), Vector{Float32}(kb), Matrix{Float32}(v),
		Vector{Float32}(vb), Matrix{Float32}(o), Vector{Float32}(ob), heads)

"""The attention of a PARSeq layer of `Float32` weights in the CPU's memory, as the models read with it hold theirs."""
const PARSeqAttention32 = PARSeqAttention{Float32, Matrix{Float32}, Vector{Float32}}

"""
A block of PARSeq's encoder, as timm's: attention after a layer normalisation, then an MLP of GELU after another, each
added to its input. Its layer normalisations are of type `L`, its attention of type `A` and its MLP's arrays of types
`M` and `V` (`LayerNorm32`, `PARSeqAttention32`, `Matrix{Float32}` and `Vector{Float32}` as it is read).
"""
struct PARSeqBlock{L <: LayerNorm, A <: PARSeqAttention, M <: AbstractMatrix, V <: AbstractVector}
	norm1::L
	attention::A
	norm2::L
	fc1_weight::M
	fc1_bias::V
	fc2_weight::M
	fc2_bias::V
	PARSeqBlock{L, A, M, V}(fields...) where {L, A, M, V} = new{L, A, M, V}(fields...)
end

function PARSeqBlock(norm1::LayerNorm, attention::PARSeqAttention, norm2::LayerNorm, fc1_weight::AbstractMatrix, fc1_bias::AbstractVector,
		fc2_weight::AbstractMatrix, fc2_bias::AbstractVector)
	w1, b1, w2, b2 = layer_storage(fc1_weight), layer_storage(fc1_bias), layer_storage(fc2_weight), layer_storage(fc2_bias)
	PARSeqBlock{typeof(norm1), typeof(attention), typeof(w1), typeof(b1)}(norm1, attention, norm2, w1, b1, w2, b2)
end

"""
A PARSeq network, read from an ONNX file: its input (`height`, `width`) and the most characters it writes (`length`);
the encoder, a Vision Transformer (the patches, `patch_size` (width, height) each, embedded by `patch_weight` and
`patch_bias`, their `position`, the `blocks` and the last `norm`); the decoder (the position `queries`, one for each
character and one for the end of the line, the `embedding` of the tokens, the layer of attention to the characters
(`self_attention`) and to the image (`cross_attention`), the MLP and the normalisations around them, and the `head`,
one output for the end of the line, then one for each character); `cloze`, what its refinement adds to the score of
the character after each place (`-Inf32`, PARSeq's, hides it; the 100 characters' model of NDLOCR-Lite adds 1), the number of its `refinements`; and the tensors of its file
it was read from (`tensors`), each with its name as `onnx_weights` gives it, its shape in the file's order, its type
and its count of numbers. The encoder's arrays are of types `EM` and `EV`, its blocks of type `B` and its last
normalisation of type `EL`; the decoder's arrays of types `M` and `V`, its normalisations of type `L` and its
attentions of type `A`, so that the encoder and the decoder may be held on two devices.
"""
struct PARSeqNetwork{EM <: AbstractMatrix, EV <: AbstractVector, B <: PARSeqBlock, EL <: LayerNorm, M <: AbstractMatrix,
		V <: AbstractVector, L <: LayerNorm, A <: PARSeqAttention}
	height::Int
	width::Int
	length::Int
	patch_size::NTuple{2, Int}
	patch_weight::EM
	patch_bias::EV
	position::EM
	blocks::Vector{B}
	norm::EL
	queries::M
	embedding::M
	norm_q::L
	norm_c::L
	self_attention::A
	norm1::L
	cross_attention::A
	norm2::L
	linear1_weight::M
	linear1_bias::V
	linear2_weight::M
	linear2_bias::V
	decoder_norm::L
	head_weight::M
	head_bias::V
	cloze::Float32
	refinements::Int
	tensors::Vector{NamedTuple{(:name, :shape, :dtype, :count), Tuple{String, Vector{Int}, String, Int}}}
	PARSeqNetwork{EM, EV, B, EL, M, V, L, A}(fields...) where {EM, EV, B, EL, M, V, L, A} = new{EM, EV, B, EL, M, V, L, A}(fields...)
end

function PARSeqNetwork(height, width, length, patch_size, patch_weight::AbstractMatrix, patch_bias::AbstractVector, position::AbstractMatrix,
		blocks::AbstractVector{<:PARSeqBlock}, norm::LayerNorm, queries::AbstractMatrix, embedding::AbstractMatrix, norm_q::LayerNorm,
		norm_c::LayerNorm, self_attention::PARSeqAttention, norm1::LayerNorm, cross_attention::PARSeqAttention, norm2::LayerNorm,
		linear1_weight::AbstractMatrix, linear1_bias::AbstractVector, linear2_weight::AbstractMatrix, linear2_bias::AbstractVector,
		decoder_norm::LayerNorm, head_weight::AbstractMatrix, head_bias::AbstractVector, cloze, refinements, tensors)
	pw, pb, pos = layer_storage(patch_weight), layer_storage(patch_bias), layer_storage(position)
	q, e, w1, b1, w2, b2, hw, hb = layer_storage.((queries, embedding, linear1_weight, linear1_bias, linear2_weight, linear2_bias,
		head_weight, head_bias))
	blocks = identity.(blocks)
	PARSeqNetwork{typeof(pw), typeof(pb), eltype(blocks), typeof(norm), typeof(q), typeof(b1), typeof(norm_q), typeof(self_attention)}(
		height, width, length, patch_size, pw, pb, pos, blocks, norm, q, e, norm_q, norm_c, self_attention, norm1, cross_attention, norm2,
		w1, b1, w2, b2, decoder_norm, hw, hb, cloze, refinements, tensors)
end

"""
	PARSeqRecogniser

A recognition model of PARSeq networks that read a line together, as NDLOCR-Lite or NDLkotenOCR-Lite reads it (`reading`,
`:ndlocr_lite` or `:ndlkotenocr_lite`): its `networks`, from the fewest characters to the most, the text of each of
their outputs after the end of the line (`characters`), and its `metadata`, whose entry `seshat` says where it comes
from, as for a model `fine_tune` saved. Made by [`load_parseq`](@ref), `load_model(:ndlocr_lite)` or
`load_model(:ndlkotenocr_lite)`; run by `recognise`.

A line is read as it is cut along its baseline: a line written from top to bottom, as Japanese often is, turned so
that its top is on the left, as NDLOCR-Lite turns it. It is first read by the network of the fewest characters whose
number, less 5, is at least the line's length over its height (a character of Japanese being about as wide as it is
high), and read again by the next network while it reads that number of characters or more; a line that the last
network reads as 2 characters short of its most is read again in two halves, one after the other, as NDLOCR-Lite does.
PARSeq does not say where on the line it read a character: its characters are spread evenly along the line, as they
are set in print. Its `network_input` is the line image as numbers (bands, width, height), its `network_output` the
probability of each label (rows, the end of the line first) for each character read (columns).

As NDLkotenOCR-Lite reads it, a line is cut as the box around its outline, turned a quarter to the left when it is
taller than wide, so that its top is on the left, and read by the first network, scaled to its input by Pillow's
bicubic filter, in blue, green and red; the characters are those it reads, spaces and all.

Its networks may be held on a device, whole or by component: the `encoder`, the Vision Transformer, and the `decoder`.
"""
struct PARSeqRecogniser{N <: PARSeqNetwork} <: AbstractRecogniser
	networks::Vector{N}
	characters::Vector{String}
	metadata::Dict{String, Any}
	reading::Symbol
	PARSeqRecogniser{N}(fields...) where {N} = new{N}(fields...)
end

PARSeqRecogniser(networks::AbstractVector{<:PARSeqNetwork}, characters, metadata, reading::Symbol = :ndlocr_lite) =
	PARSeqRecogniser{eltype(networks)}(networks, characters, metadata, reading)

function Base.show(io::IO, model::PARSeqRecogniser)
	lengths = join([n.length for n in model.networks], ", ")
	print(io, "PARSeqRecogniser(", length(model.networks), length(model.networks) == 1 ? " network" : " networks",
		" of ", lengths, " characters at most, ", length(model.characters), " characters)")
end

"""
The PARSeq network of the ONNX file at `path`, saved as PARSeq's `to_onnx` saves it, its decoding written out step by
step and its refinements after: its weights by the names of PARSeq's modules, its input's size from the file's input,
its encoder's heads one for every 64 of its width and its decoder's one for every 32, as PARSeq's sizes have them; its
refinement's mask from the constant the file builds it from, and the number of its refinements from the number of
times the file computes the head, less one for each character and the end of the line.
"""
function parseq_network(path::AbstractString)
	graph = read_onnx(path)
	t = graph.tensors
	read = NamedTuple{(:name, :shape, :dtype, :count), Tuple{String, Vector{Int}, String, Int}}[]
	function tensor(name, dims...)
		haskey(t, name) || error("$(path) has no tensor $(name): it is not a PARSeq model as Seshat reads it.")
		x = t[name]
		isempty(dims) || length(x) == prod(dims) || error("The tensor $(name) of $(path) has $(length(x)) numbers, not $(prod(dims)).")
		any(r -> r.name == name, read) || push!(read, (name = name, shape = reverse(collect(size(x))), dtype = "F32", count = length(x)))
		x
	end
	matrix(name, dims...) = Matrix{Float32}(reshape(tensor(name), dims...))
	vector(name) = vec(tensor(name))
	embedding = tensor("text_embed.embedding.weight")
	ndims(embedding) == 2 || error("The token embedding of $(path) is not a matrix.")
	width = size(embedding, 1)
	norm(name, eps) = LayerNorm(vector("$(name).weight"), vector("$(name).bias"), eps)
	# timm's VisionTransformer
	patch = tensor("encoder.patch_embed.proj.weight")
	patch_size = (size(patch, 1), size(patch, 2))
	patch_weight = permutedims(reshape(patch, :, width))
	position = matrix("encoder.pos_embed", width, :)
	blocks = PARSeqBlock[]
	i = 0
	while haskey(t, "encoder.blocks.$(i).norm1.weight")
		b = "encoder.blocks.$(i)"
		qkv, qkv_bias = matrix("$(b).attn.qkv.MatMul", 3width, width), vector("$(b).attn.qkv.bias")
		part(k) = (k - 1) * width + 1:k * width
		attention = PARSeqAttention(qkv[part(1), :], qkv_bias[part(1)], qkv[part(2), :], qkv_bias[part(2)], qkv[part(3), :],
			qkv_bias[part(3)], matrix("$(b).attn.proj.MatMul", width, width), vector("$(b).attn.proj.bias"), width ÷ 64)
		hidden = length(vector("$(b).mlp.fc1.bias"))
		push!(blocks, PARSeqBlock(norm("$(b).norm1", 1.0f-6), attention, norm("$(b).norm2", 1.0f-6), matrix("$(b).mlp.fc1.MatMul", hidden, width),
			vector("$(b).mlp.fc1.bias"), matrix("$(b).mlp.fc2.MatMul", width, hidden), vector("$(b).mlp.fc2.bias")))
		i += 1
	end
	isempty(blocks) && error("$(path) has no blocks of a Vision Transformer: it is not a PARSeq model as Seshat reads it.")
	# the decoder, its one layer computing the stream of the queries alone, as PARSeq's last layer does
	layer = "decoder.layers.0"
	function attention(name)
		kv, kv_bias = matrix("$(layer).$(name).MatMul_1", 2width, width), vector("$(layer).$(name).Add_1")
		PARSeqAttention(matrix("$(layer).$(name).MatMul", width, width), vector("$(layer).$(name).Add"), kv[1:width, :], kv_bias[1:width],
			kv[width + 1:end, :], kv_bias[width + 1:end], permutedims(matrix("$(layer).$(name).out_proj.weight", width, width)),
			vector("$(layer).$(name).out_proj.bias"), width ÷ 32)
	end
	queries = matrix("Expand", width, :)
	steps = size(queries, 2)
	hidden = length(vector("$(layer).linear1.bias"))
	head_bias = vector("head.bias")
	labels = length(head_bias)
	size(embedding, 2) == labels + 2 || error("$(path) has $(size(embedding, 2)) tokens for $(labels) outputs, not 2 more.")
	# the refinement's mask: the upper triangle of a constant, -Inf as PARSeq's mask of booleans becomes, or 1 as
	# NDLOCR-Lite's mask of numbers is
	trilu = findfirst(n -> n.op == "Trilu", graph.nodes)
	trilu === nothing && error("$(path) has no mask of the characters' order: it is not a PARSeq model as Seshat reads it.")
	source = findfirst(n -> n.op == "Constant" && n.value !== nothing && graph.nodes[trilu].inputs[1] in n.outputs, graph.nodes)
	source === nothing && error("The mask of the characters' order of $(path) is not a constant.")
	mask = graph.nodes[source].value
	cloze = mask[min(2, size(mask, 1)), 1]
	heads = count(n -> n.op == "MatMul" && occursin(r"^/head(_\d+)?/MatMul$", n.name), graph.nodes)
	heads >= steps || error("$(path) computes its head $(heads) times, fewer than its $(steps) places: it does not decode step by step.")
	input = findfirst(i -> length(last(i)) == 4, graph.inputs)
	input === nothing && error("$(path) has no input of an image.")
	_, bands, height, image_width = last(graph.inputs[input])
	bands == 3 && height % patch_size[2] == 0 && image_width % patch_size[1] == 0 &&
		(height ÷ patch_size[2]) * (image_width ÷ patch_size[1]) == size(position, 2) ||
		error("The input of $(path), $(last(graph.inputs[input])), does not fit its $(size(position, 2)) patches of $(patch_size).")
	PARSeqNetwork(height, image_width, steps - 1, patch_size, patch_weight, vector("encoder.patch_embed.proj.bias"), position, blocks,
		norm("encoder.norm", 1.0f-6), queries, Matrix{Float32}(embedding), norm("$(layer).norm_q", 1.0f-5), norm("$(layer).norm_c", 1.0f-5),
		attention("self_attn"), norm("$(layer).norm1", 1.0f-5), attention("cross_attn"), norm("$(layer).norm2", 1.0f-5),
		matrix("$(layer).linear1.MatMul", hidden, width), vector("$(layer).linear1.bias"), matrix("$(layer).linear2.MatMul", width, hidden),
		vector("$(layer).linear2.bias"), norm("decoder.norm", 1.0f-5), matrix("head.MatMul", labels, width), head_bias, cloze, heads - steps, read)
end

"""
The characters of NDLOCR-Lite, from its file `NDLmoji.yaml` at `path`: those of `charset_train`, in their order, the
text of the outputs of its networks after the end of the line.
"""
function parseq_characters(path::AbstractString)
	for line in eachline(path)
		m = match(r"^\s*charset_train:\s*(\".*\")\s*$", line)
		m === nothing || return [string(c) for c in JSON.parse(m[1])]
	end
	error("$(path) has no charset_train.")
end

"""
	load_parseq(paths; characters) -> PARSeqRecogniser
	load_parseq(path; characters) -> PARSeqRecogniser

The PARSeq networks of the ONNX files at `paths`, saved as PARSeq's `to_onnx` saves them, which read lines together,
the network of fewest characters first ([`PARSeqRecogniser`](@ref)); `characters` the text of each of their outputs
after the end of the line, in their order, or the path of NDLOCR-Lite's `NDLmoji.yaml`, which lists them; `reading`
how a line is cut and read, as NDLOCR-Lite (`:ndlocr_lite`) or NDLkotenOCR-Lite (`:ndlkotenocr_lite`) does.
`load_model(:ndlocr_lite)` loads NDLOCR-Lite's three, `load_model(:ndlkotenocr_lite)` NDLkotenOCR-Lite's one.
"""
function load_parseq(paths::AbstractVector{<:AbstractString}; characters::Union{AbstractString, AbstractVector{<:AbstractString}},
		metadata::AbstractDict = Dict{String, Any}(), reading::Symbol = :ndlocr_lite)
	reading in (:ndlocr_lite, :ndlkotenocr_lite) || throw(ArgumentError("reading is :ndlocr_lite or :ndlkotenocr_lite, not $(repr(reading))."))
	isempty(paths) && throw(ArgumentError("load_parseq needs the path of at least one ONNX file."))
	texts = characters isa AbstractString ? parseq_characters(characters) : String.(characters)
	networks = sort!([parseq_network(path) for path in paths]; by = n -> n.length)
	for n in networks
		length(n.head_bias) == length(texts) + 1 ||
			throw(ArgumentError("A network has $(length(n.head_bias) - 1) outputs of characters, and $(length(texts)) characters are given."))
	end
	PARSeqRecogniser(networks, texts, Dict{String, Any}(metadata), reading)
end

load_parseq(path::AbstractString; kwargs...) = load_parseq([path]; kwargs...)

# NDLOCR-Lite's networks, by their published names, of 30, 50 and 100 characters at most, and its characters
const NDLOCR_LITE = (:ndlocr_lite_30, :ndlocr_lite_50, :ndlocr_lite_100)

"""The ONNX files of the PARSeq networks in `folder`, and its list of characters, NDLOCR-Lite's `NDLmoji.yaml`."""
function parseq_files(folder::AbstractString)
	onnx = sort!([joinpath(folder, f) for f in readdir(folder) if endswith(lowercase(f), ".onnx")])
	characters = joinpath(folder, "NDLmoji.yaml")
	isempty(onnx) && throw(ArgumentError("$(folder) holds no ONNX file of a PARSeq network."))
	isfile(characters) || throw(ArgumentError("$(folder) has no NDLmoji.yaml, the list of the characters of its networks."))
	onnx, characters
end

"""
The PARSeq networks of the ONNX files in `folder`, with their characters in its `NDLmoji.yaml`, as NDLOCR-Lite keeps
them and `model_path(:ndlocr_lite)` gives them: NDLOCR-Lite's, by the names of its files, known as `ndlocr-lite-2`
(its version 2), of Japanese; or NDLkotenOCR-Lite's, as `model_path(:ndlkotenocr_lite)` gives it, known as
`ndlkotenocr-lite`, of classical Japanese, and read as NDLkotenOCR-Lite reads.
"""
function load_parseq_folder(folder::AbstractString)
	onnx, characters = parseq_files(folder)
	origin(label) = Dict{String, Any}("seshat" => Dict{String, Any}("label" => label, "languages" => "Japanese", "references" => String[]))
	names = Set(basename.(onnx))
	names == Set([MODELS[:ndlkotenocr_lite_recognition].file]) &&
		return load_parseq(onnx; characters, metadata = origin("ndlkotenocr-lite"), reading = :ndlkotenocr_lite)
	load_parseq(onnx; characters, metadata = names == Set(MODELS[name].file for name in NDLOCR_LITE) ? origin("ndlocr-lite-2") : Dict{String, Any}())
end

"""
The checksum of the model in `folder`, of several files: the SHA-256 checksum of the SHA-256 checksums of its ONNX
files and its list of characters, in the order of their names, each written in hexadecimal; for a folder of
PaddlePaddle's, the checksum of its weights, `model.safetensors`, or `inference.pdiparams` in PaddlePaddle's own
format, or `inference.onnx` for a PP-OCRv5 model as an ONNX file; for a LoRA adapter, as PEFT saves one, that of its
matrices, `adapter_model.safetensors`; for NDLkotenOCR's folder `model-ver2`, that of its
network's weights, `kotenseki-trocr-honkoku-ver2/pytorch_model.bin`; for a TrOCR model whose weights PyTorch saved,
that of `pytorch_model.bin`.
"""
function folder_sha256(folder::AbstractString)
	# a folder of PaddlePaddle's, by its weights, as Seshat lists them
	weights = joinpath(folder, "model.safetensors")
	isfile(weights) && return bytes2hex(open(SHA.sha256, weights))
	# a folder in PaddlePaddle's own format, by its weights
	is_paddle_inference_folder(folder) && return bytes2hex(open(SHA.sha256, joinpath(folder, "inference.pdiparams")))
	# a PP-OCRv5 model as an ONNX file, by that file
	is_ppocrv5_onnx_folder(folder) && return bytes2hex(open(SHA.sha256, joinpath(folder, "inference.onnx")))
	# a LoRA adapter, by its matrices
	adapter = joinpath(folder, "adapter_model.safetensors")
	isfile(adapter) && return bytes2hex(open(SHA.sha256, adapter))
	# NDLkotenOCR's folder model-ver2, by the weights of its network
	is_ndlkotenocr_folder(folder) && return bytes2hex(open(SHA.sha256, joinpath(folder, "kotenseki-trocr-honkoku-ver2", "pytorch_model.bin")))
	# a TrOCR model whose weights PyTorch saved, by them
	is_trocr_folder(folder) && return bytes2hex(open(SHA.sha256, joinpath(folder, "pytorch_model.bin")))
	# a PyLaia model's folder, by its checkpoint, which Himanis and HOME-Alcar share
	is_pylaia_folder(folder) && return bytes2hex(open(SHA.sha256, joinpath(folder, "weights.ckpt")))
	# one of Achim Rabus's CRNNs, by its checkpoint
	is_crnn_folder(folder) && return bytes2hex(open(SHA.sha256, joinpath(folder, "best_model.pt")))
	onnx, characters = parseq_files(folder)
	bytes2hex(SHA.sha256(join(bytes2hex(open(SHA.sha256, file)) for file in sort!([onnx; characters]; by = basename))))
end

"""
The line image `image` (bands, width, height), of numbers from 0 to 255, as `network` takes it (width, height, 3), as
NDLOCR-Lite prepares it: scaled to the network's input as OpenCV's `resize` scales an image of bytes with bilinear
interpolation (the centres of the pixels matched, the edges repeated), each value rounded to a byte, then
x / 127.5 - 1, in red, green and blue, a grey image's band in all three.
"""
function parseq_input(network::PARSeqNetwork, image::AbstractArray{<:Real, 3})
	bands, width, height = size(image)
	W, H = network.width, network.height
	out = Array{Float32}(undef, W, H, 3)
	sx, sy = width / W, height / H
	# the two pixels around a place along an axis of `n` pixels, from 1, and the weight of the second
	function around(i, scale, n)
		f = (i + 0.5) * scale - 0.5
		a = floor(Int, f)
		w = f - a
		a < 0 && return (1, 1, 0.0)
		a >= n - 1 && return (n, n, 0.0)
		(a + 1, a + 2, w)
	end
	for y in 0:H - 1
		y0, y1, wy = around(y, sy, height)
		for x in 0:W - 1
			x0, x1, wx = around(x, sx, width)
			for c in 1:3
				b = min(c, bands)
				v = (1 - wy) * ((1 - wx) * image[b, x0, y0] + wx * image[b, x1, y0]) + wy * ((1 - wx) * image[b, x0, y1] + wx * image[b, x1, y1])
				out[x + 1, y + 1, c] = clamp(round(v), 0, 255) / 127.5f0 - 1.0f0
			end
		end
	end
	out
end

project(weight::AbstractMatrix{Float32}, bias::AbstractVector{Float32}, x::AbstractMatrix{Float32}) = weight * x .+ bias

"""
The attention of `attention` of the queries `q` to the keys `k` and values `v`, each projected (width, places), in its
heads, the scores of each query over the keys (keys, queries) added to `mask` when it is not `nothing`; its output
projected. On any device, each head's rows a view of them in the CPU's memory and a copy on a device ([`row_block`](@ref)).
"""
function attend(attention::PARSeqAttention, q::AbstractMatrix{Float32}, k::AbstractMatrix{Float32}, v::AbstractMatrix{Float32}, mask)
	width = size(q, 1)
	size_head = width ÷ attention.heads
	scale = Float32(size_head^-0.5)
	out = similar(q, width, size(q, 2))
	for h in 1:attention.heads
		r = (h - 1) * size_head + 1:h * size_head
		scores = transpose(row_block(k, r)) * (row_block(q, r) .* scale)
		mask === nothing || (scores .+= mask)
		NNlib.softmax!(scores; dims = 1)
		out[r, :] = row_block(v, r) * scores
	end
	project(attention.out_weight, attention.out_bias, out)
end

"""
The image `x` (width, height, 3), as `parseq_input` prepares it, encoded by the Vision Transformer of `network` (width,
patches), its patches cut in the CPU's memory and moved to the encoder's arrays.
"""
function parseq_encode(network::PARSeqNetwork, x::Array{Float32, 3})
	kw, kh = network.patch_size
	across, down = network.width ÷ kw, network.height ÷ kh
	patches = Matrix{Float32}(undef, kw * kh * 3, across * down)
	# the patches row by row, as the convolution's output is flattened
	for row in 0:down - 1, column in 0:across - 1
		patches[:, row * across + column + 1] = vec(view(x, column * kw + 1:column * kw + kw, row * kh + 1:row * kh + kh, :))
	end
	h = network.patch_weight * as_kind_of(network.patch_weight, patches) .+ network.patch_bias .+ network.position
	for b in network.blocks
		normed = b.norm1(h)
		a = b.attention
		h = h .+ attend(a, project(a.q_weight, a.q_bias, normed), project(a.k_weight, a.k_bias, normed), project(a.v_weight, a.v_bias, normed), nothing)
		h = h .+ project(b.fc2_weight, b.fc2_bias, gelu.(project(b.fc1_weight, b.fc1_bias, b.norm2(h))))
	end
	network.norm(h)
end

"""
The keys and values of the decoder's attention to the characters, for the tokens `tokens` (from 0, the first the start
of the line): each token's embedding, scaled by the square root of the width, and, after the first, the query of the
place before it, normalised.
"""
function content_keys(network::PARSeqNetwork, tokens::AbstractVector{Int})
	content = network.embedding[:, tokens .+ 1] .* sqrt(Float32(size(network.embedding, 1)))
	content[:, 2:end] .+= view(network.queries, :, 1:length(tokens) - 1)
	normed = network.norm_c(content)
	a = network.self_attention
	project(a.k_weight, a.k_bias, normed), project(a.v_weight, a.v_bias, normed)
end

"""
The decoder's outputs (outputs, queries) for the position queries `queries`, attending to the characters by their keys
and values (`keys`, `values`, with `mask`) and to the image by its (`memory_keys`, `memory_values`).
"""
function decode_queries(network::PARSeqNetwork, queries::AbstractMatrix{Float32}, keys::AbstractMatrix{Float32}, values::AbstractMatrix{Float32},
		memory_keys::AbstractMatrix{Float32}, memory_values::AbstractMatrix{Float32}, mask)
	a, c = network.self_attention, network.cross_attention
	q = queries .+ attend(a, project(a.q_weight, a.q_bias, network.norm_q(queries)), keys, values, mask)
	q = q .+ attend(c, project(c.q_weight, c.q_bias, network.norm1(q)), memory_keys, memory_values, nothing)
	q = q .+ project(network.linear2_weight, network.linear2_bias, gelu.(project(network.linear1_weight, network.linear1_bias, network.norm2(q))))
	project(network.head_weight, network.head_bias, network.decoder_norm(q))
end

"""
The outputs of `network` (outputs, places) on the image `x` (width, height, 3), the end of the line the first, as
PARSeq computes them: written one place after the other, each the most probable token at its place given those before,
from the start of the line, then refined `network.refinements` times, all the places at once, each given all the others
up to the first end of the line, the place after it masked by `network.cloze`. The writing stops at the first end of
the line, as the places after it change nothing the refinement reads. The encoding moved to the decoder's arrays, the
characters' keys and values kept there, each step's outputs brought back to the CPU, where its token is chosen.
"""
function parseq_logits(network::PARSeqNetwork, x::Array{Float32, 3})
	memory = as_kind_of(network.queries, parseq_encode(network, x))
	c = network.cross_attention
	memory_keys, memory_values = project(c.k_weight, c.k_bias, memory), project(c.v_weight, c.v_bias, memory)
	steps = size(network.queries, 2)
	start = size(network.embedding, 2) - 2
	tokens = fill(0, steps)
	tokens[1] = start
	keys = similar(network.queries, size(network.queries, 1), steps)
	values = similar(keys)
	k, v = content_keys(network, [start])
	view(keys, :, 1:1) .= k
	view(values, :, 1:1) .= v
	logits = zeros(Float32, length(network.head_bias), steps)
	for i in 1:steps
		logits[:, i] = on_host(decode_queries(network, column_block(network.queries, i:i), column_block(keys, 1:i), column_block(values, 1:i),
			memory_keys, memory_values, nothing))
		token = argmax(view(logits, :, i)) - 1
		(token == 0 || i == steps) && break
		tokens[i + 1] = token
		# the token's embedding and the query of the place before it, as content_keys computes them
		content = network.embedding[:, token + 1] .* sqrt(Float32(size(network.embedding, 1))) .+ network.queries[:, i]
		normed = network.norm_c(reshape(content, :, 1))
		a = network.self_attention
		view(keys, :, i + 1:i + 1) .= project(a.k_weight, a.k_bias, normed)
		view(values, :, i + 1:i + 1) .= project(a.v_weight, a.v_bias, normed)
	end
	for _ in 1:network.refinements
		ends = findfirst(==(0), tokens)
		keys, values = content_keys(network, tokens)
		mask = zeros(Float32, steps, steps)
		for i in 1:steps - 1
			mask[i + 1, i] = network.cloze
		end
		ends === nothing || (mask[ends:end, :] .= -Inf32)
		logits = on_host(decode_queries(network, network.queries, keys, values, memory_keys, memory_values, as_kind_of(network.queries, mask)))
		tokens = [start; [argmax(view(logits, :, i)) - 1 for i in 1:steps - 1]]
	end
	logits
end

"""The probability of each output (rows, the end of the line first) for each character `network` reads on `image` (bands, width, height), up to the end of the line."""
function parseq_read(network::PARSeqNetwork, image::AbstractArray{<:Real, 3})
	logits = parseq_logits(network, parseq_input(network, image))
	ends = findfirst(i -> argmax(view(logits, :, i)) == 1, 1:size(logits, 2))
	read = ends === nothing ? size(logits, 2) : ends - 1
	NNlib.softmax(logits[:, 1:read]; dims = 1)
end

line_image(model::PARSeqRecogniser, cut::Array{UInt8, 3}) = size(cut, 2) == 0 || size(cut, 3) == 0 ? nothing : cut

network_input(model::PARSeqRecogniser, image::Array{UInt8, 3}) = Float32.(image)

"""
The line `line` of `image` as NDLkotenOCR-Lite cuts it, when `model` reads as it does: the pixels of the box from the
least to less than the greatest x and y of its outline, the box cut to the page, turned a quarter to the left (Pillow's
`ROTATE_90`) when it is taller than wide; else along its baseline, as Kraken cuts it.
"""
function line_cut(model::PARSeqRecogniser, image::Array{UInt8, 3}, line::TextLine)
	model.reading === :ndlkotenocr_lite || return cut_line(image, line.baseline, line.boundary)
	xs, ys = first.(line.boundary), last.(line.boundary)
	x0, x1 = clamp(minimum(xs), 0, size(image, 2)), clamp(maximum(xs), 0, size(image, 2))
	y0, y1 = clamp(minimum(ys), 0, size(image, 3)), clamp(maximum(ys), 0, size(image, 3))
	cut = image[:, x0 + 1:x1, y0 + 1:y1]
	size(cut, 3) > size(cut, 2) ? reverse(permutedims(cut, (1, 3, 2)); dims = 3) : cut
end

"""
The line image `image` (bands, width, height), of numbers from 0 to 255, as NDLkotenOCR-Lite prepares it for `network`
(width, height, 3): scaled to the network's input by Pillow's bicubic filter, in blue, green and red, a grey image's
band in all three, each x / 255, less 0.5, times 2, computed in `Float64`.
"""
function ndlkoten_input(network::PARSeqNetwork, image::AbstractArray{<:Real, 3})
	bands = size(image, 1)
	x = Array{Float32}(undef, network.width, network.height, 3)
	for band in 1:3
		scaled = resize(UInt8.(image[min(band, bands), :, :]), network.width, network.height; filter = :bicubic)
		x[:, :, 4 - band] = Float32.(2.0 .* (scaled ./ 255.0 .- 0.5))
	end
	x
end

"""Whether `model` reads wholly in the CPU's memory, the encoders and the decoders of its networks."""
reads_on_host(model::PARSeqRecogniser) = all(n -> host_array(n.patch_weight) && host_array(n.queries), model.networks)

function network_output(model::PARSeqRecogniser, input::Array{Float32, 3})
	if model.reading === :ndlkotenocr_lite
		network = first(model.networks)
		logits = parseq_logits(network, ndlkoten_input(network, input))
		ends = findfirst(i -> argmax(view(logits, :, i)) == 1, 1:size(logits, 2))
		return NNlib.softmax(logits[:, 1:(ends === nothing ? size(logits, 2) : ends - 1)]; dims = 1)
	end
	_, width, height = size(input)
	ratio = max(width, height) / max(1, min(width, height))
	networks = model.networks
	k = something(findfirst(n -> ratio <= n.length - 5, networks), length(networks))
	output = parseq_read(networks[k], input)
	while k < length(networks) && size(output, 2) >= networks[k].length - 5
		k += 1
		output = parseq_read(networks[k], input)
	end
	if size(output, 2) >= networks[k].length - 2 && width >= 2
		half = width ÷ 2
		output = hcat(parseq_read(networks[k], input[:, 1:half, :]), parseq_read(networks[k], input[:, half + 1:end, :]))
	end
	output
end

"""
The characters of `output`, each the most probable of its column, with its probability as its confidence, the column
its `first` and `last`; a space beside 、 or 。 dropped, as NDLOCR-Lite drops it, but not as NDLkotenOCR-Lite reads.
"""
function decode(model::PARSeqRecogniser, output::AbstractMatrix{Float32})
	read = [Character(model.characters[argmax(column) - 1], i, i, maximum(column)) for (i, column) in enumerate(eachcol(output))]
	model.reading === :ndlkotenocr_lite && return read
	stop(k) = 1 <= k <= length(read) && read[k].text in ("、", "。")
	[read[k] for k in eachindex(read) if !(read[k].text == " " && (stop(k - 1) || stop(k + 1)))]
end

# What a PARSeq model is, for the Transcribe a Document panel's Steps 3.1 to 3.6: its specification, its rules, its weights,
# their checks and its row of the table of models, as for the models Kraken runs

labels(model::PARSeqRecogniser) = ["", model.characters...]
model_vgsl(model::PARSeqRecogniser) = nothing
model_architecture(model::PARSeqRecogniser) = "PARSeq"

"""
The architecture of the PARSeq model in `folder` (`model_specification`), read without loading its weights: the size
of the input of each of its networks, from its ONNX file, and its characters, from its `NDLmoji.yaml`.
"""
function parseq_specification(folder::AbstractString)
	onnx, characters = parseq_files(folder)
	sizes = Tuple{Int, Int}[]
	for file in onnx
		input = findfirst(i -> length(last(i)) == 4, onnx_inputs(file))
		input === nothing && error("$(file) has no input of an image.")
		_, _, height, width = last(onnx_inputs(file)[input])
		push!(sizes, (height, width))
	end
	heights = unique(first.(sizes))
	length(heights) == 1 || error("The networks of $(folder) take lines of different heights, $(join(heights, ", ")).")
	(task = "recognition", architecture = "PARSeq", vgsl = "", height = only(heights), channels = 3, layers = vgsl_layer.(SubString{String}[]),
		alphabet = parseq_characters(characters), normalisation = nothing, classes = Dict{String, Vector{String}}(),
		class_mapping = Dict{String, Dict{String, Int}}(), topline = nothing, bounding_regions = String[], widths = sort!(last.(sizes)))
end

"""
The operators of ONNX in the graphs of PARSeq's networks, as PyTorch exports them, each with its role and what Seshat
computes for it. Seshat does not run a graph operator by operator: it computes PARSeq's layers in Julia, from the
weights of the graph (`parseq_network`), and these are the operators those layers stand for. A graph with an
operator not listed is not one Seshat computes.
"""
const PARSEQ_OPERATORS = [
	("Conv", "Image to patches", "The patch embedding: the line cut into patches, each projected onto the width of the encoder"),
	("MatMul", "Attention and feed-forward", "Products of matrices: the queries, keys and values of the attention, the feed-forward layers and the head"),
	("Gemm", "Attention and feed-forward", "The output projection of each attention of the decoder, a product of matrices with its bias"),
	("Add", "Attention and feed-forward", "Biases, the residual connections and the position embeddings"),
	("Mul", "Attention and feed-forward", "Scalings: the embedding of a character times the square root of its width, and GELU's halving"),
	("Div", "Attention and feed-forward", "The scores of the attention of the encoder scaled, and GELU's argument divided by the square root of 2"),
	("Sqrt", "Attention and feed-forward", "The square root of the width of a head of the encoder's attention, its scale"),
	("Softmax", "Attention and feed-forward", "The weights of the attention, and the probabilities of the characters"),
	("Split", "Attention and feed-forward", "The queries, keys and values of the encoder's attention, from one product of matrices"),
	("Erf", "Activation and normalisation", "GELU, exact, by the error function, in the feed-forward layers"),
	("LayerNormalization", "Activation and normalisation", "Layer normalisation, before each attention and feed-forward layer and at the end of the encoder and decoder"),
	("Gather", "Embeddings and decoding", "The embeddings of the characters read so far, and parts of tensors taken by their indices"),
	("ArgMax", "Embeddings and decoding", "The character of the highest score at each place, as each is read and in each refinement"),
	("ScatterND", "Embeddings and decoding", "Each character read written into the sequence of characters read so far"),
	("Trilu", "Masks", "The mask of the order of the characters, from which the refinement's mask is made"),
	("CumSum", "Masks", "In each refinement, the places after the first end of the line"),
	("Greater", "Masks", "In each refinement, the places after the first end of the line"),
	("Equal", "Masks", "Comparisons that find the end of the line and make the masks"),
	("Where", "Masks", "The masks applied: a value where they hold, another where they do not"),
	("Cast", "Masks", "Booleans and integers of the masks turned into numbers"),
	("Mod", "Masks", "Arithmetic of indices in each attention of the decoder"),
	("Reshape", "Shapes", "No arithmetic: the layout of a tensor, which Seshat keeps in Julia's arrays"),
	("Transpose", "Shapes", "No arithmetic: the layout of a tensor, which Seshat keeps in Julia's arrays"),
	("Slice", "Shapes", "No arithmetic: part of a tensor, as Julia's indexing takes it"),
	("Concat", "Shapes", "No arithmetic: tensors joined, as the characters read so far"),
	("Shape", "Shapes", "No arithmetic: the dimensions of a tensor"),
	("Unsqueeze", "Shapes", "No arithmetic: a dimension of size 1 added"),
	("Squeeze", "Shapes", "No arithmetic: a dimension of size 1 taken away"),
	("Expand", "Shapes", "No arithmetic: a tensor repeated, as the position queries of the decoder"),
	("ConstantOfShape", "Shapes", "No arithmetic: a tensor of one value"),
	("Identity", "Shapes", "No arithmetic: a tensor passed on unchanged, as a weight used twice"),
	("Constant", "Shapes", "No arithmetic: the constants of the graph, its shapes, indices and the mask's values"),
]

"""
	onnx_graph(files, operators) -> NamedTuple

The ONNX graphs of the networks of `files`, read without their weights: for each network (`networks`), its file, the
size of its input (height and width), the version of ONNX's operators it uses (`opset`) and its number of nodes, the
narrowest first; for each operator of `operators` (each an operator, its role and what Seshat computes for it) any
of them uses (`operators`), its role, what Seshat computes for it and its number of nodes in each network; and the
operators Seshat does not compute (`unknown`), none for a graph Seshat computes.
"""
function onnx_graph(files::AbstractVector{<:AbstractString}, operators)
	networks = NamedTuple{(:file, :height, :width, :opset, :nodes), Tuple{String, Int, Int, Int, Int}}[]
	counts = Dict{String, Int}[]
	for file in files
		opset, nodes, count = onnx_operators(file)
		input = findfirst(i -> length(last(i)) == 4, onnx_inputs(file))
		input === nothing && error("$(file) has no input of an image.")
		_, _, height, width = last(onnx_inputs(file)[input])
		push!(networks, (file = basename(file), height = height, width = width, opset = opset, nodes = nodes))
		push!(counts, count)
	end
	order = sortperm(networks; by = n -> n.width)
	networks, counts = networks[order], counts[order]
	used = [(op = op, role = role, computes = computes, counts = [get(c, op, 0) for c in counts])
		for (op, role, computes) in operators if any(c -> haskey(c, op), counts)]
	known = Set(first.(operators))
	unknown = sort!(unique([op for c in counts for op in keys(c) if !(op in known)]))
	(networks = networks, operators = used, unknown = unknown)
end

"""
	parseq_graph(folder) -> NamedTuple

The ONNX graphs of the PARSeq networks in `folder`, read without their weights, as `onnx_graph` reads them with the
operators of `PARSEQ_OPERATORS`.
"""
parseq_graph(folder::AbstractString) = onnx_graph(first(parseq_files(folder)), PARSEQ_OPERATORS)

# The architecture of the ONNX graphs at `path`, a folder of PARSeq networks or the file of an RTMDet network, and the graphs
model_graph(path::AbstractString) = isdir(path) ? ("PARSeq", parseq_graph(path)) : ("RTMDet", rtmdet_graph(path))

"""
	show_graph(path)

Prints the ONNX graphs of the model at `path`, a folder of PARSeq networks, as NDLOCR-Lite's, or the ONNX file of an
RTMDet network, as NDLkotenOCR-Lite's, read without their weights: each network with its input, version of ONNX's
operators and nodes, then each operator with its number of nodes in each network and what Seshat computes for it, by
role, and whether Seshat computes every operator of the graphs.
"""
function show_graph(path::AbstractString)
	architecture, graph = model_graph(path)
	one = length(graph.networks) == 1
	println(architecture, ", ", length(graph.networks), " ONNX graph", one ? "" : "s", ", read without ", one ? "its" : "their", " weights")
	for n in graph.networks
		println("  ", n.file, ": input 3 × ", n.height, " × ", n.width, ", opset ", n.opset, ", ", n.nodes, " nodes")
	end
	widths = [n.width for n in graph.networks]
	for role in unique(o.role for o in graph.operators)
		println("\n", role)
		for o in graph.operators
			o.role == role || continue
			println("  ", rpad(o.op, 19), join(lpad.(o.counts, 6)), "  ", o.computes)
		end
	end
	println("\n(nodes of each operator in the network", one ? " " : "s ", join(widths, ", "), " pixels wide)")
	if isempty(graph.unknown)
		println("Seshat computes every operator of ", one ? "this graph" : "these graphs", ", as the layers of ", architecture, ".")
	else
		println("Not computed by Seshat: ", join(graph.unknown, ", "), ". ", one ? "This graph is not " : "These graphs are not ", architecture,
			"'s as Seshat reads it.")
	end
end

"""
	write_graph_summary(path, model; name = "") -> path

Writes to `path`, as JSON, the ONNX graphs of the model at `model`, a folder of PARSeq networks or the file of an RTMDet
network, as `show_graph` reads them, for Pollis's Transcribe a Document panel: `name`, `architecture`, `networks`, `operators`
and `unknown`.
"""
function write_graph_summary(path::AbstractString, model::AbstractString; name::AbstractString = "")
	architecture, graph = model_graph(model)
	summary = Dict("name" => name, "architecture" => architecture,
		"networks" => [Dict("file" => n.file, "height" => n.height, "width" => n.width, "opset" => n.opset, "nodes" => n.nodes) for n in graph.networks],
		"operators" => [Dict("op" => o.op, "role" => o.role, "computes" => o.computes, "counts" => o.counts) for o in graph.operators],
		"unknown" => graph.unknown)
	write(path, JSON.json(summary))
	path
end

# The first output of PARSeq, the end of the line, as label_summary describes a label
end_label() = merge(label_summary(0, ""), Dict("kind" => "end"))

parseq_label_summaries(characters::AbstractVector{<:AbstractString}) =
	[end_label(); [label_summary(index, text) for (index, text) in enumerate(characters)]]

weight_tensors(model::PARSeqRecogniser) =
	[(name = "$(n.length)/$(t.name)", shape = copy(t.shape), dtype = t.dtype, count = t.count) for n in model.networks for t in n.tensors]

# The entries of a PARSeq model's metadata worth reading: its networks, the sizes of their inputs, and their refinements
metadata_entries(model::PARSeqRecogniser) = Pair{String, Any}["normalization" => "as written",
	"networks" => join([n.length for n in model.networks], ", "), "input_widths" => join([n.width for n in model.networks], ", "),
	"refinements" => join([n.refinements for n in model.networks], ", ")]

"""
The parts of the network of `model` of the most characters, in order, each with what it is, its weights and its
output (height, channels and how many times narrower than the input it is), for `write_model_summary` and the checks:
the patches embedded, the blocks of the encoder, its normalisation, the decoder, its normalisation and the head.
"""
function parseq_layers(model::PARSeqRecogniser)
	n = last(model.networks)
	count(prefix) = sum(t -> t.count, (t for t in n.tensors if startswith(t.name, prefix)); init = 0)
	width = size(n.embedding, 1)
	kw, kh = n.patch_size
	down = n.height ÷ kh
	output(h, c, d) = Dict("height" => h, "channels" => c, "width_divisor" => d)
	layers = Dict{String, Any}[]
	push!(layers, Dict{String, Any}("kind" => "convolution", "name" => "encoder.patch_embed", "kernel" => [kh, kw], "filters" => width,
		"stride" => [kh, kw], "weights" => count("encoder.patch_embed.") + count("encoder.pos_embed"), "output" => output(down, width, kw)))
	for (i, b) in enumerate(n.blocks)
		push!(layers, Dict{String, Any}("kind" => "transformer", "name" => "encoder.blocks.$(i - 1)", "heads" => b.attention.heads, "units" => width,
			"mlp" => length(b.fc1_bias), "weights" => count("encoder.blocks.$(i - 1)."), "output" => output(down, width, kw)))
	end
	push!(layers, Dict{String, Any}("kind" => "layernorm", "name" => "encoder.norm", "weights" => count("encoder.norm."), "output" => output(down, width, kw)))
	push!(layers, Dict{String, Any}("kind" => "decoder", "name" => "decoder.layers.0", "heads" => n.self_attention.heads, "units" => width,
		"mlp" => length(n.linear1_bias), "places" => n.length + 1, "refinements" => n.refinements,
		"weights" => count("decoder.layers.0.") + count("text_embed.") + count("Expand"), "output" => output(1, width, 1)))
	push!(layers, Dict{String, Any}("kind" => "layernorm", "name" => "decoder.norm", "weights" => count("decoder.norm."), "output" => output(1, width, 1)))
	push!(layers, Dict{String, Any}("kind" => "linear", "outputs" => length(n.head_bias), "weights" => count("head."),
		"output" => output(1, length(n.head_bias), 1)))
	layers
end

function model_summary(model::PARSeqRecogniser, name::AbstractString)
	Dict("name" => name, "model_type" => "recognition", "vgsl" => nothing, "architecture" => model_architecture(model),
		"input" => Dict("height" => first(model.networks).height, "channels" => 3, "widths" => [n.width for n in model.networks]),
		"layers" => parseq_layers(model), "weights" => sum(t -> t.count, weight_tensors(model); init = 0),
		"labels" => parseq_label_summaries(model.characters), "metadata" => metadata_summary(model), "tensors" => tensors_summary(model))
end

"""
	write_model_summary(path, model::PARSeqRecogniser; name = "", code = "", checks = nothing, source = nothing) -> path

Write to `path` a JSON description of the PARSeq model `model`, as for PP-OCRv6: `architecture`, PARSeq, in place of a
VGSL specification, the parts of its network of the most characters in `layers`, the widths of the inputs of all its
networks, and the tensors of all of them, each named after the most characters of its network (`30/encoder.norm.weight`).
"""
function write_model_summary(path::AbstractString, model::PARSeqRecogniser; name::AbstractString = "", code::AbstractString = "", checks = nothing,
		source::Union{Nothing, AbstractString} = nothing)
	summary = model_summary(model, name)
	summary["record"] = model_record(model; name, code, source, weights = summary["weights"])
	checks === nothing || (summary["checks"] = checks_summary(checks))
	write(path, JSON.json(summary))
	path
end

"""
The shape, in the file's order, of each tensor of `network` that PARSeq's architecture implies, by its name, given the
width of its embedding, its blocks, its input, the most characters it writes, and `labels`, its outputs, one for the end
of the line and one for each character of the list given apart: the MLPs four times as wide as the embedding, as
PARSeq's sizes have them.
"""
function parseq_expected(network::PARSeqNetwork, labels::Int)
	d = size(network.embedding, 1)
	kw, kh = network.patch_size
	patches = (network.height ÷ kh) * (network.width ÷ kw)
	shapes = Dict{String, Vector{Int}}("encoder.pos_embed" => [1, patches, d], "encoder.patch_embed.proj.weight" => [d, 3, kh, kw],
		"encoder.patch_embed.proj.bias" => [d], "encoder.norm.weight" => [d], "encoder.norm.bias" => [d],
		"Expand" => [1, network.length + 1, d], "text_embed.embedding.weight" => [labels + 2, d], "decoder.norm.weight" => [d],
		"decoder.norm.bias" => [d], "head.MatMul" => [d, labels], "head.bias" => [labels])
	for i in 0:length(network.blocks) - 1
		b = "encoder.blocks.$(i)"
		merge!(shapes, Dict("$(b).norm1.weight" => [d], "$(b).norm1.bias" => [d], "$(b).attn.qkv.MatMul" => [d, 3d], "$(b).attn.qkv.bias" => [3d],
			"$(b).attn.proj.MatMul" => [d, d], "$(b).attn.proj.bias" => [d], "$(b).norm2.weight" => [d], "$(b).norm2.bias" => [d],
			"$(b).mlp.fc1.MatMul" => [d, 4d], "$(b).mlp.fc1.bias" => [4d], "$(b).mlp.fc2.MatMul" => [4d, d], "$(b).mlp.fc2.bias" => [d]))
	end
	l = "decoder.layers.0"
	for norm in ("norm_q", "norm_c", "norm1", "norm2")
		shapes["$(l).$(norm).weight"] = [d]
		shapes["$(l).$(norm).bias"] = [d]
	end
	for attention in ("self_attn", "cross_attn")
		merge!(shapes, Dict("$(l).$(attention).MatMul" => [d, d], "$(l).$(attention).Add" => [d], "$(l).$(attention).MatMul_1" => [d, 2d],
			"$(l).$(attention).Add_1" => [2d], "$(l).$(attention).out_proj.weight" => [d, d], "$(l).$(attention).out_proj.bias" => [d]))
	end
	merge!(shapes, Dict("$(l).linear1.MatMul" => [d, 4d], "$(l).linear1.bias" => [4d], "$(l).linear2.MatMul" => [4d, d], "$(l).linear2.bias" => [d]))
	shapes
end

"""
	check_model(model::PARSeqRecogniser; text = nothing, source = nothing) -> NamedTuple

The checks of the PARSeq model `model`, as [`check_model`](@ref) makes them of PP-OCRv6: each network's tensors, as its
file holds them, against the shapes PARSeq's architecture implies (`parseq_expected`), tensor by tensor; its list of
characters against the outputs of each network, one for the end of the line and one for each character; with `text`,
the characters of `text` it lacks, as written, its characters being in no one Unicode form (73 of NDLOCR-Lite's are
CJK compatibility ideographs, which NFC would change); and the entries of its metadata. `source` is the file or folder it was loaded from.
"""
function check_model(model::PARSeqRecogniser; text::Union{AbstractString, Nothing} = nothing, source::Union{AbstractString, Nothing} = nothing)
	labels = length(model.characters) + 1
	rows = Any[]
	for n in model.networks
		expected = parseq_expected(n, labels)
		found = Dict(t.name => t.shape for t in n.tensors)
		for name in sort!(collect(union(keys(found), keys(expected))))
			e, f = get(expected, name, nothing), get(found, name, nothing)
			push!(rows, (index = length(rows) + 1, expected = e === nothing ? "" : join(e, "×"), found = f === nothing ? "" : join(f, "×"),
				layer = "$(n.length)/$(name)", expected_weights = e === nothing ? Vector{Int}[] : [e], found_weights = f === nothing ? Vector{Int}[] : [f],
				matches = e !== nothing && e == f))
		end
	end
	outputs = [length(n.head_bias) for n in model.networks]
	beyond = [unit for unit in labels:maximum(outputs) - 1]
	unlabelled = [unit for unit in 1:labels - 1 if isempty(model.characters[unit])]
	coverage = nothing
	if text !== nothing
		wanted = count_characters(text, nothing)
		held = Set(model.characters)
		lacking = filter(((character, _),) -> !(string(character) in held), wanted)
		coverage = (form = nothing, characters = length(wanted), lacking = lacking,
			share = isempty(wanted) ? 0.0 : sum(last, lacking; init = 0) / sum(last, wanted))
	end
	(architecture = rows, architecture_matches = all(row -> row.matches, rows), outputs = maximum(outputs), normalisation = nothing,
		coverage = coverage, metadata = metadata_entries(model), source = source === nothing ? nothing : String(source),
		same_file = false, expected_layers = parseq_layers(model), expected_input = (height = first(model.networks).height, channels = 3),
		first_output = "the end of the line",
		network = "the networks of PARSeq", unit = "tensor", task = "recognition", labels = length(model.characters),
		alphabet_matches = all(==(labels), outputs) && isempty(unlabelled), blank_free = true, unlabelled = unlabelled, beyond = beyond)
end
