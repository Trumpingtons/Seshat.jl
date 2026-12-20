# Ported from Hugging Face's transformers 5.8.1 (src/transformers/models/vit/modeling_vit.py,
# models/trocr/modeling_trocr.py, models/vision_encoder_decoder/modeling_vision_encoder_decoder.py,
# generation/utils.py and generation/logits_process.py, the beam search and its n-grams that may not repeat; and
# image_processing_backends.py and image_transforms.py, the image processor of PIL), Copyright 2018-2026 The Hugging
# Face Team and Microsoft Research, Apache License 2.0, changed in being written in Julia: see NOTICE.md. DINOv2's
# encoder (models/dinov2/modeling_dinov2.py), with the bicubic interpolation of its positions by PyTorch's
# `interpolate` (aten/src/ATen/native/UpSample.h and cpu/UpSampleKernel.cpp, Copyright Facebook, Inc. and its
# affiliates, BSD-3-Clause), is ported the same way: see NOTICE.md.
#
# TrOCR reads a line as a whole: a Vision Transformer encodes the line image, scaled to a square, and a Transformer
# decoder writes its text token after token, each from the image and the tokens before it, by a beam search over the
# most probable texts (Li et al., 2023). Its tokens are pieces of words of a byte-level BPE vocabulary, as RoBERTa's.
# TRIDIS v2, a TrOCR model of medieval manuscripts (Torres Aguilar, 2024), is read as its README loads it into
# transformers: Microsoft's trocr-large-handwritten with an output layer of TRIDIS's 8000 tokens.
#
# NDLkotenOCR's model of classical Japanese (github.com/ndl-lab/ndlkotenocr_cli, the National Diet Library, CC BY 4.0)
# has a RoBERTa for its decoder (models/roberta/modeling_roberta.py), which writes a character at a time, and a layer
# from the width of its encoder to that of its decoder (`enc_to_dec_proj`); its lines are cut and read as its
# src/text_kotenseki_recognition/text_recognition.py reads them, changed in being written in Julia: see NOTICE.md.

"""
The decoder layer of TrOCR, as BART's, normalised after each part: attention to the tokens before (`self_attention`,
then `self_norm`), attention to the image (`cross_attention`, then `cross_norm`), and the feed-forward layer of GELU
(`final_norm` after it), each added to its input.
"""
struct TrOCRDecoderLayer{T, M <: AbstractMatrix{T}, V <: AbstractVector{T}}
	self_attention::PARSeqAttention{T, M, V}
	self_norm::LayerNorm{T, V}
	cross_attention::PARSeqAttention{T, M, V}
	cross_norm::LayerNorm{T, V}
	fc1_weight::M
	fc1_bias::V
	fc2_weight::M
	fc2_bias::V
	final_norm::LayerNorm{T, V}
end

"""
A TrOCR network: its square input (`size` pixels), its encoder, a Vision Transformer (the patches, `patch` pixels
square, embedded by `patch_weight` and `patch_bias`, the `cls` token before them, their `position`, the `blocks` and the
last `norm`), and its decoder (the `embedding` of each token, the learned `positions`, from the third row as TrOCR
offsets them, `embedding_norm`, the `layers`, and the output layer, `output_weight` and `output_bias`, one output for
each token); the tokens that start (`start`) and end (`eos`) a text, and the one that pads it (`pad`); and the tensors
read from its file (`tensors`).

A decoder of RoBERTa has three more: the layer from the encoder's width to its own (`bridge`, a weight and a bias,
`nothing` for TrOCR's), the dense layer, GELU and normalisation before its output layer (`head`, `nothing` for TrOCR's),
and the token whose position is RoBERTa's padding one (`padding_token`, the first column of `positions`, as RoBERTa
numbers a token of its padding index; -1 for TrOCR's), and the embedding of the token type 0 (`token_type`, empty for
TrOCR's), added to each token's as RoBERTa adds it. Whether the output layer is the input embeddings' transpose
(`tied`): for TrOCR's decoder when its file has no output layer of its own, for RoBERTa's as the `tie_word_embeddings` of
its configuration says, as transformers ties them.

The image its encoder reads is `width` by `height` pixels, scaled by Pillow's `filter` and normalised by `mean` and `std`,
one of each for red, green and blue: TrOCR's square of `size` pixels, by the bilinear filter, 0.5 and 0.5. The encoder
is one of `vit.jl`, its blocks [`ViTBlock`](@ref)s: of an encoder of DINOv2's (`dinov2`), as cyrillic-large-handwritten's,
with biases of its queries, keys and values, a scale of the output of each block's attention and feed-forward layer
(LayerScale), a feed-forward layer of GELU or SwiGLU, and, of DINOv2 with registers, its register tokens (`registers`,
none for the others). Its positions as published are `table`, those of its square of `size` pixels; those it adds,
`position`, are the same array when its image is that square, as TrOCR's, else the table interpolated to its image of
`width` by `height` by `taps`, as transformers' `interpolate_pos_encoding` interpolates them (`nothing` when they are
not interpolated). An encoder of DINOv3's has no table: its positions are rotary (`rope`, a [`ViTRope`](@ref), `nothing`
for the others). Its tensors are named as ViT's, DINOv2's or DINOv3's (`kind`, `:vit`, `:dinov2` or `:dinov3`), and
`dinov2` is true of DINOv2's and DINOv3's, whose image is prepared by their image processor.

Its weights are of element type `T`, the decoder's in matrices of type `M` and vectors of type `V`, the encoder's in
matrices of type `EM` and vectors of type `EV` (`Float32`, `Matrix{Float32}` and `Vector{Float32}` as it is read; the
encoder's of another device's arrays when the two are held on two devices, [`components`](@ref)); the image's `mean` and `std` and the `taps` of its positions, with which a line is
prepared and the positions interpolated, in `Float32`.
"""
struct TrOCRNetwork{T, M <: AbstractMatrix{T}, V <: AbstractVector{T}, EM <: AbstractMatrix{T}, EV <: AbstractVector{T}}
	size::Int
	patch::Int
	patch_weight::EM
	patch_bias::EV
	cls::EV
	position::EM
	blocks::Vector{ViTBlock{T, EM, EV}}
	norm::LayerNorm{T, EV}
	embedding::M
	positions::M
	embedding_norm::LayerNorm{T, V}
	layers::Vector{TrOCRDecoderLayer{T, M, V}}
	output_weight::M
	output_bias::V
	start::Int
	eos::Int
	pad::Int
	tensors::Vector{NamedTuple{(:name, :shape, :dtype, :count), Tuple{String, Vector{Int}, String, Int}}}
	bridge::Union{Nothing, Tuple{M, V}}
	head::Union{Nothing, Tuple{M, V, LayerNorm{T, V}}}
	padding_token::Int
	width::Int
	height::Int
	filter::Symbol
	mean::Vector{Float32}
	std::Vector{Float32}
	dinov2::Bool
	token_type::V
	tied::Bool
	registers::EM
	table::EM
	taps::Union{Nothing, NTuple{2, Vector{Tuple{Vector{Int}, Vector{Float32}}}}}
	kind::Symbol
	rope::Union{Nothing, ViTRope{EM}}
end

"""
The beam search of TrOCR, as transformers' `generate` runs it: `beams` texts kept at each step, the score of a finished
text its log-probability over its length to the power `length_penalty`, no n-gram of `no_repeat` tokens written twice,
texts of `max_length` tokens at most (the starting one included), and, with `early_stopping`, a stop once `beams`
texts are finished. With one beam, as transformers' `generate` with `num_beams = 1`, the greedy search: the most
probable token at each step, the text over at its end or at `max_length`.
"""
const TROCR_GENERATION = (beams = 3, length_penalty = 2.0, no_repeat = 3, max_length = 160, early_stopping = true)

"""
	TrOCRRecogniser

A recognition model of a TrOCR network, which reads a line as a whole ([`TrOCRNetwork`](@ref)): its `network`, the bytes
of each of its tokens (`tokens`, from token 0), which of them are special, as the start and end of a text (`special`),
its beam search (`generation`, as [`TROCR_GENERATION`](@ref)), how a line is cut (`reading`), its `metadata`, the folder it
was read from (`folder`) and how its tokens are read as a text (`decoding`, [`trocr_decoding`](@ref)). Made by
[`load_trocr`](@ref) or [`load_ndlkotenocr`](@ref); run by `recognise`.

With `reading = :trocr`, a line is cut as the box around its outline and scaled to the network's square by Pillow's
bilinear filter, as the image processor of PIL in transformers scales it. With `reading = :ndlkotenocr`, as
NDLkotenOCR cuts a line of classical Japanese, written from top to bottom: the box around its outline, less a tenth of
its width on each side, turned a quarter to the left, its bands in OpenCV's order (blue, green, red), as NDLkotenOCR
gives OpenCV's image to the image processor. Read by `recognise`, a line of `reading = :trocr` much wider than it is
high is cut into pieces, each read as a line ([`prepare_line`](@ref)). TrOCR does not say where on the line it read a character: its characters
are spread evenly along the line. Its `network_output` is the probability of each token written (rows, token 0
first), with the probability of the others 0, one column for each token.
"""
struct TrOCRRecogniser{N <: TrOCRNetwork} <: AbstractRecogniser
	network::N
	tokens::Vector{Vector{UInt8}}
	special::BitVector
	generation::NamedTuple
	reading::Symbol
	metadata::Dict{String, Any}
	folder::String
	decoding::NamedTuple{(:metaspace, :clean_up), Tuple{Bool, Bool}}
end

"""
How the tokens of the tokenizer `tokenizer.json` at `path` are read as a text, as transformers decodes them: whether
its decoder is Metaspace (`metaspace`), whose tokens write a space as ▁, the first token written without it, as
XLM-RoBERTa's; and whether the spaces of `CLEAN_UP_TOKENIZATION` are dropped (`clean_up`), as the
`clean_up_tokenization_spaces` of the `tokenizer_config.json` beside it says, and, without one, as Seshat reads the
published TrOCR models.
"""
function trocr_decoding(path::AbstractString)
	decoder = get(JSON.parsefile(path), "decoder", nothing)
	settings = joinpath(dirname(path), "tokenizer_config.json")
	clean_up = isfile(settings) ? get(JSON.parsefile(settings), "clean_up_tokenization_spaces", true) == true : true
	(metaspace = decoder isa AbstractDict && get(decoder, "type", "") == "Metaspace", clean_up = clean_up)
end

function Base.show(io::IO, model::TrOCRRecogniser)
	n = model.network
	print(io, "TrOCRRecogniser(", length(n.blocks), " encoder blocks, ", length(n.layers), " decoder layers, ",
		length(model.tokens), " tokens, beam search of ", model.generation.beams, ")")
end

"""The byte of each character of GPT-2's byte-level alphabet (`bytes_to_unicode`), by which a token's text stands for its bytes."""
function byte_level_bytes()
	bytes = [33:126; 161:172; 174:255]
	characters = copy(bytes)
	n = 0
	for b in 0:255
		b in bytes && continue
		push!(bytes, b)
		push!(characters, 256 + n)
		n += 1
	end
	Dict(Char(c) => UInt8(b) for (b, c) in zip(bytes, characters))
end

"""
The bytes of each token of the tokenizer `tokenizer.json` at `path` (from token 0), and which of them are special: of
a byte-level BPE, as RoBERTa's, each read from its text by the byte-level alphabet; of a WordPiece without a prefix of
the pieces that continue a word, as NDLkotenOCR's, its text in UTF-8, as its decoder joins the tokens without spaces;
of a Unigram, as XLM-RoBERTa's, its text in UTF-8, ▁ written as a space ([`unigram_tokens`](@ref)).
"""
function trocr_tokens(path::AbstractString)
	t = JSON.parse(read(path, String))
	unigram_model(t["model"]) && return unigram_tokens(t)
	wordpiece = t["model"]["type"] == "WordPiece"
	if wordpiece
		get(t["decoder"], "type", "") == "WordPiece" && get(t["decoder"], "prefix", "##") == "" ||
			error("$(path) is a WordPiece tokenizer whose decoder puts spaces between some tokens, which Seshat does not read.")
	else
		t["model"]["type"] == "BPE" || error("$(path) is neither a BPE nor a WordPiece tokenizer.")
		get(t["decoder"], "type", "") == "ByteLevel" || error("$(path) does not decode its tokens as bytes (ByteLevel).")
	end
	vocabulary = t["model"]["vocab"]
	count = maximum(values(vocabulary)) + 1
	added = Dict(Int(a["id"]) => a for a in t["added_tokens"])
	count = max(count, isempty(added) ? 0 : maximum(keys(added)) + 1)
	alphabet = byte_level_bytes()
	tokens = [UInt8[] for _ in 1:count]
	special = falses(count)
	for (text, id) in vocabulary
		haskey(added, id) && continue
		tokens[id + 1] = wordpiece ? Vector{UInt8}(codeunits(String(text))) : [alphabet[c] for c in text]
	end
	for (id, a) in added
		tokens[id + 1] = Vector{UInt8}(codeunits(String(a["content"])))
		special[id + 1] = get(a, "special", false)
	end
	tokens, special
end

"""
The TrOCR network of `folder`, as TRIDIS v2's README loads it: its weights from `model.safetensors`, read as
transformers' `VisionEncoderDecoderModel` of Microsoft's trocr-large-handwritten holds them, with the output layer
`decoder.output_projection` (with its bias) of the model's own tokens, and the input embeddings of the first of
`decoder.model.decoder.embed_tokens`, as many as it has outputs; or, of a model whose file has no output layer, as
trocr-medieval-base's, the input embeddings as its output layer, without a bias, as transformers ties them. Its sizes
from `config.json`, the encoder's and the decoder's each its own, its numbers of heads from it, its learned positions
from their table, its encoder's normalisations of epsilon 1e-12 and its decoder's of 1e-5. `start` is the token a text
starts from, 2 as Microsoft's generation configuration has it. Of an encoder of DINOv2's, as cyrillic-large-handwritten's,
or of DINOv2 with registers, its blocks as transformers' `Dinov2Layer` (their LayerScale, and a feed-forward layer of
GELU or SwiGLU, as its configuration's `use_swiglu_ffn` says), its register tokens, and the image it reads, its scaling and
its normalisation from the image processor of its folder (`dinov2_input`), its positions interpolated to that image
([`vit_positions`](@ref)), with antialiasing in DINOv2 with registers.
"""
function trocr_network(folder::AbstractString; start::Int = 2)
	config = JSON.parse(read(joinpath(folder, "config.json"), String))
	e, d = config["encoder"], config["decoder"]
	kind = get(e, "model_type", "vit")
	kind in ("vit", "dinov2", "dinov2_with_registers", "dinov3_vit") || error("The encoder of $(folder) is a $(kind), which Seshat does not read.")
	dinov2, dinov3 = kind != "vit", kind == "dinov3_vit"
	dinov3 && !(get(e, "proj_bias", true) && get(e, "mlp_bias", true)) &&
		error("The encoder of $(folder) has layers without biases, which Seshat does not read.")
	gated = dinov3 ? get(e, "use_gated_mlp", false) : get(e, "use_swiglu_ffn", false)
	!dinov2 && get(e, "qkv_bias", true) && error("The encoder of $(folder) has biases of its queries, keys and values, which Seshat does not read.")
	get(d, "scale_embedding", false) && error("The decoder of $(folder) scales its embeddings, which Seshat does not read.")
	get(d, "use_learned_position_embeddings", true) || error("The decoder of $(folder) has sinusoidal positions, which Seshat does not read.")
	# GELU, or SiLU in the gated layers of DINOv3, as in DINOv2's SwiGLU
	get(e, "hidden_act", "gelu") == (dinov3 && gated ? "silu" : "gelu") && get(d, "activation_function", get(d, "hidden_act", "gelu")) == "gelu" ||
		error("$(folder) has an activation other than GELU, or SiLU in a gated layer, which Seshat does not read.")
	roberta = get(d, "model_type", "trocr") == "roberta"
	roberta && get(d, "position_embedding_type", "absolute") != "absolute" &&
		error("The decoder of $(folder) has positions other than absolute ones, which Seshat does not read.")
	path = joinpath(folder, isfile(joinpath(folder, "model.safetensors")) ? "model.safetensors" : "pytorch_model.bin")
	t = endswith(path, ".bin") ? read_pytorch(path) : last(read_safetensors(read(path), path))
	found = NamedTuple{(:name, :shape, :dtype, :count), Tuple{String, Vector{Int}, String, Int}}[]
	function tensor(name)
		haskey(t, name) || error("$(path) has no tensor $(name): it is not a TrOCR model as Seshat reads it.")
		x = t[name]
		any(r -> r.name == name, found) || push!(found, (name = name, shape = copy(x.shape), dtype = "F32", count = length(x.values)))
		x
	end
	vector(name) = tensor(name).values
	# a matrix of PyTorch's (rows, columns), as Julia holds it
	matrix(name) = (x = tensor(name); permutedims(reshape(x.values, reverse(x.shape)...)))
	norm(name, eps) = LayerNorm(vector("$(name).weight"), vector("$(name).bias"), eps)
	width = Int(e["hidden_size"])
	heads = Int(e["num_attention_heads"])
	eps = Float32(get(e, "layer_norm_eps", 1e-12))
	zero = zeros(Float32, width)
	side = Int(e["image_size"])
	embeddings = dinov3 ? "encoder.embeddings.patch_embeddings" : "encoder.embeddings.patch_embeddings.projection"
	patch = tensor("$(embeddings).weight")
	p = patch.shape[end]
	patch_weight = permutedims(reshape(patch.values, :, width))
	input = dinov2 ? dinov2_input(folder; resample = dinov3 ? 2 : 3) : (width = side, height = side, filter = :bilinear, mean = fill(0.5f0, 3), std = fill(0.5f0, 3))
	down, across = input.height ÷ p, input.width ÷ p
	# DINOv3's positions are rotary, computed from the patches' places; the others' a table, that of DINOv2's square
	# interpolated to the image, with antialiasing in DINOv2 with registers
	table = dinov3 ? zeros(Float32, width, 0) : reshape(copy(vector("encoder.embeddings.position_embeddings")), width, :)
	position, taps = dinov2 && !dinov3 ? vit_positions(table, down, across; antialias = kind == "dinov2_with_registers") : (table, nothing)
	rope = dinov3 ? ViTRope(width ÷ heads, get(e, "rope_theta", 100.0), down, across; shift = get(e, "pos_embed_shift", nothing),
		jitter = get(e, "pos_embed_jitter", nothing), rescale = get(e, "pos_embed_rescale", 2.0)) : nothing
	registers = haskey(t, "encoder.embeddings.register_tokens") && get(e, "num_register_tokens", 0) > 0 ?
		reshape(copy(vector("encoder.embeddings.register_tokens")), width, :) : zeros(Float32, width, 0)
	# DINOv2's and DINOv3's token of a masked patch, which reading does not use
	dinov2 && haskey(t, "encoder.embeddings.mask_token") && tensor("encoder.embeddings.mask_token")
	gated && !dinov3 && !haskey(t, "encoder.encoder.layer.0.mlp.weights_in.weight") &&
		error("$(path) does not hold its SwiGLU layers as mlp.weights_in and mlp.weights_out, as DINOv2's files do.")
	none = zeros(Float32, 0, 0)
	function block(i)
		if dinov3
			# DINOv3's block, the biases of its queries, keys and values as its configuration has them, its gated layer's
			# gate, rest and output (`gate_proj`, `up_proj`, `down_proj`) or its two layers of GELU (`up_proj`, `down_proj`)
			b = "encoder.layer.$(i)"
			biases = (get(e, "query_bias", true), get(e, "key_bias", false), get(e, "value_bias", true))
			bias(name, has) = has ? vector("$(b).attention.$(name).bias") : zero
			self_attention = PARSeqAttention(matrix("$(b).attention.q_proj.weight"), bias("q_proj", biases[1]), matrix("$(b).attention.k_proj.weight"),
				bias("k_proj", biases[2]), matrix("$(b).attention.v_proj.weight"), bias("v_proj", biases[3]), matrix("$(b).attention.o_proj.weight"),
				vector("$(b).attention.o_proj.bias"), heads)
			gate, gate_bias = gated ? (matrix("$(b).mlp.gate_proj.weight"), vector("$(b).mlp.gate_proj.bias")) : (none, Float32[])
			return ViTBlock(norm("$(b).norm1", eps), self_attention, biases, copy(vector("$(b).layer_scale1.lambda1")), norm("$(b).norm2", eps),
				matrix("$(b).mlp.up_proj.weight"), vector("$(b).mlp.up_proj.bias"), matrix("$(b).mlp.down_proj.weight"),
				vector("$(b).mlp.down_proj.bias"), copy(vector("$(b).layer_scale2.lambda1")), gated, gate, gate_bias)
		end
		b = "encoder.encoder.layer.$(i)"
		if dinov2
			has = get(e, "qkv_bias", true)
			bias = name -> has ? vector("$(b).attention.attention.$(name).bias") : zero
			self_attention = PARSeqAttention(matrix("$(b).attention.attention.query.weight"), bias("query"), matrix("$(b).attention.attention.key.weight"),
				bias("key"), matrix("$(b).attention.attention.value.weight"), bias("value"), matrix("$(b).attention.output.dense.weight"),
				vector("$(b).attention.output.dense.bias"), heads)
			first, second = gated ? ("mlp.weights_in", "mlp.weights_out") : ("mlp.fc1", "mlp.fc2")
			return ViTBlock(norm("$(b).norm1", eps), self_attention, (has, has, has), copy(vector("$(b).layer_scale1.lambda1")), norm("$(b).norm2", eps),
				matrix("$(b).$(first).weight"), vector("$(b).$(first).bias"), matrix("$(b).$(second).weight"), vector("$(b).$(second).bias"),
				copy(vector("$(b).layer_scale2.lambda1")), gated, none, Float32[])
		end
		self_attention = PARSeqAttention(matrix("$(b).attention.attention.query.weight"), zero, matrix("$(b).attention.attention.key.weight"), zero,
			matrix("$(b).attention.attention.value.weight"), zero, matrix("$(b).attention.output.dense.weight"), vector("$(b).attention.output.dense.bias"), heads)
		ViTBlock(norm("$(b).layernorm_before", eps), self_attention, (false, false, false), Float32[], norm("$(b).layernorm_after", eps),
			matrix("$(b).intermediate.dense.weight"), vector("$(b).intermediate.dense.bias"), matrix("$(b).output.dense.weight"),
			vector("$(b).output.dense.bias"), Float32[], false, none, Float32[])
	end
	blocks = [block(i) for i in 0:Int(e["num_hidden_layers"]) - 1]
	encoder = (side, p, patch_weight, vector("$(embeddings).bias"), copy(vector("encoder.embeddings.cls_token")), position, blocks,
		norm(dinov3 ? "encoder.norm" : "encoder.layernorm", eps))
	image = (input.width, input.height, input.filter, input.mean, input.std, dinov2)
	vit = (registers, table, taps, dinov3 ? :dinov3 : dinov2 ? :dinov2 : :vit, rope)
	roberta && return roberta_decoder(encoder, config, path, tensor, vector, matrix, norm; start, found, image, vit)
	# the decoder's own width, wider than the encoder's in Microsoft's trocr-base, whose attention to the image reads
	# the encoder's output as it is (`cross_attention_hidden_size`)
	width = Int(get(d, "d_model", width))
	decoder_heads = Int(d["decoder_attention_heads"])
	function attention(name)
		PARSeqAttention(matrix("$(name).q_proj.weight"), vector("$(name).q_proj.bias"), matrix("$(name).k_proj.weight"), vector("$(name).k_proj.bias"),
			matrix("$(name).v_proj.weight"), vector("$(name).v_proj.bias"), matrix("$(name).out_proj.weight"), vector("$(name).out_proj.bias"), decoder_heads)
	end
	layers = map(0:Int(d["decoder_layers"]) - 1) do i
		l = "decoder.model.decoder.layers.$(i)"
		TrOCRDecoderLayer(attention("$(l).self_attn"), norm("$(l).self_attn_layer_norm", 1.0f-5), attention("$(l).encoder_attn"),
			norm("$(l).encoder_attn_layer_norm", 1.0f-5), matrix("$(l).fc1.weight"), vector("$(l).fc1.bias"), matrix("$(l).fc2.weight"),
			vector("$(l).fc2.bias"), norm("$(l).final_layer_norm", 1.0f-5))
	end
	embeddings = tensor("decoder.model.decoder.embed_tokens.weight")
	# an output layer of its own, as TRIDIS v2's, or, when the file has none, the input embeddings, as transformers
	# ties them (`tie_word_embeddings` of the decoder), without a bias
	tied = !haskey(t, "decoder.output_projection.weight")
	output_weight = tied ? permutedims(reshape(embeddings.values, width, :)) : matrix("decoder.output_projection.weight")
	outputs = size(output_weight, 1)
	output_bias = tied ? zeros(Float32, outputs) : haskey(t, "decoder.output_projection.bias") ? vector("decoder.output_projection.bias") : zeros(Float32, outputs)
	embeddings.shape[1] >= outputs || error("$(path) embeds $(embeddings.shape[1]) tokens, fewer than its $(outputs) outputs.")
	embedding = reshape(embeddings.values, width, :)[:, 1:outputs]
	positions = reshape(copy(vector("decoder.model.decoder.embed_positions.weight")), width, :)
	TrOCRNetwork(encoder..., embedding, positions, norm("decoder.model.decoder.layernorm_embedding", 1.0f-5), layers, output_weight,
		output_bias, start, Int(get(config, "eos_token_id", 2)), Int(get(config, "pad_token_id", 1)), found, nothing, nothing, -1, image...,
		Float32[], tied, vit...)
end

"""
The image the DINOv2 or DINOv3 encoder of the model in `folder` reads, as the image processor of its
`preprocessor_config.json`, or of its `processor_config.json` (`image_processor`), prepares it, as transformers' image
processor of PIL: scaled to its `size` (`width` by `height`) by Pillow's filter of its `resample` (`filter`; `resample`
when it has none, DINOv2's bicubic 3 or DINOv3's bilinear 2), not cropped, each value times 1/255, less its `image_mean`
and over its `image_std` (`mean` and `std`, in `Float32`, one of each for red, green and blue). DINOv3's own processor
scales the values from 0 to 1 by torchvision's antialiased filter; Seshat scales the image's bytes by Pillow's.
"""
function dinov2_input(folder::AbstractString; resample::Int = 3)
	file = joinpath(folder, "preprocessor_config.json")
	processor = isfile(file) ? JSON.parse(read(file, String)) :
		get(JSON.parse(read(joinpath(folder, "processor_config.json"), String)), "image_processor", Dict{String, Any}())
	filters = Dict(1 => :lanczos, 2 => :bilinear, 3 => :bicubic)
	get(processor, "do_resize", true) && haskey(processor, "size") && haskey(filters, get(processor, "resample", resample)) ||
		error("The image processor of $(folder) does not scale a line to a size by a filter of Pillow's that Seshat has.")
	get(processor, "do_center_crop", false) && error("The image processor of $(folder) crops the line, which Seshat does not do.")
	get(processor, "do_rescale", true) && get(processor, "rescale_factor", 1 / 255) ≈ 1 / 255 && get(processor, "do_normalize", true) ||
		error("The image processor of $(folder) does not take a line's values from 0 to 1 and normalise them, as Seshat does.")
	size = processor["size"]
	(width = Int(size["width"]), height = Int(size["height"]), filter = filters[get(processor, "resample", resample)],
		mean = Float32.(processor["image_mean"]), std = Float32.(processor["image_std"]))
end

"""
The network of a `VisionEncoderDecoderModel` whose decoder is a RoBERTa, as NDLkotenOCR's, of the `encoder` read by
[`trocr_network`](@ref) and the tensors of `path` (`tensor`, `vector`, `matrix` and `norm` read them): RoBERTa's layers,
each normalised after its attention to the tokens before, its attention to the image and its feed-forward layer of
GELU, with the epsilon of its configuration; its word embeddings, and that of the token type 0, which RoBERTa adds to
each; its positions, numbered from its padding index, a token of that index (`[UNK]` for NDLkotenOCR) at the padding
position, the first token at the next (the third row of its table for a padding index of 1, NDLkotenOCR's, the second
for 0, cyrillic-large-handwritten's); its head before the output layer (`lm_head`: dense, GELU, normalisation), the output layer that of `lm_head`;
and `enc_to_dec_proj`, from the encoder's width to the decoder's, when they differ.
"""
function roberta_decoder(encoder, config, path, tensor, vector, matrix, norm; start::Int, found, image, vit)
	d = config["decoder"]
	width = Int(d["hidden_size"])
	heads = Int(d["num_attention_heads"])
	eps = Float32(get(d, "layer_norm_eps", 1e-12))
	padding = Int(get(d, "pad_token_id", 1))
	function attention(name)
		PARSeqAttention(matrix("$(name).self.query.weight"), vector("$(name).self.query.bias"), matrix("$(name).self.key.weight"),
			vector("$(name).self.key.bias"), matrix("$(name).self.value.weight"), vector("$(name).self.value.bias"),
			matrix("$(name).output.dense.weight"), vector("$(name).output.dense.bias"), heads)
	end
	layers = map(0:Int(d["num_hidden_layers"]) - 1) do i
		l = "decoder.roberta.encoder.layer.$(i)"
		TrOCRDecoderLayer(attention("$(l).attention"), norm("$(l).attention.output.LayerNorm", eps),
			attention("$(l).crossattention"), norm("$(l).crossattention.output.LayerNorm", eps), matrix("$(l).intermediate.dense.weight"),
			vector("$(l).intermediate.dense.bias"), matrix("$(l).output.dense.weight"), vector("$(l).output.dense.bias"),
			norm("$(l).output.LayerNorm", eps))
	end
	embedding = copy(reshape(vector("decoder.roberta.embeddings.word_embeddings.weight"), width, :))
	token_type = reshape(vector("decoder.roberta.embeddings.token_type_embeddings.weight"), width, :)[:, 1]
	positions = reshape(copy(vector("decoder.roberta.embeddings.position_embeddings.weight")), width, :)
	# RoBERTa's positions, from the row after its padding index on (the third for a padding index of 1, as TrOCR's), the
	# padding position before them
	padding >= 0 || error("The decoder of $(path) has the padding index $(padding), where RoBERTa's is a token.")
	head = (matrix("decoder.lm_head.dense.weight"), vector("decoder.lm_head.dense.bias"), norm("decoder.lm_head.layer_norm", eps))
	bridge = Int(config["encoder"]["hidden_size"]) == width ? nothing : (matrix("enc_to_dec_proj.weight"), vector("enc_to_dec_proj.bias"))
	output_bias = vector("decoder.lm_head.decoder.bias")
	TrOCRNetwork(encoder..., embedding, positions, norm("decoder.roberta.embeddings.LayerNorm", eps), layers,
		matrix("decoder.lm_head.decoder.weight"), output_bias, start, Int(get(config, "eos_token_id", 2)),
		Int(get(config, "pad_token_id", 1)), found, bridge, head, padding, image..., token_type, get(d, "tie_word_embeddings", true) == true, vit...)
end

"""
	load_trocr(folder; start = 2, generation = TROCR_GENERATION) -> TrOCRRecogniser

The TrOCR model in `folder`, as transformers saves a `VisionEncoderDecoderModel` (`config.json`, `model.safetensors`,
`tokenizer.json`), read as TRIDIS v2's README loads it ([`trocr_network`](@ref)): a text starts from the token
`start`, and is read by the beam search of its `config.json` (`num_beams`, `length_penalty`, `no_repeat_ngram_size`,
`max_length`, `early_stopping`), as transformers reads a model's configuration whose generation configuration was
made from it, each it lacks [`TROCR_GENERATION`](@ref)'s (TRIDIS v2's README's), and those of `generation` in place of both. The
outputs of its network that its tokenizer has no token for are written as nothing, as transformers decodes them.
"""
function load_trocr(folder::AbstractString; start::Int = 2, generation::NamedTuple = NamedTuple(),
		metadata::AbstractDict = Dict{String, Any}())
	network = trocr_network(folder; start)
	tokens, special = trocr_tokens(joinpath(folder, "tokenizer.json"))
	# the outputs that no token of the tokenizer has, as cyrillic-large-handwritten's last 8, written as nothing, as
	# transformers decodes a token it lacks
	outputs = length(network.output_bias)
	if length(tokens) < outputs
		append!(tokens, [UInt8[] for _ in length(tokens) + 1:outputs])
		append!(special, trues(outputs - length(special)))
	end
	TrOCRRecogniser(network, tokens, special, merge(TROCR_GENERATION, config_generation(folder), generation), :trocr, Dict{String, Any}(metadata), abspath(folder),
		trocr_decoding(joinpath(folder, "tokenizer.json")))
end

# The beam search of the `config.json` of `folder`, those of its entries it has
function config_generation(folder::AbstractString)
	config = JSON.parse(read(joinpath(folder, "config.json"), String))
	entries = (beams = ("num_beams", Int), length_penalty = ("length_penalty", Float64), no_repeat = ("no_repeat_ngram_size", Int),
		max_length = ("max_length", Int), early_stopping = ("early_stopping", Bool))
	found = [field => convert(type, config[key]) for (field, (key, type)) in pairs(entries) if haskey(config, key) && config[key] !== nothing]
	(; found...)
end

"""
	load_ndlkotenocr(folder; metadata) -> TrOCRRecogniser

NDLkotenOCR's model of classical Japanese, its folder `model-ver2` as the National Diet Library publishes it
(`model-ver2.zip`, unzipped): its network (`kotenseki-trocr-honkoku-ver2`, a `VisionEncoderDecoderModel` of a Vision
Transformer and a RoBERTa, read from PyTorch's `pytorch_model.bin`, [`trocr_network`](@ref)), its tokens
(`decoder-roberta-v3/tokenizer.json`, a character or a piece of a word each) and its beam search
(`generation_config.json`: 4 beams, texts of 100 tokens at most, a length penalty of 2, no 3 tokens written twice);
its lines cut and read as NDLkotenOCR reads them (`reading = :ndlkotenocr`, [`TrOCRRecogniser`](@ref)). Its origin
(label, language and reference, those of its archive in `MODELS`) is in its metadata, as its folder is not the archive
whose checksum `MODELS` holds; of a model fine-tuned and saved by Seshat ([`save_model`](@ref)), the origin its
configuration keeps (`seshat`).
"""
function load_ndlkotenocr(folder::AbstractString; metadata::AbstractDict = Dict{String, Any}())
	model_folder = joinpath(folder, "kotenseki-trocr-honkoku-ver2")
	isdir(model_folder) || error("$(folder) is not NDLkotenOCR's folder model-ver2: it has no kotenseki-trocr-honkoku-ver2.")
	g = JSON.parse(read(joinpath(model_folder, "generation_config.json"), String))
	network = trocr_network(model_folder; start = Int(g["decoder_start_token_id"]))
	tokens, special = trocr_tokens(joinpath(folder, "decoder-roberta-v3", "tokenizer.json"))
	# the outputs that no token of the tokenizer has, written as nothing, as transformers decodes a token it lacks
	outputs = length(network.output_bias)
	if length(tokens) < outputs
		append!(tokens, [UInt8[] for _ in length(tokens) + 1:outputs])
		append!(special, trues(outputs - length(special)))
	end
	generation = (beams = Int(g["num_beams"]), length_penalty = Float64(g["length_penalty"]), no_repeat = Int(g["no_repeat_ngram_size"]),
		max_length = Int(g["max_length"]), early_stopping = g["early_stopping"])
	published = MODELS[:ndlkotenocr_archive]
	# where a model fine-tuned by Seshat comes from, kept in its configuration; else the published archive's
	own = get(JSON.parsefile(joinpath(model_folder, "config.json")), "seshat", nothing)
	origin = own isa AbstractDict && haskey(own, "origin") ? Dict{String, Any}("seshat" => own["origin"]) :
		Dict{String, Any}("seshat" => Dict{String, Any}("label" => published.label, "languages" => published.languages,
			"training_data" => published.training_data, "references" => copy(published.references)))
	TrOCRRecogniser(network, tokens, special, generation, :ndlkotenocr, merge(origin, Dict{String, Any}(metadata)), abspath(model_folder),
		(metaspace = false, clean_up = true))
end

# A TrOCR model reads single words when its metadata says so, as load_trocr marks Gujarati OCR
reads_words(model::TrOCRRecogniser) = get(model.metadata, "reads", "") == "words"

"""
The settings of the published TrOCR model in `folder`, known by the checksum of its `config.json`, as `load_trocr`'s
keywords: Gujarati OCR read by the greedy search of its model card, 64 tokens at most after the starting one, word by
word ([`reads_words`](@ref)); ru-trocr-1700s from the token 0, by the beam search of its `generation_config.json`,
which its model card's `generate` follows (4 beams, early stopping, 256 tokens at most, a length penalty of 1 and no
n-gram kept from repeating); cyrillic-htr-model from the token 0, by the beam search of its generation configuration (4 beams,
a length penalty of 2, no 3 tokens written twice, early stopping, 128 tokens at most); cyrillic-large-handwritten from
the token 1, by the greedy search of its generation configuration, 128 tokens at most; of a model saved by Seshat
([`save_model`](@ref)), the token and the origin its configuration keeps (`seshat`), its beam search read from the
configuration as for any model; none for another model.
"""
function published_trocr(folder::AbstractString)
	config = joinpath(folder, "config.json")
	isfile(config) || return NamedTuple()
	# a model saved by Seshat: the token its texts start from and where it comes from, in its configuration
	own = get(JSON.parsefile(config), "seshat", nothing)
	own isa AbstractDict && return (start = Int(own["decoder_start_token_id"]),
		metadata = Dict{String, Any}(key => own[k] for (k, key) in (("origin", "seshat"), ("reads", "reads")) if haskey(own, k)))
	sha = bytes2hex(open(SHA.sha256, config))
	sha == MODELS[:gujarati_ocr_config].sha256 &&
		return (generation = (beams = 1, length_penalty = 1.0, no_repeat = 0, max_length = 65, early_stopping = false),
			metadata = Dict{String, Any}("reads" => "words"))
	sha == MODELS[:ru_trocr_1700s_config].sha256 &&
		return (start = 0, generation = (beams = 4, length_penalty = 1.0, no_repeat = 0, max_length = 256, early_stopping = true))
	sha == MODELS[:cyrillic_large_config].sha256 &&
		return (start = 1, generation = (beams = 1, length_penalty = 1.0, no_repeat = 0, max_length = 128, early_stopping = false))
	sha == MODELS[:cyrillic_htr_config].sha256 &&
		return (start = 0, generation = (beams = 4, length_penalty = 2.0, no_repeat = 3, max_length = 128, early_stopping = true))
	NamedTuple()
end

"""
Whether `folder` holds a TrOCR model, a `VisionEncoderDecoderModel` of transformers with its weights, in safetensors
(`model.safetensors`) or PyTorch's format (`pytorch_model.bin`), and its tokenizer: its decoder TrOCR's, or a RoBERTa,
as cyrillic-large-handwritten's.
"""
function is_trocr_folder(folder::AbstractString)
	isdir(folder) && all(f -> isfile(joinpath(folder, f)), ("config.json", "tokenizer.json")) &&
		any(f -> isfile(joinpath(folder, f)), ("model.safetensors", "pytorch_model.bin")) || return false
	config = JSON.parse(read(joinpath(folder, "config.json"), String))
	get(config, "model_type", "") == "vision-encoder-decoder" && get(get(config, "decoder", Dict()), "model_type", "") in ("trocr", "roberta")
end

"""
Whether `folder` is NDLkotenOCR's folder `model-ver2`, with the files [`load_ndlkotenocr`](@ref) reads: the configuration,
beam search and weights of `kotenseki-trocr-honkoku-ver2` and the tokenizer of `decoder-roberta-v3`.
"""
is_ndlkotenocr_folder(folder::AbstractString) = isdir(folder) && all(f -> isfile(joinpath(folder, f)),
	(joinpath("kotenseki-trocr-honkoku-ver2", "config.json"), joinpath("kotenseki-trocr-honkoku-ver2", "generation_config.json"),
	joinpath("kotenseki-trocr-honkoku-ver2", "pytorch_model.bin"), joinpath("decoder-roberta-v3", "tokenizer.json")))

"""
The line image `image` (bands, width, height), of numbers from 0 to 255, as transformers' image processor of PIL
prepares it for `network` (width, height, 3): scaled to the network's `width` by `height` by Pillow's filter of the
network (bilinear, to TrOCR's square), in red, green and blue, a grey image's band in all three, each x times 1/255 in
`Float64`, then in `Float32` (x - mean) / std, the network's of its band (0.5 and 0.5 for TrOCR).
"""
function trocr_input(network::TrOCRNetwork, image::AbstractArray{<:Real, 3})
	bands = size(image, 1)
	x = Array{Float32}(undef, network.width, network.height, 3)
	for band in 1:3
		scaled = resize(UInt8.(image[min(band, bands), :, :]), network.width, network.height; filter = network.filter)
		x[:, :, band] = (Float32.(scaled .* 0.00392156862745098) .- network.mean[band]) ./ network.std[band]
	end
	x
end

"""
The softmax of each column of `s`, in place: by a loop on the CPU, by reductions and
broadcasts on a device ([`softmax_columns!`](@ref)).
"""
function trocr_softmax!(s::AbstractMatrix)
	host_array(s) || return softmax_columns!(s)
	@inbounds for j in axes(s, 2)
		column = view(s, :, j)
		m = maximum(column)
		total = 0.0f0
		@simd for i in eachindex(column)
			e = exp(column[i] - m)
			column[i] = e
			total += e
		end
		scale = 1.0f0 / total
		@simd for i in eachindex(column)
			column[i] *= scale
		end
	end
	s
end

"""
	softmax_columns!(s, f = exp)

The softmax of each column of `s` (keys, queries), in place, its exponentials by `f`: the column's maximum taken off,
then each value's exponential times the inverse of their sum. Reductions and broadcasts, on any device; a key hidden
by -Inf has a probability of 0 with `exp`.
"""
function softmax_columns!(s::AbstractMatrix, f = exp)
	m = maximum(s; dims = 1)
	s .= f.(s .- m)
	s .*= inv.(sum(s; dims = 1))
end

"""
	hide_later_keys!(s, first)

The scores `s` (keys, queries) of the keys after `first + j` set to -Inf for query `j`, as a causal attention hides
them: by a broadcast over the places, on any device.
"""
hide_later_keys!(s::AbstractMatrix, first::Int) =
	(s .= ifelse.(reshape(1:size(s, 1), :, 1) .> first .+ reshape(1:size(s, 2), 1, :), -Inf32, s))

"""
	softmax_backward!(dP, P, scale = 1)

The gradient of the scores of a softmax over each column from `dP`, that of its probabilities `P`, in place:
`P (dP - Σ P dP) scale` in each column, by a reduction and a broadcast, on any device.
"""
softmax_backward!(dP::AbstractMatrix, P::AbstractMatrix, scale = 1.0f0) = (dP .= P .* (dP .- sum(P .* dP; dims = 1)) .* scale)

"""
The GELU of TrOCR, `x / 2 (1 + erf(x / √2))`, of each element of `y`, in place: by a loop on the CPU and a broadcast
of [`trocr_gelu`](@ref) on a device.
"""
function trocr_gelu!(y::AbstractArray)
	host_array(y) || return (y .= trocr_gelu.(y))
	@inbounds @simd for i in eachindex(y)
		v = y[i]
		y[i] = v * 0.5f0 * (1.0f0 + SpecialFunctions.erf(v * 0.70710677f0))
	end
	y
end

"""The GELU of TrOCR of `v`, `v / 2 (1 + erf(v / √2))`."""
@inline trocr_gelu(v) = v * 0.5f0 * (1.0f0 + SpecialFunctions.erf(v * 0.70710677f0))

"""
The arrays of `trocr_encode` for up to `lines` lines: made once for the lines of a page, of which each group of lines
takes the first columns. They are of the kind of the network's weights (`M`); the attention's scores (`scores`, keys by
queries) are those of each head in turn.
"""
struct TrOCREncoderBuffers{M <: AbstractMatrix}
	patches::M
	embedded::M
	h::M
	normed::M
	q::M
	k::M
	v::M
	heads::M
	projected::M
	hidden::M
	scores::M
end

function TrOCREncoderBuffers(network::TrOCRNetwork, lines::Int)
	p = network.patch
	patches = (network.height ÷ p) * (network.width ÷ p)
	places = vit_places(network)
	width = size(network.patch_weight, 1)
	like = network.patch_weight
	wide() = similar(like, width, places * lines)
	TrOCREncoderBuffers(similar(like, p * p * 3, patches * lines), similar(like, width, patches * lines),
		wide(), wide(), wide(), wide(), wide(), wide(), wide(),
		similar(like, vit_first_width(first(network.blocks)), places * lines),
		similar(like, places, places))
end

"""
The images `xs`, each (width, height, 3) as `trocr_input` prepares it, encoded by the Vision Transformer of `network`
together: each line's places (the `cls` token then the patches) side by side in one matrix, so that each product of the
encoder's weights is one for all the lines, and attention within each line. Returns each line's encoding (width, places),
columns of `buffers.normed`, which the next encoding with the same `buffers` writes over.
"""
function trocr_encode(network::TrOCRNetwork, xs::AbstractVector{<:AbstractArray{<:Real, 3}};
		buffers::TrOCREncoderBuffers = TrOCREncoderBuffers(network, length(xs)),
		rope = network.rope === nothing ? nothing : (network.rope.cos, network.rope.sin))
	vit_forward(network, xs; buffers, rope)
end

"""The image `x` (width, height, 3), as `trocr_input` prepares it, encoded by the Vision Transformer of `network` (width, places)."""
trocr_encode(network::TrOCRNetwork, x::AbstractArray{<:Real, 3}) = copy(only(trocr_encode(network, [x])))

"""`weight * x .+ bias`, written into `y`."""
function project!(y::AbstractMatrix, weight::AbstractMatrix, bias::AbstractVector, x::AbstractMatrix)
	LinearAlgebra.mul!(y, weight, x)
	y .+= bias
end

"""
The keys and values the decoder's layers have computed of one line: of the tokens written so far, for each beam
(`text`, a [`KeyValueCache`](@ref) of the decoder's width); and of the line's image (`memory`), for each layer. They are
of the kind of the network's weights (`A` and `M`).
"""
struct TrOCRCache{A <: AbstractArray{<:Any, 3}, M <: AbstractMatrix}
	text::KeyValueCache{A}
	memory::Vector{NTuple{2, M}}
end

"""The type of the caches of the lines `network` reads ([`TrOCRCache`](@ref)), its arrays of the kind of the network's weights."""
trocr_cache_type(network::TrOCRNetwork) = TrOCRCache{typeof(similar(network.embedding, 0, 0, 0)), typeof(similar(network.embedding, 0, 0))}

"""The cache of a line encoded as `encoded`, with room for `tokens` tokens of each of `beams` beams at first."""
function TrOCRCache(network::TrOCRNetwork, encoded::AbstractMatrix, tokens::Int, beams::Int)
	width = size(network.embedding, 1)
	encoded = bridged(network, as_kind_of(network.embedding, encoded))
	product(weight, bias) = project!(similar(encoded, size(weight, 1), size(encoded, 2)), weight, bias, encoded)
	memory = [(product(l.cross_attention.k_weight, l.cross_attention.k_bias), product(l.cross_attention.v_weight, l.cross_attention.v_bias))
		for l in network.layers]
	TrOCRCache(KeyValueCache(network.embedding, length(network.layers), width, tokens, beams), memory)
end

"""
`cache` made the cache of another line, encoded as `encoded`: the keys and values of its image written over those of the
line before; the keys and values of the tokens are written over as the new line's text is written.
"""
function renew!(cache::TrOCRCache, network::TrOCRNetwork, encoded::AbstractMatrix)
	cache.text.length = 0
	encoded = bridged(network, as_kind_of(network.embedding, encoded))
	for (l, layer) in enumerate(network.layers)
		keys, values = cache.memory[l]
		project!(keys, layer.cross_attention.k_weight, layer.cross_attention.k_bias, encoded)
		project!(values, layer.cross_attention.v_weight, layer.cross_attention.v_bias, encoded)
	end
	cache
end

"""
	TrOCRGroupCache(network, lines, beams, places, image_places)

The caches of a group of `lines` lines read together on a device, in one array for all of them, so that each step
attends with every line, beam and head at once ([`device_attention!`](@ref)): of each layer `l`, `keys[l]` and
`values[l]` (width, `places` at first, more as the texts grow, beams × lines), those of the tokens written, of the first
`length` places, the beams of
each line together, line after line; and `memory_keys[l]` and `memory_values[l]` (width, `image_places`, lines), those
of the images. `order` is the beam each column takes its cache from after the step, and `spare`, of the size of
`keys[l]`, the array the beams are gathered into ([`reorder!`](@ref)). Made of zeros of the kind of the network's
weights.
"""
mutable struct TrOCRGroupCache{A <: AbstractArray{<:Any, 3}}
	keys::Vector{A}
	values::Vector{A}
	memory_keys::Vector{A}
	memory_values::Vector{A}
	spare::A
	order::Vector{Int}
	length::Int
end

function TrOCRGroupCache(network::TrOCRNetwork, lines::Int, beams::Int, places::Int, image_places::Int)
	like, layers = network.embedding, length(network.layers)
	width = size(like, 1)
	room() = zeros_like(like, width, places, beams * lines)
	image() = zeros_like(like, width, image_places, lines)
	TrOCRGroupCache([room() for _ in 1:layers], [room() for _ in 1:layers], [image() for _ in 1:layers], [image() for _ in 1:layers],
		room(), collect(1:beams * lines), 0)
end

"""`group` made the caches of the lines encoded as `encodings`, one for each of its lines: the keys and values of their images written."""
function renew!(group::TrOCRGroupCache, network::TrOCRNetwork, encodings::AbstractVector{<:AbstractMatrix})
	group.length = 0
	group.order .= eachindex(group.order)
	for (k, encoded) in enumerate(encodings)
		encoded = bridged(network, as_kind_of(network.embedding, encoded))
		for (l, layer) in enumerate(network.layers)
			project!(view(group.memory_keys[l], :, :, k), layer.cross_attention.k_weight, layer.cross_attention.k_bias, encoded)
			project!(view(group.memory_values[l], :, :, k), layer.cross_attention.v_weight, layer.cross_attention.v_bias, encoded)
		end
	end
	group
end

"""
The caches of each column of `group` taken from the column `group.order` names, the places written of each array of keys
or values copied into `spare`, which then takes the place of the array copied, which becomes the spare; nothing when
each column continues itself. `order` is then each column again.
"""
function reorder!(group::TrOCRGroupCache)
	group.order == eachindex(group.order) && return group
	# the places written alone, each column's a block of its own, copied as one: those after them are written before a
	# step reads them; on a device as fast as a kernel of the copies, 30 times as fast as a gather by an array of indices
	rows, room = size(first(group.keys), 1), size(first(group.keys), 2)
	block = rows * group.length
	for arrays in (group.keys, group.values), l in eachindex(arrays)
		for (c, f) in enumerate(group.order)
			copyto!(group.spare, (c - 1) * rows * room + 1, arrays[l], (f - 1) * rows * room + 1, block)
		end
		arrays[l], group.spare = group.spare, arrays[l]
	end
	group.order .= eachindex(group.order)
	group
end

"""
Room in `group` for `places` places of every column, the device's `decoder_growth` times as many ([`device_tuning`](@ref))
when it has too few, the places written copied: as
on the CPU ([`make_room!`](@ref) of a cache), the attention of each step then reads the places of the text so far, not
those of the longest text, and a reorder copies as few.
"""
function make_room!(group::TrOCRGroupCache, places::Int)
	rows, room, columns = size(first(group.keys))
	room >= places && return group
	longer = max(places, device_tuning(group.spare).decoder_growth * room)
	written = 1:group.length
	for arrays in (group.keys, group.values), l in eachindex(arrays)
		grown = zeros_like(arrays[l], rows, longer, columns)
		view(grown, :, written, :) .= view(arrays[l], :, written, :)
		arrays[l] = grown
	end
	group.spare = zeros_like(group.spare, rows, longer, columns)
	group
end

# The lines of caches, and the beam search's bookkeeping, alike for a vector of caches, one for each line, and a group's
line_count(caches::AbstractVector) = length(caches)
line_count(group::TrOCRGroupCache) = size(first(group.memory_keys), 3)
# the caches of the lines `stepped`; a group steps all its lines
stepped_caches(caches::AbstractVector, stepped) = view(caches, stepped)
stepped_caches(group::TrOCRGroupCache, stepped) = group
# line `i`'s beams to take their caches from its beams `from`: at once for a cache of its own; for a group's, once all its
# lines are searched (`apply_reorder!`)
reorder_line!(caches::AbstractVector, i::Int, from::AbstractVector{Int}, places::Int) = reorder!(caches[i].text, from, places)
function reorder_line!(group::TrOCRGroupCache, i::Int, from::AbstractVector{Int}, ::Int)
	beams = length(from)
	view(group.order, (i - 1) * beams + 1:i * beams) .= (i - 1) * beams .+ from
	group
end
apply_reorder!(::AbstractVector) = nothing
apply_reorder!(group::TrOCRGroupCache) = reorder!(group)

"""
The encoding `encoded` as the decoder's attention to the image takes it: through the layer from the encoder's width to
the decoder's (`enc_to_dec_proj`) when the network has one, else as it is.
"""
bridged(network::TrOCRNetwork, encoded::AbstractMatrix) = network.bridge === nothing ? encoded :
	project!(similar(network.bridge[1], size(network.bridge[1], 1), size(encoded, 2)), network.bridge[1], network.bridge[2], encoded)

"""
The arrays of `trocr_step!` for up to `columns` beams, of lines `beams` beams each, encoded in `places` places, and texts of
up to `tokens` tokens: made once for the steps of a group of lines, of which each step takes the first columns. The
scores of the attention to the tokens (`self_scores`, of a beam) and to the image (`cross_scores`, places by beams) are
those of each head in turn.
"""
struct TrOCRBuffers{M <: AbstractMatrix, V <: AbstractVector}
	x::M
	keys::M
	values::M
	queries::M
	heads::M
	projected::M
	hidden::M
	logits::M
	self_scores::V
	cross_scores::M
end

function TrOCRBuffers(network::TrOCRNetwork, columns::Int, beams::Int, places::Int, tokens::Int)
	width = size(network.embedding, 1)
	like = network.embedding
	matrix(rows) = similar(like, rows, columns)
	TrOCRBuffers(matrix(width), matrix(width), matrix(width), matrix(width), matrix(width), matrix(width),
		matrix(size(first(network.layers).fc1_weight, 1)), matrix(length(network.output_bias)),
		similar(like, tokens), similar(like, places, beams))
end

"""
The outputs of the decoder of `network` (tokens, columns) for the tokens `tokens`, one for each beam of each line, the
`beams` beams of line `i` together in its columns, at `position` (from 0, the starting token's), given the tokens before
them in `caches[i]`, to which their keys and values are added. Each product of the decoder's weights is one for all the
columns, so that the weights are read once for all the lines; each line attends to its own tokens and image. The arrays are the first columns of those of `buffers`, the outputs too.
"""
function trocr_step!(caches::AbstractVector{<:TrOCRCache}, network::TrOCRNetwork, tokens::AbstractVector{Int}, position::Int, beams::Int;
		buffers::TrOCRBuffers = TrOCRBuffers(network, length(tokens), beams, size(first(caches[1].memory)[1], 2), position + 1))
	# a token of RoBERTa's padding index at its padding position, as RoBERTa numbers it
	places = [t == network.padding_token ? network.padding_token + 1 : position + positions_offset(network) for t in tokens]
	for cache in caches
		make_room!(cache.text, position + 1)
		cache.text.length = position + 1
	end
	columns(i) = (i - 1) * beams + 1:i * beams
	# on the CPU, the keys and values of the tokens written; on a device, all the cache's places, those not written
	# hidden, so that each step's arrays are of one shape ([`cache_room`](@ref))
	seen = host_array(buffers.x) ? position + 1 : size(first(caches).text.keys[1], 2)
	size_head = size(buffers.x, 1) ÷ first(network.layers).self_attention.heads
	room = length(buffers.self_scores) >= seen ? buffers.self_scores : similar(buffers.self_scores, seen)
	self_scores = reshape(view(room, 1:seen), seen, 1)
	# each beam's token attends to those before it in its cache, its keys and values written there first
	function attend_tokens!(heads, q, keys, values, l)
		a = network.layers[l].self_attention
		for i in eachindex(caches)
			text = caches[i].text
			text.keys[l][:, position + 1, :] = view(keys, :, columns(i))
			text.values[l][:, position + 1, :] = view(values, :, columns(i))
			# on a device, the line's beams and heads at once, each beam to its own keys
			if !host_array(heads)
				device_attention!(view(heads, :, columns(i)), view(q, :, columns(i)), text.keys[l], text.values[l], a.heads, size_head;
					visible = position + 1)
				continue
			end
			for (b, column) in enumerate(columns(i))
				# the places of a cache of fixed size not yet written hidden: the query, the last written, sees those before it
				grouped_attention!(view(heads, :, column:column), view(q, :, column:column), view(text.keys[l], :, 1:seen, b),
					view(text.values[l], :, 1:seen, b), a.heads, a.heads, size_head; causal = seen > position + 1, first = position,
					scores = self_scores)
			end
		end
	end
	# each line's beams attend to its image, its keys and values those of its cache
	function attend_image!(heads, q, l)
		c = network.layers[l].cross_attention
		for i in eachindex(caches)
			memory_keys, memory_values = caches[i].memory[l]
			host_array(heads) || (device_attention!(view(heads, :, columns(i)), view(q, :, columns(i)), memory_keys, memory_values, c.heads,
				size_head); continue)
			grouped_attention!(view(heads, :, columns(i)), view(q, :, columns(i)), memory_keys, memory_values, c.heads, c.heads, size_head;
				scores = buffers.cross_scores)
		end
	end
	trocr_decoder_forward(network, tokens, places, attend_tokens!, attend_image!; buffers)
end

# A step of the lines of a group on a device: the keys and values of every column written at once, and every line's beams
# and heads attending at once, to their own tokens and to their own image
function trocr_step!(group::TrOCRGroupCache, network::TrOCRNetwork, tokens::AbstractVector{Int}, position::Int, beams::Int;
		buffers::TrOCRBuffers)
	places = [t == network.padding_token ? network.padding_token + 1 : position + positions_offset(network) for t in tokens]
	make_room!(group, position + 1)
	group.length = position + 1
	size_head = size(buffers.x, 1) ÷ first(network.layers).self_attention.heads
	function attend_tokens!(heads, q, keys, values, l)
		view(group.keys[l], :, position + 1, :) .= keys
		view(group.values[l], :, position + 1, :) .= values
		device_attention!(heads, q, group.keys[l], group.values[l], network.layers[l].self_attention.heads, size_head;
			visible = position + 1)
	end
	attend_image!(heads, q, l) =
		device_attention!(heads, q, group.memory_keys[l], group.memory_values[l], network.layers[l].cross_attention.heads, size_head)
	trocr_decoder_forward(network, tokens, places, attend_tokens!, attend_image!; buffers)
end

"""
	trocr_decoder_forward(network, tokens, places, attend_tokens!, attend_image!; buffers = nothing, workspace = nothing,
		seed = nothing, p = 0) -> logits, or (logits, saved)

The decoder of `network` and its head on `tokens`, each at its column of the positions (`places`), the forward pass of
reading and of training: the logits (vocabulary, tokens). Layer `l` attends to the tokens by `attend_tokens!(heads, q,
k, v, l)` and to the image by `attend_image!(heads, q, l)`, which returns the image's keys and values: in reading, to
the tokens of a cache and the image's keys and values it holds ([`trocr_step!`](@ref)); in training, to the tokens of
each line before each and to the image's keys and values computed again. In reading, given `buffers`
([`TrOCRBuffers`](@ref)): nothing kept, each part's output written over its input. In training, in the arrays of
`workspace`, with the dropout of `p` drawn from `seed` (none without one) as transformers' `TrOCRDecoder` drops, after
the normalisation of the embeddings, after each attention and after the feed-forward layer, each before it is added to
its input; and what the backward pass reads kept (`saved`): of each layer its input `x`, the queries, keys, values and
heads' outputs of its attentions, the outputs, normalised values and inverse deviations of its normalisations, the
input of its GELU (`hidden`) and the site of its dropout; those of the embeddings' normalisation; of RoBERTa's head,
its input (`last_hidden`), the input of its GELU and its normalisation's; and the state the output layer reads (`x`).
"""
function trocr_decoder_forward(network::TrOCRNetwork, tokens::AbstractVector{Int}, places::AbstractVector{Int},
		attend_tokens!, attend_image!; buffers = nothing, workspace = nothing, seed = nothing, p::Float32 = 0.0f0)
	save = buffers === nothing
	columns = length(tokens)
	width, hidden_width = size(network.embedding, 1), size(first(network.layers).fc1_weight, 1)
	buffer(name) = view(getfield(buffers, name), :, 1:columns)
	# training: an array kept for the backward pass, or one passed on (`i`); reading: the first columns of a buffer
	kept(name) = save ? kept_array(workspace, (width, columns)) : buffer(name)
	passed(i, name) = save ? passed_array(workspace, i, (width, columns)) : buffer(name)
	# training: the output of a part kept; reading: written over its input, the running state
	output(x) = save ? kept_array(workspace, (width, columns)) : x
	# the normalisation `norm` of `s` into `y`, and, kept for the backward pass, its normalised values and inverse deviations
	function normalised!(y, norm, s)
		save || (layer_norm!(y, norm, s); return nothing, nothing)
		normed = kept_array(workspace, (width, columns))
		_, _, inverse = layer_norm_forward(norm, s; out = y, normed)
		normed, inverse
	end
	x0 = passed(1, :x)
	for (j, (t, place)) in enumerate(zip(tokens, places))
		if isempty(network.token_type)
			view(x0, :, j) .= view(network.embedding, :, t + 1) .+ view(network.positions, :, place)
		else
			view(x0, :, j) .= view(network.embedding, :, t + 1) .+ network.token_type .+ view(network.positions, :, place)
		end
	end
	x = output(x0)
	normed0, inverse0 = normalised!(x, network.embedding_norm, x0)
	trocr_drop!(x, seed, p, TROCR_SITE)
	saved = save ? Vector{Any}(undef, length(network.layers)) : nothing
	for (i, layer) in enumerate(network.layers)
		a, c = layer.self_attention, layer.cross_attention
		site = TROCR_SITE + 10i
		# the attention of each token to those before it
		q1, k1, v1, a1 = kept(:queries), kept(:keys), kept(:values), kept(:heads)
		project!(q1, a.q_weight, a.q_bias, x)
		project!(k1, a.k_weight, a.k_bias, x)
		project!(v1, a.v_weight, a.v_bias, x)
		attend_tokens!(a1, q1, k1, v1, i)
		s = trocr_drop!(project!(passed(1, :projected), a.out_weight, a.out_bias, a1), seed, p, site + 1)
		s .+= x
		y1 = output(x)
		normed1, inverse1 = normalised!(y1, layer.self_norm, s)
		# the attention to the image
		q2, a2 = kept(:queries), kept(:heads)
		project!(q2, c.q_weight, c.q_bias, y1)
		image = attend_image!(a2, q2, i)
		s = trocr_drop!(project!(passed(1, :projected), c.out_weight, c.out_bias, a2), seed, p, site + 2)
		s .+= y1
		y2 = output(y1)
		normed2, inverse2 = normalised!(y2, layer.cross_norm, s)
		# the feed-forward layer, its GELU in place in reading, into an array of its own in training, its input kept
		hidden = project!(save ? kept_array(workspace, (hidden_width, columns)) : buffer(:hidden), layer.fc1_weight, layer.fc1_bias, y2)
		activated = trocr_gelu!(save ? copyto!(passed_array(workspace, 2, (hidden_width, columns)), hidden) : hidden)
		s = trocr_drop!(project!(passed(1, :projected), layer.fc2_weight, layer.fc2_bias, activated), seed, p, site + 3)
		s .+= y2
		y3 = output(y2)
		normed3, inverse3 = normalised!(y3, layer.final_norm, s)
		save && (saved[i] = (x = x, q1 = q1, k1 = k1, v1 = v1, a1 = a1, normed1 = normed1, inverse1 = inverse1, y1 = y1, q2 = q2,
			k2 = image[1], v2 = image[2], a2 = a2, normed2 = normed2, inverse2 = inverse2, y2 = y2, hidden = hidden, normed3 = normed3,
			inverse3 = inverse3, site = site))
		x = y3
	end
	# RoBERTa's head before the output layer: dense, GELU, normalisation; the dropout does not reach it
	last_hidden = x
	head_hidden = head_normed = head_inverse = nothing
	if network.head !== nothing
		weight, bias, norm = network.head
		head_hidden = project!(save ? kept_array(workspace, (width, columns)) : buffer(:projected), weight, bias, x)
		activated = trocr_gelu!(save ? copyto!(passed_array(workspace, 2, (width, columns)), head_hidden) : head_hidden)
		x = output(x)
		head_normed, head_inverse = normalised!(x, norm, activated)
	end
	logits = project!(save ? passed_array(workspace, 1, (size(network.output_weight, 1), columns)) : buffer(:logits),
		network.output_weight, network.output_bias, x)
	save || return logits
	logits, (layers = saved, normed0 = normed0, inverse0 = inverse0, last_hidden = last_hidden, head_hidden = head_hidden,
		head_normed = head_normed, head_inverse = head_inverse, x = x)
end

"""
The column of the decoder's positions of the token at `position` (from 0) less `position`: TrOCR's from the third row,
RoBERTa's from the row after its padding index.
"""
positions_offset(network::TrOCRNetwork) = network.padding_token >= 0 ? network.padding_token + 2 : 3

"""`trocr_step!` of one line, its beams the columns of `tokens`."""
trocr_step!(cache::TrOCRCache, network::TrOCRNetwork, tokens::AbstractVector{Int}, position::Int) =
	trocr_step!([cache], network, tokens, position, length(tokens))

"""
PyTorch's `log_softmax` of the column `x`, written into `y`: x less its greatest value, less the logarithm of the sum of
the exponentials.
"""
function log_softmax!(y::AbstractVector{Float32}, x::AbstractVector{Float32})
	y .= x .- maximum(x)
	y .= y .- log(sum(exp, y))
end

"""
The tokens that may not follow `tokens`, a text written so far, so that no n-gram of `n` tokens is written twice, as
transformers' `NoRepeatNGramLogitsProcessor` bans them: those that followed its last `n - 1` tokens before.
"""
function banned_tokens(tokens::AbstractVector{Int}, n::Int)
	len = length(tokens)
	(n <= 0 || len + 1 < n) && return Int[]
	prefix = view(tokens, len - n + 2:len)
	[tokens[i + n - 1] for i in 1:len - n + 1 if view(tokens, i:i + n - 2) == prefix]
end

"""
The beam search of one line, as transformers 5.8.1's `_beam_search` runs it for one image: the texts running, each
beam's tokens (`running`, places, beams), the log-probability of each token when it was written and the beam's score;
the texts finished, with theirs; whether a running text may still beat the finished ones (`unsatisfied`); the place of
the last token written (`current`); whether the search is over (`done`); and the arrays of `advance!` (tokens, beams).
"""
mutable struct TrOCRSearch
	running::Matrix{Int}
	running_logp::Matrix{Float32}
	running_scores::Vector{Float32}
	sequences::Matrix{Int}
	sequences_logp::Matrix{Float32}
	scores::Vector{Float32}
	finished::BitVector
	unsatisfied::Bool
	current::Int
	done::Bool
	raw::Matrix{Float32}
	processed::Matrix{Float32}
end

function TrOCRSearch(network::TrOCRNetwork, generation::NamedTuple)
	B, max_length = generation.beams, generation.max_length
	running = fill(network.pad, max_length, B)
	running[1, :] .= network.start
	running_logp = zeros(Float32, max_length, B)
	TrOCRSearch(running, running_logp, Float32[0; fill(-1.0f9, B - 1)], copy(running), copy(running_logp), fill(-1.0f9, B),
		falses(B), true, 1, false, Matrix{Float32}(undef, length(network.output_bias), B), Matrix{Float32}(undef, length(network.output_bias), B))
end

"""
One step of the beam search `s`, by `generation`, given `logits` (tokens, beams), the outputs of the decoder for the
last token of each beam: the log-probabilities of each beam's next token, those of banned n-grams -Inf, added to the
beam's score; the `2 beams` best continuations, of which those that end the text (or reach `max_length`) among the
first `beams` are scored and kept among the finished texts, the `beams` best of the others going on; the search over
once no running text can beat the finished ones, `beams` texts are finished, or every continuation ends. Returns the
beam each running text continues, by which its cache is reordered.
"""
function advance!(s::TrOCRSearch, logits::AbstractMatrix{Float32}, network::TrOCRNetwork, generation::NamedTuple)
	B, max_length = generation.beams, generation.max_length
	B == 1 && return advance_greedy!(s, logits, network, generation)
	lp, early = generation.length_penalty, generation.early_stopping
	K = 2B
	V = length(network.output_bias)
	current = s.current
	raw, processed = s.raw, s.processed
	for b in 1:B
		log_softmax!(view(raw, :, b), view(logits, :, b))
	end
	copyto!(processed, raw)
	for b in 1:B
		processed[banned_tokens(view(s.running, 1:current, b), generation.no_repeat) .+ 1, b] .= -Inf32
	end
	accumulated = vec(processed .= processed .+ transpose(s.running_scores))
	top = partialsortperm(accumulated, 1:K; rev = true)
	top_logp = accumulated[top]
	from = (top .- 1) .÷ V .+ 1
	token = (top .- 1) .% V
	top_sequences = s.running[:, from]
	top_sequences[current + 1, :] = token
	top_token_logp = s.running_logp[:, from]
	top_token_logp[current + 1, :] = [raw[token[k] + 1, from[k]] for k in 1:K]
	hits = (token .== network.eos) .| (current + 1 >= max_length)
	# the best continuations that do not end, which go on
	going = top_logp .+ Float32.(hits) .* -1.0f9
	next = partialsortperm(going, 1:B; rev = true)
	s.running = top_sequences[:, next]
	s.running_logp = top_token_logp[:, next]
	s.running_scores = going[next]
	# the continuations that end among the first B, scored by their length, kept among the finished
	ended = hits .& (1:K .<= B)
	normalised = top_logp .* (1.0f0 / Float32(Float64(current)^lp))
	normalised .+= Float32(all(s.finished) && early) * -1.0f9
	normalised .+= Float32(!s.unsatisfied) * -1.0f9
	normalised .+= Float32.(.!ended) .* -1.0f9
	merged = [s.scores; normalised]
	best = partialsortperm(merged, 1:B; rev = true)
	merged_sequences = hcat(s.sequences, top_sequences)
	merged_logp = hcat(s.sequences_logp, top_token_logp)
	merged_finished = [s.finished; ended]
	s.sequences, s.sequences_logp, s.scores, s.finished = merged_sequences[:, best], merged_logp[:, best], merged[best], merged_finished[best]
	s.current = current + 1
	length_best = generation.early_stopping == "never" && lp > 0 ? max_length - 1 : s.current - 1
	best_running = s.running_scores[1] * (1.0f0 / Float32(Float64(length_best)^lp))
	worst = [s.finished[b] ? minimum(s.scores) : -1.0f9 for b in 1:B]
	s.unsatisfied = s.unsatisfied && any(best_running .> worst)
	s.done = !(s.unsatisfied && !(all(s.finished) && early) && !all(hits))
	from[next]
end

"""
One step of the search `s` of one beam, as transformers' greedy search (`_sample`, without sampling) takes it: the
most probable token after `logits`, those of banned n-grams left out, written; the text finished, and the search over,
at the end of the text or at `max_length` tokens. Returns the beam the text continues, the only one.
"""
function advance_greedy!(s::TrOCRSearch, logits::AbstractMatrix{Float32}, network::TrOCRNetwork, generation::NamedTuple)
	current = s.current
	raw, processed = view(s.raw, :, 1), view(s.processed, :, 1)
	log_softmax!(raw, view(logits, :, 1))
	copyto!(processed, raw)
	processed[banned_tokens(view(s.running, 1:current, 1), generation.no_repeat) .+ 1] .= -Inf32
	token = argmax(processed) - 1
	s.running[current + 1, 1] = token
	s.running_logp[current + 1, 1] = raw[token + 1]
	s.running_scores[1] += processed[token + 1]
	s.current = current + 1
	if token == network.eos || current + 1 >= generation.max_length
		s.sequences[:, 1] = view(s.running, :, 1)
		s.sequences_logp[:, 1] = view(s.running_logp, :, 1)
		s.scores[1], s.finished[1], s.done = s.running_scores[1], true, true
	end
	[1]
end

"""The tokens of the best finished text of the search `s` after the starting one, its end included, and the log-probability of each when it was written."""
function best_text(s::TrOCRSearch, network::TrOCRNetwork, generation::NamedTuple)
	stop = something(findnext(==(network.eos), view(s.sequences, :, 1), 2), generation.max_length)
	s.sequences[2:stop, 1], s.sequences_logp[2:stop, 1]
end

"""
The tokens of the text `network` writes for each of the line images it encoded as `encodings` (width, places), by the
beam search `generation` of each line ([`advance!`](@ref)), the lines decoded together, a step at a time, until the
search of each is over: at each step, one `trocr_step!` for the beams of every line still searching. Returns, for each
line, the tokens of its best text after the starting one, its end included, and the log-probability of each. The
encodings are moved to the decoder's arrays when the encoder is held on another device ([`as_kind_of`](@ref)).
"""
function trocr_generate_lines(network::TrOCRNetwork, encodings::AbstractVector{<:AbstractMatrix}, generation::NamedTuple)
	B = generation.beams
	caches = [TrOCRCache(network, encoded, cache_room(network.embedding, 32, generation.max_length), B) for encoded in encodings]
	buffers = TrOCRBuffers(network, length(encodings) * B, B, size(first(encodings), 2), generation.max_length)
	trocr_generate_lines!(caches, network, generation, buffers)
end

"""
`trocr_generate_lines` of the lines whose images are in `caches`, a cache for each, the arrays of the steps those of
`buffers`; of the first `lines` of them, those after them padding ([`padded_group`](@ref)), whose texts are not
searched. On the CPU each step is of the lines still searching; on a device, of all of them, a line whose search is
over given padding tokens, so that the steps' arrays keep one shape, and only the outputs of the lines still
searching come back.
"""
function trocr_generate_lines!(caches::Union{AbstractVector{<:TrOCRCache}, TrOCRGroupCache}, network::TrOCRNetwork, generation::NamedTuple,
		buffers::TrOCRBuffers; lines::Int = line_count(caches))
	B = generation.beams
	fixed = !host_array(network.embedding)
	searches = [TrOCRSearch(network, generation) for _ in 1:line_count(caches)]
	foreach(s -> s.done = true, view(searches, lines + 1:length(searches)))
	while true
		searching = findall(s -> !s.done, searches)
		isempty(searching) && break
		stepped = fixed ? eachindex(searches) : searching
		# the lines start together, so that the token of each is at the same place
		current = searches[first(searching)].current
		tokens = reduce(vcat, [searches[i].done ? fill(network.pad, B) : searches[i].running[current, :] for i in stepped])
		logits = trocr_step!(stepped_caches(caches, stepped), network, tokens, current - 1, B; buffers)
		logits = host_logits(logits, fixed ? reduce(vcat, [(i - 1) * B + 1:i * B for i in searching]) : axes(logits, 2))
		for (k, i) in enumerate(searching)
			from = advance!(searches[i], view(logits, :, (k - 1) * B + 1:k * B), network, generation)
			reorder_line!(caches, i, from, current)
		end
		apply_reorder!(caches)
	end
	[best_text(s, network, generation) for s in view(searches, 1:lines)]
end

"""
The outputs of a step of the decoder on the CPU, where the beam search runs: those of a device copied back, of the
`columns` of the live beams only, their time and bytes counted in [`transfers`](@ref); the CPU's as they are.
"""
function host_logits(logits::AbstractMatrix, columns::AbstractVector{Int} = axes(logits, 2))
	host_array(logits) && return logits
	seconds = @elapsed live = columns == axes(logits, 2) ? logits : logits[:, columns]
	seconds += @elapsed host = Array(live)
	count_transfer(seconds, live)
	host
end

"""
The tokens of the text `network` writes for the image it encoded as `encoded` (width, places), by the beam search
`generation` ([`trocr_generate_lines`](@ref) of one line): the tokens of the best text after the starting one, its end
included, and the log-probability of each when it was written.
"""
trocr_generate(network::TrOCRNetwork, encoded::AbstractMatrix, generation::NamedTuple) =
	only(trocr_generate_lines(network, [encoded], generation))

line_image(model::TrOCRRecogniser, cut::Array{UInt8, 3}) = size(cut, 2) == 0 || size(cut, 3) == 0 ? nothing : cut

network_input(model::TrOCRRecogniser, image::Array{UInt8, 3}) = Float32.(image)

"""
The line `line` of `image` as `model` reads it: the pixels of the box from the least to less than the greatest x and y
of its outline, cut to the page; as NDLkotenOCR cuts it (`reading = :ndlkotenocr`), less a tenth of its width (rounded
down) on each side, turned a quarter to the left (OpenCV's `ROTATE_90_COUNTERCLOCKWISE`), its bands blue, green, red.
"""
function line_cut(model::TrOCRRecogniser, image::Array{UInt8, 3}, line::TextLine)
	model.reading == :ndlkotenocr || return outline_box_cut(image, line)
	x0, x1, y0, y1 = outline_box(image, line)
	shift = (x1 - x0) ÷ 10
	bands = size(image, 1) == 3 ? [3, 2, 1] : collect(1:size(image, 1))
	reverse(permutedims(image[bands, x0 + shift + 1:x1 - shift, y0 + 1:y1], (1, 3, 2)); dims = 3)
end

"""
The tokens `model` writes for the line image `input` (bands, width, height), as a matrix (tokens, places): for each
token written, its probability in its row, the other rows 0, the end of the text included. The line is read whole, as
transformers reads it, however wide; `recognise` cuts a wide line into pieces ([`prepare_line`](@ref)).
"""
network_output(model::TrOCRRecogniser, input::Array{Float32, 3}) = only(network_outputs(model, [input]))

"""The lines read together by `network_outputs` of a TrOCR model: their decoders' caches of the image take 57 MB a line."""
const TROCR_LINES_TOGETHER = 8

"""
The widest piece of a line a TrOCR model reads, as a multiple of the line's height, the thickness of its outline: on
the Magna Carta, about 55 letters, as many as TRIDIS v2 reads well on the line of CREMMA Medieval LAT of the tests (1305
by 69 pixels, 50 letters), on which it was trained; pieces of 20 heights, about 95 letters, read it with twice the errors. TrOCR scales a line, whatever its shape, to its square: a line many times wider, as the lines of the Magna
Carta, nearly 7,000 pixels wide, leaves less than a pixel to a letter.
"""
const TROCR_PIECE_ASPECT = 12

"""The top and bottom of the outline `boundary` (x, y points, closed) at the abscissa `x`, or `nothing` where it does not reach."""
function outline_span(boundary::AbstractVector, x::Real)
	top, bottom = Inf, -Inf
	n = length(boundary)
	for k in 1:n
		(x1, y1), (x2, y2) = boundary[k], boundary[mod1(k + 1, n)]
		x1 == x2 && continue
		min(x1, x2) <= x <= max(x1, x2) || continue
		y = y1 + (y2 - y1) * (x - x1) / (x2 - x1)
		top, bottom = min(top, y), max(bottom, y)
	end
	top <= bottom ? (top, bottom) : nothing
end

"""
The boxes (x0, x1, y0, y1, from the least to less than the greatest x and y, as `line_cut`'s) of the pieces into which
the line `line` of `image` is cut, `nothing` for a line no wider than `aspect` times its height, the median thickness
of its outline: cut at the gaps of least ink, a quarter of its height wide, within a quarter of a piece of where cuts at
even steps would fall, so that a cut falls between words, the ink of a column counted within the outline; each box as
high as the outline over its own columns, so that a long line that slopes does not take in the lines above and below.
"""
function trocr_pieces(image::Array{UInt8, 3}, line::TextLine, aspect::Real)
	bands, page_width, page_height = size(image)
	xs = first.(line.boundary)
	x0, x1 = clamp(minimum(xs), 0, page_width), clamp(maximum(xs), 0, page_width)
	spans = [outline_span(line.boundary, x + 0.5) for x in x0:x1 - 1]
	thicknesses = sort([bottom - top for (top, bottom) in filter(!isnothing, spans)])
	isempty(thicknesses) && return nothing
	thickness = max(1.0, thicknesses[(length(thicknesses) + 1) ÷ 2])
	width = x1 - x0
	pieces = ceil(Int, width / (aspect * thickness))
	pieces <= 1 && return nothing
	rows(span) = span === nothing ? (1:0) : (clamp(floor(Int, span[1]), 0, page_height - 1) + 1):clamp(ceil(Int, span[2]), 1, page_height)
	ink = [(r = rows(span); isempty(r) ? 0.0 : 255 - sum(Float64, view(image, :, x0 + i, r)) / (bands * length(r))) for (i, span) in enumerate(spans)]
	gap = max(1, round(Int, thickness / 4))
	total = cumsum([0.0; ink])
	step = width / pieces
	reach = floor(Int, step / 4)
	cuts = [0]
	for k in 1:pieces - 1
		centre = round(Int, k * step)
		low, high = max(cuts[end] + 1, centre - reach), min(width - gap, centre + reach)
		low > high && (push!(cuts, centre); continue)
		start = low - 1 + argmin([total[x + gap] - total[x] for x in low:high])
		push!(cuts, start + gap ÷ 2)
	end
	push!(cuts, width)
	map(1:pieces) do k
		found = filter(!isnothing, spans[cuts[k] + 1:cuts[k + 1]])
		y0 = isempty(found) ? 0 : clamp(floor(Int, minimum(first, found)), 0, page_height)
		y1 = isempty(found) ? page_height : clamp(ceil(Int, maximum(last, found)), 0, page_height)
		(x0 + cuts[k], x0 + cuts[k + 1], y0, y1)
	end
end

"""
The line `line` of `image` prepared for `model` as for any model (`cut`, the line cut out, `input`, the network's input),
but, with `reading = :trocr`, a line wider than `piece_aspect` times its height cut into pieces ([`trocr_pieces`](@ref)),
`input` the input of each piece, read one after another by `network_outputs`; `piece_aspect = nothing` keeps the line
whole, as transformers reads it.
"""
function prepare_line(model::TrOCRRecogniser, image::Array{UInt8, 3}, line::TextLine; piece_aspect::Union{Nothing, Real} = TROCR_PIECE_ASPECT)
	prepared = invoke(prepare_line, Tuple{AbstractRecogniser, Array{UInt8, 3}, TextLine}, model, image, line)
	(prepared === nothing || model.reading != :trocr || piece_aspect === nothing) && return prepared
	boxes = trocr_pieces(image, line, piece_aspect)
	boxes === nothing && return prepared
	inputs = [network_input(model, image[:, x0 + 1:x1, y0 + 1:y1]) for (x0, x1, y0, y1) in boxes if x1 > x0 && y1 > y0]
	(; prepared.cut, input = inputs)
end

"""
The output of the pieces `parts` of a line read one after another: their columns in turn, with a column of the space
token (`space`, its row) between two pieces when neither has one there, so that the words at a cut stay apart.
"""
function join_pieces(model::TrOCRRecogniser, parts::AbstractVector{<:AbstractMatrix{Float32}}, space::Union{Nothing, Int})
	length(parts) == 1 && return only(parts)
	written(part) = [t - 1 for t in map(argmax, eachcol(part)) if !model.special[t]]
	columns = Matrix{Float32}[]
	before = Int[]
	for part in parts
		tokens = written(part)
		if space !== nothing && !isempty(before) && !isempty(tokens) && last(model.tokens[before[end] + 1]) != 0x20 &&
				first(model.tokens[tokens[1] + 1]) != 0x20
			column = zeros(Float32, size(part, 1), 1)
			column[space] = 1
			push!(columns, column)
		end
		push!(columns, part)
		append!(before, tokens)
	end
	reduce(hcat, columns)
end

"""
`network_output` of `model` on each of `inputs`, the lines of a page as `prepare_line` prepares them, on one thread: a
line cut into pieces (a vector of their inputs) read piece by piece, their texts joined with a space
([`join_pieces`](@ref)), `TROCR_LINES_TOGETHER` lines or pieces at a time ([`trocr_read_lines`](@ref)).
"""
function network_outputs(model::TrOCRRecogniser, inputs::AbstractVector)
	counts = [input isa AbstractVector ? length(input) : 1 for input in inputs]
	read = trocr_read_lines(model, [piece for input in inputs for piece in (input isa AbstractVector ? input : [input])])
	space = findfirst(==(UInt8[0x20]), model.tokens)
	outputs = Vector{Matrix{Float32}}(undef, length(inputs))
	k = 0
	for (i, count) in enumerate(counts)
		outputs[i] = join_pieces(model, read[k + 1:k + count], space)
		k += count
	end
	outputs
end

"""
`network_output` of `model` on each of `inputs`, lines or pieces of lines, each read whole, on one thread,
`TROCR_LINES_TOGETHER` at a time: encoded together ([`trocr_encode`](@ref)), then decoded together
([`trocr_generate_lines`](@ref)), so that each product of the weights is one for all of them. The arrays of the encoder
and of the decoder, its caches of the images among them, are made once for the page.
"""
trocr_read_lines(model::TrOCRRecogniser, inputs::AbstractVector) = trocr_read_lines(model.network, model.generation, inputs)

"""
`trocr_read_lines` by `network` and the beam search `generation`, `together` lines at a time; with the decoder on a
device, the lines of a group in one cache ([`TrOCRGroupCache`](@ref)), or a cache for each with the device's
`decoder_attention` `:per_line` ([`device_tuning`](@ref)). With the encoder or the
decoder on a device, every group is of `together` lines, the last padded with blank images ([`padded_group`](@ref)), so
that the encoder's and the decoder's arrays keep one shape; with the decoder on the CPU, only the lines of the group are
decoded. With the two on two devices, each line's encoding is moved to the decoder's ([`as_kind_of`](@ref)).
"""
function trocr_read_lines(network::TrOCRNetwork, generation::NamedTuple, inputs::AbstractVector; together::Int = TROCR_LINES_TOGETHER)
	outputs = Vector{Matrix{Float32}}(undef, length(inputs))
	isempty(inputs) && return outputs
	decoding = !host_array(network.embedding)
	fixed = decoding || !host_array(network.patch_weight)
	lines = fixed ? together : min(together, length(inputs))
	encoder = TrOCREncoderBuffers(network, lines)
	decoder = TrOCRBuffers(network, lines * generation.beams, generation.beams, size(encoder.scores, 1), generation.max_length)
	caches = trocr_cache_type(network)[]
	# a decoder on a device whose decoder_attention is :batched: one cache for the lines of each group, made once
	batched = decoding && device_tuning(network.embedding).decoder_attention === :batched
	group = nothing
	blank = zeros(Float32, network.width, network.height, 3)
	for lines_of in Iterators.partition(eachindex(inputs), together)
		images = [trocr_input(network, inputs[i]) for i in lines_of]
		fixed && (images = padded_group(images, together, blank))
		encodings = trocr_encode(network, images; buffers = encoder)
		# a decoder on the CPU decodes the lines of the group alone, without the padding
		if batched
			group = something(group, TrOCRGroupCache(network, length(encodings), generation.beams,
				min(device_tuning(network.embedding).decoder_room, generation.max_length), size(first(encodings), 2)))
			renew!(group, network, encodings)
			read = trocr_generate_lines!(group, network, generation, decoder; lines = length(lines_of))
		else
			for (k, encoded) in enumerate(view(encodings, 1:length(lines_of)))
				k > length(caches) ? push!(caches, TrOCRCache(network, encoded, cache_room(network.embedding, 32, generation.max_length),
					generation.beams)) : renew!(caches[k], network, encoded)
			end
			read = trocr_generate_lines!(view(caches, 1:length(lines_of)), network, generation, decoder; lines = length(lines_of))
		end
		for (i, (tokens, logp)) in zip(lines_of, read)
			output = zeros(Float32, length(network.output_bias), length(tokens))
			for (k, (t, l)) in enumerate(zip(tokens, logp))
				output[t + 1, k] = max(exp(l), nextfloat(0.0f0))
			end
			outputs[i] = output
		end
	end
	outputs
end

# transformers' `clean_up_tokenization`, each a text whose spaces are dropped, in its order
const CLEAN_UP_TOKENIZATION = [" .", " ?", " !", " ,", " ' ", " n't", " 'm", " 's", " 've", " 're"]

"""
The characters of the text of the tokens of `output`, each the token of its column, as transformers decodes them
(`skip_special_tokens`, `clean_up_tokenization_spaces`): the special tokens dropped, the bytes of the others joined and
read as UTF-8 (a byte that is not, U+FFFD), of a tokenizer whose tokens write a space as ▁ (`model.decoding.metaspace`)
the first without its spaces, as the decoder Metaspace writes it; then, unless `model.decoding.clean_up` is false, the
spaces of `CLEAN_UP_TOKENIZATION` dropped, as Python's `replace` finds them; each character's confidence the
probability of its token, its `first` and `last` the columns of the tokens of its bytes.
"""
function decode(model::TrOCRRecogniser, output::AbstractMatrix{Float32})
	bytes = UInt8[]
	owner = Int[]
	first_token = true
	for (i, column) in enumerate(eachcol(output))
		t = argmax(column) - 1
		model.special[t + 1] && continue
		written = model.decoding.metaspace && first_token ? filter(!=(0x20), model.tokens[t + 1]) : model.tokens[t + 1]
		first_token = false
		append!(bytes, written)
		append!(owner, fill(i, length(written)))
	end
	text = String(copy(bytes))
	characters = Character[]
	for i in eachindex(text)
		c = text[i]
		last_byte = nextind(text, i) - 1
		first_column, last_column = owner[i], owner[last_byte]
		push!(characters, Character(isvalid(c) ? string(c) : "�", first_column, last_column, maximum(view(output, :, first_column))))
	end
	for pattern in (model.decoding.clean_up ? CLEAN_UP_TOKENIZATION : String[])
		wanted = [string(c) for c in pattern]
		kept = Character[]
		k = 1
		while k <= length(characters)
			if k + length(wanted) - 1 <= length(characters) && all(j -> characters[k + j - 1].text == wanted[j], eachindex(wanted))
				append!(kept, [characters[k + j - 1] for j in eachindex(wanted) if wanted[j] != " "])
				k += length(wanted)
			else
				push!(kept, characters[k])
				k += 1
			end
		end
		characters = kept
	end
	characters
end

# What a TrOCR model is, for the Transcribe a Document panel's Steps 3.1 to 3.6: its specification, its rules, its weights,
# their checks and its row of the table of models, as for PARSeq

"""The text of a token of `bytes`: its bytes as UTF-8, or, for a part of a character, each byte as <0xAB>."""
token_text(bytes::Vector{UInt8}) = (text = String(copy(bytes)); isvalid(text) ? text : join("<0x" * uppercase(string(b; base = 16, pad = 2)) * ">" for b in bytes))

labels(model::TrOCRRecogniser) = [token_text(t) for t in model.tokens[1:length(model.network.output_bias)]]
model_vgsl(model::TrOCRRecogniser) = nothing
model_architecture(model::TrOCRRecogniser) = "TrOCR"

weight_tensors(model::TrOCRRecogniser) = [(name = t.name, shape = copy(t.shape), dtype = t.dtype, count = t.count) for t in model.network.tensors]

"""
The architecture of the TrOCR model in `folder` (`model_specification`), read without loading its weights: the side
of the square its encoder scales a line to, from its `config.json` (of a DINOv2 encoder, the height and width of the
image its image processor scales a line to), and as its `alphabet` the text of each of its
tokens, from its `tokenizer.json`, the special ones as written (`<s>`, `</s>`). Of NDLkotenOCR's folder `model-ver2`,
the configuration of `kotenseki-trocr-honkoku-ver2` and the tokenizer of `decoder-roberta-v3`.
"""
function trocr_specification(folder::AbstractString)
	ndl = is_ndlkotenocr_folder(folder)
	network_folder = ndl ? joinpath(folder, "kotenseki-trocr-honkoku-ver2") : folder
	config = JSON.parse(read(joinpath(network_folder, "config.json"), String))
	tokens, _ = trocr_tokens(ndl ? joinpath(folder, "decoder-roberta-v3", "tokenizer.json") : joinpath(folder, "tokenizer.json"))
	side = Int(config["encoder"]["image_size"])
	kind = get(config["encoder"], "model_type", "vit")
	input = kind in ("dinov2", "dinov2_with_registers", "dinov3_vit") ? dinov2_input(network_folder; resample = kind == "dinov3_vit" ? 2 : 3) : (width = side, height = side)
	(task = "recognition", architecture = "TrOCR", vgsl = "", height = input.height, channels = 3, layers = vgsl_layer.(SubString{String}[]),
		alphabet = token_text.(tokens), normalisation = nothing, classes = Dict{String, Vector{String}}(),
		class_mapping = Dict{String, Dict{String, Int}}(), topline = nothing, bounding_regions = String[], widths = [input.width])
end

# The entries of a TrOCR model's metadata worth reading: its beam search and the token its texts start from
metadata_entries(model::TrOCRRecogniser) = Pair{String, Any}["normalization" => "as written",
	"beams" => model.generation.beams, "length_penalty" => model.generation.length_penalty,
	"no_repeat_ngram_size" => model.generation.no_repeat, "max_length" => model.generation.max_length,
	"early_stopping" => model.generation.early_stopping, "decoder_start_token_id" => model.network.start]

"""
The parts of the network of `model`, in order, each with what it is, its weights and its output (height, channels and
how many times narrower than the input it is), for `write_model_summary` and the checks: the patches embedded, the
blocks of the encoder, its normalisation, the embeddings of the decoder, its layers and its output layer; of a RoBERTa
decoder, as NDLkotenOCR's, the projection from the encoder's width to the decoder's (`enc_to_dec_proj`) before the
embeddings, and its head (`lm_head`: dense, GELU, normalisation and output layer) as the output layer.
"""
function trocr_layers(model::TrOCRRecogniser)
	n = model.network
	roberta = n.head !== nothing
	count(prefix) = sum(t -> t.count, (t for t in n.tensors if startswith(t.name, prefix)); init = 0)
	encoder_width = length(n.cls)
	width = size(n.embedding, 1)
	down = n.height ÷ n.patch
	output(h, c, d) = Dict("height" => h, "channels" => c, "width_divisor" => d)
	layers = Dict{String, Any}[]
	push!(layers, Dict{String, Any}("kind" => "convolution", "name" => "encoder.embeddings", "kernel" => [n.patch, n.patch], "filters" => encoder_width,
		"stride" => [n.patch, n.patch], "weights" => count("encoder.embeddings."), "output" => output(down, encoder_width, n.patch)))
	for (i, b) in enumerate(n.blocks)
		push!(layers, Dict{String, Any}("kind" => "transformer", "name" => vit_block_name(n, i), "heads" => b.attention.heads,
			"units" => encoder_width, "mlp" => vit_hidden(b), "weights" => count(vit_block_name(n, i) * "."),
			"output" => output(down, encoder_width, n.patch)))
	end
	push!(layers, Dict{String, Any}("kind" => "layernorm", "name" => vit_norm_name(n), "weights" => count(vit_norm_name(n) * "."),
		"output" => output(down, encoder_width, n.patch)))
	n.bridge === nothing || push!(layers, Dict{String, Any}("kind" => "linear", "name" => "enc_to_dec_proj", "outputs" => width,
		"weights" => count("enc_to_dec_proj."), "output" => output(down, width, n.patch)))
	if roberta
		push!(layers, Dict{String, Any}("kind" => "embedding", "name" => "decoder.roberta.embeddings", "tokens" => size(n.embedding, 2),
			"positions" => size(n.positions, 2) - positions_offset(n) + 1, "weights" => count("decoder.roberta.embeddings."), "output" => output(1, width, 1)))
	else
		push!(layers, Dict{String, Any}("kind" => "embedding", "name" => "decoder.model.decoder.embed_tokens", "tokens" => size(n.embedding, 2),
			"positions" => size(n.positions, 2) - 2, "weights" => length(n.embedding) + count("decoder.model.decoder.embed_positions.") +
			count("decoder.model.decoder.layernorm_embedding."), "output" => output(1, width, 1)))
	end
	stem = roberta ? "decoder.roberta.encoder.layer" : "decoder.model.decoder.layers"
	for (i, l) in enumerate(n.layers)
		push!(layers, Dict{String, Any}("kind" => "decoder", "name" => "$(stem).$(i - 1)", "heads" => l.self_attention.heads,
			"units" => width, "mlp" => length(l.fc1_bias), "weights" => count("$(stem).$(i - 1)."), "output" => output(1, width, 1)))
	end
	head = roberta ? "decoder.lm_head" : "decoder.output_projection"
	push!(layers, Dict{String, Any}("kind" => "linear", "name" => head, "outputs" => length(n.output_bias),
		"weights" => count("$(head)."), "output" => output(1, length(n.output_bias), 1)))
	layers
end

# The weights the network computes with: those of its layers, of which only the first rows of the input embeddings,
# one for each output
trocr_weights(model::TrOCRRecogniser) = sum(l -> l["weights"], trocr_layers(model))

function model_summary(model::TrOCRRecogniser, name::AbstractString)
	n = model.network
	Dict("name" => name, "model_type" => "recognition", "vgsl" => nothing, "architecture" => model_architecture(model),
		"input" => n.width == n.height ? Dict("height" => n.height, "channels" => 3, "side" => n.width) :
			Dict("height" => n.height, "channels" => 3, "width" => n.width), "layers" => trocr_layers(model), "weights" => trocr_weights(model),
		"labels" => [label_summary(i - 1, text) for (i, text) in enumerate(labels(model))], "metadata" => metadata_summary(model),
		"tensors" => tensors_summary(model))
end

"""
	write_model_summary(path, model::TrOCRRecogniser; name = "", code = "", checks = nothing, source = nothing) -> path

Write to `path` a JSON description of the TrOCR model `model`, as for PARSeq: `architecture`, TrOCR, in place of a
VGSL specification, the parts of its network in `layers`, the side of the square it scales a line to, its tokens in
`labels`, and the tensors of its file it reads.
"""
function write_model_summary(path::AbstractString, model::TrOCRRecogniser; name::AbstractString = "", code::AbstractString = "", checks = nothing,
		source::Union{Nothing, AbstractString} = nothing)
	summary = model_summary(model, name)
	summary["record"] = model_record(model; name, code, source, weights = summary["weights"])
	checks === nothing || (summary["checks"] = checks_summary(checks))
	write(path, JSON.json(summary))
	path
end

"""The shapes of the tensors of the encoder of `network`, ViT's or DINOv2's, `e` wide, of patches `p` pixels square, its square of `patches` (`trocr_expected`)."""
function vit_expected(network::TrOCRNetwork, e::Int, p::Int, patches::Int)
	shapes = Dict{String, Vector{Int}}("encoder.embeddings.cls_token" => [1, 1, e], "encoder.embeddings.patch_embeddings.projection.weight" => [e, 3, p, p],
		"encoder.embeddings.patch_embeddings.projection.bias" => [e], "encoder.embeddings.position_embeddings" => [1, patches + 1, e],
		"encoder.layernorm.weight" => [e], "encoder.layernorm.bias" => [e])
	for i in 0:length(network.blocks) - 1
		b = "encoder.encoder.layer.$(i)"
		if network.dinov2
			# DINOv2's block, its queries, keys and values with their biases when its file has them, and its LayerScale
			for name in ("query", "key", "value")
				shapes["$(b).attention.attention.$(name).weight"] = [e, e]
				any(t -> t.name == "$(b).attention.attention.$(name).bias", network.tensors) && (shapes["$(b).attention.attention.$(name).bias"] = [e])
			end
			# SwiGLU's two layers in one, of two thirds of four times the width, rounded up to a multiple of 8, as DINOv2's
			hidden = network.blocks[i + 1].swiglu ? (div(8e, 3) + 7) ÷ 8 * 8 : 4e
			first, second, inner = network.blocks[i + 1].swiglu ? ("mlp.weights_in", "mlp.weights_out", 2hidden) : ("mlp.fc1", "mlp.fc2", hidden)
			merge!(shapes, Dict("$(b).attention.output.dense.weight" => [e, e], "$(b).attention.output.dense.bias" => [e],
				"$(b).$(first).weight" => [inner, e], "$(b).$(first).bias" => [inner], "$(b).$(second).weight" => [e, hidden], "$(b).$(second).bias" => [e],
				"$(b).norm1.weight" => [e], "$(b).norm1.bias" => [e], "$(b).norm2.weight" => [e], "$(b).norm2.bias" => [e],
				"$(b).layer_scale1.lambda1" => [e], "$(b).layer_scale2.lambda1" => [e]))
			continue
		end
		for name in ("attention.attention.query", "attention.attention.key", "attention.attention.value")
			shapes["$(b).$(name).weight"] = [e, e]
		end
		merge!(shapes, Dict("$(b).attention.output.dense.weight" => [e, e], "$(b).attention.output.dense.bias" => [e],
			"$(b).intermediate.dense.weight" => [4e, e], "$(b).intermediate.dense.bias" => [4e], "$(b).output.dense.weight" => [e, 4e],
			"$(b).output.dense.bias" => [e], "$(b).layernorm_before.weight" => [e], "$(b).layernorm_before.bias" => [e],
			"$(b).layernorm_after.weight" => [e], "$(b).layernorm_after.bias" => [e]))
	end
	network.dinov2 && any(t -> t.name == "encoder.embeddings.mask_token", network.tensors) && (shapes["encoder.embeddings.mask_token"] = [1, e])
	shapes
end

"""
The shapes of the tensors of the encoder of `network`, DINOv3's: its patches' embedding, cls token, token of a masked
patch and registers, and of each block its queries, keys and values (their biases as its configuration has them), the
output of its attention, its LayerScale, normalisations and feed-forward layer, as wide as its own (`trocr_expected`).
"""
function dinov3_expected(network::TrOCRNetwork)
	e, p = length(network.cls), network.patch
	shapes = Dict{String, Vector{Int}}("encoder.embeddings.cls_token" => [1, 1, e], "encoder.embeddings.patch_embeddings.weight" => [e, 3, p, p],
		"encoder.embeddings.patch_embeddings.bias" => [e], "encoder.norm.weight" => [e], "encoder.norm.bias" => [e])
	any(t -> t.name == "encoder.embeddings.mask_token", network.tensors) && (shapes["encoder.embeddings.mask_token"] = [1, 1, e])
	for (i, block) in enumerate(network.blocks)
		b = "encoder.layer.$(i - 1)"
		for (name, has) in zip(("q_proj", "k_proj", "v_proj"), block.biases)
			shapes["$(b).attention.$(name).weight"] = [e, e]
			has && (shapes["$(b).attention.$(name).bias"] = [e])
		end
		hidden = vit_hidden(block)
		merge!(shapes, Dict("$(b).attention.o_proj.weight" => [e, e], "$(b).attention.o_proj.bias" => [e], "$(b).mlp.up_proj.weight" => [hidden, e],
			"$(b).mlp.up_proj.bias" => [hidden], "$(b).mlp.down_proj.weight" => [e, hidden], "$(b).mlp.down_proj.bias" => [e],
			"$(b).norm1.weight" => [e], "$(b).norm1.bias" => [e], "$(b).norm2.weight" => [e], "$(b).norm2.bias" => [e],
			"$(b).layer_scale1.lambda1" => [e], "$(b).layer_scale2.lambda1" => [e]))
		block.swiglu && merge!(shapes, Dict("$(b).mlp.gate_proj.weight" => [hidden, e], "$(b).mlp.gate_proj.bias" => [hidden]))
	end
	shapes
end

"""
The shape of each tensor of `network` that TrOCR's architecture implies, by its name, as PyTorch's, given its width,
its blocks and layers, its input, its positions and `tokens`, its outputs, and the tokens its input embeddings hold:
the feed-forward layers four times as wide as the width, as TrOCR's sizes have them, the positions those of its
square before they are interpolated, and, of an encoder of DINOv2's, its token of a masked patch, its LayerScale, its
register tokens and its SwiGLU layers (two thirds as wide, rounded up to a multiple of 8, the first two in one), the keys and values of the
attention to the image as wide as the encoder, and the output layer only when its file has one. Of a RoBERTa decoder, as
NDLkotenOCR's, `embedded` is the number of its token types, its width that of its input embeddings, its feed-forward
layers as wide as that of its first layer, and the encoder's width that of its first token (`cls_token`), with the
projection from the one to the other (`enc_to_dec_proj`) when they differ.
"""
function trocr_expected(network::TrOCRNetwork, tokens::Int, embedded::Int)
	e = length(network.cls)
	d = size(network.embedding, 1)
	p = network.patch
	patches = (network.size ÷ p)^2
	positions = size(network.positions, 2)
	shapes = network.kind == :dinov3 ? dinov3_expected(network) : vit_expected(network, e, p, patches)
	isempty(network.registers) || (shapes["encoder.embeddings.register_tokens"] = [1, size(network.registers, 2), e])
	network.head === nothing || return merge!(shapes, roberta_expected(network, tokens, embedded))
	merge!(shapes, Dict("decoder.model.decoder.embed_tokens.weight" => [embedded, d], "decoder.model.decoder.embed_positions.weight" => [positions, d],
		"decoder.model.decoder.layernorm_embedding.weight" => [d], "decoder.model.decoder.layernorm_embedding.bias" => [d]))
	# an output layer of its own, when its file has one, else its input embeddings, tied to it; its bias when its file
	# has one, as TRIDIS v2's, none in transformers' TrOCR
	any(t -> t.name == "decoder.output_projection.weight", network.tensors) &&
		merge!(shapes, Dict("decoder.output_projection.weight" => [tokens, d]))
	any(t -> t.name == "decoder.output_projection.bias", network.tensors) && merge!(shapes, Dict("decoder.output_projection.bias" => [tokens]))
	for i in 0:length(network.layers) - 1
		l = "decoder.model.decoder.layers.$(i)"
		for attention in ("self_attn", "encoder_attn"), projection in ("q_proj", "k_proj", "v_proj", "out_proj")
			# the keys and values of the image from the encoder's output, as wide as the encoder
			shapes["$(l).$(attention).$(projection).weight"] = [d, attention == "encoder_attn" && projection in ("k_proj", "v_proj") ? e : d]
			shapes["$(l).$(attention).$(projection).bias"] = [d]
		end
		for norm in ("self_attn_layer_norm", "encoder_attn_layer_norm", "final_layer_norm")
			shapes["$(l).$(norm).weight"] = [d]
			shapes["$(l).$(norm).bias"] = [d]
		end
		merge!(shapes, Dict("$(l).fc1.weight" => [4d, d], "$(l).fc1.bias" => [4d], "$(l).fc2.weight" => [d, 4d], "$(l).fc2.bias" => [d]))
	end
	shapes
end

# The shapes of the tensors of a RoBERTa decoder (`trocr_expected`), by the names of transformers' RobertaForCausalLM
function roberta_expected(network::TrOCRNetwork, tokens::Int, types::Int)
	e = length(network.cls)
	d = size(network.embedding, 1)
	m = isempty(network.layers) ? 4d : length(first(network.layers).fc1_bias)
	r = "decoder.roberta.embeddings"
	shapes = Dict{String, Vector{Int}}("$(r).word_embeddings.weight" => [size(network.embedding, 2), d],
		"$(r).position_embeddings.weight" => [size(network.positions, 2), d], "$(r).token_type_embeddings.weight" => [types, d],
		"$(r).LayerNorm.weight" => [d], "$(r).LayerNorm.bias" => [d],
		"decoder.lm_head.dense.weight" => [d, d], "decoder.lm_head.dense.bias" => [d], "decoder.lm_head.layer_norm.weight" => [d],
		"decoder.lm_head.layer_norm.bias" => [d], "decoder.lm_head.decoder.weight" => [tokens, d], "decoder.lm_head.decoder.bias" => [tokens])
	e == d || merge!(shapes, Dict("enc_to_dec_proj.weight" => [d, e], "enc_to_dec_proj.bias" => [d]))
	for i in 0:length(network.layers) - 1
		l = "decoder.roberta.encoder.layer.$(i)"
		for attention in ("attention", "crossattention")
			for projection in ("self.query", "self.key", "self.value", "output.dense")
				shapes["$(l).$(attention).$(projection).weight"] = [d, d]
				shapes["$(l).$(attention).$(projection).bias"] = [d]
			end
			shapes["$(l).$(attention).output.LayerNorm.weight"] = [d]
			shapes["$(l).$(attention).output.LayerNorm.bias"] = [d]
		end
		merge!(shapes, Dict("$(l).intermediate.dense.weight" => [m, d], "$(l).intermediate.dense.bias" => [m], "$(l).output.dense.weight" => [d, m],
			"$(l).output.dense.bias" => [d], "$(l).output.LayerNorm.weight" => [d], "$(l).output.LayerNorm.bias" => [d]))
	end
	shapes
end

"""
	check_model(model::TrOCRRecogniser; text = nothing, source = nothing) -> NamedTuple

The checks of the TrOCR model `model`, as [`check_model`](@ref) makes them of PARSeq: the tensors it reads, as its file
holds them, against the shapes TrOCR's architecture implies (`trocr_expected`), tensor by tensor; its tokens against
the outputs of its network, one for each; with `text`, the characters of `text` it cannot write, those no token writes
whole or byte by byte, none for a tokenizer whose first tokens are the 256 bytes, as TRIDIS v2's; and the entries of
its metadata. `source` is the folder it was loaded from.
"""
function check_model(model::TrOCRRecogniser; text::Union{AbstractString, Nothing} = nothing, source::Union{AbstractString, Nothing} = nothing)
	n = model.network
	outputs = length(n.output_bias)
	found = Dict(t.name => t.shape for t in n.tensors)
	embedded = n.head === nothing ? first(get(found, "decoder.model.decoder.embed_tokens.weight", [outputs])) :
		first(get(found, "decoder.roberta.embeddings.token_type_embeddings.weight", [1]))
	expected = trocr_expected(n, outputs, embedded)
	rows = Any[]
	for name in sort!(collect(union(keys(found), keys(expected))))
		e, f = get(expected, name, nothing), get(found, name, nothing)
		push!(rows, (index = length(rows) + 1, expected = e === nothing ? "" : join(e, "×"), found = f === nothing ? "" : join(f, "×"),
			layer = name, expected_weights = e === nothing ? Vector{Int}[] : [e], found_weights = f === nothing ? Vector{Int}[] : [f],
			matches = e !== nothing && e == f))
	end
	written = Set(UInt8(b) for t in model.tokens[1:outputs] if length(t) == 1 for b in t)
	whole = Set(c for (t, s) in zip(model.tokens[1:outputs], model.special) if !s && isvalid(String(copy(t))) for c in String(copy(t)))
	coverage = nothing
	if text !== nothing
		wanted = count_characters(text, nothing)
		lacking = filter(((character, _),) -> !(character in whole) && !all(in(written), codeunits(string(character))), wanted)
		coverage = (form = nothing, characters = length(wanted), lacking = lacking,
			share = isempty(wanted) ? 0.0 : sum(last, lacking; init = 0) / sum(last, wanted))
	end
	unlabelled = [unit for unit in 1:outputs - 1 if isempty(model.tokens[unit + 1])]
	(architecture = rows, architecture_matches = all(row -> row.matches, rows), outputs = outputs, normalisation = nothing,
		coverage = coverage, metadata = metadata_entries(model), source = source === nothing ? nothing : String(source),
		same_file = false, expected_layers = trocr_layers(model), expected_input = (height = n.height, channels = 3),
		first_output = "the start of a text", network = "the network of TrOCR", unit = "tensor", task = "recognition", labels = outputs,
		alphabet_matches = length(model.tokens) >= outputs && isempty(unlabelled), blank_free = true, unlabelled = unlabelled,
		beyond = Int[])
end
