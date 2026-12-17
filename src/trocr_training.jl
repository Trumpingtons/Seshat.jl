# The fine-tuning of TrOCR models, as transformers' `VisionEncoderDecoderModel` trains them: the text of each line in
# the tokens of the model's tokenizer, given to the decoder one place to the right of what it is to write (teacher
# forcing), the cross-entropy of each token it is to write, averaged over the tokens of a batch, and the gradient of
# every weight by a backward pass written by hand, in the products and sums of arrays that run on any device.

"""
The byte-level BPE tokenizer of a TrOCR model, as transformers' tokenizer of RoBERTa encodes a text: the token of each
piece (`ids`), the rank of each merge of two pieces (`ranks`), the character of each byte (`characters`, of GPT-2's
byte-level alphabet, byte 0 first), and the tokens that start (`bos`) and end (`eos`) a text.
"""
struct TrOCRTokenizer
	ids::Dict{String, Int}
	ranks::Dict{Tuple{String, String}, Int}
	characters::Vector{Char}
	bos::Int
	eos::Int
end

"""
	trocr_tokenizer(path) -> TrOCRTokenizer or UnigramTokenizer

The tokenizer of the `tokenizer.json` at `path` of a TrOCR model whose tokens are RoBERTa's: a byte-level BPE, its
pre-tokenizer GPT-2's, without a space put before the text, and its post-processor RoBERTa's, which puts the start and
the end around a text; or of one whose tokens are XLM-RoBERTa's, a Unigram ([`unigram_tokenizer`](@ref)); or
NDLkotenOCR's, a WordPiece of single characters ([`character_tokenizer`](@ref)).
"""
function trocr_tokenizer(path::AbstractString)
	t = JSON.parse(read(path, String))
	unigram_model(t["model"]) && return unigram_tokenizer(t, path)
	get(t["model"], "type", "") == "WordPiece" && return character_tokenizer(t, path)
	model, pre, post = t["model"], t["pre_tokenizer"], t["post_processor"]
	model["type"] == "BPE" || error("$(path) is not a BPE tokenizer.")
	pre !== nothing && get(pre, "type", "") == "ByteLevel" && !get(pre, "add_prefix_space", false) && get(pre, "use_regex", true) ||
		error("$(path) does not split a text as GPT-2's byte-level pre-tokenizer, without a space before it, which Seshat encodes.")
	post !== nothing && get(post, "type", "") == "RobertaProcessing" ||
		error("$(path) does not put RoBERTa's start and end around a text, which Seshat encodes.")
	ids = Dict{String, Int}(String(piece) => Int(id) for (piece, id) in model["vocab"])
	ranks = Dict{Tuple{String, String}, Int}()
	for (rank, merge) in enumerate(model["merges"])
		a, b = merge isa AbstractString ? split(merge, ' '; limit = 2) : merge
		ranks[(String(a), String(b))] = rank
	end
	characters = Vector{Char}(undef, 256)
	for (c, b) in byte_level_bytes()
		characters[b + 1] = c
	end
	TrOCRTokenizer(ids, ranks, characters, Int(post["cls"][2]), Int(post["sep"][2]))
end

# GPT-2's pre-tokenizer: contractions, letters, digits and other characters, each run with a space before it, and spaces
const GPT2_SPLIT = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"

"""
	encode(tokenizer::TrOCRTokenizer, text) -> Vector{Int}

The tokens of `text`, as transformers' tokenizer of RoBERTa gives them: the start, then each piece of GPT-2's
pre-tokenizer, its bytes written in the byte-level alphabet, read by BPE (the two pieces side by side whose merge ranks
first joined, again and again, until none merges), then the end.
"""
function encode(tokenizer::TrOCRTokenizer, text::AbstractString)
	tokens = [tokenizer.bos]
	for m in eachmatch(GPT2_SPLIT, text)
		symbols = [string(tokenizer.characters[b + 1]) for b in codeunits(m.match)]
		while length(symbols) > 1
			best, at = typemax(Int), 0
			for i in 1:length(symbols) - 1
				r = get(tokenizer.ranks, (symbols[i], symbols[i + 1]), typemax(Int))
				r < best && ((best, at) = (r, i))
			end
			at == 0 && break
			symbols[at] *= symbols[at + 1]
			deleteat!(symbols, at + 1)
		end
		for s in symbols
			push!(tokens, tokenizer.ids[s])
		end
	end
	push!(tokens, tokenizer.eos)
end

# The first site of the dropout masks of TrOCR's decoder, apart from those of the other trainers
const TROCR_SITE = 30000

"""
A dropout of `p` on `x`, in place, drawn from `seed` and `site` (a number of its own for each place of dropout): each
value 0 when its draw ([`uniform`](@ref)) is below `p`, else times 1 / (1 - p); the same draws on the same `seed`,
`site` and size, so that the backward pass drops the same values of the gradient. Nothing without a seed or with `p` 0.
"""
function trocr_drop!(x::AbstractArray{Float32}, seed, p::Float32, site::Int)
	(seed === nothing || p == 0) && return x
	keep = 1.0f0 / (1.0f0 - p)
	@inbounds for j in eachindex(x)
		x[j] = uniform(seed, site, j) < p ? 0.0f0 : x[j] * keep
	end
	x
end

"""Whether the output layer of `network` is its input embeddings' transpose, as transformers ties them ([`TrOCRNetwork`](@ref))."""
trocr_tied(network::TrOCRNetwork) = network.tied

# zeros of the sizes of `x`; of an array that `frozen` holds (an `IdDict`, [`lora_frozen`](@ref)), an empty array, put
# in `frozen` for it
trocr_zero_like(x::Array{Float32}, frozen = nothing) = frozen !== nothing && haskey(frozen, x) ?
	(frozen[x] = similar(x, ntuple(_ -> 0, ndims(x)))) : zeros(Float32, size(x))
trocr_zero_like(x::Union{Int, Float32, Bool, Nothing}, frozen = nothing) = x
trocr_zero_like(x::Tuple, frozen = nothing) = map(y -> trocr_zero_like(y, frozen), x)
trocr_zero_like(x::T, frozen = nothing) where {T <: Union{LayerNorm, PARSeqAttention, ViTBlock, TrOCRDecoderLayer}} =
	T((trocr_zero_like(getfield(x, f), frozen) for f in fieldnames(T))...)

"""
A gradient of `network`: a [`TrOCRNetwork`](@ref) of its sizes, its weights 0, into which [`trocr_gradient!`](@ref)
adds; without `encoder`, its encoder's weights empty, as they are not trained. The output layer tied to the input
embeddings has no gradient of its own: it is added to theirs. The weights of the layers that LoRA adapts (`frozen`,
[`lora_frozen`](@ref)) have an empty array in place of their gradient, which `frozen` keeps for each.
"""
function trocr_gradient_buffer(network::TrOCRNetwork; encoder::Bool = true, frozen = nothing)
	z(x) = trocr_zero_like(x, frozen)
	none(x::Array{Float32}) = similar(x, ntuple(_ -> 0, ndims(x)))
	e(x) = encoder ? z(x) : none(x)
	# the gradient of the positions is that of their table, the same array when they are not interpolated
	table = e(network.table)
	TrOCRNetwork(network.size, network.patch, e(network.patch_weight), e(network.patch_bias), e(network.cls),
		network.taps === nothing ? table : none(network.position), encoder ? map(z, network.blocks) : ViTBlock[], z(network.norm), z(network.embedding), z(network.positions),
		z(network.embedding_norm), map(z, network.layers), trocr_tied(network) ? none(network.output_weight) : z(network.output_weight),
		z(network.output_bias), network.start, network.eos, network.pad, network.tensors, z(network.bridge), z(network.head), network.padding_token,
		network.width, network.height, network.filter, network.mean, network.std, network.dinov2, z(network.token_type), network.tied,
		e(network.registers), table, network.taps, network.kind, network.rope)
end

"""
The weights of `network` that fine-tuning trains, in one order, each with its name in transformers' file of the model
and whether it is held as the transpose of the file's tensor (`transposed`, a weight of a linear layer, as PyTorch holds
it (outputs, inputs) and Julia reads it, and the patches' embedding): those of the encoder (with `encoder`), ViT's or DINOv2's
([`vit_named_parameters!`](@ref)); those of the decoder; and the output
layer, when it is not tied to the input embeddings. Of a RoBERTa decoder, as NDLkotenOCR's and cyrillic-large-handwritten's:
the layer from the encoder's width to the decoder's (`enc_to_dec_proj`), the embeddings of the words, positions and token
type 0, RoBERTa's layers, its head (`lm_head`) and the bias of its output layer, with its weights when they are not tied. Of a gradient of [`trocr_gradient_buffer`](@ref), their gradients,
in the same order.
"""
function trocr_named_parameters(network::TrOCRNetwork; encoder::Bool = true)
	w = NamedTuple{(:name, :array, :transposed), Tuple{String, Array{Float32}, Bool}}[]
	add!(name, array, transposed = false) = push!(w, (name = name, array = array, transposed = transposed))
	linear!(name, weight, bias) = (add!("$(name).weight", weight, true); add!("$(name).bias", bias))
	norm!(name, n::LayerNorm) = (add!("$(name).weight", n.weight); add!("$(name).bias", n.bias))
	encoder && vit_named_parameters!(add!, network)
	network.head === nothing || return roberta_named_parameters!(w, network)
	add!("decoder.model.decoder.embed_tokens.weight", network.embedding)
	add!("decoder.model.decoder.embed_positions.weight", network.positions)
	norm!("decoder.model.decoder.layernorm_embedding", network.embedding_norm)
	attention!(name, a::PARSeqAttention) = for (part, weight, bias) in (("q_proj", a.q_weight, a.q_bias), ("k_proj", a.k_weight, a.k_bias),
			("v_proj", a.v_weight, a.v_bias), ("out_proj", a.out_weight, a.out_bias))
		linear!("$(name).$(part)", weight, bias)
	end
	for (i, l) in enumerate(network.layers)
		d = "decoder.model.decoder.layers.$(i - 1)"
		attention!("$(d).self_attn", l.self_attention)
		norm!("$(d).self_attn_layer_norm", l.self_norm)
		attention!("$(d).encoder_attn", l.cross_attention)
		norm!("$(d).encoder_attn_layer_norm", l.cross_norm)
		linear!("$(d).fc1", l.fc1_weight, l.fc1_bias)
		linear!("$(d).fc2", l.fc2_weight, l.fc2_bias)
		norm!("$(d).final_layer_norm", l.final_norm)
	end
	if !isempty(network.output_weight) && !trocr_tied(network)
		add!("decoder.output_projection.weight", network.output_weight, true)
		# its bias when its file has one, as TRIDIS v2's; transformers' TrOCR has none
		any(t -> t.name == "decoder.output_projection.bias", network.tensors) && add!("decoder.output_projection.bias", network.output_bias)
	end
	w
end

"""The weights of the RoBERTa decoder of `network` that fine-tuning trains, added to `w` ([`trocr_named_parameters`](@ref))."""
function roberta_named_parameters!(w::AbstractVector, network::TrOCRNetwork)
	add!(name, array, transposed = false) = push!(w, (name = name, array = array, transposed = transposed))
	linear!(name, weight, bias) = (add!("$(name).weight", weight, true); add!("$(name).bias", bias))
	norm!(name, n::LayerNorm) = (add!("$(name).weight", n.weight); add!("$(name).bias", n.bias))
	attention!(name, a::PARSeqAttention) = for (part, weight, bias) in (("self.query", a.q_weight, a.q_bias), ("self.key", a.k_weight, a.k_bias),
			("self.value", a.v_weight, a.v_bias), ("output.dense", a.out_weight, a.out_bias))
		linear!("$(name).$(part)", weight, bias)
	end
	network.bridge === nothing || linear!("enc_to_dec_proj", network.bridge...)
	r = "decoder.roberta"
	add!("$(r).embeddings.word_embeddings.weight", network.embedding)
	add!("$(r).embeddings.position_embeddings.weight", network.positions)
	add!("$(r).embeddings.token_type_embeddings.weight", network.token_type)
	norm!("$(r).embeddings.LayerNorm", network.embedding_norm)
	for (i, l) in enumerate(network.layers)
		d = "$(r).encoder.layer.$(i - 1)"
		attention!("$(d).attention", l.self_attention)
		norm!("$(d).attention.output.LayerNorm", l.self_norm)
		attention!("$(d).crossattention", l.cross_attention)
		norm!("$(d).crossattention.output.LayerNorm", l.cross_norm)
		linear!("$(d).intermediate.dense", l.fc1_weight, l.fc1_bias)
		linear!("$(d).output.dense", l.fc2_weight, l.fc2_bias)
		norm!("$(d).output.LayerNorm", l.final_norm)
	end
	weight, bias, norm = network.head
	linear!("decoder.lm_head.dense", weight, bias)
	norm!("decoder.lm_head.layer_norm", norm)
	trocr_tied(network) ? add!("decoder.lm_head.decoder.bias", network.output_bias) :
		linear!("decoder.lm_head.decoder", network.output_weight, network.output_bias)
	w
end

"""
The linear layers of `network` that LoRA may adapt ([`lora`](@ref)), each `(name, weight, rows)`: its module's name in
transformers 5.27.1, as peft names it, the weights the network reads and the rows of them that are the layer's. Those
of the encoder's blocks (with `encoder`): the queries, keys, values and output of the attention (`attention.q_proj`,
`k_proj`, `v_proj`, `o_proj`), and the feed-forward layer, `mlp.fc1` and `mlp.fc2`, or, gated, `mlp.gate_proj`,
`mlp.up_proj` and `mlp.down_proj`, DINOv2's first two the two halves of its `weights_in`; of the decoder's layers,
TrOCR's or RoBERTa's, their attention, cross-attention and feed-forward layers; the bridge from the encoder's width to
the decoder's (`enc_to_dec_proj`) and RoBERTa's head (`decoder.lm_head.dense`). Not the patches' embedding, a
convolution, nor the output layer, as peft's `"all-linear"` leaves it out.
"""
function trocr_linear_layers(network::TrOCRNetwork; encoder::Bool = true)
	layers = Tuple{String, Matrix{Float32}, UnitRange{Int}}[]
	add!(name, weight, rows = axes(weight, 1)) = push!(layers, (name, weight, rows))
	attention!(name, a::PARSeqAttention, parts) = foreach(((part, w),) -> add!("$(name).$(part)", w),
		zip(parts, (a.q_weight, a.k_weight, a.v_weight, a.out_weight)))
	if encoder
		for (i, b) in enumerate(network.blocks)
			# transformers 5.27.1's modules: ViT's encoder.layers, DINOv2's encoder.encoder.layer, DINOv3's encoder.model.layer
			e = network.kind == :vit ? "encoder.layers.$(i - 1)" : network.kind == :dinov3 ? "encoder.model.layer.$(i - 1)" :
				"encoder.encoder.layer.$(i - 1)"
			attention!("$(e).attention", b.attention, ("q_proj", "k_proj", "v_proj", "o_proj"))
			if !isempty(b.gate_weight)
				add!("$(e).mlp.gate_proj", b.gate_weight)
				add!("$(e).mlp.up_proj", b.fc1_weight)
				add!("$(e).mlp.down_proj", b.fc2_weight)
			elseif b.swiglu
				# DINOv2's SwiGLU, its gate the first half of the rows, which transformers holds as two layers
				n = vit_hidden(b)
				add!("$(e).mlp.gate_proj", b.fc1_weight, 1:n)
				add!("$(e).mlp.up_proj", b.fc1_weight, n + 1:2n)
				add!("$(e).mlp.down_proj", b.fc2_weight)
			else
				add!("$(e).mlp.fc1", b.fc1_weight)
				add!("$(e).mlp.fc2", b.fc2_weight)
			end
		end
	end
	network.bridge === nothing || add!("enc_to_dec_proj", network.bridge[1])
	roberta = network.head !== nothing
	for (i, l) in enumerate(network.layers)
		if roberta
			d = "decoder.roberta.encoder.layer.$(i - 1)"
			parts = ("self.query", "self.key", "self.value", "output.dense")
			attention!("$(d).attention", l.self_attention, parts)
			attention!("$(d).crossattention", l.cross_attention, parts)
			add!("$(d).intermediate.dense", l.fc1_weight)
			add!("$(d).output.dense", l.fc2_weight)
		else
			d = "decoder.model.decoder.layers.$(i - 1)"
			parts = ("q_proj", "k_proj", "v_proj", "out_proj")
			attention!("$(d).self_attn", l.self_attention, parts)
			attention!("$(d).encoder_attn", l.cross_attention, parts)
			add!("$(d).fc1", l.fc1_weight)
			add!("$(d).fc2", l.fc2_weight)
		end
	end
	roberta && add!("decoder.lm_head.dense", network.head[1])
	layers
end

"""
    load_adapter(model::TrOCRRecogniser, folder) -> TrOCRRecogniser

The TrOCR model `model` with the LoRA adapter in `folder`, as peft saves one ([`save_adapter`](@ref), or peft's
`save_pretrained`), merged into a copy of its weights, as peft's `merge_and_unload` merges it: each layer adapted,
named as [`trocr_linear_layers`](@ref) names it, its weights plus its adapter's `scale * B * A`. The adapters of a ViT
encoder's pooler, which peft's `"all-linear"` adapts and the model does not use, are left out; any other layer the model
does not have is an error.
"""
function load_adapter(model::TrOCRRecogniser, folder::AbstractString)
	config, tensors = read_adapter(folder)
	names = filter!(n -> !occursin(r"(^|\.)pooler\.", n), Set(lora_layer_names(tensors)))
	encoder = any(n -> startswith(n, "encoder."), names)
	network = deepcopy(model.network)
	layers = trocr_linear_layers(network; encoder)
	unknown = setdiff(names, first.(layers))
	isempty(unknown) || throw(ArgumentError("$(folder)'s adapter adapts layers the model does not have: $(join(sort!(collect(unknown)), ", "))."))
	adapters = lora(layers, [l[2] for l in trocr_linear_layers(model.network; encoder)]; rank = Int(config["r"]),
		alpha = config["lora_alpha"], rslora = get(config, "use_rslora", false), targets = n -> n in names)
	read_adapter!(adapters, tensors)
	TrOCRRecogniser(network, model.tokens, model.special, model.generation, model.reading, model.metadata, model.folder, model.decoding)
end

"""The weights of `network` that fine-tuning trains, as [`trocr_named_parameters`](@ref) orders them; of a gradient, their gradients."""
trocr_parameters(network::TrOCRNetwork; encoder::Bool = true) = [p.array for p in trocr_named_parameters(network; encoder)]

"""The patches of the images `xs` (width, height, 3), each a column, row by row, as the encoder's convolution reads them, one line after another, written into `patches`."""
function trocr_patches!(patches::AbstractMatrix{Float32}, network, xs::AbstractVector{Array{Float32, 3}})
	p = network.patch
	across, down = network.width ÷ p, network.height ÷ p
	n = across * down
	for (l, x) in enumerate(xs), row in 0:down - 1, column in 0:across - 1
		copyto!(view(patches, :, (l - 1) * n + row * across + column + 1), view(x, column * p + 1:column * p + p, row * p + 1:row * p + p, :))
	end
	patches
end

"""
The softmax of each column of the scores `s` (keys, queries) times `scale`, in place; with `causal`, a query seeing no
key after its own place, those keys' probabilities 0.
"""
function trocr_scaled_softmax!(s::AbstractMatrix{Float32}, scale::Float32, causal::Bool)
	keys = size(s, 1)
	@inbounds for i in axes(s, 2)
		last = causal ? min(i, keys) : keys
		m = -Inf32
		for j in 1:last
			s[j, i] *= scale
			m = max(m, s[j, i])
		end
		total = 0.0f0
		for j in 1:last
			e = exp(s[j, i] - m)
			s[j, i] = e
			total += e
		end
		inverse = 1.0f0 / total
		for j in 1:last
			s[j, i] *= inverse
		end
		for j in last + 1:keys
			s[j, i] = 0.0f0
		end
	end
	s
end

"""
Multi-head attention of the queries `q` (width, queries) of one line to its keys `k` and values `v` (width, keys), in
`heads` heads, written into `out` (width, queries), each head's scores scaled after their product and, when `causal`,
a query seeing no key after its own place: each head's probabilities computed in `scores` (keys, queries) and not kept.
"""
function trocr_attention!(out::AbstractMatrix{Float32}, q::AbstractMatrix{Float32}, k::AbstractMatrix{Float32},
		v::AbstractMatrix{Float32}, heads::Int, causal::Bool, scores::AbstractMatrix{Float32})
	size_head = size(q, 1) ÷ heads
	scale = Float32(size_head^-0.5)
	for h in 1:heads
		rows = (h - 1) * size_head + 1:h * size_head
		LinearAlgebra.mul!(scores, transpose(view(k, rows, :)), view(q, rows, :))
		trocr_scaled_softmax!(scores, scale, causal)
		LinearAlgebra.mul!(view(out, rows, :), view(v, rows, :), scores)
	end
	out
end

"""
The gradients of `q`, `k` and `v` of [`trocr_attention!`](@ref) from `dout`, its output's, written into `dq`, `dk`
and `dv`: each head's probabilities computed again in `scores`, as the forward pass computed them, and the gradient of
its scores in `dscores`.
"""
function trocr_attention_backward!(dq::AbstractMatrix{Float32}, dk::AbstractMatrix{Float32}, dv::AbstractMatrix{Float32},
		dout::AbstractMatrix{Float32}, q::AbstractMatrix{Float32}, k::AbstractMatrix{Float32}, v::AbstractMatrix{Float32},
		heads::Int, causal::Bool, scores::AbstractMatrix{Float32}, dscores::AbstractMatrix{Float32})
	size_head = size(q, 1) ÷ heads
	scale = Float32(size_head^-0.5)
	for h in 1:heads
		rows = (h - 1) * size_head + 1:h * size_head
		P, dP = scores, dscores
		LinearAlgebra.mul!(P, transpose(view(k, rows, :)), view(q, rows, :))
		trocr_scaled_softmax!(P, scale, causal)
		LinearAlgebra.mul!(view(dv, rows, :), view(dout, rows, :), transpose(P))
		LinearAlgebra.mul!(dP, transpose(view(v, rows, :)), view(dout, rows, :))
		# the softmax over the keys of each query, then the scale; keys a query does not see have a probability of 0
		@inbounds for i in axes(P, 2)
			s = 0.0f0
			for j in axes(P, 1)
				s += P[j, i] * dP[j, i]
			end
			for j in axes(P, 1)
				dP[j, i] = P[j, i] * (dP[j, i] - s) * scale
			end
		end
		LinearAlgebra.mul!(view(dk, rows, :), view(q, rows, :), transpose(dP))
		LinearAlgebra.mul!(view(dq, rows, :), view(k, rows, :), dP)
	end
	dq, dk, dv
end

"""`normed .* norm.weight .+ norm.bias`, a layer normalisation's output from its normalised values, written into `y`."""
renormed!(y::AbstractMatrix{Float32}, norm::LayerNorm, normed::AbstractMatrix{Float32}) = (y .= normed .* norm.weight .+ norm.bias)

"""Each row's sum of `d` added to `b`."""
function add_row_sums!(b::AbstractVector{Float32}, d::AbstractMatrix{Float32})
	@inbounds for j in axes(d, 2), i in axes(d, 1)
		b[i] += d[i, j]
	end
	b
end

"""
The gradient of the input of `norm` from `dy`, its output's, and its forward pass's normalised values and inverse
deviations, written into `dx` (added to it with `add`), as `layer_norm_backward!` computes it; its weights' added to `g`.
"""
function trocr_norm_backward!(dx::AbstractMatrix{Float32}, g::LayerNorm, norm::LayerNorm, normed::AbstractMatrix{Float32},
		inverse::AbstractMatrix{Float32}, dy::AbstractMatrix{Float32}; add::Bool = false)
	n = Float32(size(dy, 1))
	w = norm.weight
	@inbounds for j in axes(dy, 2)
		s1, s2 = 0.0f0, 0.0f0
		for i in axes(dy, 1)
			g.weight[i] += dy[i, j] * normed[i, j]
			g.bias[i] += dy[i, j]
			d = dy[i, j] * w[i]
			s1 += d
			s2 += d * normed[i, j]
		end
		m1, m2, r = s1 / n, s2 / n, inverse[1, j]
		for i in axes(dy, 1)
			value = r * (dy[i, j] * w[i] - m1 - normed[i, j] * m2)
			dx[i, j] = add ? dx[i, j] + value : value
		end
	end
	dx
end

"""`weight * x .+ bias`, written into `y`."""
function affine_into!(y::AbstractMatrix{Float32}, weight::AbstractMatrix{Float32}, bias::AbstractVector{Float32}, x::AbstractMatrix{Float32})
	LinearAlgebra.mul!(y, weight, x)
	y .+= bias
end

"""
The decoder of `network` in training on the encoder's output `memory` (width, `places` of each line, one line after
another), given the tokens `inputs` of each line and to write `targets` (the inputs one place to the left), with a
dropout of `p` drawn from `seed` (none without one), as transformers' `TrOCRDecoder` drops: after the normalisation of
the embeddings, after each attention and after the feed-forward layer, each before it is added to its input. The sum
over the tokens of their cross-entropy; the gradients of the decoder's weights, times `scale`, added to `g`, and the
gradient of `memory`, times `scale`, returned, in the arrays of `workspace`. The attention's probabilities, GELU and
the dropout are computed again in the backward pass, not kept.

A RoBERTa decoder, as transformers' `RobertaForCausalLM` in a `VisionEncoderDecoderModel`: `memory` through the layer
from the encoder's width to the decoder's (`enc_to_dec_proj`) first, when it has one; each token's embedding its word's,
that of the token type 0 and that of its position, RoBERTa's, numbered from its padding index as
`create_position_ids_from_input_ids` numbers them (a token of that index at the padding position, the others counted
without it); its head (dense, GELU, normalisation) before the output layer, which the dropout does not reach. RoBERTa's
dropout of the attention's probabilities is not applied.

The gradients of the weights of the layers `lora` adapts go to their adapters ([`add_weight_gradient!`](@ref)).
"""
function trocr_decoder_gradient!(g::TrOCRNetwork, network::TrOCRNetwork, memory::AbstractMatrix{Float32}, places::Int,
		inputs::AbstractVector{<:AbstractVector{Int}}, targets::AbstractVector{<:AbstractVector{Int}}, seed, p::Float32, scale::Float32;
		workspace = nothing, lora = nothing)
	lines = length(inputs)
	roberta = network.head !== nothing
	starts = cumsum([0; length.(inputs)])
	columns = starts[end]
	span(l) = starts[l] + 1:starts[l + 1]
	memory_span(l) = (l - 1) * places + 1:l * places
	width, hidden_width = size(network.embedding, 1), size(first(network.layers).fc1_weight, 1)
	wide() = kept_array(workspace, (width, columns))
	tokens = reduce(vcat, inputs)
	padding = network.padding_token
	place = roberta ? reduce(vcat, [[t == padding ? padding + 1 : padding + 1 + c for (t, c) in zip(i, cumsum(i .!= padding))] for i in inputs]) :
		reduce(vcat, [collect(0:length(i) - 1) for i in inputs]) .+ positions_offset(network)
	# the image as the decoder's attention to it takes it, through the bridge from the encoder's width to the decoder's
	cross = network.bridge === nothing ? memory :
		affine_into!(kept_array(workspace, (width, size(memory, 2))), network.bridge[1], network.bridge[2], memory)
	x0 = passed_array(workspace, 1, (width, columns))
	for t in 1:columns
		if isempty(network.token_type)
			view(x0, :, t) .= view(network.embedding, :, tokens[t] + 1) .+ view(network.positions, :, place[t])
		else
			view(x0, :, t) .= view(network.embedding, :, tokens[t] + 1) .+ network.token_type .+ view(network.positions, :, place[t])
		end
	end
	x, normed0 = wide(), wide()
	_, _, inverse0 = layer_norm_forward(network.embedding_norm, x0; out = x, normed = normed0)
	trocr_drop!(x, seed, p, TROCR_SITE)
	self_scores = [kept_array(workspace, (length(i), length(i))) for i in inputs]
	cross_scores = [kept_array(workspace, (places, length(i))) for i in inputs]
	saved = Vector{Any}(undef, length(network.layers))
	for (i, layer) in enumerate(network.layers)
		a, c = layer.self_attention, layer.cross_attention
		site = TROCR_SITE + 10i
		# the attention of each token to those before it
		q1, k1, v1, a1 = wide(), wide(), wide(), wide()
		affine_into!(q1, a.q_weight, a.q_bias, x)
		affine_into!(k1, a.k_weight, a.k_bias, x)
		affine_into!(v1, a.v_weight, a.v_bias, x)
		Threads.@threads for l in 1:lines
			r = span(l)
			trocr_attention!(view(a1, :, r), view(q1, :, r), view(k1, :, r), view(v1, :, r), a.heads, true, self_scores[l])
		end
		s = trocr_drop!(affine_into!(passed_array(workspace, 1, (width, columns)), a.out_weight, a.out_bias, a1), seed, p, site + 1)
		s .+= x
		y1, normed1 = wide(), wide()
		_, _, inverse1 = layer_norm_forward(layer.self_norm, s; out = y1, normed = normed1)
		# the attention to the image
		q2, a2 = wide(), wide()
		affine_into!(q2, c.q_weight, c.q_bias, y1)
		k2, v2 = kept_array(workspace, (width, size(cross, 2))), kept_array(workspace, (width, size(cross, 2)))
		affine_into!(k2, c.k_weight, c.k_bias, cross)
		affine_into!(v2, c.v_weight, c.v_bias, cross)
		Threads.@threads for l in 1:lines
			r, m = span(l), memory_span(l)
			trocr_attention!(view(a2, :, r), view(q2, :, r), view(k2, :, m), view(v2, :, m), c.heads, false, cross_scores[l])
		end
		s = trocr_drop!(affine_into!(passed_array(workspace, 1, (width, columns)), c.out_weight, c.out_bias, a2), seed, p, site + 2)
		s .+= y1
		y2, normed2 = wide(), wide()
		_, _, inverse2 = layer_norm_forward(layer.cross_norm, s; out = y2, normed = normed2)
		# the feed-forward layer
		hidden = affine_into!(kept_array(workspace, (hidden_width, columns)), layer.fc1_weight, layer.fc1_bias, y2)
		activated, derivative = passed_array(workspace, 2, (hidden_width, columns)), passed_array(workspace, 3, (hidden_width, columns))
		gelu_with_derivative!(copyto!(activated, hidden), derivative)
		s = trocr_drop!(affine_into!(passed_array(workspace, 1, (width, columns)), layer.fc2_weight, layer.fc2_bias, activated), seed, p, site + 3)
		s .+= y2
		y3, normed3 = wide(), wide()
		_, _, inverse3 = layer_norm_forward(layer.final_norm, s; out = y3, normed = normed3)
		saved[i] = (x = x, q1 = q1, k1 = k1, v1 = v1, a1 = a1, normed1 = normed1, inverse1 = inverse1, y1 = y1, q2 = q2,
			k2 = k2, v2 = v2, a2 = a2, normed2 = normed2, inverse2 = inverse2, y2 = y2, hidden = hidden, normed3 = normed3,
			inverse3 = inverse3, site = site)
		x = y3
	end
	# RoBERTa's head before the output layer: dense, GELU, normalisation
	last_hidden = x
	if roberta
		head_weight, head_bias, head_norm = network.head
		head_hidden = affine_into!(kept_array(workspace, (width, columns)), head_weight, head_bias, x)
		activated, derivative = passed_array(workspace, 2, (width, columns)), passed_array(workspace, 3, (width, columns))
		gelu_with_derivative!(copyto!(activated, head_hidden), derivative)
		x, head_normed = wide(), wide()
		_, _, head_inverse = layer_norm_forward(head_norm, activated; out = x, normed = head_normed)
	end
	# the cross-entropy of each token, and its gradient, the logits' softmax less 1 at the token to write
	tied = trocr_tied(network)
	logits = affine_into!(passed_array(workspace, 1, (size(network.output_weight, 1), columns)), network.output_weight, network.output_bias, x)
	target = reduce(vcat, targets)
	loss = 0.0
	@inbounds for t in 1:columns
		column = view(logits, :, t)
		m = maximum(column)
		total = 0.0f0
		for v in column
			total += exp(v - m)
		end
		logsum = m + log(total)
		loss += logsum - column[target[t] + 1]
		for j in eachindex(column)
			column[j] = exp(column[j] - logsum) * scale
		end
		column[target[t] + 1] -= scale
	end
	dlogits = logits
	if tied
		# the output layer, the embeddings' transpose: its gradient added to theirs; RoBERTa's keeps a bias of its own
		LinearAlgebra.mul!(g.embedding, x, transpose(dlogits), 1.0f0, 1.0f0)
		roberta && add_row_sums!(g.output_bias, dlogits)
	else
		add_weight_gradient!(g.output_weight, dlogits, x, lora)
		add_row_sums!(g.output_bias, dlogits)
	end
	dx = LinearAlgebra.mul!(passed_array(workspace, 2, (width, columns)), transpose(network.output_weight), dlogits)
	if roberta
		# the head, GELU computed again from its input
		gw, gb, gn = g.head
		dnormed = trocr_norm_backward!(passed_array(workspace, 3, (width, columns)), gn, head_norm, head_normed, head_inverse, dx)
		activated, derivative = passed_array(workspace, 4, (width, columns)), passed_array(workspace, 5, (width, columns))
		gelu_with_derivative!(copyto!(activated, head_hidden), derivative)
		dnormed .*= derivative
		add_weight_gradient!(gw, dnormed, last_hidden, lora)
		add_row_sums!(gb, dnormed)
		dx = LinearAlgebra.mul!(passed_array(workspace, 2, (width, columns)), transpose(head_weight), dnormed)
	end
	dcross = fill!(kept_array(workspace, size(cross)), 0.0f0)
	self_dscores = [kept_array(workspace, (length(i), length(i))) for i in inputs]
	cross_dscores = [kept_array(workspace, (places, length(i))) for i in inputs]
	for i in reverse(eachindex(network.layers))
		layer, gl, s = network.layers[i], g.layers[i], saved[i]
		# the feed-forward layer, GELU computed again from its input
		dz3 = trocr_norm_backward!(passed_array(workspace, 1, (width, columns)), gl.final_norm, layer.final_norm, s.normed3, s.inverse3, dx)
		ds3 = trocr_drop!(copyto!(passed_array(workspace, 2, (width, columns)), dz3), seed, p, s.site + 3)
		activated, derivative = passed_array(workspace, 3, (hidden_width, columns)), passed_array(workspace, 4, (hidden_width, columns))
		gelu_with_derivative!(copyto!(activated, s.hidden), derivative)
		add_weight_gradient!(gl.fc2_weight, ds3, activated, lora)
		add_row_sums!(gl.fc2_bias, ds3)
		dhidden = LinearAlgebra.mul!(activated, transpose(layer.fc2_weight), ds3)
		dhidden .*= derivative
		add_weight_gradient!(gl.fc1_weight, dhidden, s.y2, lora)
		add_row_sums!(gl.fc1_bias, dhidden)
		dy2 = LinearAlgebra.mul!(dz3, transpose(layer.fc1_weight), dhidden, 1.0f0, 1.0f0)
		# the attention to the image
		c, gc = layer.cross_attention, gl.cross_attention
		dz2 = trocr_norm_backward!(passed_array(workspace, 2, (width, columns)), gl.cross_norm, layer.cross_norm, s.normed2, s.inverse2, dy2)
		ds2 = trocr_drop!(copyto!(passed_array(workspace, 3, (width, columns)), dz2), seed, p, s.site + 2)
		add_weight_gradient!(gc.out_weight, ds2, s.a2, lora)
		add_row_sums!(gc.out_bias, ds2)
		da2 = LinearAlgebra.mul!(passed_array(workspace, 4, (width, columns)), transpose(c.out_weight), ds2)
		dq2 = passed_array(workspace, 5, (width, columns))
		dk2, dv2 = passed_array(workspace, 6, size(s.k2)), passed_array(workspace, 7, size(s.v2))
		Threads.@threads for l in 1:lines
			r, m = span(l), memory_span(l)
			trocr_attention_backward!(view(dq2, :, r), view(dk2, :, m), view(dv2, :, m), view(da2, :, r), view(s.q2, :, r),
				view(s.k2, :, m), view(s.v2, :, m), c.heads, false, cross_scores[l], cross_dscores[l])
		end
		add_weight_gradient!(gc.k_weight, dk2, cross, lora)
		add_row_sums!(gc.k_bias, dk2)
		add_weight_gradient!(gc.v_weight, dv2, cross, lora)
		add_row_sums!(gc.v_bias, dv2)
		LinearAlgebra.mul!(dcross, transpose(c.k_weight), dk2, 1.0f0, 1.0f0)
		LinearAlgebra.mul!(dcross, transpose(c.v_weight), dv2, 1.0f0, 1.0f0)
		add_weight_gradient!(gc.q_weight, dq2, s.y1, lora)
		add_row_sums!(gc.q_bias, dq2)
		dy1 = LinearAlgebra.mul!(dz2, transpose(c.q_weight), dq2, 1.0f0, 1.0f0)
		# the attention of each token to those before it
		a, ga = layer.self_attention, gl.self_attention
		dz1 = trocr_norm_backward!(passed_array(workspace, 1, (width, columns)), gl.self_norm, layer.self_norm, s.normed1, s.inverse1, dy1)
		ds1 = trocr_drop!(copyto!(passed_array(workspace, 3, (width, columns)), dz1), seed, p, s.site + 1)
		add_weight_gradient!(ga.out_weight, ds1, s.a1, lora)
		add_row_sums!(ga.out_bias, ds1)
		da1 = LinearAlgebra.mul!(passed_array(workspace, 4, (width, columns)), transpose(a.out_weight), ds1)
		dq1, dk1, dv1 = (passed_array(workspace, j, (width, columns)) for j in 5:7)
		Threads.@threads for l in 1:lines
			r = span(l)
			trocr_attention_backward!(view(dq1, :, r), view(dk1, :, r), view(dv1, :, r), view(da1, :, r), view(s.q1, :, r),
				view(s.k1, :, r), view(s.v1, :, r), a.heads, true, self_scores[l], self_dscores[l])
		end
		for (d, gw, gbias) in ((dq1, ga.q_weight, ga.q_bias), (dk1, ga.k_weight, ga.k_bias), (dv1, ga.v_weight, ga.v_bias))
			add_weight_gradient!(gw, d, s.x, lora)
			add_row_sums!(gbias, d)
		end
		LinearAlgebra.mul!(dz1, transpose(a.q_weight), dq1, 1.0f0, 1.0f0)
		LinearAlgebra.mul!(dz1, transpose(a.k_weight), dk1, 1.0f0, 1.0f0)
		LinearAlgebra.mul!(dz1, transpose(a.v_weight), dv1, 1.0f0, 1.0f0)
		dx = copyto!(passed_array(workspace, 2, (width, columns)), dz1)
	end
	# the embeddings and positions of the tokens
	trocr_drop!(dx, seed, p, TROCR_SITE)
	dx0 = trocr_norm_backward!(passed_array(workspace, 1, (width, columns)), g.embedding_norm, network.embedding_norm, normed0, inverse0, dx)
	for t in 1:columns
		view(g.embedding, :, tokens[t] + 1) .+= view(dx0, :, t)
		view(g.positions, :, place[t]) .+= view(dx0, :, t)
	end
	isempty(network.token_type) || add_row_sums!(g.token_type, dx0)
	# the bridge from the encoder's width to the decoder's
	network.bridge === nothing && return loss, dcross
	add_weight_gradient!(g.bridge[1], dcross, memory, lora)
	add_row_sums!(g.bridge[2], dcross)
	loss, LinearAlgebra.mul!(kept_array(workspace, size(memory)), transpose(network.bridge[1]), dcross)
end

"""
The tokens a TrOCR decoder is given (`inputs`) and is to write (`targets`) to learn the tokens `labels` of a line
(from its start to its end, as [`encode`](@ref) gives them), as transformers' `shift_tokens_right` makes them: the
model's starting token, then the labels but the last.
"""
trocr_teacher(network::TrOCRNetwork, labels::AbstractVector{Int}) = (inputs = [network.start; labels[1:end - 1]], targets = collect(labels))

"""
	trocr_gradient!(g, network, images, labels; seed = nothing, dropout = 0.1f0, scale = 1.0f0, encoder = true,
		workspace = nothing, encoder_buffers = nothing, lora = nothing) -> loss

The gradient of the loss of `network` on the lines `images` (each (width, height, 3), as [`trocr_input`](@ref) prepares
it), whose texts are the tokens `labels` ([`encode`](@ref)), added to `g` ([`trocr_gradient_buffer`](@ref)), times
`scale`: the sum of the cross-entropy of each token written, the decoder given the tokens before it (teacher forcing),
with a dropout of `dropout` in the decoder drawn from `seed` (none without one), and, of an encoder of DINOv3's, its
patches' coordinates shifted, jittered and rescaled at random from `seed`, as transformers does in training mode. The lines are read together, side by
side, in the arrays of `workspace` ([`TrainingWorkspace`](@ref)), used again from call to call. Without `encoder`, the
encoder is not trained: its output is computed as in reading (in `encoder_buffers`, a [`TrOCREncoderBuffers`](@ref)
for as many lines, when given), and the gradient stops there. Of the layers that `lora` adapts ([`LoRA`](@ref)), whose
weights are empty in `g`, the gradients of their adapters, added to theirs. Returns the loss, the sum over the tokens.
"""
function trocr_gradient!(g::TrOCRNetwork, network::TrOCRNetwork, images::AbstractVector{Array{Float32, 3}},
		labels::AbstractVector{<:AbstractVector{Int}}; seed = nothing, dropout::Real = 0.1f0, scale::Real = 1.0f0, encoder::Bool = true,
		workspace = nothing, encoder_buffers = nothing, lora = nothing)
	workspace === nothing || (workspace.next = 1)
	places = vit_places(network)
	# DINOv3's rotary positions, their coordinates changed at random from the seed, as transformers does in training
	rope = network.rope === nothing ? nothing : seed === nothing ? (network.rope.cos, network.rope.sin) :
		vit_rope_tables(network.rope; rng = Random.Xoshiro(hash(seed, UInt(0x726f7065))))
	if encoder
		memory, saved = vit_forward(network, images; workspace, rope)
	else
		encoded = encoder_buffers === nothing ? trocr_encode(network, images; rope) : trocr_encode(network, images; buffers = encoder_buffers, rope)
		memory = kept_array(workspace, (size(first(encoded), 1), places * length(images)))
		for (l, e) in enumerate(encoded)
			copyto!(view(memory, :, (l - 1) * places + 1:l * places), e)
		end
	end
	taught = [trocr_teacher(network, l) for l in labels]
	loss, dmemory = trocr_decoder_gradient!(g, network, memory, places, [t.inputs for t in taught], [t.targets for t in taught],
		seed, Float32(dropout), Float32(scale); workspace, lora)
	encoder && vit_backward!(g, network, saved, dmemory; workspace, lora)
	loss
end

# A TrOCR model is trained on the box around a line's outline, as it reads a line
training_cut(model::TrOCRRecogniser, image::Array{UInt8, 3}, line::TextLine) = line_cut(model, image, line)

"""
The character error rate of `model` on the lines `lines`, each read whole by its beam search, as `recognise` reads a
line, and the texts read.
"""
function trocr_validation(model::TrOCRRecogniser, lines::AbstractVector{TrainingLine})
	outputs = trocr_read_lines(model, [network_input(model, line.image) for line in lines])
	texts = [join(c.text for c in decode(model, output)) for output in outputs]
	sum(edit_distance(text, line.text) for (text, line) in zip(texts, lines)) / max(1, sum(length(line.text) for line in lines)), texts
end

"""
The learning rate of transformers' `get_linear_schedule_with_warmup`, the Trainer's by default, at the step `step`
(from 0) of `total`: rising from 0 to `base` over the first `warmup` steps, then falling to 0 at the last.
"""
linear_rate(base::Float64, warmup::Int, total::Int, step::Int) =
	step < warmup ? base * step / max(1, warmup) : base * max(0.0, (total - step) / max(1, total - warmup))

"""
	fine_tune(model::TrOCRRecogniser, pages; validation = String[], kwargs...) -> (model, report)

The TrOCR model `model` trained further on the lines of `pages` (paths of ALTO or PAGE files, the (page, line) pairs of
[`draw_lines`](@ref), or [`TrainingLine`](@ref)s), as transformers' Trainer fine-tunes a `VisionEncoderDecoderModel`:
the text of each line in the tokens of the model's tokenizer, from its start to its end ([`encode`](@ref)), the
decoder given the tokens before each (teacher forcing), and the loss the cross-entropy of each token, averaged over the
tokens of a batch ([`trocr_gradient!`](@ref)). Each line is cut as the box around its outline and read whole, however
wide, as transformers reads a line. Each epoch, the lines in an order drawn anew, in batches of `batch_size`; the
gradient of each batch clipped to a norm of `clip`, then a step of AdamW. The lines of `validation` measure the model
after each epoch, read by its beam search, by their character error rate; without them, a random tenth of the lines
does (`partition`, the share kept for training). The model given is not changed: the model returned is that of the
epoch of the lowest character error rate.

Keywords, transformers' Trainer's defaults first:

- `learning_rate = 5e-5`, `weight_decay = 0`, `clip = 1.0` (`nothing`: not clipped): AdamW with PyTorch's rule, betas
  0.9 and 0.999, epsilon 1e-8.
- `schedule = :linear`: the learning rate falling linearly to 0 at the end of the last epoch, after rising from 0 over
  the first `warmup = 0` steps; `:constant`, the same after the warm-up.
- `batch_size = 8`: the lines of a step, the last batch of an epoch perhaps fewer; `lines_at_once = 2`: the lines of a
  batch read together, side by side, in each product of the weights, each line adding about 0.2 GB to what
  the training holds.
- `dropout = 0.1`: TrOCR's dropout in the decoder.
- `encoder = true`: the encoder trained with the decoder; with `false`, only the decoder, the encoder kept as it is,
  which takes about half the time of a step.
- `epochs = 10`: the most epochs trained; `lag = 3`: training stops before that once the character error rate on the
  validation lines has not fallen for `lag` epochs, after at least `min_epochs = 0`; `lag = nothing` trains every epoch.
- `normalisation` (or `normalization`): the Unicode form the texts are put in, `nothing` for as they are written.
- `label = "fine-tuned"` and `languages = ""`: where the model comes from, kept in its configuration ([`save_model`](@ref)),
  its label that of `model` followed by `:` and `label`. `base_label`, the label of `model`: by default that of the
  published model it is, else `unknown`.
- `lora = nothing`: with a rank, low-rank adapters of that rank trained in place of the weights ([`lora`](@ref)), of
  the layers `lora_targets = :all_linear` chooses ([`lora_target`](@ref), names as peft's `target_modules`), with
  `lora_alpha = 8` and `lora_rslora = false`, as peft's defaults; of the encoder's layers too with `encoder`. The
  model's weights, biases, normalisations and embeddings are not trained; the model returned has its adapters
  merged into its weights, and `report.lora` the adapters of the best epoch ([`save_adapter`](@ref)).
- `rng = Random.default_rng()`: the order of the lines, the dropout, the validation lines and LoRA's A drawn.
- `verbose = true`: a line for each epoch; `on_epoch = nothing`: called after each epoch as `on_epoch(report, best)`,
  `best` the model of the epoch when it is the best so far, else `nothing`.

Lines whose tokens are more than the decoder's positions are left out. `report` gives the epochs (each with its mean
training loss per token, the character and word error rates on the validation lines, its seconds and learning rate), the best of
them, and the numbers of lines trained and validated on and left out.
"""
function fine_tune(model::TrOCRRecogniser, pages::AbstractVector; validation::AbstractVector = String[],
		learning_rate::Real = 5e-5, weight_decay::Real = 0.0, clip::Union{Nothing, Real} = 1.0, schedule::Symbol = :linear,
		warmup::Int = 0, batch_size::Int = 8, lines_at_once::Int = 2, dropout::Real = 0.1, encoder::Bool = true,
		epochs::Int = 10, lag::Union{Nothing, Int} = 3, min_epochs::Int = 0, partition::Real = 0.9, normalisation = nothing,
		normalization = normalisation, label::AbstractString = "fine-tuned", languages::AbstractString = "",
		base_label::AbstractString = "", lora::Union{Nothing, Int} = nothing, lora_alpha::Real = 8, lora_rslora::Bool = false,
		lora_targets = :all_linear, rng = Random.default_rng(), verbose::Bool = true, on_epoch = nothing)
	epochs >= 1 && (lag === nothing || lag >= 1) && batch_size >= 1 && lines_at_once >= 1 && warmup >= 0 ||
		throw(ArgumentError("epochs, lag, batch_size and lines_at_once are 1 or more, and warmup 0 or more."))
	schedule in (:linear, :constant) || throw(ArgumentError("schedule is :linear or :constant, not $(repr(schedule))."))
	clip === nothing || clip > 0 || throw(ArgumentError("clip is a norm greater than 0, or nothing, not $(repr(clip))."))
	network = model.network
	tokenizer = trocr_tokenizer(trocr_tokenizer_path(model))
	form = normalization === nothing ? nothing : Symbol(normalization)
	train, skipped = training_set(model, pages, form; reorder = false)
	valid, skipped_validation = training_set(model, validation, form; reorder = false)
	if isempty(valid)
		order = Random.randperm(rng, length(train))
		kept = trunc(Int, length(train) * partition)
		train, valid = train[order[1:kept]], train[order[kept + 1:end]]
	end
	# the lines whose tokens the decoder has positions for
	most = size(network.positions, 2) - positions_offset(network) + 1
	train_labels = [encode(tokenizer, line.text) for line in train]
	fits = length.(train_labels) .<= most
	too_long = count(!, fits)
	train, train_labels = train[fits], train_labels[fits]
	isempty(train) && throw(ArgumentError("No lines to train on."))
	isempty(valid) && throw(ArgumentError("No lines to validate on."))
	weights_file = joinpath(model.folder, isfile(joinpath(model.folder, "model.safetensors")) ? "model.safetensors" : "pytorch_model.bin")
	base = model_origin(model.metadata, isfile(weights_file) ? bytes2hex(open(SHA.sha256, weights_file)) : "")
	isempty(base_label) && (base_label = isempty(base.label) ? "unknown" : base.label)
	origin = Dict{String, Any}("label" => string(base_label, ":", label), "base_model" => base_label,
		"training_data" => join(unique(dirname.(abspath.(source_pages(pages)))), "; "), "languages" => languages,
		"references" => base.references)
	tuned_model(n) = TrOCRRecogniser(n, model.tokens, model.special, model.generation, model.reading,
		merge(model.metadata, Dict{String, Any}("seshat" => origin)), model.folder, model.decoding)
	tuned = deepcopy(network)
	tied = trocr_tied(tuned)
	# with LoRA, the adapters of the layers chosen are trained, and nothing else; the gradient has no place for those
	# layers' weights, and the others' are computed but not used
	adapters = lora === nothing ? nothing : Seshat.lora(trocr_linear_layers(tuned; encoder), [l[2] for l in trocr_linear_layers(network; encoder)];
		rank = lora, alpha = lora_alpha, rslora = lora_rslora, targets = lora_targets, rng)
	frozen = adapters === nothing ? nothing : lora_frozen(adapters)
	gradient = trocr_gradient_buffer(tuned; encoder, frozen)
	adapters === nothing || lora_attach!(adapters, frozen)
	parameters = adapters === nothing ? trocr_parameters(tuned; encoder) : lora_parameters(adapters)
	gradients = adapters === nothing ? trocr_parameters(gradient; encoder) : lora_gradients(adapters)
	unused = adapters === nothing ? Array{Float32}[] : filter(!isempty, trocr_parameters(gradient; encoder))
	adapters === nothing || (origin["lora"] = Dict{String, Any}("rank" => lora, "alpha" => lora_alpha, "rslora" => lora_rslora,
		"layers" => length(adapters.adapters)))
	# the arrays of the passes, and of the encoder kept as it is, used again from batch to batch
	workspace = TrainingWorkspace()
	encoder_buffers = encoder ? nothing : TrOCREncoderBuffers(tuned, lines_at_once)
	rule = Optimisers.AdamW(Float64(learning_rate), (0.9, 0.999), Float64(weight_decay); couple = true)
	weighted = [(w, 1) for w in parameters]
	state = Optimiser(rule, weighted)
	total_steps = epochs * cld(length(train), batch_size)
	rate(step) = schedule === :linear ? linear_rate(Float64(learning_rate), warmup, total_steps, step) :
		step < warmup ? learning_rate * step / warmup : Float64(learning_rate)
	plural(n, word) = string(n, " ", word, n == 1 ? "" : "s")
	verbose && println("Training on ", plural(length(train), "line"), ", validating on ", plural(length(valid), "line"),
		too_long > 0 ? ", $(plural(too_long, "line")) left out as longer than the decoder's $(most) positions" : "",
		adapters === nothing ? "" : ", with LoRA of rank $(lora) on $(plural(length(adapters.adapters), "layer")) ($(lora_size(adapters)) weights)", ".")
	history = NamedTuple{(:epoch, :loss, :cer, :wer, :seconds, :learning_rate), Tuple{Int, Float64, Float64, Float64, Float64, Float64}}[]
	best, best_network, best_cer = 0, network, Inf
	# with LoRA, the adapters of the best epoch, not a copy of the network
	best_adapters = nothing
	report() = (epochs = copy(history), best = best, training_lines = length(train), validation_lines = length(valid),
		skipped = skipped + skipped_validation, too_long = too_long, lora = adapters)
	steps, score_to_beat, waiting = 0, Inf, 0
	for epoch in 1:epochs
		started = time()
		total, tokens = 0.0, 0
		r = rate(steps)
		for batch in Iterators.partition(Random.randperm(rng, length(train)), batch_size)
			foreach(g -> fill!(g, 0.0f0), gradients)
			foreach(g -> fill!(g, 0.0f0), unused)
			count_tokens = sum(length(train_labels[i]) for i in batch)
			for group in Iterators.partition(batch, lines_at_once)
				images = [trocr_input(tuned, network_input(model, train[i].image)) for i in group]
				total += trocr_gradient!(gradient, tuned, images, train_labels[group]; seed = rand(rng, UInt64), dropout,
					scale = 1.0f0 / count_tokens, encoder, workspace, encoder_buffers, lora = adapters)
			end
			tokens += count_tokens
			clip === nothing || clip!(gradients, weighted, Float64(clip))
			r = rate(steps)
			step!(state, weighted, gradients; rule = Optimisers.adjust(rule, r))
			if adapters === nothing
				# the output layer, the input embeddings' transpose, as transformers ties them
				tied && permutedims!(tuned.output_weight, tuned.embedding, (2, 1))
				# the positions added, interpolated again from their table, when the encoder is trained
				encoder && tuned.taps !== nothing && vit_positions!(tuned.position, tuned.table, tuned.taps)
			else
				# the adapters merged into the weights the network reads
				lora_merge!(adapters)
			end
			steps += 1
		end
		cer, texts = trocr_validation(tuned_model(tuned), valid)
		# the word error rate, the words split at spaces, as Kraken's validation counts them
		wer = sum(edit_distance(split(text), split(line.text)) for (text, line) in zip(texts, valid)) / max(1, sum(length(split(line.text)) for line in valid))
		push!(history, (epoch = epoch, loss = total / tokens, cer = cer, wer = wer, seconds = time() - started, learning_rate = r))
		verbose && println("Epoch ", epoch, ": mean loss ", round(total / tokens; digits = 4), " a token, CER ",
			round(100cer; digits = 2), "%, WER ", round(100wer; digits = 2), "%, ", round(time() - started; digits = 1), " s")
		verbose && flush(stdout)
		improved = cer < best_cer
		if improved
			best, best_cer = epoch, cer
			adapters === nothing ? (best_network = deepcopy(tuned)) : (best_adapters = lora_state(adapters))
		end
		# with LoRA, the model as it is now, which later epochs change
		on_epoch === nothing || on_epoch(report(), improved ? tuned_model(adapters === nothing ? best_network : tuned) : nothing)
		lag === nothing && continue
		if cer < score_to_beat
			score_to_beat, waiting = cer, 0
		else
			waiting += 1
			waiting >= lag && epoch >= min_epochs && break
		end
	end
	if best_adapters !== nothing
		# the adapters of the best epoch, merged into the weights
		lora_restore!(adapters, best_adapters)
		best_network = tuned
	end
	tuned_model(best_network), report()
end

# A TrOCR model is saved as a folder, as transformers saves one: in a training's progress, the folder `best`
saved_name(model::TrOCRRecogniser, stem::AbstractString) = stem
model_save_path(folder::AbstractString, name::AbstractString, model::TrOCRRecogniser) = joinpath(folder, name)

"""The `tokenizer.json` of the TrOCR model `model`: in its folder, or, of NDLkotenOCR's, in `decoder-roberta-v3` beside it."""
trocr_tokenizer_path(model::TrOCRRecogniser) = model.reading == :ndlkotenocr ?
	joinpath(dirname(model.folder), "decoder-roberta-v3", "tokenizer.json") : joinpath(model.folder, "tokenizer.json")

"""
	save_model(folder, model::TrOCRRecogniser) -> folder

Writes the TrOCR model `model` to the folder `folder`, made when it is not there, as transformers saves a
`VisionEncoderDecoderModel`, which transformers and [`load_trocr`](@ref) read: `model.safetensors`, the tensors of the
file it was read from with the weights as they now are, all named as there; `config.json`, its configuration, with the
token its texts start from (`decoder_start_token_id`), its beam search and, for a model fine-tuned by Seshat, where it
comes from (`seshat`); and the folder's `tokenizer.json`, `tokenizer_config.json`, `LICENSE.txt` and `NOTICE.md`, as they are.
Of a RoBERTa decoder, its output layer's bias written under both its names (`decoder.lm_head.bias` and
`decoder.lm_head.decoder.bias`), and, tied, its weights as the word embeddings' transpose.

A model of NDLkotenOCR's is saved as its folder `model-ver2`, which NDLkotenOCR and [`load_ndlkotenocr`](@ref) read:
`kotenseki-trocr-honkoku-ver2` with `pytorch_model.bin` (the tensors of 32-bit floats of the file it was read from,
the weights as they now are, written as `torch.save` writes them), `config.json` and `generation_config.json`, with
the token its texts start from and its beam search; `decoder-roberta-v3` with its `tokenizer.json`.
"""
function save_model(folder::AbstractString, model::TrOCRRecogniser)
	isfile(folder) && throw(ArgumentError("$(folder) is a file: a TrOCR model is saved as a folder."))
	ndl = model.reading == :ndlkotenocr
	source = joinpath(model.folder, isfile(joinpath(model.folder, "model.safetensors")) ? "model.safetensors" : "pytorch_model.bin")
	isfile(source) || throw(ArgumentError("$(model.folder) has no model.safetensors or pytorch_model.bin to save the weights in place of."))
	metadata, tensors = endswith(source, ".bin") ? (Dict{String, String}(), read_pytorch(source)) : read_safetensors(read(source), source)
	network = model.network
	for p in trocr_named_parameters(network)
		haskey(tensors, p.name) || error("$(source) has no tensor $(p.name) to put the trained one in place of.")
		t = tensors[p.name]
		values = vec(p.transposed ? permutedims(p.array) : p.array)
		if p.name in ("decoder.model.decoder.embed_tokens.weight", "decoder.roberta.embeddings.word_embeddings.weight",
				"decoder.roberta.embeddings.token_type_embeddings.weight")
			# the embeddings of the tokens the model writes, the file's first; of the token types, the first
			embedded = reshape(copy(t.values), size(p.array, 1), :)
			embedded[:, 1:size(p.array, 2)] = p.array
			values = vec(embedded)
		end
		length(values) == length(t.values) || error("$(p.name) has $(length(values)) values, and $(source) $(length(t.values)).")
		tensors[p.name] = Tensor(t.shape, values)
	end
	if network.head !== nothing
		# RoBERTa's output layer: its bias under its two names, its weights, tied, the word embeddings' transpose
		for name in ("decoder.lm_head.bias", "decoder.lm_head.decoder.bias")
			haskey(tensors, name) && (tensors[name] = Tensor(tensors[name].shape, copy(network.output_bias)))
		end
		name = "decoder.lm_head.decoder.weight"
		trocr_tied(network) && haskey(tensors, name) && (tensors[name] = Tensor(tensors[name].shape, vec(permutedims(network.output_weight))))
	end
	config = JSON.parsefile(joinpath(model.folder, "config.json"))
	config["decoder_start_token_id"] = network.start
	g = model.generation
	merge!(config, Dict("num_beams" => g.beams, "length_penalty" => g.length_penalty, "no_repeat_ngram_size" => g.no_repeat,
		"max_length" => g.max_length, "early_stopping" => g.early_stopping))
	own = Dict{String, Any}("decoder_start_token_id" => network.start)
	haskey(model.metadata, "seshat") && (own["origin"] = model.metadata["seshat"])
	haskey(model.metadata, "reads") && (own["reads"] = model.metadata["reads"])
	config["seshat"] = own
	if ndl
		into = joinpath(folder, "kotenseki-trocr-honkoku-ver2")
		mkpath(into)
		mkpath(joinpath(folder, "decoder-roberta-v3"))
		save_pytorch_object(joinpath(into, "pytorch_model.bin"), PickleDict(Pair{Any, Any}[name => tensors[name] for name in sort!(collect(keys(tensors)))], true))
		write(joinpath(into, "config.json"), JSON.json(config))
		generation = JSON.parsefile(joinpath(model.folder, "generation_config.json"))
		merge!(generation, Dict("decoder_start_token_id" => network.start, "num_beams" => g.beams, "length_penalty" => g.length_penalty,
			"no_repeat_ngram_size" => g.no_repeat, "max_length" => g.max_length, "early_stopping" => g.early_stopping))
		write(joinpath(into, "generation_config.json"), JSON.json(generation))
		tokenizer = trocr_tokenizer_path(model)
		abspath(tokenizer) == abspath(joinpath(folder, "decoder-roberta-v3", "tokenizer.json")) ||
			cp(tokenizer, joinpath(folder, "decoder-roberta-v3", "tokenizer.json"); force = true)
		# the licence and notice of model-ver2, or of the artifact that holds it
		for file in ("LICENSE.txt", "NOTICE.md"), at in (dirname(dirname(model.folder)), dirname(dirname(dirname(model.folder))))
			from = joinpath(at, file)
			if isfile(from) && abspath(from) != abspath(joinpath(folder, file))
				cp(from, joinpath(folder, file); force = true)
				break
			end
		end
		return folder
	end
	mkpath(folder)
	write_safetensors(joinpath(folder, "model.safetensors"), metadata, tensors)
	write(joinpath(folder, "config.json"), JSON.json(config))
	for file in ("tokenizer.json", "tokenizer_config.json", "processor_config.json", "preprocessor_config.json", "LICENSE.txt", "NOTICE.md")
		isfile(joinpath(model.folder, file)) && abspath(model.folder) != abspath(folder) &&
			cp(joinpath(model.folder, file), joinpath(folder, file); force = true)
	end
	folder
end
