# Ported from Hugging Face's transformers 5.8.1 (src/transformers/models/vit/modeling_vit.py,
# models/trocr/modeling_trocr.py, models/vision_encoder_decoder/modeling_vision_encoder_decoder.py,
# generation/utils.py and generation/logits_process.py, the beam search and its n-grams that may not repeat; and
# image_processing_backends.py and image_transforms.py, the image processor of PIL), Copyright 2018-2026 The Hugging
# Face Team and Microsoft Research, Apache License 2.0, changed in being written in Julia: see NOTICE.md.
#
# TrOCR reads a line as a whole: a Vision Transformer encodes the line image, scaled to a square, and a Transformer
# decoder writes its text token after token, each from the image and the tokens before it, by a beam search over the
# most probable texts (Li et al., 2023). Its tokens are pieces of words of a byte-level BPE vocabulary, as RoBERTa's.
# TRIDIS v2, a TrOCR model of medieval manuscripts (Torres Aguilar, 2024), is read as its README loads it into
# transformers: Microsoft's trocr-large-handwritten with an output layer of TRIDIS's 8000 tokens.

"""
The decoder layer of TrOCR, as BART's, normalised after each part: attention to the tokens before (`self_attention`,
then `self_norm`), attention to the image (`cross_attention`, then `cross_norm`), and the feed-forward layer of GELU
(`final_norm` after it), each added to its input.
"""
struct TrOCRDecoderLayer
	self_attention::PARSeqAttention
	self_norm::LayerNorm
	cross_attention::PARSeqAttention
	cross_norm::LayerNorm
	fc1_weight::Matrix{Float32}
	fc1_bias::Vector{Float32}
	fc2_weight::Matrix{Float32}
	fc2_bias::Vector{Float32}
	final_norm::LayerNorm
end

"""
A TrOCR network: its square input (`size` pixels), its encoder, a Vision Transformer (the patches, `patch` pixels
square, embedded by `patch_weight` and `patch_bias`, the `cls` token before them, their `position`, the `blocks` and the
last `norm`), and its decoder (the `embedding` of each token, the learned `positions`, from the third row as TrOCR
offsets them, `embedding_norm`, the `layers`, and the output layer, `output_weight` and `output_bias`, one output for
each token); the tokens that start (`start`) and end (`eos`) a text, and the one that pads it (`pad`); and the tensors
read from its file (`tensors`).
"""
struct TrOCRNetwork
	size::Int
	patch::Int
	patch_weight::Matrix{Float32}
	patch_bias::Vector{Float32}
	cls::Vector{Float32}
	position::Matrix{Float32}
	blocks::Vector{PARSeqBlock}
	norm::LayerNorm
	embedding::Matrix{Float32}
	positions::Matrix{Float32}
	embedding_norm::LayerNorm
	layers::Vector{TrOCRDecoderLayer}
	output_weight::Matrix{Float32}
	output_bias::Vector{Float32}
	start::Int
	eos::Int
	pad::Int
	tensors::Vector{NamedTuple{(:name, :shape, :dtype, :count), Tuple{String, Vector{Int}, String, Int}}}
end

"""
The beam search of TrOCR, as transformers' `generate` runs it: `beams` texts kept at each step, the score of a finished
text its log-probability over its length to the power `length_penalty`, no n-gram of `no_repeat` tokens written twice,
texts of `max_length` tokens at most (the starting one included), and, with `early_stopping`, a stop once `beams`
texts are finished.
"""
const TROCR_GENERATION = (beams = 3, length_penalty = 2.0, no_repeat = 3, max_length = 160, early_stopping = true)

"""
	TrOCRRecogniser

A recognition model of a TrOCR network, which reads a line as a whole ([`TrOCRNetwork`](@ref)): its `network`, the bytes
of each of its tokens (`tokens`, from token 0), which of them are special, as the start and end of a text (`special`),
its beam search (`generation`, as [`TROCR_GENERATION`](@ref)) and its `metadata`. Made by [`load_trocr`](@ref); run by
`recognise`.

A line is cut as the box around its outline and scaled to the network's square by Pillow's bilinear filter, as the
image processor of PIL in transformers scales it. TrOCR does not say where on the line it read a character: its
characters are spread evenly along the line. Its `network_output` is the probability of each token written (rows,
token 0 first), with the probability of the others 0, one column for each token.
"""
struct TrOCRRecogniser <: AbstractRecogniser
	network::TrOCRNetwork
	tokens::Vector{Vector{UInt8}}
	special::BitVector
	generation::NamedTuple
	metadata::Dict{String, Any}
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
The bytes of each token of the tokenizer `tokenizer.json` at `path` (from token 0), each read from its text by the
byte-level alphabet, and which of them are special; its model must be byte-level BPE, as RoBERTa's.
"""
function trocr_tokens(path::AbstractString)
	t = JSON.parse(read(path, String))
	t["model"]["type"] == "BPE" || error("$(path) is not a BPE tokenizer.")
	get(t["decoder"], "type", "") == "ByteLevel" || error("$(path) does not decode its tokens as bytes (ByteLevel).")
	vocabulary = t["model"]["vocab"]
	count = maximum(values(vocabulary)) + 1
	added = Dict(Int(a["id"]) => a for a in t["added_tokens"])
	count = max(count, isempty(added) ? 0 : maximum(keys(added)) + 1)
	alphabet = byte_level_bytes()
	tokens = [UInt8[] for _ in 1:count]
	special = falses(count)
	for (text, id) in vocabulary
		haskey(added, id) && continue
		tokens[id + 1] = [alphabet[c] for c in text]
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
`decoder.model.decoder.embed_tokens`, as many as it has outputs; its sizes from `config.json`, its numbers of heads
from it, its learned positions from their table, its encoder's normalisations of epsilon 1e-12 and its decoder's of
1e-5. `start` is the token a text starts from, 2 as Microsoft's generation configuration has it.
"""
function trocr_network(folder::AbstractString; start::Int = 2)
	config = JSON.parse(read(joinpath(folder, "config.json"), String))
	e, d = config["encoder"], config["decoder"]
	get(e, "qkv_bias", true) && error("The encoder of $(folder) has biases of its queries, keys and values, which Seshat does not read.")
	get(d, "scale_embedding", false) && error("The decoder of $(folder) scales its embeddings, which Seshat does not read.")
	get(d, "use_learned_position_embeddings", true) || error("The decoder of $(folder) has sinusoidal positions, which Seshat does not read.")
	get(e, "hidden_act", "gelu") == "gelu" && get(d, "activation_function", "gelu") == "gelu" ||
		error("$(folder) has an activation other than GELU, which Seshat does not read.")
	path = joinpath(folder, "model.safetensors")
	_, t = read_safetensors(read(path), path)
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
	patch = tensor("encoder.embeddings.patch_embeddings.projection.weight")
	p = patch.shape[end]
	patch_weight = permutedims(reshape(patch.values, :, width))
	position = reshape(copy(vector("encoder.embeddings.position_embeddings")), width, :)
	blocks = PARSeqBlock[]
	for i in 0:Int(e["num_hidden_layers"]) - 1
		b = "encoder.encoder.layer.$(i)"
		attention = PARSeqAttention(matrix("$(b).attention.attention.query.weight"), zero, matrix("$(b).attention.attention.key.weight"), zero,
			matrix("$(b).attention.attention.value.weight"), zero, matrix("$(b).attention.output.dense.weight"), vector("$(b).attention.output.dense.bias"), heads)
		push!(blocks, PARSeqBlock(norm("$(b).layernorm_before", eps), attention, norm("$(b).layernorm_after", eps), matrix("$(b).intermediate.dense.weight"),
			vector("$(b).intermediate.dense.bias"), matrix("$(b).output.dense.weight"), vector("$(b).output.dense.bias")))
	end
	decoder_heads = Int(d["decoder_attention_heads"])
	function attention(name)
		PARSeqAttention(matrix("$(name).q_proj.weight"), vector("$(name).q_proj.bias"), matrix("$(name).k_proj.weight"), vector("$(name).k_proj.bias"),
			matrix("$(name).v_proj.weight"), vector("$(name).v_proj.bias"), matrix("$(name).out_proj.weight"), vector("$(name).out_proj.bias"), decoder_heads)
	end
	layers = TrOCRDecoderLayer[]
	for i in 0:Int(d["decoder_layers"]) - 1
		l = "decoder.model.decoder.layers.$(i)"
		push!(layers, TrOCRDecoderLayer(attention("$(l).self_attn"), norm("$(l).self_attn_layer_norm", 1.0f-5), attention("$(l).encoder_attn"),
			norm("$(l).encoder_attn_layer_norm", 1.0f-5), matrix("$(l).fc1.weight"), vector("$(l).fc1.bias"), matrix("$(l).fc2.weight"),
			vector("$(l).fc2.bias"), norm("$(l).final_layer_norm", 1.0f-5)))
	end
	output_weight = matrix("decoder.output_projection.weight")
	outputs = size(output_weight, 1)
	embeddings = tensor("decoder.model.decoder.embed_tokens.weight")
	embeddings.shape[1] >= outputs || error("$(path) embeds $(embeddings.shape[1]) tokens, fewer than its $(outputs) outputs.")
	embedding = reshape(embeddings.values, width, :)[:, 1:outputs]
	positions = reshape(copy(vector("decoder.model.decoder.embed_positions.weight")), width, :)
	TrOCRNetwork(Int(e["image_size"]), p, patch_weight, vector("encoder.embeddings.patch_embeddings.projection.bias"),
		copy(vector("encoder.embeddings.cls_token")), position, blocks, norm("encoder.layernorm", eps), embedding, positions,
		norm("decoder.model.decoder.layernorm_embedding", 1.0f-5), layers, output_weight, vector("decoder.output_projection.bias"),
		start, Int(get(config, "eos_token_id", 2)), Int(get(config, "pad_token_id", 1)), found)
end

"""
	load_trocr(folder; start = 2, generation = TROCR_GENERATION) -> TrOCRRecogniser

The TrOCR model in `folder`, as transformers saves a `VisionEncoderDecoderModel` (`config.json`, `model.safetensors`,
`tokenizer.json`), read as TRIDIS v2's README loads it ([`trocr_network`](@ref)): a text starts from the token
`start`, and is read by the beam search `generation` ([`TROCR_GENERATION`](@ref), the README's).
"""
function load_trocr(folder::AbstractString; start::Int = 2, generation::NamedTuple = TROCR_GENERATION,
		metadata::AbstractDict = Dict{String, Any}())
	network = trocr_network(folder; start)
	tokens, special = trocr_tokens(joinpath(folder, "tokenizer.json"))
	length(tokens) >= length(network.output_bias) ||
		error("The tokenizer of $(folder) has $(length(tokens)) tokens, fewer than the $(length(network.output_bias)) outputs of its network.")
	TrOCRRecogniser(network, tokens, special, merge(TROCR_GENERATION, generation), Dict{String, Any}(metadata))
end

"""Whether `folder` holds a TrOCR model, a `VisionEncoderDecoderModel` of transformers with its weights and tokenizer."""
function is_trocr_folder(folder::AbstractString)
	isdir(folder) && all(f -> isfile(joinpath(folder, f)), ("config.json", "model.safetensors", "tokenizer.json")) || return false
	config = JSON.parse(read(joinpath(folder, "config.json"), String))
	get(config, "model_type", "") == "vision-encoder-decoder" && get(get(config, "decoder", Dict()), "model_type", "") == "trocr"
end

"""
The line image `image` (bands, width, height), of numbers from 0 to 255, as transformers' image processor of PIL
prepares it for `network` (width, height, 3): scaled to its square by Pillow's bilinear filter, in red, green and blue,
a grey image's band in all three, each x times 1/255 in `Float64`, then in `Float32` (x - 0.5) / 0.5.
"""
function trocr_input(network::TrOCRNetwork, image::AbstractArray{<:Real, 3})
	bands = size(image, 1)
	x = Array{Float32}(undef, network.size, network.size, 3)
	for band in 1:3
		scaled = resize(UInt8.(image[min(band, bands), :, :]), network.size, network.size; filter = :bilinear)
		x[:, :, band] = (Float32.(scaled .* 0.00392156862745098) .- 0.5f0) ./ 0.5f0
	end
	x
end

"""The image `x` (width, height, 3), as `trocr_input` prepares it, encoded by the Vision Transformer of `network` (width, the `cls` token then the patches)."""
function trocr_encode(network::TrOCRNetwork, x::Array{Float32, 3})
	p = network.patch
	across = down = network.size ÷ p
	patches = Matrix{Float32}(undef, p * p * 3, across * down)
	# the patches row by row, as the convolution's output is flattened
	for row in 0:down - 1, column in 0:across - 1
		patches[:, row * across + column + 1] = vec(view(x, column * p + 1:column * p + p, row * p + 1:row * p + p, :))
	end
	h = hcat(network.cls, network.patch_weight * patches .+ network.patch_bias) .+ network.position
	for b in network.blocks
		normed = b.norm1(h)
		a = b.attention
		h = h .+ attend(a, a.q_weight * normed, a.k_weight * normed, a.v_weight * normed, nothing)
		h = h .+ project(b.fc2_weight, b.fc2_bias, gelu.(project(b.fc1_weight, b.fc1_bias, b.norm2(h))))
	end
	network.norm(h)
end

"""
The keys and values the decoder's layers have computed of the tokens written so far, for each beam: `keys[l]` and
`values[l]` (width, tokens, beams) of layer `l`; and the keys and values of the image (`memory`), for each layer.
"""
struct TrOCRCache
	keys::Vector{Array{Float32, 3}}
	values::Vector{Array{Float32, 3}}
	memory::Vector{NTuple{2, Matrix{Float32}}}
end

function TrOCRCache(network::TrOCRNetwork, encoded::Matrix{Float32}, tokens::Int, beams::Int)
	width = size(network.embedding, 1)
	memory = [(project(l.cross_attention.k_weight, l.cross_attention.k_bias, encoded), project(l.cross_attention.v_weight, l.cross_attention.v_bias, encoded))
		for l in network.layers]
	TrOCRCache([zeros(Float32, width, tokens, beams) for _ in network.layers], [zeros(Float32, width, tokens, beams) for _ in network.layers], memory)
end

"""The cache of each beam taken from the beam `from[b]`, as transformers reorders its cache after each step."""
function reorder!(cache::TrOCRCache, from::AbstractVector{Int})
	for l in eachindex(cache.keys)
		cache.keys[l] = cache.keys[l][:, :, from]
		cache.values[l] = cache.values[l][:, :, from]
	end
	cache
end

"""
The outputs of the decoder of `network` (tokens, beams) for the token `tokens[b]` of each beam `b` at `position`
(from 0, the starting token's), given the tokens before it in `cache`, to which its keys and values are added.
"""
function trocr_step!(cache::TrOCRCache, network::TrOCRNetwork, tokens::AbstractVector{Int}, position::Int)
	x = network.embedding_norm(network.embedding[:, tokens .+ 1] .+ view(network.positions, :, position + 3))
	for (l, layer) in enumerate(network.layers)
		a = layer.self_attention
		normed = x
		cache.keys[l][:, position + 1, :] = project(a.k_weight, a.k_bias, normed)
		cache.values[l][:, position + 1, :] = project(a.v_weight, a.v_bias, normed)
		q = project(a.q_weight, a.q_bias, normed)
		out = similar(x)
		for b in axes(x, 2)
			out[:, b] = attend(a, q[:, b:b], view(cache.keys[l], :, 1:position + 1, b), view(cache.values[l], :, 1:position + 1, b), nothing)
		end
		x = layer.self_norm(x .+ out)
		c = layer.cross_attention
		keys, values = cache.memory[l]
		x = layer.cross_norm(x .+ attend(c, project(c.q_weight, c.q_bias, x), keys, values, nothing))
		x = layer.final_norm(x .+ project(layer.fc2_weight, layer.fc2_bias, gelu.(project(layer.fc1_weight, layer.fc1_bias, x))))
	end
	project(network.output_weight, network.output_bias, x)
end

"""PyTorch's `log_softmax` of the column `x`: x less its greatest value, less the logarithm of the sum of the exponentials."""
function log_softmax(x::AbstractVector{Float32})
	m = maximum(x)
	shifted = x .- m
	shifted .- log(sum(exp, shifted))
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
The tokens of the text `network` writes for the image it encoded as `encoded` (width, places), by the beam search
`generation`, as transformers 5.8.1's `_beam_search` runs it, for one image: at each step, the log-probabilities of
each beam's next token, those of banned n-grams -Inf, added to the beam's score; the `2 beams` best continuations, of
which those that end the text (or reach `max_length`) among the first `beams` are scored and kept among the finished
texts, the `beams` best of the others going on; the search stopping once no running text can beat the finished ones,
`beams` texts are finished, or every continuation ends. Returns the tokens of the best finished text after the
starting one, its end included, and the log-probability of each when it was written.
"""
function trocr_generate(network::TrOCRNetwork, encoded::Matrix{Float32}, generation::NamedTuple)
	B, max_length = generation.beams, generation.max_length
	lp, early = generation.length_penalty, generation.early_stopping
	K = 2B
	V = length(network.output_bias)
	running = fill(network.pad, max_length, B)
	running[1, :] .= network.start
	running_logp = zeros(Float32, max_length, B)
	running_scores = Float32[0; fill(-1.0f9, B - 1)]
	sequences, sequences_logp = copy(running), copy(running_logp)
	scores = fill(-1.0f9, B)
	finished = falses(B)
	unsatisfied = true
	cache = TrOCRCache(network, encoded, max_length, B)
	current = 1
	while true
		logits = trocr_step!(cache, network, view(running, current, :), current - 1)
		raw = similar(logits)
		for b in 1:B
			raw[:, b] = log_softmax(view(logits, :, b))
		end
		processed = copy(raw)
		for b in 1:B
			processed[banned_tokens(view(running, 1:current, b), generation.no_repeat) .+ 1, b] .= -Inf32
		end
		accumulated = vec(processed .+ transpose(running_scores))
		top = partialsortperm(accumulated, 1:K; rev = true)
		top_logp = accumulated[top]
		from = (top .- 1) .÷ V .+ 1
		token = (top .- 1) .% V
		top_sequences = running[:, from]
		top_sequences[current + 1, :] = token
		top_token_logp = running_logp[:, from]
		top_token_logp[current + 1, :] = [raw[token[k] + 1, from[k]] for k in 1:K]
		hits = (token .== network.eos) .| (current + 1 >= max_length)
		# the best continuations that do not end, which go on
		going = top_logp .+ Float32.(hits) .* -1.0f9
		next = partialsortperm(going, 1:B; rev = true)
		running = top_sequences[:, next]
		running_logp = top_token_logp[:, next]
		running_scores = going[next]
		# the continuations that end among the first B, scored by their length, kept among the finished
		ended = hits .& (1:K .<= B)
		normalised = top_logp .* (1.0f0 / Float32(Float64(current)^lp))
		normalised .+= Float32(all(finished) && early) * -1.0f9
		normalised .+= Float32(!unsatisfied) * -1.0f9
		normalised .+= Float32.(.!ended) .* -1.0f9
		merged = [scores; normalised]
		best = partialsortperm(merged, 1:B; rev = true)
		merged_sequences = hcat(sequences, top_sequences)
		merged_logp = hcat(sequences_logp, top_token_logp)
		merged_finished = [finished; ended]
		sequences, sequences_logp, scores, finished = merged_sequences[:, best], merged_logp[:, best], merged[best], merged_finished[best]
		reorder!(cache, from[next])
		current += 1
		length_best = generation.early_stopping == "never" && lp > 0 ? max_length - 1 : current - 1
		best_running = running_scores[1] * (1.0f0 / Float32(Float64(length_best)^lp))
		worst = [finished[b] ? minimum(scores) : -1.0f9 for b in 1:B]
		unsatisfied = unsatisfied && any(best_running .> worst)
		(unsatisfied && !(all(finished) && early) && !all(hits)) || break
	end
	stop = something(findnext(==(network.eos), view(sequences, :, 1), 2), max_length)
	sequences[2:stop, 1], sequences_logp[2:stop, 1]
end

line_image(model::TrOCRRecogniser, cut::Array{UInt8, 3}) = size(cut, 2) == 0 || size(cut, 3) == 0 ? nothing : cut

network_input(model::TrOCRRecogniser, image::Array{UInt8, 3}) = Float32.(image)

"""The line `line` of `image` as TrOCR reads it: the pixels of the box from the least to less than the greatest x and y of its outline, cut to the page."""
function line_cut(model::TrOCRRecogniser, image::Array{UInt8, 3}, line::TextLine)
	xs, ys = first.(line.boundary), last.(line.boundary)
	x0, x1 = clamp(minimum(xs), 0, size(image, 2)), clamp(maximum(xs), 0, size(image, 2))
	y0, y1 = clamp(minimum(ys), 0, size(image, 3)), clamp(maximum(ys), 0, size(image, 3))
	image[:, x0 + 1:x1, y0 + 1:y1]
end

"""
The tokens `model` writes for the line image `input` (bands, width, height), as a matrix (tokens, places): for each
token written, its probability in its row, the other rows 0, the end of the text included.
"""
function network_output(model::TrOCRRecogniser, input::Array{Float32, 3})
	network = model.network
	tokens, logp = trocr_generate(network, trocr_encode(network, trocr_input(network, input)), model.generation)
	output = zeros(Float32, length(network.output_bias), length(tokens))
	for (i, (t, l)) in enumerate(zip(tokens, logp))
		output[t + 1, i] = max(exp(l), nextfloat(0.0f0))
	end
	output
end

# transformers' `clean_up_tokenization`, each a text whose spaces are dropped, in its order
const CLEAN_UP_TOKENIZATION = [" .", " ?", " !", " ,", " ' ", " n't", " 'm", " 's", " 've", " 're"]

"""
The characters of the text of the tokens of `output`, each the token of its column, as transformers decodes them
(`skip_special_tokens`, `clean_up_tokenization_spaces`): the special tokens dropped, the bytes of the others joined and
read as UTF-8 (a byte that is not, U+FFFD), then the spaces of `CLEAN_UP_TOKENIZATION` dropped, as Python's `replace`
finds them; each character's confidence the probability of its token, its `first` and `last` the columns of the
tokens of its bytes.
"""
function decode(model::TrOCRRecogniser, output::AbstractMatrix{Float32})
	bytes = UInt8[]
	owner = Int[]
	for (i, column) in enumerate(eachcol(output))
		t = argmax(column) - 1
		model.special[t + 1] && continue
		append!(bytes, model.tokens[t + 1])
		append!(owner, fill(i, length(model.tokens[t + 1])))
	end
	text = String(copy(bytes))
	characters = Character[]
	for i in eachindex(text)
		c = text[i]
		last_byte = nextind(text, i) - 1
		first_column, last_column = owner[i], owner[last_byte]
		push!(characters, Character(isvalid(c) ? string(c) : "�", first_column, last_column, maximum(view(output, :, first_column))))
	end
	for pattern in CLEAN_UP_TOKENIZATION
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
of the square its encoder scales a line to, from its `config.json`, and as its `alphabet` the text of each of its
tokens, from its `tokenizer.json`, the special ones as written (`<s>`, `</s>`).
"""
function trocr_specification(folder::AbstractString)
	config = JSON.parse(read(joinpath(folder, "config.json"), String))
	tokens, _ = trocr_tokens(joinpath(folder, "tokenizer.json"))
	side = Int(config["encoder"]["image_size"])
	(task = "recognition", architecture = "TrOCR", vgsl = "", height = side, channels = 3, layers = vgsl_layer.(SubString{String}[]),
		alphabet = token_text.(tokens), normalisation = nothing, classes = Dict{String, Vector{String}}(),
		class_mapping = Dict{String, Dict{String, Int}}(), topline = nothing, bounding_regions = String[], widths = [side])
end

# The entries of a TrOCR model's metadata worth reading: its beam search and the token its texts start from
metadata_entries(model::TrOCRRecogniser) = Pair{String, Any}["normalization" => "as written",
	"beams" => model.generation.beams, "length_penalty" => model.generation.length_penalty,
	"no_repeat_ngram_size" => model.generation.no_repeat, "max_length" => model.generation.max_length,
	"early_stopping" => model.generation.early_stopping, "decoder_start_token_id" => model.network.start]

"""
The parts of the network of `model`, in order, each with what it is, its weights and its output (height, channels and
how many times narrower than the input it is), for `write_model_summary` and the checks: the patches embedded, the
blocks of the encoder, its normalisation, the embeddings of the decoder, its layers and its output layer.
"""
function trocr_layers(model::TrOCRRecogniser)
	n = model.network
	count(prefix) = sum(t -> t.count, (t for t in n.tensors if startswith(t.name, prefix)); init = 0)
	width = size(n.embedding, 1)
	down = n.size ÷ n.patch
	output(h, c, d) = Dict("height" => h, "channels" => c, "width_divisor" => d)
	layers = Dict{String, Any}[]
	push!(layers, Dict{String, Any}("kind" => "convolution", "name" => "encoder.embeddings", "kernel" => [n.patch, n.patch], "filters" => width,
		"stride" => [n.patch, n.patch], "weights" => count("encoder.embeddings."), "output" => output(down, width, n.patch)))
	for (i, b) in enumerate(n.blocks)
		push!(layers, Dict{String, Any}("kind" => "transformer", "name" => "encoder.encoder.layer.$(i - 1)", "heads" => b.attention.heads, "units" => width,
			"mlp" => length(b.fc1_bias), "weights" => count("encoder.encoder.layer.$(i - 1)."), "output" => output(down, width, n.patch)))
	end
	push!(layers, Dict{String, Any}("kind" => "layernorm", "name" => "encoder.layernorm", "weights" => count("encoder.layernorm."), "output" => output(down, width, n.patch)))
	push!(layers, Dict{String, Any}("kind" => "embedding", "name" => "decoder.model.decoder.embed_tokens", "tokens" => size(n.embedding, 2),
		"positions" => size(n.positions, 2) - 2, "weights" => length(n.embedding) + count("decoder.model.decoder.embed_positions.") +
		count("decoder.model.decoder.layernorm_embedding."), "output" => output(1, width, 1)))
	for (i, l) in enumerate(n.layers)
		push!(layers, Dict{String, Any}("kind" => "decoder", "name" => "decoder.model.decoder.layers.$(i - 1)", "heads" => l.self_attention.heads,
			"units" => width, "mlp" => length(l.fc1_bias), "weights" => count("decoder.model.decoder.layers.$(i - 1)."), "output" => output(1, width, 1)))
	end
	push!(layers, Dict{String, Any}("kind" => "linear", "name" => "decoder.output_projection", "outputs" => length(n.output_bias),
		"weights" => count("decoder.output_projection."), "output" => output(1, length(n.output_bias), 1)))
	layers
end

# The weights the network computes with: those of its layers, of which only the first rows of the input embeddings,
# one for each output
trocr_weights(model::TrOCRRecogniser) = sum(l -> l["weights"], trocr_layers(model))

function model_summary(model::TrOCRRecogniser, name::AbstractString)
	n = model.network
	Dict("name" => name, "model_type" => "recognition", "vgsl" => nothing, "architecture" => model_architecture(model),
		"input" => Dict("height" => n.size, "channels" => 3, "side" => n.size), "layers" => trocr_layers(model), "weights" => trocr_weights(model),
		"labels" => [label_summary(i - 1, text) for (i, text) in enumerate(labels(model))], "metadata" => metadata_summary(model),
		"tensors" => tensors_summary(model))
end

"""
	write_model_summary(path, model::TrOCRRecogniser; name = "", checks = nothing, source = nothing) -> path

Write to `path` a JSON description of the TrOCR model `model`, as for PARSeq: `architecture`, TrOCR, in place of a
VGSL specification, the parts of its network in `layers`, the side of the square it scales a line to, its tokens in
`labels`, and the tensors of its file it reads.
"""
function write_model_summary(path::AbstractString, model::TrOCRRecogniser; name::AbstractString = "", checks = nothing,
		source::Union{Nothing, AbstractString} = nothing)
	summary = model_summary(model, name)
	summary["record"] = model_record(model; name, source, weights = summary["weights"])
	checks === nothing || (summary["checks"] = checks_summary(checks))
	write(path, JSON.json(summary))
	path
end

"""
The shape of each tensor of `network` that TrOCR's architecture implies, by its name, as PyTorch's, given its width,
its blocks and layers, its input, its positions and `tokens`, its outputs, and the tokens its input embeddings hold:
the feed-forward layers four times as wide as the width, as TrOCR's sizes have them.
"""
function trocr_expected(network::TrOCRNetwork, tokens::Int, embedded::Int)
	d = size(network.embedding, 1)
	p = network.patch
	patches = (network.size ÷ p)^2
	e = "encoder.embeddings"
	shapes = Dict{String, Vector{Int}}("$(e).cls_token" => [1, 1, d], "$(e).patch_embeddings.projection.weight" => [d, 3, p, p],
		"$(e).patch_embeddings.projection.bias" => [d], "$(e).position_embeddings" => [1, patches + 1, d],
		"encoder.layernorm.weight" => [d], "encoder.layernorm.bias" => [d],
		"decoder.model.decoder.embed_tokens.weight" => [embedded, d], "decoder.model.decoder.embed_positions.weight" => [size(network.positions, 2), d],
		"decoder.model.decoder.layernorm_embedding.weight" => [d], "decoder.model.decoder.layernorm_embedding.bias" => [d],
		"decoder.output_projection.weight" => [tokens, d], "decoder.output_projection.bias" => [tokens])
	for i in 0:length(network.blocks) - 1
		b = "encoder.encoder.layer.$(i)"
		for name in ("attention.attention.query", "attention.attention.key", "attention.attention.value")
			shapes["$(b).$(name).weight"] = [d, d]
		end
		merge!(shapes, Dict("$(b).attention.output.dense.weight" => [d, d], "$(b).attention.output.dense.bias" => [d],
			"$(b).intermediate.dense.weight" => [4d, d], "$(b).intermediate.dense.bias" => [4d], "$(b).output.dense.weight" => [d, 4d],
			"$(b).output.dense.bias" => [d], "$(b).layernorm_before.weight" => [d], "$(b).layernorm_before.bias" => [d],
			"$(b).layernorm_after.weight" => [d], "$(b).layernorm_after.bias" => [d]))
	end
	for i in 0:length(network.layers) - 1
		l = "decoder.model.decoder.layers.$(i)"
		for attention in ("self_attn", "encoder_attn"), projection in ("q_proj", "k_proj", "v_proj", "out_proj")
			shapes["$(l).$(attention).$(projection).weight"] = [d, d]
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

"""
	check_model(model::TrOCRRecogniser; text = nothing, source = nothing) -> NamedTuple

The checks of the TrOCR model `model`, as [`check_model`](@ref) makes them of PARSeq: the tensors it reads, as its file
holds them, against the shapes TrOCR's architecture implies (`trocr_expected`), tensor by tensor; its tokens against
the outputs of its network, one for each; with `text`, the characters of `text` it cannot write, none, as its first
tokens are the 256 bytes; and the entries of its metadata. `source` is the folder it was loaded from.
"""
function check_model(model::TrOCRRecogniser; text::Union{AbstractString, Nothing} = nothing, source::Union{AbstractString, Nothing} = nothing)
	n = model.network
	outputs = length(n.output_bias)
	found = Dict(t.name => t.shape for t in n.tensors)
	embedded = first(get(found, "decoder.model.decoder.embed_tokens.weight", [outputs]))
	expected = trocr_expected(n, outputs, embedded)
	rows = Any[]
	for name in sort!(collect(union(keys(found), keys(expected))))
		e, f = get(expected, name, nothing), get(found, name, nothing)
		push!(rows, (index = length(rows) + 1, expected = e === nothing ? "" : join(e, "×"), found = f === nothing ? "" : join(f, "×"),
			layer = name, expected_weights = e === nothing ? Vector{Int}[] : [e], found_weights = f === nothing ? Vector{Int}[] : [f],
			matches = e !== nothing && e == f))
	end
	written = Set(UInt8(b) for t in model.tokens[1:outputs] if length(t) == 1 for b in t)
	coverage = nothing
	if text !== nothing
		wanted = count_characters(text, nothing)
		lacking = filter(((character, _),) -> !all(in(written), codeunits(string(character))), wanted)
		coverage = (form = nothing, characters = length(wanted), lacking = lacking,
			share = isempty(wanted) ? 0.0 : sum(last, lacking; init = 0) / sum(last, wanted))
	end
	unlabelled = [unit for unit in 1:outputs - 1 if isempty(model.tokens[unit + 1])]
	(architecture = rows, architecture_matches = all(row -> row.matches, rows), outputs = outputs, normalisation = nothing,
		coverage = coverage, metadata = metadata_entries(model), source = source === nothing ? nothing : String(source),
		same_file = false, expected_layers = trocr_layers(model), expected_input = (height = n.size, channels = 3),
		first_output = "the start of a text", network = "the network of TrOCR", unit = "tensor", task = "recognition", labels = outputs,
		alphabet_matches = length(model.tokens) >= outputs && isempty(unlabelled), blank_free = true, unlabelled = unlabelled,
		beyond = Int[])
end
