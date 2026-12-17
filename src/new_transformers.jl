# New models of TrOCR, a family Seshat reads in transformers' format and trains: the architecture, configuration and
# tokens of a published model, its weights drawn anew as transformers 5.27 draws those of a model it makes from a
# configuration (`PreTrainedModel._init_weights` and each family's own: models/vit and models/trocr), each tensor named
# and shaped as in the published file, which transformers and Seshat both read.

# ---------------------------------------------------------------------------------------------------------------------
# The published model a new one takes its architecture from
# ---------------------------------------------------------------------------------------------------------------------

"""The file of the published model `model` when it is installed, in its artifact or in Seshat's folder of models, else `nothing`."""
function installed_file(model::PublishedModel)
	if model.folder in FOLDER_MODELS
		return has_folder_model(model) ? joinpath(models_folder(), model.folder, model.file) : nothing
	end
	hash = Pkg.Artifacts.artifact_hash(model.folder, ARTIFACTS_TOML)
	(hash === nothing || !Pkg.Artifacts.artifact_exists(hash)) && return nothing
	path = joinpath(Pkg.Artifacts.artifact_path(hash), model.file)
	isfile(path) ? path : nothing
end

"""
The file of the published model `entry` (a name of `MODELS`): its installed copy, or, when it is not installed, the file
alone downloaded into the folder `into` from where it was published and checked against its SHA-256 checksum.
"""
function published_file(entry::Symbol, into::AbstractString)
	haskey(MODELS, entry) || throw(ArgumentError("Seshat has no published file $(entry)."))
	model = MODELS[entry]
	path = installed_file(model)
	path === nothing || return path
	path = joinpath(into, model.file)
	title, licence = artifact_description(model.folder)
	@info "Seshat downloads $(model.file) of $(title), from where it was published: $(model.url). Its licence is " *
		"$(licence) ($(first(artifact_licence(model.folder)))); its authors are named where it was published."
	Downloads.download(model.url, path)
	sum = bytes2hex(open(SHA.sha256, path))
	if sum != model.sha256
		rm(path)
		error("The file $(model.file), from $(model.url), has the SHA-256 checksum $(sum), not $(model.sha256).")
	end
	path
end

"""The bytes `from` to `to` (from 0) of the file at `url`, asked for as that range alone."""
function url_range(url::AbstractString, from::Integer, to::Integer)
	io = IOBuffer()
	Downloads.download(url, io; headers = ["Range" => "bytes=$(from)-$(to)"])
	bytes = take!(io)
	length(bytes) == to - from + 1 || error("$(url) did not give its bytes $(from) to $(to) alone, but $(length(bytes)) bytes.")
	bytes
end

"""
The header of the safetensors file of the published model `entry` (a name of `MODELS`): the name of each tensor with
its type and shape, from its installed file or, when it is not installed, from the first bytes of the file where it
was published, without its weights.
"""
function published_header(entry::Symbol)
	haskey(MODELS, entry) || throw(ArgumentError("Seshat has no published file $(entry)."))
	model = MODELS[entry]
	path = installed_file(model)
	bytes = if path === nothing
		n = ltoh(only(reinterpret(UInt64, url_range(model.url, 0, 7))))
		url_range(model.url, 8, 7 + Int(n))
	else
		open(io -> read(io, Int(ltoh(read(io, UInt64)))), path)
	end
	header = JSON.parse(String(bytes))
	delete!(header, "__metadata__")
	header
end

"""
The folder `folder` a new model is written to, made when it is not there; an error when it holds a model's weights
already, which a new model would replace.
"""
function new_model_folder(folder::AbstractString)
	isfile(folder) && throw(ArgumentError("$(folder) is a file: a new model is written to a folder."))
	isfile(joinpath(folder, "model.safetensors")) &&
		throw(ArgumentError("$(folder) holds a model already (model.safetensors); give a new folder."))
	mkpath(folder)
end

"""
The NOTICE.md of a new model of `family` in a folder, whose `files` (its configuration, its tokenizer) are those of the
published model of the artifact `name`, its weights drawn by Seshat; `more`, what it says of its other files.
"""
function new_model_notice(family::AbstractString, name::AbstractString, files::AbstractVector{<:AbstractString}; more::AbstractString = "")
	title, licence = artifact_description(name)
	"# A new $(family) model\n\nIts weights were drawn at random by Seshat.jl's `new_model` " *
		"(https://github.com/Trumpingtons/Seshat.jl), as transformers draws those of a new model. " *
		"Its $(join(files, ", ", " and ")) $(length(files) == 1 ? "is that" : "are those") of $(title), as published (licence: $(licence)); " *
		"its authors are named where it was published." * (isempty(more) ? "" : " " * more) * "\n"
end

# ---------------------------------------------------------------------------------------------------------------------
# The draws of transformers, each a tensor's values in PyTorch's order (the last dimension fastest)
# ---------------------------------------------------------------------------------------------------------------------

"""`n` values of a normal distribution of mean 0 and deviation `std`, as PyTorch's `normal_`."""
normal_values(rng::Random.AbstractRNG, n::Integer, std::Real) = randn(rng, Float32, n) .* Float32(std)

"""
`n` values of a normal distribution of mean 0 and deviation `std`, cut at `low` and `high`, as PyTorch's
`trunc_normal_`: each value outside drawn again.
"""
function truncated_normal_values(rng::Random.AbstractRNG, n::Integer, std::Real; low::Real = -2, high::Real = 2)
	values = normal_values(rng, n, std)
	for i in eachindex(values)
		while !(low <= values[i] <= high)
			values[i] = randn(rng, Float32) * Float32(std)
		end
	end
	values
end

"""
The values of a tensor of `shape` (PyTorch's order: outputs, inputs, then the kernel) by Xavier's uniform draw, as
PyTorch's `xavier_uniform_`: between ±√(6 / (fan in + fan out)), each fan its number of inputs or outputs times the
size of the kernel.
"""
function xavier_values(rng::Random.AbstractRNG, shape::AbstractVector{<:Integer})
	length(shape) >= 2 || error("Xavier's draw needs a tensor of two dimensions or more, not $(shape).")
	field = prod(shape[3:end]; init = 1)
	uniform_values(rng, prod(shape), sqrt(6 / ((shape[1] + shape[2]) * field)))
end

"""
The tensor of `shape` drawn by `rule`: `(:normal, std)`, `(:truncated, std)` (cut at ±2, as `trunc_normal_`),
`(:xavier,)`, `(:constant, value)`, `(:embedding, std, row)` (normal, the row `row` of the padding token, from 0,
zeros, as an embedding of a `padding_idx`), or `(:values, v)`, values given.
"""
function draw_tensor(rng::Random.AbstractRNG, rule::Tuple, shape::AbstractVector{<:Integer})
	n = prod(shape; init = 1)
	kind = first(rule)
	values = kind === :normal ? normal_values(rng, n, rule[2]) :
		kind === :truncated ? truncated_normal_values(rng, n, rule[2]) :
		kind === :xavier ? xavier_values(rng, shape) :
		kind === :constant ? fill(Float32(rule[2]), n) :
		kind === :embedding ? normal_values(rng, n, rule[2]) :
		kind === :values ? Float32.(rule[2]) : error("No draw $(kind).")
	if kind === :embedding && rule[3] !== nothing
		width = n ÷ shape[1]
		values[Int(rule[3]) * width + 1:(Int(rule[3]) + 1) * width] .= 0
	end
	length(values) == n || error("$(length(values)) values for a tensor of the shape $(shape).")
	Tensor(collect(Int, shape), values)
end

"""
Writes the safetensors file `path` of a new model with the tensors named and shaped as in `header` (a safetensors
file's header, the shapes of `shapes` in place of its own), each drawn by `rule(name, shape)` ([`draw_tensor`](@ref))
in the order of their names and written in 32-bit floats as it is drawn, so that the model is never held whole; and
the counts of batches of its batch normalisations (`num_batches_tracked`, 64-bit integers), 0. The file is as
`write_safetensors` writes one, its metadata `format` `pt`.
"""
function write_drawn_safetensors(path::AbstractString, rng::Random.AbstractRNG, header::AbstractDict, rule::Function;
		shapes::AbstractDict = Dict{String, Vector{Int}}())
	names = sort!(collect(keys(header)))
	out = Dict{String, Any}("__metadata__" => Dict("format" => "pt"))
	offset = 0
	for name in names
		entry = header[name]
		if entry["dtype"] == "I64"
			endswith(name, "num_batches_tracked") || error("The tensor $(name) is of 64-bit integers, which Seshat does not draw.")
			out[name] = Dict{String, Any}("dtype" => "I64", "shape" => Int[], "data_offsets" => [offset, offset + 8])
			offset += 8
			continue
		end
		shape = get(shapes, name, Int.(entry["shape"]))
		n = prod(shape; init = 1)
		out[name] = Dict{String, Any}("dtype" => "F32", "shape" => shape, "data_offsets" => [offset, offset + 4n])
		offset += 4n
	end
	text = JSON.json(out)
	text *= " "^(mod(-ncodeunits(text), 8))
	open(path, "w") do io
		write(io, htol(UInt64(ncodeunits(text))))
		write(io, text)
		for name in names
			if out[name]["dtype"] == "I64"
				write(io, htol(Int64(0)))
				continue
			end
			shape = out[name]["shape"]
			write(io, htol.(draw_tensor(rng, rule(name, shape), shape).values))
		end
	end
	path
end

# The normalisations of transformers' rule: weight 1 and bias 0, and for a batch normalisation its mean 0 and variance 1
norm_rule(name::AbstractString) = endswith(name, ".weight") || endswith(name, ".running_var") ? (:constant, 1) : (:constant, 0)

# ---------------------------------------------------------------------------------------------------------------------
# TrOCR
# ---------------------------------------------------------------------------------------------------------------------

"""
The draw of the tensor `name` of a new TrOCR model of the configuration `config`, as transformers draws a
`VisionEncoderDecoderModel` of a Vision Transformer and TrOCR's decoder: in the encoder (ViT's `_init_weights`), the
class token and the positions from a normal of deviation `initializer_range` cut at ±2, the layer normalisations 1
and 0, every other weight (convolution and linear layers) normal of that deviation, and the biases 0; in the decoder
(the general rule, of deviation `init_std`), the layer normalisations 1 and 0, the embeddings and every weight normal,
the embedding of the padding token 0, and the biases 0.
"""
function trocr_rule(name::AbstractString, shape, config::AbstractDict)
	e, d = config["encoder"], config["decoder"]
	if startswith(name, "encoder.")
		std = Float64(get(e, "initializer_range", 0.02))
		name in ("encoder.embeddings.cls_token", "encoder.embeddings.position_embeddings") && return (:truncated, std)
		occursin("layernorm", name) && return norm_rule(name)
		return endswith(name, ".bias") ? (:constant, 0) : (:normal, std)
	end
	std = Float64(get(d, "initializer_range", get(d, "init_std", 0.02)))
	(occursin("layer_norm", name) || occursin("layernorm", name)) && return norm_rule(name)
	endswith(name, ".bias") && return (:constant, 0)
	endswith(name, "embed_tokens.weight") && return (:embedding, std, get(d, "pad_token_id", nothing))
	(:normal, std)
end

"""
	new_model(TrOCRRecogniser, folder; base = :trocr_medieval_base, tokens = :base, vocabulary = 4000,
		normalization = nothing, rng = Random.default_rng()) -> TrOCRRecogniser

A TrOCR model with random weights, written to `folder` (made when it is not there) as transformers saves a
`VisionEncoderDecoderModel` (`model.safetensors`, `config.json` and `tokenizer.json`), which transformers and
[`load_trocr`](@ref) read and [`fine_tune`](@ref) trains: the architecture and configuration of the published TrOCR
model `base` (`:trocr_medieval_base`, of Microsoft's trocr-base, a ViT of 12 layers and a decoder of 12;
`:tridis_v2`, of trocr-large, 24 and 12; `:gujarati_ocr`; `:ru_trocr_1700s`; `:cyrillic_htr`), each of its tensors
drawn anew as transformers draws those of a model it makes from that configuration ([`trocr_rule`](@ref)), in Julia's
random numbers (`rng`). Only the configuration, the tokenizer and the header of the weights of `base` are read, from
its installed files or, when it is not installed, from where it was published. A model of a DINOv2 encoder or a
RoBERTa decoder, which Seshat does not fine-tune, is refused.

Its tokens (`tokens`) are:
- `:base`, those of `base` (the 50,265 of RoBERTa's byte-level BPE for TrOCR Medieval Base, learnt from English);
- `:xlm_roberta`, XLM-RoBERTa's, 250,002 pieces of a SentencePiece Unigram vocabulary of 100 languages, its
  `tokenizer.json` downloaded from where it was published (a character none of its pieces has is written as the
  unknown token);
- a vector of transcriptions (ALTO, PAGE or text files, or folders of them, read by [`transcription_text`](@ref)), a
  byte-level BPE of `vocabulary` tokens at most trained on their lines ([`train_bpe`](@ref)), first put in the Unicode
  normalisation form `normalization` (`:NFC`, `:NFD`, `:NFKC`, `:NFKD`, or `nothing`), in the form of `base`'s tokenizer.

The embeddings of the tokens, which are also the output layer, have one row for each token. With tokens other than
`base`'s, `tokenizer_config.json` says that transformers leaves the spaces of a text as they are
(`clean_up_tokenization_spaces`), as Seshat then reads them.
"""
function new_model(::Type{TrOCRRecogniser}, folder::AbstractString; base::Symbol = :trocr_medieval_base, tokens = :base,
		vocabulary::Integer = 4000, normalization::Union{Nothing, Symbol, AbstractString} = nothing,
		rng::Random.AbstractRNG = Random.default_rng())
	haskey(MODELS, Symbol(base, :_config)) && haskey(MODELS, Symbol(base, :_tokenizer)) && haskey(MODELS, Symbol(base, :_weights)) ||
		throw(ArgumentError("$(base) is not a published TrOCR model of Seshat's."))
	texts = String[]
	if tokens isa AbstractVector
		eltype(tokens) <: AbstractString || all(t -> t isa AbstractString, tokens) ||
			throw(ArgumentError("tokens is :base, :xlm_roberta or a vector of the files or folders of transcriptions to train them on."))
		vocabulary >= length(ROBERTA_SPECIALS) + 256 ||
			throw(ArgumentError("vocabulary is $(length(ROBERTA_SPECIALS) + 256) tokens at least: RoBERTa's 5 special tokens and the 256 of the bytes."))
		form = normalization === nothing ? nothing : Symbol(normalization)
		form in (nothing, :NFC, :NFD, :NFKC, :NFKD) || throw(ArgumentError("normalization is :NFC, :NFD, :NFKC, :NFKD or nothing."))
		for path in tokens, line in split(transcription_text(path), '\n')
			isempty(strip(line)) || push!(texts, form === nothing ? String(line) : Base.Unicode.normalize(String(line), form))
		end
		isempty(texts) && throw(ArgumentError("The transcriptions given have no lines to train the tokens on."))
	elseif !(tokens in (:base, :xlm_roberta))
		throw(ArgumentError("tokens is :base, :xlm_roberta or a vector of the files or folders of transcriptions to train them on."))
	end
	new_model_folder(folder)
	mktempdir() do scratch
		config_path = published_file(Symbol(base, :_config), scratch)
		config = JSON.parsefile(config_path)
		get(config, "model_type", "") == "vision-encoder-decoder" && get(config["encoder"], "model_type", "vit") == "vit" &&
			get(config["decoder"], "model_type", "") == "trocr" ||
			throw(ArgumentError("$(base) is not a TrOCR model of a Vision Transformer and TrOCR's decoder, the models Seshat fine-tunes."))
		base_tokenizer = published_file(Symbol(base, :_tokenizer), scratch)
		tokenizer = joinpath(folder, "tokenizer.json")
		more = ""
		if tokens === :base
			cp(base_tokenizer, tokenizer; force = true)
		elseif tokens === :xlm_roberta
			cp(published_file(:xlm_roberta_tokenizer, scratch), tokenizer; force = true)
			title, licence = artifact_description(MODELS[:xlm_roberta_tokenizer].folder)
			more = "Its tokenizer is $(title), as published (licence: $(licence))."
		else
			trocr_tokenizer(base_tokenizer) isa TrOCRTokenizer ||
				throw(ArgumentError("The tokenizer of $(base) is not a byte-level BPE, in whose form Seshat trains one."))
			pieces, merges = train_bpe(texts; vocabulary)
			write(tokenizer, JSON.json(bpe_tokenizer_json(JSON.parsefile(base_tokenizer), pieces, merges)))
			more = "Its tokenizer, a byte-level BPE of $(length(pieces)) tokens, was trained by Seshat.jl's `train_bpe` " *
				"on $(length(texts)) lines of transcriptions, in the form of that of the published model."
		end
		header = published_header(Symbol(base, :_weights))
		shapes = Dict{String, Vector{Int}}()
		if tokens !== :base
			# the embeddings of the tokens, and an output layer of its own, one row for each token; the start, the padding
			# and the end those of the configuration
			written, special = trocr_tokens(tokenizer)
			d = config["decoder"]
			for (key, text) in (("bos_token_id", "<s>"), ("pad_token_id", "<pad>"), ("eos_token_id", "</s>"))
				id = findfirst(==(Vector{UInt8}(codeunits(text))), written)
				id !== nothing && special[id] && id - 1 == d[key] ||
					error("The token $(text) of the tokenizer is not the token $(d[key]) of the configuration of $(base).")
			end
			n = length(written)
			for (name, entry) in header
				(endswith(name, "embed_tokens.weight") || endswith(name, "output_projection.weight")) && entry["shape"][1] == d["vocab_size"] &&
					(shapes[name] = [n, Int(entry["shape"][2])])
			end
			d["vocab_size"] = n
			haskey(config, "vocab_size") && (config["vocab_size"] = n)
			write(joinpath(folder, "tokenizer_config.json"), JSON.json(Dict("tokenizer_class" =>
				tokens === :xlm_roberta ? "XLMRobertaTokenizer" : "RobertaTokenizer", "clean_up_tokenization_spaces" => false)))
		end
		write_drawn_safetensors(joinpath(folder, "model.safetensors"), rng, header, (name, shape) -> trocr_rule(name, shape, config); shapes)
		# the token its texts start from, as Seshat reads the published model, kept with the model's origin
		start = get(published_trocr(dirname(config_path)), :start, 2)
		config["seshat"] = Dict{String, Any}("decoder_start_token_id" => start,
			"origin" => Dict{String, Any}("label" => "new", "base_model" => MODELS[Symbol(base, :_weights)].label))
		write(joinpath(folder, "config.json"), JSON.json(config))
		files = tokens === :base ? ["configuration", "tokenizer"] : ["configuration"]
		write(joinpath(folder, "NOTICE.md"), new_model_notice("TrOCR", MODELS[Symbol(base, :_weights)].folder, files; more))
	end
	load_trocr(folder; published_trocr(folder)...)
end
