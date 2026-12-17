# The training of PaddleOCR-VL: the sequence its decoder is trained on, the prompt, the image's tokens in it and the
# text it is to write, and its decoder's forward pass over it, that of a decoder of the Llama family
# (causal_decoder.jl), with PaddleOCR-VL's rotary positions; its vision encoder and projector in training, those of the
# SigLIP family (vision_encoder.jl); and the loss and gradients of the whole model, encoder and decoder together.

"""
	paddleocrvl_sequence(network, prompt, image, rows, columns, text) -> (x, positions, outputs)

The sequence PaddleOCR-VL's decoder is trained on to write the tokens `text` (ids from 0, the end of the text last)
after `prompt`, its image tokens standing for `image` (the projector's output on a grid of `rows` by `columns`
blocks): the prompt and every token of `text` but the last, embedded (`x`, width by tokens), as the decoder is given
them when it writes each token of `text` after those before it; their `positions` (3, tokens), those of `text` after
the prompt counting on from its greatest, the same in the three sections, as [`paddleocrvl_generate`](@ref) gives
them; and the columns whose outputs are to be the tokens of `text` (`outputs`), the last of the prompt and each of
`text` but its last.
"""
function paddleocrvl_sequence(network::PaddleOCRVLNetwork, prompt::AbstractVector{Int}, image::AbstractMatrix{Float32},
		rows::Int, columns::Int, text::AbstractVector{Int})
	isempty(text) && throw(ArgumentError("A sequence to train on needs at least one token to write."))
	embedded, placed = paddleocrvl_embed(network, prompt, image, rows, columns)
	given = text[1:end - 1]
	x = hcat(embedded, paddleocrvl_embedding(network, collect(Int, given)))
	next = maximum(placed) + 1
	positions = hcat(placed, repeat(transpose(next:next + length(given) - 1), 3))
	x, positions, length(prompt):length(prompt) + length(given)
end

"""
	paddleocrvl_decoder_forward(network, x, positions, outputs) -> (logits, saved)

PaddleOCR-VL's decoder (ERNIE-4.5) in training on the embedded tokens `x` (width, tokens) at `positions` (3, tokens),
all at once, each token attending to those before it and to itself, as [`causal_decoder_forward`](@ref) computes a
decoder of the Llama family, its rotary angles those of the three sections of time, row and column
([`paddleocrvl_angles`](@ref)): the `logits` of the columns `outputs`, as [`paddleocrvl_decode!`](@ref) gives them
one token at a time, and what the backward pass reads (`saved`).
"""
function paddleocrvl_decoder_forward(network::PaddleOCRVLNetwork, x::AbstractMatrix{Float32}, positions::AbstractMatrix{Int},
		outputs::AbstractVector{Int})
	size(positions, 2) == size(x, 2) || throw(DimensionMismatch("$(size(x, 2)) tokens for $(size(positions, 2)) positions."))
	cosines, sines = paddleocrvl_angles(network, positions)
	causal_decoder_forward(network.layers, x, cosines, sines, outputs; heads = network.heads, kv_heads = network.kv_heads,
		head_size = network.head_size, eps = network.rms_eps, norm = network.norm, output_weight = network.output_weight)
end

"""
	paddleocrvl_targets(model, text) -> Vector{Int}

The tokens PaddleOCR-VL is trained to write for the text `text`, ids from 0: its tokens, as the model's tokenizer
encodes it, then the end of the text, which the model writes when it has done. Given to
[`paddleocrvl_sequence`](@ref), they are the line's tokens of the sequence; their loss, the cross-entropy of each
([`token_cross_entropy!`](@ref), rows from 1) at the columns `outputs` the sequence gives, is of the line's tokens and
its end alone, not of the prompt's or the image's.
"""
paddleocrvl_targets(model::PaddleOCRVLRecogniser, text::AbstractString) = [encode(model.tokenizer, text); model.network.eos]

"""
	paddleocrvl_decoder_gradient!(gradients, network, x, positions, outputs, targets; scale = 1) -> (loss, dx)

The loss of PaddleOCR-VL's decoder on the embedded sequence `x` at `positions` ([`paddleocrvl_sequence`](@ref)), the
cross-entropy of `targets` (rows from 1, as `paddleocrvl_targets(model, text) .+ 1`) at the columns `outputs`, and
its gradients times `scale`, as [`causal_decoder_gradient!`](@ref) computes those of a decoder of the Llama family:
the parameters' given to `gradients` ([`ParameterGradients`](@ref)), and that of `x`, returned, which goes on to the
image's tokens.
"""
function paddleocrvl_decoder_gradient!(gradients::ParameterGradients, network::PaddleOCRVLNetwork, x::AbstractMatrix{Float32},
		positions::AbstractMatrix{Int}, outputs::AbstractVector{Int}, targets::AbstractVector{<:Integer}; scale::Real = 1)
	cosines, sines = paddleocrvl_angles(network, positions)
	causal_decoder_gradient!(gradients, network.layers, x, cosines, sines, outputs, targets; scale, heads = network.heads,
		kv_heads = network.kv_heads, head_size = network.head_size, eps = network.rms_eps, norm = network.norm,
		output_weight = network.output_weight)
end

# --- The image's tokens, and the whole model ----------------------------------------------------------------------------

"""
	paddleocrvl_image_forward(network, x) -> (tokens, saved)

PaddleOCR-VL's vision encoder and projector in training on the image `x` (width, height, 3), as `paddleocrvl_input`
prepares it: the image's tokens for the decoder (`tokens`, one column for each block of patches, row by row), as
[`paddleocrvl_encode`](@ref) and [`paddleocrvl_project`](@ref) give them in reading, and what the backward pass
([`paddleocrvl_image_backward!`](@ref)) reads (`saved`). The encoder is one of the SigLIP family
([`vision_encoder_forward`](@ref)), its projector a patch merger ([`patch_merger_forward`](@ref)).
"""
function paddleocrvl_image_forward(network::PaddleOCRVLNetwork, x::AbstractArray{Float32, 3})
	embedded, patches, rows, columns = paddleocrvl_embed_patches(network, x)
	cosines, sines = paddleocrvl_vision_angles(network, rows, columns)
	encoded, encoder = vision_encoder_forward(network.vision_layers, embedded; heads = network.vision_heads, cosines, sines,
		activation = :gelu_tanh, norm = network.post_norm)
	tokens, merger = patch_merger_forward(network, encoded, rows, columns; activation = :gelu)
	tokens, (patches = patches, rows = rows, columns = columns, encoder = encoder, merger = merger)
end

"""
	paddleocrvl_image_backward!(gradients, network, dtokens, saved) -> gradients

The backward pass of [`paddleocrvl_image_forward`](@ref) from `dtokens`, the gradient of the image's tokens (as the
decoder's backward pass gives it at their columns): the gradients of the projector's, the encoder's and the patches'
embedding's parameters given to `gradients` ([`ParameterGradients`](@ref)), the learned positions' through their
interpolation to the image's grid.
"""
function paddleocrvl_image_backward!(gradients::ParameterGradients, network::PaddleOCRVLNetwork, dtokens::AbstractMatrix{Float32}, saved)
	dencoded = patch_merger_backward!(gradients, network, dtokens, saved.merger; activation = :gelu)
	dembedded = vision_encoder_backward!(gradients, dencoded, saved.encoder, network.vision_layers; heads = network.vision_heads,
		activation = :gelu_tanh, norm = network.post_norm)
	add_projection_gradient!(gradients, network.patch_weight, dembedded, saved.patches)
	add_bias_gradient!(gradients, network.patch_bias, dembedded)
	dposition = get(gradients.arrays, network.position, nothing)
	dposition === nothing || bilinear_grid_backward!(dposition, dembedded, saved.rows, saved.columns)
	gradients
end

"""
	paddleocrvl_gradient!(gradients, network, prompt, x, text; scale = 1, encoder = true) -> loss

The loss of PaddleOCR-VL writing the tokens `text` (ids from 0, the end of the text last, as
[`paddleocrvl_targets`](@ref) gives them) after `prompt` for the image `x` (width, height, 3, as `paddleocrvl_input`
prepares it), the summed cross-entropy of each token of `text`, and its gradients times `scale`, given to `gradients`
([`ParameterGradients`](@ref)): those of the decoder ([`paddleocrvl_decoder_gradient!`](@ref)), then, with `encoder`,
from the gradient of the image's tokens, those of the projector and of the vision encoder
([`paddleocrvl_image_backward!`](@ref)), so that the encoder and the decoder are trained together; without it, the
image's tokens are computed as in reading and the encoder and projector are not trained.
"""
function paddleocrvl_gradient!(gradients::ParameterGradients, network::PaddleOCRVLNetwork, prompt::AbstractVector{Int},
		x::AbstractArray{Float32, 3}, text::AbstractVector{Int}; scale::Real = 1, encoder::Bool = true)
	m = network.merge
	if encoder
		image, saved = paddleocrvl_image_forward(network, x)
		rows, columns = saved.rows, saved.columns
	else
		rows, columns = size(x, 2) ÷ network.patch, size(x, 1) ÷ network.patch
		image = paddleocrvl_project(network, paddleocrvl_encode(network, Array{Float32, 3}(x)), rows, columns)
	end
	sequence, positions, outputs = paddleocrvl_sequence(network, prompt, image, rows ÷ m, columns ÷ m, text)
	loss, dx = paddleocrvl_decoder_gradient!(gradients, network, sequence, positions, outputs, text .+ 1; scale)
	encoder && paddleocrvl_image_backward!(gradients, network, dx[:, findall(==(network.image_token), prompt)], saved)
	loss
end

"""
	paddleocrvl_linear_layers(network; encoder = true) -> Vector

The linear layers of PaddleOCR-VL as [`lora`](@ref) takes them, named as transformers names them in
`PaddleOCRVLForConditionalGeneration`, as peft names its adapters: with `encoder`, those of the vision encoder
(`model.visual.vision_model.encoder.layers.`, [`vision_encoder_linear_layers`](@ref)) and of the projector
(`model.projector.`), then those of the decoder (`model.language_model.layers.`,
[`causal_decoder_linear_layers`](@ref)); not the output layer, which peft's `"all-linear"` leaves out. The weights
adapted, those the network reads, are to be `Float32`; those of a model's own weights may be bfloat16 too.
"""
function paddleocrvl_linear_layers(network::PaddleOCRVLNetwork; encoder::Bool = true)
	decoder = causal_decoder_linear_layers(network.layers; prefix = "model.language_model.layers.")
	encoder || return decoder
	[vision_encoder_linear_layers(network.vision_layers; prefix = "model.visual.vision_model.encoder.layers.");
		patch_merger_linear_layers(network; prefix = "model.projector."); decoder]
end

"""
	paddleocrvl_float32(network) -> PaddleOCRVLNetwork

A copy of `network` that training changes, its weights held as bfloat16 held as `Float32`, their values the same, as
training every weight changes them by steps smaller than bfloat16's: every array copied but the embeddings of the
tokens, which are not trained.
"""
function paddleocrvl_float32(network::PaddleOCRVLNetwork)
	own(x::Matrix{UInt16}) = bf16.(x)
	own(x::Array) = copy(x)
	own(x::LayerNorm) = LayerNorm(copy(x.weight), copy(x.bias), x.eps)
	own(x) = x
	rebuild(s) = typeof(s)((own(getfield(s, f)) for f in fieldnames(typeof(s)))...)
	PaddleOCRVLNetwork((f in (:vision_layers, :layers) ? map(rebuild, getfield(network, f)) : f in (:embedding, :tensors) ?
		getfield(network, f) : own(getfield(network, f)) for f in fieldnames(PaddleOCRVLNetwork))...)
end

"""
The arrays of `network` that training every weight trains, as [`paddleocrvl_named_arrays`](@ref) names them: with
`encoder`, all but the embeddings of the tokens; without it, the decoder's alone, its layers, its last normalisation
and its output layer.
"""
paddleocrvl_trained_arrays(network::PaddleOCRVLNetwork; encoder::Bool = true) =
	[array for (name, array, place, _) in paddleocrvl_named_arrays(network) if name != "model.embed_tokens.weight" &&
		(encoder || (!isempty(place) && place[1] === :decoder) || name in ("model.norm.weight", "lm_head.weight"))]

# --- fine_tune -----------------------------------------------------------------------------------------------------------

"""
	fine_tune(model::PaddleOCRVLRecogniser, pages; validation = String[], kwargs...) -> (model, report)

The PaddleOCR-VL model `model` trained further on the lines of `pages` (paths of ALTO or PAGE files, the (page, line)
pairs of [`draw_lines`](@ref), or [`TrainingLine`](@ref)s), as PaddleFormers' supervised fine-tuning trains it: each
line cut as the box around its outline and scaled as PaddleOCR-VL reads it, the model's prompt asking its task
(`"OCR:"`), and the loss the cross-entropy of each token of the line's text and of its end, as the tokenizer encodes
them ([`paddleocrvl_targets`](@ref)), not of the prompt's or the image's ([`paddleocrvl_gradient!`](@ref)). The loop is
that of every model that writes tokens ([`token_fine_tune`](@ref)), whose keywords it takes, with these defaults:

- `lora = 8`: low-rank adapters of rank 8, as PaddleFormers' LoRA of PaddleOCR-VL, with `lora_alpha = 8`, of the
  layers `lora_targets = :all_linear` chooses ([`paddleocrvl_linear_layers`](@ref)): the attention and feed-forward
  layers of the vision encoder and the projector's two, with `encoder = true`, and those of the decoder. Only the
  layers adapted are held in `Float32`, the other weights as the file holds them. `lora = nothing` trains every
  weight but the embeddings of the tokens, in `Float32`, with AdamW's state of each, some 13 GB.
- `encoder = true`: the vision encoder and the projector trained with the decoder, from the gradient of the image's
  tokens; with `false`, the decoder alone, the image's tokens computed as in reading.
- `learning_rate = 5e-4`, `schedule = :cosine` down to `minimum_rate = 5e-5`, as PaddleFormers' LoRA of PaddleOCR-VL;
  `warmup = 0`.
- `batch_size = 8`, `epochs = 10`, `lag = 3`; the lines of a batch read one at a time (`lines_at_once` is not used).

The validation lines are read as `recognise` reads a line, each token the most probable, up to `model.max_tokens`.
Lines whose tokens are more than `model.max_tokens` are left out. The model returned has its adapters merged into its
weights; `report.lora` holds them, which [`save_adapter`](@ref) saves as peft saves them and [`load_adapter`](@ref)
merges again; [`save_model`](@ref) saves the model.
"""
fine_tune(model::PaddleOCRVLRecogniser, pages::AbstractVector; learning_rate::Real = 5e-4, schedule::Symbol = :cosine,
	minimum_rate::Real = 5e-5, lora::Union{Nothing, Int} = 8, lines_at_once::Int = 1, kwargs...) =
	token_fine_tune(model, pages; learning_rate, schedule, minimum_rate, lora, lines_at_once, kwargs...)

# A PaddleOCR-VL model is trained on the box around a line's outline, as it reads a line
training_cut(model::PaddleOCRVLRecogniser, image::Array{UInt8, 3}, line::TextLine) = line_cut(model, image, line)

# The methods of token_fine_tune for PaddleOCR-VL: with LoRA, only the weights of the layers that may be adapted held in
# Float32, copies, the others shared with the model as its file holds them; without it, every array trained a copy
function token_training_network(model::PaddleOCRVLRecogniser; encoder::Bool = true, lora::Bool = false)
	lora || return paddleocrvl_float32(model.network)
	widened = Dict{String, Any}(paddleocrvl_file_name(name) * ".weight" => (w isa Matrix{UInt16} ? bf16.(w) : copy(w))
		for (name, w, _, _) in paddleocrvl_linear_layers(model.network; encoder))
	paddleocrvl_with(model.network, widened)
end

token_labeller(model::PaddleOCRVLRecogniser) = (text -> paddleocrvl_targets(model, text), model.max_tokens)

token_linear_layers(model::PaddleOCRVLRecogniser, network; encoder::Bool = true) = paddleocrvl_linear_layers(network; encoder)

function token_gradient_place(model::PaddleOCRVLRecogniser, network, adapters; encoder::Bool = true)
	adapters === nothing || return ParameterGradients(; lora = adapters), lora_parameters(adapters), lora_gradients(adapters), Array{Float32}[]
	parameters = paddleocrvl_trained_arrays(network; encoder)
	arrays = IdDict{Any, Any}(p => zeros(Float32, size(p)) for p in parameters)
	ParameterGradients(; arrays), parameters, [arrays[p] for p in parameters], Array{Float32}[]
end

# Each line on its own: its image scaled as PaddleOCR-VL reads it, after the prompt of its task
function token_gradient!(model::PaddleOCRVLRecogniser, place, network, images, labels; seed = nothing, dropout::Real = 0,
		scale::Real = 1.0f0, encoder::Bool = true, buffers = nothing, adapters = nothing)
	loss = 0.0
	p, m = network.patch, network.merge
	for (image, text) in zip(images, labels)
		x = paddleocrvl_input(image)
		prompt = paddleocrvl_prompt(model, (size(x, 1) ÷ p ÷ m) * (size(x, 2) ÷ p ÷ m))
		loss += paddleocrvl_gradient!(place, network, prompt, x, text; scale, encoder)
	end
	loss
end

token_model(model::PaddleOCRVLRecogniser, network, metadata) = PaddleOCRVLRecogniser(network, model.tokenizer, model.token_bytes,
	model.task, model.max_tokens, Dict{String, Any}(metadata), model.folder)

token_weights_file(model::PaddleOCRVLRecogniser) = joinpath(model.folder, "model.safetensors")

# --- Saving --------------------------------------------------------------------------------------------------------------

# A PaddleOCR-VL model is saved as a folder, as PaddlePaddle publishes one: in a training's progress, the folder `best`
saved_name(model::PaddleOCRVLRecogniser, stem::AbstractString) = stem
model_save_path(folder::AbstractString, name::AbstractString, model::PaddleOCRVLRecogniser) = joinpath(folder, name)

"""
	save_model(folder, model::PaddleOCRVLRecogniser) -> folder

Writes the PaddleOCR-VL model `model` to the folder `folder`, made when it is not there, as PaddlePaddle publishes it,
which [`load_paddleocr_vl`](@ref), PaddleX and transformers read: `model.safetensors`, the tensors of the file it was
read from, each with the values the network holds, in bfloat16 when they are bfloat16's, the weights a training changed
by less than its steps in `Float32` (as an adapter merged into them changes them), the tensors it does not use as they
are; `config.json`, its configuration, with, for a model fine-tuned by Seshat, where it comes from (`seshat`); and the
folder's other files, its tokenizer among them, as they are.
"""
function save_model(folder::AbstractString, model::PaddleOCRVLRecogniser)
	isfile(folder) && throw(ArgumentError("$(folder) is a file: a PaddleOCR-VL model is saved as a folder."))
	source = joinpath(model.folder, "model.safetensors")
	abspath(folder) == abspath(model.folder) && throw(ArgumentError("$(folder) is the folder the model was read from."))
	arrays = Dict(name => array for (name, array, _, _) in paddleocrvl_named_arrays(model.network))
	mkpath(folder)
	open(source) do from
		n = Int(ltoh(read(from, UInt64)))
		header = JSON.parse(String(read(from, n)))
		names = sort!([k for k in keys(header) if k != "__metadata__"])
		# each tensor's type: bfloat16 when its values are, else Float32; a tensor the network does not use as it is
		exact(x) = all(v -> reinterpret(UInt32, v) & 0x0000ffff == 0, x)
		kinds = map(names) do name
			array = get(arrays, name, nothing)
			array === nothing && return header[name]["dtype"]
			length(array) == prod(Int.(header[name]["shape"]); init = 1) || error("$(name) has $(length(array)) values, and $(source) $(prod(header[name]["shape"])).")
			array isa AbstractArray{UInt16} || exact(array) ? "BF16" : "F32"
		end
		out = Dict{String, Any}()
		haskey(header, "__metadata__") && (out["__metadata__"] = header["__metadata__"])
		offset = 0
		for (name, kind) in zip(names, kinds)
			array = get(arrays, name, nothing)
			bytes = array === nothing ? header[name]["data_offsets"][2] - header[name]["data_offsets"][1] : length(array) * (kind == "BF16" ? 2 : 4)
			out[name] = Dict{String, Any}("dtype" => kind, "shape" => header[name]["shape"], "data_offsets" => [offset, offset + bytes])
			offset += bytes
		end
		text = JSON.json(out)
		text *= " "^(mod(-ncodeunits(text), 8))
		part = joinpath(folder, ".model.safetensors")
		open(part, "w") do io
			write(io, htol(UInt64(ncodeunits(text))))
			write(io, text)
			for (name, kind) in zip(names, kinds)
				array = get(arrays, name, nothing)
				if array === nothing
					first, last = header[name]["data_offsets"]
					seek(from, 8 + n + first)
					write(io, read(from, last - first))
				elseif array isa AbstractArray{UInt16}
					write(io, htol.(vec(array)))
				elseif kind == "BF16"
					write(io, htol.(UInt16.(reinterpret.(UInt32, vec(array)) .>> 16)))
				else
					write(io, htol.(vec(array)))
				end
			end
		end
		mv(part, joinpath(folder, "model.safetensors"); force = true)
	end
	config = JSON.parsefile(joinpath(model.folder, "config.json"))
	haskey(model.metadata, "seshat") && (config["seshat"] = model.metadata["seshat"])
	write(joinpath(folder, "config.json"), JSON.json(config, 1))
	for file in readdir(model.folder)
		file in ("model.safetensors", "config.json") || startswith(file, ".") || !isfile(joinpath(model.folder, file)) ||
			cp(joinpath(model.folder, file), joinpath(folder, file); force = true)
	end
	folder
end
