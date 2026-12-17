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
adapted are those the network reads, which must be `Float32` ([`paddleocrvl_float32`](@ref)).
"""
function paddleocrvl_linear_layers(network::PaddleOCRVLNetwork; encoder::Bool = true)
	decoder = causal_decoder_linear_layers(network.layers; prefix = "model.language_model.layers.")
	encoder || return decoder
	[vision_encoder_linear_layers(network.vision_layers; prefix = "model.visual.vision_model.encoder.layers.");
		patch_merger_linear_layers(network; prefix = "model.projector."); decoder]
end

"""
	paddleocrvl_float32(network) -> PaddleOCRVLNetwork

A copy of `network` whose weights held as bfloat16 are held as `Float32`, their values the same, as training with
LoRA merges its adapters into them and training every weight changes them by steps smaller than bfloat16's; the
embeddings of the tokens, which are not trained, kept as they are.
"""
function paddleocrvl_float32(network::PaddleOCRVLNetwork)
	widen(w) = w isa Matrix{UInt16} ? bf16.(w) : w
	rebuild(s) = typeof(s)((widen(getfield(s, f)) for f in fieldnames(typeof(s)))...)
	fields = map(fieldnames(PaddleOCRVLNetwork)) do f
		v = getfield(network, f)
		f === :vision_layers || f === :layers ? map(rebuild, v) : f === :embedding ? v : widen(v)
	end
	PaddleOCRVLNetwork(fields...)
end
