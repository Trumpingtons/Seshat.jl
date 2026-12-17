# The training of PaddleOCR-VL: the sequence its decoder is trained on, the prompt, the image's tokens in it and the
# text it is to write, and its decoder's forward pass over it, that of a decoder of the Llama family
# (causal_decoder.jl), with PaddleOCR-VL's rotary positions.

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
