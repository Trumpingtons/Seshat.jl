# The interface of the models Seshat reads: what a recognition model and a segmentation model each provide, so
# that recognise, fine_tune and segment work with any kind of model that implements it. The models Kraken runs, read from
# either of the formats Kraken saves (Core ML and safetensors), are LineRecogniser and BaselineSegmenter, named before
# 0.2.8 KrakenRecognizer and KrakenSegmenter.

"""
	AbstractRecogniser

A text recognition model. A kind of model implements:

- `line_image(model, cut)`: the line image `cut` (bands, width, height, as `cut_line` cuts it) prepared as the model
  reads it, or `nothing` for a line it cannot read; fine-tuning keeps these images, and may augment them;
- `network_input(model, image)`: that prepared image as the network takes it, a matrix (height, width) of `Float32`;
- `network_output(model, input)`: the network's output on it, the probability of each label (rows, the blank first) at
  each step along the line (columns);
- `decode(model, output)`: the characters read from that output, as a `Vector{Character}`.

Fine-tuning (`fine_tune`, `ctc_loss`, `ctc_gradient`), which trains the network with the CTC loss, also needs:

- `labels(model)`: the text of each output label, `""` for the blank, label 0, the first;
- `network_layers(model)`: the layers of the network, in order, each holding its weights, which fine-tuning changes in
  place, and computing its forward pass in training (`training_layer`) and, without automatic differentiation, its
  backward pass (`layer_forward`, `layer_backward!`); the last is the output layer, a `Linear`, to which fine-tuning
  adds labels or from which it removes them;
- `with_layers(model, layers, labels)`: the model with those layers and output labels;
- optionally `record_training(model, epochs, lines)`, the model with the record of its training (by default the model
  as it is), and `default_normalisation(model)`, the Unicode normalisation of its texts (by default `nothing`).

Saving needs `save_model(path, model)`.
"""
abstract type AbstractRecogniser end

"""
	AbstractSegmenter

A layout analysis model, which finds the text lines and regions of a page. A kind of model implements:

- `segmentation_input(model, image)`: the page `image` (bands, width, height) prepared for the network;
- `network_output(model, prepared; kwargs...)`: the network's output on it;
- `segment_output(model, output, prepared, image; path, text_direction)`: the lines and regions of the page, as a
  `Segmentation`, from that output.
"""
abstract type AbstractSegmenter end

"""
	line_image(model::AbstractRecogniser, cut) -> image or nothing

The line image `cut` (bands, width, height) prepared as `model` reads it, or `nothing` for a line it cannot read.
"""
function line_image end

"""
	network_input(model::AbstractRecogniser, image) -> Matrix{Float32}

The prepared line image `image` (from `line_image`) as the network of `model` takes it (height, width).
"""
function network_input end

"""
	network_output(model, input; kwargs...)

The output of the network of `model` on `input`: for a recognition model, the probability of each label (rows, the
blank first) at each step along the line (columns); for a segmentation model, what its `segment_output` reads.
"""
function network_output end

"""
	reads_on_host(model) -> Bool

Whether `model` reads wholly in the CPU's memory: every model but one held on a device, whole or in part, by a family
that reads there.
"""
reads_on_host(model) = true

"""
	network_outputs(model::AbstractRecogniser, inputs) -> Vector

`network_output` of `model` on each of `inputs`, the lines of a page as `network_input` prepares them; by default each
line on its own, on Julia's threads, or one after another when `model` reads on a device ([`reads_on_host`](@ref)). A
kind of model may read them together, as `LineRecogniser` does.
"""
function network_outputs(model::AbstractRecogniser, inputs::AbstractVector)
	reads_on_host(model) || return Any[network_output(model, input) for input in inputs]
	outputs = Vector{Any}(undef, length(inputs))
	Threads.@threads :dynamic for i in eachindex(inputs)
		outputs[i] = network_output(model, inputs[i])
	end
	outputs
end

"""
	free_buffers!(model::AbstractRecogniser) -> model

Releases the buffers `model` keeps from one page to the next to read its lines, as PP-OCRv6 keeps a workspace for each
thread ([`PPOCRRecogniser`](@ref)); they are made again when it next reads. A model that keeps none is left as it is.
"""
free_buffers!(model::AbstractRecogniser) = model

"""
	labels(model::AbstractRecogniser) -> Vector{String}

The text of each output label of `model`, `""` for the blank, label 0, the first.
"""
function labels end

"""
	network_layers(model::AbstractRecogniser) -> Vector{Any}

The layers of the network of `model`, in order, each holding its weights.
"""
function network_layers end

"""
	with_layers(model::AbstractRecogniser, layers, labels) -> AbstractRecogniser

`model` with the network `layers` and the output labels `labels`, as fine-tuning changes them.
"""
function with_layers end

"""
	record_training(model::AbstractRecogniser, epochs, lines) -> AbstractRecogniser

`model` with the record of the training that made it: the `epochs` of `fine_tune`'s report and the training `lines`.
By default, `model` as it is.
"""
record_training(model::AbstractRecogniser, epochs, lines) = model

"""
	default_normalisation(model::AbstractRecogniser) -> Union{Symbol, Nothing}

The Unicode normalisation of the texts `model` was trained on (`:NFC`, `:NFD`, `:NFKC`, `:NFKD`), or `nothing`: by
default `nothing`.
"""
default_normalisation(model::AbstractRecogniser) = nothing

"""
	token_separator(model::AbstractRecogniser) -> Union{String, Nothing}

The text that separates the tokens of the texts of `model`, each token one label of its codec, as the symbols of a
score are written (`"clef-G2 note-C4_quarter"`), or `nothing`, a text whose labels are its characters, as Kraken's
codec encodes it: by default `nothing`. A model with a separator reads its tokens joined by it.
"""
token_separator(model::AbstractRecogniser) = nothing

"""
	with_token_separator(model::AbstractRecogniser, separator) -> AbstractRecogniser

`model` with the token separator `separator` ([`token_separator`](@ref)), or with none for `nothing`. Only a model in
Kraken's format takes one; for the others, `nothing` gives `model` as it is.
"""
with_token_separator(model::AbstractRecogniser, separator::Union{Nothing, AbstractString}) = separator === nothing ? model :
	throw(ArgumentError("A token separator is for a model in Kraken's format (LineRecogniser), not $(typeof(model))."))

"""
The units of `text` that are the labels of a model with the token separator `separator`: the text itself, its
characters, for `nothing`, else its tokens, the parts between separators, those left empty dropped.
"""
text_tokens(text::AbstractString, separator::Nothing) = text
text_tokens(text::AbstractString, separator::AbstractString) = String.(split(text, separator; keepempty = false))
text_tokens(model::AbstractRecogniser, text::AbstractString) = text_tokens(text, token_separator(model))

"""
	segment_output(model::AbstractSegmenter, output, prepared, image; path = "", text_direction = "horizontal-lr")
		-> Segmentation

The lines and regions of the page `image` from the output `output` of the network of `model` on `prepared`.
"""
function segment_output end
