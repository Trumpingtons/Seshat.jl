# Ported from Kraken 7.2 (kraken/train/vgsl.py, kraken/lib/codec.py, kraken/lib/dataset/recognition.py), Copyright Benjamin Kiessling, Apache License 2.0: see NOTICE.md.
# Ported in part from PyTorch 2.14, Copyright Facebook, Inc. and the PyTorch contributors, BSD 3-Clause License: see NOTICE.md.
# Fine-tuning a recognition model in Kraken's format as Kraken 7.2's `ketos train` trains a model it loads (`-i`), with its
# defaults: the lines of ALTO or PAGE files and their transcriptions, the texts normalised as Kraken's training data
# normalises them, batches of shuffled lines, the CTC loss with dropout, the gradient clipped to a norm of 1, a step of
# an Optimisers.jl rule (by default AdamW, with PyTorch's rule) at a constant learning rate, the character accuracy on
# validation lines after each epoch, and early stopping, the model of the best epoch kept; the training lines augmented
# as Kraken's are on request (augment.jl).

"""
	PendingImage(prepare)

The image of a [`TrainingLine`](@ref) prepared only when it is used: `prepare()` reads and prepares it as
`line_image` does, or gives `nothing` for a line that cannot be prepared, which training then leaves out. A
line's image is prepared when its batch of training or validation is reached, and let go after it, so that the
memory holds the images of a batch, not those of every line, at the cost of preparing each image again at each
epoch; and once before the training starts, to leave out the lines it does not keep.

```julia
line = TrainingLine(PendingImage(() -> line_image(model, read_image("line.png"))), "a text")
```
"""
struct PendingImage
	prepare::Function
end

"""
	TrainingLine

A line to train or validate on: its image, cut and prepared as the model reads it (`line_image`; for a model in Kraken's format,
in grey, scaled to the model's height and padded, width × height), or a [`PendingImage`](@ref) that prepares it each
time it is used; its text as Kraken's training data has it, the page file it comes from (`""` when none) and its number
among the lines of that page.
"""
struct TrainingLine
	image::Union{AbstractArray, PendingImage}
	text::String
	page::String
	line::Int
end

TrainingLine(image::Union{AbstractArray, PendingImage}, text::AbstractString) = TrainingLine(image, text, "", 0)

"""The image of `line` as the model reads it: the one it holds, or the one its [`PendingImage`](@ref) prepares now, `nothing` when it cannot."""
line_pixels(line::TrainingLine) = line.image isa PendingImage ? line.image.prepare() : line.image

"""
The text of a line as Kraken's training data has it: in the Unicode normalisation `form` (`:NFD`, `:NFC`, `:NFKD`,
`:NFKC`, or `nothing` for none), every whitespace character a space, stripped, and, with `reorder`, put in display
order, the order of the columns the network reads, by Kraken's Unicode Bidirectional Algorithm, with the base direction
`base_direction` (`:L`, `:R`, or `nothing` for that of the first strong character), as ketos's `--reorder` and
`--base-dir` put it. A text of a left-to-right script alone is the same in both orders.
"""
function training_text(text::AbstractString, form; reorder::Bool = true, base_direction::Union{Nothing, Symbol} = nothing)
	form === nothing || (text = Base.Unicode.normalize(text, form))
	text = String(strip(map(c -> isspace(c) ? ' ' : c, text)))
	reorder ? Bidi.display_order(text, base_direction) : text
end

"""
	missing_characters(model, pages; normalisation, separator) -> Vector{String}

The characters of the transcriptions of `pages` (ALTO or PAGE files, or the (page, line) pairs of [`draw_lines`](@ref)) that `model` has no label for, each once, in
sorted order, as [`fine_tune`](@ref) finds them: the texts in the model's Unicode form (`normalisation`, or
`normalization`, as `fine_tune` takes it). `fine_tune` stops on them unless `resize` is `:union` or `:new`. Only the
transcriptions are read, not the images. With a token separator (`separator`, by default the model's,
[`token_separator`](@ref)), the tokens the model has no label for.
"""
function missing_characters(model::AbstractRecogniser, pages::AbstractVector{<:AbstractString};
		normalisation = default_normalisation(model), normalization = normalisation, separator = token_separator(model))
	texts = (line.text for path in pages for line in read_page(path).lines)
	missing_characters(model, texts, normalization, separator)
end

function missing_characters(model::AbstractRecogniser, lines::AbstractVector{<:Tuple{AbstractString, Integer}};
		normalisation = default_normalisation(model), normalization = normalisation, separator = token_separator(model))
	numbers = Dict{String, Vector{Int}}()
	for (page, number) in lines
		push!(get!(numbers, String(page), Int[]), number)
	end
	texts = (read_page(page).lines[n].text for (page, chosen) in numbers for n in chosen)
	missing_characters(model, texts, normalization, separator)
end

function missing_characters(model::AbstractRecogniser, texts, normalization, separator = token_separator(model))
	form = normalization === nothing ? nothing : Symbol(normalization)
	codes = Set(labels(model))
	found = Set{String}()
	for text in texts, c in text_tokens(training_text(text, form; reorder = false), separator)
		string(c) in codes || push!(found, string(c))
	end
	sort!(collect(found))
end

"""
The lines of the ALTO or PAGE files `paths` that Kraken trains on, cut and scaled for `model`, and the number of lines
left out: those without text (after normalisation) or without a boundary, and those that cannot be cut. The texts are
put in display order with `reorder` (see `training_text`). Each line keeps its page file and its number on the page.
"""
function training_lines(model::AbstractRecogniser, paths::AbstractVector{<:AbstractString}, form; reorder::Bool = true,
		base_direction::Union{Nothing, Symbol} = nothing)
	pages = Vector{Vector{TrainingLine}}(undef, length(paths))
	skipped = zeros(Int, length(paths))
	Threads.@threads :dynamic for k in eachindex(paths)
		page = read_page(paths[k])
		image = read_image(page.image)
		lines = TrainingLine[]
		for (number, line) in enumerate(page.lines)
			text = training_text(line.text, form; reorder, base_direction)
			if isempty(text) || line.boundary === nothing
				skipped[k] += 1
				continue
			end
			scaled = try
				line_image(model, training_cut(model, image, line))
			catch error
				error isa ArgumentError || rethrow()
				nothing
			end
			if scaled === nothing
				skipped[k] += 1
				continue
			end
			push!(lines, TrainingLine(scaled, text, String(paths[k]), number))
		end
		pages[k] = lines
	end
	reduce(vcat, pages; init = TrainingLine[]), sum(skipped; init = 0)
end

"""
The line `line` of `image` as `model` is trained on it: along its baseline within its outline, as Kraken cuts it for
its training, whatever the model cuts for reading; a model of Tesseract cuts it as it reads it.
"""
training_cut(model::AbstractRecogniser, image::Array{UInt8, 3}, line::TextLine) = cut_line(image, line.baseline, line.boundary)

"""
The lines of `set` for [`fine_tune`](@ref) and the number left out: those of page files (`training_lines`), or the lines
themselves, as they are, none left out.
"""
training_set(model::AbstractRecogniser, set::AbstractVector{<:AbstractString}, form; kwargs...) = training_lines(model, set, form; kwargs...)
training_set(model::AbstractRecogniser, set::AbstractVector{TrainingLine}, form; kwargs...) = (collect(set), 0)
function training_set(model::AbstractRecogniser, set::AbstractVector{<:Tuple{AbstractString, Integer}}, form; kwargs...)
	chosen = Set((String(page), Int(line)) for (page, line) in set)
	lines, _ = training_lines(model, unique(String(page) for (page, _) in set), form; kwargs...)
	kept = filter(line -> (line.page, line.line) in chosen, lines)
	kept, length(chosen) - length(kept)
end
training_set(model::AbstractRecogniser, set::AbstractVector, form; kwargs...) = isempty(set) ? (TrainingLine[], 0) :
	throw(ArgumentError("The lines to train or validate on are paths of ALTO or PAGE files, (page, line) pairs or TrainingLines, not $(eltype(set))."))

"""The transcribed lines of `pages`, those with a text and a boundary, each a pair of its page file and its number on the page."""
transcribed_lines(pages::AbstractVector{<:AbstractString}) = [(String(page), number) for page in pages
	for (number, line) in enumerate(read_page(page).lines) if !isempty(strip(line.text)) && line.boundary !== nothing]

"""
	draw_lines(pages; validation = 0.1, held_out = 0.1, seed = 1, rng = Random.Xoshiro(seed), output = nothing)
		-> (training, validation, held_out)

The transcribed lines of `pages` (paths of ALTO or PAGE files), those with a text and a boundary, drawn at random with
`rng` into a share `validation` (at least one line), a share `held_out` and the rest, for training, each line a pair
of its page file and its number among the lines of the page, in the order of the pages and lines. [`fine_tune`](@ref)
takes the pairs in place of pages, and so does [`missing_characters`](@ref). The lines are drawn from all the pages
together, so that each set has lines of the pages at random, and no page is kept out whole.

With `output`, a folder, the draw is written there to `lines.json`, each line with its page, its number and its set,
and the `seed`, as the Fine-Tune a Recognition Model panel keeps it, and how many lines each set has is printed, with
the held-out lines of each page.

```julia
drawn = draw_lines(page_files("ground_truth"; extensions = (".xml",)); held_out = 0.2)
tuned, report = fine_tune(model, drawn.training; validation = drawn.validation)
```
"""
function draw_lines(pages::AbstractVector{<:AbstractString}; validation::Real = 0.1, held_out::Real = 0.1,
		seed::Integer = 1, rng = Random.Xoshiro(seed), output::Union{AbstractString, Nothing} = nothing)
	0 < validation < 1 && 0 <= held_out < 1 && validation + held_out < 1 ||
		throw(ArgumentError("validation (more than 0) and held_out (0 or more) are shares of the lines, less than 1 together."))
	lines = transcribed_lines(pages)
	n = length(lines)
	order = Random.randperm(rng, n)
	tested, validated = round(Int, held_out * n), max(1, round(Int, validation * n))
	n - tested - validated >= 1 ||
		throw(ArgumentError("$(n) transcribed lines are too few to draw training, validation and held-out lines from."))
	drawn = (training = lines[sort(order[tested + validated + 1:end])], validation = lines[sort(order[tested + 1:tested + validated])],
		held_out = lines[sort(order[1:tested])])
	output === nothing || write_line_sets(output, drawn, seed)
	drawn
end

"""
`model` with an output label for each of `characters` (strings) after its last, in their order, as Kraken's `--resize
union` adds them: a row of the output layer for each, drawn from PyTorch's Xavier uniform distribution with `rng`, and
a bias of 0 ([`new_labels`](@ref) gives them for a kind of model).
"""
function add_labels(model::AbstractRecogniser, characters::Vector{String}, rng)
	isempty(characters) && return model
	output = network_layers(model)[end]
	output isa Linear || throw(ArgumentError("The last layer of the model is not an output layer to add labels to."))
	rows, biases = new_labels(model, output, rng, length(characters))
	layers = copy(network_layers(model))
	layers[end] = Linear(vcat(output.weight, rows), vcat(output.bias, biases))
	with_layers(model, layers, vcat(labels(model), characters))
end

"""
The rows and biases of `k` labels added to `output`, the output layer of `model`: rows drawn as Kraken draws them
([`new_label_rows`](@ref)) and biases of 0.
"""
new_labels(model::AbstractRecogniser, output::Linear, rng, k::Int) =
	new_label_rows(model, rng, k, size(output.weight, 2)), zeros(Float32, k)

"""
The weights of `k` labels added to the output layer of `model`, of `inputs` inputs, as Kraken draws them: Glorot's
uniform for a VGSL model.
"""
function new_label_rows(model::AbstractRecogniser, rng, k::Int, inputs::Int)
	bound = sqrt(6 / (inputs + k))
	Float32.((2 .* rand(rng, Float32, k, inputs) .- 1) .* bound)
end

"""
`model` with only the output labels `keep` (their indices in its codec, in order), as Kraken's `--resize new` keeps
those of the characters of the training texts: the other rows of the output layer and their biases are removed, and the
labels after them renumbered to close the gaps.
"""
function keep_labels(model::AbstractRecogniser, keep::Vector{Int})
	length(keep) == length(labels(model)) && return model
	output = network_layers(model)[end]
	output isa Linear || throw(ArgumentError("The last layer of the model is not an output layer to remove labels from."))
	layers = copy(network_layers(model))
	layers[end] = Linear(output.weight[keep, :], output.bias[keep])
	with_layers(model, layers, labels(model)[keep])
end

"""
`model` with the output labels of the blank and of `characters` (strings), in that order, and an output layer drawn
anew, as PyLaia's pretraining with a new alphabet draws it: its weights from PyTorch's Xavier uniform distribution, its
biases uniform between 0 and 1, with `rng`.
"""
function reset_labels(model::AbstractRecogniser, characters::Vector{String}, rng)
	output = network_layers(model)[end]
	output isa Linear || throw(ArgumentError("The last layer of the model is not an output layer to draw anew."))
	first(labels(model)) == "" || throw(ArgumentError("The blank is not the first label of the model, which resize = :reset keeps first."))
	k = length(characters) + 1
	layers = copy(network_layers(model))
	layers[end] = Linear(new_label_rows(model, rng, k, size(output.weight, 2)), rand(rng, Float32, k))
	with_layers(model, layers, vcat("", characters))
end

"""The VGSL specification `vgsl` with an output layer of `labels` labels."""
output_labels(vgsl::AbstractString, labels::Int) =
	replace(vgsl, r"O(\{\w+\})?1c\d+" => s -> replace(s, r"\d+$" => string(labels)))

"""
The weights of `layers`, each with the number of PyTorch's parameters it stands for: 2 for an LSTM's bias, the sum of
PyTorch's two, which have the same gradient and move by the same step. Which weights train is read from `like`, the
layers themselves or, for their gradient, the layers it is the gradient of.
"""
function weights(layers; like = layers)
	out = Tuple{Array{Float32}, Int}[]
	for (layer, reference) in zip(layers, like)
		if layer isa Convolution || layer isa Linear || layer isa GroupNorm
			push!(out, (layer.weight, 1), (layer.bias, 1))
		elseif layer isa BidirectionalLSTM
			for d in (layer.forward, layer.backward)
				push!(out, (d.input, 1), (d.recurrent, 1), (d.bias, 2))
			end
		elseif layer isa PyLaiaConvolution
			# the weights and biases of its batch normalisation, not its running mean and variance
			push!(out, (layer.weight, 1))
			reference.norm === nothing ? push!(out, (layer.bias, 1)) : push!(out, (layer.norm.weight, 1), (layer.norm.bias, 1))
		elseif layer isa PPOCRBody
			for (p, q) in zip(ppocr_parameters(layer), ppocr_parameters(reference))
				q.trainable && push!(out, (p.array, 1))
			end
			layer.decoder === nothing || append!(out, [(w, 1) for (w, _) in decoder_weights(layer.decoder)])
		end
	end
	out
end

"""
The group of each of the weights of `layers` (in the order of [`weights`](@ref)) in Kraken's AdamW+Muon: `:muon`, the
weight matrices of PP-OCRv6's Transformer blocks, and those of the decoder of guided training but its output; `:decay`,
the other weights of two or more dimensions; `:no_decay`, the biases and the weights of normalisations.
"""
function weight_groups(layers)
	out = Symbol[]
	for layer in layers
		if layer isa Convolution || layer isa Linear
			push!(out, :decay, :no_decay)
		elseif layer isa GroupNorm
			push!(out, :no_decay, :no_decay)
		elseif layer isa BidirectionalLSTM
			for _ in 1:2
				push!(out, :decay, :decay, :no_decay)
			end
		elseif layer isa PyLaiaConvolution
			push!(out, :decay)
			layer.norm === nothing ? push!(out, :no_decay) : push!(out, :no_decay, :no_decay)
		elseif layer isa PPOCRBody
			for p in ppocr_parameters(layer)
				p.trainable && push!(out, p.group)
			end
			layer.decoder === nothing || append!(out, [group for (_, group) in decoder_weights(layer.decoder)])
		end
	end
	out
end

"""
The weights of `layers`, the network of `model` (a recognition model, or Kraken's segmentation model), that low-rank
adapters can be beside ([`lora`](@ref)), each with its
name, as the model's file names its tensor, without `.weight`; the weights as a matrix of the layer's outputs and
inputs, a convolution's inputs times its kernel, as peft adapts a convolution (`matrix`, the same values); whether that
matrix is (inputs, outputs) (`transposed`, as Julia holds a convolution); and its place in [`weights`](@ref)
(`index`). Every weight of two or more dimensions but those of the output layer, the last, and those an adapter of
`rank` would be no smaller than (a depthwise convolution's), as Kraken's LSTMs' input and recurrent weights, its
convolutions and linear layers, PyLaia's, and PP-OCRv6's convolutions, attention and feed-forward layers.
"""
function lora_candidates(model, layers, rank::Int)
	out = NamedTuple{(:name, :matrix, :transposed, :index), Tuple{String, Matrix{Float32}, Bool, Int}}[]
	index = 0
	last = length(layers)
	blocks = model isa Union{LineRecogniser, BaselineSegmenter} ? vgsl_blocks(model.vgsl, "the model") : nothing
	conv_block, lstm_block = 0, 0
	function add(name, matrix, transposed, k)
		m, n = size(matrix)
		k < last && rank * (m + n) < m * n && push!(out, (name = name, matrix = matrix, transposed = transposed, index = index))
	end
	for (k, layer) in enumerate(layers)
		prefix = blocks === nothing ? "" : "nn.$(blocks[k].name)."
		if layer isa Convolution || layer isa Linear
			index += 1
			layer isa Convolution ? add(prefix * "co", reshape(layer.weight, :, size(layer.weight, 4)), true, k) :
				add(prefix * "lin", layer.weight, false, k)
			index += 1
		elseif layer isa GroupNorm
			index += 2
		elseif layer isa BidirectionalLSTM
			for (d, suffix) in ((layer.forward, ""), (layer.backward, "_reverse"))
				names = blocks === nothing ? ("rnn.weight_ih_l$(lstm_block)$(suffix)", "rnn.weight_hh_l$(lstm_block)$(suffix)") :
					(prefix * "layer.weight_ih_l0$(suffix)", prefix * "layer.weight_hh_l0$(suffix)")
				index += 1; add(names[1], d.input, false, k)
				index += 1; add(names[2], d.recurrent, false, k)
				index += 1
			end
			lstm_block += 1
		elseif layer isa PyLaiaConvolution
			index += 1
			add("conv.$(conv_block).conv", reshape(layer.weight, :, size(layer.weight, 4)), true, k)
			index += layer.norm === nothing ? 1 : 2
			conv_block += 1
		elseif layer isa PPOCRBody
			for p in ppocr_parameters(layer)
				p.trainable || continue
				index += 1
				length(p.shape) >= 2 || continue
				name = replace(p.name, r"\.weight$" => "")
				# an array whose values are in PyTorch's order holds the matrix the other way round, (inputs, outputs)
				p.transposed ? add(name, reshape(p.array, p.shape[1], :), false, k) : add(name, reshape(p.array, :, p.shape[1]), true, k)
			end
			layer.decoder === nothing || (index += length(decoder_weights(layer.decoder)))
		end
	end
	out
end

"""
The low-rank adapters of a training of `model`, whose network is `layers` with the weights `parameters` ([`weights`](@ref))
of the groups `groups` ([`weight_groups`](@ref)), of rank `rank` beside the weights `targets` chooses of
[`lora_candidates`](@ref): the adapters, the places in `parameters` of the weights they adapt, the weights trained
(each adapter's A and B, then the weights of `parameters` at `full`, trained in full) and their groups, the adapters' in
`:decay`.
"""
function lora_training(model, layers, parameters, groups::Vector{Symbol}, full::AbstractVector{Int}; rank::Int, alpha::Real,
		rslora::Bool, targets, rng)
	chosen = [c for c in lora_candidates(model, layers, rank) if lora_target(c.name, targets)]
	isempty(chosen) && throw(ArgumentError("No layer of the model is one of the layers of LoRA, $(repr(targets))."))
	adapters = lora([(c.name, c.matrix, 1:size(c.matrix, c.transposed ? 2 : 1), c.transposed) for c in chosen],
		[copy(c.matrix) for c in chosen]; rank, alpha, rslora, targets, rng)
	trained = vcat([(w, 1) for w in lora_parameters(adapters)], parameters[full])
	adapters, [c.index for c in chosen], trained, vcat(fill(:decay, 2 * length(adapters.adapters)), groups[full])
end

"""
The gradients of the weights a training with the adapters `adapters` trains ([`lora_training`](@ref)), from
`gradients`, those of every weight of the network: those of each adapter's A and B, from those of the weights at
`adapted` ([`lora_project!`](@ref)), then those of the weights at `full`.
"""
function lora_step_gradients(adapters::LoRA, adapted::Vector{Int}, gradients, full::AbstractVector{Int})
	lora_zero!(adapters)
	for (a, i) in zip(adapters.adapters, adapted)
		lora_project!(a, reshape(gradients[i], size(a.weight)))
	end
	vcat(lora_gradients(adapters), gradients[full])
end

"""
    load_adapter(model::AbstractRecogniser, folder) -> model
    load_adapter(model::BaselineSegmenter, folder) -> model

`model`, a model of Kraken's, PyLaia's or PP-OCRv6, or Kraken's segmentation model, with the LoRA adapter in `folder` that [`fine_tune`](@ref) trained
on it with `lora` and [`save_adapter`](@ref) saved, merged into a copy of its weights: each layer adapted, named as
[`lora_candidates`](@ref) names it, its weights plus its adapter's `scale * B * A`. A layer the model does not have is
an error. An adapter saved with the output layer of a training that changed the model's labels ([`save_adapter`](@ref)
with `output`) gives the model that layer and its labels too; one saved without it, of such a training, gives the base
model's output layer and labels, and the model `fine_tune` returned is then the one to keep.
"""
function load_adapter(model::Union{AbstractRecogniser, BaselineSegmenter}, folder::AbstractString)
	config, tensors, metadata = read_adapter(folder; output = model isa AbstractRecogniser)
	names = Set(lora_layer_names(tensors))
	tuned = deepcopy(model)
	layers = tuned isa BaselineSegmenter ? tuned.layers : network_layers(tuned)
	chosen = [c for c in lora_candidates(tuned, Tuple(layers), 0) if c.name in names]
	unknown = setdiff(names, [c.name for c in chosen])
	isempty(unknown) || throw(ArgumentError("$(folder)'s adapter adapts layers the model does not have: $(join(sort!(collect(unknown)), ", "))."))
	adapters = lora([(c.name, c.matrix, 1:size(c.matrix, c.transposed ? 2 : 1), c.transposed) for c in chosen], [copy(c.matrix) for c in chosen];
		rank = Int(config["r"]), alpha = config["lora_alpha"], rslora = get(config, "use_rslora", false), targets = n -> n in names)
	read_adapter!(adapters, tensors)
	# the adapters merged into the model's own arrays; a recognition model built again from them
	tuned isa BaselineSegmenter && return tuned
	layers = copy(layers)
	saved = something(get(config, "modules_to_save", nothing), String[])
	isempty(saved) && return with_layers(tuned, layers, labels(tuned))
	# the output layer trained in full beside the adapters, and its labels
	name = output_layer_name(tuned)
	saved == [name] || throw(ArgumentError("$(folder)'s adapter has the layers $(join(saved, ", ")) trained in full, not the output layer $(name) alone."))
	weight, bias = tensors["base_model.model.$(name).weight"], tensors["base_model.model.$(name).bias"]
	inputs = size(layers[end].weight, 2)
	length(weight.shape) == 2 && weight.shape[2] == inputs && bias.shape == weight.shape[1:1] ||
		throw(ArgumentError("$(folder)'s output layer is $(Tuple(weight.shape)), and the model's takes $(inputs) inputs."))
	haskey(metadata, "seshat_labels") || throw(ArgumentError("$(folder)'s adapter has an output layer but not its labels (seshat_labels)."))
	codes = String.(JSON.parse(metadata["seshat_labels"]))
	length(codes) == weight.shape[1] || throw(ArgumentError("$(folder)'s output layer has $(weight.shape[1]) labels, and its metadata $(length(codes))."))
	layers[end] = Linear(permutedims(reshape(weight.values, reverse(Tuple(weight.shape))...)), copy(bias.values))
	with_layers(tuned, layers, codes)
end

"""
	output_layer_name(model::AbstractRecogniser) -> String

The name of the output layer of `model`, as its file names its tensors without `.weight`, and peft a module: of a
model of Kraken's, its last block's (`nn.O2.lin`, say); of PyLaia's, `linear`; of PP-OCRv6, `nn.head.fc`. Its weights
are saved with an adapter when a training changed the model's labels ([`save_adapter`](@ref)).
"""
output_layer_name(model::LineRecogniser) = "nn.$(vgsl_blocks(model.vgsl, "the model")[end].name).lin"
output_layer_name(model::AbstractRecogniser) =
	throw(ArgumentError("Seshat saves the output layer of a model of Kraken's, PyLaia's or PP-OCRv6 with an adapter, not of a $(typeof(model))."))

"""
	KrakenMuon(eta = 5e-4; weight_decay = 0.01, momentum = 0.95)

Kraken's optimiser of PP-OCRv6 (`AdamW+Muon`, `MuonWithAuxAdam`), the learning rate `eta`: PyTorch's Muon for the
weight matrices of the Transformer blocks of the neck, with its learning rate scaled to match the size of AdamW's
steps (`match_rms_adamw`, 0.2 times the square root of the larger side of the matrix), the weight decay
`weight_decay` and the momentum `momentum`, Nesterov's; and PyTorch's AdamW for the other weights, with the weight
decay for those of two or more dimensions and none for the biases and the weights of normalisations. Muon is
Optimisers.jl's, which orthogonalises in single precision where PyTorch's uses bfloat16.
"""
struct KrakenMuon <: Optimisers.AbstractRule
	eta::Float64
	lambda::Float64
	mu::Float64
end

KrakenMuon(eta::Real = 5e-4; weight_decay::Real = 0.01, momentum::Real = 0.95) = KrakenMuon(Float64(eta), Float64(weight_decay), Float64(momentum))

"""
The rule of `rule` for a weight `w` of the group `group` ([`weight_groups`](@ref)): `rule` itself, but for
[`KrakenMuon`](@ref), which gives each weight its own.
"""
weight_rule(rule::Optimisers.AbstractRule, group::Symbol, w) = rule

function weight_rule(rule::KrakenMuon, group::Symbol, w)
	group === :no_decay && return Optimisers.AdamW(rule.eta, (0.9, 0.999), 0.0)
	group === :muon || return Optimisers.AdamW(rule.eta, (0.9, 0.999), rule.lambda)
	# PyTorch's step is lr 0.2 sqrt(max(rows, columns)) of the orthogonalised update, and a decay of lr lambda;
	# Optimisers.jl's is eta sqrt(max(1, rows / columns)) of it and a decay of eta lambda
	rows, columns = size(w)
	k = 0.2 * sqrt(max(rows, columns)) / sqrt(max(1, rows / columns))
	Optimisers.Muon(rule.eta * k, rule.mu, rule.lambda / k)
end

"""
An Optimisers.jl rule, the group of each of the weights of a network ([`weight_groups`](@ref)), and the state of the
rule of each weight ([`weight_rule`](@ref)).
"""
struct Optimiser{R <: Optimisers.AbstractRule}
	rule::R
	states::Vector{Any}
	groups::Vector{Symbol}
end

Optimiser(rule::Optimisers.AbstractRule, weights, groups::Vector{Symbol} = fill(:decay, length(weights))) =
	Optimiser(rule, Any[Optimisers.init(weight_rule(rule, g, w), w) for ((w, _), g) in zip(weights, groups)], groups)

"""
Kraken's default optimiser: Optimisers.jl's AdamW with PyTorch's rule (`couple = true`), a learning rate of 0.001,
betas 0.9 and 0.999, epsilon 1e-8 and no weight decay.
"""
kraken_adamw() = Optimisers.AdamW(1e-3, (0.9, 0.999), 0.0)

"""The learning rate of `rule` (that of the first rule of a chain that has one), or `nothing` for a rule without one."""
function rule_learning_rate(rule::Optimisers.AbstractRule)
	hasproperty(rule, :eta) && return Float64(rule.eta)
	rule isa Optimisers.OptimiserChain || return nothing
	rates = [Float64(r.eta) for r in rule.opts if hasproperty(r, :eta)]
	isempty(rates) ? nothing : first(rates)
end

"""
The learning rate of PyTorch's `CosineAnnealingLR`, as Kraken's `--schedule cosine` steps it at the end of each epoch:
`base` after 0 steps, falling to `minimum` after `epochs` and rising again after that, `steps` the steps taken.
"""
cosine_rate(base::Float64, minimum::Float64, epochs::Int, steps::Int) =
	minimum + (base - minimum) * (1 + cos(π * steps / epochs)) / 2

"""
The learning rate and momentum of PyTorch's `OneCycleLR` after `t` of its `total` steps, at its defaults, as Kraken's
`--schedule 1cycle` makes it: from `base` / 25 up to `base` over the first 30% of the steps and down to `base` / 250,000
over the rest, each along a cosine, the momentum the other way, from 0.95 down to 0.85 and back.
"""
function one_cycle(base::Float64, total::Int, t::Int)
	anneal(from, to, p) = to + (from - to) / 2 * (1 + cos(π * p))
	initial = base / 25
	up = 0.3 * total - 1
	t <= up && return anneal(initial, base, t / up), anneal(0.95, 0.85, t / up)
	p = (t - up) / (total - 1 - up)
	anneal(base, initial / 1e4, p), anneal(0.85, 0.95, p)
end

"""
`rule` at the learning rate `rate` and, unless it is `nothing`, the momentum `momentum`: the first beta of Adam's
family, the `rho` of `Momentum` and `Nesterov`, as PyTorch's `OneCycleLR` sets a `betas` or a `momentum`.
"""
function step_rule(rule::Optimisers.AbstractRule, base, rate, momentum)
	momentum === nothing && return rate == base ? rule : Optimisers.adjust(rule, rate)
	hasproperty(rule, :beta) && return Optimisers.adjust(rule; eta = rate, beta = (momentum, rule.beta[2]))
	rule isa Union{Optimisers.Momentum, Optimisers.Nesterov} && return Optimisers.adjust(rule; eta = rate, rho = momentum)
	Optimisers.adjust(rule, rate)
end

"""
One step of the optimiser's rule (or of `rule`, the same rule at another learning rate) on the weights of `active`
(their indices; by default all) with their `gradients`; the others, and their state, are left as they are. An LSTM's bias, the sum of PyTorch's two, takes
the step of each: twice the update of half of it. That is PyTorch's two steps exactly for a rule whose update is a
function of the gradient and its state, plus a decay in proportion to the weight, as AdamW's, Adam's, SGD's with
momentum and RMSProp's are.
"""
function step!(optimiser::Optimiser, weights, gradients; rule::Optimisers.AbstractRule = optimiser.rule,
		active = eachindex(weights))
	for k in active
		(w, copies), g = weights[k], gradients[k]
		optimiser.states[k], update = Optimisers.apply!(weight_rule(rule, optimiser.groups[k], w), optimiser.states[k],
			copies == 1 ? w : w ./ copies, g)
		w .-= copies .* Base.Broadcast.materialize(update)
	end
end

"""
The gradients scaled to a norm of at most `limit`, as PyTorch's `clip_grad_norm_`, the norm over all of PyTorch's
parameters (an LSTM's bias counted twice); the norm before. Each gradient's sum of squares is taken in `Float64` on
the CPU and in its accumulation type ([`accumulate_type`](@ref)) on a device, as a reduction, the norm in `Float64`.
"""
function clip!(gradients, weights, limit::Float64)
	norm = sqrt(sum(copies * squares(g) for (g, (_, copies)) in zip(gradients, weights)))
	scale = min(Float32(limit) / (Float32(norm) + 1f-6), 1f0)
	foreach(g -> g .*= scale, gradients)
	norm
end

# the sum of the squares of the gradient `g`, in Float64 (clip!)
function squares(g::AbstractArray)
	host_array(g) && return sum(abs2, Float64.(g))
	A = accumulate_type(eltype(g))
	Float64(sum(abs2, A === eltype(g) ? g : A.(g)))
end

"""The number of characters (or words) to insert, delete or substitute to turn `x` into `y` (Levenshtein)."""
edit_distance(a::AbstractString, b::AbstractString) = edit_distance(collect(a), collect(b))

function edit_distance(x::AbstractVector, y::AbstractVector)
	previous = collect(0:length(y))
	current = similar(previous)
	for i in eachindex(x)
		current[1] = i
		for j in eachindex(y)
			current[j + 1] = min(previous[j + 1] + 1, current[j] + 1, previous[j] + (x[i] != y[j]))
		end
		previous, current = current, previous
	end
	previous[end]
end

"""
	read_lines(model, lines::Vector{TrainingLine}, batch_size) -> Vector{String}

The texts `model` reads on `lines`, read in batches of `batch_size` as Kraken validates: each line padded to the widest
of its batch, and lines of different heights below to the highest, as PyLaia validates.
"""
function read_lines(model::AbstractRecogniser, lines::Vector{TrainingLine}, batch_size::Int)
	layers = Tuple(network_layers(model))
	texts = Vector{String}(undef, length(lines))
	# the lines in parts of whole batches, at least 256 lines, so that only a part's images are held at a time
	for part in Iterators.partition(eachindex(lines), batch_size * cld(256, batch_size))
		inputs = batch_inputs(model, lines, part)
		# each batch padded to its widest line as the network reads it, which PP-OCRv6 scales to its height first
		widths, heights = zeros(Int, length(part)), zeros(Int, length(part))
		for batch in Iterators.partition(eachindex(part), batch_size)
			widths[batch] .= maximum(input_width(inputs[i]) for i in batch)
			heights[batch] .= maximum(inputs[i] isa AbstractMatrix ? size(inputs[i], 1) : 0 for i in batch)
		end
		Threads.@threads :dynamic for i in eachindex(part)
			x = inputs[i]
			padded = x isa AbstractMatrix ? padded_line(x, widths[i], heights[i]) : padded_line(x, widths[i])
			logits, _ = training_logits(layers, padded, input_width(x))
			texts[part[i]] = transcription(model, decode(model, NNlib.softmax(logits; dims = 1)))
		end
	end
	texts
end

"""
The network inputs of the lines `lines[indices]`, in their order, each as `model`'s network takes it, on Julia's threads:
the image of a line given as a [`PendingImage`](@ref) is prepared now.
"""
function batch_inputs(model::AbstractRecogniser, lines::AbstractVector{TrainingLine}, indices)
	inputs = Vector{Any}(undef, length(indices))
	Threads.@threads :dynamic for k in eachindex(indices)
		inputs[k] = network_input(model, line_pixels(lines[indices[k]]))
	end
	identity.(inputs)
end

"""
Whether `model`'s training keeps each of `lines` with its labels `targets` ([`training_fits`](@ref)), on Julia's threads:
a line given as a [`PendingImage`](@ref) is prepared for it, and left out when it cannot be.
"""
function lines_fit(model::AbstractRecogniser, lines::AbstractVector{TrainingLine}, targets::AbstractVector)
	fits = Vector{Bool}(undef, length(lines))
	Threads.@threads :dynamic for i in eachindex(lines)
		image = line_pixels(lines[i])
		fits[i] = image !== nothing && training_fits(model, image, targets[i])
	end
	fits
end

"""
The character and word accuracies of `model` on `lines`, read in batches of `batch_size` as Kraken validates
(`read_lines`): 1 less the edit distance of the text read from each line's text, summed, over the number of characters
of the texts, and the same of their words (split at whitespace). For a model with a token separator, the first is that
of the tokens ([`token_separator`](@ref)).
"""
function accuracy(model::AbstractRecogniser, lines::Vector{TrainingLine}, batch_size::Int)
	texts = read_lines(model, lines, batch_size)
	units = text -> text_tokens(model, text)
	1 - sum(edit_distance(units(read), units(line.text)) for (read, line) in zip(texts, lines)) / sum(length(units(line.text)) for line in lines),
		1 - sum(edit_distance(split(read), split(line.text)) for (read, line) in zip(texts, lines)) /
			sum(length(split(line.text)) for line in lines)
end

"""The number of columns of a line image as `line_image` prepares it: width × height in grey, bands × width × height in colour."""
image_width(image::AbstractMatrix) = size(image, 1)
image_width(image::AbstractArray{<:Any, 3}) = size(image, 2)
image_height(image::AbstractMatrix) = size(image, 2)
image_height(image::AbstractArray{<:Any, 3}) = size(image, 3)

# The defaults of fine_tune for a kind of model, Kraken's for its training (`ketos train`): for a model in Kraken's VGSL
# format, batches of as many lines as the computer's cores (Kraken's 1), AdamW at 0.001 without a warmup at a constant
# rate, until the accuracy stops improving, the CTC loss of a batch the sum of its lines'
default_batch_size(model::AbstractRecogniser) = :auto
default_optimiser(model::AbstractRecogniser) = kraken_adamw()
default_warmup(model::AbstractRecogniser) = 0
default_schedule(model::AbstractRecogniser) = :constant
default_epochs(model::AbstractRecogniser) = nothing
default_lag(model::AbstractRecogniser) = 10
# the most lines differentiated at the same time, for every kind of model (the vignette's Profiling gives the times measured)
default_lines_at_once(model::AbstractRecogniser) = 4
loss_reduction(model::AbstractRecogniser) = :sum

"""The norm the gradient of a step is clipped to by default (PyTorch's `clip_grad_norm_`), Kraken's 1, or `nothing`, not clipped."""
gradient_limit(model::AbstractRecogniser) = 1.0

"""A line `x` as `model`'s network takes it, distorted at random as Kraken's training distorts it (`augment`)."""
augment_input(model::AbstractRecogniser, rng, x) = Augmentation.augment(rng, x)

"""Whether `model`'s training keeps the line `image` with the labels `target`: by default, every line."""
training_fits(model::AbstractRecogniser, image, target::AbstractVector{Int}) = true

"""
The labels of a validation line's `text`, for [`training_fits`](@ref): those of the codec of `model`, or, for a text it
cannot encode, one for each character, as Kraken adds labels for the characters of the validation lines it lacks (for a
model with a token separator, one for each token, the same for the same token).
"""
function validation_labels(model::AbstractRecogniser, text::AbstractString)
	can_encode(model, text) && return encode(model, text)
	units = text_tokens(model, text)
	units isa AbstractString ? Int.(collect(units)) : indexin(units, unique(units))
end

"""
The factor of the learning rate of the step after `t` steps of Kraken's AdamW+Muon, its `lr_lambda` of `t`: with
`:constant`, 1, as Kraken has no warmup then; with `:cosine`, rising from 0 at the first step over the first `warmup`
steps, then falling along a cosine to `minimum_ratio` over the rest of the `total` steps.
"""
function muon_factor(schedule::Symbol, warmup::Int, total::Int, minimum_ratio::Float64, t::Int)
	schedule === :constant && return 1.0
	warmup > 0 && t < warmup && return t / warmup
	progress = clamp((t - warmup) / max(1, total - warmup), 0.0, 1.0)
	minimum_ratio + (1 - minimum_ratio) * 0.5 * (1 + cos(π * progress))
end

"""
	fine_tune(model, pages; validation = String[], kwargs...) -> (model, report)

`model` trained further on the text lines of `pages` (paths of ALTO or PAGE files with baselines, line polygons and
transcriptions; the (page, line) pairs of [`draw_lines`](@ref), lines of those files; or [`TrainingLine`](@ref)s
already cut for `model`),
as Kraken 7.2's `ketos train -i` trains a model it loads, with its defaults (no augmentation unless asked for). `model` is any `AbstractRecogniser` that provides what training needs (see `AbstractRecogniser`), such as a
model in Kraken's format or a PP-OCRv6 model, read by `load_model`.
The lines of `validation` (other page files, or lines, as `pages`) measure the character accuracy after each epoch; without them,
a random tenth of the lines of `pages` does (`partition`, the share kept for training). `TrainingLine`s are used as they
are: `normalisation`, `reorder` and `base_direction` apply to the texts of page files and pairs. The model given is not changed: the
model returned is the one of the epoch of best accuracy, with Kraken's metadata of a trained model (the validation
metrics of its epochs up to that one), and [`save_model`](@ref) writes it in a file that Kraken reads, a Core ML file,
or a safetensors file for PP-OCRv6.

Keywords, Kraken's defaults first, but for the size of a batch. Those of a PP-OCRv6 model are Kraken's for it, which
trains it otherwise:

- `optimiser = KrakenMuon(5e-4)` (`KrakenMuon(1e-3)` for PP-OCRv6 [Tiny]), Kraken's AdamW+Muon, whose learning rate,
  with `schedule = :cosine`, rises from 0 at the first step over `warmup = 1000` steps and falls along a cosine to
  `cosine_minimum` over the rest of the training, step by step, the steps counted as the epochs times the batches of
  all the training lines; with `schedule = :constant` it is the learning rate at every step, with no warmup, as in
  Kraken. `cosine_epochs` is not used.
- `epochs = 100` and `batch_size = 64`.
- `loss = :label_mean`: the CTC loss of a batch is the mean, over its lines, of each line's loss divided by its number
  of labels (PyTorch's `mean`, where a Kraken model's loss is the sum).
- A line wider than 2,560 columns, or whose labels, with a blank between each two the same, are more than its columns
  ÷ 8, is left out of the training and the validation; Kraken puts another line of the training data in its place.
- Each line runs through the network at its own width, where Kraken pads the lines of a batch to the widest and masks
  the padding.
- The batch normalisations keep their running means and variances, their weights and biases trained.
- `gtc = false`: the CTC loss alone. With `gtc = true`, guided training of CTC, as Kraken's: an attention decoder
  (NRTR, 4 blocks, 512 wide for PP-OCRv6 [Medium], 384 for the others), drawn from `rng`, reads the backbone's output
  and learns to write the text of each line, each character from those before it; its loss, the cross-entropy of its
  characters with a label smoothing of 0.1, the mean over the characters of the batch (each line's end counted as
  one), is added to the CTC loss, its weights trained with the rest by the same optimiser (Muon for its weight matrices
  but the last), and the model returned is without it. While the backbone is frozen, the decoder is trained, and does not
  change the backbone. The report gives the mean of its loss over the batches of each epoch.

Those of a PyLaia model are PyLaia's (`pylaia-htr-train-ctc`):

- `optimiser = Optimisers.RMSProp(5e-4, 0.99, 1e-8)`, PyTorch's RMSprop at PyLaia's learning rate, and `batch_size = 8`.
- `loss = :line_mean`: the CTC loss of a batch is the mean of its lines' losses; `clip = nothing`: the gradient is not
  clipped.
- `lag = 20`: training stops when the accuracy has not improved for 20 epochs.
- Each line is cut and scaled as the model reads it, and padded with zeros (white) to the widest of its batch, as
  PyLaia pads it.
- Dropout is PyLaia's: before each convolution, before each layer of the LSTM and before the output layer, at the
  model's rates.
- The batch normalisations keep their running means and variances, their weights and biases trained, where PyLaia's
  training updates them from each batch.
- With `resize = :union` or `:new`, a label added starts from the mean of the rows and biases of the model's
  characters, plus a row drawn as Kraken draws one, so that it starts as unlikely as they do; PyLaia itself adds none.

- `batch_size = :auto`: the lines of each step of training, padded to the widest, run on Julia's threads; `:auto` is the
  number of the computer's cores (`Sys.CPU_THREADS`), so that a batch keeps every core busy when Julia runs a thread on
  each; a number is that many lines. A batch is the same on every computer only as a number: with `:auto`, a computer
  with other cores trains in other steps. Kraken's default is 1; CATMuS Medieval was trained with batches of 64.
- `lines_at_once = :auto`: the most lines of a batch differentiated at the same time, each on a thread of its own, and no
  more than Julia's threads, nor than half the memory holds; `:auto` is 4. Lines differentiated together share the
  processor's cores, caches and memory, and, on Apple's M processors, the matrix unit that runs their convolutions,
  so that more of them at once take more memory, and can take longer: the vignette's Profiling gives the times and
  memory measured for 1 to 10 lines. The lines' gradients are added in their order whatever the number; with
  Accelerate, the gradient is the same, bit for bit; with oneMKL, on an Intel Xeon, the results of the training differed
  with the number. With OpenBLAS, while more than one line is differentiated at a time, OpenBLAS runs on one thread
  and its threads are restored after: its pool of threads, shared by the lines, slowed PP-OCRv6 [Medium] down when
  the lines and the pool's threads were more than the cores. OpenBLAS's products on one thread differ in their last
  bits from those on its own threads, so that with OpenBLAS the results of the training at one line at a time differ
  from those at more.
- `backend = NoAutoDiff()`: the gradient by Seshat's own backward pass, written by hand for every layer; or by an
  automatic differentiation, through DifferentiationInterface: `AutoEnzyme()` or `AutoMooncake()` (with Mooncake
  loaded).
- `optimiser = Optimisers.AdamW(1e-3, (0.9, 0.999), 0.0)`: the rule of each step, any of Optimisers.jl's; by default
  Kraken's, AdamW with PyTorch's rule, a learning rate of 0.001 and no weight decay. For example
  `Optimisers.Adam(1e-4)`, CATMuS Medieval's own training, `Optimisers.AdamW(1e-3, (0.9, 0.999), 0.01)`, with a weight
  decay, or `Optimisers.Momentum(1e-3, 0.9)`, SGD with momentum.
- `learning_rate = nothing`: the rule's own learning rate; a number in its place (ketos's `--lrate`). It is the rate the
  warmup rises to and the schedule starts from.
- `warmup = 0`: the number of steps over which the learning rate rises to `learning_rate` (ketos's `--warmup`), as
  Kraken raises it: its first step is at the full rate, since it sets the rate of each step after the one before, and
  the next are at 1/warmup, 2/warmup and so on of it, up to the whole.
- `schedule = :constant`: or one of Kraken's schedules (ketos's `--schedule`), PyTorch's, as Kraken steps them, at
  Kraken's defaults. Those of an epoch are stepped at its end, once the warmup is over:
  - `:cosine`, cosine annealing: the learning rate falls from `learning_rate` to `cosine_minimum = 1e-6` over
    `cosine_epochs = 10` epochs (`--cos-min-lr`, `--cos-max`), and rises again after them;
  - `:exponential`: the learning rate times `gamma = 0.1` after each epoch (`--gamma`);
  - `:step`: times `gamma` after every `step_size = 10` epochs (`--step-size`);
  - `:reduce_on_plateau`: times `plateau_factor = 0.1` (Kraken's `rop_factor`, which ketos's command line does not
    set) once the character accuracy of the validation lines has not
    improved by a relative 0.0001 for more than `plateau_patience = 5` epochs (`--sched-patience`), stepped after the
    validation.
  `:one_cycle` (`1cycle`) is stepped after every step once the warmup is over, over `epochs` times the number of
  training lines, as Kraken counts it (so with batches of more than one line the cycle is not finished): the rate rises
  from a 25th of `learning_rate` to it over the first 30% and falls to a 250,000th of it, and the momentum (Adam's first
  beta, or `Momentum`'s) falls from 0.95 to 0.85 and rises back; it needs a number of `epochs`. Adam's correction of
  its first moment is then Optimisers.jl's, the product of the betas of the steps, where PyTorch's is the current beta
  to the power of the steps. Or a
  function of the step, numbered from 1, that gives its learning rate, such as `t -> 1e-3 * 0.99^t` or a schedule of
  ParameterSchedulers.jl, which composes a warmup of its own; with it, `learning_rate` and `warmup` are not given.
- `freeze_backbone = 0`: the number of steps over which only the output layer is trained (ketos's `--freeze-backbone`):
  the other layers, the backbone, keep their weights and take no step, and their optimiser state starts when they do.
- `loss = :sum`: the CTC loss of a batch, whose gradient each step takes, is the sum of its lines' losses, as Kraken's;
  `:line_mean`, their mean, as PyLaia's; `:label_mean`, the mean of each line's loss divided by its number of labels,
  as PyTorch's reduction `mean`. A mean takes steps of the same size whatever the size of the batch; the sum's grow
  with it. The losses of the report are each line's whatever the choice.
- `clip = 1.0`: the norm, over all the weights trained, that the gradient of each step is scaled down to when it is
  larger, as Kraken's (PyTorch's `clip_grad_norm_`); `nothing` leaves it as it is.
- `epochs = nothing`: training stops when the accuracy has not improved for `lag = 10` epochs (20 for a PyLaia model), after at least
  `min_epochs = 0`; a number of epochs trains for that many.
- `normalisation`, or `normalization`: the Unicode normalisation of the texts (`:NFD`, `:NFC`, `:NFKD`, `:NFKC` or `nothing`); by default the
  model's own, from its training, as CATMuS Medieval's NFD.
- `reorder = true`: the texts put in display order, the order of the columns the network reads, by Kraken's Unicode
  Bidirectional Algorithm (ketos's `--reorder`), as a model of Hebrew, Syriac or Arabic is trained; a text of a
  left-to-right script alone is the same in both orders. `base_direction` is the direction of a line where its
  characters do not settle it (ketos's `--base-dir`): `:L`, `:R`, or `nothing`, ketos's `auto`, that of its first
  strong character. The validation compares the text read with the texts in display order, as Kraken's does.
- `separator = token_separator(model)`: the text that separates the tokens of the texts, each token one label in
  place of each character, as the symbols of a score are written (`" "` for `"clef-G2 note-C4_quarter"`), or `nothing`,
  the labels characters, as Kraken trains. The tuned model keeps it ([`token_separator`](@ref)) and reads its tokens
  joined by it; with a separator the texts are not reordered, `resize` adds and removes tokens, and the character
  accuracy of the report is that of the tokens. Only a model in Kraken's format takes one.
- `resize = :fail`: a character of the texts the model has no label for is an error; `:union` adds a label for each
  (ketos's `--resize union`); `:new` keeps only the labels of the characters of the training texts, removing the
  model's others and their rows of the output layer, and adds a label for each character it has none for, in the order
  the characters first appear in the training lines (ketos's `--resize new`, which narrows the alphabet only when a
  training text has a character the model has no label for; `:new` always does); `:reset` gives the model the labels
  of the characters of the training texts and draws its output layer anew, every label's row too, as PyLaia's
  pretraining with a new alphabet (`--train.pretrain`), its weights from PyTorch's Xavier uniform distribution and its
  biases uniform between 0 and 1.
- `augment = false`: each training line distorted at random before each step (ketos's `--augment`), as Kraken 7.2's
  augmentation distorts it: half the lines are left as they are; the others get up to 3 of 13 distortions, each drawn
  with its probability: a warp (an affine map, a perspective, a rotation of up to 2 degrees or an elastic warp), the ink
  dilated or eroded, show-through of the verso, ruled lines, the strokes of the lines above and below, a grey copy, a
  colour jitter, a gamma, an uneven light, a microfilm's contrast and grain, noise, a slight blur and a small rectangle
  erased. A line in grey, as a model in Kraken's format reads it, is left as it is by the grey copy, and the colour
  jitter scales its ink; a line in colour, as PP-OCRv6 reads it, is distorted in its three channels alike, the grey copy
  made of its channels, and the colour jitter changes its brightness, contrast, saturation and hue, as torchvision's
  ColorJitter in Kraken's. The draws are `rng`'s, so the distortions are Kraken's in kind, not value for value. The
  validation lines are not distorted.
- `rng = Random.default_rng()`: the shuffling of the lines, the validation lines, the dropout, the augmentation and the
  new labels' weights.
- `verbose = true`: a line for each epoch.
- `on_epoch = nothing`: a function called after each epoch with the report so far, as `report` below, and the model of
  the best epoch when that epoch is the best so far, else `nothing`: `on_epoch(report, best)`. With it, a training run
  in another process can write its progress, and save the best model so far, so that stopping the process keeps it.
- `device = :auto`: the device the model is trained on, as [`load_model`](@ref) takes it: `:auto` or `:cpu`, the
  CPU, or another of [`Seshat.devices`](@ref), for a model trained there.
- `lora = nothing`: a rank, to train low-rank adapters ([`lora`](@ref), Hu et al., 2022) in place of the weights:
  beside each weight matrix `lora_targets = :all_linear` chooses ([`lora_target`](@ref), names as
  [`lora_candidates`](@ref) gives them: the LSTMs' input and recurrent weights, the convolutions, as matrices of their
  outputs by their inputs times their kernel, and the linear layers, but the output layer and those an adapter would be
  no smaller than), two matrices A and B, their product times `lora_alpha` (8) over the rank (over its square root with
  `lora_rslora = true`) added to the weights; only A and B are trained, with the decoder of guided training and, when
  the labels change (`resize`), the output layer, in full. The other weights, biases and normalisations keep their
  values. The gradients of the weights are computed as without LoRA, and those of A and B from them, so that LoRA spares
  the optimiser's state of the weights, not their gradients. The model returned has the adapters of the best epoch
  merged into its weights; `report.lora` holds them, which [`save_adapter`](@ref) saves and [`load_adapter`](@ref)
  merges into the model again. A learning rate of 1e-4 to 1e-3 is usual, higher than for every weight.
- `label = "fine-tuned"` and `languages = ""`: where the model comes from, kept in its metadata as the entry `seshat`, of
  Seshat's own, which [`model_record`](@ref) reads: its label, that of `model` followed by `:` and `label`, as
  `catmus-medieval-1.6.2:czech`; the label of `model`, its base model; the folders of `pages` (or of the pages of its lines), its training data;
  `languages`, the languages of `pages`; and the references of `model`.

`report` gives the epochs (each with its mean loss per line, character and word accuracies, seconds, the learning
rate of its last step and, with `gtc = true`, the mean loss of the decoder over its batches, else `nothing`), the best of
them, the number of training and validation lines, the lines left out, the characters added and removed, the
adapters of LoRA (`lora`, else `nothing`), and whether the training changed the model's labels (`relabelled`), its
output layer then trained in full beside the adapters, which [`save_adapter`](@ref) saves with them given the model
(`output`).
"""
function fine_tune(model::AbstractRecogniser, pages::AbstractVector; validation::AbstractVector = String[],
		batch_size::Union{Int, Symbol} = default_batch_size(model), lines_at_once::Union{Int, Symbol} = :auto, optimiser::Optimisers.AbstractRule = default_optimiser(model),
		learning_rate::Union{Nothing, Real} = nothing, warmup::Int = default_warmup(model), schedule = default_schedule(model), cosine_epochs::Int = 10,
		cosine_minimum::Real = 1e-6, gamma::Real = 0.1, step_size::Int = 10, plateau_factor::Real = 0.1,
		plateau_patience::Int = 5, freeze_backbone::Int = 0, epochs::Union{Nothing, Int} = default_epochs(model), lag::Int = default_lag(model), min_epochs::Int = 0, partition::Real = 0.9,
		loss::Symbol = loss_reduction(model), clip::Union{Nothing, Real} = gradient_limit(model),
		normalisation = default_normalisation(model), normalization = normalisation, reorder::Bool = true,
		base_direction::Union{Nothing, Symbol} = nothing, separator::Union{Nothing, AbstractString} = token_separator(model),
		resize::Symbol = :fail, augment::Bool = false,
		rng = Random.default_rng(), verbose::Bool = true, on_epoch = nothing, gtc::Bool = false,
		backend::ADTypes.AbstractADType = ADTypes.NoAutoDiff(), label::AbstractString = "fine-tuned", languages::AbstractString = "",
		lora::Union{Nothing, Int} = nothing, lora_alpha::Real = 8, lora_rslora::Bool = false, lora_targets = :all_linear,
		device = :auto)
	check_device(model, device, :training)
	batch_size === :auto && (batch_size = Sys.CPU_THREADS)
	batch_size isa Int && batch_size >= 1 ||
		throw(ArgumentError("batch_size is a number of lines (1 or more) or :auto, not $(repr(batch_size))."))
	lines_at_once === :auto && (lines_at_once = default_lines_at_once(model))
	lines_at_once isa Int && lines_at_once >= 1 ||
		throw(ArgumentError("lines_at_once is a number of lines (1 or more) or :auto, not $(repr(lines_at_once))."))
	loss in (:sum, :line_mean, :label_mean) ||
		throw(ArgumentError("loss is :sum, :line_mean or :label_mean, not $(repr(loss))."))
	clip === nothing || clip > 0 || throw(ArgumentError("clip is a norm greater than 0, or nothing, not $(repr(clip))."))
	resize in (:fail, :union, :new, :reset) || throw(ArgumentError("resize is :fail, :union, :new or :reset, not $(repr(resize))."))
	base_direction in (nothing, :L, :R) || throw(ArgumentError("base_direction is :L, :R or nothing, not $(repr(base_direction))."))
	# a schedule of the caller's: a function of the step, numbered from 1, giving its learning rate
	scheduled = !(schedule isa Symbol)
	if scheduled ? !applicable(schedule, 1) : !(schedule in (:constant, :cosine, :exponential, :step, :reduce_on_plateau, :one_cycle))
		throw(ArgumentError("schedule is :constant, :cosine, :exponential, :step, :reduce_on_plateau, :one_cycle or a function of the step, not $(repr(schedule))."))
	end
	schedule === :one_cycle && epochs === nothing && throw(ArgumentError("schedule = :one_cycle needs a number of epochs."))
	# Kraken's AdamW+Muon, with its own schedules, stepped after every step
	muon = optimiser isa KrakenMuon
	muon && (scheduled || !(schedule in (:constant, :cosine))) &&
		throw(ArgumentError("With KrakenMuon, schedule is :constant or :cosine, Kraken's schedules of AdamW+Muon, not $(repr(schedule))."))
	muon && schedule === :cosine && epochs === nothing &&
		throw(ArgumentError("KrakenMuon's :cosine schedule runs over a number of epochs: give epochs."))
	step_size >= 1 && plateau_patience >= 0 || throw(ArgumentError("step_size is 1 or more epochs, and plateau_patience 0 or more."))
	scheduled && (learning_rate !== nothing || warmup > 0) &&
		throw(ArgumentError("A schedule function gives the learning rate of every step: learning_rate and warmup are for Kraken's schedules."))
	warmup >= 0 && freeze_backbone >= 0 && cosine_epochs >= 1 ||
		throw(ArgumentError("warmup and freeze_backbone are 0 or more steps, and cosine_epochs 1 or more epochs."))
	base = learning_rate === nothing ? rule_learning_rate(optimiser) : Float64(learning_rate)
	base === nothing && (learning_rate !== nothing || warmup > 0 || schedule !== :constant) &&
		throw(ArgumentError("$(typeof(optimiser)) has no learning rate to set, warm up or schedule."))
	learning_rate === nothing || (optimiser = Optimisers.adjust(optimiser, base))
	check_backend(network_layers(model), backend)
	gtc && !(model isa PPOCRRecogniser) &&
		throw(ArgumentError("gtc = true is guided training of CTC, which Kraken uses for PP-OCRv6 models, not for $(typeof(model))."))
	gtc && !(backend isa ADTypes.NoAutoDiff) &&
		throw(ArgumentError("gtc = true trains with Seshat's own backward pass (backend = NoAutoDiff())."))
	# normalization, the name of the keyword spelt with a z, read in place of normalisation when it is given
	form = normalization === nothing ? nothing : Symbol(normalization)
	# the model whose labels are tokens, when there is a separator, and whose texts are then kept in their order
	tuned = with_token_separator(deepcopy(model), separator)
	separator === nothing || (reorder = false)
	train, skipped = training_set(model, pages, form; reorder, base_direction)
	if isempty(validation)
		order = Random.randperm(rng, length(train))
		kept = trunc(Int, length(train) * partition)
		train, valid = train[order[1:kept]], train[order[kept + 1:end]]
	else
		valid, left = training_set(model, validation, form; reorder, base_direction)
		skipped += left
	end
	isempty(train) && throw(ArgumentError("No lines to train on."))
	isempty(valid) && throw(ArgumentError("No lines to validate on."))
	# the characters the model has no label for, as Kraken finds them when a text cannot be encoded
	codes = Set(labels(model))
	units = text -> text_tokens(text, separator)
	failing = [line.text for line in train if !can_encode(tuned, line.text)]
	missing_characters = sort(unique(string(c) for text in failing for c in units(text) if !(string(c) in codes)))
	removed_characters = String[]
	resize === :fail && !isempty(failing) && throw(ArgumentError("The training texts have characters the model has no " *
		"label for: " * join(missing_characters, " ") * ". Use resize = :union, :new or :reset to add them."))
	if resize === :new
		# Kraken's merge of the model's codec with that of the training texts: the model's labels of their characters
		# (and the blank) kept in order, then the characters it has none for, in their order of first appearance
		alphabet = unique(string(c) for line in train for c in units(line.text))
		characters = Set(alphabet)
		keep = [label for (label, code) in enumerate(labels(model)) if isempty(code) || code in characters]
		removed_characters = [code for code in labels(model) if !isempty(code) && !(code in characters)]
		missing_characters = [c for c in alphabet if !(c in codes)]
		tuned = keep_labels(tuned, keep)
	elseif resize === :reset
		# PyLaia's pretraining with a new alphabet: the characters of the training texts, in their order of first
		# appearance, and an output layer drawn anew
		alphabet = unique(string(c) for line in train for c in units(line.text))
		characters = Set(alphabet)
		removed_characters = [code for code in labels(model) if !isempty(code) && !(code in characters)]
		missing_characters = [c for c in alphabet if !(c in codes)]
		tuned = reset_labels(tuned, alphabet, rng)
	elseif !isempty(failing)
		missing_characters = sort([c for c in Set(string(c) for line in train for c in units(line.text)) if !(c in codes)])
	end
	resize === :reset || (tuned = add_labels(tuned, missing_characters, rng))
	# the steps of KrakenMuon's cosine, Lightning's estimate: the epochs times the batches of an epoch, of all the lines,
	# since Kraken puts another line in place of one it leaves out
	total_steps = muon && epochs !== nothing ? epochs * cld(length(train), batch_size) : 0
	targets = [encode(tuned, line.text) for line in train]
	# the lines the model's training leaves out, too wide or with too many labels for its output (PP-OCRv6's)
	fits = lines_fit(tuned, train, targets)
	valid_fits = lines_fit(tuned, valid, [validation_labels(tuned, line.text) for line in valid])
	skipped += count(!, fits) + count(!, valid_fits)
	train, targets, valid = train[fits], targets[fits], valid[valid_fits]
	isempty(train) && throw(ArgumentError("No lines to train on."))
	isempty(valid) && throw(ArgumentError("No lines to validate on."))
	limit = clip === nothing ? nothing : Float64(clip)
	layers = Tuple(network_layers(tuned))
	# guided training: the body with a decoder, its weights after the body's
	gtc && (layers = with_decoder(layers, length(labels(tuned)), rng))
	decoder_count = gtc ? length(decoder_weights(first(layers).decoder)) : 0
	parameters = weights(layers)
	# the gradients of the lines differentiated at a time, and the arrays of their passes, used again from batch to batch
	buffers = typeof(layers)[]
	workspaces = TrainingWorkspace[]
	# the weights of the output layer, the last, which alone are trained while the backbone is frozen, with the decoder's
	output = length(weights(Base.front(layers))) + 1:length(parameters)
	guided = output.start - decoder_count:output.start - 1
	# LoRA: adapters beside the weights chosen, trained in their place, and in full only the decoder of guided training
	# and the output layer when its labels changed, as peft's modules_to_save; the other weights kept as they are
	adapters, adapted, trained, full = nothing, Int[], parameters, Int[]
	relabelled = !isempty(missing_characters) || !isempty(removed_characters) || resize === :reset
	if lora !== nothing
		full = vcat(collect(guided), relabelled ? collect(output) : Int[])
		adapters, adapted, trained, groups = lora_training(tuned, layers, parameters, weight_groups(layers), full; rank = lora,
			alpha = lora_alpha, rslora = lora_rslora, targets = lora_targets, rng)
		# while the backbone is frozen, only the weights trained in full
		guided, output = 2 * length(adapters.adapters) + 1:length(trained), 1:0
		state = Optimiser(optimiser, trained, groups)
	else
		state = Optimiser(optimiser, parameters, weight_groups(layers))
	end
	# Kraken's count of steps (Lightning's global step), the learning rate (and the momentum of a 1cycle) of the next
	# step, the steps of the schedule, and the best accuracy and the epochs without it of a reduce-on-plateau
	steps, rate, momentum, scheduler_steps, plateau_best, plateau_bad = 0, base, nothing, 0, -Inf, 0
	cycle = schedule === :one_cycle ? epochs * length(train) : 0
	schedule === :one_cycle && ((rate, momentum) = one_cycle(base, cycle, 0))
	history = NamedTuple{(:epoch, :loss, :accuracy, :word_accuracy, :seconds, :learning_rate, :gtc_loss),
		Tuple{Int, Float64, Float64, Float64, Float64, Union{Nothing, Float64}, Union{Nothing, Float64}}}[]
	best, best_layers, best_score = 0, deepcopy(network_layers(tuned)), -Inf
	best_adapters = adapters === nothing ? nothing : lora_state(adapters)
	# Lightning's early stopping on the accuracy: once it calls for a stop, training stops when `min_epochs` are done
	score_to_beat, waiting, stopping = -Inf, 0, false
	verbose && println("Training on ", length(train), " lines, validating on ", length(valid), " lines",
		isempty(missing_characters) ? "" : ", with $(length(missing_characters)) new character$(length(missing_characters) == 1 ? "" : "s")",
		isempty(removed_characters) ? "" : ", without $(length(removed_characters)) of the model's", ".")
	epoch = 0
	while epochs === nothing || epoch < epochs
		epoch += 1
		started = time()
		total = 0.0
		guide_total, batches = 0.0, 0
		used = rate
		for batch in Iterators.partition(Random.randperm(rng, length(train)), batch_size)
			lines = batch_inputs(tuned, train, batch)
			augment && (lines = [augment_input(tuned, rng, x) for x in lines])
			seeds = [rand(rng, UInt64) for _ in batch]
			frozen = steps < freeze_backbone
			# PyTorch's reduction `mean`: each line's loss over the length of its text, averaged over the batch; PyLaia's
			# mean of the lines' losses; Kraken's sum
			scales = loss === :label_mean ? [1.0f0 / Float32(length(batch) * max(1, length(targets[i]))) for i in batch] :
				loss === :line_mean ? fill(1.0f0 / Float32(length(batch)), length(batch)) : ones(Float32, length(batch))
			# Kraken's loss of guided training: the mean over the characters of the batch, each line's end counted
			characters = gtc ? sum(length(targets[i]) + 1 for i in batch) : 0
			guide_scales = fill(gtc ? 1.0f0 / Float32(characters) : 0.0f0, length(batch))
			batch_loss, gradient = batch_gradient(layers, padded_lines(lines), [input_width(x) for x in lines], targets[batch], seeds;
				backend, first_trained = frozen ? length(layers) : 1, scales, guide_scales, lines_at_once, buffers, workspaces)
			total += batch_loss
			gtc && (guide_total += first(gradient).decoder.loss[1])
			batches += 1
			gradients = [g for (g, _) in weights(gradient; like = layers)]
			# the gradients of each adapter's A and B, from those of its layer's weights
			adapters === nothing || (gradients = lora_step_gradients(adapters, adapted, gradients, full))
			active = frozen ? vcat(guided, output) : eachindex(trained)
			scheduled && (rate = Float64(schedule(steps + 1)))
			muon && (rate = base * muon_factor(schedule, warmup, total_steps, Float64(cosine_minimum) / base, steps))
			used = rate
			limit === nothing || clip!(gradients[active], trained[active], limit)
			step!(state, trained, gradients; rule = step_rule(optimiser, base, rate, momentum), active)
			adapters === nothing || lora_merge!(adapters)
			# Kraken's warmup sets the learning rate of the next step after each step
			!muon && warmup > 0 && steps < warmup && (rate = min(1.0, (steps + 1) / warmup) * base)
			steps += 1
			if schedule === :one_cycle && steps >= warmup
				scheduler_steps += 1
				rate, momentum = one_cycle(base, cycle, scheduler_steps)
			end
		end
		if schedule in (:cosine, :exponential, :step) && steps >= warmup
			scheduler_steps += 1
			rate = schedule === :cosine ? cosine_rate(base, Float64(cosine_minimum), cosine_epochs, scheduler_steps) :
				schedule === :exponential ? base * gamma^scheduler_steps : base * gamma^(scheduler_steps ÷ step_size)
		end
		score, words = accuracy(tuned, valid, batch_size)
		# PyTorch's ReduceLROnPlateau on the accuracy (mode max, a relative threshold of 0.0001, no cooldown)
		if schedule === :reduce_on_plateau && steps >= warmup
			if score > plateau_best * (1 + 1e-4)
				plateau_best, plateau_bad = score, 0
			else
				plateau_bad += 1
			end
			if plateau_bad > plateau_patience
				reduced = rate * plateau_factor
				rate - reduced > 1e-8 && (rate = reduced)
				plateau_bad = 0
			end
		end
		gtc_loss = gtc ? guide_total / batches : nothing
		push!(history, (epoch = epoch, loss = total / length(train), accuracy = score, word_accuracy = words,
			seconds = time() - started, learning_rate = used, gtc_loss = gtc_loss))
		verbose && println("Epoch ", epoch, ": mean loss ", round(total / length(train); digits = 4),
			gtc ? ", GTC loss $(round(gtc_loss; digits = 4))" : "", ", accuracy ",
			round(score; digits = 4), ", ", round(time() - started; digits = 1), " s")
		verbose && flush(stdout)
		improved = score > best_score
		if improved
			best, best_layers, best_score = epoch, deepcopy(network_layers(tuned)), score
			adapters === nothing || (best_adapters = lora_state(adapters))
		end
		on_epoch === nothing || on_epoch(training_report(history, best, train, valid, skipped, missing_characters, removed_characters, adapters;
			relabelled),
			improved ? lora_record(trained_model(model, tuned, best_layers, history[1:best], train, pages, label, languages), adapters) : nothing)
		epochs === nothing || continue
		# a stop at an accuracy of 1, or after `lag` epochs without a better one
		if score >= 1
			stopping = true
		elseif score > score_to_beat
			score_to_beat, waiting = score, 0
		else
			waiting += 1
			stopping |= waiting >= lag
		end
		stopping && epoch >= min_epochs && break
	end
	# the adapters of the best epoch, which its layers hold merged
	adapters === nothing || lora_restore!(adapters, best_adapters)
	lora_record(trained_model(model, tuned, best_layers, history[1:best], train, pages, label, languages), adapters),
		training_report(history, best, train, valid, skipped, missing_characters, removed_characters, adapters; relabelled)
end

"""`model`, trained with the adapters `lora`, with their rank, alpha and number of layers in where it comes from (its metadata's `seshat`)."""
function lora_record(model, lora)
	(lora === nothing || !hasproperty(model, :metadata) || !haskey(model.metadata, "seshat")) && return model
	model.metadata["seshat"]["lora"] = Dict{String, Any}("rank" => lora.rank, "alpha" => lora.alpha, "rslora" => lora.rslora,
		"layers" => length(lora.adapters))
	model
end

"""The model `tuned` with the layers of its best epoch, its training recorded and where it comes from (`model`, `pages`, `label`, `languages`)."""
function trained_model(model, tuned, best_layers, epochs, train, pages, label, languages)
	result = record_training(with_layers(tuned, deepcopy(best_layers), labels(tuned)), epochs, train)
	hasproperty(result, :metadata) && (result.metadata["seshat"] = fine_tune_origin(model, pages, label, languages))
	result
end

"""
	training_progress(folder) -> TrainingProgress

An `on_epoch` function for [`fine_tune`](@ref) that keeps the progress of a training in `folder`, made when it is not
there, so that another process, or a panel, can follow it while it runs: after each epoch, `progress.json`, the report
so far (each epoch with its mean loss, character and word error rates on the validation lines, learning rate and
seconds; the best epoch; the lines trained and validated on, and those left out; the characters added and removed; for
a layout model, each epoch's mean IU, pixel accuracy, frequency-weighted IU and baseline precision, recall and F1, the
pages trained and validated on, and its classes, with those added and removed; for PP-DocLayoutV4, each epoch's
mean average precision, validation loss and its parts, the pages trained and validated on, and its kinds, with those added),
with the state `training`; and, when the epoch is the best so far, its model, saved as `best.safetensors` (a PyLaia
model, PP-DocLayoutV4 or a TrOCR model as the folder `best`, [`saved_name`](@ref)), and, of a model trained with
LoRA, its adapters as the folder `best-adapter` ([`save_adapter`](@ref)). Stopping the
training keeps the model of the best epoch so far. Each file is written under another name, then put in place, so
that it is never read half written. Once `fine_tune` returns, `progress(report, nothing; state = "finished")` marks the
training finished; `state = "failed"` with a `message` says why it stopped.
"""
training_progress(folder::AbstractString) = (mkpath(folder); TrainingProgress(abspath(folder), nothing))

"""The name `model` is saved under in a folder, from `stem`: a safetensors file, or a folder for a PyLaia model or PP-DocLayoutV4."""
saved_name(model, stem::AbstractString) = stem * ".safetensors"

"""The progress of a training kept in a folder ([`training_progress`](@ref)): the report of its last epoch."""
mutable struct TrainingProgress
	folder::String
	report::Any
end

function (progress::TrainingProgress)(report, best; state::AbstractString = "training", message::AbstractString = "")
	report === nothing || (progress.report = report)
	if best !== nothing
		part = joinpath(progress.folder, "." * saved_name(best, "best"))
		save_model(part, best)
		mv(part, joinpath(progress.folder, saved_name(best, "best")); force = true)
		# a model trained with LoRA: its adapters, those of this epoch, as peft saves them
		adapters = report !== nothing && hasproperty(report, :lora) ? report.lora : nothing
		if adapters !== nothing
			part = joinpath(progress.folder, ".best-adapter")
			# with the output layer when the training changed the labels, trained in full beside the adapters
			relabelled = hasproperty(report, :relabelled) && report.relabelled
			save_adapter(part, adapters; base = hasproperty(best, :folder) ? best.folder : "", output = relabelled ? best : nothing)
			mv(part, joinpath(progress.folder, "best-adapter"); force = true)
		end
	end
	summary = Dict{String, Any}("state" => state, "message" => message)
	r = progress.report
	if r !== nothing && hasproperty(r, :added_kinds)
		# PP-DocLayoutV4's: its losses, pages and kinds
		summary["epochs"] = [Dict{String, Any}("epoch" => e.epoch, "loss" => e.loss, "map" => e.map, "map50" => e.map50,
			"validation_loss" => e.validation_loss,
			"class" => e.class, "coord" => e.coord, "geo" => e.geo, "relative" => e.relative, "successor" => e.successor,
			"learning_rate" => e.learning_rate, "seconds" => e.seconds) for e in r.epochs]
		merge!(summary, Dict{String, Any}("best" => r.best, "training_pages" => basename.(r.training_pages),
			"validation_pages" => basename.(r.validation_pages), "labels" => r.labels, "added_kinds" => r.added_kinds))
	elseif r !== nothing && hasproperty(r, :training_pages)
		# a layout model's: its validation metrics, pages and classes
		summary["epochs"] = [Dict{String, Any}("epoch" => e.epoch, "loss" => e.loss, "mean_iu" => e.mean_iu,
			"accuracy" => e.accuracy, "freq_iu" => e.freq_iu, "precision" => e.precision, "recall" => e.recall, "f1" => e.f1,
			"learning_rate" => e.learning_rate, "seconds" => e.seconds) for e in r.epochs]
		merge!(summary, Dict{String, Any}("best" => r.best, "training_pages" => basename.(r.training_pages),
			"validation_pages" => basename.(r.validation_pages), "class_mapping" => r.class_mapping,
			"added_classes" => r.added_classes, "removed_classes" => r.removed_classes))
	elseif r !== nothing && hasproperty(r, :too_long)
		# a model's that writes tokens (TrOCR, PaddleOCR-VL): its error rates, its lines, and those left out as unreadable or longer than its decoder's positions
		summary["epochs"] = [Dict{String, Any}("epoch" => e.epoch, "loss" => e.loss, "cer" => e.cer, "wer" => e.wer,
			"learning_rate" => e.learning_rate, "seconds" => e.seconds) for e in r.epochs]
		merge!(summary, Dict{String, Any}("best" => r.best, "training_lines" => r.training_lines,
			"validation_lines" => r.validation_lines, "skipped_lines" => r.skipped + r.too_long,
			"added_characters" => String[], "removed_characters" => String[]))
	elseif r !== nothing
		summary["epochs"] = [Dict{String, Any}("epoch" => e.epoch, "loss" => e.loss, "cer" => 1 - e.accuracy,
			"wer" => 1 - e.word_accuracy, "learning_rate" => e.learning_rate, "seconds" => e.seconds,
			"gtc_loss" => get(e, :gtc_loss, nothing)) for e in r.epochs]
		merge!(summary, Dict{String, Any}("best" => r.best, "training_lines" => r.training_lines,
			"validation_lines" => r.validation_lines, "skipped_lines" => r.skipped_lines,
			"added_characters" => r.added_characters, "removed_characters" => r.removed_characters))
	end
	part = joinpath(progress.folder, ".progress.json")
	write(part, JSON.json(summary))
	mv(part, joinpath(progress.folder, "progress.json"); force = true)
	nothing
end

"""The report of [`fine_tune`](@ref) of its epochs so far."""
training_report(history, best, train, valid, skipped, added, removed, lora = nothing; relabelled::Bool = false) =
	(epochs = copy(history), best = best, training_lines = length(train), validation_lines = length(valid),
		skipped_lines = skipped, added_characters = added, removed_characters = removed, lora = lora, relabelled = relabelled)

"""
Kraken's metadata of a model it has trained, from that of `model`, the model it loaded: the validation metrics of the
`epochs` (counted from 0), in place of those of its earlier training, the image mode of the training `lines` (`1` when
every one has two shades only, else `L`), the line images of today's line extraction, and its codec and VGSL
specification, as Kraken 7.2 keeps them in its metadata too. The parameters of the earlier training (`hyper_params`) are
kept, with the normalisation of its texts.
"""
function trained_metadata(model::LineRecogniser, epochs, lines::Vector{TrainingLine})
	out = copy(model.metadata)
	out["metrics"] = Any[Any[e.epoch - 1, Dict{String, Any}("val_accuracy" => e.accuracy, "val_word_accuracy" => e.word_accuracy,
		"val_metric" => e.accuracy)] for e in epochs]
	out["accuracy"] = Any[]
	out["one_channel_mode"] = all(line -> length(unique(line_pixels(line))) == 2, lines) ? "1" : "L"
	out["legacy_polygons"] = false
	out["model_type"] = "recognition"
	out["codec"] = codec_map(model)
	out["vgsl"] = model.vgsl
	out
end

"""
Where a model fine-tuned from `model` on `pages` comes from, as `fine_tune` keeps it in its metadata (`seshat`): its
label, that of `model` (as `model_record` finds it, from the checksum of the file it was read from) followed by `:` and
`label`; the label of `model`; the folders of `pages`; `languages`; and the references of `model`.
"""
function fine_tune_origin(model::AbstractRecogniser, pages::AbstractVector, label::AbstractString, languages::AbstractString)
	base = model_origin(model.metadata, model_checksum(model))
	base_label = isempty(base.label) ? "unknown" : base.label
	Dict{String, Any}("label" => string(base_label, ":", label), "base_model" => base_label,
		"training_data" => join(unique(dirname.(abspath.(source_pages(pages)))), "; "), "languages" => languages, "references" => base.references)
end

"""The page files of `pages`: themselves, or those the lines come from."""
source_pages(pages::AbstractVector{<:AbstractString}) = pages
source_pages(lines::AbstractVector{TrainingLine}) = unique(line.page for line in lines if !isempty(line.page))
source_pages(lines::AbstractVector{<:Tuple{AbstractString, Integer}}) = unique(String(page) for (page, _) in lines)
source_pages(lines::AbstractVector) = String[]

"""The checksum of the file `model` was read from, or `""`: a Core ML file's, which the model keeps."""
model_checksum(model::LineRecogniser) = isempty(model.file) ? "" : bytes2hex(SHA.sha256(model.file))

"""`model` with Kraken's metadata of a model it has trained (`trained_metadata`)."""
record_training(model::LineRecogniser, epochs, lines::Vector{TrainingLine}) =
	LineRecogniser(model.layers, model.codec, model.height, model.channels, model.vgsl,
		trained_metadata(model, epochs, lines), model.file, model.prefix, model.biases)

"""The codec of `model` as Kraken saves it, each text with its label (the blank, label 0, has none)."""
codec_map(model::LineRecogniser) = Dict(code => [label - 1] for (label, code) in enumerate(model.codec) if !isempty(code))

"""The Unicode normalisation of the texts `model` was trained on, from its metadata, or `nothing`."""
function default_normalisation(model::LineRecogniser)
	parameters = get(model.metadata, "hyper_params", nothing)
	parameters === nothing && return nothing
	form = get(parameters, "normalization", nothing)
	form isa AbstractString && !isempty(form) ? Symbol(form) : nothing
end

"""Whether the codec of `model` encodes `text`."""
function can_encode(model::AbstractRecogniser, text::AbstractString)
	try
		encode(model, text)
		true
	catch error
		error isa ArgumentError || rethrow()
		false
	end
end
