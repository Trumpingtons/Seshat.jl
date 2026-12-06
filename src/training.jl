# Ported from Kraken 7.2 (kraken/train/vgsl.py, kraken/lib/codec.py, kraken/lib/dataset/recognition.py), Copyright Benjamin Kiessling, Apache License 2.0: see NOTICE.md.
# Ported in part from PyTorch 2.14, Copyright Facebook, Inc. and the PyTorch contributors, BSD 3-Clause License: see NOTICE.md.
# Fine-tuning a recognition model in Kraken's format as Kraken 7.2's `ketos train` trains a model it loads (`-i`), with its
# defaults: the lines of ALTO or PAGE files and their transcriptions, the texts normalised as Kraken's training data
# normalises them, batches of shuffled lines, the CTC loss with dropout, the gradient clipped to a norm of 1, a step of
# an Optimisers.jl rule (by default AdamW, with PyTorch's rule) at a constant learning rate, the character accuracy on
# validation lines after each epoch, and early stopping, the model of the best epoch kept; the training lines augmented
# as Kraken's are on request (augment.jl).

"""
	TrainingLine

A line to train or validate on: its image, cut and prepared as the model reads it (`line_image`; for a model in Kraken's format,
in grey, scaled to the model's height and padded, width × height), and its text as Kraken's training data has it.
"""
struct TrainingLine
	image::AbstractArray
	text::String
end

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
The lines of the ALTO or PAGE files `paths` that Kraken trains on, cut and scaled for `model`, and the number of lines
left out: those without text (after normalisation) or without a boundary, and those that cannot be cut. The texts are
put in display order with `reorder` (see `training_text`).
"""
function training_lines(model::AbstractRecogniser, paths::AbstractVector{<:AbstractString}, form; reorder::Bool = true,
		base_direction::Union{Nothing, Symbol} = nothing)
	pages = Vector{Vector{TrainingLine}}(undef, length(paths))
	skipped = zeros(Int, length(paths))
	Threads.@threads :dynamic for k in eachindex(paths)
		page = read_page(paths[k])
		image = read_image(page.image)
		lines = TrainingLine[]
		for line in page.lines
			text = training_text(line.text, form; reorder, base_direction)
			if isempty(text) || line.boundary === nothing
				skipped[k] += 1
				continue
			end
			scaled = try
				line_image(model, cut_line(image, line.baseline, line.boundary))
			catch error
				error isa ArgumentError || rethrow()
				nothing
			end
			if scaled === nothing
				skipped[k] += 1
				continue
			end
			push!(lines, TrainingLine(scaled, text))
		end
		pages[k] = lines
	end
	reduce(vcat, pages; init = TrainingLine[]), sum(skipped; init = 0)
end

"""
`model` with an output label for each of `characters` (strings) after its last, in their order, as Kraken's `--resize
union` adds them: a row of the output layer for each, drawn from PyTorch's Xavier uniform distribution with `rng`, and
a bias of 0.
"""
function add_labels(model::AbstractRecogniser, characters::Vector{String}, rng)
	isempty(characters) && return model
	output = network_layers(model)[end]
	output isa Linear || throw(ArgumentError("The last layer of the model is not an output layer to add labels to."))
	inputs = size(output.weight, 2)
	k = length(characters)
	bound = sqrt(6 / (inputs + k))
	rows = Float32.((2 .* rand(rng, Float32, k, inputs) .- 1) .* bound)
	layers = copy(network_layers(model))
	layers[end] = Linear(vcat(output.weight, rows), vcat(output.bias, zeros(Float32, k)))
	with_layers(model, layers, vcat(labels(model), characters))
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

"""The VGSL specification `vgsl` with an output layer of `labels` labels."""
output_labels(vgsl::AbstractString, labels::Int) =
	replace(vgsl, r"O(\{\w+\})?1c\d+" => s -> replace(s, r"\d+$" => string(labels)))

"""
The weights of `layers`, each with the number of PyTorch's parameters it stands for: 2 for an LSTM's bias, the sum of
PyTorch's two, which have the same gradient and move by the same step.
"""
function weights(layers)
	out = Tuple{Array{Float32}, Int}[]
	for layer in layers
		if layer isa Convolution || layer isa Linear || layer isa GroupNorm
			push!(out, (layer.weight, 1), (layer.bias, 1))
		elseif layer isa BidirectionalLSTM
			for d in (layer.forward, layer.backward)
				push!(out, (d.input, 1), (d.recurrent, 1), (d.bias, 2))
			end
		end
	end
	out
end

"""
An Optimisers.jl rule and its state for each of the weights of a network.
"""
struct Optimiser{R <: Optimisers.AbstractRule}
	rule::R
	states::Vector{Any}
end

Optimiser(rule::Optimisers.AbstractRule, weights) = Optimiser(rule, Any[Optimisers.init(rule, w) for (w, _) in weights])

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
		optimiser.states[k], update = Optimisers.apply!(rule, optimiser.states[k], copies == 1 ? w : w ./ copies, g)
		w .-= copies .* Base.Broadcast.materialize(update)
	end
end

"""
The gradients scaled to a norm of at most `limit`, as PyTorch's `clip_grad_norm_`, the norm over all of PyTorch's
parameters (an LSTM's bias counted twice); the norm before.
"""
function clip!(gradients, weights, limit::Float64)
	norm = sqrt(sum(copies * sum(abs2, Float64.(g)) for (g, (_, copies)) in zip(gradients, weights)))
	scale = min(Float32(limit) / (Float32(norm) + 1f-6), 1f0)
	foreach(g -> g .*= scale, gradients)
	norm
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
The character and word accuracies of `model` on `lines`, read in batches of `batch_size` as Kraken validates: 1 less the
edit distance of the text read from each line's text, summed, over the number of characters of the texts, and the same
of their words (split at whitespace).
"""
function accuracy(model::AbstractRecogniser, lines::Vector{TrainingLine}, batch_size::Int)
	layers = Tuple(network_layers(model))
	# each line padded to the widest of its batch
	widths = zeros(Int, length(lines))
	for batch in Iterators.partition(eachindex(lines), batch_size)
		widths[batch] .= maximum(size(lines[i].image, 1) for i in batch)
	end
	errors = zeros(Int, length(lines))
	word_errors = zeros(Int, length(lines))
	Threads.@threads :dynamic for i in eachindex(lines)
		x = network_input(model, lines[i].image)
		padded = zeros(Float32, widths[i], size(x, 1), 1, 1)
		padded[1:size(x, 2), :, 1, 1] = permutedims(x)
		logits, _ = training_logits(layers, padded, size(x, 2))
		read = transcription(decode(model, NNlib.softmax(logits; dims = 1)))
		errors[i] = edit_distance(read, lines[i].text)
		word_errors[i] = edit_distance(split(read), split(lines[i].text))
	end
	1 - sum(errors) / sum(length(line.text) for line in lines),
		1 - sum(word_errors) / sum(length(split(line.text)) for line in lines)
end

"""
	fine_tune(model, pages; validation = String[], kwargs...) -> (model, report)

`model` trained further on the text lines of `pages` (paths of ALTO or PAGE files with baselines, line polygons and
transcriptions), as Kraken 7.2's `ketos train -i` trains a model it loads, with its defaults (no augmentation unless
asked for). `model` is any `AbstractRecogniser` that provides what training needs (see `AbstractRecogniser`), such as a
model in Kraken's format read by `load_model`.
The lines of `validation` (other page files) measure the character accuracy after each epoch; without them, a random
tenth of the lines of `pages` does (`partition`, the share kept for training). The model given is not changed: the
model returned is the one of the epoch of best accuracy, with Kraken's metadata of a trained model (the validation
metrics of its epochs up to that one), and [`save_model`](@ref) writes it as a Core ML file that Kraken reads.

Keywords, Kraken's defaults first, but for the size of a batch:

- `batch_size = :auto`: the lines of each step of training, padded to the widest, run on Julia's threads; `:auto` is the
  number of the computer's cores (`Sys.CPU_THREADS`), so that a batch keeps every core busy when Julia runs a thread on
  each; a number is that many lines. A batch is the same on every computer only as a number: with `:auto`, a computer
  with other cores trains in other steps. Kraken's default is 1; CATMuS Medieval was trained with batches of 64.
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
- `epochs = nothing`: training stops when the accuracy has not improved for `lag = 10` epochs, after at least
  `min_epochs = 0`; a number of epochs trains for that many.
- `normalisation`, or `normalization`: the Unicode normalisation of the texts (`:NFD`, `:NFC`, `:NFKD`, `:NFKC` or `nothing`); by default the
  model's own, from its training, as CATMuS Medieval's NFD.
- `reorder = true`: the texts put in display order, the order of the columns the network reads, by Kraken's Unicode
  Bidirectional Algorithm (ketos's `--reorder`), as a model of Hebrew, Syriac or Arabic is trained; a text of a
  left-to-right script alone is the same in both orders. `base_direction` is the direction of a line where its
  characters do not settle it (ketos's `--base-dir`): `:L`, `:R`, or `nothing`, ketos's `auto`, that of its first
  strong character. The validation compares the text read with the texts in display order, as Kraken's does.
- `resize = :fail`: a character of the texts the model has no label for is an error; `:union` adds a label for each
  (ketos's `--resize union`); `:new` keeps only the labels of the characters of the training texts, removing the
  model's others and their rows of the output layer, and adds a label for each character it has none for, in the order
  the characters first appear in the training lines (ketos's `--resize new`, which narrows the alphabet only when a
  training text has a character the model has no label for; `:new` always does).
- `augment = false`: each training line distorted at random before each step (ketos's `--augment`), as Kraken 7.2's
  augmentation distorts it: half the lines are left as they are; the others get up to 3 of 13 distortions, each drawn
  with its probability: a warp (an affine map, a perspective, a rotation of up to 2 degrees or an elastic warp), the ink
  dilated or eroded, show-through of the verso, ruled lines, the strokes of the lines above and below, a brightness, a
  gamma, an uneven light, a microfilm's contrast and grain, noise, a slight blur and a small rectangle erased (and a
  grey copy, which a grey line already is). The draws are `rng`'s, so the distortions are Kraken's in kind, not value
  for value. The validation lines are not distorted.
- `rng = Random.default_rng()`: the shuffling of the lines, the validation lines, the dropout, the augmentation and the
  new labels' weights.
- `verbose = true`: a line for each epoch.
- `label = "fine-tuned"` and `languages = ""`: where the model comes from, kept in its metadata as the entry `seshat`, of
  Seshat's own, which [`model_record`](@ref) reads: its label, that of `model` followed by `:` and `label`, as
  `catmus-medieval-1.6.2:czech`; the label of `model`, its base model; the folders of `pages`, its training data;
  `languages`, the languages of `pages`; and the references of `model`.

`report` gives the epochs (each with its mean loss per line, character and word accuracies, seconds and the learning
rate of its last step), the best of
them, the number of training and validation lines, the lines left out and the characters added and removed.
"""
function fine_tune(model::AbstractRecogniser, pages::AbstractVector{<:AbstractString}; validation::AbstractVector{<:AbstractString} = String[],
		batch_size::Union{Int, Symbol} = :auto, optimiser::Optimisers.AbstractRule = kraken_adamw(),
		learning_rate::Union{Nothing, Real} = nothing, warmup::Int = 0, schedule = :constant, cosine_epochs::Int = 10,
		cosine_minimum::Real = 1e-6, gamma::Real = 0.1, step_size::Int = 10, plateau_factor::Real = 0.1,
		plateau_patience::Int = 5, freeze_backbone::Int = 0, epochs::Union{Nothing, Int} = nothing, lag::Int = 10, min_epochs::Int = 0, partition::Real = 0.9,
		normalisation = default_normalisation(model), normalization = normalisation, reorder::Bool = true,
		base_direction::Union{Nothing, Symbol} = nothing, resize::Symbol = :fail, augment::Bool = false,
		rng = Random.default_rng(), verbose::Bool = true,
		backend::ADTypes.AbstractADType = ADTypes.NoAutoDiff(), label::AbstractString = "fine-tuned", languages::AbstractString = "")
	batch_size === :auto && (batch_size = Sys.CPU_THREADS)
	batch_size isa Int && batch_size >= 1 ||
		throw(ArgumentError("batch_size is a number of lines (1 or more) or :auto, not $(repr(batch_size))."))
	resize in (:fail, :union, :new) || throw(ArgumentError("resize is :fail, :union or :new, not $(repr(resize))."))
	base_direction in (nothing, :L, :R) || throw(ArgumentError("base_direction is :L, :R or nothing, not $(repr(base_direction))."))
	# a schedule of the caller's: a function of the step, numbered from 1, giving its learning rate
	scheduled = !(schedule isa Symbol)
	if scheduled ? !applicable(schedule, 1) : !(schedule in (:constant, :cosine, :exponential, :step, :reduce_on_plateau, :one_cycle))
		throw(ArgumentError("schedule is :constant, :cosine, :exponential, :step, :reduce_on_plateau, :one_cycle or a function of the step, not $(repr(schedule))."))
	end
	schedule === :one_cycle && epochs === nothing && throw(ArgumentError("schedule = :one_cycle needs a number of epochs."))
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
	# normalization, the name of the keyword spelt with a z, read in place of normalisation when it is given
	form = normalization === nothing ? nothing : Symbol(normalization)
	train, skipped = training_lines(model, pages, form; reorder, base_direction)
	if isempty(validation)
		order = Random.randperm(rng, length(train))
		kept = trunc(Int, length(train) * partition)
		train, valid = train[order[1:kept]], train[order[kept + 1:end]]
	else
		valid, left = training_lines(model, validation, form; reorder, base_direction)
		skipped += left
	end
	isempty(train) && throw(ArgumentError("No lines to train on."))
	isempty(valid) && throw(ArgumentError("No lines to validate on."))
	# the characters the model has no label for, as Kraken finds them when a text cannot be encoded
	codes = Set(labels(model))
	failing = [line.text for line in train if !can_encode(model, line.text)]
	missing_characters = sort(unique(string(c) for text in failing for c in text if !(string(c) in codes)))
	removed_characters = String[]
	resize === :fail && !isempty(failing) && throw(ArgumentError("The training texts have characters the model has no " *
		"label for: " * join(missing_characters, " ") * ". Use resize = :union or :new to add them."))
	tuned = deepcopy(model)
	if resize === :new
		# Kraken's merge of the model's codec with that of the training texts: the model's labels of their characters
		# (and the blank) kept in order, then the characters it has none for, in their order of first appearance
		alphabet = unique(string(c) for line in train for c in line.text)
		characters = Set(alphabet)
		keep = [label for (label, code) in enumerate(labels(model)) if isempty(code) || code in characters]
		removed_characters = [code for code in labels(model) if !isempty(code) && !(code in characters)]
		missing_characters = [c for c in alphabet if !(c in codes)]
		tuned = keep_labels(tuned, keep)
	elseif !isempty(failing)
		missing_characters = sort([c for c in Set(string(c) for line in train for c in line.text) if !(c in codes)])
	end
	tuned = add_labels(tuned, missing_characters, rng)
	targets = [encode(tuned, line.text) for line in train]
	layers = Tuple(network_layers(tuned))
	parameters = weights(layers)
	state = Optimiser(optimiser, parameters)
	# the weights of the output layer, the last, which alone are trained while the backbone is frozen
	output = length(weights(Base.front(layers))) + 1:length(parameters)
	# Kraken's count of steps (Lightning's global step), the learning rate (and the momentum of a 1cycle) of the next
	# step, the steps of the schedule, and the best accuracy and the epochs without it of a reduce-on-plateau
	steps, rate, momentum, scheduler_steps, plateau_best, plateau_bad = 0, base, nothing, 0, -Inf, 0
	cycle = schedule === :one_cycle ? epochs * length(train) : 0
	schedule === :one_cycle && ((rate, momentum) = one_cycle(base, cycle, 0))
	history = NamedTuple{(:epoch, :loss, :accuracy, :word_accuracy, :seconds, :learning_rate),
		Tuple{Int, Float64, Float64, Float64, Float64, Union{Nothing, Float64}}}[]
	best, best_layers, best_score = 0, deepcopy(network_layers(tuned)), -Inf
	# Lightning's early stopping on the accuracy: once it calls for a stop, training stops when `min_epochs` are done
	score_to_beat, waiting, stopping = -Inf, 0, false
	verbose && println("Training on ", length(train), " lines, validating on ", length(valid), " lines",
		isempty(missing_characters) ? "" : ", with $(length(missing_characters)) new characters",
		isempty(removed_characters) ? "" : ", without $(length(removed_characters)) of the model's", ".")
	epoch = 0
	while epochs === nothing || epoch < epochs
		epoch += 1
		started = time()
		total = 0.0
		used = rate
		for batch in Iterators.partition(Random.randperm(rng, length(train)), batch_size)
			lines = [network_input(tuned, train[i].image) for i in batch]
			augment && (lines = [Augmentation.augment(rng, x) for x in lines])
			seeds = [rand(rng, UInt64) for _ in batch]
			frozen = steps < freeze_backbone
			loss, gradient = batch_gradient(layers, padded_lines(lines), [size(x, 2) for x in lines], targets[batch], seeds;
				backend, first_trained = frozen ? length(layers) : 1)
			total += loss
			gradients = [g for (g, _) in weights(gradient)]
			active = frozen ? output : eachindex(parameters)
			scheduled && (rate = Float64(schedule(steps + 1)))
			used = rate
			clip!(gradients[active], parameters[active], 1.0)
			step!(state, parameters, gradients; rule = step_rule(optimiser, base, rate, momentum), active)
			# Kraken's warmup sets the learning rate of the next step after each step
			warmup > 0 && steps < warmup && (rate = min(1.0, (steps + 1) / warmup) * base)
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
		push!(history, (epoch = epoch, loss = total / length(train), accuracy = score, word_accuracy = words,
			seconds = time() - started, learning_rate = used))
		verbose && println("Epoch ", epoch, ": mean loss ", round(total / length(train); digits = 4), ", accuracy ",
			round(score; digits = 4), ", ", round(time() - started; digits = 1), " s")
		verbose && flush(stdout)
		if score > best_score
			best, best_layers, best_score = epoch, deepcopy(network_layers(tuned)), score
		end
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
	result = record_training(with_layers(tuned, best_layers, labels(tuned)), history[1:best], train)
	result isa LineRecogniser && (result.metadata["seshat"] = fine_tune_origin(model, pages, label, languages))
	result, (epochs = history, best = best, training_lines = length(train), validation_lines = length(valid),
		skipped_lines = skipped, added_characters = missing_characters, removed_characters = removed_characters)
end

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
	out["one_channel_mode"] = all(line -> length(unique(line.image)) == 2, lines) ? "1" : "L"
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
function fine_tune_origin(model::LineRecogniser, pages::AbstractVector{<:AbstractString}, label::AbstractString, languages::AbstractString)
	base = model_origin(model.metadata, isempty(model.file) ? "" : bytes2hex(SHA.sha256(model.file)))
	base_label = isempty(base.label) ? "unknown" : base.label
	Dict{String, Any}("label" => string(base_label, ":", label), "base_model" => base_label,
		"training_data" => join(unique(dirname.(abspath.(pages))), "; "), "languages" => languages, "references" => base.references)
end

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
