# The fine-tuning of a recognition model that writes the tokens of a tokenizer, as transformers' Trainer fine-tunes one:
# TrOCR's (trocr_training.jl) and PaddleOCR-VL's (paddleocrvl_training.jl). The text of each line in the model's
# tokens, the cross-entropy of each token written, the decoder given those before it (teacher forcing), averaged over the
# tokens of a batch; a step of AdamW after each batch, the learning rate warmed up then falling, linearly or along a
# cosine; every weight trained, or LoRA's adapters alone; the validation lines read as the model reads a line, by their
# character error rate. What differs from one model to another is given by its methods of the functions below, each a
# line or a few:
#
# - `token_training_network(model; encoder, lora)`: the copy of the model's network that is trained, with LoRA or not;
# - `token_labeller(model)`: the tokens of a text, as a function, and the most a line may have;
# - `token_linear_layers(model, network; encoder)`: its linear layers, as `lora` takes them;
# - `token_gradient_place(model, network, adapters; encoder)`: where its gradients go, the arrays trained, their
#   gradients, and arrays of gradients set to zero before each batch but not used;
# - `token_buffers(model, network; encoder, lines_at_once)`: arrays used again from batch to batch;
# - `token_gradient!(model, place, network, images, labels; seed, dropout, scale, encoder, buffers, adapters)`: the
#   loss of some lines of a batch, their gradients added to `place`;
# - `token_after_step!(model, network; encoder)`: what a step of every weight changes beside them;
# - `token_model(model, network, metadata)`: the model of the network, with `metadata`;
# - `token_read(model, lines)`: the texts the model reads from the validation lines;
# - `token_weights_file(model)`: the file of its weights, whose checksum finds its label.

"""
The texts `model` reads from the lines `lines` ([`TrainingLine`](@ref)s), each as `recognise` reads a line: its
network's output decoded. A model that reads lines together, faster, has a method of its own.
"""
token_read(model::AbstractRecogniser, lines::AbstractVector{TrainingLine}) =
	[join(c.text for c in decode(model, network_output(model, network_input(model, line_pixels(line))))) for line in lines]

# By default, a step of every weight changes nothing beside them
token_after_step!(model::AbstractRecogniser, network; encoder::Bool = true) = network

# By default, nothing kept from batch to batch
token_buffers(model::AbstractRecogniser, network; encoder::Bool = true, lines_at_once::Int = 1) = nothing

"""
The learning rate of the step `step` (from 0) of `total`: rising from 0 to `base` over the first `warmup` steps, then
`:linear`, falling to 0 at the last, as transformers' `get_linear_schedule_with_warmup`, the Trainer's by default;
`:cosine`, falling along a cosine to `minimum` at the last, as PaddleFormers' cosine schedule with a minimum; or
`:constant`, `base`.
"""
function token_rate(schedule::Symbol, base::Float64, warmup::Int, total::Int, step::Int; minimum::Float64 = 0.0)
	step < warmup && return base * step / max(1, warmup)
	schedule === :constant && return base
	progress = clamp((step - warmup) / max(1, total - warmup), 0.0, 1.0)
	schedule === :linear && return base * (1 - progress)
	minimum + (base - minimum) * 0.5 * (1 + cos(π * progress))
end

"""
	token_fine_tune(model, pages; validation = String[], learning_rate, schedule = :linear, minimum_rate = 0, kwargs...)
		-> (model, report)

`model`, a recognition model that writes tokens, trained further on the lines of `pages` (paths of ALTO or PAGE files,
the (page, line) pairs of [`draw_lines`](@ref), or [`TrainingLine`](@ref)s), as transformers' Trainer fine-tunes one,
each model with its own methods (see the top of `token_training.jl`); its `fine_tune` gives its defaults. Each epoch,
the lines in an order drawn anew, in batches of `batch_size`, read `lines_at_once` at a time; the loss of a batch the
mean of the cross-entropy of its tokens; its gradient clipped to a norm of `clip`, then a step of AdamW, betas 0.9 and
0.999, at the learning rate of the step ([`token_rate`](@ref): `schedule` `:linear`, `:cosine`, down to
`minimum_rate`, or `:constant`, after `warmup` steps). The lines of `validation`, or a random share of those of `pages`
(1 less `partition`), measure the model after each epoch by their character and word error rates; training stops
after `epochs`, or once the character error rate has not fallen for `lag` epochs, after `min_epochs`. With `lora`, a
rank, low-rank adapters of the layers `lora_targets` chooses are trained in place of the weights, of the encoder's too
with `encoder`. The model given is not changed: the model returned is that of the epoch of the lowest character error
rate, with where it comes from in its metadata (`seshat`): its label, that of `base_label` (by default that of the
published model it is, else `unknown`) followed by `:` and `label`, the folders of the training pages and `languages`.
`device` is the device the model is trained on, as [`fine_tune`](@ref) takes it.
"""
function token_fine_tune(model::AbstractRecogniser, pages::AbstractVector; validation::AbstractVector = String[],
		learning_rate::Real, weight_decay::Real = 0.0, clip::Union{Nothing, Real} = 1.0, schedule::Symbol = :linear,
		minimum_rate::Real = 0.0, warmup::Int = 0, batch_size::Int = 8, lines_at_once::Int = 2, dropout::Real = 0.0,
		encoder::Bool = true, epochs::Int = 10, lag::Union{Nothing, Int} = 3, min_epochs::Int = 0, partition::Real = 0.9,
		normalisation = nothing, normalization = normalisation, label::AbstractString = "fine-tuned", languages::AbstractString = "",
		base_label::AbstractString = "", lora::Union{Nothing, Int} = nothing, lora_alpha::Real = 8, lora_rslora::Bool = false,
		lora_targets = :all_linear, rng = Random.default_rng(), verbose::Bool = true, on_epoch = nothing, device = :auto)
	check_device(model, device, :training)
	epochs >= 1 && (lag === nothing || lag >= 1) && batch_size >= 1 && lines_at_once >= 1 && warmup >= 0 ||
		throw(ArgumentError("epochs, lag, batch_size and lines_at_once are 1 or more, and warmup 0 or more."))
	schedule in (:linear, :cosine, :constant) || throw(ArgumentError("schedule is :linear, :cosine or :constant, not $(repr(schedule))."))
	clip === nothing || clip > 0 || throw(ArgumentError("clip is a norm greater than 0, or nothing, not $(repr(clip))."))
	labeller, most = token_labeller(model)
	form = normalization === nothing ? nothing : Symbol(normalization)
	train, skipped = training_set(model, pages, form; reorder = false)
	valid, skipped_validation = training_set(model, validation, form; reorder = false)
	if isempty(valid)
		order = Random.randperm(rng, length(train))
		kept = trunc(Int, length(train) * partition)
		train, valid = train[order[1:kept]], train[order[kept + 1:end]]
	end
	# the lines whose tokens the decoder has positions for
	train_labels = [labeller(line.text) for line in train]
	fits = length.(train_labels) .<= most
	too_long = count(!, fits)
	train, train_labels = train[fits], train_labels[fits]
	isempty(train) && throw(ArgumentError("No lines to train on."))
	isempty(valid) && throw(ArgumentError("No lines to validate on."))
	weights_file = token_weights_file(model)
	base = model_origin(model.metadata, isfile(weights_file) ? bytes2hex(open(SHA.sha256, weights_file)) : "")
	isempty(base_label) && (base_label = isempty(base.label) ? "unknown" : base.label)
	origin = Dict{String, Any}("label" => string(base_label, ":", label), "base_model" => base_label,
		"training_data" => join(unique(dirname.(abspath.(source_pages(pages)))), "; "), "languages" => languages,
		"references" => base.references)
	tuned_model(n) = token_model(model, n, merge(model.metadata, Dict{String, Any}("seshat" => origin)))
	tuned = token_training_network(model; encoder, lora = lora !== nothing)
	# with LoRA, the adapters of the layers chosen are trained, and nothing else, beside the model's own weights
	adapters = lora === nothing ? nothing : Seshat.lora(token_linear_layers(model, tuned; encoder),
		[l[2] for l in token_linear_layers(model, model.network; encoder)]; rank = lora, alpha = lora_alpha, rslora = lora_rslora,
		targets = lora_targets, rng)
	place, parameters, gradients, unused = token_gradient_place(model, tuned, adapters; encoder)
	adapters === nothing || (origin["lora"] = Dict{String, Any}("rank" => lora, "alpha" => lora_alpha, "rslora" => lora_rslora,
		"layers" => length(adapters.adapters)))
	buffers = token_buffers(model, tuned; encoder, lines_at_once)
	rule = Optimisers.AdamW(Float64(learning_rate), (0.9, 0.999), Float64(weight_decay); couple = true)
	weighted = [(w, 1) for w in parameters]
	state = Optimiser(rule, weighted)
	total_steps = epochs * cld(length(train), batch_size)
	rate(step) = token_rate(schedule, Float64(learning_rate), warmup, total_steps, step; minimum = Float64(minimum_rate))
	plural(n, word) = string(n, " ", word, n == 1 ? "" : "s")
	verbose && println("Training on ", plural(length(train), "line"), ", validating on ", plural(length(valid), "line"),
		too_long > 0 ? ", $(plural(too_long, "line")) left out as longer than the decoder's $(most) positions" : "",
		adapters === nothing ? "" : ", with LoRA of rank $(lora) on $(plural(length(adapters.adapters), "layer")) ($(lora_size(adapters)) weights)", ".")
	history = NamedTuple{(:epoch, :loss, :cer, :wer, :seconds, :learning_rate), Tuple{Int, Float64, Float64, Float64, Float64, Float64}}[]
	best, best_network, best_cer = 0, model.network, Inf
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
				total += token_gradient!(model, place, tuned, [line_pixels(train[i]) for i in group], train_labels[group]; seed = rand(rng, UInt64),
					dropout, scale = 1.0f0 / count_tokens, encoder, buffers, adapters)
			end
			tokens += count_tokens
			clip === nothing || clip!(gradients, weighted, Float64(clip))
			r = rate(steps)
			step!(state, weighted, gradients; rule = Optimisers.adjust(rule, r))
			# the adapters merged into the weights the network reads, or what the weights change beside them
			adapters === nothing ? token_after_step!(model, tuned; encoder) : lora_merge!(adapters)
			steps += 1
		end
		texts = token_read(tuned_model(tuned), valid)
		cer = sum(edit_distance(text, line.text) for (text, line) in zip(texts, valid)) / max(1, sum(length(line.text) for line in valid))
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
