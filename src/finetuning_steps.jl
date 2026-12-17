# The steps of Pollis's Fine-Tune a Recognition Model and Fine-Tune a Line Detection Model panels, as functions: the
# pages, with their layout; the base model; the kinds of lines and regions; a training in a Julia process of its own,
# followed and stopped from the REPL; the test of a fine-tuned recognition model on held-out lines; and the model of
# the best epoch saved.

"""The folder `run` beside the pages of `path`, a folder of pages or one page file, made when it is not there."""
run_folder(path::AbstractString, run::AbstractString) = mkpath(joinpath(isdir(path) ? path : dirname(path), run))

"""
	line_pages(path; run = "fine-tuning") -> (files, folder)

The pages of `path`, a folder of ALTO or PAGE files or one of them, for fine-tuning a recognition model: `files`, the
page files, whose transcribed lines train it, and `folder`, the folder `run` beside the pages, made when it is not there, where the fine-tuning keeps
its files. Prints the pages.

```julia
page_xml, run_folder = line_pages("leipzig_ms758/ground_truth")
```
"""
function line_pages(path::AbstractString; run::AbstractString = "fine-tuning")
	path = expanduser(path)
	files = page_files(path; extensions = (".xml",))
	println(length(files), length(files) == 1 ? " transcribed page: " : " transcribed pages: ", join(page_stem.(files), ", "))
	(files = files, folder = run_folder(path, run))
end

"""
	load_base_recogniser(file; name = basename(file)) -> model

The recognition model of `file`, a .safetensors or .mlmodel file or the folder of a PaddlePaddle or PyLaia model, to fine-tune:
an error when the file holds a model that finds lines or regions; else the model, read by [`load_model`](@ref). Prints
its architecture, calling it `name`.

```julia
base_model = load_base_recogniser(model_path(:catmus_medieval); name = "CATMuS Medieval 1.6.2")
```
"""
function load_base_recogniser(file::AbstractString; name::AbstractString = basename(file))
	file = expanduser(file)
	specification = model_specification(file)
	specification.task == "recognition" ||
		throw(ArgumentError("$(name) finds lines or regions, and does not read them: choose a recognition model."))
	println(name, ": a recognition model (", specification.architecture, "), in ", basename(file))
	load_model(file)
end


"""
	layout_pages(path; run = "layout-fine-tuning") -> (files, layouts, folder)

The pages of `path`, a folder of ALTO or PAGE files or one of them, for fine-tuning a line detection model: `files`, the page
files; `layouts`, the lines and regions of each, with their kinds ([`read_layout`](@ref)); and `folder`, the folder
`run` beside the pages, made when it is not there, where the fine-tuning keeps its files. Prints the pages and how many
lines and regions they have.

```julia
page_xml, page_layouts, run_folder = layout_pages("leipzig_ms758/ground_truth")
```
"""
function layout_pages(path::AbstractString; run::AbstractString = "layout-fine-tuning")
	path = expanduser(path)
	files = page_files(path; extensions = (".xml",))
	folder = run_folder(path, run)
	layouts = read_layout.(files)
	println(length(files), length(files) == 1 ? " page: " : " pages: ", join(page_stem.(files), ", "))
	println(sum(layout -> length(layout.lines), layouts; init = 0), " lines and ",
		sum(layout -> length(layout.regions), layouts; init = 0), " regions")
	(files = files, layouts = layouts, folder = folder)
end

"""
	load_base_segmenter(file; name = basename(file)) -> (model, label)

The line detection model of `file`, a .safetensors or .mlmodel file, to fine-tune: an error when the file holds a model of
another task, such as a recognition model; else the model, read by [`load_segmenter`](@ref), and its label, which the
fine-tuned model's metadata keeps. Prints its kinds of line and region, calling it `name`. A folder of PP-DocLayoutV4
gives it as a [`DocLayoutSegmenter`](@ref), its kinds of region printed.

```julia
base_model, base_label = load_base_segmenter(model_path(:default_segmentation); name = "Default Segmentation Model")
```
"""
function load_base_segmenter(file::AbstractString; name::AbstractString = basename(file))
	file = expanduser(file)
	task = model_specification(file).task
	task == "segmentation" || throw(ArgumentError("$(name) is a $(task) model: choose a segmentation model."))
	model = load_segmenter(file)
	if model isa DocLayoutSegmenter
		println(name, ": ", length(model.labels), " kinds of region, ", join(model.labels, ", "))
		return (model = model, label = model_record(model; source = model.path)["label"])
	end
	label = model_record(model; source = file)["label"]
	println(name, ": kinds of line ", join(sort(collect(keys(model.class_mapping["baselines"]))), ", "),
		"; kinds of region ", join(sort(collect(keys(model.class_mapping["regions"]))), ", "))
	(model = model, label = label)
end

"""
	show_kinds(layouts; merge = nothing)

Prints the kinds of line and region of `layouts` ([`read_layout`](@ref)), each with how many the pages have; with
`merge`, a `Dict` of `kind => class` as [`model_merge`](@ref) gives it, also the kinds trained as another of the
model's classes, and those left out (`nothing`).

```julia
show_kinds(page_layouts; merge = model_merge(base_model, page_layouts))
```
"""
function show_kinds(layouts; merge::Union{AbstractDict, Nothing} = nothing)
	for (what, kinds) in (("Kinds of line", String[l.kind for layout in layouts for l in layout.lines]),
			("Kinds of region", String[r.kind for layout in layouts for r in layout.regions]))
		println(what, ": ", isempty(kinds) ? "none" : join(["$(kind) ($(count(==(kind), kinds)))" for kind in unique(kinds)], ", "))
	end
	merge === nothing && return nothing
	renamed = [kind => class for (kind, class) in sort(collect(merge); by = first) if kind != class]
	println(isempty(renamed) ? "Each kind trained as it is." : string("Trained as the model's classes: ",
		join([class === nothing ? "$(kind) left out" : "$(kind) as $(class)" for (kind, class) in renamed], ", ")))
	nothing
end

model_save_path(folder::AbstractString, name::AbstractString, model::BaselineSegmenter) = joinpath(folder, name * ".safetensors")

"""A model kept by a training, a line detection model or a recognition model, read as the task in its file says."""
load_trained(file::AbstractString) = model_specification(file).task == "segmentation" ? load_segmenter(file) : load_model(file)

"""
	best_model_path(run_folder) -> String

The model of the best epoch of a training whose progress `run_folder` keeps ([`training_progress`](@ref)):
`best.safetensors`, or the folder `best` for a PyLaia or TrOCR model, which [`load_model`](@ref) reads, or for
PP-DocLayoutV4, which [`load_segmenter`](@ref) reads; an error when `run_folder` holds neither.

```julia
tuned_model = load_model(best_model_path(run_folder))
```
"""
function best_model_path(run_folder::AbstractString)
	folder = expanduser(run_folder)
	file = joinpath(folder, "best.safetensors")
	isfile(file) && return file
	best = joinpath(folder, "best")
	(is_pylaia_folder(best) || is_doclayout_folder(best) || is_trocr_folder(best) || is_ndlkotenocr_folder(best)) && return best
	throw(ArgumentError("$(run_folder) holds no model of a training's best epoch (best.safetensors, or best for a PyLaia, TrOCR or PP-DocLayoutV4 model): train first."))
end

"""
	save_best_model(run_folder, folder, name) -> String

Saves the model of the best epoch of a training whose progress `run_folder` keeps ([`training_progress`](@ref)),
`best.safetensors` or, for a PyLaia model or PP-DocLayoutV4, the folder `best` ([`best_model_path`](@ref)), into
`folder`, made when it is not there, under `name`, where [`model_save_path`](@ref) puts it: `name.safetensors`, or a
folder `name` for a model fine-tuned from PaddlePaddle's PP-OCRv6_medium_rec or PP-DocLayoutV4, in its format, or for a
PyLaia model, as PyLaia publishes it. A
model of that name already in `folder` is an error. Returns the path it is saved to.

```julia
tuned_file = save_best_model(run_folder, "~/models", "leipzig-layout")
```
"""
function save_best_model(run_folder::AbstractString, folder::AbstractString, name::AbstractString)
	model = load_trained(best_model_path(run_folder))
	folder = mkpath(expanduser(folder))
	file = model_save_path(folder, name, model)
	ispath(file) && throw(ArgumentError("$(relpath(file, folder)) is already in $(folder): give the model another name."))
	save_model(file, model)
	file
end

"""
	TrainingRun

A training [`start_training`](@ref) started in a Julia process of its own: `process`, the process; `folder`, where it
keeps its files; and `log`, the file of what it prints.
"""
struct TrainingRun
	process::Base.Process
	folder::String
	log::String
end

Base.show(io::IO, training::TrainingRun) =
	print(io, "TrainingRun(", repr(training.folder), process_running(training.process) ? ", running)" : ", ended)")

"""The trainings started in this session, by their folders, so that a second start waits and the REPL can stop them."""
const TRAINING_RUNS = Dict{String, TrainingRun}()

"""The files a training keeps in its folder, removed before another starts there."""
const TRAINING_FILES = ("progress.json", "best.safetensors", "best", "best-adapter", "training.log")

# The script of the training's own process: the base model, read as its task says, fine-tuned on the job's training data,
# its progress kept in the folder after each epoch
const TRAINING_SCRIPT = """
using Seshat, Serialization, Random
Base.exit_on_sigint(false)  # stop_training interrupts the training, which keeps the model of its best epoch so far
job = deserialize(joinpath(@__DIR__, "training.jls"))
progress = training_progress(@__DIR__)  # progress.json after each epoch, and best.safetensors (best for a PyLaia or TrOCR model), the best model so far
try
	model = model_specification(job.base).task == "segmentation" ? load_segmenter(job.base) : load_model(job.base)
	fine_tune(model, job.data; validation = job.validation, job.keywords..., rng = Xoshiro(1), on_epoch = progress)
	progress(nothing, nothing; state = "finished")
catch problem
	progress(nothing, nothing; state = problem isa InterruptException ? "stopped" : "failed", message = sprint(showerror, problem))
	problem isa InterruptException || rethrow()
end
"""

"""The keywords of [`fine_tune`](@ref) of a TrOCR model that a training's settings may give."""
const TROCR_KEYWORDS = (:learning_rate, :weight_decay, :clip, :schedule, :warmup, :batch_size, :lines_at_once, :dropout,
	:encoder, :epochs, :lag, :min_epochs, :partition, :normalisation, :normalization, :label, :languages, :base_label,
	:lora, :lora_alpha, :lora_rslora, :lora_targets)

"""The keywords of [`fine_tune`](@ref) that only a TrOCR model is trained with."""
const TROCR_ONLY_KEYWORDS = (:encoder, :dropout)

"""The keywords of [`fine_tune`](@ref) of LoRA, which a Tesseract model is not trained with."""
const LORA_KEYWORDS = (:lora, :lora_alpha, :lora_rslora, :lora_targets)

"""
	training_keywords(base, keywords) -> Dict{Symbol, Any}

The settings `keywords` of a training of the model of `base`, a file or folder, kept to those its [`fine_tune`](@ref)
takes, as the Fine-Tune a Recognition Model panel gives one set of settings to every kind of model: of a TrOCR model,
transformers' Trainer's (the schedule `:linear` or `:constant`) and LoRA's, without the characters' (`resize`) or
Kraken's optimisers, schedules and options; of the others, without the TrOCR model's own (the encoder, its dropout)
and its `:linear` schedule, and of a Tesseract model without LoRA's. Prints those left out, but the characters' of a
TrOCR model, which the panel always gives.
"""
function training_keywords(base::AbstractString, keywords)
	kept = Dict{Symbol, Any}(pairs(keywords))
	left = Symbol[]
	if is_trocr_folder(base) || is_ndlkotenocr_folder(base)
		for key in collect(keys(kept))
			key in TROCR_KEYWORDS && continue
			key === :resize || push!(left, key)
			delete!(kept, key)
		end
		if haskey(kept, :schedule) && !(kept[:schedule] in (:linear, :constant))
			push!(left, :schedule)
			delete!(kept, :schedule)
		end
		isempty(left) || println("Left out, as a TrOCR model is trained without them: ", join(left, ", "),
			". A TrOCR model is trained with AdamW, its schedule linear or constant.")
	else
		for key in TROCR_ONLY_KEYWORDS
			haskey(kept, key) && (push!(left, key); delete!(kept, key))
		end
		get(kept, :schedule, nothing) === :linear && (push!(left, :schedule); delete!(kept, :schedule))
		isempty(left) || println("Left out, as they are for TrOCR models: ", join(left, ", "), ".")
		if endswith(lowercase(base), ".traineddata")
			lora = [key for key in LORA_KEYWORDS if haskey(kept, key)]
			foreach(key -> delete!(kept, key), lora)
			isempty(lora) || println("Left out, as a Tesseract model is trained without LoRA: ", join(lora, ", "), ".")
		end
	end
	kept
end

"""
	start_training(folder, base, data; validation, threads = :auto, keywords...) -> TrainingRun

Starts [`fine_tune`](@ref) of the model of `base` (a model file, or a published model by its name, as
`:catmus_medieval`), on `data`, the training lines of a recognition model ([`draw_lines`](@ref),
[`choose_lines`](@ref)) or the training pages of a line detection model ([`choose_pages`](@ref)), validated on `validation`, in
a Julia process of its own, of the active project, with `threads` threads, so that the REPL stays free. The `keywords`
are `fine_tune`'s (`epochs`, `lag`, `learning_rate`, `resize`, `merge`, `lora`...), kept to those of the kind of model
([`training_keywords`](@ref)). Its progress is kept in `folder` ([`training_progress`](@ref)): `progress.json` after
each epoch and `best.safetensors` (the folder `best` for a PyLaia or TrOCR model, [`best_model_path`](@ref), and
`best-adapter`, the adapters of a model trained with LoRA), the model of the best epoch so
far; what it prints goes to `training.log` there, which [`show_training`](@ref) shows. Those files of an earlier
training in `folder` are removed first; a training still running there is an error. [`stop_training`](@ref) stops it.

```julia
start_training(run_folder, model_path(:catmus_medieval), drawn.training; validation = drawn.validation, epochs = 10)
```
"""
function start_training(folder::AbstractString, base::Union{AbstractString, Symbol}, data::AbstractVector;
		validation::AbstractVector, threads = :auto, keywords...)
	folder = abspath(expanduser(folder))
	training_running(folder) && error("A training is running in $(folder): stop it first with stop_training.")
	mkpath(folder)
	foreach(file -> rm(joinpath(folder, file); force = true, recursive = true), TRAINING_FILES)
	file = abspath(model_file(base))
	Serialization.serialize(joinpath(folder, "training.jls"), (base = file, data = collect(data),
		validation = collect(validation), keywords = training_keywords(file, keywords)))
	script = joinpath(folder, "train.jl")
	write(script, TRAINING_SCRIPT)
	log = joinpath(folder, "training.log")
	project = something(Base.active_project(), "@.")
	process = open(log, "w") do output
		Base.run(pipeline(`$(Base.julia_cmd()) --project=$(project) --threads=$(threads) $(script)`; stdout = output, stderr = output); wait = false)
	end
	training = TrainingRun(process, folder, log)
	TRAINING_RUNS[folder] = training
	println("Training in a Julia process of its own; what it prints goes to ", log)
	training
end

"""Whether a training this session started in `folder` is still running."""
function training_running(folder::AbstractString)
	training = get(TRAINING_RUNS, abspath(expanduser(folder)), nothing)
	training !== nothing && process_running(training.process)
end

"""
	show_training(folder; lines = 20)
	show_training(training::TrainingRun; lines = 20)

Prints the last `lines` lines that the training of `folder` ([`start_training`](@ref)) has printed, and whether it is
still running.
"""
function show_training(folder::AbstractString; lines::Integer = 20)
	log = joinpath(abspath(expanduser(folder)), "training.log")
	isfile(log) || return println("No training has started in ", folder, ".")
	foreach(println, last(readlines(log), lines))
	println(training_running(folder) ? "The training is running." : "The training has ended.")
end

show_training(training::TrainingRun; kwargs...) = show_training(training.folder; kwargs...)

"""
	stop_training(folder; wait = 60) -> Bool
	stop_training(training::TrainingRun; wait = 60) -> Bool

Stops the training of `folder` ([`start_training`](@ref)) at its next step, as Ctrl+C would: the model of its best
epoch so far stays there ([`best_model_path`](@ref)). A process still running after `wait` seconds is killed. Returns whether
a training was running.
"""
function stop_training(folder::AbstractString; wait::Real = 60)
	training = get(TRAINING_RUNS, abspath(expanduser(folder)), nothing)
	if training === nothing || !process_running(training.process)
		println("No training is running.")
		return false
	end
	kill(training.process, Base.SIGINT)
	if timedwait(() -> !process_running(training.process), Float64(wait)) !== :ok
		# it did not stop on the interrupt: terminated, then killed, and waited for, so that it has ended on return
		kill(training.process)
		timedwait(() -> !process_running(training.process), 10.0) === :ok || kill(training.process, Base.SIGKILL)
		Base.wait(training.process)
	end
	best = try best_model_path(training.folder) catch; nothing end
	println(best === nothing ? "Stopped, before the end of its first epoch: no model is kept" : "Stopped; the model of the best epoch so far is $(best)")
	true
end

stop_training(training::TrainingRun; kwargs...) = stop_training(training.folder; kwargs...)

"""
	compare_recognition_models(base, tuned, held_out; names = ("Base model", "Fine-tuned model"), output = ".",
		top = 10) -> (rates, lines)

Two recognition models, `base` and `tuned`, compared on the held-out lines `held_out`, each a pair of its page file and
its number on the page, as [`draw_lines`](@ref) and [`choose_lines`](@ref) give them, as the Fine-Tune a Recognition
Model panel tests a fine-tuned model: each model reads the held-out pages on their lines ([`model_readings`](@ref)),
and the held-out lines are compared with their transcription, each model under its name in `names`; the error rates
of each are printed and written to `test.systems.json` in `output` ([`compare_systems`](@ref)), and so are the `top`
lines read better and worse after the fine-tuning. Gives the rates, as `compare_systems` gives them, and each held-out
line, with its page, its number, its text, what each model read and the character errors of each.

```julia
compare_recognition_models(base_model, load_model(best_model_path("fine-tuning")), drawn_lines.held_out; output = "fine-tuning")
```
"""
function compare_recognition_models(base::AbstractRecogniser, tuned::AbstractRecogniser, held_out::AbstractVector;
		names = ("Base model", "Fine-tuned model"), output::AbstractString = ".", top::Integer = 10)
	isempty(held_out) && throw(ArgumentError("No line is held out to test the models on."))
	files = unique(String(first(line)) for line in held_out)
	# the numbers of the held-out lines of each page, under the page's name
	numbers = Dict(page_stem(read_page(file).image) => sort([Int(n) for (page, n) in held_out if page == file]) for file in files)
	held_out_only(reading) = Dict(page => texts[numbers[page]] for (page, texts) in reading)
	truth = held_out_only(page_readings(files))
	readings = Pair{String, Any}[]
	for (name, model) in zip(names, (base, tuned))
		println(name, ":")
		add_reading!(readings, name, held_out_only(model_readings(model, files)))
	end
	mkpath(output)
	rates = compare_systems(joinpath(output, "test.systems.json"), readings, truth)
	base_read, tuned_read = last(readings[1]), last(readings[2])
	lines = [(page = page, line = numbers[page][k], text = text, base = base_read[page][k], tuned = tuned_read[page][k],
		base_errors = edit_distance(base_read[page][k], text), tuned_errors = edit_distance(tuned_read[page][k], text))
		for page in sort(collect(keys(truth))) for (k, text) in enumerate(truth[page])]
	println()
	show_changed_lines(lines, top; better = true)
	show_changed_lines(lines, top; better = false)
	(rates = rates, lines = lines)
end
