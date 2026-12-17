# The workflow of automatic transcription, from a REPL, as Pollis's Transcribe a Document panel runs it: a document (its pages,
# its transcription benchmark, the characters it holds), the regions of its pages and their reading order (optional),
# its lines found, its lines read, and the text read compared with the benchmark. Each step prints what it finds, writes the files the panel writes, and ends
# with its time, the memory it allocated, the matrix library and the number of Julia's threads.

"""
	Document

A document to transcribe, as [`document`](@ref) describes it: `source`, its page image or folder of pages; `folder`, where
its files are written; `images`, its pages, in the order of their names, and `page_images`, the images the models read
(the pages turned over, for mirror writing); `text_direction` and `base_direction`, the direction of its lines and of the
characters within them; `benchmark`, the path of its transcription benchmark, and `truth`, the lines of each of its pages
under the page's name, or `nothing`; `characters`, the text whose characters it is expected to hold, or `nothing`.
"""
struct Document
	source::String
	folder::String
	images::Vector{String}
	page_images::Vector{String}
	text_direction::String
	base_direction::Union{Symbol, Nothing}
	benchmark::Union{String, Nothing}
	truth::Union{Dict{String, Vector{String}}, Nothing}
	characters::Union{String, Nothing}
end

function Base.show(io::IO, doc::Document)
	print(io, "Document: ", length(doc.images), length(doc.images) == 1 ? " page" : " pages", " in ", doc.folder, ", lines ",
		doc.text_direction, doc.truth === nothing ? ", no benchmark" : ", a benchmark of $(length(doc.truth)) pages")
end

# The directions of writing, as Step 1 of the Transcribe a Document panel names them: the direction of the lines and the order
# of the lines on the page (Kraken's text direction), and the direction of the characters within a line
const DIRECTIONS = Dict(
	:auto => ("horizontal-lr", nothing),
	:ltr => ("horizontal-lr", :L),
	:rtl => ("horizontal-rl", :R),
	:ttb => ("vertical-rl", nothing),
	:ttbl => ("vertical-lr", nothing),
	:mirror => ("horizontal-lr", :L),
)

"""The matrix library Julia's BLAS calls go to, by its name: Accelerate, oneMKL or OpenBLAS."""
function matrix_library()
	libraries = LinearAlgebra.BLAS.get_config().loaded_libs
	isempty(libraries) && return "none"
	name = lowercase(basename(last(libraries).libname))
	occursin("accelerate", name) ? "Accelerate" : occursin("mkl", name) ? "oneMKL" : occursin("openblas", name) ? "OpenBLAS" : name
end

"""`n` with its thousands set apart by commas, as 17,621,349."""
grouped(n::Integer) = reverse(join(Iterators.partition(reverse(string(n)), 3), ","))

"""
Runs the step `f`, under the heading `title`, and ends with its time, the memory it allocated and the number of its
allocations, the matrix library and the number of Julia's threads. Returns what `f` returns.
"""
function run_step(f, title::AbstractString)
	println("== ", title)
	s = @timed f()
	println("== ", title, ": ", duration_text(s.time), ", ", grouped(round(Int, s.bytes / 2^20)), " MiB in ",
		grouped(Base.gc_alloc_count(s.gcstats)), " allocations; ", matrix_library(), ", ", Threads.nthreads(),
		Threads.nthreads() == 1 ? " thread" : " threads")
	s.value
end

"""
	document(source; benchmark = nothing, direction = :auto, characters = nothing, description = Dict()) -> Document
	document(name::Symbol; folder = string(name), direction = :auto) -> Document

Step 1: the document whose pages are `source`, a page image or a folder of them (.jpg, .jpeg, .png), its files written
in the folder of its pages. With `benchmark`, a transcription benchmark of its pages (an ALTO, PAGE XML or text file
for each page, or a folder of them), Step 5 can measure the text read against it. `direction` is how the writing runs:
`:auto` (each line in the direction of its first strong character), `:ltr`, `:rtl`, `:ttb` (columns from top to bottom,
the first on the right), `:ttbl` (the first on the left) or `:mirror` (mirror writing: each page turned over, then read
from left to right). The characters the document is expected to hold, those of `characters` or else of the benchmark,
are counted and shown, and written to `alphabet.json`; `description` (source, licence, language...) is written with
the pages and the direction to `document.toml`.

With a `name`, an example document is downloaded into `folder` the first time, with its authoritative transcription as its benchmark:
`:leipzig_ms758`, folios 228r to 231r of Leipzig, Universitätsbibliothek, Ms 758.

```julia
doc = document(:leipzig_ms758)
doc = document("~/pages"; benchmark = "~/pages/truth", direction = :ltr)
```
"""
function document(source::AbstractString; benchmark::Union{AbstractString, Nothing} = nothing, direction::Symbol = :auto,
		characters::Union{AbstractString, Nothing} = nothing, description::AbstractDict = Dict{String, Any}())
	haskey(DIRECTIONS, direction) ||
		throw(ArgumentError("The direction is :auto, :ltr, :rtl, :ttb, :ttbl or :mirror, not $(repr(direction))."))
	source = expanduser(source)
	run_step("Step 1: Document") do
		images = page_files(source)
		isempty(images) && throw(ArgumentError("There is no page image (.jpg, .jpeg, .png) in $(source)."))
		folder = pages_folder(source)
		println(length(images), length(images) == 1 ? " page: " : " pages: ", join(basename.(images), ", "))
		text_direction, base_direction = DIRECTIONS[direction]
		page_images = direction === :mirror ? mirror_pages(images, joinpath(folder, "mirrored")) : images
		println("Lines: ", text_direction, "; characters: ",
			something(base_direction, "the direction of each line's first strong character"))
		info = Dict{String, Any}(string(key) => value for (key, value) in description)
		info["direction"] = text_direction
		info["pages"] = basename.(images)
		truth = nothing
		if benchmark !== nothing
			benchmark = expanduser(benchmark)
			truth = transcribed_pages(benchmark)
			format = transcription_format(benchmark)
			info["benchmark"] = Dict{String, Any}("files" => benchmark, "format" => format)
			println(length(truth), " pages in the benchmark, in ", format)
		end
		write_description(joinpath(folder, "document.toml"), info)
		text = characters !== nothing ? String(characters) : benchmark !== nothing ? transcription_text(benchmark) : nothing
		if text !== nothing
			decomposed = count_characters(text, :NFD)
			composed = count_characters(text, :NFC)
			show_alphabet(decomposed; form = :NFD)
			write_alphabet(joinpath(folder, "alphabet.json"), :NFD => decomposed, :NFC => composed)
		end
		Document(source, folder, images, page_images, text_direction, base_direction, benchmark, truth, text)
	end
end

function document(name::Symbol; folder::AbstractString = string(name), direction::Symbol = :auto)
	example_document(name, folder)
	document(folder; benchmark = joinpath(folder, "ground_truth"), direction)
end

"""The file of the model `model`: a published model by its name (`:default_segmentation`, `:catmus_medieval`...), or a file."""
model_file(model::Symbol) = model_path(model)
model_file(model::AbstractString) = expanduser(model)

"""Seshat's repository, where its models in Julia are described."""
const SESHAT_REPOSITORY = "https://github.com/Trumpingtons/Seshat.jl"

# The work each published model Seshat runs in Julia is based on
const MODEL_SOURCES = Dict(:default_segmentation => "Kiessling (2020)", :catmus_medieval => "Clérice et al. (2024), CATMuS Medieval 1.6.2",
	:ppocr_medium => "Kiessling (2026), PP-OCRv6 [Medium]", :catmus_print_large => "Gabay, Clérice and Reul (2023), CATMuS-Print [Large]",
	:pp_doclayoutv4 => "Cui et al. (2026), PP-DocLayoutV4")

# The implementation whose network weights a published model's are, when it is not its authors' reference implementation
# in PyTorch
const MODEL_REFERENCES = Dict(:pp_doclayoutv4 => "those of PaddlePaddle's, as its port to Transformers publishes them")

"""
Prints what the `task` model `model` is: a published model, the work it is based on, its network weights those of its
authors' reference implementation in PyTorch; or the file of another model, run in Julia.
"""
function show_model_source(model::Union{Symbol, AbstractString}, task::AbstractString)
	name = model isa Symbol ? get(MODEL_ALIASES, model, model) : nothing
	if name !== nothing && haskey(MODEL_SOURCES, name)
		println(uppercasefirst(task), " model: a model in Julia based on ", MODEL_SOURCES[name], ", with network weights identical to")
		println("  ", get(MODEL_REFERENCES, name, "those of the authors' reference implementation in PyTorch"), "; see ", SESHAT_REPOSITORY)
	else
		println(uppercasefirst(task), " model: ", basename(model_file(model)), ", run in Julia by Seshat.jl; see ", SESHAT_REPOSITORY)
	end
end

"""
	analyse(doc::Document; model = :pp_doclayoutv4, settings = :paddlex, split_formulas = false, format = :alto)
		-> (regions, files)

Step 2, the Layout Phase: the regions of each page of `doc` and their reading order, found by the layout analysis model
`model`, PaddlePaddle's PP-DocLayoutV4 (`:pp_doclayoutv4`) or a folder of it: the model is read with PaddleX's settings
(`settings = :paddlex`) or PaddleOCR-VL-1.8's (`:paddleocr_vl`, [`PADDLEOCR_VL_LAYOUT`](@ref)), its tensors checked
against its network, the regions found on each page, with each displayed formula of several rows split into a region
for each row when `split_formulas` is true, and written by [`write_regions`](@ref) in `format`, ALTO (`:alto`) or PAGE
XML (`:page`), in the hidden folder `.regions` beside the pages. Returns the regions of each page, which
[`segment`](@ref) takes as `segment(doc, layout)`, and the files written.
"""
function analyse(doc::Document; model::Union{Symbol, AbstractString} = :pp_doclayoutv4, settings::Symbol = :paddlex,
		split_formulas::Bool = false, format::Symbol = :alto)
	settings in (:paddlex, :paddleocr_vl) ||
		throw(ArgumentError("The settings of PP-DocLayoutV4 are :paddlex and :paddleocr_vl, not $(repr(settings))."))
	format in (:alto, :page) || throw(ArgumentError("The format of the regions files is :alto or :page, not $(repr(format))."))
	run_step("Step 2: Layout Phase") do
		file = model_file(model)
		show_model_source(model, "layout analysis")
		analyser = settings === :paddleocr_vl ? load_doclayout(file; PADDLEOCR_VL_LAYOUT...) : load_doclayout(file)
		show_checks(check_model(analyser; source = file))
		regions = split_formulas ? analyse_pages(analyser, doc.images, doc.page_images; layout_split_formula = true) :
			analyse_pages(analyser, doc.images, doc.page_images)
		(regions = regions, files = write_regions(doc.images, regions, doc.page_images; format))
	end
end

"""
	segment(doc::Document; model = :default_segmentation, formats = (:alto,), device = :auto) -> (pages, files, segmentations)
	segment(doc::Document, layout; by_region = false, model = :default_segmentation, formats = (:alto,), device = :auto)

Step 3: the lines of each page of `doc` found by the segmentation model `model`, a published model by its name or a
model file (.mlmodel or .safetensors): the model is read, its weights checked against its layers, the lines found on
each page and written beside it in each of `formats`, ALTO (`:alto`) and PAGE XML (`:page`), none when `formats` is
empty. With `layout`, the regions [`analyse`](@ref) found, each line is given to the region that holds the largest share
of its baseline and the lines are put in the reading order of the regions ([`order_lines`](@ref)), or, with
`by_region = true`, the lines are found region by region ([`segment_regions`](@ref)), at the cost of a run of the model
for each region; the lines files then hold the regions with their kinds. Returns the pages with their lines, as they
are in memory, which [`recognise`](@ref) reads; the lines files of each page, in ALTO when it is among `formats`, else
in PAGE XML, or `nothing` when none is written; and the lines and regions of each page. `device` is the device the
model is held and run on, as [`load_segmenter`](@ref) takes it.
"""
segment(doc::Document, layout::NamedTuple; by_region::Bool = false, model::Union{Symbol, AbstractString} = :default_segmentation,
	formats = (:alto,), device = :auto) = segment(doc; model, formats, regions = layout.regions, by_region, device)

function segment(doc::Document; model::Union{Symbol, AbstractString} = :default_segmentation, formats = (:alto,),
		regions = nothing, by_region::Bool = false, device = :auto)
	formats = Symbol.(collect(formats))
	unknown = setdiff(formats, (:alto, :page))
	isempty(unknown) || throw(ArgumentError("The formats of the lines files are :alto and :page, not $(join(repr.(unknown), ", "))."))
	by_region && regions === nothing &&
		throw(ArgumentError("by_region = true finds the lines region by region, which needs the regions analyse(doc) finds: segment(doc, analyse(doc); by_region = true)."))
	run_step("Step 3: Segmentation") do
		file = model_file(model)
		specification = model_specification(file)
		show_model_source(model, specification.task)
		segmenter = load_segmenter(file; device)
		show_checks(check_model(segmenter, specification.vgsl; source = file, architecture = file))
		segmentations = segment_pages(segmenter, doc.images, doc.page_images; text_direction = doc.text_direction, regions,
			by_region)
		# a lines file in each format, PAGE XML first, so that the ALTO files, when there are, are those given
		files = nothing
		for format in sort(unique(formats); rev = true)
			files = write_lines(doc.images, segmentations; format)
		end
		(pages = found_pages(doc.images, segmentations), files = files, segmentations = segmentations)
	end
end

"""
The pages of the lines found on `images` (`segmentations`, from [`segment_pages`](@ref)), as they are in memory: each
with the path of the image its lines were found on and its lines, as the lines files written from them give them.
"""
found_pages(images, segmentations) =
	[Page(abspath(joinpath(dirname(image), s.image)), s.width, s.height, s.lines) for (image, s) in zip(images, segmentations)]

"""
	recognise(doc::Document, lines; model = :catmus_medieval, device = :auto) -> (pages, predictions, lines, model, segmentations)
	recognise(doc::Document; model = :catmus_medieval, device = :auto)

Step 4: the text of the lines of `doc` read by the recognition model `model`, a published model by its name or a model
file: the lines found by [`segment`](@ref) (`lines`), taken from memory, whether or not their files were written, or,
without `lines`, those of the document's benchmark, read from its files (recognition alone). The model is read and its weights checked against its layers, and its characters against those
the document holds; the lines are read, and the text written by [`write_transcription`](@ref) in the folder
`transcription` beside the pages: each page in ALTO and PAGE XML, and the whole document in hOCR, plain text and LaTeX,
named after its folder or file. Returns the pages, the
text read on each line, which lines they are (`:found` or `:benchmark`), the model and the segmentations. `device` is
the device the model is held and read on, as [`load_model`](@ref) takes it.
"""
function recognise(doc::Document, lines::NamedTuple; model::Union{Symbol, AbstractString} = :catmus_medieval, device = :auto)
	run_step("Step 4: Recognition") do
		read_document(doc, lines.files, model, :found, lines.segmentations, lines.pages; device)
	end
end

function recognise(doc::Document; model::Union{Symbol, AbstractString} = :catmus_medieval, device = :auto)
	doc.benchmark === nothing &&
		throw(ArgumentError("The document has no benchmark, whose lines recognise(doc) reads: find its lines first, recognise(doc, segment(doc))."))
	run_step("Step 4: Recognition, on the benchmark's lines") do
		read_document(doc, layout_files(doc.benchmark), model, :benchmark, nothing; device)
	end
end

"""
The checks of the recognition model `model`, read from `file`, against its file and the characters `text` of the
document: the weights of a VGSL network against the layers of its specification, those of PP-OCRv6, PP-OCRv5, PARSeq,
TrOCR, PaddleOCR-VL and Tesseract against their tensors.
"""
recognition_checks(model::LineRecogniser, file, text) =
	check_model(model, model_specification(file).vgsl; text, source = file, architecture = file)
recognition_checks(model::Union{PPOCRRecogniser, PPOCRV5Recogniser, PARSeqRecogniser, TrOCRRecogniser, PaddleOCRVLRecogniser, TesseractRecogniser}, file, text) =
	check_model(model; text, source = file)

"""
The lines of `doc` read by `model` and written, as [`recognise`](@ref) gives them: `pages`, those Step 3 found, as they
are in memory, or, when there are none, those the lines files `files` hold. `files`, when given, lend their layout to the
transcription's ALTO or PAGE files.
"""
function read_document(doc::Document, files, model, lines::Symbol, segmentations, pages = nothing; device = :auto)
	file = model_file(model)
	show_model_source(model, "recognition")
	recogniser = load_model(file; device)
	show_checks(recognition_checks(recogniser, file, doc.characters))
	# the lines Step 3 found, as they are in memory; or those of the files, the benchmark's
	pages === nothing && (pages = read_pages(files))
	predictions = recognise_pages(recogniser, pages; base_direction = doc.base_direction)
	write_transcription(joinpath(doc.folder, "transcription"), basename(document_path(doc.source)), pages, predictions;
		files, tex = (; right_to_left = doc.base_direction === :R))
	(pages = pages, predictions = predictions, lines = lines, model = recogniser, segmentations = segmentations)
end

"""
	evaluate(doc::Document, texts; alone = texts.lines === :found, threshold = 0.5, top = 20)
		-> (rates, compared, left_out, line_scores, confusions)

Step 5: the text read by [`recognise`](@ref) (`texts`) against the benchmark of `doc`: the pages compared, matched by
the names of their images (a page whose benchmark leaves lines empty is left out), the character and word error rates
of each page and of all, written to `transcription.comparison.json`; with `alone`, the rates of the model reading the
benchmark's own lines too, recognition without segmentation; for lines found by [`segment`](@ref), how many of the
benchmark's lines were found, at an intersection over union of `threshold`; and the `top` most frequent confusions.
"""
function evaluate(doc::Document, texts::NamedTuple; alone::Bool = texts.lines === :found, threshold::Real = 0.5, top::Integer = 20)
	doc.truth === nothing && throw(ArgumentError("The document has no benchmark to compare with: give one to document(...; benchmark)."))
	run_step("Step 5: Comparison with the benchmark") do
		compared, left_out = compare_pages(texts.pages, texts.predictions, doc.truth)
		show_left_out(left_out)
		write_comparison(joinpath(doc.folder, "transcription.comparison.json"), compared; left_out)
		show_error_rates(compared)
		compared_read, compared_truth = compared_readings(compared)
		name = texts.lines === :found ? "Segmentation and recognition" : "Recognition (on the benchmark's lines)"
		readings = Pair{String, Dict{String, Vector{String}}}[name => compared_read]
		if alone
			truth_pages = ground_truth_pages(layout_files(doc.benchmark); stems = keys(compared_truth))
			push!(readings, "Recognition alone (on the benchmark's lines)" =>
				model_readings(texts.model, truth_pages; base_direction = doc.base_direction))
		end
		rates = system_rates(readings, compared_truth)
		show_rates(rates)
		scores = nothing
		if texts.segmentations !== nothing
			scores = line_scores(texts.segmentations, read_page.(layout_files(doc.benchmark)); threshold)
			show_line_scores(scores)
		end
		mistakes = confusions(compared)
		show_confusions(mistakes; top)
		(rates = rates, compared = compared, left_out = left_out, line_scores = scores, confusions = mistakes)
	end
end

"""
	Transcription

What [`transcribe`](@ref) gives: `document`, the [`Document`](@ref); `regions`, the regions found by
[`analyse`](@ref), or `nothing` without the Layout Phase; `lines`, the lines found by [`segment`](@ref); `texts`, the
text read by [`recognise`](@ref); and `rates`, the comparison with the benchmark by [`evaluate`](@ref), or `nothing`
without a benchmark. It prints as a short summary, and can be taken apart as `doc, lines, texts, rates = transcribe(...)`.
"""
struct Transcription
	document::Document
	regions::Union{NamedTuple, Nothing}
	lines::NamedTuple
	texts::NamedTuple
	rates::Union{NamedTuple, Nothing}
end

Base.iterate(t::Transcription, state::Int = 1) =
	state > 4 ? nothing : ((t.document, t.lines, t.texts, t.rates)[state], state + 1)

function Base.show(io::IO, t::Transcription)
	pages, lines = length(t.texts.pages), sum(length, t.texts.predictions; init = 0)
	print(io, "Transcription(", pages, pages == 1 ? " page, " : " pages, ", lines, lines == 1 ? " line)" : " lines)")
end

function Base.show(io::IO, ::MIME"text/plain", t::Transcription)
	pages, lines = length(t.texts.pages), sum(length, t.texts.predictions; init = 0)
	print(io, "Transcription: ", pages, pages == 1 ? " page, " : " pages, ", lines, lines == 1 ? " line" : " lines",
		" transcribed, written to ", joinpath(t.document.folder, "transcription"))
	t.rates === nothing && return
	percent(rate) = rate === nothing ? "-" : string(round(100rate; digits = 1), "%")
	for row in t.rates.rates
		print(io, "\n  ", row.name, ": CER ", percent(row.cer), ", WER ", percent(row.wer))
	end
end

"""
	transcribe(source; benchmark = nothing, direction = :auto, layout = nothing, by_region = false,
		segmentation = :default_segmentation, recognition = :catmus_medieval, formats = (:alto,)) -> Transcription
	transcribe(name::Symbol; folder = string(name), ...)

Steps 1 to 5 in one call: the [`document`](@ref) of `source` (or the example document `name`); with `layout`, the
layout analysis model (`:pp_doclayoutv4`, or a folder of it), the regions of its pages found by [`analyse`](@ref), with
PaddleX's settings, and left out when `layout` is `nothing`, as by default; its lines found by [`segment`](@ref) with the
model `segmentation`, in the reading order of the regions or, with `by_region = true`, region by region, and its lines
files written in `formats`; its lines read by [`recognise`](@ref) with the model `recognition`; and, when it has a
benchmark, the text compared with it by [`evaluate`](@ref). Gives a [`Transcription`](@ref): `document`, `regions`
(`nothing` without `layout`), `lines`, `texts` and `rates` (`nothing` without a benchmark).

```julia
result = transcribe(:leipzig_ms758)
result = transcribe("~/pages"; benchmark = "~/pages/truth")
result = transcribe("~/pages"; layout = :pp_doclayoutv4, by_region = true)
result.texts.predictions[1]  # the lines read on the first page
```
"""
function transcribe(source::Union{AbstractString, Symbol}; benchmark::Union{AbstractString, Nothing} = nothing,
		folder::AbstractString = string(source), direction::Symbol = :auto,
		layout::Union{Symbol, AbstractString, Nothing} = nothing, by_region::Bool = false,
		segmentation::Union{Symbol, AbstractString} = :default_segmentation,
		recognition::Union{Symbol, AbstractString} = :catmus_medieval, formats = (:alto,))
	by_region && layout === nothing &&
		throw(ArgumentError("by_region = true finds the lines region by region, which needs the regions of a layout model: give layout = :pp_doclayoutv4."))
	doc = source isa Symbol ? document(source; folder, direction) : document(source; benchmark, direction)
	regions = layout === nothing ? nothing : analyse(doc; model = layout)
	lines = regions === nothing ? segment(doc; model = segmentation, formats) :
		segment(doc, regions; by_region, model = segmentation, formats)
	texts = recognise(doc, lines; model = recognition)
	rates = doc.truth === nothing ? nothing : evaluate(doc, texts)
	Transcription(doc, regions, lines, texts, rates)
end

"""
	FineTuning

What the one-call [`fine_tune`](@ref) gives: `model`, the fine-tuned model, and `base`, the model it started from;
`report`, the report of its training, as `fine_tune(model, pages)` gives it; `lines`, the transcribed lines drawn at
random for `training`, `validation` and `held_out`; `test`, the base and fine-tuned models on the held-out lines
(`rates`, the character and word error rates of each, and `lines`, each line with its text, both readings and their
character errors), or `nothing` without held-out lines; and `folder`, where its files are written. It prints as a short
summary, and can be taken apart as `tuned, report, test = fine_tune(...)`.
"""
struct FineTuning
	model::AbstractRecogniser
	base::AbstractRecogniser
	report::NamedTuple
	lines::NamedTuple
	test::Union{NamedTuple, Nothing}
	folder::String
end

Base.iterate(f::FineTuning, state::Int = 1) = state > 3 ? nothing : ((f.model, f.report, f.test)[state], state + 1)

function Base.show(io::IO, f::FineTuning)
	print(io, "FineTuning(", length(f.lines.training), " training, ", length(f.lines.validation), " validation, ",
		length(f.lines.held_out), " held-out lines)")
end

function Base.show(io::IO, ::MIME"text/plain", f::FineTuning)
	print(io, "FineTuning: ", length(f.lines.training), " training, ", length(f.lines.validation), " validation and ",
		length(f.lines.held_out), " held-out lines; best epoch ", f.report.best, " of ", length(f.report.epochs),
		"; written to ", f.folder)
	f.test === nothing && return
	percent(rate) = string(round(100rate; digits = 1), "%")
	for (name, rate) in (("Base model", f.test.rates.base), ("Fine-tuned model", f.test.rates.tuned))
		print(io, "\n  ", name, " on the held-out lines: CER ", percent(rate.cer), ", WER ", percent(rate.wer))
	end
end

# The settings of the one-call fine_tune: Few Pages, as the Fine-Tune a Recognition Model panel's, or the base model's own, Kraken's
const FINE_TUNE_PRESETS = (:few_pages, :kraken)

"""
The character and word error rates of the texts `read` on `lines`: the edit distances from the lines' texts, summed,
over their characters, and the same of their words.
"""
line_rates(read::Vector{String}, lines::Vector{TrainingLine}) =
	(cer = sum(edit_distance(r, line.text) for (r, line) in zip(read, lines)) / sum(length(line.text) for line in lines),
		wer = sum(edit_distance(split(r), split(line.text)) for (r, line) in zip(read, lines)) / sum(length(split(line.text)) for line in lines))

"""Prints the `top` held-out lines `compared` whose character errors changed most, `better` or worse."""
function show_changed_lines(compared, top::Integer; better::Bool)
	changed = filter(line -> better ? line.tuned_errors < line.base_errors : line.tuned_errors > line.base_errors, compared)
	sort!(changed; by = line -> abs(line.tuned_errors - line.base_errors), rev = true)
	println(length(changed), length(changed) == 1 ? " line" : " lines", better ? " read better" : " read worse", isempty(changed) ? "." :
		length(changed) > top ? ", the $(top) that changed most:" : ":")
	for line in Iterators.take(changed, top)
		println("  ", line.page, ", line ", line.line, ": ", line.base_errors, " → ", line.tuned_errors, " errors")
		println("    text:       ", line.text)
		println("    base:       ", line.base)
		println("    fine-tuned: ", line.tuned)
	end
end

"""
	choose_lines(pages; validation, held_out = [], training = nothing, output = nothing) -> (training, validation, held_out)

The transcribed lines of `pages` (paths of ALTO or PAGE files), those with a text and a boundary, chosen by hand for
training, validation and testing, as [`draw_lines`](@ref) draws them at random: each set a list of pages, each standing
for all its transcribed lines, and of lines, each line a pair of its page and its number on the page, or a text
`"page:5"`, or `"page:5-9"` for lines 5 to 9; or a text of such pages and lines separated by commas, semicolons or
spaces, as typed in a field. A page is named by its file, the file's name or its name without the extension. Without
`training`, the transcribed lines in no other set train. A page or line that is not among the transcribed lines of
`pages`, or a line in two sets, is an error. Gives each set as pairs of a page file and a line's number, which
[`fine_tune`](@ref) takes in place of pages. With `output`, a folder, the sets are written there to `lines.json` and
printed, as [`draw_lines`](@ref) writes them, without a seed.

```julia
sets = choose_lines(pages; validation = ["UBL_Ms758_230r"], held_out = ["UBL_Ms758_230v", "UBL_Ms758_231r:1-2"])
sets = choose_lines(pages; validation = "UBL_Ms758_230r", held_out = "UBL_Ms758_230v, UBL_Ms758_231r:1-2", output = "run")
```
"""
function choose_lines(pages::AbstractVector{<:AbstractString}; validation, held_out = (), training = nothing,
		output::Union{AbstractString, Nothing} = nothing)
	transcribed = transcribed_lines(pages)
	known = Set(transcribed)
	function page_file(name::AbstractString)
		k = findfirst(p -> p == name || basename(p) == name || page_stem(p) == name, pages)
		k === nothing ? nothing : pages[k]
	end
	function lines_of(entry)
		if entry isa AbstractString
			file = page_file(entry)
			file === nothing || return [line for line in transcribed if line[1] == file]
			m = match(r"^(?<page>.+):(?<first>\d+)(?:-(?<last>\d+))?$", entry)
			m === nothing && throw(ArgumentError("$(entry) is not among the pages: $(join(page_stem.(pages), ", "))."))
			numbers = parse(Int, m[:first]):parse(Int, something(m[:last], m[:first]))
			return reduce(vcat, (lines_of((String(m[:page]), n)) for n in numbers); init = Tuple{String, Int}[])
		end
		entry isa Tuple{AbstractString, Integer} ||
			throw(ArgumentError("A set lists pages and lines, not $(repr(entry))."))
		file = page_file(entry[1])
		file === nothing && throw(ArgumentError("$(entry[1]) is not among the pages: $(join(page_stem.(pages), ", "))."))
		line = (file, Int(entry[2]))
		line in known || throw(ArgumentError("Line $(line[2]) of $(page_stem(file)) is not a transcribed line, with a text and a boundary."))
		[line]
	end
	chosen(set) = sort(unique(reduce(vcat, (lines_of(entry) for entry in page_names(set)); init = Tuple{String, Int}[])))
	validation, held_out = chosen(validation), chosen(held_out)
	others = Set([validation; held_out])
	training = training === nothing ? filter(line -> !(line in others), transcribed) : chosen(training)
	shared = intersect(Set(training), others) ∪ intersect(Set(validation), Set(held_out))
	isempty(shared) || throw(ArgumentError(string(length(shared), length(shared) == 1 ? " line is" : " lines are",
		" in two sets, such as line ", first(shared)[2], " of ", page_stem(first(shared)[1]), ".")))
	isempty(validation) && throw(ArgumentError("The sets need validation lines."))
	isempty(training) && throw(ArgumentError("No line is left to train on."))
	chosen_sets = (training = training, validation = validation, held_out = held_out)
	output === nothing || write_line_sets(output, chosen_sets, nothing)
	chosen_sets
end

"""
Writes the sets of lines `split` to `lines.json` in `folder`, each line with its page, its number on the page and its
set, and the `seed` of the draw (`nothing` for sets chosen by hand), and prints how many lines each set has, with the
held-out lines of each page.
"""
function write_line_sets(folder::AbstractString, split::NamedTuple, seed)
	mkpath(folder)
	write(joinpath(folder, "lines.json"), JSON.json(Dict("seed" => seed, "lines" =>
		[Dict("page" => basename(page), "line" => line, "set" => string(set)) for set in keys(split) for (page, line) in split[set]])))
	println(sum(length, split), " transcribed lines", seed === nothing ? ", chosen by hand: " : ", drawn at random: ",
		length(split.training), " to train on, ", length(split.validation), " to validate on, ", length(split.held_out), " held out")
	pages = sort(unique(first(line) for set in split for line in set))
	println("Held out, by page: ", join(["$(page_stem(page)) $(count(line -> first(line) == page, split.held_out))" for page in pages], ", "))
end

"""
	fine_tune(source; model = :catmus_medieval, validation = 0.1, held_out = 0.1, seed = 1, sets = nothing,
		preset = :few_pages, resize = :union, folder, output = joinpath(folder, "fine-tuning"), top = 10, device = :auto, kwargs...) -> FineTuning
	fine_tune(name::Symbol; ...)

Fine-tuning in one call, as the Fine-Tune a Recognition Model panel runs it: the recognition model `model` (a published model by its
name, a model file, or the folder of a PaddlePaddle or PyLaia model) trained further on the transcribed lines of `source`, a folder of ALTO or PAGE files (or one
such file), or of the example document `name` (`:leipzig_ms758`, downloaded into `folder` the first time with its
authoritative transcription), then tested against the model it started from.

- Step 1: the base model, read and held on the device `device`, as [`load_model`](@ref) takes it, where it is trained.
- Step 2: the transcribed lines of the pages, drawn at random by [`draw_lines`](@ref) with `seed` (or `rng`) into a
  share `validation` that measures the accuracy after each epoch, a share `held_out` kept out of the training for the
  test, and the rest, to train on, the lines of all the pages drawn together; then cut for the model. The characters
  of the training texts the model has no label for are listed. The draw is written to `lines.json` in `output`: each
  line's page, its number on the page and its set. With `sets`, the sets are chosen by hand in place of the draw: a
  named tuple of `validation` and, optionally, `held_out` and `training`, each a list of pages and lines, as
  [`choose_lines`](@ref) takes them; without `training`, the transcribed lines in no other set train, and without
  `held_out`, none is held out.
- Step 3: [`fine_tune`](@ref) on the training and validation lines, its progress written to `output`
  ([`training_progress`](@ref)) as it runs, and the model of the best epoch saved there as `model.safetensors`, which
  [`load_model`](@ref) and Kraken read, or a PyLaia model as the folder `model`, which `load_model` and PyLaia read.
  `preset = :few_pages` trains as the panel's Few Pages: 10 epochs in batches of 8 lines, the learning rate rising over
  the first epoch and falling along a cosine; `:kraken` with the base model's own settings, Kraken's, or PyLaia's for a
  PyLaia model (see `fine_tune`). `resize = :union` adds a label for each character the model has none for; the
  other keywords (`epochs`, `batch_size`, `learning_rate`, `augment`, `gtc`, `normalisation`, `label`...) are `fine_tune`'s,
  and override the preset's.
- Step 4: the base and fine-tuned models read the held-out lines, each at its own width: their character and word error
  rates, the `top` lines read better and worse, and all written to `test.json` in `output`. A held-out line drawn at
  random comes from a page trained on, in the same hand and ink, so the test measures how well the model reads more
  of these pages; whole pages held out with `sets` measure how well it reads pages it was not trained on. Without
  held-out lines, there is no test.

```julia
result = fine_tune(:leipzig_ms758)
result = fine_tune("~/pages/truth"; model = :ppocr_medium, epochs = 20, held_out = 0.2)
result = fine_tune("~/pages/truth"; model = "~/models/himanis")  # a PyLaia model's folder, saved as the folder model
tuned, report, test = result
# pages chosen by hand: 230r validates, 230v and 231r are held out, the others train
fine_tune(:leipzig_ms758; sets = (validation = ["UBL_Ms758_230r"], held_out = ["UBL_Ms758_230v", "UBL_Ms758_231r"]))
```
"""
function fine_tune(source::Union{AbstractString, Symbol}; model::Union{Symbol, AbstractString} = :catmus_medieval,
		folder::AbstractString = source isa Symbol ? string(source) : pages_folder(expanduser(source)),
		validation::Real = 0.1, held_out::Real = 0.1, seed::Integer = 1, rng = Random.Xoshiro(seed), sets::Union{NamedTuple, Nothing} = nothing,
		preset::Symbol = :few_pages,
		resize::Symbol = :union, output::AbstractString = joinpath(folder, "fine-tuning"), top::Integer = 10, device = :auto, kwargs...)
	preset in FINE_TUNE_PRESETS || throw(ArgumentError("The preset is :few_pages or :kraken, not $(repr(preset))."))
	if source isa Symbol
		example_document(source, folder)
		source = joinpath(folder, "ground_truth")
	end
	pages = page_files(expanduser(source); extensions = (".xml",))
	model_specification(model_file(model)).task == "segmentation" &&
		throw(ArgumentError("$(model) is a layout model: fine-tune it with fine_tune_layout(source; model = $(repr(model)))."))
	# the sets first, from the transcriptions alone, so that a wrong share or set stops before the model is read
	drawn = sets === nothing ? draw_lines(pages; validation, held_out, rng) : choose_lines(pages; sets...)
	base = run_step("Step 1: Base model") do
		show_model_source(model, "recognition")
		loaded = load_model(model isa Symbol ? model : model_file(model); device)
		println(length(labels(loaded)), " labels")
		loaded
	end
	lines = run_step("Step 2: Training lines") do
		normalisation = get(kwargs, :normalization, get(kwargs, :normalisation, default_normalisation(base)))
		form = normalisation === nothing ? nothing : Symbol(normalisation)
		all_lines, _ = training_lines(base, pages, form; reorder = get(kwargs, :reorder, true),
			base_direction = get(kwargs, :base_direction, nothing))
		# each set's lines, cut for the model; a line that cannot be cut is left out of its set
		of_set(set) = (chosen = Set(set); filter(line -> (line.page, line.line) in chosen, all_lines))
		cut_sets = (training = of_set(drawn.training), validation = of_set(drawn.validation), held_out = of_set(drawn.held_out))
		n = sum(length, drawn)
		println(length(pages), length(pages) == 1 ? " page, " : " pages, ", n, " transcribed lines: ", length(cut_sets.training),
			" to train on, ", length(cut_sets.validation), " to validate on, ", length(cut_sets.held_out), " held out, ",
			sets === nothing ? "drawn at random" : "as chosen")
		cut = sum(length, cut_sets)
		cut < n && println(n - cut, n - cut == 1 ? " line" : " lines", " could not be cut out, and are left out")
		unlabelled = sort(unique(string(c) for line in cut_sets.training for c in line.text if !can_encode(base, string(c))))
		isempty(unlabelled) || println(length(unlabelled), length(unlabelled) == 1 ? " character" : " characters",
			" the model has no label for: ", join(unlabelled, " "))
		mkpath(output)
		draw = [Dict("page" => basename(page), "line" => line, "set" => string(set)) for set in keys(drawn) for (page, line) in drawn[set]]
		write(joinpath(output, "lines.json"), JSON.json(Dict("seed" => sets === nothing ? seed : nothing, "lines" => draw)))
		cut_sets
	end
	tuned, report = run_step("Step 3: Training") do
		settings = preset === :few_pages ? Dict{Symbol, Any}(:epochs => 10, :batch_size => 8,
			:warmup => cld(length(lines.training), get(kwargs, :batch_size, 8)), :schedule => :cosine) : Dict{Symbol, Any}()
		# the keywords given override the preset's
		merge!(settings, Dict{Symbol, Any}(kwargs))
		progress = training_progress(output)
		result = try
			fine_tune(base, lines.training; validation = lines.validation, rng, resize, on_epoch = progress, device, settings...)
		catch error
			progress(nothing, nothing; state = "failed", message = sprint(showerror, error))
			rethrow()
		end
		progress(result[2], nothing; state = "finished")
		file = joinpath(output, saved_name(result[1], "model"))
		save_model(file, result[1])
		println("Saved to ", file)
		result
	end
	test = isempty(lines.held_out) ? nothing : run_step("Step 4: Test on the held-out lines") do
		base_read, tuned_read = read_lines(base, lines.held_out, 1), read_lines(tuned, lines.held_out, 1)
		rates = (base = line_rates(base_read, lines.held_out), tuned = line_rates(tuned_read, lines.held_out))
		compared = [(page = basename(line.page), line = line.line, text = line.text, base = b, tuned = t,
			base_errors = edit_distance(b, line.text), tuned_errors = edit_distance(t, line.text))
			for (line, b, t) in zip(lines.held_out, base_read, tuned_read)]
		percent(rate) = string(round(100rate; digits = 1), "%")
		println(length(lines.held_out), " held-out lines")
		println("  Base model:       CER ", percent(rates.base.cer), ", WER ", percent(rates.base.wer))
		println("  Fine-tuned model: CER ", percent(rates.tuned.cer), ", WER ", percent(rates.tuned.wer))
		show_changed_lines(compared, top; better = true)
		show_changed_lines(compared, top; better = false)
		write(joinpath(output, "test.json"), JSON.json(Dict("rates" => rates, "lines" => compared)))
		(rates = rates, lines = compared)
	end
	FineTuning(tuned, base, report, lines, test, abspath(output))
end

"""
	LayoutFineTuning

What the one-call [`fine_tune_layout`](@ref) gives: `model`, the fine-tuned layout model, and `base`, the model it
started from; `report`, the report of its training, as `fine_tune(model, pages)` gives it for a layout model; `pages`,
the page files of `training`, `validation` and `held_out`; `test`, the base and fine-tuned models on the held-out pages
(`metrics`, Kraken's validation metrics of each; `rates`, the character and word error rates of the text read on the
lines each finds, or `nothing` when no held-out page is wholly transcribed; `pages`, each held-out page with both;
and `lines`, how many of the transcribed lines each finds), or `nothing` without held-out pages; and `folder`, where
its files are written. It prints as a short summary, and can be taken apart as `tuned, report, test = fine_tune_layout(...)`.
"""
struct LayoutFineTuning
	model::BaselineSegmenter
	base::BaselineSegmenter
	report::NamedTuple
	pages::NamedTuple
	test::Union{NamedTuple, Nothing}
	folder::String
end

Base.iterate(f::LayoutFineTuning, state::Int = 1) = state > 3 ? nothing : ((f.model, f.report, f.test)[state], state + 1)

function Base.show(io::IO, f::LayoutFineTuning)
	print(io, "LayoutFineTuning(", length(f.pages.training), " training, ", length(f.pages.validation), " validation, ",
		length(f.pages.held_out), " held-out pages)")
end

function Base.show(io::IO, ::MIME"text/plain", f::LayoutFineTuning)
	print(io, "LayoutFineTuning: ", length(f.pages.training), " training, ", length(f.pages.validation), " validation and ",
		length(f.pages.held_out), " held-out pages; best epoch ", f.report.best, " of ", length(f.report.epochs),
		"; written to ", f.folder)
	f.test === nothing && return
	for (name, m) in (("Base model", f.test.metrics.base), ("Fine-tuned model", f.test.metrics.tuned))
		print(io, "\n  ", name, " on the held-out pages: mean IU ", round(m.mean_iu; digits = 3), ", baseline F1 ", round(m.f1; digits = 3))
	end
	f.test.rates === nothing && return
	percent(rate) = rate === nothing ? "-" : string(round(100rate; digits = 1), "%")
	for (name, rate) in (("Base model", f.test.rates.base), ("Fine-tuned model", f.test.rates.tuned))
		print(io, "\n  ", name, ", then ", f.test.recognition, ": CER ", percent(rate.cer), ", WER ", percent(rate.wer))
	end
end

"""
	choose_pages(pages; validation = 1, held_out = 2, seed = 1, rng = Random.Xoshiro(seed), sets = nothing,
		output = nothing) -> (training, validation, held_out)

The page files `pages` split for fine-tuning a layout model: `validation` pages drawn at random by `rng` to measure the
model after each epoch, `held_out` pages kept out for the test, and the rest to train on; or, with `sets`, as chosen
by hand, a named tuple of `validation` and, optionally, `held_out` and `training`, each a list of pages, named by their
file, the file's name or its name without the extension, or a text of such names separated by commas, semicolons or
spaces, as typed in a field (without `training`, the pages in no other set train). A page in two sets, or not among
`pages`, is an error.

With `output`, a folder, the split is written there to `pages.json`, each page with its set, and the `seed` of the draw
(none for sets chosen by hand), as the Fine-Tune a Line Detection Model panel keeps it, and each set's pages are printed.

```julia
choose_pages(pages; sets = (validation = ["UBL_Ms758_230r"], held_out = ["UBL_Ms758_230v", "UBL_Ms758_231r"]))
choose_pages(pages; sets = (validation = "UBL_Ms758_230r", held_out = "UBL_Ms758_230v, UBL_Ms758_231r"), output = "run")
```
"""
function choose_pages(pages::AbstractVector{<:AbstractString}; validation::Integer = 1, held_out::Integer = 2,
		seed::Integer = 1, rng = Random.Xoshiro(seed), sets::Union{NamedTuple, Nothing} = nothing,
		output::Union{AbstractString, Nothing} = nothing)
	split = page_sets(pages; validation, held_out, rng, sets)
	output === nothing || write_page_sets(output, split, sets === nothing ? seed : nothing)
	split
end

"""Page names as typed in a field, separated by commas, semicolons or spaces, or a list of them as it is."""
page_names(names::AbstractString) = String.(Base.split(names, r"[,;\s]+"; keepempty = false))
page_names(names) = names

"""
Writes the split of the pages `split` to `pages.json` in `folder`, each page with its set, and the `seed` of the draw,
with `extra` entries beside them, and prints each set's pages.
"""
function write_page_sets(folder::AbstractString, split::NamedTuple, seed; extra = Dict{String, Any}())
	mkpath(folder)
	write(joinpath(folder, "pages.json"), JSON.json(merge(Dict{String, Any}("seed" => seed,
		"pages" => [Dict("page" => basename(p), "set" => string(set)) for set in keys(split) for p in split[set]]), extra)))
	for set in keys(split)
		println(rpad(string(set, ":"), 12), isempty(split[set]) ? "none" : join(page_stem.(split[set]), ", "))
	end
end

"""The split of [`choose_pages`](@ref), without writing it."""
function page_sets(pages::AbstractVector{<:AbstractString}; validation::Integer, held_out::Integer, rng,
		sets::Union{NamedTuple, Nothing})
	pages = String.(collect(pages))
	if sets === nothing
		validation >= 1 && held_out >= 0 || throw(ArgumentError("validation is 1 or more pages, and held_out 0 or more."))
		validation + held_out < length(pages) || throw(ArgumentError("$(validation) validation and $(held_out) held-out " *
			"pages leave none of the $(length(pages)) pages to train on."))
		order = pages[Random.randperm(rng, length(pages))]
		return (training = sort(order[validation + held_out + 1:end]), validation = sort(order[1:validation]),
			held_out = sort(order[validation + 1:validation + held_out]))
	end
	function file_of(name)
		k = findfirst(p -> p == name || basename(p) == name || page_stem(p) == name, pages)
		k === nothing && throw(ArgumentError("$(name) is not among the pages: $(join(page_stem.(pages), ", "))."))
		pages[k]
	end
	chosen(set) = sort(unique(String[file_of(name) for name in page_names(set)]))
	haskey(sets, :validation) || throw(ArgumentError("The sets need validation pages."))
	valid, held = chosen(sets.validation), chosen(get(sets, :held_out, String[]))
	train = haskey(sets, :training) ? chosen(sets.training) : filter(p -> !(p in valid) && !(p in held), pages)
	shared = intersect(Set(train), Set([valid; held])) ∪ intersect(Set(valid), Set(held))
	isempty(shared) || throw(ArgumentError("$(page_stem(first(shared))) is in two sets."))
	isempty(valid) && throw(ArgumentError("The sets need validation pages."))
	isempty(train) && throw(ArgumentError("No page is left to train on."))
	(training = train, validation = valid, held_out = held)
end

"""
	model_merge(model, layouts) -> Dict{String, Any}

The kinds of lines and regions of `layouts` put in the classes of `model`, as `fine_tune_layout`'s `merge = :model`
puts them: every kind of line in the model's kind of line when it has one only, and every kind of region likewise; a
model of several kinds of each keeps the kinds of the pages as they are.
"""
function model_merge(model::BaselineSegmenter, layouts)
	merge = Dict{String, Any}()
	for (section, kinds) in (("baselines", unique(l.kind for layout in layouts for l in layout.lines)),
			("regions", unique(r.kind for layout in layouts for r in layout.regions)))
		classes = model.class_mapping[section]
		length(classes) == 1 || continue
		foreach(kind -> merge[kind] = only(keys(classes)), kinds)
	end
	merge
end

"""
	fine_tune_layout(source; model = :default_segmentation, validation = 1, held_out = 2, seed = 1, sets = nothing,
		preset = :few_pages, epochs, lag, merge = :model, resize = :union, recognition = :catmus_medieval, folder,
		output = joinpath(folder, "layout-fine-tuning"), kwargs...) -> LayoutFineTuning
	fine_tune_layout(name::Symbol; ...)

Fine-tuning a layout model in one call, as the Fine-Tune a Line Detection Model panel runs it: the layout model `model` (a
published model by its name, as `:default_segmentation`, BLLA, or a model file) trained further on the lines and
regions of the pages of `source`, a folder of ALTO or PAGE files with their images, or of the example document `name`
(`:leipzig_ms758`, downloaded into `folder` the first time with its authoritative transcription), then tested against the model it
started from.

- Step 1: the base model, read, with its classes.
- Step 2: the pages, split by [`choose_pages`](@ref): `validation` pages drawn at random with `seed` (or `rng`) to
  measure the model after each epoch, `held_out` pages kept out for the test, and the rest to train on; or as chosen
  by hand with `sets`. The kinds of lines and regions of the pages are put in the model's classes: with `merge =
  :model`, every kind of line in the model's kind of line when it has one only, as BLLA has, and every kind of region
  likewise; or `merge`, a `Dict` of `kind => class` (a kind put in `nothing` left out). With `resize = :union`, a kind
  the model has no class for gets an output of its own. The split is written to `pages.json` in `output`.
- Step 3: [`fine_tune`](@ref) of the layout model on the training pages, validated on the validation pages, its
  progress written to `output` ([`training_progress`](@ref)) as it runs, and the model of the best epoch, by the mean
  IU, saved there as `model.safetensors`, which [`load_segmenter`](@ref) and Kraken read. `preset = :few_pages` trains
  for at most `epochs = 12` epochs, stopping once the mean IU has not improved for `lag = 5` epochs; `:kraken` for
  Kraken's fixed 50 epochs, with no early stop. `epochs` and `lag` override the preset's, and the other keywords
  (`learning_rate`, `schedule`, `line_width`, `label`...) are `fine_tune`'s.
- Step 4: the base and fine-tuned models on the held-out pages: Kraken's validation metrics of each (pixel accuracy,
  mean IU, baseline precision, recall and F1); then the lines each finds, read by the recognition model `recognition`,
  against the transcription, page by page, the character and word error rates of each, a page whose transcription
  leaves lines empty left out; and how many of the transcribed lines each finds. All are written to `test.json` in
  `output`. Without held-out pages, there is no test.

```julia
result = fine_tune_layout(:leipzig_ms758)
result = fine_tune_layout("~/pages/truth"; epochs = 20, lag = 8, held_out = 3)
tuned, report, test = result
fine_tune_layout(:leipzig_ms758; sets = (validation = ["UBL_Ms758_229v"], held_out = ["UBL_Ms758_230r", "UBL_Ms758_230v"]))
```
"""
function fine_tune_layout(source::Union{AbstractString, Symbol}; model::Union{Symbol, AbstractString} = :default_segmentation,
		folder::AbstractString = source isa Symbol ? string(source) : pages_folder(expanduser(source)),
		validation::Integer = 1, held_out::Integer = 2, seed::Integer = 1, rng = Random.Xoshiro(seed),
		sets::Union{NamedTuple, Nothing} = nothing, preset::Symbol = :few_pages, merge = :model, resize::Symbol = :union,
		recognition::Union{Symbol, AbstractString} = :catmus_medieval, output::AbstractString = joinpath(folder, "layout-fine-tuning"),
		kwargs...)
	preset in FINE_TUNE_PRESETS || throw(ArgumentError("The preset is :few_pages or :kraken, not $(repr(preset))."))
	merge === :model || merge isa AbstractDict || throw(ArgumentError("merge is :model or a Dict of kind => class, not $(repr(merge))."))
	if source isa Symbol
		example_document(source, folder)
		source = joinpath(folder, "ground_truth")
	end
	files = page_files(expanduser(source); extensions = (".xml",))
	# the sets first, from the files alone, so that a wrong set stops before the model is read
	split = choose_pages(files; validation, held_out, rng, sets)
	base = run_step("Step 1: Base model") do
		show_model_source(model, "segmentation")
		file = model_file(model)
		loaded = load_segmenter(file)
		base_label = model_record(loaded; source = file)["label"]
		println("Classes: lines ", join(sort(collect(keys(loaded.class_mapping["baselines"]))), ", "), "; regions ",
			join(sort(collect(keys(loaded.class_mapping["regions"]))), ", "))
		(model = loaded, label = base_label)
	end
	base, base_label = base.model, base.label
	merged = run_step("Step 2: Training pages") do
		layouts = read_layout.(files)
		line_kinds = unique(String[l.kind for layout in layouts for l in layout.lines])
		region_kinds = unique(String[r.kind for layout in layouts for r in layout.regions])
		println(length(files), length(files) == 1 ? " page: " : " pages: ", length(split.training), " to train on, ",
			length(split.validation), " to validate on, ", length(split.held_out), " held out, ",
			sets === nothing ? "drawn at random" : "as chosen")
		println("Kinds of line: ", join(line_kinds, ", "), "; kinds of region: ", join(region_kinds, ", "))
		chosen = merge === :model ? model_merge(base, layouts) : Dict{String, Any}(merge)
		renamed = [k => v for (k, v) in sort(collect(chosen); by = first) if k != v]
		isempty(renamed) || println("Merged into the model's classes: ", join(["$(k) → $(something(v, "left out"))" for (k, v) in renamed], ", "))
		mkpath(output)
		write(joinpath(output, "pages.json"), JSON.json(Dict("seed" => sets === nothing ? seed : nothing,
			"pages" => [Dict("page" => basename(p), "set" => string(set)) for set in keys(split) for p in split[set]],
			"merge" => chosen)))
		chosen
	end
	tuned, report = run_step("Step 3: Training") do
		settings = preset === :few_pages ? Dict{Symbol, Any}(:epochs => 12, :lag => 5) : Dict{Symbol, Any}(:epochs => 50, :lag => nothing)
		# the keywords given override the preset's
		Base.merge!(settings, Dict{Symbol, Any}(kwargs))
		progress = training_progress(output)
		result = try
			fine_tune(base, split.training; validation = split.validation, merge = merged, resize, rng, on_epoch = progress,
				base_label, settings...)
		catch error
			progress(nothing, nothing; state = "failed", message = sprint(showerror, error))
			rethrow()
		end
		progress(result[2], nothing; state = "finished")
		file = joinpath(output, "model.safetensors")
		save_model(file, result[1])
		println("Saved to ", file)
		result
	end
	test = isempty(split.held_out) ? nothing : run_step("Step 4: Test on the held-out pages") do
		compare_layout_models(base, tuned, split.held_out; merge = merged, recognition, output, line_width = get(kwargs, :line_width, 8))
	end
	LayoutFineTuning(tuned, base, report, split, test, abspath(output))
end

"""
	compare_layout_models(base, tuned, files; merge = Dict(), recognition = :catmus_medieval, output = ".",
		names = ("Base model", "Fine-tuned model"), line_width = 8) -> (metrics, rates, pages, lines, recognition)

Two layout models, `base` and `tuned`, compared on the pages of the ALTO or PAGE files `files`, as
[`fine_tune_layout`](@ref)'s Step 4 compares them: Kraken's validation metrics of each on the lines and regions of the
pages, their kinds put in the models' classes by `merge` ([`segmentation_metrics`](@ref)); then the lines each finds,
read by the recognition model `recognition`, against the transcription, page by page, a page whose transcription
leaves lines empty left out, the error rates of each written to `test.systems.json` in `output`
([`compare_systems`](@ref)), each model under its name in `names`; and how many of the transcribed lines each finds
([`line_scores`](@ref)). All is printed, and written to `test.json` in `output`.
"""
function compare_layout_models(base::BaselineSegmenter, tuned::BaselineSegmenter, files::AbstractVector{<:AbstractString};
		merge::AbstractDict = Dict{String, Any}(), recognition::Union{Symbol, AbstractString} = :catmus_medieval,
		output::AbstractString = ".", names = ("Base model", "Fine-tuned model"), line_width::Int = 8)
	files = String.(collect(files))
	renamed(kind) = haskey(merge, kind) ? merge[kind] : kind
	layouts = map(read_layout.(files)) do layout
		PageLayout(layout.image, [(baseline = l.baseline, kind = String(renamed(l.kind))) for l in layout.lines if renamed(l.kind) !== nothing],
			[Region(r.id, String(renamed(r.kind)), r.boundary) for r in layout.regions if renamed(r.kind) !== nothing])
	end
	metrics = (base = segmentation_metrics(base, segmentation_pages(base, files, layouts, base.class_mapping, line_width)),
		tuned = segmentation_metrics(tuned, segmentation_pages(tuned, files, layouts, tuned.class_mapping, line_width)))
	println(length(files), length(files) == 1 ? " held-out page" : " held-out pages")
	for (name, m) in (("Base model:      ", metrics.base), ("Fine-tuned model:", metrics.tuned))
		println("  ", name, " mean IU ", round(m.mean_iu; digits = 4), ", pixel accuracy ", round(m.accuracy; digits = 4),
			", baseline precision ", round(m.precision; digits = 4), ", recall ", round(m.recall; digits = 4), ", F1 ", round(m.f1; digits = 4))
	end
	# the lines each model finds, read by the recognition model, against the transcription of each page
	truth_pages = read_page.(files)
	truth = Dict(page_stem(page.image) => [line.text for line in page.lines] for page in truth_pages)
	images = [layout.image for layout in layouts]
	show_model_source(recognition, "recognition")
	recogniser = load_model(model_file(recognition))
	found = Dict{Symbol, Any}()
	for (name, segmenter) in ((:base, base), (:tuned, tuned))
		println(name === :base ? "The base model's lines:" : "The fine-tuned model's lines:")
		segmentations = segment_pages(segmenter, images)
		pages = found_pages(images, segmentations)
		predictions = recognise_pages(recogniser, pages)
		compared, left_out = compare_pages(pages, predictions, truth)
		found[name] = (compared = compared, left_out = left_out, scores = line_scores(segmentations, truth_pages))
	end
	show_left_out(found[:base].left_out)
	pages = [(page = name, base = error_rates(read, text), tuned = error_rates(found[:tuned].compared[k][2], text))
		for (k, (name, read, text)) in enumerate(found[:base].compared)]
	rates = isempty(pages) ? nothing : (base = error_rates(reduce(vcat, [c[2] for c in found[:base].compared]), reduce(vcat, [c[3] for c in found[:base].compared])),
		tuned = error_rates(reduce(vcat, [c[2] for c in found[:tuned].compared]), reduce(vcat, [c[3] for c in found[:tuned].compared])))
	recognition_name = recognition isa Symbol ? String(recognition) : basename(recognition)
	if rates !== nothing
		println("The lines found by each model, read by ", recognition_name, ":")
		readings(name) = Dict(page_stem(page) => read for (page, read, _) in found[name].compared)
		compare_systems(joinpath(output, "test.systems.json"), [names[1] => readings(:base), names[2] => readings(:tuned)],
			Dict(page_stem(page) => text for (page, _, text) in found[:base].compared))
	end
	lines = (base = found[:base].scores, tuned = found[:tuned].scores)
	println("Lines of the transcription found, ", lowercase(names[1]), ":")
	show_line_scores(lines.base)
	println(names[2], ":")
	show_line_scores(lines.tuned)
	write(joinpath(output, "test.json"), JSON.json(Dict("metrics" => metrics, "rates" => rates, "recognition" => recognition_name,
		"pages" => [Dict("page" => p.page, "base" => p.base, "tuned" => p.tuned) for p in pages],
		"left_out" => [Dict("page" => name, "transcribed" => t, "lines" => n) for (name, t, n) in found[:base].left_out])))
	(metrics = metrics, rates = rates, pages = pages, lines = lines, recognition = recognition_name)
end

"""
	DocLayoutFineTuning

What the one-call [`fine_tune_doclayout`](@ref) gives: `model`, the fine-tuned layout analysis model, and `base`, the
model it started from; `report`, the report of its training, as `fine_tune(model, pages)` gives it for PP-DocLayoutV4;
`pages`, the page files of `training`, `validation` and `held_out`; `test`, the base and fine-tuned models on the
held-out pages, as [`compare_doclayout_models`](@ref) gives it, or `nothing` without held-out pages; and `folder`, where
its files are written. It prints as a short summary, and can be taken apart as
`tuned, report, test = fine_tune_doclayout(...)`.
"""
struct DocLayoutFineTuning
	model::DocLayoutSegmenter
	base::DocLayoutSegmenter
	report::NamedTuple
	pages::NamedTuple
	test::Union{NamedTuple, Nothing}
	folder::String
end

Base.iterate(f::DocLayoutFineTuning, state::Int = 1) = state > 3 ? nothing : ((f.model, f.report, f.test)[state], state + 1)

function Base.show(io::IO, f::DocLayoutFineTuning)
	print(io, "DocLayoutFineTuning(", length(f.pages.training), " training, ", length(f.pages.validation), " validation, ",
		length(f.pages.held_out), " held-out pages)")
end

function Base.show(io::IO, ::MIME"text/plain", f::DocLayoutFineTuning)
	print(io, "DocLayoutFineTuning: ", length(f.pages.training), " training, ", length(f.pages.validation), " validation and ",
		length(f.pages.held_out), " held-out pages; best epoch ", f.report.best, " of ", length(f.report.epochs))
	f.report.best > 0 && print(io, ", validation mAP ", round(f.report.epochs[f.report.best].map; digits = 4))
	isempty(f.report.added_kinds) || print(io, "; kinds added: ", join(f.report.added_kinds, ", "))
	print(io, "; written to ", f.folder)
	f.test === nothing && return
	for (name, m) in (("Base model", f.test.base), ("Fine-tuned model", f.test.tuned))
		print(io, "\n  ", name, " on the held-out pages: ", layout_test_line(m))
	end
end

"""
The results of two models on the first `measured` of `pages` held-out pages, `results`, each under its name in `names`,
as a text: each model's line ([`layout_test_line`](@ref)), then the average precision of each kind of region the pages
have, at overlaps of 0.50 to 0.95, a dash for a kind a model does not find at all.
"""
function layout_test_text(results, names, measured::Int, pages::Int)
	io = IOBuffer()
	println(io, measured == pages ? string(pages, pages == 1 ? " held-out page" : " held-out pages") :
		string(measured, " of ", pages, " held-out pages measured"))
	width = maximum(length, names) + 3
	for (name, m) in zip(names, results)
		println(io, "  ", rpad(name * ":", width), layout_test_line(m))
	end
	kinds = sort!(collect(union((m.kinds === nothing ? String[] : [k for (k, v) in m.kinds if v !== nothing] for m in results)...)))
	if !isempty(kinds)
		println(io, "Average precision of each kind, at overlaps of 0.50 to 0.95:")
		number(m, kind) = (v = m.kinds === nothing ? nothing : get(m.kinds, kind, nothing); v === nothing ? "-" : string(round(v; digits = 4)))
		column = max(maximum(length, kinds) + 2, 12)
		println(io, "  ", rpad("", column), join([rpad(n, width) for n in names]))
		for kind in kinds
			println(io, "  ", rpad(kind, column), join([rpad(number(m, kind), width) for m in results]))
		end
	end
	String(take!(io))
end

"""A model's results on held-out pages in a line: its mean average precision and the distance of its reading order."""
function layout_test_line(m)
	number(x) = x === nothing ? "-" : string(round(x; digits = 4))
	string("mAP ", number(m.map), ", mAP50 ", number(m.map50), ", reading order distance ", number(m.reading_order))
end

"""
	fine_tune_doclayout(source; model = :pp_doclayoutv4, validation = 1, held_out = 2, seed = 1, sets = nothing,
		kinds = Dict(), new_kinds = :fail, epochs = 12, lag = 5, folder, output = joinpath(folder, "doclayout-fine-tuning"),
		kwargs...) -> DocLayoutFineTuning

Fine-tuning a layout analysis model in one call: PP-DocLayoutV4 (`model`, `:pp_doclayoutv4` or a folder of it) trained
further on the regions, their kinds and their reading order of the pages of `source`, a folder of ALTO or PAGE files
with their images.

- Step 1: the base model, read, with its kinds.
- Step 2: the pages, split by [`choose_pages`](@ref): `validation` pages drawn at random with `seed` (or `rng`) to
  measure the model after each epoch, `held_out` pages kept out of the training, and the rest to train on; or as chosen
  by hand with `sets`. The kinds of region of the pages are put in the model's by `kinds`, `kind => model's kind`; with
  `new_kinds = :add`, a kind the model does not have becomes a new kind, else it is an error. The split is written to
  `pages.json` in `output`.
- Step 3: [`fine_tune`](@ref) of the model on the training pages, validated on the validation pages, its progress
  written to `output` ([`training_progress`](@ref)) as it runs: at most `epochs` epochs, stopping once the mean average
  precision on the validation pages has not risen for `lag` epochs, the model of the best epoch so far in the folder
  `best`. The other keywords (`learning_rate`, `batch_size`, `cache`, `label`, `languages`...) are `fine_tune`'s. The
  model is saved to the folder `model` in `output`, as PaddlePaddle publishes PP-DocLayoutV4, which
  [`load_segmenter`](@ref) reads ([`save_model`](@ref)), and where it comes from with it.
- Step 4: the base and fine-tuned models on the held-out pages ([`compare_doclayout_models`](@ref)): the mean average
  precision of each, and how far the order of the regions each finds is from the pages' reading order, written to
  `test.json` in `output` after each page. Without held-out pages, there is no test.

```julia
result = fine_tune_doclayout("~/pages/regions"; kinds = Dict("MainZone" => "text", "PageNumber" => "number"))
tuned, report = fine_tune_doclayout("~/pages/regions"; new_kinds = :add, epochs = 30, lag = 8)
```
"""
function fine_tune_doclayout(source::AbstractString; model::Union{Symbol, AbstractString} = :pp_doclayoutv4,
		folder::AbstractString = pages_folder(expanduser(source)), validation::Integer = 1, held_out::Integer = 2,
		seed::Integer = 1, rng = Random.Xoshiro(seed), sets::Union{NamedTuple, Nothing} = nothing,
		kinds::AbstractDict = Dict{String, String}(), new_kinds::Symbol = :fail, epochs::Int = 12, lag::Union{Nothing, Int} = 5,
		output::AbstractString = joinpath(folder, "doclayout-fine-tuning"), kwargs...)
	new_kinds in (:fail, :add) || throw(ArgumentError("new_kinds is :fail or :add, not $(repr(new_kinds))."))
	files = page_files(expanduser(source); extensions = (".xml",))
	# the sets first, from the files alone, so that a wrong set stops before the model is read
	split = choose_pages(files; validation, held_out, rng, sets)
	base = run_step("Step 1: Base model") do
		show_model_source(model, "layout analysis")
		loaded = load_segmenter(model isa Symbol ? model : expanduser(model))
		loaded isa DocLayoutSegmenter || throw(ArgumentError("$(model) is not PP-DocLayoutV4."))
		println("Kinds of region: ", join(loaded.labels, ", "))
		loaded
	end
	run_step("Step 2: Training pages") do
		layouts = read_layout.(files)
		region_kinds = unique(String[r.kind for layout in layouts for r in layout.regions])
		println(length(files), length(files) == 1 ? " page: " : " pages: ", length(split.training), " to train on, ",
			length(split.validation), " to validate on, ", length(split.held_out), " held out, ",
			sets === nothing ? "drawn at random" : "as chosen")
		println("Kinds of region: ", join(region_kinds, ", "))
		renamed = [k => v for (k, v) in sort(collect(kinds); by = first) if k != v]
		isempty(renamed) || println("Put in the model's kinds: ", join(["$(k) → $(v)" for (k, v) in renamed], ", "))
		write_page_sets(output, split, sets === nothing ? seed : nothing; extra = Dict{String, Any}("kinds" => kinds))
	end
	tuned, report = run_step("Step 3: Training") do
		progress = training_progress(output)
		result = try
			fine_tune(base, split.training; validation = split.validation, kinds, new_kinds, epochs, lag, rng,
				on_epoch = progress, kwargs...)
		catch error
			progress(nothing, nothing; state = "failed", message = sprint(showerror, error))
			rethrow()
		end
		progress(result[2], nothing; state = "finished")
		saved = joinpath(output, saved_name(result[1], "model"))
		save_model(saved, result[1])
		println("Saved to ", saved)
		result
	end
	test = isempty(split.held_out) ? nothing : run_step("Step 4: Test on the held-out pages") do
		compare_doclayout_models(base, tuned, split.held_out; kinds, output)
	end
	DocLayoutFineTuning(tuned, base, report, split, test, abspath(output))
end

"""
	compare_doclayout_models(base, tuned, files; kinds = Dict(), output = ".", names = ("Base model", "Fine-tuned model"))
		-> (base, tuned, pages)

Two layout analysis models, `base` and `tuned` (PP-DocLayoutV4), compared on the regions of the pages of the ALTO or
PAGE files `files`, their kinds put in the models' by `kinds` ([`layout_pages`](@ref), a kind neither model has kept
as a kind of its own): for each model, the mean average precision of the boxes it finds, as PaddleDetection measures
it ([`layout_map`](@ref)), at overlaps of 0.50 to 0.95 (`map`) and at 0.50 (`map50`), and for each kind (`kinds`); and
how far the order of the regions [`analyse_layout`](@ref) finds is from the pages' reading order, the kinds the model
leaves out of its order left out ([`reading_order_distance`](@ref), `reading_order`, from 0, the same order, to 1),
with each page's in `pages`. The pages are measured one at a time, both models on each, and after each page the
results of the pages measured so far are written to `test.json` in `output`, with how many of the pages they cover
(`measured` of `pages`), each model under its name in `names` (`models`), and to `test.txt` there, as printed at the
end: a test stopped before its end keeps the pages it measured.
"""
function compare_doclayout_models(base::DocLayoutSegmenter, tuned::DocLayoutSegmenter, files::AbstractVector{<:AbstractString};
		kinds::AbstractDict = Dict{String, String}(), output::AbstractString = ".", names = ("Base model", "Fine-tuned model"))
	pages, labels = layout_pages(tuned, String.(collect(files)); kinds, new_kinds = :add)
	isempty(pages) && throw(ArgumentError("No held-out pages to compare the models on."))
	models = (base, tuned)
	left_out = map(model -> [k - 1 for (k, label) in enumerate(labels) if label in model.settings.skip_order_labels], models)
	detections = [Any[] for _ in models]
	orders = [NamedTuple{(:name, :distance), Tuple{String, Float64}}[] for _ in models]
	mkpath(output)
	results = nothing
	for (n, page) in enumerate(pages)
		image = read_image(page.image)
		for (i, model) in enumerate(models)
			found = doclayout_outputs(model.network, doclayout_input(image))
			push!(detections[i], layout_detections(found.logits, found.boxes, page.width, page.height))
			append!(orders[i], reading_order_distance([analyse_layout(model, image).regions], [page]; left_out = left_out[i]).pages)
		end
		results = map(eachindex(models)) do i
			m = layout_map_of(detections[i], pages[1:n], labels)
			distance = isempty(orders[i]) ? nothing : sum(p -> p.distance, orders[i]) / length(orders[i])
			(map = m.map, map50 = m.map50, kinds = m.kinds, reading_order = distance, pages = copy(orders[i]))
		end
		text = layout_test_text(results, names, n, length(pages))
		write(joinpath(output, "test.txt"), text)
		write(joinpath(output, "test.json"), JSON.json(Dict("measured" => n, "pages" => length(pages),
			"models" => Dict(name => Dict("map" => m.map, "map50" => m.map50, "kinds" => m.kinds, "reading_order" => m.reading_order,
				"pages" => [Dict("page" => p.name, "distance" => p.distance) for p in m.pages]) for (name, m) in zip(names, results)))))
		println("Page ", n, " of ", length(pages), " measured: ", basename(page.image))
	end
	print(layout_test_text(results, names, length(pages), length(pages)))
	(base = results[1], tuned = results[2], pages = basename.(String.(collect(files))))
end
