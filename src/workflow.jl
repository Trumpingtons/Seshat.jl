# The workflow of automatic transcription, from a REPL, as Steps 1 to 4 of Pollis's Transcription panel run it: a
# document (its pages, its transcription benchmark, the characters it holds), its lines found, its lines read, and the
# text read compared with the benchmark. Each step prints what it finds, writes the files the panel writes, and ends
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

# The directions of writing, as Step 1 of the Transcription panel names them: the direction of the lines and the order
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
for each page, or a folder of them), Step 4 can measure the text read against it. `direction` is how the writing runs:
`:auto` (each line in the direction of its first strong character), `:ltr`, `:rtl`, `:ttb` (columns from top to bottom,
the first on the right), `:ttbl` (the first on the left) or `:mirror` (mirror writing: each page turned over, then read
from left to right). The characters the document is expected to hold, those of `characters` or else of the benchmark,
are counted and shown, and written to `alphabet.json`; `description` (source, licence, language...) is written with
the pages and the direction to `document.toml`.

With a `name`, an example document is downloaded into `folder` the first time, with its ground truth as its benchmark:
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
	:ppocr_medium => "Kiessling (2026), PP-OCRv6 [Medium]", :catmus_print_large => "Gabay, Clérice and Reul (2023), CATMuS-Print [Large]")

"""
Prints what the `task` model `model` is: a published model, the work it is based on, its network weights those of its
authors' reference implementation in PyTorch; or the file of another model, run in Julia.
"""
function show_model_source(model::Union{Symbol, AbstractString}, task::AbstractString)
	name = model isa Symbol ? get(MODEL_ALIASES, model, model) : nothing
	if name !== nothing && haskey(MODEL_SOURCES, name)
		println(uppercasefirst(task), " model: a model in Julia based on ", MODEL_SOURCES[name], ", with network weights identical to")
		println("  those of the authors' reference implementation in PyTorch; see ", SESHAT_REPOSITORY)
	else
		println(uppercasefirst(task), " model: ", basename(model_file(model)), ", run in Julia by Seshat.jl; see ", SESHAT_REPOSITORY)
	end
end

"""
	segment(doc::Document; model = :default_segmentation, formats = (:alto,)) -> (pages, files, segmentations)

Step 2: the lines of each page of `doc` found by the segmentation model `model`, a published model by its name or a
model file (.mlmodel or .safetensors): the model is read, its weights checked against its layers, the lines found on
each page and written beside it in each of `formats`, ALTO (`:alto`) and PAGE XML (`:page`), none when `formats` is
empty. Returns the pages with their lines, as they are in memory, which [`recognise`](@ref) reads; the lines files of
each page, in ALTO when it is among `formats`, else in PAGE XML, or `nothing` when none is written; and the lines and
regions of each page.
"""
function segment(doc::Document; model::Union{Symbol, AbstractString} = :default_segmentation, formats = (:alto,))
	formats = Symbol.(collect(formats))
	unknown = setdiff(formats, (:alto, :page))
	isempty(unknown) || throw(ArgumentError("The formats of the lines files are :alto and :page, not $(join(repr.(unknown), ", "))."))
	run_step("Step 2: Segmentation") do
		file = model_file(model)
		specification = model_specification(file)
		show_model_source(model, specification.task)
		segmenter = load_segmenter(file)
		show_checks(check_model(segmenter, specification.vgsl; source = file, architecture = file))
		segmentations = segment_pages(segmenter, doc.images, doc.page_images; text_direction = doc.text_direction)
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
	recognise(doc::Document, lines; model = :catmus_medieval) -> (pages, predictions, lines, model, segmentations)
	recognise(doc::Document; model = :catmus_medieval)

Step 3: the text of the lines of `doc` read by the recognition model `model`, a published model by its name or a model
file: the lines found by [`segment`](@ref) (`lines`), taken from memory, whether or not their files were written, or,
without `lines`, those of the document's benchmark, read from its files (recognition alone). The model is read and its weights checked against its layers, and its characters against those
the document holds; the lines are read, and the text written by [`write_transcription`](@ref) in the folder
`transcription` beside the pages: each page in ALTO and PAGE XML, and the whole document in hOCR, plain text and LaTeX,
named after its folder or file. Returns the pages, the
text read on each line, which lines they are (`:found` or `:benchmark`), the model and the segmentations.
"""
function recognise(doc::Document, lines::NamedTuple; model::Union{Symbol, AbstractString} = :catmus_medieval)
	run_step("Step 3: Recognition") do
		read_document(doc, lines.files, model, :found, lines.segmentations, lines.pages)
	end
end

function recognise(doc::Document; model::Union{Symbol, AbstractString} = :catmus_medieval)
	doc.benchmark === nothing &&
		throw(ArgumentError("The document has no benchmark, whose lines recognise(doc) reads: find its lines first, recognise(doc, segment(doc))."))
	run_step("Step 3: Recognition, on the benchmark's lines") do
		read_document(doc, layout_files(doc.benchmark), model, :benchmark, nothing)
	end
end

"""
The checks of the recognition model `model`, read from `file`, against its file and the characters `text` of the
document: the weights of a VGSL network against the layers of its specification, those of PP-OCRv6 against its tensors.
"""
recognition_checks(model::LineRecogniser, file, text) =
	check_model(model, model_specification(file).vgsl; text, source = file, architecture = file)
recognition_checks(model::PPOCRRecogniser, file, text) = check_model(model; text, source = file)

"""
The lines of `doc` read by `model` and written, as [`recognise`](@ref) gives them: `pages`, those Step 2 found, as they
are in memory, or, when there are none, those the lines files `files` hold. `files`, when given, lend their layout to the
transcription's ALTO or PAGE files.
"""
function read_document(doc::Document, files, model, lines::Symbol, segmentations, pages = nothing)
	file = model_file(model)
	show_model_source(model, "recognition")
	recogniser = load_model(file)
	show_checks(recognition_checks(recogniser, file, doc.characters))
	# the lines Step 2 found, as they are in memory; or those of the files, the benchmark's
	pages === nothing && (pages = read_pages(files))
	predictions = recognise_pages(recogniser, pages; base_direction = doc.base_direction)
	write_transcription(joinpath(doc.folder, "transcription"), basename(document_path(doc.source)), pages, predictions;
		files, tex = (; right_to_left = doc.base_direction === :R))
	(pages = pages, predictions = predictions, lines = lines, model = recogniser, segmentations = segmentations)
end

"""
	evaluate(doc::Document, texts; alone = texts.lines === :found, threshold = 0.5, top = 20)
		-> (rates, compared, left_out, line_scores, confusions)

Step 4: the text read by [`recognise`](@ref) (`texts`) against the benchmark of `doc`: the pages compared, matched by
the names of their images (a page whose benchmark leaves lines empty is left out), the character and word error rates
of each page and of all, written to `transcription.comparison.json`; with `alone`, the rates of the model reading the
benchmark's own lines too, recognition without segmentation; for lines found by [`segment`](@ref), how many of the
benchmark's lines were found, at an intersection over union of `threshold`; and the `top` most frequent confusions.
"""
function evaluate(doc::Document, texts::NamedTuple; alone::Bool = texts.lines === :found, threshold::Real = 0.5, top::Integer = 20)
	doc.truth === nothing && throw(ArgumentError("The document has no benchmark to compare with: give one to document(...; benchmark)."))
	run_step("Step 4: Comparison with the benchmark") do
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

What [`transcribe`](@ref) gives: `document`, the [`Document`](@ref); `lines`, the lines found by [`segment`](@ref);
`texts`, the text read by [`recognise`](@ref); and `rates`, the comparison with the benchmark by [`evaluate`](@ref), or
`nothing` without a benchmark. It prints as a short summary, and can be taken apart as
`doc, lines, texts, rates = transcribe(...)`.
"""
struct Transcription
	document::Document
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
	transcribe(source; benchmark = nothing, direction = :auto, segmentation = :default_segmentation,
		recognition = :catmus_medieval, formats = (:alto,)) -> Transcription
	transcribe(name::Symbol; folder = string(name), ...)

Steps 1 to 4 in one call: the [`document`](@ref) of `source` (or the example document `name`), its lines found by
[`segment`](@ref) with the model `segmentation`, its lines files written in `formats`, read by [`recognise`](@ref) with the model `recognition`, and, when
it has a benchmark, compared with it by [`evaluate`](@ref). Gives a [`Transcription`](@ref): `document`, `lines`,
`texts` and `rates` (`nothing` without a benchmark).

```julia
result = transcribe(:leipzig_ms758)
result = transcribe("~/pages"; benchmark = "~/pages/truth")
result.texts.predictions[1]  # the lines read on the first page
```
"""
function transcribe(source::Union{AbstractString, Symbol}; benchmark::Union{AbstractString, Nothing} = nothing,
		folder::AbstractString = string(source), direction::Symbol = :auto,
		segmentation::Union{Symbol, AbstractString} = :default_segmentation,
		recognition::Union{Symbol, AbstractString} = :catmus_medieval, formats = (:alto,))
	doc = source isa Symbol ? document(source; folder, direction) : document(source; benchmark, direction)
	lines = segment(doc; model = segmentation, formats)
	texts = recognise(doc, lines; model = recognition)
	rates = doc.truth === nothing ? nothing : evaluate(doc, texts)
	Transcription(doc, lines, texts, rates)
end
