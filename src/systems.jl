# The readings of several systems of automatic text recognition on the same pages, measured against the same ground
# truth: each a name with what it read on each page, under the page's name (`page_stem`), or on each line, under its
# page's name and its number. Kraken 7.2 runs in a Python environment of the user's own, which Seshat does not install.

"""
	page_readings(pages) -> Dict{String, Vector{String}}

The text of each line of each of `pages`, `Page`s or the ALTO or PAGE files that hold them, under the name of its page
(`page_stem` of its image): a reading as [`system_rates`](@ref) measures it.
"""
function page_readings(pages)
	readings = Dict{String, Vector{String}}()
	for page in pages
		page = page isa AbstractString ? read_page(page) : page
		readings[page_stem(page.image)] = [line.text for line in page.lines]
	end
	readings
end

"""
	model_readings(model, pages; segmenter = nothing, kwargs...) -> Dict{String, Vector{String}}

The text `model` reads on each line of each of `pages`, under the name of its page: on the lines of each page as it
gives them (those of an authoritative transcription, say), or, with `segmenter`, on the lines `segmenter` finds on its image (as
`load_segmenter(:default_segmentation)`, or `TesseractSegmenter()`, Tesseract's layout analysis). `recognise` without the colours of the ink, with `kwargs`
(`base_direction`...). Prints, for each page, the number of its lines transcribed and the time it took.
"""
function model_readings(model::AbstractRecogniser, pages; segmenter = nothing, kwargs...)
	readings = Dict{String, Vector{String}}()
	for page in pages
		started = time()
		page = page isa AbstractString ? read_page(page) : page
		predictions = if segmenter === nothing
			recognise(model, page; colours = false, kwargs...)
		else
			image = read_image(page.image)
			recognise(model, image, segment(segmenter, image).lines; colours = false, kwargs...)
		end
		readings[page_stem(page.image)] = [prediction.text for prediction in predictions]
		println(basename(page.image), ": ", length(predictions), length(predictions) == 1 ? " line" : " lines", " transcribed in ", page_time(time() - started))
	end
	readings
end

"""
	compared_readings(compared) -> (read, truth)

The pages of `compared`, the `(name, read, truth)` of [`compare_pages`](@ref), as two readings, the lines of each page
under its name (`page_stem`): those read and those of the authoritative transcription.
"""
function compared_readings(compared)
	read = Dict{String, Vector{String}}(page_stem(name) => lines for (name, lines, _) in compared)
	truth = Dict{String, Vector{String}}(page_stem(name) => lines for (name, _, lines) in compared)
	read, truth
end

"""
	ground_truth_pages(files; stems = nothing) -> Vector{Page}

The pages of the ALTO or PAGE files `files` of an authoritative transcription that can be read again: those whose image is there and
that have lines, and, with `stems`, only those whose names (`page_stem`) are in it.
"""
function ground_truth_pages(files; stems = nothing)
	pages = read_page.(files)
	filter(page -> isfile(page.image) && !isempty(page.lines) && (stems === nothing || page_stem(page.image) in stems), pages)
end

"""
	add_reading!(readings, name, reading)
	add_reading!(readings, line_readings, name, reading)

Adds `name => reading` to `readings`, in place of a reading of the same name, and prints it with the number of pages it
read; with `line_readings`, adds the reading line by line ([`by_line`](@ref)) there too. A reading of no page is left
out, and said so.
"""
function add_reading!(readings::AbstractVector{<:Pair}, name::AbstractString, reading::AbstractDict)
	filter!(entry -> first(entry) != name, readings)
	if isempty(reading)
		println("Left out: ", name, ", which read no page")
	else
		push!(readings, name => reading)
		println("Added: ", name, ", ", length(reading), reading isa AbstractDict{<:Tuple} ? " lines" : " pages")
	end
	readings
end

function add_reading!(readings::AbstractVector{<:Pair}, line_readings::AbstractVector{<:Pair}, name::AbstractString, reading::AbstractDict)
	add_reading!(readings, name, reading)
	filter!(entry -> first(entry) != name, line_readings)
	isempty(reading) || push!(line_readings, name => by_line(reading))
	readings
end

"""
	by_line(readings) -> Dict{Tuple{String, Int}, String}

A reading of pages, the lines of each under its name, given line by line: each line's text under its page's name and its
number, `(page, line)`, as the vision-language models' readings of [`line_readings`](@ref) are.
"""
by_line(readings::AbstractDict) = Dict((stem, line) => text for (stem, texts) in readings for (line, text) in enumerate(texts))

"""
	system_rates(readings, truth) -> Vector

The character and word error rates of each reading of `readings`, a vector of `name => reading`, each reading the lines
of each page under its name (as [`page_readings`](@ref) gives them), against the authoritative transcription `truth`, the lines of each
page under its name: over the pages it shares with `truth`, their lines joined in the order of the keys of `truth`. A
reading with no page of `truth` is left out. Each row is `(name, count, cer, wer)`, `count` the number of pages, and a
rate `nothing` when the authoritative transcription has no characters or no words.

	system_rates(readings, lines, truth) -> Vector

The same over the lines `lines`, each `(page, line)` or `(file, page, line)` as `write_line_images` gives them, of
readings given line by line (as [`by_line`](@ref) gives them) against `truth`, the text of each line under
`(page, line)`: a line a reading lacks counts as read `""`. `count` is the number of lines.
"""
function system_rates(readings, truth::AbstractDict)
	rows = NamedTuple{(:name, :count, :cer, :wer), Tuple{String, Int, Union{Nothing, Float64}, Union{Nothing, Float64}}}[]
	for (name, read) in readings
		common = [stem for stem in keys(truth) if haskey(read, stem)]
		isempty(common) && continue
		rates = error_rates(reduce(vcat, [read[stem] for stem in common]), reduce(vcat, [truth[stem] for stem in common]))
		push!(rows, (name = name, count = length(common), cer = rates.cer, wer = rates.wer))
	end
	rows
end

function system_rates(readings, lines::AbstractVector, truth::AbstractDict)
	keys = [line_key(line) for line in lines]
	truth_lines = [truth[key] for key in keys]
	rows = NamedTuple{(:name, :count, :cer, :wer), Tuple{String, Int, Union{Nothing, Float64}, Union{Nothing, Float64}}}[]
	for (name, read) in readings
		rates = error_rates([get(read, key, "") for key in keys], truth_lines)
		push!(rows, (name = name, count = length(keys), cer = rates.cer, wer = rates.wer))
	end
	rows
end

"""The key `(page, line)` of a line given as `(page, line)` or `(file, page, line)`."""
line_key(line) = length(line) == 3 ? (String(line[2]), Int(line[3])) : (String(line[1]), Int(line[2]))

"""
	show_rates(rows; unit = "Pages")

Prints the rows of [`system_rates`](@ref), one reading to a line: its name, the number of pages (or of lines, with
`unit = "Lines"`) it was measured on, and its character and word error rates as percentages.
"""
function show_rates(rows; unit::AbstractString = "Pages")
	percent(rate) = rate === nothing ? "-" : string(round(100rate; digits = 1), "%")
	println(rpad("Reading", 56), lpad(unit, 6), lpad("CER", 8), lpad("WER", 8))
	for row in rows
		println(rpad(row.name, 56), lpad(row.count, 6), lpad(percent(row.cer), 8), lpad(percent(row.wer), 8))
	end
end

"""
	write_systems(path, page_rows, line_rows = []; readers = [], lines = [], truth = Dict())

Writes to the JSON file at `path` the error rates of the systems compared, for Pollis's Transcription panel: `pages`,
the rows of [`system_rates`](@ref) over pages, and `lines`, those over lines, with `sample`, for each of `lines` (as
`write_line_images` gives them, `(file, page, line)`) its image file, page, number, text in `truth` and the reading of
each of `readers`, in their order, the readings given line by line.
"""
function write_systems(path::AbstractString, page_rows, line_rows = []; readers = [], lines = [], truth::AbstractDict = Dict())
	sample = [Dict("file" => file, "page" => page, "line" => line, "truth" => truth[(page, line)],
		"readings" => [get(read, (page, line), "") for (_, read) in readers]) for (file, page, line) in lines]
	write(path, JSON.json(Dict("pages" => page_rows, "lines" => line_rows, "sample" => sample)))
	path
end

# Kraken 7.2, in Python

"""The version of Kraken that [`kraken_pages`](@ref) and [`kraken_readings`](@ref) run."""
const KRAKEN_VERSION = "7.2"

"""
	kraken_command() -> String

The `kraken` program of the Python environment the user made for it, with Kraken 7.2 and PyTorch (`pip install
kraken==7.2`): the path in `ENV["SESHAT_KRAKEN"]` when it is set, else the `kraken` found on the `PATH`; an error when
there is none. Seshat installs no Python. Prints the version of Kraken found when it is not 7.2.
"""
function kraken_command()
	command = get(ENV, "SESHAT_KRAKEN", "")
	command = isempty(command) ? something(Sys.which("kraken"), "") : expanduser(command)
	isempty(command) && error("Kraken $(KRAKEN_VERSION) runs in a Python environment of your own, which Seshat does not install: " *
		"install it there with `pip install kraken==$(KRAKEN_VERSION)`, then put its `kraken` on the PATH, or set " *
		"ENV[\"SESHAT_KRAKEN\"] to its path.")
	isfile(command) || error("ENV[\"SESHAT_KRAKEN\"] names $(command), which is not a file: give the path of the `kraken` program.")
	version = try
		strip(read(`$command --version`, String))
	catch
		""
	end
	occursin(KRAKEN_VERSION, version) || println("Kraken ", KRAKEN_VERSION, " is expected; ", command, " says ", isempty(version) ? "nothing of its version" : version)
	command
end

"""
Kraken on `files`, each file it reads => the file it writes, with `arguments`, in place of the files it wrote before,
by the `kraken` program of [`kraken_command`](@ref), with a pool of `threads` threads (its option `--threads`, whose own
default is 1); a file it gives nothing for is printed. Prints the threads of Kraken and those of Julia, which Seshat's
own functions use, and, once Kraken ends, the time it took with the name of the recognition `model`, so that their times
can be compared.
"""
function run_kraken(files, arguments; threads::Integer = Threads.nthreads(), model::AbstractString = "")
	threads >= 1 || throw(ArgumentError("threads is at least 1, not $(threads)."))
	command = kraken_command()
	foreach(file -> rm(last(file); force = true), files)
	inputs = reduce(vcat, [["-i", input, output] for (input, output) in files])
	println("Kraken ", KRAKEN_VERSION, " on ", threads, threads == 1 ? " thread" : " threads", "; Julia on ",
		Threads.nthreads(), Threads.nthreads() == 1 ? " thread" : " threads", " (BLAS on ", LinearAlgebra.BLAS.get_num_threads(), ")")
	started = time()
	Base.run(`$command --threads $threads $inputs $arguments`)  # Base's: Seshat's own run is that of an LSTM layer
	println("Kraken ", KRAKEN_VERSION, isempty(model) ? "" : " with " * model, " took ", duration_text(time() - started),
		", its start and the loading of the models included")
	missing_files = [basename(input) for (input, output) in files if !isfile(output)]
	isempty(missing_files) || println("Kraken ", KRAKEN_VERSION, " gave nothing for ", join(missing_files, ", "))
	nothing
end

"""A time in seconds as `2 min 14 s`, or `8 s` under a minute."""
function duration_text(seconds::Real)
	total = round(Int, seconds)
	total < 60 ? "$(total) s" : "$(total ÷ 60) min $(total % 60) s"
end

"""
	kraken_model(model) -> (path, name)

The file and the name of the recognition model Kraken runs: a published model by its name, `:catmus_medieval`
(CATMuS Medieval 1.6.2) or `:ppocr_medium` (PP-OCRv6 [Medium]), downloaded the first time ([`model_path`](@ref)), or the
path of a model file, named after it.
"""
function kraken_model(model::Union{Symbol, AbstractString})
	model isa Symbol || return (expanduser(String(model)), first(splitext(basename(String(model)))))
	name = get(MODEL_NAMES, model, String(model))
	(model_path(model), name)
end

"""The option of Kraken that writes `format`, `:alto` or `:page`."""
function kraken_format_option(format)
	format = Symbol(format)
	format in (:alto, :page) || throw(ArgumentError("format is :alto or :page, not $(repr(format))."))
	format == :alto ? "-a" : "-x"
end

"""
	kraken_pages(images, folder; format = :alto, text_direction = "horizontal-lr", base_direction = nothing,
		model = :catmus_medieval, threads = Threads.nthreads()) -> Vector{Page}

BLLA and a recognition model, run by Kraken 7.2 (Kiessling, 2019) in Python, on the page images `images`: BLLA,
the segmentation model Kraken runs by default, finds the lines of each page and `model` reads them ([`kraken_model`](@ref)),
CATMuS Medieval 1.6.2 by default, or PP-OCRv6 [Medium] (`:ppocr_medium`), on the processor. Writes for each image an ALTO or PAGE file (`format`, `:alto` or
`:page`) into `folder`, named after the image as `f228v.kraken.alto.xml`, in place of an earlier one, and gives the pages
read from them; an image Kraken gives nothing for is printed and left out. `text_direction` is that of the lines
(`"horizontal-lr"`...), and `base_direction` that of the characters, `:L`, `:R` or `nothing` for that of each line's first
strong character. Kraken runs in a Python environment of the user's own ([`kraken_command`](@ref)), on `threads`
threads, by default as many as Julia has, so that its times compare with those of Seshat's own functions.
"""
function kraken_pages(images, folder::AbstractString; format = :alto, text_direction::AbstractString = "horizontal-lr",
		base_direction::Union{Nothing, Symbol} = nothing, model::Union{Symbol, AbstractString} = :catmus_medieval,
		threads::Integer = Threads.nthreads())
	option = kraken_format_option(format)
	mkpath(folder)
	path, name = kraken_model(model)
	files = [abspath(image) => joinpath(folder, page_stem(image) * ".kraken.$(Symbol(format)).xml") for image in images]
	run_kraken(files, [option, "-d", "cpu", "--no-subline-segmentation", "segment", "-bl", "-i", model_path(:default_segmentation),
		"-d", text_direction, "ocr", "-m", path, "--base-dir", string(something(base_direction, :auto))]; threads, model = "BLLA and " * name)
	[read_page(output) for (_, output) in files if isfile(output)]
end

"""
	kraken_readings(files, folder; format = :alto, base_direction = nothing, stems = nothing,
		model = :catmus_medieval, threads = Threads.nthreads()) -> Dict{String, Vector{String}}

A recognition model, run by Kraken 7.2 (Kiessling, 2019) in Python, `model` as for [`kraken_pages`](@ref), CATMuS
Medieval 1.6.2 by default, reads the lines of the ALTO or PAGE files
`files`, an authoritative transcription, say, rather than lines a segmentation model finds: each file is copied into `folder` with the full path of its page image,
by which Kraken finds the image, and Kraken writes beside it an ALTO or PAGE file (`format`) named as
`f228v.kraken-benchmark.alto.xml`. Gives the text read on each line of each page, in the order of the lines of its file,
under the name of its page; a line Kraken gives nothing for is `""`. Only pages whose image is there and that have lines
are read, and, with `stems`, only those whose names are in it. Kraken runs as for [`kraken_pages`](@ref), on `threads`
threads.
"""
function kraken_readings(files, folder::AbstractString; format = :alto, base_direction::Union{Nothing, Symbol} = nothing,
		stems = nothing, model::Union{Symbol, AbstractString} = :catmus_medieval, threads::Integer = Threads.nthreads())
	option = kraken_format_option(format)
	path, name = kraken_model(model)
	mkpath(folder)
	benchmark = [(file, page) for (file, page) in zip(files, read_page.(files))
		if isfile(page.image) && !isempty(page.lines) && (stems === nothing || page_stem(page.image) in stems)]
	copies = map(benchmark) do (file, page)
		image = replace(abspath(page.image), "&" => "&amp;", "\"" => "&quot;")
		copied = joinpath(folder, basename(file))
		write(copied, replace(read(file, String), r"imageFilename=\"[^\"]*\"" => "imageFilename=\"$image\"",
			r"<fileName>[^<]*</fileName>" => "<fileName>$image</fileName>"))
		copied => joinpath(folder, page_stem(page.image) * ".kraken-benchmark.$(Symbol(format)).xml")
	end
	isempty(copies) && return Dict{String, Vector{String}}()
	run_kraken(copies, ["-f", "xml", option, "-d", "cpu", "--no-subline-segmentation", "ocr", "-m", path,
		"--base-dir", string(something(base_direction, :auto))]; threads, model = name)
	# Kraken keeps the ids of the lines: the reading of each line, in the order of the file read
	readings = Dict{String, Vector{String}}()
	for ((_, page), (_, output)) in zip(benchmark, copies)
		isfile(output) || continue
		texts = Dict(line.id => line.text for line in read_page(output).lines)
		readings[page_stem(page.image)] = [get(texts, line.id, "") for line in page.lines]
	end
	readings
end

"""
	compare_systems(path, systems, truth; line_systems = [], vision_systems = [], lines = [], line_truth = Dict())

Prints the error rates of each reading of `systems` against the authoritative transcription `truth` over the pages it shares with it
([`system_rates`](@ref), [`show_rates`](@ref)); and, when vision-language models have read the line images `lines` (as
`write_line_images` gives them), those of every reading line by line, of `line_systems` and `vision_systems`, over those
lines against `line_truth`. Writes them all to the JSON file at `path` ([`write_systems`](@ref)), and gives the rows,
`(pages, lines)`.
"""
function compare_systems(path::AbstractString, systems, truth::AbstractDict; line_systems = [], vision_systems = [], lines = [],
		line_truth::AbstractDict = Dict())
	page_rows = system_rates(systems, truth)
	show_rates(page_rows)
	if isempty(vision_systems) || isempty(lines)
		write_systems(path, page_rows)
		return (pages = page_rows, lines = [])
	end
	readers = vcat(line_systems, vision_systems)
	line_rows = system_rates(readers, lines, line_truth)
	println("\nOn the ", length(lines), " lines the vision-language models read")
	show_rates(line_rows; unit = "Lines")
	write_systems(path, page_rows, line_rows; readers, lines, truth = line_truth)
	(pages = page_rows, lines = line_rows)
end
