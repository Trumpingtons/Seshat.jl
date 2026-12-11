# The readings of several systems of automatic text recognition on the same pages, measured against the same ground
# truth: each a name with what it read on each page, under the page's name (`page_stem`), or on each line, under its
# page's name and its number.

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
number, `(page, line)`, as readings of single lines are given.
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

The same over the lines `lines`, each `(page, line)` or `(file, page, line)`, of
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

Writes to the JSON file at `path` the error rates of the systems compared, for Pollis's Compare ATR Systems panel: `pages`,
the rows of [`system_rates`](@ref) over pages, and `lines`, those over lines, with `sample`, for each of `lines`,
`(file, page, line)`, its image file, page, number, text in `truth` and the reading of
each of `readers`, in their order, the readings given line by line.
"""
function write_systems(path::AbstractString, page_rows, line_rows = []; readers = [], lines = [], truth::AbstractDict = Dict())
	sample = [Dict("file" => file, "page" => page, "line" => line, "truth" => truth[(page, line)],
		"readings" => [get(read, (page, line), "") for (_, read) in readers]) for (file, page, line) in lines]
	write(path, JSON.json(Dict("pages" => page_rows, "lines" => line_rows, "sample" => sample)))
	path
end

"""A time in seconds as `2 min 14 s`, or `8 s` under a minute."""
function duration_text(seconds::Real)
	total = round(Int, seconds)
	total < 60 ? "$(total) s" : "$(total ÷ 60) min $(total % 60) s"
end

"""
	compare_systems(path, systems, truth; line_systems = [], vision_systems = [], lines = [], line_truth = Dict())

Prints the error rates of each reading of `systems` against the authoritative transcription `truth` over the pages it shares with it
([`system_rates`](@ref), [`show_rates`](@ref)); and, when other systems have read the line images `lines`
(each `(file, page, line)`), those of every reading line by line, of `line_systems` and `vision_systems`, over those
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
	println("\nOn the ", length(lines), " lines read one by one")
	show_rates(line_rows; unit = "Lines")
	write_systems(path, page_rows, line_rows; readers, lines, truth = line_truth)
	(pages = page_rows, lines = line_rows)
end
