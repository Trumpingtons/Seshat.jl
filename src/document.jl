# A document of several pages, step by step: its folder and description, its pages turned over for mirror writing, the
# lines found on each page and written to ALTO or PAGE files, the lines read on each page and written to files, each
# function printing a line for each page as it goes; and what a model's file says, printed.

"""
	pages_folder(path) -> String

The folder of the pages at `path`: `path` itself when it is a folder, else the folder of the page image it names.
"""
pages_folder(path::AbstractString) = isdir(path) ? String(path) : dirname(path)

"""
	document_path(path) -> String

The path that names the files written for the whole document at `path`, as `document_path(path) * ".transcription.txt"`:
`path` itself when it is a folder of pages, else the page image it names without its extension.
"""
document_path(path::AbstractString) = isdir(path) ? String(path) : splitext(path)[1]

"""
	layout_files(path) -> Vector{String}

The ALTO and PAGE files at `path`, a file or a folder, in the order of their names: none when it holds only text files.
"""
function layout_files(path::AbstractString)
	isdir(path) || return endswith(lowercase(path), ".xml") ? [String(path)] : String[]
	any(name -> endswith(lowercase(name), ".xml"), readdir(path)) || return String[]
	page_files(path; extensions = (".xml",))
end

"""
	mirror_pages(images, folder) -> Vector{String}

Each page image of `images` turned over, left and right swapped, for writing made to be read in a mirror, saved under its
own name in `folder`; a page already turned over since its image last changed is kept. Gives the files turned over, in
the order of `images`.
"""
function mirror_pages(images, folder::AbstractString)
	mkpath(folder)
	mirrored = map(images) do image
		file = joinpath(folder, basename(image))
		if !isfile(file) || mtime(file) < mtime(image)
			FileIO.save(file, reverse(FileIO.load(image); dims = 2))
		end
		file
	end
	println(length(mirrored), " pages turned over in ", folder)
	mirrored
end

"""
	write_description(path, description)

Writes the description of a document, a dictionary, to `path`: as TOML when `path` ends `.toml`, else as JSON. Prints
the path.
"""
function write_description(path::AbstractString, description::AbstractDict)
	if endswith(lowercase(path), ".toml")
		open(io -> TOML.print(io, description), path, "w")
	else
		write(path, JSON.json(description))
	end
	println("Written: ", path)
	path
end

"""The licences of a document or a transcription, by the short names `licence_name` takes."""
const LICENCES = Dict("ccby" => "CC BY 4.0", "ccbysa" => "CC BY-SA 4.0", "ccbync" => "CC BY-NC 4.0",
	"ccbyncsa" => "CC BY-NC-SA 4.0", "ccbynd" => "CC BY-ND 4.0", "ccbyncnd" => "CC BY-NC-ND 4.0", "cc0" => "CC0 1.0",
	"pdm" => "Public Domain Mark", "copyright" => "In Copyright", "unknown" => "Not Known")

"""
	licence_name(choice; other = "") -> String

The name of the licence `choice`, as the Transcribe a Document panel's Licence of the Images and Licence of the Transcription give it: `"ccby"` (CC BY 4.0),
`"ccbysa"`, `"ccbync"`, `"ccbyncsa"`, `"ccbynd"`, `"ccbyncnd"` (the Creative Commons licences, 4.0), `"cc0"` (CC0 1.0),
`"pdm"` (Public Domain Mark), `"copyright"` (In Copyright) or `"unknown"` (Not Known); `"other"` gives `other`, a
licence written out.

```julia
licence_name("ccbync")                          # "CC BY-NC 4.0"
licence_name("other"; other = "Etalab 2.0")     # "Etalab 2.0"
```
"""
function licence_name(choice::AbstractString; other::AbstractString = "")
	choice == "other" && return String(other)
	haskey(LICENCES, choice) || throw(ArgumentError("The licence is one of $(join(sort(collect(keys(LICENCES))), ", ")) or other, not $(repr(choice))."))
	LICENCES[choice]
end

"""The ways of writing `writing_direction` takes: the text direction of the lines, and that of the characters."""
const WRITING_DIRECTIONS = Dict{String, Tuple{String, Union{Symbol, Nothing}}}("auto" => ("horizontal-lr", nothing),
	"ltr" => ("horizontal-lr", :L), "rtl" => ("horizontal-rl", :R), "ttb" => ("vertical-rl", nothing),
	"ttbl" => ("vertical-lr", nothing), "mirror" => ("horizontal-lr", :L))

"""
	writing_direction(choice) -> (text_direction, base_direction)

Which way the writing of a document runs, as the Transcribe a Document panel's Text Directionality gives it: `text_direction`,
the order of the lines on a page, which [`segment_pages`](@ref) takes, and `base_direction`, that of the characters of
a line, which `recognise` takes (`nothing` for the direction of each line's first strong character):

| `choice` | Writing | `text_direction` | `base_direction` |
|---|---|---|---|
| `"auto"` | Each line in the direction of its first strong character | `"horizontal-lr"` | `nothing` |
| `"ltr"` | Left to right | `"horizontal-lr"` | `:L` |
| `"rtl"` | Right to left | `"horizontal-rl"` | `:R` |
| `"ttb"` | Columns from top to bottom, the first on the right | `"vertical-rl"` | `nothing` |
| `"ttbl"` | Columns from top to bottom, the first on the left, as in Mongolian | `"vertical-lr"` | `nothing` |
| `"mirror"` | Mirror writing, read from left to right once each page is turned over ([`mirror_pages`](@ref)) | `"horizontal-lr"` | `:L` |

```julia
text_direction, base_direction = writing_direction("rtl")
```
"""
function writing_direction(choice::AbstractString)
	haskey(WRITING_DIRECTIONS, choice) || throw(ArgumentError(
		"The direction of writing is one of $(join(sort(collect(keys(WRITING_DIRECTIONS))), ", ")), not $(repr(choice))."))
	text, base = WRITING_DIRECTIONS[choice]
	(text_direction = text, base_direction = base)
end

"""The kinds of transcription of a benchmark `transcription_kind` takes, each with what it keeps of the text."""
const TRANSCRIPTION_KINDS = Dict("graphematic" => "graphematic: the letters and signs as written, abbreviations not expanded",
	"semidiplomatic" => "semi-diplomatic: abbreviations expanded, spelling kept",
	"normalised" => "normalised: abbreviations expanded, spelling and punctuation modernised", "unknown" => "not known")

"""
	transcription_kind(choice) -> String

The kind of transcription of a benchmark, as the Transcribe a Document panel's Kind of Transcription gives it, with what it
keeps of the text: `"graphematic"` (the letters and signs as written, abbreviations not expanded), `"semidiplomatic"`
(abbreviations expanded, spelling kept), `"normalised"` (abbreviations expanded, spelling and punctuation modernised)
or `"unknown"`.
"""
function transcription_kind(choice::AbstractString)
	haskey(TRANSCRIPTION_KINDS, choice) || throw(ArgumentError(
		"The kind of transcription is one of $(join(sort(collect(keys(TRANSCRIPTION_KINDS))), ", ")), not $(repr(choice))."))
	TRANSCRIPTION_KINDS[choice]
end

"""
	transcription_format(path) -> String

The formats of the files of a transcription at `path`, a file or a folder, read from them: `"ALTO XML"`, `"PAGE XML"` or
`"plain text"`, several joined by commas.
"""
function transcription_format(path::AbstractString)
	format(file) = endswith(lowercase(file), ".txt") ? "plain text" : occursin("<PcGts", read(file, String)) ? "PAGE XML" : "ALTO XML"
	join(unique(format.(page_files(path; extensions = (".xml", ".txt")))), ", ")
end

"""The time a page took, as the REPL prints it: 4.2 s, or 1 min 5 s from a minute."""
page_time(seconds::Real) = seconds < 60 ? string(round(seconds; digits = 1), " s") : duration_text(seconds)

"""
	segment_pages(segmenter, files, images = files; text_direction = "horizontal-lr", regions = nothing,
		by_region = false) -> Vector{Segmentation}

The lines `segmenter` finds on each page: on `images`, the page images it reads (each of `files` turned over, say), each
segmentation naming its image by its path from the folder of its page in `files`. With `regions`, the regions
PP-DocLayoutV4 found on each page ([`analyse_pages`](@ref)), the lines of a page are put in the reading order of its
regions ([`order_lines`](@ref)), or, with `by_region = true`, found region by region ([`segment_regions`](@ref)); each
segmentation then holds the regions, with their kinds. Prints the number of lines of each page and the time it took.
"""
function segment_pages(segmenter, files, images = files; text_direction::AbstractString = "horizontal-lr", regions = nothing,
		by_region::Bool = false)
	regions === nothing || length(regions) == length(files) ||
		throw(ArgumentError("regions has $(length(regions)) pages of regions for $(length(files)) pages."))
	map(eachindex(files), files, images) do k, file, image
		started = time()
		page, path = read_image(image), image_reference(image, dirname(file))
		segmentation = regions === nothing ? segment(segmenter, page; path, text_direction) :
			by_region ? segment_regions(segmenter, page, regions[k]; path, text_direction) :
			order_lines(segment(segmenter, page; path, text_direction), regions[k])
		n = length(segmentation.lines)
		println(basename(file), ": ", n, n == 1 ? " line" : " lines", " found in ", page_time(time() - started))
		segmentation
	end
end

"""
	write_lines(files, segmentations; format = :alto) -> Vector{String}

Writes the lines of each page found by [`segment_pages`](@ref) beside its image in `files`, in ALTO (`format = :alto`)
or PAGE XML (`:page`), as `f228v.alto.xml`, and gives the files written. Prints each file and its number of lines.
"""
function write_lines(files, segmentations; format = :alto)
	format = Symbol(format)
	format in (:alto, :page) || throw(ArgumentError("format is :alto or :page, not $(repr(format))."))
	map(files, segmentations) do file, segmentation
		lines_file = splitext(file)[1] * ".$(format).xml"
		format == :alto ? write_alto(lines_file, segmentation) : write_page_xml(lines_file, segmentation)
		println("Written: ", lines_file, ", ", length(segmentation.lines), " lines")
		lines_file
	end
end

"""
	read_pages(files) -> Vector{Page}

The pages of the ALTO or PAGE files `files`, each with its image and lines (`read_page`). Prints the number of lines of
each; an error when there is no file.
"""
function read_pages(files)
	isempty(files) && throw(ArgumentError("There are no ALTO or PAGE files to read the lines from."))
	map(files) do file
		page = read_page(file)
		println(basename(file), ": ", length(page.lines), length(page.lines) == 1 ? " line" : " lines")
		page
	end
end

"""
	recognise_pages(model, pages; kwargs...) -> Vector{Vector{Prediction}}

The lines of each of `pages` read by `model`: `recognise` without the colours of the ink, with `kwargs`
(`base_direction`...). Prints, for each page, the number of its lines transcribed and the time it took. The buffers
the model keeps from page to page are released at the end ([`free_buffers!`](@ref)).
"""
function recognise_pages(model::AbstractRecogniser, pages; kwargs...)
	try
		map(pages) do page
			started = time()
			predictions = recognise(model, page; colours = false, kwargs...)
			println(basename(page.image), ": ", length(predictions), length(predictions) == 1 ? " line" : " lines", " transcribed in ", page_time(time() - started))
			predictions
		end
	finally
		free_buffers!(model)
	end
end

"""
	ink_colours(model, pages, predictions; red_share = 0.5) -> Vector{Vector{Prediction}}

[`ink_colours`](@ref) of each page of `pages` and the lines read on it. Prints, for each page, the lines with words in
red ink and those with words struck through in red, and the time it took.
"""
function ink_colours(model::AbstractRecogniser, pages::AbstractVector{Page}, predictions::AbstractVector{<:AbstractVector{Prediction}};
		red_share::Real = 0.5)
	map(pages, predictions) do page, lines_read
		started = time()
		coloured = ink_colours(model, page, lines_read; red_share)
		println(basename(page.image), ": ", count(p -> :red in p.colours, coloured), " lines with words in red ink, ",
			count(p -> :struck in p.colours, coloured), " with words struck through in red, in ", page_time(time() - started))
		coloured
	end
end

"""
	write_transcriptions(files, pages, predictions)

Writes, beside each lines file of `files`, what was read on its page: `write_predictions` as `f228v.alto.transcription.json`
and `write_texts` as `f228v.alto.transcription.xml`, the lines file with the text read. Prints the files.
[`write_transcription`](@ref) writes the text read in every format, in a folder of its own.
"""
function write_transcriptions(files, pages, predictions)
	for (file, page, lines_read) in zip(files, pages, predictions)
		json = write_predictions(splitext(file)[1] * ".transcription.json", page, lines_read)
		xml = write_texts(file, splitext(file)[1] * ".transcription.xml", lines_read)
		println("Written: ", json, " and ", xml)
	end
	files
end

"""
	show_transcription([io], pages, predictions)

Prints the text read on each page, under the name of its image in brackets, a line to each line read.
"""
function show_transcription(io::IO, pages, predictions)
	for (page, lines_read) in zip(pages, predictions)
		println(io, "[", basename(page.image), "]")
		foreach(prediction -> println(io, prediction.text), lines_read)
	end
end
show_transcription(pages, predictions) = show_transcription(stdout, pages, predictions)

"""
	write_plain_text(path, pages, predictions)

Writes to `path` the text read on all the pages, each under the name of its image in brackets and followed by a blank
line. Prints the path.
"""
function write_plain_text(path::AbstractString, pages, predictions)
	open(path, "w") do io
		for (page, lines_read) in zip(pages, predictions)
			show_transcription(io, [page], [lines_read])
			println(io)
		end
	end
	println("Written: ", path)
	path
end

"""The formats of the text read that [`write_transcription`](@ref) writes."""
const TRANSCRIPTION_FORMATS = (:alto, :page, :hocr, :txt, :tex)

"""
	write_transcription(folder, name, pages, predictions; files = nothing,
		formats = (:alto, :page, :hocr, :txt, :tex), language = "", tex = (;)) -> Vector{String}

Writes the text read on `pages` (as `read_pages` gives them) in the folder `folder`, made when it is not there, in each
of `formats`, and gives the files written, printing each:

- `:alto` and `:page`: for each page, its lines with the text read word by word, as Kraken writes it, in ALTO 4
  (`<page>.alto.xml`) and PAGE XML (`<page>.page.xml`), each named after its page image, as `UBL_Ms758_228r.alto.xml`.
  With `files`, the ALTO or PAGE files the pages were read from, a page's file of the same format is kept whole, its
  regions and all, with the text read written in; in the other format, and without `files`, the lines alone are written.
- `:hocr`: all the pages in hOCR, `<name>.hocr.html` ([`write_hocr`](@ref)), in `language`, an ISO 639 code.
- `:txt`: all the pages as plain text, `<name>.txt` ([`write_plain_text`](@ref)).
- `:tex`: all the pages in LaTeX, `<name>.tex`, to compile with Tectonic ([`write_tex`](@ref)), with the keywords
  `tex` (`font`, `right_to_left`...); its title, `name`, unless `tex` gives one.

Each file names the page images by their paths from `folder` (their full paths when they share no folder but the root).
A file of `files` is never written over.

```julia
write_transcription("~/pages/transcription", "leipzig_ms758", pages, predictions; files = lines_files)
```
"""
function write_transcription(folder::AbstractString, name::AbstractString, pages::AbstractVector{Page},
		predictions::AbstractVector{<:AbstractVector{Prediction}}; files = nothing, formats = TRANSCRIPTION_FORMATS,
		language::AbstractString = "", tex = (;))
	length(pages) == length(predictions) || throw(ArgumentError("$(length(predictions)) lists of predictions for $(length(pages)) pages"))
	files === nothing || length(files) == length(pages) || throw(ArgumentError("$(length(files)) files for $(length(pages)) pages"))
	unknown = setdiff(Symbol.(formats), TRANSCRIPTION_FORMATS)
	isempty(unknown) || throw(ArgumentError("The formats are $(join(repr.(TRANSCRIPTION_FORMATS), ", ")), not $(join(repr.(unknown), ", "))."))
	folder = abspath(expanduser(folder))
	mkpath(folder)
	sources = files === nothing ? String[] : abspath.(files)
	function guarded(path)
		path in sources && throw(ArgumentError("$(path) is a file the pages were read from: write the transcription in another folder."))
		path
	end
	written = String[]
	# the outlines of the words of each page, cut once for the ALTO, PAGE and hOCR files
	outlines = isempty(intersect(Symbol.(formats), (:alto, :page, :hocr))) ? nothing :
		[line_outlines(page.lines, lines_read) for (page, lines_read) in zip(pages, predictions)]
	for format in Symbol.(formats)
		if format in (:alto, :page)
			for (k, (page, lines_read)) in enumerate(zip(pages, predictions))
				path = guarded(joinpath(folder, page_stem(page.image) * ".$(format).xml"))
				image = image_reference(page.image, folder)
				source = files === nothing ? nothing : sources[k]
				if source !== nothing && layout_format(source) === format
					write_texts(source, path, lines_read; image, outlines = outlines[k])
				else
					lines_only = Segmentation(image, page.width, page.height, [TextLine(l.id, l.baseline, l.boundary, "") for l in page.lines],
						fill("default", length(page.lines)), Region[], [Int[] for _ in page.lines])
					format === :alto ? write_alto(path, lines_only) : write_page_xml(path, lines_only)
					write_texts(path, path, lines_read; outlines = outlines[k])
				end
				println("Written: ", path)
				push!(written, path)
			end
		elseif format === :hocr
			push!(written, write_hocr(guarded(joinpath(folder, name * ".hocr.html")), pages, predictions; title = name, language, outlines))
		elseif format === :txt
			push!(written, write_plain_text(guarded(joinpath(folder, name * ".txt")), pages, predictions))
		else
			push!(written, write_tex(guarded(joinpath(folder, name * ".tex")), pages, predictions; title = name, tex...))
		end
	end
	written
end

"""
The path by which a file in `folder` names the page image `image`: from `folder`, with forward slashes; or its full path
when the two share no folder but the root, where a path from `folder` could go up through a link (`/var` is
`/private/var` on macOS).
"""
function image_reference(image::AbstractString, folder::AbstractString)
	image, folder = abspath(image), abspath(folder)
	shared = 0
	for (a, b) in zip(splitpath(image), splitpath(folder))
		a == b || break
		shared += 1
	end
	shared <= 1 ? image : replace(relpath(image, folder), "\\" => "/")
end

"""The format of the ALTO or PAGE file `path`, `:alto` or `:page`, by its root element."""
function layout_format(path::AbstractString)
	name = EzXML.nodename(EzXML.root(EzXML.readxml(path)))
	name == "alto" ? :alto : name == "PcGts" ? :page : throw(ArgumentError("$(path) is neither an ALTO nor a PAGE file (its root element is $(name))."))
end

"""
	show_layers(specification)

Prints the VGSL specification of a model, as [`model_specification`](@ref) gives it, then each of its layers with what
it computes, and those Seshat does not compute; for a network of another kind, as PP-OCRv6, that it has none.
"""
function show_layers(specification)
	if isempty(specification.vgsl)
		println(specification.architecture, ": a network of its own kind, ported to Julia, without a VGSL specification")
		return
	end
	println(specification.vgsl)
	for layer in specification.layers
		println(rpad(layer.vgsl, 22), layer.layer, layer.computed ? "" : "  (not computed by Seshat)")
	end
end

"""
	written_vgsl(text, specification) -> String

The VGSL specification `text`, written by hand, or, when it is blank, the model's own, from its `specification`.
"""
written_vgsl(text::AbstractString, specification) = isempty(strip(text)) ? specification.vgsl : String(strip(text))

"""
	show_rules(specification)

Prints what a model takes and gives, as [`model_specification`](@ref) gives it: the height and colours of its input,
and the maps of its output (a segmentation model), or the boxes and scores of its output (an RTMDet network), or its map
of text and how its lines are drawn from it (PaddlePaddle's PP-OCRv6 detection model), or its queries, kinds of region
and reading order (PP-DocLayoutV4), or its labels and the normalisation they are written in (a recognition model).
"""
function show_rules(specification)
	colours = specification.channels == 3 ? "in colour" : "in shades of grey"
	if specification.architecture == "PP-DocLayoutV4"
		println("Input: each page scaled to ", specification.side, " by ", specification.side, " pixels by OpenCV's bicubic resize, ", colours)
		kinds = [name for (name, _) in sort!(collect(specification.class_mapping["regions"]); by = last)]
		println("Output: ", specification.queries, " queries, each a quadrilateral with a score for each of ", length(kinds), " kinds of region: ",
			join(kinds, ", "))
		println("Output: the reading order, which query comes directly after which and which before which, and the page's roll, shear and perspective")
		println("Regions: those that score above ", specification.threshold, ", in reading order, ", join(specification.skip_order_labels, ", "),
			" without a place in it")
	elseif specification.architecture == "RTMDet"
		println("Input: each page padded with black to a square and scaled to ", specification.side, " by ", specification.side, " pixels, ", colours)
		for (channel, group, name) in sort!([(channel, group, name) for (group, names) in specification.class_mapping for (name, channel) in names])
			println("Output scores ", channel, ": ", name, ", with a box, at each point of the scales of strides ", join(specification.strides, ", "))
		end
		println("Lines: the boxes kept, in reading order")
	elseif specification.task == "segmentation" && hasproperty(specification, :multiple)
		println("Input: each page kept at its size, its sides rounded to multiples of ", specification.multiple, ", the shorter at least ",
			specification.shortest, " and the longer at most ", specification.longest, " pixels, ", colours)
		println("Output map 0: text, the probability that each point lies on a line")
		println("Lines: the points above ", specification.thresh, " joined into outlines, each kept when its mean probability is above ",
			specification.box_thresh, ", as the rectangle of least area around it, widened by ", specification.unclip_ratio,
			" times its area over its perimeter on each side; in reading order")
	elseif specification.task == "segmentation"
		println("Input: each page scaled to ", specification.height, " pixels high, ", colours)
		for (channel, group, name) in sort!([(channel, group, name) for (group, names) in specification.class_mapping for (name, channel) in names])
			println("Output map ", channel, ": ", group, ", ", name)
		end
	elseif specification.architecture == "Tesseract"
		println("Input: each line scaled to ", specification.height, " pixels high, ", colours)
		println("Output: ", specification.outputs, " labels at each step, ", length(specification.alphabet), " characters or marks and the blank, at output ",
			specification.blank, "; a character Tesseract codes as several outputs, as a letter with a breathing and an accent, written by them in turn")
	elseif specification.architecture == "PaddleOCR-VL"
		println("Input: each line scaled, keeping its aspect, to multiples of 28 pixels each way, between 112,896 and 1,003,520 pixels in all, ",
			colours, ", read as an image in the prompt OCR:")
		println("Output: the line's text, one of ", length(specification.alphabet), " tokens at a time, each the most probable after those written",
			" before it, until the end of the text")
	elseif specification.architecture == "PARSeq"
		println("Input: each line scaled to ", specification.height, " pixels high and ", join(specification.widths, ", ", " or "),
			" pixels wide, by its length, ", colours)
		println("Output: ", length(specification.alphabet) + 1, " labels, the end of the line and ", length(specification.alphabet),
			" characters, at each place, written in no Unicode form (not normalised)")
	else
		println("Input: each line scaled to ", specification.height, " pixels high, ", colours)
		println("Output: ", length(specification.alphabet) + 1, " labels, the blank and ", length(specification.alphabet),
			" characters, written in ", something(specification.normalisation,
			specification.architecture == "VGSL" ? "NFD (not said)" : "no Unicode form (not normalised)"))
	end
end

"""
	show_tensors(tensors)

Prints the tensors of a model's weights, as [`weight_tensors`](@ref) gives them: how many and how many numbers, then
each with its name, shape and type.
"""
function show_tensors(tensors)
	println(length(tensors), " tensors, ", sum(t -> t.count, tensors; init = 0), " numbers")
	# Each column as wide as its longest entry, and two spaces more
	name_width = maximum(t -> textwidth(t.name), tensors; init = 0) + 2
	shape_width = maximum(t -> textwidth(join(t.shape, " × ")), tensors; init = 0) + 2
	for t in tensors
		println(rpad(t.name, name_width), rpad(join(t.shape, " × "), shape_width), t.dtype)
	end
end

"""
	show_record(record)

Prints the main entries of a model's row of the table of models, as [`model_record`](@ref) gives it: its label,
languages, training data, base model, references, normalisation (of a recognition model) and best accuracy, a dash for
one not known.
"""
function show_record(record::AbstractDict)
	for key in ("label", "languages", "training_data", "base_model", "references", "normalization", "best_accuracy")
		haskey(record, key) && println(rpad(key, 16), something(record[key], "-"))
	end
end

"""
	write_vgsl_summary(path, vgsl, specification; name = "")

[`write_vgsl_summary`](@ref) of the VGSL specification `vgsl`, named `name` when it is the model's own, from its
`specification`, and "VGSL Written" when it was written by hand. For a model of Tesseract, its layers are those
Tesseract builds (`tesseract_layers`), with their weights as Tesseract counts them.
"""
function write_vgsl_summary(path::AbstractString, vgsl::AbstractString, specification; name::AbstractString = "")
	written = vgsl == specification.vgsl ? name : "VGSL Written"
	specification.architecture == "Tesseract" || return write_vgsl_summary(path, vgsl; name = written)
	layers = tesseract_layer_summaries(tesseract_layers(vgsl))
	input = parse.(Int, split(split(tesseract_vgsl(vgsl)[2:end - 1], ' ')[1], ','))
	write(path, JSON.json(Dict("name" => written, "model_type" => "recognition", "vgsl" => tesseract_vgsl(vgsl), "architecture" => "Tesseract",
		"input" => Dict("height" => input[2], "channels" => input[4]), "layers" => layers, "weights" => sum(layer -> layer["weights"], layers; init = 0),
		"architecture_only" => true, "labels" => Dict{String, Any}[], "classes" => Dict{String, Any}[])))
	path
end
