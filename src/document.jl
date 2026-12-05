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

Writes the description of a document, a dictionary, to `path`: as TOML when `path` ends `.toml`, else as JSON.
"""
function write_description(path::AbstractString, description::AbstractDict)
	if endswith(lowercase(path), ".toml")
		open(io -> TOML.print(io, description), path, "w")
	else
		write(path, JSON.json(description))
	end
	path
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

"""
	segment_pages(segmenter, files, images = files; text_direction = "horizontal-lr") -> Vector{Segmentation}

The lines `segmenter` finds on each page: on `images`, the page images it reads (each of `files` turned over, say), each
segmentation naming its image by its path from the folder of its page in `files`. Prints the number of lines of each.
"""
function segment_pages(segmenter, files, images = files; text_direction::AbstractString = "horizontal-lr")
	map(files, images) do file, image
		segmentation = segment(segmenter, read_image(image); path = relpath(image, dirname(file)), text_direction)
		println(length(segmentation.lines), " lines found on ", basename(file))
		segmentation
	end
end

"""
	write_lines(files, segmentations; format = :alto) -> Vector{String}

Writes the lines of each page found by [`segment_pages`](@ref) beside its image in `files`, in ALTO (`format = :alto`)
or PAGE XML (`:page`), as `f228v.alto.xml`, and gives the files written. Prints the number of lines of each.
"""
function write_lines(files, segmentations; format = :alto)
	format = Symbol(format)
	format in (:alto, :page) || throw(ArgumentError("format is :alto or :page, not $(repr(format))."))
	map(files, segmentations) do file, segmentation
		lines_file = splitext(file)[1] * ".$(format).xml"
		format == :alto ? write_alto(lines_file, segmentation) : write_page_xml(lines_file, segmentation)
		println(length(segmentation.lines), " lines in ", basename(lines_file))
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
		println(length(page.lines), " lines in ", basename(file))
		page
	end
end

"""
	recognise_pages(model, pages; kwargs...) -> Vector{Vector{Prediction}}

The lines of each of `pages` read by `model`: `recognise` without the colours of the ink, with `kwargs`
(`base_direction`...). Prints the number of lines read on each page.
"""
function recognise_pages(model::AbstractRecogniser, pages; kwargs...)
	map(pages) do page
		predictions = recognise(model, page; colours = false, kwargs...)
		println(length(predictions), " lines read on ", basename(page.image))
		predictions
	end
end

"""
	ink_colours(model, pages, predictions; red_share = 0.5) -> Vector{Vector{Prediction}}

[`ink_colours`](@ref) of each page of `pages` and the lines read on it. Prints, for each page, the lines with words in
red ink and those with words struck through in red.
"""
function ink_colours(model::AbstractRecogniser, pages::AbstractVector{Page}, predictions::AbstractVector{<:AbstractVector{Prediction}};
		red_share::Real = 0.5)
	map(pages, predictions) do page, lines_read
		coloured = ink_colours(model, page, lines_read; red_share)
		println(basename(page.image), ": ", count(p -> :red in p.colours, coloured), " lines with words in red ink, ",
			count(p -> :struck in p.colours, coloured), " with words struck through in red")
		coloured
	end
end

"""
	write_transcriptions(files, pages, predictions)

Writes, beside each lines file of `files`, what was read on its page: `write_predictions` as `f228v.alto.transcription.json`
and `write_texts` as `f228v.alto.transcription.xml`, the lines file with the text read.
"""
function write_transcriptions(files, pages, predictions)
	for (file, page, lines_read) in zip(files, pages, predictions)
		write_predictions(splitext(file)[1] * ".transcription.json", page, lines_read)
		write_texts(file, splitext(file)[1] * ".transcription.xml", lines_read)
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
line.
"""
function write_plain_text(path::AbstractString, pages, predictions)
	open(path, "w") do io
		for (page, lines_read) in zip(pages, predictions)
			show_transcription(io, [page], [lines_read])
			println(io)
		end
	end
	path
end

"""
	show_layers(specification)

Prints the VGSL specification of a model, as [`model_specification`](@ref) gives it, then each of its layers with what
it computes, and those Seshat does not compute.
"""
function show_layers(specification)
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
and the maps of its output (a segmentation model) or its labels and the normalisation they are written in (a
recognition model).
"""
function show_rules(specification)
	colours = specification.channels == 3 ? "in colour" : "in shades of grey"
	if specification.task == "segmentation"
		println("Input: each page scaled to ", specification.height, " pixels high, ", colours)
		for (channel, group, name) in sort!([(channel, group, name) for (group, names) in specification.class_mapping for (name, channel) in names])
			println("Output map ", channel, ": ", group, ", ", name)
		end
	else
		println("Input: each line scaled to ", specification.height, " pixels high, ", colours)
		println("Output: ", length(specification.alphabet) + 1, " labels, the blank and ", length(specification.alphabet),
			" characters, written in ", something(specification.normalisation, "NFD (not said)"))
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
`specification`, and "VGSL Written" when it was written by hand.
"""
write_vgsl_summary(path::AbstractString, vgsl::AbstractString, specification; name::AbstractString = "") =
	write_vgsl_summary(path, vgsl; name = vgsl == specification.vgsl ? name : "VGSL Written")
