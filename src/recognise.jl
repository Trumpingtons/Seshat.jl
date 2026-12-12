# Ported from Kraken 7.2 (kraken/rpred.py), Copyright Benjamin Kiessling, Apache License 2.0: see NOTICE.md.
# Reading the lines of a page: the page image as bytes, and the text of each line as Kraken 7.2's `rpred` reads it.

"""
	read_image(path) -> Array{UInt8, 3}

The image at `path` as bytes (bands, width, height): one band for a grey image, three (red, green, blue) for any other,
whose alpha, if any, is dropped.
"""
function read_image(path::AbstractString)
	file = FileIO.query(path)
	# JpegTurbo decodes a JPEG row by row: taken as it is decoded, (width, height), it is neither turned to (height, width)
	# nor read back across its columns
	file isa FileIO.File{FileIO.DataFormat{:JPEG}} && return image_bytes(PermutedDimsArray(FileIO.load(file; transpose = true), (2, 1)))
	image_bytes(FileIO.load(file))
end

function image_bytes(img::AbstractMatrix{<:ColorTypes.Colorant})
	height, width = size(img)
	if eltype(img) <: Union{ColorTypes.AbstractGray, ColorTypes.TransparentGray}
		out = Array{UInt8}(undef, 1, width, height)
		for y in 1:height, x in 1:width
			out[1, x, y] = reinterpret(ColorTypes.gray(ColorTypes.Gray{FixedPointNumbers.N0f8}(img[y, x])))
		end
	else
		out = Array{UInt8}(undef, 3, width, height)
		for y in 1:height, x in 1:width
			c = ColorTypes.RGB{FixedPointNumbers.N0f8}(img[y, x])
			out[1, x, y] = reinterpret(ColorTypes.red(c))
			out[2, x, y] = reinterpret(ColorTypes.green(c))
			out[3, x, y] = reinterpret(ColorTypes.blue(c))
		end
	end
	out
end

"""
	Prediction

The text read on a line: the line's `id`, the `text` and its `characters`, empty when the line could not be read, and
the colour of the ink of each character on the page, `colours`: `:red`, `:black`, or `:struck` for black ink struck
through with a red line, measured word by word (`word_colours`), or `:none` for a space, a word with too little ink to
tell, a page in grey, or a line read without `colours`; `positions`, where each character starts and ends along
the line's baseline, in pixels, as Kraken places it (`step_position`), empty when not known; and `steps`, the number of
steps of the network's output along the line, by which `ink_colours` measures the ink of its words, 0 when not known;
and `decoding`, how the network's output was decoded, and with which lexicon, as `"greedy"`, `""` when not known.
"""
struct Prediction
	id::String
	text::String
	characters::Vector{Character}
	colours::Vector{Symbol}
	positions::Vector{NTuple{2, Int}}
	steps::Int
	decoding::String
end

Prediction(id::AbstractString, text::AbstractString, characters::Vector{Character}, colours::Vector{Symbol},
	positions::Vector{NTuple{2, Int}}, steps::Integer) = Prediction(id, text, characters, colours, positions, steps, "")

Prediction(id::AbstractString, text::AbstractString, characters::Vector{Character}, colours::Vector{Symbol},
	positions::Vector{NTuple{2, Int}}) = Prediction(id, text, characters, colours, positions, 0)

Prediction(id::AbstractString, text::AbstractString, characters::Vector{Character}, colours::Vector{Symbol}) =
	Prediction(id, text, characters, colours, NTuple{2, Int}[])

Prediction(id::AbstractString, text::AbstractString, characters::Vector{Character}) =
	Prediction(id, text, characters, fill(:none, length(characters)))

# A line read, shown by its id and text; its characters, colours and positions are its fields
Base.show(io::IO, prediction::Prediction) = print(io, "Prediction(", repr(prediction.id), ", ", repr(prediction.text), ")")

"""
	line_cut(model, image, line) -> Array{UInt8, 3}

The line `line` of the page `image` cut out as `model` reads it (bands, width, height, the line running along the
width): by default along its baseline within its outline, as Kraken cuts it (`cut_line`).
"""
line_cut(model::AbstractRecogniser, image::Array{UInt8, 3}, line::TextLine) = cut_line(image, line.baseline, line.boundary)

"""The box of the outline of `line` on `image`, cut to the page: x from `x0` to less than `x1`, y from `y0` to less than `y1`, from 0."""
function outline_box(image::Array{UInt8, 3}, line::TextLine)
	xs, ys = first.(line.boundary), last.(line.boundary)
	(clamp(minimum(xs), 0, size(image, 2)), clamp(maximum(xs), 0, size(image, 2)),
		clamp(minimum(ys), 0, size(image, 3)), clamp(maximum(ys), 0, size(image, 3)))
end

"""The pixels of `image` in the box of the outline of `line` ([`outline_box`](@ref)), as TrOCR and PyLaia cut a line."""
function outline_box_cut(image::Array{UInt8, 3}, line::TextLine)
	x0, x1, y0, y1 = outline_box(image, line)
	image[:, x0 + 1:x1, y0 + 1:y1]
end

"""
`line` of `image` cut out (`line_cut`) and prepared for the network of `model`, `(; cut, input)`, or `nothing` where
Kraken emits an empty record: a line without a boundary, one it cannot cut (outside the image, or a baseline shorter
than 5 pixels), and one whose image is empty or of a single shade.
"""
function prepare_line(model::AbstractRecogniser, image::Array{UInt8, 3}, line::TextLine)
	line.boundary === nothing && return nothing
	cut = try
		line_cut(model, image, line)
	catch error
		error isa ArgumentError || rethrow()
		return nothing
	end
	prepared = line_image(model, cut)
	prepared === nothing && return nothing
	x = network_input(model, prepared)
	minimum(x) == maximum(x) && return nothing
	(; cut, input = x)
end

"""
The characters of a line read in display order, as the network reads them, put in logical order, the order of
reading, as Kraken's `rpred` puts them: Kraken's Unicode Bidirectional Algorithm applied to the text read, each
character keeping its columns and confidence, with the base direction `base_direction` (`:L`, `:R`, or `nothing` for
that of the first strong character). The characters are returned as they are when the order does not change them, as
on a line of a left-to-right script alone.
"""
function logical_order(characters::Vector{Character}, base_direction::Union{Nothing, Symbol} = nothing)
	# each code point of the text read, with the character it belongs to
	owners = [k for (k, c) in enumerate(characters) for _ in c.text]
	text = transcription(characters)
	display, order = Bidi.display_map(text, base_direction)
	display == text && order == eachindex(owners) && return characters
	[Character(string(c), characters[owners[i]].first, characters[owners[i]].last, characters[owners[i]].confidence)
		for (c, i) in zip(display, order)]
end

"""
	recognise(model, image, lines; lexicon = :model, language_model = nothing, language_weight = 1.0,
		insertion_bonus = 0.0, reorder = true, base_direction = nothing, colours = true, red_share = 0.5)
		-> Vector{Prediction}
	recognise(model, page::Page; ...) -> Vector{Prediction}
	recognise(model, path; ...) -> Vector{Prediction}

The text of each of `lines` (text lines with their baselines and boundaries) of `image` (bands, width, height), read by
`model`, any `AbstractRecogniser`: each line cut out along its baseline and boundary, prepared for the network
(`line_image`, `network_input`), read by it (`network_output`) and decoded (`decode`); with a model in Kraken's format, as Kraken
reads it, decoded greedily. `lexicon` is a `Lexicon` whose words the reading prefers, decoded by a beam search with it
(`LexiconSearch`) by a model trained with CTC; `:model` or `nothing`, none, as these models hold none.
`language_model` is a `CharacterLanguageModel`, whose probability of each character after those before it on the line
the beam search adds, `language_weight` times its logarithm, and `insertion_bonus` for each character read, as PyLaia
decodes with a language model of characters; `nothing`, none. Each prediction records the decoding. With `reorder`, the line is put in logical order, the order of reading, by Kraken's
Unicode Bidirectional Algorithm, as `kraken ocr` does by default (`--reorder`), which a line of Hebrew, Syriac or
Arabic needs, the network reading it from left to right; a line of a left-to-right script alone is the same in both
orders. `base_direction` is the direction of a line where its characters do not settle it (`--base-dir`): `:L`, `:R`,
or `nothing`, Kraken's `auto`, that of its first strong character. With `colours`, beyond Kraken, each word read on a
page in colour is given the colour of its ink, red (rubrication) or black, or struck for black ink struck through with
a red line (a correction), measured on the line image in colour (`word_colours`), red when at least `red_share` of its
ink is red; with `colours = false`, `ink_colours` measures them afterwards. A line the model cannot read gives an empty
prediction. With a `page` or the `path`
of its ALTO or PAGE file, the lines of that page, on its image. The lines are read on Julia's threads.
"""
function recognise(model::AbstractRecogniser, image::Array{UInt8, 3}, lines::AbstractVector{TextLine}; lexicon = :model,
		language_model = nothing, language_weight::Real = 1.0, insertion_bonus::Real = 0.0, reorder::Bool = true, base_direction::Union{Nothing, Symbol} = nothing, colours::Bool = true, red_share::Real = 0.5)
	base_direction in (nothing, :L, :R) || throw(ArgumentError("base_direction is :L, :R or nothing, not $(repr(base_direction))."))
	0 < red_share <= 1 || throw(ArgumentError("red_share is above 0 and at most 1, not $red_share."))
	search = lexicon_decoding(model, lexicon; language_model, language_weight, insertion_bonus)
	decoding = search === nothing ? "greedy" : search.description
	predictions = Vector{Prediction}(undef, length(lines))
	prepared = Vector{Any}(undef, length(lines))
	Threads.@threads :dynamic for i in eachindex(lines)
		prepared[i] = prepare_line(model, image, lines[i])
	end
	read = findall(!isnothing, prepared)
	# the lines read together, as the model reads several (network_outputs)
	outputs = network_outputs(model, [prepared[i].input for i in read])
	output = Dict(zip(read, outputs))
	Threads.@threads :dynamic for i in eachindex(lines)
		seen = prepared[i] === nothing ? nothing : (; prepared[i].cut, steps = size(output[i], 2))
		characters = seen === nothing ? Character[] : search === nothing ? decode(model, output[i]) : lexicon_beam_search(search, output[i])
		reorder && (characters = logical_order(characters, base_direction))
		inks = colours && seen !== nothing && size(image, 1) == 3 ? word_colours(model, seen.cut, seen.steps, characters; red_share) :
			fill(:none, length(characters))
		positions = seen === nothing ? NTuple{2, Int}[] :
			[(step_position(model, seen.cut, seen.steps, c.first), step_position(model, seen.cut, seen.steps, c.last)) for c in characters]
		predictions[i] = Prediction(lines[i].id, transcription(characters), characters, inks, positions, seen === nothing ? 0 : seen.steps,
			decoding)
	end
	predictions
end

recognise(model::AbstractRecogniser, page::Page; kwargs...) = recognise(model, read_image(page.image), page.lines; kwargs...)

recognise(model::AbstractRecogniser, path::AbstractString; kwargs...) = recognise(model, read_page(path); kwargs...)

"""
	write_predictions(path, page, predictions)

Writes the text read on each line of `page` to the JSON file at `path`: the page's `image`, `width` and `height`, and for
each line its `id`, `baseline` and `boundary` (lists of [x, y] points, the boundary `null` when the file gives none), the
`text` read, the `transcription` the page file gives (empty when none), the `decoding` that read it, and `runs`, the text read cut where the colour
of its ink changes, each run with its `text` and `colour` (`"red"`, `"black"`, `"struck"` for black ink struck through in
red, or `""` for a space or a word whose colour was not told), which together make the `text`.
"""
function write_predictions(path::AbstractString, page::Page, predictions::AbstractVector{Prediction})
	length(predictions) == length(page.lines) || throw(ArgumentError("$(length(predictions)) predictions for $(length(page.lines)) lines"))
	points(v) = v === nothing ? nothing : [[x, y] for (x, y) in v]
	lines = [Dict("id" => l.id, "baseline" => points(l.baseline), "boundary" => points(l.boundary), "text" => p.text, "transcription" => l.text, "decoding" => p.decoding,
		"runs" => colour_runs(p)) for (l, p) in zip(page.lines, predictions)]
	write(path, JSON.json(Dict("image" => page.image, "width" => page.width, "height" => page.height, "lines" => lines)))
	path
end

"""The text of `prediction` cut where the colour of its characters changes: each run its `text` and `colour`."""
function colour_runs(prediction::Prediction)
	runs = Dict{String, String}[]
	for (character, colour) in zip(prediction.characters, prediction.colours)
		name = colour === :none ? "" : String(colour)
		if !isempty(runs) && runs[end]["colour"] == name
			runs[end]["text"] *= character.text
		else
			push!(runs, Dict("text" => character.text, "colour" => name))
		end
	end
	runs
end
