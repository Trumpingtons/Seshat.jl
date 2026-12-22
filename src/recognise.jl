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
	recognise(model, image, lines; lexicon = :model, ratio = 2.25, language_model = nothing, language_weight = 1.0,
		insertion_bonus = 0.0, reorder = true, base_direction = nothing, colours = true, red_share = 0.5,
		words = reads_words(model)) -> Vector{Prediction}
	recognise(model, page::Page; ...) -> Vector{Prediction}
	recognise(model, path; ...) -> Vector{Prediction}

The text of each of `lines` (text lines with their baselines and boundaries) of `image` (bands, width, height), read by
`model`, any `AbstractRecogniser`: each line cut out along its baseline and boundary, prepared for the network
(`line_image`, `network_input`), read by it (`network_output`) and decoded (`decode`); with a model in Kraken's format, as Kraken
reads it, decoded greedily. `lexicon` is a `Lexicon` whose words the reading prefers, decoded by a beam search with it
(`LexiconSearch`) by a model trained with CTC; `:model` or `nothing`, none, as these models hold none. `ratio`, at
least 1, is how many times a word outside the lexicon is counted, as in [`apply_lexicon`](@ref): Tesseract's 2.25 by
default, 1 not preferring the lexicon, more preferring it more.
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
prediction. With `words`, beyond Kraken, each line is cut into its words ([`line_words`](@ref)), each word read on its
own and the words of each line joined by spaces into its prediction ([`join_words`](@ref)), as a model trained on
images of single words needs, by default for such a model ([`reads_words`](@ref)), as Gujarati OCR. With a `page` or the `path`
of its ALTO or PAGE file, the lines of that page, on its image. The lines are read on Julia's threads.
"""
function recognise(model::AbstractRecogniser, image::Array{UInt8, 3}, lines::AbstractVector{TextLine}; lexicon = :model,
		ratio::Real = 2.25, language_model = nothing, language_weight::Real = 1.0, insertion_bonus::Real = 0.0, reorder::Bool = true, base_direction::Union{Nothing, Symbol} = nothing, colours::Bool = true, red_share::Real = 0.5,
		words::Bool = reads_words(model))
	if words
		pieces = [line_words(image, line; right_to_left = base_direction == :R) for line in lines]
		read = recognise(model, image, reduce(vcat, pieces; init = TextLine[]); lexicon, ratio, language_model, language_weight, insertion_bonus,
			reorder, base_direction, colours, red_share, words = false)
		return join_words(read, image, lines, pieces)
	end
	# the decoding settled before the lines are read, so that a lexicon a model cannot take stops it at once
	search = lexicon_decoding(model, lexicon; language_model, language_weight, insertion_bonus, ratio)
	reading_view(read_outputs(model, image, lines; reorder, base_direction, colours, red_share), search)
end

recognise(model::AbstractRecogniser, page::Page; kwargs...) = recognise(model, read_image(page.image), page.lines; kwargs...)

recognise(model::AbstractRecogniser, path::AbstractString; kwargs...) = recognise(model, read_page(path); kwargs...)

"""
	Reading

What a recognition model read on the lines of a page, before its outputs are decoded into text: the `model`, each
line's `id`, its image as the model cut it (`cuts`, by which the colour of its ink is measured) and the network's output
(`outputs`: for a model trained with CTC, the probability of each of its labels at each step of the line, the blank
first), `nothing` for a line the model cannot read; and how its text is written: in logical order (`reorder`, with
`base_direction`), with the colours of its ink (`colours`, with `red_share`). Made by [`read_outputs`](@ref). Each view
of its text is decoded from it without the page being read again: without language context by `recognise(reading)`,
with a lexicon by [`apply_lexicon`](@ref), with a language model of characters by [`apply_language_model`](@ref), any
number of each, or with both at once by `recognise(reading; lexicon, language_model)`.
"""
struct Reading{M <: AbstractRecogniser}
	model::M
	ids::Vector{String}
	cuts::Vector{Union{Nothing, Array{UInt8, 3}}}
	outputs::Vector{Any}
	reorder::Bool
	base_direction::Union{Nothing, Symbol}
	colours::Bool
	red_share::Float64
end

Base.show(io::IO, reading::Reading) = print(io, "Reading(", nameof(typeof(reading.model)), ", ", length(reading.ids), " lines, ",
	count(!isnothing, reading.outputs), " read)")

"""
	read_outputs(model, image, lines; reorder = true, base_direction = nothing, colours = true, red_share = 0.5) -> Reading
	read_outputs(model, page::Page; ...) -> Reading
	read_outputs(model, path; ...) -> Reading

The recognition phase of [`recognise`](@ref) alone: each of `lines` of `image` cut out, prepared for the network of
`model` and read by it, its output kept undecoded in a [`Reading`](@ref), from which `recognise(reading)`,
[`apply_lexicon`](@ref) and [`apply_language_model`](@ref) decode views of the text. `reorder`, `base_direction`,
`colours` and `red_share` are those of `recognise`, for every view. The lines are read on Julia's threads.
"""
function read_outputs(model::AbstractRecogniser, image::Array{UInt8, 3}, lines::AbstractVector{TextLine}; reorder::Bool = true,
		base_direction::Union{Nothing, Symbol} = nothing, colours::Bool = true, red_share::Real = 0.5)
	base_direction in (nothing, :L, :R) || throw(ArgumentError("base_direction is :L, :R or nothing, not $(repr(base_direction))."))
	0 < red_share <= 1 || throw(ArgumentError("red_share is above 0 and at most 1, not $red_share."))
	prepared = Vector{Any}(undef, length(lines))
	Threads.@threads :dynamic for i in eachindex(lines)
		prepared[i] = prepare_line(model, image, lines[i])
	end
	read = findall(!isnothing, prepared)
	# the lines read together, as the model reads several (network_outputs)
	outputs = Vector{Any}(nothing, length(lines))
	outputs[read] = network_outputs(model, [prepared[i].input for i in read])
	cuts = Union{Nothing, Array{UInt8, 3}}[p === nothing ? nothing : p.cut for p in prepared]
	# the colours of the ink are measured on a page in colour only
	Reading(model, [line.id for line in lines], cuts, outputs, reorder, base_direction, colours && size(image, 1) == 3, Float64(red_share))
end

read_outputs(model::AbstractRecogniser, page::Page; kwargs...) = read_outputs(model, read_image(page.image), page.lines; kwargs...)

read_outputs(model::AbstractRecogniser, path::AbstractString; kwargs...) = read_outputs(model, read_page(path); kwargs...)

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
