# Tesseract's models and its layout analysis behind Seshat's interface. A model of tessdata_best, Tesseract's most
# accurate models, one for each language and one for each script, reads lines as a recognition model does
# (TesseractRecogniser), in Julia: its network, the preparation of its lines and its beam search with its lexicon are
# ported from Tesseract 5.1.0 (tesseract_lstm.jl, tesseract_beam.jl, tesseract_dict.jl, leptonica.jl) and read a line
# as Tesseract reads it, after any segmentation model. Tesseract's layout analysis, which finds the lines by rules, not
# by a network, finds them as a segmentation model does (TesseractSegmenter), run by Tesseract itself, Tesseract_jll,
# which the extension SeshatTesseractExt calls: Seshat loads it the first time it is needed, when it is installed.

# tessdata_best at the commit its models were packed from into the artifacts of Seshat (download.jl), the same everywhere
const TESSDATA_BEST = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/e12c65a915945e4c28e237a9b52bc4a8f39a0cec"

"""
	TesseractRecogniser

A model of Tesseract that reads lines, run in Julia: the `languages` of its models, each a model of tessdata_best
named as Tesseract names it (`"lat"`, `"deu_latf"`, `"script/Latin"`), read together when there are several, as
`lat+ita`; their `.traineddata` `files`; the `models` read from them (their networks, characters and recoders); and
the lexicon each holds (`lexicons`), the words its reading prefers. Made by [`load_tesseract`](@ref); run by
`recognise`.
"""
struct TesseractRecogniser <: AbstractRecogniser
	languages::Vector{String}
	files::Vector{String}
	models::Vector{TessModel}
	lexicons::Vector{Union{Nothing, TessDict}}
end

function Base.show(io::IO, model::TesseractRecogniser)
	print(io, "TesseractRecogniser(", repr(join(model.languages, '+')), ")")
end

"""
	TesseractSegmenter()

Tesseract's layout analysis, which finds the blocks and lines of a page by rules with parameters, from the tab-stops the
page was set with, not by a network: run by `segment`. Each line has its baseline, as Tesseract finds it, and the box
around it as its boundary; each block of text is a region. Finding lines without a network, it is a yardstick of speed
for the segmentation models more than one of accuracy.
"""
struct TesseractSegmenter <: AbstractSegmenter end

Base.show(io::IO, ::TesseractSegmenter) = print(io, "TesseractSegmenter()")

"""Whether `language` is the name of a model of tessdata_best, as `lat`, `deu_latf` or `script/Latin`."""
tesseract_name(language::AbstractString) = occursin(r"^(script/)?[A-Za-z][A-Za-z_]*$", language)

"""
The artifact of the model of tessdata_best for `language`: `tesseract-lat` for `"lat"`, `tesseract-script-Latin` for
`"script/Latin"`; an error for a name tessdata_best has no model of.
"""
function tesseract_artifact(language::AbstractString)
	tesseract_name(language) || throw(ArgumentError("$(repr(language)) is not the name of a model of tessdata_best, such as \"lat\", \"deu_latf\" or \"script/Latin\"."))
	name = "tesseract-" * replace(language, "/" => "-")
	Pkg.Artifacts.artifact_hash(name, ARTIFACTS_TOML) === nothing &&
		throw(ArgumentError("tessdata_best has no model named $(repr(language)): its names are those of https://github.com/tesseract-ocr/tessdata_best."))
	name
end

"""The file of the model of tessdata_best in its artifact `name`: `lat.traineddata` in `tesseract-lat`, `script/Latin.traineddata` in `tesseract-script-Latin`."""
tesseract_file(name::AbstractString) = replace(chopprefix(name, "tesseract-"), "-" => "/") * ".traineddata"

"""
	tesseract_path(language) -> String

The path of the model of tessdata_best for `language` (`"lat"`, `"script/Latin"`), in its artifact: those of Latin and
English installed with Seshat, the others the first time they are asked for.
"""
tesseract_path(language::AbstractString) = (name = tesseract_artifact(language); joinpath(model_artifact(name), tesseract_file(name)))

"""
	load_tesseract(languages = "eng") -> TesseractRecogniser
	load_tesseract(path::AbstractString) -> TesseractRecogniser

A model of Tesseract that reads lines: the models of tessdata_best for `languages`, one name or several joined by `+`
(`"lat"`, `"lat+ita"`, `"script/Latin"`), from their artifacts ([`tesseract_path`](@ref)); or the model of a `.traineddata` file at `path`.
Each is read into Julia, its network, characters, recoder and lexicon, as Tesseract reads them; a model of Tesseract's
older engine, without an LSTM network, is an error.
"""
function load_tesseract(languages::AbstractString = "eng")
	if endswith(lowercase(languages), ".traineddata")
		isfile(languages) || throw(ArgumentError("There is no file $(languages)."))
		folder, name = dirname(abspath(languages)), splitext(basename(languages))[1]
		# A model of a script lies in the folder script of the models
		names, files = [basename(folder) == "script" ? "script/" * name : name], [abspath(languages)]
	else
		names = String.(strip.(split(languages, '+')))
		any(isempty, names) && throw(ArgumentError("Name a model of tessdata_best, such as \"lat\", or several joined by +."))
		files = tesseract_path.(names)
	end
	models = read_tesseract_model.(files)
	TesseractRecogniser(names, files, models, Union{Nothing, TessDict}[tess_dict(m) for m in models])
end

"""The path of each model of `model`."""
tesseract_files(model::TesseractRecogniser) = model.files

"""
	Lexicon(model::TesseractRecogniser; language = first(model.languages))

The lexicon of the model of tessdata_best for `language` in `model`: its graphs of punctuation, words and numbers as its
file holds them, with which it reads as Tesseract does; its words are those of its graph of words.
"""
function Lexicon(model::TesseractRecogniser; language::AbstractString = first(model.languages))
	k = findfirst(==(language), model.languages)
	k === nothing && throw(ArgumentError("$(model) has no model $(repr(language))."))
	m = model.models[k]
	haskey(m.parts, 19) || throw(ArgumentError("The model $(language) holds no lexicon."))
	Lexicon(TesseractLexicon(String(language), Dict(p => b for (p, b) in m.parts if p in 18:21), m.characters))
end

"""
The parts of a `.traineddata` file, by their number in Tesseract's table of contents (17, the LSTM network; 19, its
lexicon; 21, its characters; 23, its version): the offset and length of each part the file holds.
"""
function tesseract_parts(path::AbstractString)
	open(path) do io
		total = filesize(io)
		count = Int(ltoh(read(io, Int32)))
		0 < count <= 64 || error("$(path) is not a model of Tesseract (.traineddata).")
		offsets = [Int(ltoh(read(io, Int64))) for _ in 1:count]
		parts = Dict{Int, UnitRange{Int}}()
		for (i, offset) in enumerate(offsets)
			offset < 0 && continue
			next = findfirst(>=(0), offsets[i + 1:end])
			stop = next === nothing ? total : offsets[i + next]
			parts[i - 1] = offset:stop - 1
		end
		parts
	end
end

"""
	tesseract_file(parts) -> Vector{UInt8}

A `.traineddata` file holding `parts`, the bytes of each part by its number in Tesseract's table of contents, as
Tesseract writes one (TessdataManager::Serialize): the number of entries (24), the offset of each part, -1 for a part
it lacks, and the parts in their order.
"""
function tesseract_file(parts::AbstractDict{<:Integer, <:AbstractVector{UInt8}})
	count = 24
	all(p -> 0 <= p < count, keys(parts)) || throw(ArgumentError("The parts of a .traineddata file are numbered from 0 to $(count - 1)."))
	io = IOBuffer()
	write(io, htol(Int32(count)))
	offset = 4 + 8 * count
	for p in 0:count - 1
		if haskey(parts, p)
			write(io, htol(Int64(offset)))
			offset += length(parts[p])
		else
			write(io, htol(Int64(-1)))
		end
	end
	for p in 0:count - 1
		haskey(parts, p) && write(io, parts[p])
	end
	take!(io)
end

function tesseract_part(path::AbstractString, range::UnitRange{Int})
	open(path) do io
		seek(io, first(range))
		read(io, length(range))
	end
end

"""
	tesseract_specification(model::TesseractRecogniser) -> Vector of NamedTuple

What the file of each model of `model` says of it, without Tesseract: its `language`, `file` and `bytes`; its
`version`, the string Tesseract writes in it, as `4.00.00alpha:lat:synth20170629`, and its `vgsl`, the VGSL
specification of its network when the version gives it, else `nothing`; whether it holds an LSTM network (`lstm`) and
a `lexicon`, the list of the words its reading prefers; and its `characters`, those its network writes.
"""
function tesseract_specification(model::TesseractRecogniser)
	map(zip(model.languages, tesseract_files(model))) do (language, file)
		parts = tesseract_parts(file)
		version = haskey(parts, 23) ? String(tesseract_part(file, parts[23])) : ""
		vgsl = match(r"(?<spec>\[[^\]]*\])\s*$", version)
		characters = String[]
		if haskey(parts, 21)
			lines = split(String(tesseract_part(file, parts[21])), '\n')
			for line in lines[2:end]
				text = first(split(line, ' '; limit = 2))
				# NULL is the space; Joined and |Broken|0|1 are Tesseract's marks, not characters
				(isempty(text) || text in ("NULL", "Joined", "|Broken|0|1")) || push!(characters, text)
			end
		end
		(language = language, file = file, bytes = filesize(file), version = version,
			vgsl = vgsl === nothing ? nothing : String(vgsl[:spec]), lstm = haskey(parts, 17), lexicon = haskey(parts, 19),
			characters = characters)
	end
end

"""Whether Tesseract_jll is loaded, which runs Tesseract's models and its layout analysis."""
tesseract_loaded() = Base.get_extension(@__MODULE__, :SeshatTesseractExt) !== nothing

const TESSERACT_JLL = Base.PkgId(Base.UUID("efd95c89-babc-5260-8753-618084eaf9d7"), "Tesseract_jll")

# Tesseract_jll, loaded the first time it is needed when the active environment has it, with the extension
# SeshatTesseractExt: it is not a dependency of Seshat, as its builds need older versions of libraries (Libtiff_jll,
# Giflib_jll) than many environments have
function require_tesseract()
	tesseract_loaded() && return
	Base.locate_package(TESSERACT_JLL) === nothing &&
		error("Tesseract runs with Tesseract_jll, which this environment does not have: add it with `import Pkg; Pkg.add(\"Tesseract_jll\")`.")
	Base.require(TESSERACT_JLL)
	tesseract_loaded() || error("Tesseract_jll is loaded, but not Seshat's extension that runs it.")
end

# Run by the extension SeshatTesseractExt, through the C API of libtesseract: Tesseract's layout analysis, and, for
# the checks of the port alone, Tesseract's own reading of a line
function tesseract_segment end
function tesseract_reference end

# ---------------------------------------------------------------------------------------------------------------------
# Reading lines with the models of tessdata_best
# ---------------------------------------------------------------------------------------------------------------------

# Tesseract's padding of a line's box (kImagePadding)
const TESS_PADDING = 4

"""
The box around `line` on a page of `width` by `height` pixels, its boundary's or, without one, its baseline's with a
margin of a third of its length, at most 40 pixels, padded with 4 pixels as Tesseract pads a line's box: (left, top,
right, bottom) as indices of the page's columns and rows, from 1, where the line's points are pixels from 0; or
`nothing` when it is empty.
"""
function tesseract_line_box(line::TextLine, width::Int, height::Int)
	points = line.boundary === nothing ? line.baseline : line.boundary
	isempty(points) && return nothing
	xs, ys = first.(points), last.(points)
	margin = line.boundary === nothing ? min(40, (maximum(xs) - minimum(xs)) ÷ 3) : 0
	left = clamp(minimum(xs) + 1 - TESS_PADDING, 1, width)
	right = clamp(maximum(xs) + 1 + TESS_PADDING, 1, width)
	top = clamp(minimum(ys) + 1 - margin - TESS_PADDING, 1, height)
	bottom = clamp(maximum(ys) + 1 + margin ÷ 3 + TESS_PADDING, 1, height)
	right - left < 2 || bottom - top < 2 ? nothing : (left, top, right, bottom)
end

"""Whether `model` reads vertical text: a model of tessdata_best for it, as `jpn_vert` or `script/HanT_vert`."""
tesseract_vertical(model::TesseractRecogniser) = any(language -> endswith(language, "_vert"), model.languages)

"""
	line_cut(model::TesseractRecogniser, image, line) -> Array{UInt8, 3}

The image of `line` as Tesseract cuts a line out of a page (Tesseract::GetRectImage): the box around its boundary,
padded with 4 pixels, not straightened; a boundary of more than four points, as BLLA draws, with the pixels outside it
made white, so that the lines above and below are left out. For a model of vertical text, a line whose baseline runs
down the page is turned a quarter to the left, its top to the left, as Tesseract turns a block of vertical text. An
`ArgumentError` for a line whose box is empty.
"""
function line_cut(model::TesseractRecogniser, image::Array{UInt8, 3}, line::TextLine)
	_, width, height = size(image)
	bounds = tesseract_line_box(line, width, height)
	bounds === nothing && throw(ArgumentError("The box of line $(line.id) is empty."))
	left, top, right, bottom = bounds
	cut = image[:, left:right, top:bottom]
	if line.boundary !== nothing && length(line.boundary) > 4
		inside = polygon_mask([(x - (left - 1), y - (top - 1)) for (x, y) in line.boundary], size(cut, 2), size(cut, 3))
		for y in axes(cut, 3), x in axes(cut, 2)
			inside[x, y] || (cut[:, x, y] .= 0xff)
		end
	end
	(x1, y1), (x2, y2) = first(line.baseline), last(line.baseline)
	vertical = tesseract_vertical(model) && abs(y2 - y1) > abs(x2 - x1)
	vertical ? reverse(permutedims(cut, (1, 3, 2)); dims = 3) : cut
end

"""
	line_image(model::TesseractRecogniser, cut) -> Matrix{UInt8} or nothing

The line `cut` in grey as Leptonica makes it (width, height), which Tesseract scales to each model's height; `nothing`
for an empty line.
"""
line_image(model::TesseractRecogniser, cut::Array{UInt8, 3}) = (size(cut, 2) == 0 || size(cut, 3) == 0) ? nothing : lept_grey(cut)

"""
	network_input(model::TesseractRecogniser, grey) -> Matrix{UInt8} or nothing

The grey line `grey` scaled to the height of the first model of `model` as Tesseract scales it, or `nothing` for a line
Tesseract does not read; its network takes it as `tess_input` makes it, its shades scaled between its black and white.
"""
function network_input(model::TesseractRecogniser, grey::AbstractMatrix{UInt8})
	prepared = tess_prepare(first(model.models), grey)
	prepared === nothing ? nothing : first(prepared)
end

"""
	network_output(model::TesseractRecogniser, pix) -> Matrix{Float32}

The output of the network of the first model of `model` on the scaled line `pix`, the probability of each of its labels
(rows, in the order of its recoder, the blank at its `null_char`) at each step (columns), read inverted as well when
Tesseract would.
"""
network_output(model::TesseractRecogniser, pix::AbstractMatrix{UInt8}) = first(tess_outputs(first(model.models), Matrix{UInt8}(pix)))

step_position(model::TesseractRecogniser, cut::Array{UInt8, 3}, steps::Integer, step::Integer) = clamp(step - 1, 0, size(cut, 2) - 1)

"""
A word as Tesseract keeps it once it has read a line (a WERD_RES after Tesseract::SearchWords): the word read, the
model that read it, its certainty scaled as Tesseract scales it, whether Tesseract accepts it (Dict::AcceptableResult)
and its box along the line (left, right); `word === nothing` for a line a model could not read.
"""
struct TessResult
	word::Union{Nothing, TessWord}
	language::Int
	certainty::Float32
	accepted::Bool
	left::Int
	right::Int
end

# Tesseract::SearchWords: each word's certainty, the lesser of its own and its spaces', times kCertaintyScale (7), and
# whether the lexicon's Dict::AcceptableResult accepts it
function tess_results(model::TesseractRecogniser, language::Int, words::Vector{TessWord}, dict)
	characters = model.models[language].characters
	map(words) do word
		certainty = min(word.space_certainty, word.certainty) * 7f0
		threshold = -2.5f0
		if tess_valid_word(dict, word.characters) && tess_case_ok(characters, word.characters)
			threshold += max(tess_shortest_alpha_run(characters, word.characters) - 2, 0) * -0.5f0
		end
		accepted = !isempty(word.characters) && certainty > threshold
		left = isempty(word.boxes) ? 32767 : minimum(first, word.boxes)
		right = isempty(word.boxes) ? -32767 : maximum(last, word.boxes)
		TessResult(word, language, certainty, accepted, left, right)
	end
end

# EvaluateWordSpan: the rating and certainty of words first:last, whether one is bad and whether all are of the lexicon
function tess_span(words::Vector{TessResult}, first_::Int, last_::Int)
	rating, certainty, bad, valid = 0f0, 0f0, false, true
	last_ < first_ && return rating, certainty, true, false
	for w in words[first_:last_]
		if w.word === nothing
			bad = true
		else
			rating += w.word.rating
			certainty = min(certainty, w.certainty)
			tess_valid_permuter(w.word.permuter) || (valid = false)
		end
	end
	rating, certainty, bad, valid
end

"""
SelectBestWords: the words of `best` and `new`, two readings of a line, taken span by span (words that overlap along the
line), each span from the reading whose words are surer and better rated, or of the lexicon where the other's are
not (classify_max_rating_ratio 1.5, classify_max_certainty_margin 5.5). Returns the words and how many more spans the
new reading gave than the best.
"""
function tess_select(new::Vector{TessResult}, best::Vector{TessResult})
	out = TessResult[]
	b, n = 1, 1
	from_new = from_best = 0
	gap(words, i) = i <= length(words) ? (words[i].right, i + 1 <= length(words) ? words[i + 1].left : typemax(Int32)) :
		(-typemax(Int32), typemax(Int32))
	while b <= length(best) || n <= length(new)
		start_b, start_n = b, n
		while b <= length(best) || n <= length(new)
			b_right, next_b_left = gap(best, b)
			n_right, next_n_left = gap(new, n)
			max(b_right, n_right) < min(next_b_left, next_n_left) && break
			if (b_right < n_right && b <= length(best)) || n > length(new)
				b += 1
			else
				n += 1
			end
		end
		end_b = b <= length(best) ? b : b - 1
		end_n = n <= length(new) ? n : n - 1
		b_rating, b_certainty, b_bad, b_valid = tess_span(best, start_b, end_b)
		n_rating, n_certainty, n_bad, n_valid = tess_span(new, start_n, end_n)
		if !n_bad && (b_bad || (n_certainty > b_certainty && n_rating < b_rating) ||
		   (!b_valid && n_valid && n_rating < b_rating * 1.5 && n_certainty > b_certainty - 5.5))
			append!(out, new[start_n:end_n])
			from_new += end_n - start_n + 1
		elseif !b_bad
			append!(out, best[start_b:end_b])
			from_best += end_b - start_b + 1
		end
		b, n = end_b + 1, end_n + 1
	end
	out, from_new - from_best
end

"""
The words of a line read by the models of `model` (Tesseract::classify_word_and_language): first by the model that read
the line before (`recent`), then, unless Tesseract accepts all its words, by the first model and the others in turn,
each reading's words kept span by span where they are better. Returns the words and the model to read the next line
with first.
"""
function tess_choose(readings::Vector{Vector{TessResult}}, recent::Int, whole::Tuple{Int, Int})
	fallback(k) = isempty(readings[k]) ? [TessResult(nothing, k, 0f0, false, whole...)] : readings[k]
	acceptable(words) = all(w -> w.word !== nothing && w.accepted, words)
	best, _ = tess_select(fallback(recent), TessResult[])
	best_language = recent
	if !acceptable(best)
		if recent != 1
			best, gained = tess_select(fallback(1), best)
			gained > 0 && (best_language = 1)
		end
		for k in 2:length(readings)
			acceptable(best) && break
			k == recent && continue
			best, gained = tess_select(fallback(k), best)
			gained > 0 && (best_language = k)
		end
	end
	best, best_language
end

"""
Whether `c` is written without spaces between words: the kanji (Han), hiragana and katakana of Chinese and Japanese,
their punctuation and full-width forms; not Korean, whose words are parted by spaces.
"""
unspaced(c::Char) = '　' <= c <= 'ヿ' || '㐀' <= c <= '䶿' || '一' <= c <= '鿿' ||
	'豈' <= c <= '﫿' || '＀' <= c <= '￯' || '\U20000' <= c <= '\U3134f'

"""
The characters of the words of a line: each character with its confidence, Tesseract's 100 + 5 × its certainty,
between 0 and 100, as a fraction, and the columns of the line its box spans, from 1; a space between words but between
two characters of Chinese or Japanese, with the confidence of the character after it.
"""
function tess_characters(model::TesseractRecogniser, words::Vector{TessResult})
	characters = Character[]
	for result in words
		result.word === nothing && continue
		word = result.word
		texts = model.models[result.language].characters
		for (i, id) in enumerate(word.characters)
			text = texts[id + 1].text
			left, right = i <= length(word.boxes) ? word.boxes[i] : (result.left, result.right)
			confidence = Float32(clamp(100f0 + 5f0 * word.certainties[i], 0f0, 100f0) / 100)
			if i == 1 && !isempty(characters) && !isempty(text) &&
			   !(unspaced(last(characters[end].text)) && unspaced(first(text)))
				push!(characters, Character(" ", left + 1, left + 1, confidence))
			end
			push!(characters, Character(text, left + 1, max(right, left + 1), confidence))
		end
	end
	characters
end

"""
The lexicons the models of `model` read with (`lexicon`: `:model`, `nothing` or a `Lexicon`), and a description of the
decoding for the predictions: Tesseract's beam search, and the lexicon with its count of words and those its
characters could not write.
"""
function tesseract_lexicons(model::TesseractRecogniser, lexicon)
	lexicon === :model && return model.lexicons, model.lexicons[1] === nothing ? "Tesseract's beam search, without a lexicon" :
		"Tesseract's beam search, with the lexicon of $(join(model.languages, '+'))"
	lexicon === nothing && return Union{Nothing, TessDict}[nothing for _ in model.models], "Tesseract's beam search, without a lexicon"
	lexicon isa Lexicon || throw(ArgumentError("lexicon is :model, nothing or a Lexicon, not $(repr(lexicon))."))
	built = [tess_dict(m, language, lexicon) for (m, language) in zip(model.models, model.languages)]
	left_out = maximum(last, built)
	description = "Tesseract's beam search, with the lexicon $(lexicon.name) ($(length(lexicon_words(lexicon))) words" *
		(left_out > 0 ? ", $(left_out) its characters cannot write)" : ")")
	Union{Nothing, TessDict}[first(b) for b in built], description
end

"""
The words model `k` of `model` reads on the grey line `grey`: the line scaled to the height of its network, read by
it (inverted too when it is unsure), and decoded by Tesseract's beam search with the lexicon `dict` (or none, `nothing`),
a word outside it counted `ratio` times.
"""
function tess_read_line(model::TesseractRecogniser, k::Int, grey::AbstractMatrix{UInt8}, dict; ratio::Real = 2.25)
	m = model.models[k]
	prepared = tess_prepare(m, grey)
	prepared === nothing && return TessResult[]
	pix, factor = prepared
	output, _, _ = tess_outputs(m, pix)
	search = TessBeamSearch(m, dict)
	tess_decode!(search, output; dict_ratio = Float64(ratio))
	tess_results(model, k, tess_words(search, Float32(tess_x_scale(m.network)) / factor), dict)
end

"""
	recognise(model::TesseractRecogniser, image, lines; lexicon = :model, ratio = 2.25, reorder = true,
		base_direction = nothing, colours = true, red_share = 0.5) -> Vector{Prediction}

The text each of `lines` of `image` reads, as Tesseract reads a line, in Julia: each line cut out as Tesseract cuts it
(`line_cut`), in grey, scaled to the height of each model's network, read by it, and read again inverted if it is unsure
of it, then decoded by Tesseract's beam search, with the lexicon `lexicon`: `:model`, the words of each model of
tessdata_best; `nothing`, none; or a `Lexicon`, its words, written in each model's characters. A word outside the
lexicon is counted `ratio` times, at least 1: Tesseract's 2.25 by default, the constant kDictRatio that its
LSTMRecognizer gives its beam search, which Tesseract itself does not let be changed. With several models
(`lat+ita`), each line is read by the model that read the line before it and, unless Tesseract accepts all its words,
by the others, keeping the better words of each, as Tesseract does. Each character has its confidence, and for `first`
and `last` the columns of the line image it spans; a space parts the words but two characters of Chinese or Japanese.
`reorder`, `base_direction`, `colours` and `red_share` are those of `recognise`. A line the models cannot read gives an
empty prediction. The lines are read on Julia's threads. The network's sums are taken as Seshat's other models take
them, through the matrix library of the session (Accelerate on macOS, oneMKL on Intel and AMD processors, else OpenBLAS), each
layer's rows on Julia's threads.
"""
function recognise(model::TesseractRecogniser, image::Array{UInt8, 3}, lines::AbstractVector{TextLine}; lexicon = :model,
		ratio::Real = 2.25, reorder::Bool = true, base_direction::Union{Nothing, Symbol} = nothing, colours::Bool = true, red_share::Real = 0.5)
	base_direction in (nothing, :L, :R) || throw(ArgumentError("base_direction is :L, :R or nothing, not $(repr(base_direction))."))
	0 < red_share <= 1 || throw(ArgumentError("red_share is above 0 and at most 1, not $red_share."))
	ratio >= 1 || throw(ArgumentError("ratio is at least 1, not $(ratio)."))
	dicts, decoding = tesseract_lexicons(model, lexicon)
	(ratio == 2.25 || dicts[1] === nothing) || (decoding *= ", ratio $(Float64(ratio))")
	count = length(model.models)
	cuts = Vector{Union{Nothing, Array{UInt8, 3}}}(undef, length(lines))
	readings = Matrix{Vector{TessResult}}(undef, count, length(lines))
	Threads.@threads :dynamic for i in eachindex(lines)
		cut = try
			line_cut(model, image, lines[i])
		catch error
			error isa ArgumentError || rethrow()
			nothing
		end
		grey = cut === nothing ? nothing : line_image(model, cut)
		cuts[i] = grey === nothing ? nothing : cut
		for k in 1:count
			readings[k, i] = grey === nothing ? TessResult[] : tess_read_line(model, k, grey, dicts[k]; ratio)
		end
	end
	# The words of each line, in the order of the lines, as the model that read a line is tried first on the next
	chosen = Vector{Vector{TessResult}}(undef, length(lines))
	recent = 1
	for i in eachindex(lines)
		if cuts[i] === nothing
			chosen[i] = TessResult[]
		elseif count == 1
			chosen[i] = readings[1, i]
		else
			chosen[i], recent = tess_choose(readings[:, i], recent, (0, size(cuts[i], 2)))
		end
	end
	predictions = Vector{Prediction}(undef, length(lines))
	Threads.@threads :dynamic for i in eachindex(lines)
		cut = cuts[i]
		characters = cut === nothing ? Character[] : tess_characters(model, chosen[i])
		reorder && (characters = logical_order(characters, base_direction))
		steps = cut === nothing ? 0 : size(cut, 2)
		inks = colours && cut !== nothing && size(image, 1) == 3 ? word_colours(model, cut, steps, characters; red_share) :
			fill(:none, length(characters))
		positions = cut === nothing ? NTuple{2, Int}[] :
			[(step_position(model, cut, steps, c.first), step_position(model, cut, steps, c.last)) for c in characters]
		predictions[i] = Prediction(lines[i].id, transcription(characters), characters, inks, positions, steps, decoding)
	end
	predictions
end

recognise(model::TesseractRecogniser, page::Page; kwargs...) = recognise(model, read_image(page.image), page.lines; kwargs...)

recognise(model::TesseractRecogniser, path::AbstractString; kwargs...) = recognise(model, read_page(path); kwargs...)

# Tesseract reads with its own lexicon, in its own beam search over its recoder's codes: no Reading to give views of
read_outputs(model::TesseractRecogniser, image::Array{UInt8, 3}, lines::AbstractVector{TextLine}; kwargs...) =
	throw(ArgumentError("Tesseract reads with the lexicon of its model, in its own beam search: recognise(model, image, lines; lexicon) gives its views, with its lexicon (:model), another, or none (nothing)."))

"""
	segment(model::TesseractSegmenter, image; path = "") -> Segmentation

The lines and blocks of text Tesseract's layout analysis finds on the page `image`, in its reading order: each line
with its baseline and its box as its boundary, of the kind `"default"`, and each block of text a region of its kind
(`"text"`, `"heading"`, `"caption"`...).
"""
function segment(model::TesseractSegmenter, image::Array{UInt8, 3}; path::AbstractString = "", kwargs...)
	require_tesseract()
	Base.invokelatest(tesseract_segment, model, image; path)
end
