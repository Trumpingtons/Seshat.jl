# Tesseract run for Seshat, through the C API of libtesseract, which Tesseract_jll builds: its layout analysis alone,
# which finds the blocks and lines of a page (TessBaseAPIAnalyseLayout, with no model loaded), and its LSTM models,
# each line read alone in the page segmentation mode of the model (7, a single line; 13, a raw line), or, for a model
# of vertical text, as a single block of vertical text (5).
module SeshatTesseractExt

using Seshat: Seshat, TesseractRecogniser, TesseractSegmenter, TextLine, Region, Segmentation, Prediction, Character
using Tesseract_jll: libtesseract

# The levels of Tesseract's page iterators (PageIteratorLevel)
const BLOCK = Cint(0)
const TEXTLINE = Cint(2)
const WORD = Cint(3)
const SYMBOL = Cint(4)

# The kinds of block of text Tesseract finds (PolyBlockType), as regions name them; the other kinds are images, rules
# and noise, whose lines are left out
const BLOCK_KINDS = Dict(1 => "text", 2 => "heading", 3 => "pullout", 4 => "equation", 5 => "equation", 6 => "table",
	7 => "vertical", 8 => "caption")

"""A handle of Tesseract's API, deleted when `f` returns."""
function with_api(f)
	api = @ccall libtesseract.TessBaseAPICreate()::Ptr{Cvoid}
	api == C_NULL && error("Tesseract could not be started.")
	try
		f(api)
	finally
		@ccall libtesseract.TessBaseAPIEnd(api::Ptr{Cvoid})::Cvoid
		@ccall libtesseract.TessBaseAPIDelete(api::Ptr{Cvoid})::Cvoid
	end
end

"""Gives Tesseract the image `image` (bands, width, height), kept by the caller while Tesseract reads it."""
function set_image(api::Ptr{Cvoid}, image::Array{UInt8, 3})
	bands, width, height = size(image)
	@ccall libtesseract.TessBaseAPISetImage(api::Ptr{Cvoid}, image::Ptr{UInt8}, width::Cint, height::Cint, bands::Cint,
		(bands * width)::Cint)::Cvoid
	# A page whose resolution is not known is taken as of 300 dots per inch, as most scans are
	@ccall libtesseract.TessBaseAPISetSourceResolution(api::Ptr{Cvoid}, 300::Cint)::Cvoid
end

function box(iterator::Ptr{Cvoid}, level::Cint)
	left, top, right, bottom = Ref{Cint}(0), Ref{Cint}(0), Ref{Cint}(0), Ref{Cint}(0)
	found = @ccall libtesseract.TessPageIteratorBoundingBox(iterator::Ptr{Cvoid}, level::Cint, left::Ref{Cint}, top::Ref{Cint},
		right::Ref{Cint}, bottom::Ref{Cint})::Cint
	found == 0 ? nothing : (Int(left[]), Int(top[]), Int(right[]), Int(bottom[]))
end

at_beginning(iterator::Ptr{Cvoid}, level::Cint) =
	(@ccall libtesseract.TessPageIteratorIsAtBeginningOf(iterator::Ptr{Cvoid}, level::Cint)::Cint) != 0

function baseline(iterator::Ptr{Cvoid}, level::Cint)
	x1, y1, x2, y2 = Ref{Cint}(0), Ref{Cint}(0), Ref{Cint}(0), Ref{Cint}(0)
	found = @ccall libtesseract.TessPageIteratorBaseline(iterator::Ptr{Cvoid}, level::Cint, x1::Ref{Cint}, y1::Ref{Cint},
		x2::Ref{Cint}, y2::Ref{Cint})::Cint
	found == 0 ? nothing : ((Int(x1[]), Int(y1[])), (Int(x2[]), Int(y2[])))
end

next!(iterator::Ptr{Cvoid}, level::Cint) = (@ccall libtesseract.TessPageIteratorNext(iterator::Ptr{Cvoid}, level::Cint)::Cint) != 0

function Seshat.tesseract_segment(::TesseractSegmenter, image::Array{UInt8, 3}; path::AbstractString = "")
	_, width, height = size(image)
	lines, kinds, regions, line_regions = TextLine[], String[], Region[], Vector{Int}[]
	with_api() do api
		@ccall libtesseract.TessBaseAPIInitForAnalysePage(api::Ptr{Cvoid})::Cvoid
		# 3: the page's layout found in full, its columns and blocks, without orientation and script detection
		@ccall libtesseract.TessBaseAPISetPageSegMode(api::Ptr{Cvoid}, 3::Cint)::Cvoid
		GC.@preserve image begin
			set_image(api, image)
			iterator = @ccall libtesseract.TessBaseAPIAnalyseLayout(api::Ptr{Cvoid})::Ptr{Cvoid}
			iterator == C_NULL && return
			try
				kind = nothing
				while true
					if at_beginning(iterator, BLOCK)
						kind = get(BLOCK_KINDS, Int(@ccall libtesseract.TessPageIteratorBlockType(iterator::Ptr{Cvoid})::Cint), nothing)
						block = box(iterator, BLOCK)
						if kind !== nothing && block !== nothing
							left, top, right, bottom = block
							push!(regions, Region("region_$(length(regions) + 1)", kind, [(left, top), (right, top), (right, bottom), (left, bottom)]))
						end
					end
					line, line_base = box(iterator, TEXTLINE), baseline(iterator, TEXTLINE)
					if kind !== nothing && line !== nothing && line_base !== nothing
						left, top, right, bottom = line
						# The baseline, from the line's left edge to its right, kept within its box
						(x1, y1), (x2, y2) = line_base
						slope = x2 == x1 ? 0.0 : (y2 - y1) / (x2 - x1)
						at(x) = clamp(round(Int, y1 + slope * (x - x1)), top, bottom)
						push!(lines, TextLine("line_$(length(lines) + 1)", [(left, at(left)), (right, at(right))],
							[(left, top), (right, top), (right, bottom), (left, bottom)], ""))
						push!(kinds, "default")
						push!(line_regions, [length(regions)])
					end
					next!(iterator, TEXTLINE) || break
				end
			finally
				@ccall libtesseract.TessPageIteratorDelete(iterator::Ptr{Cvoid})::Cvoid
			end
		end
	end
	Segmentation(path, width, height, lines, kinds, regions, line_regions)
end

"""
The box around `line` on a page of `width` by `height` pixels, its boundary's or, without one, its baseline's with a
margin of a third of its length, at most 40 pixels: (left, top, right, bottom) as indices of the page's columns and
rows, from 1, where the line's points are pixels from 0; or `nothing` when it is empty.
"""
function line_box(line::TextLine, width::Int, height::Int)
	points = line.boundary === nothing ? line.baseline : line.boundary
	isempty(points) && return nothing
	xs, ys = first.(points), last.(points)
	margin = line.boundary === nothing ? min(40, (maximum(xs) - minimum(xs)) ÷ 3) : 0
	left, right = clamp(minimum(xs) + 1, 1, width), clamp(maximum(xs) + 1, 1, width)
	top, bottom = clamp(minimum(ys) + 1 - margin, 1, height), clamp(maximum(ys) + 1 + margin ÷ 3, 1, height)
	right - left < 2 || bottom - top < 2 ? nothing : (left, top, right, bottom)
end

"""
Whether `c` is written without spaces between words: the kanji (Han), hiragana and katakana of Chinese and Japanese,
their punctuation and full-width forms; not Korean, whose words are parted by spaces.
"""
unspaced(c::Char) = '\u3000' <= c <= '\u30ff' || '\u3400' <= c <= '\u4dbf' || '\u4e00' <= c <= '\u9fff' ||
	'\uf900' <= c <= '\ufaff' || '\uff00' <= c <= '\uffef' || '\U20000' <= c <= '\U3134f'

"""
The characters Tesseract read in its last recognition, a space between words but between two characters of Chinese or
Japanese, each with its confidence and where it starts and ends along the line: its columns, or its rows on a line
read from top to bottom (`vertical`).
"""
function read_characters(api::Ptr{Cvoid}; vertical::Bool = false)
	characters = Character[]
	iterator = @ccall libtesseract.TessBaseAPIGetIterator(api::Ptr{Cvoid})::Ptr{Cvoid}
	iterator == C_NULL && return characters
	page = @ccall libtesseract.TessResultIteratorGetPageIterator(iterator::Ptr{Cvoid})::Ptr{Cvoid}
	try
		while true
			text = @ccall libtesseract.TessResultIteratorGetUTF8Text(iterator::Ptr{Cvoid}, SYMBOL::Cint)::Ptr{UInt8}
			if text != C_NULL
				symbol = unsafe_string(text)
				@ccall libtesseract.TessDeleteText(text::Ptr{UInt8})::Cvoid
				confidence = Float32((@ccall libtesseract.TessResultIteratorConfidence(iterator::Ptr{Cvoid}, SYMBOL::Cint)::Cfloat) / 100)
				left, top, right, bottom = something(box(page, SYMBOL), (0, 0, 0, 0))
				start, stop = vertical ? (top, bottom) : (left, right)
				spaced = isempty(characters) || isempty(symbol) || !(unspaced(last(characters[end].text)) && unspaced(first(symbol)))
				at_beginning(page, WORD) && !isempty(characters) && spaced && push!(characters, Character(" ", start, start, confidence))
				push!(characters, Character(symbol, start, stop, confidence))
			end
			(@ccall libtesseract.TessResultIteratorNext(iterator::Ptr{Cvoid}, SYMBOL::Cint)::Cint) != 0 || break
		end
	finally
		@ccall libtesseract.TessResultIteratorDelete(iterator::Ptr{Cvoid})::Cvoid
	end
	characters
end

"""The predictions of `lines` with indices `range`, read by a Tesseract of its own, which cannot be shared between threads."""
function read_lines(model::TesseractRecogniser, image::Array{UInt8, 3}, lines::AbstractVector{TextLine}, range)
	_, width, height = size(image)
	with_api() do api
		started = @ccall libtesseract.TessBaseAPIInit3(api::Ptr{Cvoid}, model.datapath::Cstring, join(model.languages, '+')::Cstring)::Cint
		started == 0 || error("Tesseract could not load $(join(model.languages, '+')) from $(model.datapath).")
		# A model of vertical text (jpn_vert, chi_tra_vert...) reads a line whose baseline runs down the page as a single
		# block of vertical text (5)
		reads_vertical = any(language -> endswith(language, "_vert"), model.languages)
		map(range) do i
			line = lines[i]
			bounds = line_box(line, width, height)
			bounds === nothing && return Prediction(line.id, "", Character[])
			left, top, right, bottom = bounds
			(x1, y1), (x2, y2) = first(line.baseline), last(line.baseline)
			vertical = reads_vertical && y2 - y1 > abs(x2 - x1)
			@ccall libtesseract.TessBaseAPISetPageSegMode(api::Ptr{Cvoid}, (vertical ? 5 : model.page_segmentation)::Cint)::Cvoid
			# Cut out with a margin of white around it, a quarter of the line's thickness and at least 10 pixels, as
			# Tesseract reads text best with paper around it
			margin = max(10, min(right - left + 1, bottom - top + 1) ÷ 4)
			cut = fill(0xff, size(image, 1), right - left + 1 + 2margin, bottom - top + 1 + 2margin)
			cut[:, margin + 1:end - margin, margin + 1:end - margin] .= @view image[:, left:right, top:bottom]
			characters = GC.@preserve cut begin
				set_image(api, cut)
				(@ccall libtesseract.TessBaseAPIRecognize(api::Ptr{Cvoid}, C_NULL::Ptr{Cvoid})::Cint) == 0 ? read_characters(api; vertical) : Character[]
			end
			# Where each character lies, in the box without the margin
			characters = [Character(c.text, c.first - margin, c.last - margin, c.confidence) for c in characters]
			Prediction(line.id, join(c.text for c in characters), characters)
		end
	end
end

function Seshat.tesseract_recognise(model::TesseractRecogniser, image::Array{UInt8, 3}, lines::AbstractVector{TextLine})
	isempty(lines) && return Prediction[]
	# The lines shared among Julia's threads, each part read by a Tesseract of its own
	parts = collect(Iterators.partition(eachindex(lines), cld(length(lines), Threads.nthreads())))
	tasks = [Threads.@spawn read_lines(model, image, lines, part) for part in parts]
	reduce(vcat, fetch.(tasks))
end

end
