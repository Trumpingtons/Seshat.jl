# Tesseract run for Seshat, through the C API of libtesseract, which Tesseract_jll builds: its layout analysis alone,
# which finds the blocks and lines of a page (TessBaseAPIAnalyseLayout, with no model loaded); and, for the checks of
# Seshat's port of its models alone, its own reading of line images, each as a raw line (13). Seshat reads lines with
# the models of tessdata_best in Julia.
module SeshatTesseractExt

using Seshat: Seshat, TesseractSegmenter, TextLine, Region, Segmentation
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
	tesseract_reference(datapath, languages, lines; user_words = "") -> Vector

Tesseract's own reading of `lines`, grey line images (width, height), for the checks of Seshat's port of its models:
each read by Tesseract_jll with its models of `languages` (`"lat"`, `"lat+ita"`) in `datapath` as a raw line (page
segmentation mode 13, given to every language), with the words of the file `user_words` added to its lexicon if
given. For each line, its words,
each its text and the text and confidence (0 to 100) of each of its characters.
"""
function Seshat.tesseract_reference(datapath::AbstractString, languages::AbstractString, lines::AbstractVector;
		user_words::AbstractString = "")
	with_api() do api
		# Each language reads the whole line: the mode given to Init4 reaches the other languages too, which
		# TessBaseAPISetPageSegMode does not
		names, values = ["tessedit_pageseg_mode"], ["13"]
		isempty(user_words) || (push!(names, "user_words_file"); push!(values, user_words))
		started = GC.@preserve names values begin
			name_pointers, value_pointers = pointer.(names), pointer.(values)
			@ccall libtesseract.TessBaseAPIInit4(api::Ptr{Cvoid}, datapath::Cstring, languages::Cstring, 1::Cint,
				C_NULL::Ptr{Ptr{UInt8}}, 0::Cint, name_pointers::Ptr{Ptr{UInt8}}, value_pointers::Ptr{Ptr{UInt8}},
				length(names)::Csize_t, 0::Cint)::Cint
		end
		started == 0 || error("Tesseract could not load $(languages) from $(datapath).")
		@ccall libtesseract.TessBaseAPISetPageSegMode(api::Ptr{Cvoid}, 13::Cint)::Cvoid
		map(lines) do grey
			image = reshape(Matrix{UInt8}(grey), 1, size(grey)...)
			words = Tuple{String, Vector{Tuple{String, Float32}}}[]
			GC.@preserve image begin
				set_image(api, image)
				(@ccall libtesseract.TessBaseAPIRecognize(api::Ptr{Cvoid}, C_NULL::Ptr{Cvoid})::Cint) == 0 || return words
				iterator = @ccall libtesseract.TessBaseAPIGetIterator(api::Ptr{Cvoid})::Ptr{Cvoid}
				iterator == C_NULL && return words
				page = @ccall libtesseract.TessResultIteratorGetPageIterator(iterator::Ptr{Cvoid})::Ptr{Cvoid}
				try
					while true
						text = @ccall libtesseract.TessResultIteratorGetUTF8Text(iterator::Ptr{Cvoid}, SYMBOL::Cint)::Ptr{UInt8}
						if text != C_NULL
							symbol = unsafe_string(text)
							@ccall libtesseract.TessDeleteText(text::Ptr{UInt8})::Cvoid
							confidence = @ccall libtesseract.TessResultIteratorConfidence(iterator::Ptr{Cvoid}, SYMBOL::Cint)::Cfloat
							(isempty(words) || at_beginning(page, WORD)) && push!(words, ("", Tuple{String, Float32}[]))
							push!(words[end][2], (symbol, Float32(confidence)))
							words[end] = (words[end][1] * symbol, words[end][2])
						end
						(@ccall libtesseract.TessResultIteratorNext(iterator::Ptr{Cvoid}, SYMBOL::Cint)::Cint) != 0 || break
					end
				finally
					@ccall libtesseract.TessResultIteratorDelete(iterator::Ptr{Cvoid})::Cvoid
				end
			end
			words
		end
	end
end

end
