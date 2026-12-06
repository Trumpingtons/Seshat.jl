# The text read on the pages of a document in hOCR (version 1.2): one HTML file, a `div` to a page with its image and
# size, a `span` to a line with its box and baseline, and a `span` to a word with its box and confidence, as Kraken and
# Tesseract write it; a word in red ink is red, one struck through in red struck through.

"""The box `(x0, y0, x1, y1)` of a line: that of its outline, or of its baseline when it has none."""
function line_box(line::TextLine)
	x0, y0, x1, y1 = max_bbox([something(line.boundary, line.baseline)])
	(x0, y0, x1, y1)
end

"""
The baseline of `line` as hOCR gives it, `slope offset`: the straight line through its first and last points, its offset
the height of the baseline at the left of the box `box`, from the box's bottom (negative above it).
"""
function hocr_baseline(line::TextLine, box)
	(x0, _, _, y1) = box
	first, last = line.baseline[1], line.baseline[end]
	slope = last[1] == first[1] ? 0.0 : (last[2] - first[2]) / (last[1] - first[1])
	offset = first[2] + slope * (x0 - first[1]) - y1
	string(round(slope; digits = 5), " ", round(Int, offset))
end

"""The `title` of an hOCR element: its box and the properties after it."""
hocr_title(box, properties...) = join(["bbox $(box[1]) $(box[2]) $(box[3]) $(box[4])"; collect(properties)], "; ")

"""The style of a word in red ink (`:red`) or struck through in red (`:struck`), or none."""
hocr_style(colour::Symbol) = colour === :red ? " style=\"color:#ff0000\"" :
	colour === :struck ? " style=\"color:#ff0000;text-decoration:line-through\"" : ""

"""The `span` of each word of `prediction`, and the spaces between them, as Kraken cuts the line into words (`outlines`)."""
function hocr_words(io::IO, prediction::Prediction, outlines::Union{Nothing, WordOutlines}, ids::Vector{Int})
	if outlines === nothing
		print(io, xml_escape(prediction.text))
		return
	end
	cuts = outlines.cuts
	words = [s for s in outlines.segments if !s.space]
	for (n, s) in enumerate(words)
		ids[3] += 1
		confidence = round(Int, 100 * sum(Float64(prediction.characters[k].confidence) for k in s.characters) / length(s.characters))
		title = hocr_title(max_bbox(cuts[s.characters]), "x_wconf $(confidence)")
		n > 1 && print(io, " ")
		print(io, "<span class=\"ocrx_word\" id=\"word_$(ids[1])_$(ids[2])_$(ids[3])\" title=\"$(title)\"$(hocr_style(segment_colour(prediction, s)))>",
			xml_escape(s.text), "</span>")
	end
end

"""
	write_hocr(path, pages, predictions; title = "", language = "") -> path

Writes to `path` the text read on `pages` (as `read_pages` gives them) in hOCR, the HTML of the text read on pages that
Kraken and Tesseract write: a page to an `ocr_page`, with its image (by its path from the folder of `path`, or its full
path when they share no folder but the root) and its size, a line to an `ocr_line`, with its box and baseline, and a
word to an `ocrx_word`, with its box and its confidence from 0 to 100 (`x_wconf`), the mean of those of its characters. A word in red ink is red, and one struck through in red is
struck through. A line read without the positions of its characters, or without an outline, has its text in one piece.
`language` is the document's ISO 639 code, as `la`. `outlines`, the outlines of the words of each page
([`line_outlines`](@ref)), saves cutting them again when they are at hand. Prints the path.
"""
function write_hocr(path::AbstractString, pages::AbstractVector{Page}, predictions::AbstractVector{<:AbstractVector{Prediction}};
		title::AbstractString = "", language::AbstractString = "", outlines::Union{Nothing, AbstractVector} = nothing)
	length(pages) == length(predictions) || throw(ArgumentError("$(length(predictions)) lists of predictions for $(length(pages)) pages"))
	outlines = outlines === nothing ? [line_outlines(page.lines, lines_read) for (page, lines_read) in zip(pages, predictions)] : outlines
	folder = dirname(abspath(path))
	lang = isempty(language) ? "" : " xml:lang=\"$(xml_escape(language))\" lang=\"$(xml_escape(language))\""
	io = IOBuffer()
	print(io, """
	<?xml version="1.0" encoding="UTF-8"?>
	<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.0 Transitional//EN" "http://www.w3.org/TR/xhtml1/DTD/xhtml1-transitional.dtd">
	<html xmlns="http://www.w3.org/1999/xhtml"$(lang)>
	<head>
	<title>$(xml_escape(title))</title>
	<meta http-equiv="Content-Type" content="text/html; charset=utf-8"/>
	<meta name="ocr-system" content="Seshat.jl $(pkgversion(@__MODULE__))"/>
	<meta name="ocr-capabilities" content="ocr_page ocr_line ocrx_word"/>
	</head>
	<body>
	""")
	for (p, (page, lines_read)) in enumerate(zip(pages, predictions))
		image = image_reference(page.image, folder)
		page_title = "image &quot;$(xml_escape(image))&quot;; " * hocr_title((0, 0, page.width, page.height), "ppageno $(p - 1)")
		println(io, "<div class=\"ocr_page\" id=\"page_$(p)\" title=\"$(page_title)\">")
		read_lines = Dict(prediction.id => prediction for prediction in lines_read)
		ids = [p, 0, 0]  # the page, and the line and the word, counted on the page from 1
		for line in page.lines
			prediction = get(read_lines, line.id, nothing)
			prediction === nothing && continue
			ids[2] += 1
			ids[3] = 0
			box = line_box(line)
			print(io, "<span class=\"ocr_line\" id=\"line_$(p)_$(ids[2])\" title=\"$(hocr_title(box, "baseline " * hocr_baseline(line, box)))\">")
			hocr_words(io, prediction, outlines[p][line.id], ids)
			println(io, "</span>")
		end
		println(io, "</div>")
	end
	print(io, "</body>\n</html>\n")
	write(path, take!(io))
	println("Written: ", path)
	path
end
