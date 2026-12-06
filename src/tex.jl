# The text read on the pages of a document as a LaTeX file, for XeLaTeX or Tectonic: a section for each page, a line
# of the page to a line, the words in red ink in red and those struck through in red struck through in red.

const TEX_SPECIAL = Dict('\\' => "\\textbackslash{}", '{' => "\\{", '}' => "\\}", '$' => "\\\$", '&' => "\\&", '#' => "\\#",
	'^' => "\\textasciicircum{}", '_' => "\\_", '%' => "\\%", '~' => "\\textasciitilde{}")

"""`text` written for LaTeX: its special characters escaped, and those of `supplement` set in the supplement's font."""
function tex_text(text::AbstractString, supplement::AbstractString)
	io = IOBuffer()
	for c in text
		if haskey(TEX_SPECIAL, c)
			print(io, TEX_SPECIAL[c])
		elseif c in supplement
			print(io, "{\\supplement ", c, "}")
		else
			print(io, c)
		end
	end
	String(take!(io))
end

"""
	write_tex(path, pages, predictions; title = "", font = "Junicode", supplement = "", supplement_characters = "",
		font_path = "", fallback_font = "", right_to_left = false)

Writes the text read on the pages of a document to the LaTeX file at `path`, for XeLaTeX or Tectonic: `pages`, the
`Page`s read, and `predictions`, the lines read on each (`recognise`, and `ink_colours`). Each page is a section named
after its image, and each line of the page a line of the section, in Unicode's normalisation form NFC, so that a font
draws a letter with its mark as one glyph where it has one. A word in red ink is set in red (`\\textcolor{rubric}`),
and a word struck through in red is struck through with a red line (`\\redstrike`, with the package ulem). The text is
set in `font`, a font's name or the name of its file in `font_path`; the characters of `supplement_characters` are set
in `supplement`, a font that has the characters `font` lacks, as Pollis Medieval Supplement has those of CATMuS
Medieval that Junicode lacks. With `fallback_font`, a font's name, when `font_path` does not hold the file `font`, the
text is set in `fallback_font` instead, found among the fonts installed, without the supplement. With `right_to_left`, each line is set from the right (XeTeX's `\\beginR`). The document
starts with `title` when it is given.
"""
function write_tex(path::AbstractString, pages::AbstractVector{Page}, predictions::AbstractVector{<:AbstractVector{Prediction}};
		title::AbstractString = "", font::AbstractString = "Junicode", supplement::AbstractString = "", supplement_characters::AbstractString = "",
		font_path::AbstractString = "", fallback_font::AbstractString = "", right_to_left::Bool = false)
	if !isempty(fallback_font) && !isfile(joinpath(font_path, font))
		font, supplement, font_path = fallback_font, "", ""
	end
	length(pages) == length(predictions) || throw(ArgumentError("$(length(predictions)) lists of predictions for $(length(pages)) pages"))
	option = isempty(font_path) ? "" : "[Path=$(rstrip(font_path, '/'))/]"
	used = isempty(supplement) ? "" : supplement_characters
	io = IOBuffer()
	println(io, "% The text read by Seshat.jl, a page to a section and a line of the page to a line: compile with XeLaTeX or Tectonic")
	println(io, "\\documentclass[11pt]{article}")
	println(io, "\\usepackage[a4paper,margin=25mm]{geometry}")
	println(io, "\\usepackage{fontspec}")
	println(io, "\\usepackage{xcolor}")
	println(io, "\\usepackage[normalem]{ulem}")
	println(io, "\\setmainfont{$(font)}$(option)")
	isempty(used) || println(io, "\\newfontfamily\\supplement{$(supplement)}$(option)")
	println(io, "\\definecolor{rubric}{HTML}{B3261E}")
	println(io, "% A word in red ink, and a word struck through with a red line")
	println(io, "\\newcommand{\\red}[1]{\\textcolor{rubric}{#1}}")
	println(io, "\\newcommand{\\redstrike}[1]{{\\color{rubric}\\sout{\\color{black}#1}}}")
	right_to_left && println(io, "\\TeXXeTstate=1")
	println(io, "\\setlength{\\parindent}{0pt}")
	println(io, "\\begin{document}")
	isempty(title) || println(io, "\\section*{", tex_text(Base.Unicode.normalize(title, :NFC), used), "}")
	for (page, lines) in zip(pages, predictions)
		println(io, "\n\\subsection*{", tex_text(basename(page.image), ""), "}")
		for prediction in lines
			isempty(strip(prediction.text)) && continue
			line = IOBuffer()
			for run in colour_runs(prediction)
				text = tex_text(Base.Unicode.normalize(run["text"], :NFC), used)
				print(line, run["colour"] == "red" ? "\\red{$(text)}" : run["colour"] == "struck" ? "\\redstrike{$(text)}" : text)
			end
			text = String(take!(line))
			println(io, right_to_left ? "\\beginR $(text)\\endR\\par" : "$(text)\\par")
		end
	end
	println(io, "\\end{document}")
	write(path, take!(io))
	println("Written: ", path)
	path
end
