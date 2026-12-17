# An authoritative transcription from a text without line breaks: the transcription of a page (an edition's text, a keyboarded
# text such as EEBO-TCP's) cut into the page's lines by aligning it with a model's readings of them, and the texts of
# the lines written into the page's ALTO or PAGE file, for fine_tune.

"""
	AlignedLine

A line of a page with its part of a transcription, as [`align_text`](@ref) finds it.

- `id`: the line's id.
- `reading`: the model's reading of the line.
- `text`: the part of the transcription aligned with the line, `""` when none is.
- `ground_truth`: the line's text as an authoritative transcription: `text` with the characters of `restore` put back where the model
  reads them, or `""` when the line is left out.
- `status`: `:kept`, or why the line is left out: `:empty` (the model reads nothing), `:absent` (the transcription does
  not have the line, as a running head or a catchword), `:excluded` (its text matches `exclude`), `:inside_word` (the
  line's text starts or ends inside a word of the transcription, when `split_words` is not set) or `:above_max_cer`
  (its text differs from its reading by more than `max_cer`).
- `cer`: the character error rate of the reading against `text`, `nothing` when `text` is empty.
- `restored`, `left`: of the transcription's forms of the characters of `restore` in `text`, how many were put back
  and how many left, the reading having something else there.
"""
struct AlignedLine
	id::String
	reading::String
	text::String
	ground_truth::String
	status::Symbol
	cer::Union{Nothing, Float64}
	restored::Int
	left::Int
end

"""
The forms of characters that early printed books and the models that read them have, written otherwise in most
transcriptions: long s, æ, œ, the q; of -que, the Tironian et and the et-abbreviation.
"""
const PRINT_EQUIVALENTS = ['ſ' => "s", 'æ' => "ae", 'Æ' => "AE", 'œ' => "oe", 'Œ' => "OE", 'ꝗ' => "q;", '⁊' => "&",
	'ꝫ' => ";"]

const LINE_HYPHENS = ('-', '⸗', '=', '¬')

"""`s` in NFC, each run of white space one space, without spaces at its ends."""
collapsed(s::AbstractString) = String(strip(replace(Base.Unicode.normalize(s, :NFC), r"\s+" => " ")))

"""The characters of `s` with each character of `equivalents` written in its equivalent."""
function folded(s::AbstractString, equivalents)
	table = Dict(equivalents)
	out = Char[]
	for c in s
		f = get(table, c, nothing)
		f === nothing ? push!(out, c) : append!(out, f)
	end
	out
end

"""
The readings of the lines joined into one string, as a vector of characters in the transcription's forms: which of
its characters are the spaces that join two lines, and for each line the range of its characters. A line ending in a
hyphen is glued to the next, the hyphen written `-`; the others are joined with a space.
"""
function joined_readings(readings, equivalents)
	chars = Char[]
	joins = Bool[]
	spans = UnitRange{Int}[]
	glued = false
	for r in readings
		t = folded(collapsed(r), equivalents)
		if isempty(t)
			push!(spans, length(chars) + 1:length(chars))
			continue
		end
		if !isempty(chars) && !glued
			push!(chars, ' ')
			push!(joins, true)
		end
		start = length(chars) + 1
		glued = last(t) in LINE_HYPHENS
		glued && (t[end] = '-')
		append!(chars, t)
		append!(joins, falses(length(t)))
		push!(spans, start:length(chars))
	end
	chars, joins, spans
end

"""
The edit-distance alignment of the transcription `a` and the joined readings `b` (`joins` marking the spaces that join
two lines): for each boundary `j = 0, ..., length(b)` of `b`, before its character `j + 1`, the range of boundaries
of `a` it is aligned with (more than one where characters of `a` are deleted there). An edit costs 4; of alignments
with as many edits, one that puts the joining spaces at the edges of words of `a` wins: a joining space matched with
another character, or inserted inside a word of `a`, costs 1 more. With `split_words`, a joining space matched with
another character costs 2 more, so that a join inside a word falls between two of its characters and leaves none out.
"""
function aligned_boundaries(a::Vector{Char}, b::Vector{Char}, joins::AbstractVector{Bool}; split_words::Bool = false)
	n, m = length(a), length(b)
	edge(i) = i == 0 || i == n || a[i] == ' ' || a[i + 1] == ' '
	diagonal(i, j) = 4 * (a[i] != b[j]) + (joins[j] && a[i] != ' ' ? (split_words ? 2 : 1) : 0)
	insertion(i, j) = 4 + (joins[j] && !edge(i))
	d = Matrix{Int32}(undef, n + 1, m + 1)
	d[1, 1] = 0
	for i in 1:n
		d[i + 1, 1] = 4i
	end
	for j in 1:m
		d[1, j + 1] = d[1, j] + insertion(0, j)
	end
	for j in 1:m, i in 1:n
		d[i + 1, j + 1] = min(d[i, j] + diagonal(i, j), d[i, j + 1] + 4, d[i + 1, j] + insertion(i, j))
	end
	lo = fill(typemax(Int), m + 1)
	hi = fill(-1, m + 1)
	mark(i, j) = (lo[j + 1] = min(lo[j + 1], i); hi[j + 1] = max(hi[j + 1], i))
	i, j = n, m
	mark(i, j)
	while i > 0 || j > 0
		if i > 0 && j > 0 && d[i + 1, j + 1] == d[i, j] + diagonal(i, j)
			i -= 1
			j -= 1
		elseif i > 0 && d[i + 1, j + 1] == d[i, j + 1] + 4
			i -= 1
		else
			j -= 1
		end
		mark(i, j)
	end
	[lo[k]:hi[k] for k in 1:m + 1]
end

"""
Where in the transcription `a` a join between two lines falls, of the boundaries `range` it is aligned with: before a
space or after a hyphen when there is one, otherwise the middle of the range.
"""
function join_boundary(a::Vector{Char}, range::UnitRange{Int})
	for k in range
		k < length(a) && a[k + 1] == ' ' && return k
		k > 0 && a[k] == '-' && return k
	end
	range[(length(range) + 1) ÷ 2]
end

"""
`text` with each character of `restore` put back where the model's `reading` has it and `text` its equivalent: `text`
is aligned with the reading in the transcription's forms, and a run of `text` equal to a character's equivalent,
every character of it matched with that character's own, becomes the character. Returns the text, how many were put
back and how many left.
"""
function restore_characters(text::AbstractString, reading::AbstractString, restore, equivalents)
	isempty(restore) && return String(text), 0, 0
	table = Dict(equivalents)
	t = collect(text)
	r = collect(collapsed(reading))
	forms = Char[]
	origin = Int[]
	for (k, c) in enumerate(r)
		for f in get(table, c, string(c))
			push!(forms, f)
			push!(origin, k)
		end
	end
	n, m = length(t), length(forms)
	d = Matrix{Int32}(undef, n + 1, m + 1)
	d[:, 1] .= 0:n
	d[1, :] .= 0:m
	for j in 1:m, i in 1:n
		d[i + 1, j + 1] = min(d[i, j] + (t[i] != forms[j]), d[i, j + 1] + 1, d[i + 1, j] + 1)
	end
	# the reading's character in its transcription's form matched with each character of the text (0 if none)
	matched = zeros(Int, n)
	i, j = n, m
	while i > 0 && j > 0
		if d[i + 1, j + 1] == d[i, j] + (t[i] != forms[j])
			t[i] == forms[j] && (matched[i] = j)
			i -= 1
			j -= 1
		elseif d[i + 1, j + 1] == d[i, j + 1] + 1
			i -= 1
		else
			j -= 1
		end
	end
	targets = [(c, collect(table[c])) for c in restore if haskey(table, c)]
	out = Char[]
	restored = left = 0
	i = 1
	while i <= n
		found = false
		for (c, form) in targets
			k = length(form)
			(i + k - 1 <= n && t[i:i + k - 1] == form) || continue
			js = matched[i:i + k - 1]
			if all(>(0), js) && js == js[1]:js[1] + k - 1 && all(==(origin[js[1]]), origin[js]) && r[origin[js[1]]] == c
				push!(out, c)
				restored += 1
				i += k
				found = true
			else
				left += 1
			end
			break
		end
		found && continue
		push!(out, t[i])
		i += 1
	end
	String(out), restored, left
end

"""
	align_text(model, image, lines, transcription; equivalents, restore = "", exclude = nothing, max_cer = 0.15,
	           split_words = false, hyphens_rejoined = false)
	align_text(model, page::Page, transcription; ...)
	    -> Vector{AlignedLine}

The part of `transcription`, the text of a page without its line breaks, that each of the page's `lines` holds: ground
truth for [`fine_tune`](@ref) from an edition or a keyboarded text of the page. The lines are read by `model`, their
readings joined in reading order (a line ending in a hyphen glued to the next, the others joined with a space), and the
joined readings aligned with the transcription by edit distance; the transcription is cut where the joins between the
lines fall, at a space or after a hyphen, and of two alignments with as many edits, the one that cuts at the edge of a
word is taken.

`equivalents` pairs a character the model writes with the transcription's form of it, for the alignment only: by
default [`PRINT_EQUIVALENTS`](@ref), as most transcriptions of early printed books write s for ſ and ae for æ. The
characters of `restore` (`"æÆ"`, say) are put back in a line's authoritative transcription where the model reads them and the
transcription writes their equivalent.

A line is left out of the authoritative transcription (its `ground_truth` is `""`, which `fine_tune` skips) when the model reads
nothing in it, when the transcription does not have it (a running head, a catchword, a signature, a letter of a
diagram), when its text matches the regular expression `exclude` (marks of the transcription the page does not print),
when it starts or ends inside a word of the transcription (unless `split_words`; a space, a hyphen, an en dash or an em
dash is the edge of a word), or when its text differs from its
reading by more than `max_cer` of its characters, in the transcription's forms.

With `split_words`, a line may start or end inside a word: books that break words at the end of a line without a
hyphen, as Sanskrit printed in Devanagari breaks its compounds, have their lines kept where the alignment cuts them.

With `hyphens_rejoined`, the transcription writes a word broken at the end of a line whole, without the hyphen the
page prints, as Wikisource does ([`proofread_text`](@ref)): a line whose reading ends in a hyphen and whose part of the
transcription ends inside a word gets the hyphen the model reads, and the next line may start inside that word.

```julia
model = load_model("catmus-print-fondue-large.mlmodel")
page = read_page("p024.alto.xml")
aligned = align_text(model, page, read("p024.txt", String); restore = "æÆ")
write_texts("p024.alto.xml", "p024.gt.xml", aligned)
```
"""
function align_text(model::AbstractRecogniser, image, lines::Vector{TextLine}, transcription::AbstractString;
		equivalents = PRINT_EQUIVALENTS, restore = "", exclude::Union{Nothing, Regex} = nothing, max_cer::Real = 0.15,
		split_words::Bool = false, hyphens_rejoined::Bool = false)
	readings = [p.text for p in recognise(model, image, lines)]
	a = collect(collapsed(transcription))
	n = length(a)
	b, joins, spans = joined_readings(readings, equivalents)
	bounds = aligned_boundaries(a, b, joins; split_words)
	# a space, a hyphen, an en dash or an em dash ("fingers,—a groan") is the edge of a word
	edge(c) = c == ' ' || c == '-' || c == '–' || c == '—'
	starts_word(k) = k == 0 || edge(a[k]) || edge(a[k + 1])
	ends_word(k) = k == n || edge(a[k + 1]) || edge(a[k])
	out = AlignedLine[]
	# whether the line before ends in a word broken with a hyphen the transcription leaves out
	broken = false
	for (line, reading, span) in zip(lines, readings, spans)
		text = ""
		inside = false
		if !isempty(span)
			# the line starts at the boundary before its first character (after the joining space) and ends after its last
			start = join_boundary(a, bounds[first(span)])
			stop = join_boundary(a, bounds[last(span) + 1])
			printed = collapsed(reading)
			breaks = hyphens_rejoined && stop > start && last(printed) in LINE_HYPHENS && !ends_word(stop)
			if stop > start
				text = String(strip(String(a[start + 1:stop])))
				breaks && (text *= string(last(printed)))
				inside = !split_words && (!(starts_word(start) || broken) || !(ends_word(stop) || breaks))
			end
			broken = breaks
		end
		r = folded(collapsed(reading), equivalents)
		cer = isempty(text) ? nothing : edit_distance(collect(text), r) / length(text)
		status = if isempty(text)
			isempty(r) ? :empty : :absent
		elseif exclude !== nothing && occursin(exclude, text)
			:excluded
		elseif inside
			:inside_word
		elseif cer > max_cer
			:above_max_cer
		else
			:kept
		end
		truth, restored, left = status == :kept ? restore_characters(text, reading, restore, equivalents) : ("", 0, 0)
		push!(out, AlignedLine(line.id, reading, text, truth, status, cer, restored, left))
	end
	out
end

align_text(model::AbstractRecogniser, page::Page, transcription::AbstractString; kwargs...) =
	align_text(model, read_image(page.image), page.lines, transcription; kwargs...)

"""
	write_texts(source, destination, texts; image = nothing) -> destination

Write the ALTO or PAGE file `source` to `destination` with the text of each line whose id `texts` has: a dictionary
from line ids to texts, or the lines [`align_text`](@ref) returns, whose authoritative transcription is written. Everything else of
the file is kept. A line of an ALTO file gets one `String` with the text as its `CONTENT`, a line of a PAGE file its
own `TextEquiv`. With `image`, the file names that image instead, as a path relative to `destination`'s folder or
absolute: [`read_page`](@ref) looks for it there.
"""
function write_texts(source::AbstractString, destination::AbstractString, texts::AbstractDict{<:AbstractString, <:AbstractString};
		image::Union{Nothing, AbstractString} = nothing)
	doc = EzXML.readxml(source)
	root = EzXML.root(doc)
	alto = EzXML.nodename(root) == "alto"
	for line in EzXML.findall(".//*[local-name()='TextLine']", root, NO_NAMESPACES)
		id = attribute(line, alto ? "ID" : "id")
		(id === nothing || !haskey(texts, id)) && continue
		alto ? set_alto_text!(line, texts[id]) : set_page_text!(line, texts[id])
	end
	if image !== nothing
		if alto
			file = first_descendant(root, "fileName")
			file === nothing && throw(ArgumentError("No image file name in the ALTO file."))
			EzXML.setnodecontent!(file, image)
		else
			first_descendant(root, "Page")["imageFilename"] = image
		end
	end
	write(destination, doc)
	destination
end

write_texts(source::AbstractString, destination::AbstractString, lines::Vector{AlignedLine}; kwargs...) =
	write_texts(source, destination, Dict(l.id => l.ground_truth for l in lines); kwargs...)

"""The ALTO `TextLine` `line` with one `String` whose `CONTENT` is `text`, in place of its words and spaces."""
function set_alto_text!(line, text)
	words = [c for c in EzXML.eachelement(line) if EzXML.nodename(c) in ("String", "SP", "HYP")]
	if length(words) == 1 && EzXML.nodename(words[1]) == "String"
		words[1]["CONTENT"] = text
		return
	end
	for w in words
		EzXML.unlink!(w)
	end
	# written without a prefix, the new String is in the file's default namespace, as its line
	EzXML.addelement!(line, "String")["CONTENT"] = text
end

"""
The PAGE `TextLine` `line` with its own `TextEquiv` holding `text`: the one it has, with `text` as its `Unicode` and
without its `PlainText`, or a new one after its other children.
"""
function set_page_text!(line, text)
	equiv = first_child(line, "TextEquiv")
	if equiv === nothing
		equiv = EzXML.addelement!(line, "TextEquiv")
	else
		for c in collect(EzXML.eachelement(equiv))
			EzXML.nodename(c) in ("PlainText", "Unicode") && EzXML.unlink!(c)
		end
	end
	EzXML.setnodecontent!(EzXML.addelement!(equiv, "Unicode"), text)
end
