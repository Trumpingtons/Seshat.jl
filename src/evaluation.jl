# The text read on a page measured against an authoritative transcription: the character and word error rates, and the two texts side
# by side with what differs marked, for Pollis's Transcribe a Document panel.

"""The lines `lines` as one text in Unicode's normalisation form `form`, each line's runs of whitespace made one space."""
function page_text(lines, form::Symbol)
	texts = [strip(replace(Base.Unicode.normalize(String(l), form), r"\s+" => " ")) for l in lines]
	join(filter(!isempty, texts), "\n")
end

"""
	error_rates(read, truth; form = :NFD, separator = nothing) -> NamedTuple

The character error rate and word error rate of the text `read` against the authoritative transcription `truth`, each a text or a
vector of lines: the characters (or words) to insert, delete or replace to turn the text read into the authoritative transcription,
their edit or Levenshtein distance, divided by the number of characters (or words) of the authoritative transcription. Both texts are
put in Unicode's normalisation form `form` (`:NFD`, as CATMuS Medieval writes, or `:NFC`), their runs of whitespace
made one space and their lines joined by a space, so that a line break counts as a space: the rates do not depend on
where the lines were cut. Gives `cer`, `wer`, the `characters` and `words` of the authoritative transcription, and the
`character_errors` and `word_errors`; a rate is `nothing` when the authoritative transcription is empty.

With a token separator `separator`, as a model that reads tokens has ([`token_separator`](@ref)), the token error rate too,
`ter`, with the `tokens` of the authoritative transcription and the `token_errors` of the text read: the tokens to
insert, delete or replace, as the symbol error rate of a score, over the number of tokens. The tokens are those of
each line, in the form `form`, between the separators, without the whitespace around them; a line break separates two
tokens too.
"""
function error_rates(read, truth; form::Symbol = :NFD, separator::Union{Nothing, AbstractString} = nothing)
	a = replace(page_text(read isa AbstractString ? [read] : read, form), '\n' => ' ')
	b = replace(page_text(truth isa AbstractString ? [truth] : truth, form), '\n' => ' ')
	character_errors = edit_distance(collect(a), collect(b))
	word_errors = edit_distance(split(a), split(b))
	characters, words = length(b), length(split(b))
	rates = (cer = characters == 0 ? nothing : character_errors / characters, wer = words == 0 ? nothing : word_errors / words,
		characters = characters, words = words, character_errors = character_errors, word_errors = word_errors)
	separator === nothing && return rates
	isempty(separator) && throw(ArgumentError("A token separator is a text of one character or more, not \"\"."))
	read_tokens, truth_tokens = page_tokens(read, form, separator), page_tokens(truth, form, separator)
	token_errors, tokens = edit_distance(read_tokens, truth_tokens), length(truth_tokens)
	merge(rates, (ter = tokens == 0 ? nothing : token_errors / tokens, tokens = tokens, token_errors = token_errors))
end

"""The tokens of the lines `lines` (a text or a vector of lines) in the form `form`: those of each line between the separators `separator`, stripped, the empty left out."""
page_tokens(lines, form::Symbol, separator::AbstractString) =
	[String(strip(t)) for line in (lines isa AbstractString ? [lines] : lines)
		for t in split(Base.Unicode.normalize(String(line), form), separator) if !isempty(strip(t))]

"""
The texts `a` and `b` aligned character by character at the least number of edits, a line break and a space being the
same: each cut into runs, `(text, same)`, of characters that match the other text or not.
"""
function aligned_runs(a::Vector{Char}, b::Vector{Char})
	n, m = length(a), length(b)
	equal(x, y) = x == y || (isspace(x) && isspace(y))
	# 0: match or substitution (diagonal), 1: deletion of a's character, 2: insertion of b's character
	from = Matrix{UInt8}(undef, n + 1, m + 1)
	previous, current = collect(0:m), zeros(Int, m + 1)
	from[1, 2:end] .= 2
	for i in 1:n
		current[1] = i
		from[i + 1, 1] = 1
		for j in 1:m
			diagonal = previous[j] + (equal(a[i], b[j]) ? 0 : 1)
			up, left = previous[j + 1] + 1, current[j] + 1
			best = min(diagonal, up, left)
			current[j + 1] = best
			from[i + 1, j + 1] = best == diagonal ? 0x00 : best == up ? 0x01 : 0x02
		end
		previous, current = current, previous
	end
	same_a, same_b = falses(n), falses(m)
	i, j = n, m
	while i > 0 || j > 0
		step = i == 0 ? 0x02 : j == 0 ? 0x01 : from[i + 1, j + 1]
		if step == 0x00
			same_a[i] = same_b[j] = equal(a[i], b[j])
			i -= 1; j -= 1
		elseif step == 0x01
			i -= 1
		else
			j -= 1
		end
	end
	runs(chars, same) = begin
		out = NamedTuple{(:text, :same), Tuple{String, Bool}}[]
		for (c, s) in zip(chars, same)
			# a line break is shown as it is, never marked
			s = s || c == '\n'
			if !isempty(out) && out[end].same == s
				out[end] = (text = out[end].text * c, same = s)
			else
				push!(out, (text = string(c), same = s))
			end
		end
		out
	end
	return runs(a, same_a), runs(b, same_b)
end

"""
	transcribed_pages(path) -> Dict{String, Vector{String}}

The transcription of each page at `path`, made by hand or by another program: an ALTO or PAGE file, a `.txt` file named
after its page image, or a folder of them. Gives the lines of each page under the name of its image without its
extension, by which the pages read are matched to it. The blank lines of a `.txt` file are left out; every line of an
ALTO or PAGE file is kept, an empty one too, which says that the line was not transcribed.
"""
function transcribed_pages(path::AbstractString)
	transcribed = Dict{String, Vector{String}}()
	for file in page_files(path; extensions = (".xml", ".txt"))
		if endswith(lowercase(file), ".xml")
			page = read_page(file)
			transcribed[page_stem(page.image)] = [line.text for line in page.lines]
		else
			transcribed[page_stem(file)] = filter(line -> !isempty(strip(line)), readlines(file))
		end
	end
	transcribed
end

"""
	page_stem(name) -> String

The name of the image `name` without its folder and its extension, as `page_stem("pages/f228v.jpg") == "f228v"`: the name
under which a page, its transcription and every reading of it are matched.
"""
page_stem(name::AbstractString) = splitext(basename(name))[1]

"""
	compare_pages(pages, predictions, truth) -> (compared, left_out)

The pages read, `pages` with the `predictions` of their lines, matched by the names of their images to the authoritative transcription
`truth`, the lines of each page by the name of its image without its extension (as `transcribed_pages` gives them).
`compared` has, for `write_comparison` and `error_rates`, a `(name, read, truth)` for each page with an authoritative transcription: the
name of its image and the lines read and transcribed. `left_out` has a `(name, transcribed, lines)` for each page whose
authoritative transcription leaves some of its lines empty, with the number of lines transcribed and of all its lines: compared with
all that was read on it, every line not transcribed would count as an error, so the page is left out. A page without an
authoritative transcription is in neither.
"""
function compare_pages(pages, predictions, truth::AbstractDict)
	compared = Tuple{String, Vector{String}, Vector{String}}[]
	left_out = Tuple{String, Int, Int}[]
	for (page, lines_read) in zip(pages, predictions)
		name = basename(page.image)
		truth_lines = get(truth, page_stem(page.image), nothing)
		truth_lines === nothing && continue
		transcribed = count(line -> !isempty(strip(line)), truth_lines)
		if transcribed < length(truth_lines)
			push!(left_out, (name, transcribed, length(truth_lines)))
		else
			push!(compared, (name, [prediction.text for prediction in lines_read], collect(String, truth_lines)))
		end
	end
	compared, left_out
end

"""
	write_comparison(path, pages; form = :NFD, left_out = [], separator = nothing)

Writes to the JSON file at `path` the text read on each page beside its authoritative transcription, for Pollis's Transcribe a Document panel:
`pages`, a vector of `(name, read, truth)`, the page's name and its two texts, each a vector of lines. For each page,
its `name`, `cer`, `wer`, the `characters` and `words` of its authoritative transcription and the `character_errors` and
`word_errors` of the text read (the edits that make it the authoritative transcription), and the `read` and `truth` texts cut into
runs, each with its `text` and whether it is the `same` in the other text, aligned character by character at the least
number of edits (a line break and a space being the same); and the same rates and counts of all the pages together. The texts are put in Unicode's normalisation form `form`.
`left_out`, the pages `compare_pages` leaves out, each a `(name, transcribed, lines)`, is written with them, so that
the panel says which pages were not compared and why. With a token separator `separator`, each page and all of them
have their token error rate too, `ter`, with the `tokens` and `token_errors` ([`error_rates`](@ref)).
"""
function write_comparison(path::AbstractString, pages; form::Symbol = :NFD, left_out = Tuple{String, Int, Int}[],
		separator::Union{Nothing, AbstractString} = nothing)
	isempty(pages) && throw(ArgumentError(isempty(left_out) ? "No page of the authoritative transcription has the name of a page read." :
		"No page read has an authoritative transcription with all its lines transcribed."))
	entries = Dict{String, Any}[]
	all_read, all_truth = String[], String[]
	for (name, read, truth) in pages
		a, b = page_text(read, form), page_text(truth, form)
		rates = error_rates(read, truth; form, separator)
		runs_a, runs_b = aligned_runs(collect(a), collect(b))
		entry = Dict{String, Any}("name" => String(name), "cer" => rates.cer, "wer" => rates.wer,
			"characters" => rates.characters, "words" => rates.words, "character_errors" => rates.character_errors, "word_errors" => rates.word_errors,
			"read" => [Dict("text" => r.text, "same" => r.same) for r in runs_a],
			"truth" => [Dict("text" => r.text, "same" => r.same) for r in runs_b])
		push!(entries, token_rates!(entry, rates))
		append!(all_read, read); append!(all_truth, truth)
	end
	total = error_rates(all_read, all_truth; form, separator)
	summary = Dict{String, Any}("pages" => entries, "cer" => total.cer, "wer" => total.wer,
		"characters" => total.characters, "words" => total.words, "character_errors" => total.character_errors, "word_errors" => total.word_errors,
		"left_out" => [Dict("name" => String(name), "transcribed" => transcribed, "lines" => lines) for (name, transcribed, lines) in left_out])
	write(path, JSON.json(token_rates!(summary, total)))
	path
end

"""`entry` with the token error rate of `rates`, its tokens and token errors, when `rates` has them."""
function token_rates!(entry::Dict{String, Any}, rates)
	haskey(rates, :ter) && merge!(entry, Dict{String, Any}("ter" => rates.ter, "tokens" => rates.tokens, "token_errors" => rates.token_errors))
	entry
end

"""
	confusions(read, truth; form = :NFD) -> Vector{NamedTuple}

The mistakes of the text `read` against the authoritative transcription `truth`, each a text or a vector of lines, put as
[`error_rates`](@ref) puts them (Unicode's normalisation form `form`, runs of whitespace one space, lines joined by a
space) and aligned character by character at the least number of edits: every pair of a character of the authoritative transcription
(`truth`) and what was read in its place (`read`), with how many times it occurs (`count`), the most frequent first.
A character read where the authoritative transcription has none has `truth` empty, and a character of the authoritative transcription read as
nothing has `read` empty. Characters read rightly are left out.

```julia
for c in first(confusions(read, truth), 10)
	println(repr(c.truth), " read as ", repr(c.read), ": ", c.count)
end
```
"""
function confusions(read, truth; form::Symbol = :NFD)
	a = collect(replace(page_text(read isa AbstractString ? [read] : read, form), '\n' => ' '))
	b = collect(replace(page_text(truth isa AbstractString ? [truth] : truth, form), '\n' => ' '))
	n, m = length(a), length(b)
	# The table of edit distances, then the way back through it: a match or substitution, a character of a read alone
	# (an insertion) or a character of b missed (a deletion)
	d = zeros(Int, n + 1, m + 1)
	d[:, 1] .= 0:n
	d[1, :] .= 0:m
	for i in 1:n, j in 1:m
		d[i + 1, j + 1] = min(d[i, j] + (a[i] == b[j] ? 0 : 1), d[i, j + 1] + 1, d[i + 1, j] + 1)
	end
	counts = Dict{Tuple{String, String}, Int}()
	i, j = n, m
	while i > 0 || j > 0
		if i > 0 && j > 0 && d[i + 1, j + 1] == d[i, j] + (a[i] == b[j] ? 0 : 1)
			a[i] == b[j] || (counts[(string(b[j]), string(a[i]))] = get(counts, (string(b[j]), string(a[i])), 0) + 1)
			i -= 1; j -= 1
		elseif i > 0 && d[i + 1, j + 1] == d[i, j + 1] + 1
			counts[("", string(a[i]))] = get(counts, ("", string(a[i])), 0) + 1
			i -= 1
		else
			counts[(string(b[j]), "")] = get(counts, (string(b[j]), ""), 0) + 1
			j -= 1
		end
	end
	pairs = [(truth = t, read = r, count = c) for ((t, r), c) in counts]
	sort!(pairs; by = p -> (-p.count, p.truth, p.read))
end

"""
	show_confusions([io], confusions; top = 20)

Print the `top` most frequent mistakes of [`confusions`](@ref), one to a line: the character of the authoritative transcription, what
was read in its place, each with its Unicode code, and how many times. A missing character is shown as `(none)`, a
space as `(space)`, a combining mark on a dotted circle.
"""
function show_confusions(io::IO, confusions; top::Integer = 20)
	shown(text) = isempty(text) ? "(none)" : text == " " ? "(space)" :
		(startswith(Base.Unicode.category_abbrev(first(text)), 'M') ? "◌" * text : text)
	code(text) = join(["U+" * uppercase(string(UInt32(c); base = 16, pad = 4)) for c in text], " ")
	total = sum(c -> c.count, confusions; init = 0)
	println(io, total, " characters read wrongly, ", length(confusions), " kinds of mistake; the ", min(top, length(confusions)), " most frequent:")
	println(io, rpad("Authoritative transcription", 30), rpad("Read as", 22), lpad("Times", 7))
	for c in first(confusions, top)
		println(io, rpad(string(shown(c.truth), " ", code(c.truth)), 30), rpad(string(shown(c.read), " ", code(c.read)), 22), lpad(c.count, 7))
	end
end
show_confusions(confusions; top::Integer = 20) = show_confusions(stdout, confusions; top)

"""The outline of the line `line` as a valid polygon, or `nothing` when it has none."""
function line_polygon(line::TextLine)
	boundary = line.boundary
	(boundary === nothing || length(boundary) < 3) && return nothing
	ring = [[Float64(p[1]), Float64(p[2])] for p in boundary]
	ring[1] == ring[end] || push!(ring, ring[1])
	length(ring) < 4 && return nothing
	polygon = LibGEOS.Polygon([ring])
	# An outline that crosses itself made valid, as a buffer of width 0 makes it
	LibGEOS.isValid(polygon) || (polygon = LibGEOS.buffer(polygon, 0))
	LibGEOS.area(polygon) > 0 ? polygon : nothing
end

"""
	line_scores(found, truth; threshold = 0.5) -> NamedTuple

The lines found on each page, `found` (the `Segmentation`s of [`segment`](@ref), or the `Page`s of
[`read_page`](@ref)), measured against the lines of its authoritative transcription, `truth` (`Page`s read from ALTO or PAGE files),
the pages matched by the names of their images. Lines are compared by their outlines: a line found and a line of the
authoritative transcription match when the area they share is at least `threshold` of the area of the two together (their
intersection over union), each line matched once, the best pairs first. A line of the authoritative transcription left unmatched is
`missed`, and `split` when two or more lines found each cover at least a fifth of it; a line found left unmatched is
`extra`, and `merged` when it covers at least half of each of two or more lines of the authoritative transcription.

Gives `pages`, for each page compared its `name`, the lines of the authoritative transcription (`truth`) and found (`found`),
`matched`, `missed`, `extra`, `split`, `merged`, `precision` (matched / found), `recall` (matched / truth), `f1` and
the mean intersection over union of the lines matched (`iou`); `total`, the same over all the pages; and `left_out`, the
names of the pages of the authoritative transcription without outlines or without a page found.
"""
function line_scores(found, truth; threshold::Real = 0.5)
	found_by_name = Dict(page_stem(page.image) => page for page in found)
	pages = NamedTuple[]
	left_out = String[]
	totals = zeros(Int, 7)  # truth, found, matched, missed, extra, split, merged
	ious = Float64[]
	for page in truth
		name = page_stem(page.image)
		other = get(found_by_name, name, nothing)
		truth_polygons = filter(!isnothing, line_polygon.(page.lines))
		if other === nothing || isempty(truth_polygons)
			push!(left_out, basename(page.image))
			continue
		end
		found_polygons = filter(!isnothing, line_polygon.(other.lines))
		t, f = length(truth_polygons), length(found_polygons)
		shared = zeros(t, f)
		for i in 1:t, j in 1:f
			LibGEOS.intersects(truth_polygons[i], found_polygons[j]) || continue
			shared[i, j] = LibGEOS.area(LibGEOS.intersection(truth_polygons[i], found_polygons[j]))
		end
		truth_area = LibGEOS.area.(truth_polygons)
		found_area = LibGEOS.area.(found_polygons)
		iou = [shared[i, j] / (truth_area[i] + found_area[j] - shared[i, j]) for i in 1:t, j in 1:f]
		# The best pairs first, each line matched once
		matched_truth, matched_found = falses(t), falses(f)
		page_ious = Float64[]
		for index in sortperm(vec(iou); rev = true)
			i, j = Tuple(CartesianIndices(iou)[index])
			iou[i, j] < threshold && break
			(matched_truth[i] || matched_found[j]) && continue
			matched_truth[i] = matched_found[j] = true
			push!(page_ious, iou[i, j])
		end
		matched = count(matched_truth)
		split = count(i -> !matched_truth[i] && count(j -> shared[i, j] >= truth_area[i] / 5, 1:f) >= 2, 1:t)
		merged = count(j -> !matched_found[j] && count(i -> shared[i, j] >= truth_area[i] / 2, 1:t) >= 2, 1:f)
		counts = [t, f, matched, t - matched, f - matched, split, merged]
		totals .+= counts
		append!(ious, page_ious)
		push!(pages, scores_entry(basename(page.image), counts, page_ious))
	end
	(pages = pages, total = scores_entry("All pages", totals, ious), left_out = left_out)
end

# The scores of a page, or of all, from its counts (truth, found, matched, missed, extra, split, merged) and the
# intersections over union of the lines matched
function scores_entry(name, counts, ious)
	truth, found, matched, missed, extra, split, merged = counts
	precision = found == 0 ? nothing : matched / found
	recall = truth == 0 ? nothing : matched / truth
	f1 = precision === nothing || recall === nothing || precision + recall == 0 ? nothing : 2precision * recall / (precision + recall)
	(name = name, truth = truth, found = found, matched = matched, missed = missed, extra = extra, split = split,
		merged = merged, precision = precision, recall = recall, f1 = f1, iou = isempty(ious) ? nothing : sum(ious) / length(ious))
end

"""
	show_line_scores([io], scores)

Print the scores of [`line_scores`](@ref): a row for each page and one for all the pages, with the lines of the ground
truth and found, those matched, missed, extra, split and merged, the precision, recall and F1 score, and the mean
intersection over union of the lines matched; then the pages left out.
"""
function show_line_scores(io::IO, scores)
	if isempty(scores.pages) && isempty(scores.left_out)
		println(io, "No page compared: the authoritative transcription needs ALTO or PAGE files, which give the lines.")
		return
	end
	percent(x) = x === nothing ? "-" : string(round(100x; digits = 1), "%")
	println(io, rpad("Page", 26), lpad("Truth", 7), lpad("Found", 7), lpad("Matched", 9), lpad("Missed", 8), lpad("Extra", 7),
		lpad("Split", 7), lpad("Merged", 8), lpad("Precision", 11), lpad("Recall", 9), lpad("F1", 8), lpad("IoU", 8))
	for s in [scores.pages; scores.total]
		println(io, rpad(s.name, 26), lpad(s.truth, 7), lpad(s.found, 7), lpad(s.matched, 9), lpad(s.missed, 8), lpad(s.extra, 7),
			lpad(s.split, 7), lpad(s.merged, 8), lpad(percent(s.precision), 11), lpad(percent(s.recall), 9), lpad(percent(s.f1), 8), lpad(percent(s.iou), 8))
	end
	isempty(scores.left_out) || println(io, "Left out (no outlines in the authoritative transcription, or no lines found): ", join(scores.left_out, ", "))
end
show_line_scores(scores) = show_line_scores(stdout, scores)

"""
	show_left_out(left_out)

Prints the pages [`compare_pages`](@ref) left out, each with the number of its lines transcribed in the authoritative transcription and
of all its lines.
"""
function show_left_out(left_out)
	for (name, transcribed, lines) in left_out
		println("Left out: ", name, ", only ", transcribed, " of its ", lines, " lines transcribed in the authoritative transcription")
	end
end

"""
	show_error_rates(compared)

Prints the character and word error rates of each page of `compared`, the `(name, read, truth)` of
[`compare_pages`](@ref), with the characters and words of its authoritative transcription, and of all the pages together.
"""
function show_error_rates(compared)
	percent(rate) = rate === nothing ? "-" : string(round(100rate; digits = 1), "%")
	row(name, rates) = println(rpad(name, 30), lpad(percent(rates.cer), 8), lpad(percent(rates.wer), 8), lpad(rates.characters, 12), lpad(rates.words, 8))
	println(rpad("Page", 30), lpad("CER", 8), lpad("WER", 8), lpad("Characters", 12), lpad("Words", 8))
	for (name, read, truth) in compared
		row(name, error_rates(read, truth))
	end
	row("All pages", error_rates(reduce(vcat, [c[2] for c in compared]; init = String[]), reduce(vcat, [c[3] for c in compared]; init = String[])))
end

"""
	confusions(compared; form = :NFD)

[`confusions`](@ref) of all the pages of `compared`, the `(name, read, truth)` of [`compare_pages`](@ref), together.
"""
confusions(compared::AbstractVector{<:Tuple}; form::Symbol = :NFD) =
	confusions(reduce(vcat, [c[2] for c in compared]; init = String[]), reduce(vcat, [c[3] for c in compared]; init = String[]); form)
