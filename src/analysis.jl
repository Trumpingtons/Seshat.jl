# What a transcription holds, once read: how often each word comes, each place a word comes with the text around it, and
# the lines read with the least confidence, those most worth checking by eye.

"""
	transcription_words(text; fold_case = true) -> Vector{String}

The words of `text`, in order: each a run of letters, marks (accents, abbreviation marks) and digits, after Unicode's
normalisation form NFC, so that a letter and its accent written apart or together count as one. Punctuation, spaces
and other signs separate them. With `fold_case`, the words are in lower case.
"""
function transcription_words(text::AbstractString; fold_case::Bool = true)
	text = Base.Unicode.normalize(String(text), :NFC)
	fold_case && (text = lowercase(text))
	words = String[]
	word = Char[]
	for c in text
		if word_character(c)
			push!(word, c)
		elseif !isempty(word)
			push!(words, String(word))
			empty!(word)
		end
	end
	isempty(word) || push!(words, String(word))
	words
end

"""Whether `c` is part of a word: a letter, a mark or a digit (Unicode's categories L, M and N)."""
word_character(c::AbstractChar) = isletter(c) || isnumeric(c) || Base.Unicode.category_code(c) in
	(Base.Unicode.UTF8PROC_CATEGORY_MN, Base.Unicode.UTF8PROC_CATEGORY_MC, Base.Unicode.UTF8PROC_CATEGORY_ME)

"""The texts of the lines read on each page: `predictions` (a vector of `Prediction`s to a page), or the texts themselves."""
line_texts(lines) = [line isa Prediction ? line.text : String(line) for line in lines]

"""
	word_frequencies(predictions; fold_case = true) -> Vector{Pair{String, Int}}

Each word of the text read on all the pages, `predictions` (to each page, its `Prediction`s, or the texts of its lines),
with the number of times it comes, the most frequent first and words as frequent in alphabetical order. Words are as
[`transcription_words`](@ref) cuts them; with `fold_case`, a word in capitals and in lower case counts as one.
"""
function word_frequencies(predictions; fold_case::Bool = true)
	counts = Dict{String, Int}()
	for lines in predictions, text in line_texts(lines), word in transcription_words(text; fold_case)
		counts[word] = get(counts, word, 0) + 1
	end
	sort!(collect(counts); by = pair -> (-pair.second, pair.first))
end

"""
	show_word_frequencies([io], frequencies; top = 30)

Prints the `top` most frequent words of `frequencies` ([`word_frequencies`](@ref)), each with its count and its share
of all the words, then the number of words and of different words.
"""
function show_word_frequencies(io::IO, frequencies; top::Integer = 30)
	total = sum(last, frequencies; init = 0)
	width = maximum(pair -> textwidth(pair.first), first(frequencies, top); init = 4)
	println(io, rpad("Word", width), "   Count   Share")
	for (word, count) in first(frequencies, top)
		println(io, word, " "^(width - textwidth(word)), lpad(count, 8), lpad(string(round(100count / total; digits = 1), " %"), 8))
	end
	println(io, total, " words, ", length(frequencies), " different")
end
show_word_frequencies(frequencies; top::Integer = 30) = show_word_frequencies(stdout, frequencies; top)

"""
	concordance(pages, predictions, word; width = 40, fold_case = true) -> Vector{NamedTuple}

Each place `word` comes in the text read, `predictions` (to each page of `pages`, its `Prediction`s, or the texts of
its lines), with the text around it: the page (`page`, the name of its image), the line (`line`, counted from 1 on the
page), the `width` characters before it (`before`), the word as read (`match`) and the `width` characters after it
(`after`), the lines of a page joined by spaces. A word is found where it is a whole word, as
[`transcription_words`](@ref) cuts them, so that the places found are as many as [`word_frequencies`](@ref) counts.
"""
function concordance(pages, predictions, word::AbstractString; width::Integer = 40, fold_case::Bool = true)
	wanted = transcription_words(word; fold_case)
	length(wanted) == 1 || throw(ArgumentError("concordance looks for one word, not $(repr(word))"))
	wanted = only(wanted)
	found = NamedTuple{(:page, :line, :before, :match, :after), Tuple{String, Int, String, String, String}}[]
	for (page, lines) in zip(pages, predictions)
		texts = [Base.Unicode.normalize(text, :NFC) for text in line_texts(lines)]
		joined = join(texts, ' ')
		# where each line starts in the joined text, in characters
		starts = cumsum([1; [length(text) + 1 for text in texts[1:end-1]]])
		characters = collect(joined)
		at = 1
		while at <= length(characters)
			if !word_character(characters[at])
				at += 1
				continue
			end
			stop = at
			while stop < length(characters) && word_character(characters[stop + 1])
				stop += 1
			end
			candidate = String(characters[at:stop])
			if (fold_case ? lowercase(candidate) : candidate) == wanted
				before = String(characters[max(1, at - width):at-1])
				after = String(characters[stop+1:min(length(characters), stop + width)])
				push!(found, (page = basename(page isa Page ? page.image : String(page)), line = searchsortedlast(starts, at),
					before = before, match = candidate, after = after))
			end
			at = stop + 1
		end
	end
	found
end

"""
	show_concordance([io], found)

Prints each place of `found` ([`concordance`](@ref)) on a line of its own, the word in the middle: the text before it
right-aligned, the word, the text after it, then the page and the line.
"""
function show_concordance(io::IO, found)
	isempty(found) && return println(io, "Not found.")
	width = maximum(hit -> textwidth(hit.before), found)
	for hit in found
		println(io, " "^(width - textwidth(hit.before)), hit.before, " [", hit.match, "] ", hit.after, "   (", hit.page, ", line ", hit.line, ")")
	end
	println(io, length(found), length(found) == 1 ? " place" : " places")
end
show_concordance(found) = show_concordance(stdout, found)

"""
	uncertain_lines(pages, predictions; top = 20) -> Vector{NamedTuple}

The `top` lines read with the least confidence: each line of `pages` with its `Prediction` in `predictions`, scored by
the mean confidence of the characters read on it other than spaces, from 0 to 1, the lowest first. Gives, for each, the
page (`page`, the path of its image), the line (`line`, counted from 1 on the page, and `id`), its `confidence`, the
text read (`text`) and its `baseline` and `boundary` on the page, to draw it. Lines with no character read are left out.
"""
function uncertain_lines(pages, predictions; top::Integer = 20)
	lines = NamedTuple{(:page, :line, :id, :confidence, :text, :baseline, :boundary),
		Tuple{String, Int, String, Float64, String, Vector{NTuple{2, Int}}, Union{Nothing, Vector{NTuple{2, Int}}}}}[]
	for (page, read) in zip(pages, predictions)
		length(read) == length(page.lines) || throw(ArgumentError("$(basename(page.image)) has $(length(page.lines)) lines and $(length(read)) read"))
		for (index, (line, prediction)) in enumerate(zip(page.lines, read))
			confidences = [Float64(c.confidence) for c in prediction.characters if !isempty(strip(c.text))]
			isempty(confidences) && continue
			push!(lines, (page = page.image, line = index, id = line.id, confidence = sum(confidences) / length(confidences),
				text = prediction.text, baseline = line.baseline, boundary = line.boundary))
		end
	end
	first(sort!(lines; by = line -> line.confidence), top)
end

"""
	show_uncertain_lines([io], lines)

Prints `lines` ([`uncertain_lines`](@ref)), each with its page, its number on the page, its mean confidence in
percent and the text read.
"""
function show_uncertain_lines(io::IO, lines)
	isempty(lines) && return println(io, "No line read.")
	width = maximum(line -> textwidth(basename(line.page)), lines)
	println(io, rpad("Page", width), "   Line   Confidence   Text")
	for line in lines
		name = basename(line.page)
		println(io, name, " "^(width - textwidth(name)), lpad(line.line, 7), lpad(string(round(100line.confidence; digits = 1), " %"), 13), "   ", line.text)
	end
end
show_uncertain_lines(lines) = show_uncertain_lines(stdout, lines)
