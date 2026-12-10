# A lexicon, the list of whole words a reading prefers, kept apart from any model: read from a file of words, from a
# model of tessdata_best, or joined from several, and given to `recognise` with any model whose decoding takes one.
# Turned into Tesseract's graphs of words as Tesseract turns a file of words given with --user-words (Trie,
# src/dict/trie.cpp of Tesseract 5.1.0, Apache License 2.0), each word written in the model's characters as
# UNICHARSET::encode_string writes it.

"""
The lexicon of a model of tessdata_best as its file holds it: the name of the model, its graphs of punctuation, words
and numbers (parts 18 to 20 of the file) and its characters (part 21), which say what the graphs' letters are.
"""
struct TesseractLexicon
	language::String
	parts::Dict{Int, Vector{UInt8}}
	characters::Vector{TessCharacter}
end

"""
	Lexicon

A list of whole words that a reading prefers, kept apart from any model: its `name`, and its words, those it was made
of (`own`), and, when it holds the lexicon of a model of tessdata_best (`tesseract`), the graphs of that model as its
file holds them, whose words `lexicon_words` lists with the others. Made with `Lexicon(words)`, `Lexicon(path)` (a file of
words, one to a line, as Tesseract's `--user-words` takes) or `Lexicon(model)` (the lexicon of a model of
tessdata_best); joined with `∪`. Given to `recognise` as `lexicon`; the words are kept in Unicode's NFC form and
written in each model's characters and form when it reads.
"""
struct Lexicon
	name::String
	own::Vector{String}
	tesseract::Union{Nothing, TesseractLexicon}
end

function Base.show(io::IO, lexicon::Lexicon)
	print(io, "Lexicon(", repr(lexicon.name), ", ", length(lexicon_words(lexicon)), " words)")
end

"""The words of `text`, one to a line, in Unicode's NFC form, without blank lines and the spaces around them."""
clean_words(lines) = unique!(sort!([Base.Unicode.normalize(String(strip(line)), :NFC) for line in lines if !isempty(strip(line))]))

"""
	Lexicon(words::AbstractVector{<:AbstractString}; name = "words")
	Lexicon(path::AbstractString; name = basename(path))

A lexicon of `words`, or of the words of the text file at `path`, one to a line, as Tesseract's `--user-words` takes
them.
"""
Lexicon(words::AbstractVector{<:AbstractString}; name::AbstractString = "words") =
	Lexicon(String(name), clean_words(words), nothing)

function Lexicon(path::AbstractString; name::AbstractString = basename(path))
	isfile(path) || throw(ArgumentError("There is no file of words $(path)."))
	Lexicon(String(name), clean_words(eachline(path)), nothing)
end

Lexicon(lexicon::TesseractLexicon) = Lexicon(lexicon.language, String[], lexicon)

"""
	a ∪ b

The lexicon of the words of both `a` and `b`; the graphs of a model of tessdata_best, which one of them may hold, are
kept as they are, and the other's words are added to them as Tesseract adds the words of `--user-words`.
"""
function Base.union(a::Lexicon, b::Lexicon)
	(a.tesseract !== nothing && b.tesseract !== nothing && a.tesseract.language != b.tesseract.language) &&
		throw(ArgumentError("Two lexicons of different models of tessdata_best, $(a.tesseract.language) and $(b.tesseract.language), cannot be joined: join one with the words of the other, Lexicon(lexicon_words(b)) ∪ a."))
	tesseract = something(a.tesseract, b.tesseract, Some(nothing))
	own = sort!(union(a.own, b.own))
	Lexicon(a.name * " ∪ " * b.name, own, tesseract)
end

"""
	lexicon_words(lexicon) -> Vector{String}

The words of `lexicon`, sorted: those of the model of tessdata_best it holds, if any, and those it was made of or
joined with.
"""
function lexicon_words(lexicon::Lexicon)
	lexicon.tesseract === nothing && return lexicon.own
	sort!(union(tesseract_lexicon_words(lexicon.tesseract), lexicon.own))
end

# The words of a model's graph of words (part 19), each the text of its characters, in Unicode's NFC form
function tesseract_lexicon_words(lexicon::TesseractLexicon)
	haskey(lexicon.parts, 19) || return String[]
	dawg = tess_dawg(lexicon.parts[19], TESS_DAWG_WORD, TESS_SYSTEM_DAWG_PERM)
	texts = [c.text for c in lexicon.characters]
	found = Set{String}()
	letters = Int[]
	# Depth first from the first node: each edge that ends a word gives one
	function walk(node::Int64)
		(node == TESS_NO_EDGE || !tess_occupied(dawg, node)) && return
		edge = node
		while true
			push!(letters, tess_letter(dawg, edge))
			if tess_end_of_word(dawg, edge)
				all(<(length(texts)), letters) && push!(found, Base.Unicode.normalize(join(texts[l + 1] for l in letters), :NFC))
			end
			child = tess_next_node(dawg, edge)
			child != 0 && walk(child)
			pop!(letters)
			last = tess_last_edge(dawg, edge)
			edge += 1
			last && break
		end
	end
	walk(Int64(0))
	sort!(collect(found))
end

# ---------------------------------------------------------------------------------------------------------------------
# A word in a model of Tesseract's characters, and words as one of Tesseract's graphs
# ---------------------------------------------------------------------------------------------------------------------

# UNICHARSET::CleanupString: the tatweel dropped, the ligatures fi and fl parted
tess_cleanup(text::AbstractString) = replace(text, "ـ" => "", "ﬁ" => "fi", "ﬂ" => "fl")

"""
UNICHARSET::encode_string, giving up at the first failure: the characters (ids) that write `text`, found depth first,
the shortest character first, as Tesseract writes a word of its `--user-words`; `nothing` if they cannot write it all.
"""
function tess_encode(ids::Dict{String, Int}, text::AbstractString)
	bytes = codeunits(String(text))
	n = length(bytes)
	step(i) = i > n ? 1 : (b = bytes[i]; b < 0x80 ? 1 : b < 0xe0 ? 2 : b < 0xf0 ? 3 : 4)
	key(i, length) = String(bytes[i:i + length - 1])
	# UNICHARMAP::minmatch: the shortest run of bytes from i that is a character
	function minmatch(i)
		for length in 1:min(30, n - i + 1)
			haskey(ids, key(i, length)) && return length
		end
		0
	end
	encoding = Int[]
	function search(i)
		i > n && return true
		length = minmatch(i)
		(length == 0 || i + length - 1 > n) && return false
		while length <= 30 && i + length - 1 <= n
			id = get(ids, key(i, length), nothing)
			if id !== nothing
				push!(encoding, id)
				search(i + length) && return true
				pop!(encoding)
			end
			length += step(i + length)
		end
		false
	end
	search(1) ? encoding : nothing
end

tess_ids(characters::Vector{TessCharacter}) = Dict(c.text => i - 1 for (i, c) in Iterators.reverse(collect(enumerate(characters))))

"""
The words of `texts` in the characters of a model of Tesseract (Trie::add_word_list): each cleaned and encoded, the
words its characters cannot write left out and counted; a word with a character written from right to left reversed,
each character mirrored. Returns the words as ids and the count left out.
"""
function tess_word_ids(characters::Vector{TessCharacter}, texts::AbstractVector{<:AbstractString})
	ids = tess_ids(characters)
	words = Vector{Int}[]
	missing_ = 0
	for text in texts
		encoded = tess_encode(ids, tess_cleanup(text))
		if encoded === nothing || isempty(encoded)
			missing_ += 1
			continue
		end
		if any(id -> characters[id + 1].direction in (1, 13), encoded)
			encoded = [characters[id + 1].mirror for id in Iterators.reverse(encoded)]
		end
		push!(words, encoded)
	end
	words, missing_
end

"""
A graph of words (as Tesseract's SquishedDawg) of `words`, each a vector of character ids from 0, for a model of
`count` characters: a trie, each node's edges together, the first node's sorted by letter, each edge one letter with
whether a word ends there; the same answers as the Trie Tesseract builds for `--user-words`.
"""
function tess_trie_dawg(words::Vector{Vector{Int}}, count::Int, kind::Int, permuter::Int8)
	# The trie: each node a sorted dictionary of letters to (ends a word, child node)
	children = [Dict{Int, Int}()]
	ends = [Set{Int}()]
	for word in words
		node = 1
		for (i, letter) in enumerate(word)
			if i == length(word)
				push!(ends[node], letter)
				get!(children[node], letter, 0)
			else
				child = get(children[node], letter, 0)
				if child == 0
					push!(children, Dict{Int, Int}())
					push!(ends, Set{Int}())
					child = length(children)
					children[node][letter] = child
				end
				node = child
			end
		end
	end
	# Each node's first edge, the nodes laid out breadth first
	order = [1]
	first_edge = zeros(Int, length(children))
	position = 0
	k = 1
	while k <= length(order)
		node = order[k]
		first_edge[node] = position
		position += max(length(children[node]), 1)
		for letter in sort!(collect(keys(children[node])))
			child = children[node][letter]
			child != 0 && push!(order, child)
		end
		k += 1
	end
	flag_start = ceil(Int, log(count + 1.0) / log(2.0))
	next_start = flag_start + 3
	letter_mask = ~(~UInt64(0) << flag_start)
	next_mask = ~UInt64(0) << next_start
	edges = fill(next_mask, position)
	for node in order
		letters = sort!(collect(keys(children[node])))
		for (j, letter) in enumerate(letters)
			child = children[node][letter]
			next = child == 0 ? 0 : first_edge[child]
			flags = UInt64(j == length(letters) ? 1 : 0) | UInt64(letter in ends[node] ? 4 : 0)
			edges[first_edge[node] + j] = UInt64(letter) | (flags << flag_start) | (UInt64(next) << next_start)
		end
	end
	dawg = TessDawg(kind, permuter, edges, flag_start, next_start, letter_mask, next_mask, 0)
	TessDawg(kind, permuter, edges, flag_start, next_start, letter_mask, next_mask, tess_forward_edges(dawg, Int64(0)))
end

"""
	tess_dict(model, lexicon) -> (TessDict or nothing, words left out)

The lexicon a model of tessdata_best reads with: `:model`, its own (its graphs of punctuation, words and numbers);
`nothing`, none; a `Lexicon` that holds this model's graphs, those graphs with the lexicon's other words added as
Tesseract adds those of `--user-words`; any other `Lexicon`, its words in place of the model's, with the model's graphs
of punctuation and numbers. The words its characters cannot write are left out and counted.
"""
function tess_dict(model::TessModel, language::AbstractString, lexicon)
	lexicon === nothing && return nothing, 0
	lexicon === :model && return tess_dict(model), 0
	lexicon isa Lexicon || throw(ArgumentError("lexicon is :model, nothing or a Lexicon, not $(repr(lexicon))."))
	count = length(model.characters)
	dawgs = TessDawg[]
	punctuation = -1
	own = lexicon.own
	if haskey(model.parts, 18)
		push!(dawgs, tess_dawg(model.parts[18], TESS_DAWG_PUNCTUATION, TESS_PUNC_PERM))
		punctuation = 0
	end
	held = lexicon.tesseract !== nothing && lexicon.tesseract.language == language &&
		lexicon.tesseract.parts == Dict(k => v for (k, v) in model.parts if k in 18:21)
	left_out = 0
	if held
		haskey(model.parts, 19) && push!(dawgs, tess_dawg(model.parts[19], TESS_DAWG_WORD, TESS_SYSTEM_DAWG_PERM))
	else
		# The lexicon's words in place of the model's, as wordlist2dawg and combine_tessdata replace them
		texts = lexicon.tesseract === nothing ? own : lexicon_words(lexicon)
		ids, left_out = tess_word_ids(model.characters, texts)
		isempty(ids) || push!(dawgs, tess_trie_dawg(ids, count, TESS_DAWG_WORD, TESS_SYSTEM_DAWG_PERM))
		own = String[]
	end
	haskey(model.parts, 20) && push!(dawgs, tess_dawg(model.parts[20], TESS_DAWG_NUMBER, TESS_NUMBER_PERM))
	if !isempty(own)
		# Dict::LoadLSTM: the words of --user-words, a graph of their own after the others
		ids, left_out = tess_word_ids(model.characters, sort(own; by = text -> -ncodeunits(text)))
		isempty(ids) || push!(dawgs, tess_trie_dawg(ids, count, TESS_DAWG_WORD, TESS_USER_DAWG_PERM))
	end
	isempty(dawgs) && return nothing, left_out
	successors = [[j - 1 for j in eachindex(dawgs) if TESS_SUCCESSORS[d.kind + 1, dawgs[j].kind + 1]] for d in dawgs]
	TessDict(dawgs, punctuation, successors, BitVector(tess_isdigit(c) for c in model.characters)), left_out
end
