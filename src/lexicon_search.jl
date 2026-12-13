# The beam search with a lexicon of the models trained with CTC (the models Kraken runs, PaddlePaddle's PP-OCRv6): a
# search for the best path through the network's outputs, as Tesseract's beam search is (RecodeBeamSearch, without its
# recoding), whose words are those of a lexicon where the network is unsure. Each word of a line, the characters
# between two spaces, is matched against the lexicon as Tesseract matches it against its graphs of punctuation, words
# and numbers: punctuation before and after, the lexicon's words between (several joined by a hyphen or an
# apostrophe), or a number. A word that does not match is allowed, its steps counted `ratio` times, as Tesseract counts
# the certainty of a word outside its lexicon kDictRatio (2.25) times, so that a word of the lexicon wins where the
# network hesitates between it and another, not where it is sure of the other.

"""
A lexicon made ready for the beam search of a model trained with CTC: a trie of its words (`children`, from each node
the node each character leads to; `ends`, whether a word ends at each node), each word in the model's Unicode form;
each label's text as the model writes it (`texts`), its characters in that form (`labels`), the other characters it
may stand for in the lexicon (`variants`: its compatibility form, as `ſ` for `s` and `ﬁ` for `fi`; `lowered`: those
in lower case, for a capital at the start of a word), and its kind (`kinds`: space, letter, digit, joiner or other);
`ratio`; the beam's `width` and the most labels tried at each step (`candidates`); a language model of characters
(`language`, or `nothing`), each label's characters in its Unicode form (`language_labels`), the weight of its
logarithms (`language_weight`) and what each character read adds (`insertion_bonus`); and a description.
"""
struct LexiconSearch
	children::Vector{Dict{Char, Int32}}
	ends::BitVector
	texts::Vector{String}
	labels::Vector{Vector{Char}}
	variants::Vector{Vector{Vector{Char}}}
	lowered::Vector{Vector{Vector{Char}}}
	kinds::Vector{UInt8}
	ratio::Float32
	width::Int
	candidates::Int
	language::Union{Nothing, CharacterLanguageModel}
	language_labels::Vector{Vector{Char}}
	language_weight::Float64
	insertion_bonus::Float64
	description::String
end

# The kinds of label
const LABEL_BLANK, LABEL_SPACE, LABEL_LETTER, LABEL_DIGIT, LABEL_JOINER, LABEL_OTHER = 0x00, 0x01, 0x02, 0x03, 0x04, 0x05

# The characters words are made of: letters, combining marks, and those of the private use area, where MUFI puts the
# abbreviations and letters of medieval Latin
word_character(c::Char) = isletter(c) || Base.Unicode.category_abbrev(c) in ("Mn", "Mc", "Me", "Co")

# The characters that join two words into one, or end a line in the middle of a word: hyphens, apostrophes, `¬`
joiner_character(c::Char) = Base.Unicode.category_abbrev(c) == "Pd" || c in ('\'', '’', '¬')

# The scripts written without spaces between words: Chinese and Japanese (unspaced), and Thai, Lao and Khmer
unspaced_script(c::Char) = unspaced(c) || '฀' <= c <= '໿' || 'ក' <= c <= '៿'

function label_kind(characters::Vector{Char})
	isempty(characters) && return LABEL_BLANK
	all(isspace, characters) && return LABEL_SPACE
	all(word_character, characters) && return LABEL_LETTER
	all(c -> Base.Unicode.category_abbrev(c) == "Nd", characters) && return LABEL_DIGIT
	length(characters) == 1 && joiner_character(characters[1]) && return LABEL_JOINER
	LABEL_OTHER
end

"""
	LexiconSearch(labels, lexicon; form = :NFC, ratio = 2.25, width = 16, candidates = 10, language_model = nothing,
		language_weight = 1.0, insertion_bonus = 0.0)

`lexicon` made ready for the beam search of a model whose output labels are `labels` (the blank, `""`, first): its
words in the Unicode form `form`, or, for a model that declares none (`nothing`), in NFC or else NFD, whichever its
labels write (a model may write é as e and a combining acute accent), each cut at the characters that are not letters (an apostrophe, a hyphen), the
pieces left being words; the words with a digit left out, as numbers are matched apart, and the words with a character
no label writes left out and counted. With `lexicon` `nothing`, a search without a lexicon, `ratio` 1. With a
`CharacterLanguageModel` (`language_model`), each character read adds `language_weight` times the logarithm of its
probability after those before it on the line, and `insertion_bonus`, and the end of the line the logarithm of its
probability, weighted the same way.
"""
function LexiconSearch(labels::AbstractVector{<:AbstractString}, lexicon::Union{Nothing, Lexicon};
		form::Union{Nothing, Symbol} = :NFC, ratio::Real = 2.25, width::Integer = 16, candidates::Integer = 10,
		language_model::Union{Nothing, CharacterLanguageModel} = nothing, language_weight::Real = 1.0,
		insertion_bonus::Real = 0.0)
	ratio >= 1 || throw(ArgumentError("ratio is at least 1, not $(ratio)."))
	width >= 1 && candidates >= 1 || throw(ArgumentError("width and candidates are at least 1."))
	language_weight >= 0 || throw(ArgumentError("language_weight is at least 0, not $(language_weight)."))
	lexicon === nothing && language_model === nothing && throw(ArgumentError("A search needs a lexicon or a language model."))
	# Without a lexicon, no word is outside it
	lexicon === nothing && (ratio = 1)
	normal(text) = collect(Base.Unicode.normalize(text, something(form, :NFC)))
	label_characters = [normal(label) for label in labels]
	kinds = label_kind.(label_characters)
	kinds[1] = LABEL_BLANK
	variants = Vector{Vector{Vector{Char}}}(undef, length(labels))
	lowered = Vector{Vector{Vector{Char}}}(undef, length(labels))
	for (i, characters) in enumerate(label_characters)
		compatible = normal(Base.Unicode.normalize(String(characters), :NFKC))
		variants[i] = compatible == characters || kinds[i] != LABEL_LETTER ? Vector{Char}[] : [compatible]
		lower = kinds[i] != LABEL_LETTER ? Vector{Char}[] : unique([lowercase.(characters), lowercase.(compatible)])
		lowered[i] = filter(l -> l != characters && l != compatible, lower)
	end
	written = Set{Char}(c for (cs, kind) in zip(label_characters, kinds) if kind == LABEL_LETTER for c in cs)
	for v in variants, cs in v, c in cs
		push!(written, c)
	end
	children = [Dict{Char, Int32}()]
	ends = falses(1)
	left_out = 0
	added = 0
	for word in (lexicon === nothing ? String[] : lexicon_words(lexicon))
		characters = normal(word)
		any(c -> Base.Unicode.category_abbrev(c) == "Nd", characters) && continue
		pieces = split(String(characters), !word_character; keepempty = false)
		isempty(pieces) && continue
		unwritten(pieces) = any(piece -> any(c -> c ∉ written, piece), pieces)
		if form === nothing && unwritten(pieces)
			pieces = split(Base.Unicode.normalize(String(characters), :NFD), !word_character; keepempty = false)
		end
		if unwritten(pieces)
			left_out += 1
			continue
		end
		for piece in pieces
			node = 1
			for c in piece
				next = get(children[node], c, Int32(0))
				if next == 0
					push!(children, Dict{Char, Int32}())
					push!(ends, false)
					next = Int32(length(children))
					children[node][c] = next
				end
				node = next
			end
			ends[node] = true
		end
		added += 1
	end
	words = lexicon === nothing ? nothing : "the lexicon $(lexicon.name) ($(added) word$(added == 1 ? "" : "s")" *
		(left_out > 0 ? ", $(left_out) the model's characters cannot write" : "") * (ratio == 2.25 ? ")" : ", ratio $(Float64(ratio)))")
	language = language_model === nothing ? nothing :
		"the language model $(language_model.name) (characters, order $(language_model.order), weight $(Float64(language_weight))" *
		(insertion_bonus == 0 ? ")" : ", insertion bonus $(Float64(insertion_bonus)))")
	description = "beam search with " * join(filter(!isnothing, [words, language]), " and ")
	language_labels = language_model === nothing ? Vector{Char}[] :
		[collect(replace(Base.Unicode.normalize(String(label), language_model.form), r"\s" => " ")) for label in labels]
	LexiconSearch(children, ends, String.(labels), label_characters, variants, lowered, kinds, Float32(ratio), width,
		candidates, language_model, language_labels, Float64(language_weight), Float64(insertion_bonus), description)
end

"""
What reading the label `label` after the characters `context` adds to a path's score, and the context after it: for
each of its characters, the language model's logarithm of its probability, weighted, and the insertion bonus; nothing
without a language model.
"""
function language_step(search::LexiconSearch, context::String, label::Int)
	model = search.language
	model === nothing && return 0.0, context
	score = 0.0
	for c in search.language_labels[label + 1]
		score += search.language_weight * character_log_probability(model, context, c) + search.insertion_bonus
		context = language_context(model, context, c)
	end
	score, context
end

# What the end of the line adds to the score of a path whose characters end with `context`
language_end(search::LexiconSearch, context::String) = search.language === nothing ? 0.0 :
	search.language_weight * character_log_probability(search.language, context, LINE_END)

# A character read by the beam search, and those read before it
struct SearchCharacter
	label::Int
	first::Int
	last::Int
	confidence::Float32
	prev::Union{Nothing, SearchCharacter}
end

# Where a path is in the word it reads, the characters since the last space: between words, in punctuation before a
# word, in a word of the lexicon (at a node of its trie), after a hyphen or an apostrophe that joins two words, in
# punctuation after a word, in a number, outside the lexicon, in punctuation after a word outside the lexicon (which
# counts once, as punctuation is not matched against the lexicon), or after a hyphen that cuts a word at the end of a line
const IN_SPACE, IN_LEAD, IN_WORD, IN_JOIN, IN_TRAIL, IN_NUMBER, IN_OUT, IN_OUT_TRAIL, IN_BROKEN =
	0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08

# A path of the beam: its score, the score of the steps of the word it is in (unscaled; outside the lexicon, of the
# punctuation after its letters), where it is in that word (and
# the node of the lexicon's trie in a word of the lexicon), its last label, whether its last step was the blank, its
# characters, and those the language model reads the next character after (its context)
struct SearchPath
	score::Float64
	word_score::Float64
	node::Int32
	phase::UInt8
	last::Int
	blank::Bool
	text::UInt64
	characters::Union{Nothing, SearchCharacter}
	context::String
end

# The trie's node after the characters `characters` from `node`, 0 if they leave it
function trie_walk(search::LexiconSearch, node::Int32, characters::Vector{Char})
	for c in characters
		node = get(search.children[node], c, Int32(0))
		node == 0 && return Int32(0)
	end
	node
end

# The trie's node after a label from `node`: its characters, or those it may stand for; in lower case too at the start
# of a word (`capital`)
function label_walk(search::LexiconSearch, node::Int32, label::Int, capital::Bool)
	next = trie_walk(search, node, search.labels[label + 1])
	next != 0 && return next
	for characters in search.variants[label + 1]
		next = trie_walk(search, node, characters)
		next != 0 && return next
	end
	if capital
		for characters in search.lowered[label + 1]
			next = trie_walk(search, node, characters)
			next != 0 && return next
		end
	end
	Int32(0)
end

function keep!(paths::Dict{Tuple{UInt64, Int, Bool, Int32, UInt8}, SearchPath}, path::SearchPath)
	key = (path.text, path.last, path.blank, path.node, path.phase)
	old = get(paths, key, nothing)
	(old === nothing || path.score > old.score) && (paths[key] = path)
	paths
end

# Whether a word left where `path` is matches the lexicon: a word of the lexicon unfinished, or cut by a hyphen
# (`broken`, unless at the end of the line), does not
unfinished(search::LexiconSearch, path::SearchPath; broken::Bool = true) =
	(path.phase == IN_WORD && !search.ends[path.node]) || (broken && path.phase == IN_BROKEN)

# The logarithm of the probability of label `k` at a step, taken only for the labels the search tries
log_probability(column::AbstractVector{Float32}, k::Integer) = log(max(Float64(column[k]), 1e-30))

"""
	lexicon_beam_search(search, probabilities) -> Vector{Character}

The characters of the best path through `probabilities` (labels, steps; the blank first) with the lexicon of `search`:
a path's score is the sum of the logarithms of the probabilities of its steps, those of a word that does not match the
lexicon counted `search.ratio` times, and, with a language model of characters, the weighted logarithms of the
probabilities of its characters and of the end of the line, with the insertion bonus of each character; each character
with the steps it spans and its greatest probability, as greedy decoding gives them. With a `ratio` of 1 and no
language model, or a language weight and insertion bonus of 0, the path is that of greedy decoding.
"""
function lexicon_beam_search(search::LexiconSearch, probabilities::AbstractMatrix{Float32})
	count, steps = size(probabilities)
	count == length(search.labels) || throw(ArgumentError("The model's outputs have $(count) labels, the lexicon's search $(length(search.labels))."))
	ratio = Float64(search.ratio)
	paths = [SearchPath(0.0, 0.0, Int32(0), IN_SPACE, 0, true, UInt64(0), nothing,
		search.language === nothing ? "" : string(LINE_START))]
	order = collect(1:count)
	tried = min(search.candidates + 1, count)
	for t in 1:steps
		column = view(probabilities, :, t)
		blank = log_probability(column, 1)
		# The labels tried at this step: the likeliest, the blank left out
		partialsortperm!(order, column, 1:tried; rev = true)
		candidates = [order[i] - 1 for i in 1:tried if order[i] != 1]
		next = Dict{Tuple{UInt64, Int, Bool, Int32, UInt8}, SearchPath}()
		for path in paths
			weight = path.phase == IN_OUT ? ratio : 1.0
			inword = path.phase != IN_SPACE
			# The blank
			keep!(next, SearchPath(path.score + weight * blank, path.word_score + (inword ? blank : 0.0), path.node,
				path.phase, path.last, true, path.text, path.characters, path.context))
			# The last label again, the same character
			if !path.blank && path.last != 0
				c = path.characters
				p = column[path.last + 1]
				again = log_probability(column, path.last + 1)
				keep!(next, SearchPath(path.score + weight * again, path.word_score + (inword ? again : 0.0),
					path.node, path.phase, path.last, false, path.text, SearchCharacter(c.label, c.first, t, max(c.confidence, p), c.prev),
					path.context))
			end
			# A new character
			for label in candidates
				(label == path.last && !path.blank) && continue
				character = SearchCharacter(label, t, t, column[label + 1], path.characters)
				text = path.text * 0x100000001b3 + UInt64(label)
				language, context = language_step(search, path.context, label)
				for (node, phase, score, word_score) in search_steps(search, path, label, log_probability(column, label + 1), ratio)
					keep!(next, SearchPath(score + language, word_score, node, phase, label, false, text, character, context))
				end
			end
		end
		paths = collect(Base.values(next))
		if length(paths) > search.width
			partialsort!(paths, 1:search.width; by = p -> -p.score)
			resize!(paths, search.width)
		end
	end
	# A word left unfinished at the end of the line does not match the lexicon; one cut by a hyphen there does; the
	# language model reads the end of the line
	final(path) = (unfinished(search, path; broken = false) ? path.score + (ratio - 1) * path.word_score : path.score) +
		language_end(search, path.context)
	best = paths[argmax(final.(paths))]
	characters = Character[]
	c = best.characters
	while c !== nothing
		push!(characters, Character(search.texts[c.label + 1], c.first, c.last, c.confidence))
		c = c.prev
	end
	reverse!(characters)
end

"""
The states a path may go on in with a new character `label` (its log-probability `lp`): each the trie's node, where the
path is in its word, its score and its word's score. A space ends the word; before a word of the lexicon, and after
it, punctuation; in it, letters that go on in the lexicon's trie, or a hyphen or apostrophe and another word; digits
and punctuation make a number. Anything else leaves the lexicon, the word's steps then counted `ratio` times from its
start, as are those of a word unfinished at a space. In a script written without spaces, a word of the lexicon may end
before a letter and another start, each word counted apart.
"""
function search_steps(search::LexiconSearch, path::SearchPath, label::Int, lp::Float64, ratio::Float64)
	kind = search.kinds[label + 1]
	phase = path.phase
	out = Tuple{Int32, UInt8, Float64, Float64}[]
	word_score = (phase == IN_SPACE ? 0.0 : path.word_score) + lp
	# The word leaves the lexicon with this character: its steps so far count ratio times
	leave() = phase == IN_OUT ? (Int32(0), IN_OUT, path.score + ratio * lp, word_score) :
		(Int32(0), IN_OUT, path.score + (ratio - 1) * path.word_score + ratio * lp, word_score)
	# Punctuation after the letters of a word outside the lexicon
	out_trail() = (Int32(0), IN_OUT_TRAIL, path.score + lp, phase == IN_OUT ? lp : word_score)
	# A word of the lexicon starts with this letter, its score `score` before it
	function start(score, capital)
		node = label_walk(search, Int32(1), label, capital)
		node == 0 ? (Int32(0), IN_OUT, score + ratio * lp, lp) : (node, IN_WORD, score + lp, lp)
	end
	# The score of the path with the word it is in ended
	ended() = unfinished(search, path) ? path.score + (ratio - 1) * path.word_score : path.score
	if kind == LABEL_SPACE
		push!(out, (Int32(0), IN_SPACE, ended() + lp, 0.0))
	elseif kind == LABEL_LETTER
		characters = search.labels[label + 1]
		unspaced_letter = unspaced_script(first(characters))
		if phase == IN_SPACE || phase == IN_LEAD
			node, next, score, _ = start(path.score, true)
			push!(out, next == IN_OUT ? (node, next, path.score + (ratio - 1) * (word_score - lp) + ratio * lp, word_score) :
				(node, next, score, word_score))
		elseif phase == IN_WORD
			node = label_walk(search, path.node, label, false)
			push!(out, node != 0 ? (node, IN_WORD, path.score + lp, word_score) : leave())
			search.ends[path.node] && unspaced_pair(search, path, characters) && push!(out, start(path.score, false))
		elseif phase == IN_JOIN
			node = label_walk(search, Int32(1), label, false)
			push!(out, node != 0 ? (node, IN_WORD, path.score + lp, word_score) : leave())
		elseif phase == IN_OUT
			push!(out, leave())
			unspaced_pair(search, path, characters) && push!(out, start(path.score, false))
		else
			# After punctuation, a number or a broken word, a letter leaves the lexicon, except in a script written
			# without spaces, where it starts another word
			push!(out, leave())
			unspaced_letter && push!(out, start(ended(), false))
		end
	elseif kind == LABEL_DIGIT
		push!(out, phase in (IN_SPACE, IN_LEAD, IN_NUMBER) ? (Int32(0), IN_NUMBER, path.score + lp, word_score) : leave())
	elseif kind == LABEL_JOINER
		if phase == IN_SPACE || phase == IN_LEAD
			push!(out, (Int32(0), IN_LEAD, path.score + lp, word_score))
		elseif phase == IN_NUMBER || phase == IN_TRAIL
			push!(out, (Int32(0), phase, path.score + lp, word_score))
		elseif phase == IN_JOIN
			push!(out, (Int32(0), IN_TRAIL, path.score + lp, word_score))
		elseif phase == IN_WORD
			push!(out, (Int32(0), search.ends[path.node] ? IN_JOIN : IN_BROKEN, path.score + lp, word_score))
		elseif phase == IN_OUT || phase == IN_OUT_TRAIL
			push!(out, out_trail())
		else
			push!(out, leave())
		end
	else
		if phase == IN_SPACE || phase == IN_LEAD
			push!(out, (Int32(0), IN_LEAD, path.score + lp, word_score))
		elseif phase == IN_NUMBER
			push!(out, (Int32(0), IN_NUMBER, path.score + lp, word_score))
		elseif phase == IN_TRAIL || phase == IN_JOIN || (phase == IN_WORD && search.ends[path.node])
			push!(out, (Int32(0), IN_TRAIL, path.score + lp, word_score))
		elseif phase == IN_OUT || phase == IN_OUT_TRAIL
			push!(out, out_trail())
		else
			push!(out, leave())
		end
	end
	out
end

# Whether the last character of `path` and the first of `characters` are both of scripts written without spaces
function unspaced_pair(search::LexiconSearch, path::SearchPath, characters::Vector{Char})
	c = path.characters
	(c === nothing || isempty(characters)) && return false
	previous = search.labels[c.label + 1]
	!isempty(previous) && unspaced_script(last(previous)) && unspaced_script(first(characters))
end

"""
	lexicon_decoding(model, lexicon; language_model = nothing, language_weight = 1.0, insertion_bonus = 0.0,
		ratio = 2.25) -> nothing or LexiconSearch

How a model trained with CTC decodes with `lexicon` and `language_model`: with neither (`lexicon` `:model` or
`nothing`, as these models hold no lexicon), greedily; with a `Lexicon`, a `CharacterLanguageModel` or both, by the
beam search with them, the lexicon's words in the model's Unicode form, a word outside it counted `ratio` times.
"""
function lexicon_decoding(model::AbstractRecogniser, lexicon; language_model = nothing, language_weight::Real = 1.0,
		insertion_bonus::Real = 0.0, ratio::Real = 2.25)
	lexicon === :model && (lexicon = nothing)
	lexicon === nothing || lexicon isa Lexicon || throw(ArgumentError("lexicon is :model, nothing or a Lexicon, not $(repr(lexicon))."))
	language_model === nothing || language_model isa CharacterLanguageModel ||
		throw(ArgumentError("language_model is nothing or a CharacterLanguageModel, not $(repr(language_model))."))
	lexicon === nothing && language_model === nothing && return nothing
	ctc_trained(model) || throw(ArgumentError("$(nameof(typeof(model))) is not trained with CTC: it reads without a lexicon or a language model of characters (lexicon = nothing, language_model = nothing)."))
	LexiconSearch(labels(model), lexicon; form = default_normalisation(model), language_model, language_weight,
		insertion_bonus, ratio)
end

"""
	ctc_trained(model::AbstractRecogniser) -> Bool

Whether the model gives, at each step of a line, the probabilities of its labels and of the blank (label 1), trained
with CTC, so that it can be decoded by a beam search with a lexicon: Kraken's models and PaddleOCR's do, PARSeq's
(autoregressive) do not.
"""
ctc_trained(model::AbstractRecogniser) = false
ctc_trained(model::LineRecogniser) = true
ctc_trained(model::PPOCRRecogniser) = true
ctc_trained(model::PyLaiaRecogniser) = true
