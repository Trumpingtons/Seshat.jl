# Ported from Hugging Face's tokenizers 0.23.3 (the BPE trainer, `BpeTrainer` and `Word::merge`; the Unigram model's
# `encode_optimized`, after SentencePiece's `unigram_model.cc`; the added tokens; the pre-tokenizers WhitespaceSplit and
# Metaspace, and the decoder Metaspace) and spm_precompiled 0.1.4 (the normaliser Precompiled, which reads
# SentencePiece's compiled rules of normalisation), Copyright The HuggingFace Team, Apache License 2.0, changed in being
# written in Julia: see NOTICE.md.
#
# The tokens a new TrOCR model may have other than its base's: XLM-RoBERTa's, the pieces of a SentencePiece Unigram
# vocabulary of 100 languages, and a byte-level BPE trained on the transcriptions of pages, as RoBERTa's was on English.

# ---------------------------------------------------------------------------------------------------------------------
# SentencePiece's normalisation
# ---------------------------------------------------------------------------------------------------------------------

"""
SentencePiece's rules of normalisation as compiled (`precompiled_charsmap`): a double-array trie of the texts they change
(`trie`) and the texts these become, each ended by a byte 0 (`normalized`).
"""
struct PrecompiledNormaliser
	trie::Vector{UInt32}
	normalized::Vector{UInt8}
end

function PrecompiledNormaliser(charsmap::AbstractVector{UInt8})
	units = Int(ltoh(only(reinterpret(UInt32, charsmap[1:4])))) ÷ 4
	trie = [ltoh(u) for u in reinterpret(UInt32, charsmap[5:4 + 4 * units])]
	PrecompiledNormaliser(trie, charsmap[5 + 4 * units:end])
end

"""The bytes of the Base64 text `text` (RFC 4648, its padding `=` and any space left out)."""
function base64_bytes(text::AbstractString)
	value(c) = 'A' <= c <= 'Z' ? c - 'A' : 'a' <= c <= 'z' ? c - 'a' + 26 : '0' <= c <= '9' ? c - '0' + 52 :
		c == '+' ? 62 : c == '/' ? 63 : error("$(repr(c)) is not a character of Base64.")
	bytes = UInt8[]
	bits, count = 0, 0
	for c in text
		(c == '=' || isspace(c)) && continue
		bits = ((bits << 6) | value(c)) & 0xffff
		count += 6
		if count >= 8
			count -= 8
			push!(bytes, UInt8((bits >> count) & 0xff))
		end
	end
	bytes
end

trie_offset(unit::UInt32) = Int((unit >> 10) << ((unit & (UInt32(1) << 9)) >> 6))
trie_label(unit::UInt32) = Int(unit & ((UInt32(1) << 31) | 0xff))
trie_leaf(unit::UInt32) = (unit >> 8) & 1 == 1
trie_value(unit::UInt32) = Int(unit & ((UInt32(1) << 31) - 1))

"""
What `text` becomes by the rules of `normaliser`, or `nothing`: the text of the shortest of its beginnings that the
trie holds, standing for the whole of `text`, as spm_precompiled's `transform` reads it.
"""
function precompiled_transform(normaliser::PrecompiledNormaliser, text::AbstractString)
	trie = normaliser.trie
	at = trie_offset(trie[1])
	for c in codeunits(text)
		c == 0 && break
		at = xor(at, Int(c))
		at + 1 <= length(trie) || return nothing
		unit = trie[at + 1]
		trie_label(unit) == c || return nothing
		at = xor(at, trie_offset(unit))
		if trie_leaf(unit)
			from = trie_value(trie[at + 1]) + 1
			to = something(findnext(iszero, normaliser.normalized, from), length(normaliser.normalized) + 1) - 1
			return String(normaliser.normalized[from:to])
		end
	end
	nothing
end

"""
`text` normalised by `normaliser`, as tokenizers' Precompiled normalises it: each grapheme cluster of fewer than 6
bytes changed whole when the rules change it, else each of its characters changed alone, or kept.
"""
function precompiled_normalise(normaliser::PrecompiledNormaliser, text::AbstractString)
	out = IOBuffer()
	for grapheme in Base.Unicode.graphemes(text)
		if ncodeunits(grapheme) < 6
			changed = precompiled_transform(normaliser, grapheme)
			changed === nothing || (write(out, changed); continue)
		end
		for c in grapheme
			changed = precompiled_transform(normaliser, string(c))
			changed === nothing ? write(out, c) : write(out, changed)
		end
	end
	String(take!(out))
end

# ---------------------------------------------------------------------------------------------------------------------
# A Unigram tokenizer, as XLM-RoBERTa's
# ---------------------------------------------------------------------------------------------------------------------

"""
A Unigram tokenizer of SentencePiece's, as XLM-RoBERTa's: the token of each piece (`ids`, the last where pieces repeat),
the score of each token (`scores`, from token 0), the length in bytes of the longest piece (`longest`), the unknown
token (`unk`) and its score (`unk_score`, 10 below the lowest), SentencePiece's rules of normalisation (`normaliser`,
or `nothing`), the added tokens, longest first (`added`), and the tokens that start (`bos`) and end (`eos`) a text.
"""
struct UnigramTokenizer
	ids::Dict{String, Int}
	scores::Vector{Float64}
	longest::Int
	unk::Int
	unk_score::Float64
	normaliser::Union{Nothing, PrecompiledNormaliser}
	added::Vector{Pair{String, Int}}
	bos::Int
	eos::Int
end

# A Unigram model of a tokenizer.json: of that type, or, written before models had their types, of a list of pieces
# with their scores, as tokenizers recognises one
unigram_model(model::AbstractDict) = get(model, "type", nothing) == "Unigram" || (!haskey(model, "type") && model["vocab"] isa AbstractVector)

# A Metaspace pre-tokenizer or decoder that writes a space as ▁ and puts one before each word
metaspace(m) = m isa AbstractDict && get(m, "type", "") == "Metaspace" && get(m, "replacement", "") == "▁" &&
	get(m, "add_prefix_space", true) != false && get(m, "prepend_scheme", "always") == "always" && get(m, "split", true) == true

"""
The Unigram tokenizer of a `tokenizer.json` (`t`, read from `path`), as XLM-RoBERTa's: SentencePiece's normalisation
(Precompiled), or none; the text split at its spaces (WhitespaceSplit) and a ▁ put before each word (Metaspace); a start
and an end put around the text (TemplateProcessing); no byte fallback.
"""
function unigram_tokenizer(t::AbstractDict, path::AbstractString)
	model, normaliser, pre, post = t["model"], t["normalizer"], t["pre_tokenizer"], t["post_processor"]
	unigram_model(model) && !get(model, "byte_fallback", false) ||
		error("$(path) is not a Unigram tokenizer without byte fallback, which Seshat reads.")
	normaliser === nothing || get(normaliser, "type", "") == "Precompiled" ||
		error("$(path) normalises its texts otherwise than by SentencePiece's rules (Precompiled), which Seshat does not read.")
	pre isa AbstractDict && get(pre, "type", "") == "Sequence" && length(pre["pretokenizers"]) == 2 &&
		get(pre["pretokenizers"][1], "type", "") == "WhitespaceSplit" && metaspace(pre["pretokenizers"][2]) ||
		error("$(path) does not split its texts at their spaces and put ▁ before each word, as XLM-RoBERTa's, which Seshat reads.")
	metaspace(t["decoder"]) || error("$(path) does not decode ▁ as a space (Metaspace), which Seshat reads.")
	post isa AbstractDict && get(post, "type", "") == "TemplateProcessing" && length(post["single"]) == 3 &&
		haskey(post["single"][1], "SpecialToken") && haskey(post["single"][2], "Sequence") && haskey(post["single"][3], "SpecialToken") ||
		error("$(path) does not put a start and an end around a text, which Seshat encodes.")
	special(k) = Int(only(post["special_tokens"][post["single"][k]["SpecialToken"]["id"]]["ids"]))
	ids = Dict{String, Int}()
	scores = Float64[]
	for (id, (piece, score)) in enumerate(model["vocab"])
		ids[piece] = id - 1
		push!(scores, Float64(score))
	end
	added = sort!([String(a["content"]) => Int(a["id"]) for a in t["added_tokens"]]; by = a -> -ncodeunits(first(a)))
	charsmap = normaliser === nothing ? nothing : PrecompiledNormaliser(base64_bytes(normaliser["precompiled_charsmap"]))
	UnigramTokenizer(ids, scores, maximum(ncodeunits, keys(ids)), Int(model["unk_id"]), minimum(scores) - 10.0, charsmap, added,
		special(1), special(3))
end

"""
The bytes of each token of the Unigram tokenizer of a `tokenizer.json` (`t`), from token 0, and which of them are
special: the text of each piece in UTF-8, ▁ written as a space, as the decoder Metaspace writes it; of each added token,
its text.
"""
function unigram_tokens(t::AbstractDict)
	tokens = [Vector{UInt8}(codeunits(replace(String(first(p)), '▁' => ' '))) for p in t["model"]["vocab"]]
	special = falses(length(tokens))
	for a in t["added_tokens"]
		id = Int(a["id"])
		while length(tokens) <= id
			push!(tokens, UInt8[])
			push!(special, true)
		end
		tokens[id + 1] = Vector{UInt8}(codeunits(String(a["content"])))
		special[id + 1] = get(a, "special", false)
	end
	tokens, special
end

"""
`text` cut at its added tokens, as tokenizers finds them in a text before normalising it: each part of the text
between them with `nothing`, each added token with its token; the longest where several start at the same place.
"""
function split_added(added::AbstractVector{Pair{String, Int}}, text::AbstractString)
	parts = Tuple{SubString{String}, Union{Nothing, Int}}[]
	text = String(text)
	i = start = firstindex(text)
	while i <= ncodeunits(text)
		found = findfirst(a -> startswith(SubString(text, i), first(a)), added)
		if found === nothing
			i = nextind(text, i)
		else
			i > start && push!(parts, (SubString(text, start, prevind(text, i)), nothing))
			content, id = added[found]
			push!(parts, (SubString(text, i, i + ncodeunits(content) - 1), id))
			i += ncodeunits(content)
			start = i
		end
	end
	start <= ncodeunits(text) && push!(parts, (SubString(text, start), nothing))
	parts
end

# Rust's char::is_whitespace, Unicode's White_Space: Julia's isspace and the separators of lines and paragraphs
white_space(c::AbstractChar) = isspace(c) || c == ' ' || c == ' '

"""
The pieces of the word `word` (a ▁ before it), cut before each ▁, as tokenizers splits it (`MergedWithNext`): each ▁
with the text after it, a ▁ followed by another alone.
"""
function metaspace_pieces(word::AbstractString)
	word = String(word)
	segments = Tuple{Int, Int, Bool}[]
	last_offset = 0
	for (i, c) in pairs(word)
		b = i - 1
		if c == '▁'
			last_offset < b && push!(segments, (last_offset, b, false))
			push!(segments, (b, b + ncodeunits(c), true))
			last_offset = b + ncodeunits(c)
		end
	end
	last_offset < ncodeunits(word) && push!(segments, (last_offset, ncodeunits(word), false))
	merged = Tuple{Int, Int}[]
	previous_match = false
	for (from, to, matched) in Iterators.reverse(segments)
		if matched && !previous_match && !isempty(merged)
			merged[end] = (from, last(merged[end]))
		else
			push!(merged, (from, to))
		end
		previous_match = matched
	end
	[String(codeunits(word)[from + 1:to]) for (from, to) in Iterators.reverse(merged)]
end

"""
The tokens of the piece `piece`, the best path through it (`encode_optimized`): of the pieces of the vocabulary each
part of it may be, those whose scores sum highest, a character no piece starts with the unknown token at its score;
side by side unknown characters one unknown token.
"""
function unigram_ids(tokenizer::UnigramTokenizer, piece::AbstractString)
	piece = String(piece)
	n = ncodeunits(piece)
	n == 0 && return Int[]
	score = zeros(Float64, n + 1)
	from = fill(-1, n + 1)
	token = zeros(Int, n + 1)
	reach(stop, candidate, id, start) =
		if from[stop + 1] < 0 || candidate > score[stop + 1]
			score[stop + 1], from[stop + 1], token[stop + 1] = candidate, start, id
		end
	start = 0
	while start < n
		so_far = score[start + 1]
		width = nextind(piece, start + 1) - (start + 1)
		single = false
		stop = start + width
		while stop <= min(n, start + tokenizer.longest)
			id = get(tokenizer.ids, SubString(piece, start + 1, prevind(piece, stop + 1)), nothing)
			if id !== nothing
				reach(stop, tokenizer.scores[id + 1] + so_far, id, start)
				stop - start == width && (single = true)
			end
			stop >= n && break
			stop = nextind(piece, stop + 1) - 1
		end
		single || reach(start + width, tokenizer.unk_score + so_far, tokenizer.unk, start)
		start += width
	end
	pieces = String[]
	unknown = String[]
	stop = n
	while stop > 0
		start = from[stop + 1]
		text = String(codeunits(piece)[start + 1:stop])
		if token[stop + 1] == tokenizer.unk
			push!(unknown, text)
		else
			isempty(unknown) || (push!(pieces, join(reverse(unknown))); empty!(unknown))
			push!(pieces, text)
		end
		stop = start
	end
	isempty(unknown) || push!(pieces, join(reverse(unknown)))
	[get(tokenizer.ids, p, tokenizer.unk) for p in Iterators.reverse(pieces)]
end

"""
	encode(tokenizer::UnigramTokenizer, text) -> Vector{Int}

The tokens of `text`, as tokenizers encodes it with XLM-RoBERTa's tokenizer: its added tokens found first; the rest
normalised by SentencePiece's rules, split at its spaces, a ▁ put before each word, cut before each ▁ and read by
Unigram ([`unigram_ids`](@ref)); the start and the end around them.
"""
function encode(tokenizer::UnigramTokenizer, text::AbstractString)
	tokens = [tokenizer.bos]
	for (part, id) in split_added(tokenizer.added, text)
		if id !== nothing
			push!(tokens, id)
			continue
		end
		normalised = tokenizer.normaliser === nothing ? String(part) : precompiled_normalise(tokenizer.normaliser, part)
		for word in split(normalised, white_space; keepempty = false)
			for piece in metaspace_pieces(startswith(word, '▁') ? word : "▁" * word)
				append!(tokens, unigram_ids(tokenizer, piece))
			end
		end
	end
	push!(tokens, tokenizer.eos)
end

# ---------------------------------------------------------------------------------------------------------------------
# A byte-level BPE trained on transcriptions
# ---------------------------------------------------------------------------------------------------------------------

# RoBERTa's special tokens, in their order: the start, the padding, the end, the unknown and the mask
const ROBERTA_SPECIALS = ["<s>", "<pad>", "</s>", "<unk>", "<mask>"]

"""
The pairs of `word` (the tokens of a word) where `a` and `b` stand side by side, each joined into `new`, from the left,
and how the count of each pair of its tokens changes, as tokenizers' `Word::merge`.
"""
function merge_word!(word::Vector{Int}, a::Int, b::Int, new::Int)
	changes = Tuple{Tuple{Int, Int}, Int}[]
	i = 1
	while i <= length(word)
		if word[i] == a && i < length(word) && word[i + 1] == b
			if i > 1
				push!(changes, ((word[i - 1], a), -1))
				push!(changes, ((word[i - 1], new), 1))
			end
			word[i] = new
			deleteat!(word, i + 1)
			if i < length(word)
				push!(changes, ((b, word[i + 1]), -1))
				push!(changes, ((new, word[i + 1]), 1))
			end
		end
		i += 1
	end
	changes
end

# The order of the queue of merges: the most frequent pair first, of pairs as frequent the one of the lower tokens
merge_before(x, y) = x.count != y.count ? x.count > y.count : x.pair < y.pair

function merge_push!(queue::Vector, item)
	push!(queue, item)
	i = length(queue)
	while i > 1 && merge_before(queue[i], queue[i ÷ 2])
		queue[i], queue[i ÷ 2] = queue[i ÷ 2], queue[i]
		i ÷= 2
	end
	queue
end

function merge_pop!(queue::Vector)
	top = queue[1]
	last_item = pop!(queue)
	if !isempty(queue)
		queue[1] = last_item
		i = 1
		while true
			best = i
			for child in (2i, 2i + 1)
				child <= length(queue) && merge_before(queue[child], queue[best]) && (best = child)
			end
			best == i && break
			queue[i], queue[best] = queue[best], queue[i]
			i = best
		end
	end
	top
end

"""
	train_bpe(texts; vocabulary, specials = ROBERTA_SPECIALS) -> (pieces, merges)

A byte-level BPE of `vocabulary` tokens at most, trained on `texts` as tokenizers' `BpeTrainer` trains RoBERTa's kind
of tokenizer: each text split by GPT-2's pre-tokenizer, its words counted, their bytes written in the byte-level
alphabet; the tokens the `specials`, then the 256 characters of that alphabet in the order of their code points; then,
again and again, the pair of tokens side by side most frequent in the words (of pairs as frequent, the one of the lower
tokens) joined into a new token, until there are `vocabulary` tokens or no pair is left. The text of each token, from
token 0 (`pieces`), and the merges in their order (`merges`).
"""
function train_bpe(texts; vocabulary::Integer, specials::AbstractVector{<:AbstractString} = ROBERTA_SPECIALS)
	characters = Vector{Char}(undef, 256)
	for (c, b) in byte_level_bytes()
		characters[b + 1] = c
	end
	counts = Dict{String, Int}()
	for text in texts, m in eachmatch(GPT2_SPLIT, text)
		word = String([characters[b + 1] for b in codeunits(m.match)])
		counts[word] = get(counts, word, 0) + 1
	end
	pieces = String[]
	ids = Dict{String, Int}()
	add!(piece) = haskey(ids, piece) || (push!(pieces, piece); ids[piece] = length(pieces) - 1)
	foreach(add!, specials)
	foreach(c -> add!(string(c)), sort(characters))
	words = [[ids[string(c)] for c in word] for word in keys(counts)]
	frequency = collect(values(counts))
	pair_counts = Dict{Tuple{Int, Int}, Int}()
	positions = Dict{Tuple{Int, Int}, Set{Int}}()
	for (i, word) in enumerate(words), k in 1:length(word) - 1
		pair = (word[k], word[k + 1])
		pair_counts[pair] = get(pair_counts, pair, 0) + frequency[i]
		push!(get!(Set{Int}, positions, pair), i)
	end
	queue = NamedTuple{(:count, :pair, :positions), Tuple{Int, Tuple{Int, Int}, Set{Int}}}[]
	enqueue!() = (for (pair, at) in positions
		pair_counts[pair] > 0 && merge_push!(queue, (count = pair_counts[pair], pair = pair, positions = at))
	end; empty!(positions))
	enqueue!()
	merges = Tuple{String, String}[]
	while length(pieces) < vocabulary && !isempty(queue)
		top = merge_pop!(queue)
		if top.count != pair_counts[top.pair]
			merge_push!(queue, (count = pair_counts[top.pair], pair = top.pair, positions = top.positions))
			continue
		end
		top.count < 1 && break
		a, b = top.pair
		new = pieces[a + 1] * pieces[b + 1]
		add!(new)
		push!(merges, (pieces[a + 1], pieces[b + 1]))
		for i in top.positions, (pair, change) in merge_word!(words[i], a, b, ids[new])
			pair_counts[pair] = get(pair_counts, pair, 0) + change * frequency[i]
			change > 0 && push!(get!(Set{Int}, positions, pair), i)
		end
		enqueue!()
	end
	pieces, merges
end

"""
The `tokenizer.json` of a byte-level BPE of the tokens `pieces` and the merges `merges` ([`train_bpe`](@ref)), in the
form of `template`, RoBERTa's (as TrOCR's): its normaliser, pre-tokenizer, decoder and settings kept; its added tokens
those of `specials`, each with the settings of the template's of the same text, and the start and end of its
post-processor theirs.
"""
function bpe_tokenizer_json(template::AbstractDict, pieces::AbstractVector{<:AbstractString},
		merges::AbstractVector{<:Tuple}; specials::AbstractVector{<:AbstractString} = ROBERTA_SPECIALS)
	t = deepcopy(template)
	vocab = Dict{String, Any}()
	for (id, piece) in enumerate(pieces)
		vocab[piece] = id - 1
	end
	t["model"]["vocab"] = vocab
	t["model"]["merges"] = [[a, b] for (a, b) in merges]
	given = Dict(String(a["content"]) => a for a in template["added_tokens"])
	t["added_tokens"] = [merge(Dict{String, Any}(get(given, s, Dict("special" => true, "single_word" => false, "lstrip" => false,
		"rstrip" => false, "normalized" => false))), Dict{String, Any}("id" => id - 1, "content" => s)) for (id, s) in enumerate(specials)]
	post = t["post_processor"]
	post["cls"] = [post["cls"][1], findfirst(==(post["cls"][1]), pieces) - 1]
	post["sep"] = [post["sep"][1], findfirst(==(post["sep"][1]), pieces) - 1]
	t
end

# ---------------------------------------------------------------------------------------------------------------------
# A WordPiece tokenizer of single characters, as NDLkotenOCR's
# ---------------------------------------------------------------------------------------------------------------------

"""
A WordPiece tokenizer whose pre-tokenizer cuts a text into single characters, as NDLkotenOCR's: the token of each piece
(`ids`), the unknown token (`unk`), the added tokens, longest first (`added`), and the tokens that start (`bos`) and end
(`eos`) a text.
"""
struct CharacterTokenizer
	ids::Dict{String, Int}
	unk::Int
	added::Vector{Pair{String, Int}}
	bos::Int
	eos::Int
end

"""
The WordPiece tokenizer of a `tokenizer.json` (`t`, read from `path`) as NDLkotenOCR's: BERT's normaliser, its text
cleaned, without lower case or accents stripped; split at its spaces (Whitespace) and into single characters (Split of
the pattern `.`, each isolated); a start and an end put around the text (TemplateProcessing).
"""
function character_tokenizer(t::AbstractDict, path::AbstractString)
	model, normaliser, pre, post = t["model"], t["normalizer"], t["pre_tokenizer"], t["post_processor"]
	normaliser isa AbstractDict && get(normaliser, "type", "") == "BertNormalizer" && get(normaliser, "clean_text", true) == true &&
		get(normaliser, "lowercase", true) == false && get(normaliser, "strip_accents", nothing) in (false, nothing) ||
		error("$(path) does not normalise its texts as BERT's normaliser, cleaned, without lower case, which Seshat encodes.")
	split_one(p) = get(p, "type", "") == "Split" && get(p["pattern"], "Regex", nothing) == "." && get(p, "behavior", "") == "Isolated" &&
		get(p, "invert", false) == false
	pre isa AbstractDict && get(pre, "type", "") == "Sequence" && length(pre["pretokenizers"]) == 2 &&
		get(pre["pretokenizers"][1], "type", "") == "Whitespace" && split_one(pre["pretokenizers"][2]) ||
		error("$(path) does not cut its texts into single characters, which Seshat encodes of a WordPiece tokenizer.")
	post isa AbstractDict && get(post, "type", "") == "TemplateProcessing" && length(post["single"]) == 3 ||
		error("$(path) does not put a start and an end around a text, which Seshat encodes.")
	special(k) = Int(only(post["special_tokens"][post["single"][k]["SpecialToken"]["id"]]["ids"]))
	ids = Dict{String, Int}(String(piece) => Int(id) for (piece, id) in model["vocab"])
	added = sort!([String(a["content"]) => Int(a["id"]) for a in t["added_tokens"]]; by = a -> -ncodeunits(first(a)))
	CharacterTokenizer(ids, ids[model["unk_token"]], added, special(1), special(3))
end

# BERT's normaliser: a character of category other (control, format, unassigned, private use, surrogate) but a tab or a
# line break dropped, as the NUL and U+FFFD are; the rest kept, spaces as they come, as the pre-tokenizer drops them
bert_dropped(c::Char) = c == '\0' || c == '�' ||
	(!(c in ('\t', '\n', '\r')) && Base.Unicode.category_code(c) in (Base.Unicode.UTF8PROC_CATEGORY_CC, Base.Unicode.UTF8PROC_CATEGORY_CF,
		Base.Unicode.UTF8PROC_CATEGORY_CN, Base.Unicode.UTF8PROC_CATEGORY_CO, Base.Unicode.UTF8PROC_CATEGORY_CS))

"""
	encode(tokenizer::CharacterTokenizer, text) -> Vector{Int}

The tokens of `text`, as tokenizers encodes it with NDLkotenOCR's tokenizer: its added tokens found first; in the rest,
BERT's cleaning, then each character that is not a space its piece, or the unknown token; the start and the end
around them.
"""
function encode(tokenizer::CharacterTokenizer, text::AbstractString)
	tokens = [tokenizer.bos]
	for (part, id) in split_added(tokenizer.added, text)
		if id !== nothing
			push!(tokens, id)
			continue
		end
		for c in part
			(bert_dropped(c) || white_space(c)) && continue
			push!(tokens, get(tokenizer.ids, string(c), tokenizer.unk))
		end
	end
	push!(tokens, tokenizer.eos)
end
