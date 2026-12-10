# Tesseract's lexicon as its beam search consults it (Dict, with its SquishedDawg graphs, src/dict of Tesseract
# 5.1.0), ported to Julia: the graphs of words, punctuation and numbers of a .traineddata file, and how a character
# continues a word in them (Dict::def_letter_is_okay). Tesseract is under the Apache License 2.0.

const TESS_NO_EDGE = Int64(-1)

# DawgType
const TESS_DAWG_PUNCTUATION, TESS_DAWG_WORD, TESS_DAWG_NUMBER, TESS_DAWG_PATTERN = 0, 1, 2, 3

# kDawgSuccessors: which graphs a word may go on in from each
const TESS_SUCCESSORS = Bool[
	false true true false
	true false false false
	true false false false
	false false false false
]

"""
A graph of words (SquishedDawg): its kind (punctuation, words, numbers), the permuter its words get, and its edges,
each a letter, flags (last edge of its node, backward, end of a word) and the node it goes to, packed in 64 bits.
"""
struct TessDawg
	kind::Int
	permuter::Int8
	edges::Vector{UInt64}
	flag_start::Int
	next_start::Int
	letter_mask::UInt64
	next_mask::UInt64
	node0::Int
end

"""A graph of a .traineddata file, as SquishedDawg::read_squished_dawg reads it."""
function tess_dawg(bytes::Vector{UInt8}, kind::Int, permuter::Int8)
	file = TessFile(bytes)
	tess_read(file, Int16) == 42 || error("This is not one of Tesseract's graphs of words.")
	characters = Int(tess_read(file, Int32))
	count = Int(tess_read(file, Int32))
	edges = tess_read(file, UInt64, count)
	# Dawg::init: the letters take the bits of the count of characters and one more, then three flags, then the node
	flag_start = ceil(Int, log(characters + 1.0) / log(2.0))
	next_start = flag_start + 3
	letter_mask = ~(~UInt64(0) << flag_start)
	next_mask = ~UInt64(0) << next_start
	dawg = TessDawg(kind, permuter, edges, flag_start, next_start, letter_mask, next_mask, 0)
	TessDawg(kind, permuter, edges, flag_start, next_start, letter_mask, next_mask, tess_forward_edges(dawg, 0))
end

tess_occupied(d::TessDawg, edge::Int64) = d.edges[edge + 1] != d.next_mask
tess_last_edge(d::TessDawg, edge::Int64) = d.edges[edge + 1] & (UInt64(1) << d.flag_start) != 0
tess_end_of_word(d::TessDawg, edge::Int64) = d.edges[edge + 1] & (UInt64(4) << d.flag_start) != 0
tess_letter(d::TessDawg, edge::Int64) = Int(d.edges[edge + 1] & d.letter_mask)
tess_next_node(d::TessDawg, edge::Int64) = Int64((d.edges[edge + 1] & d.next_mask) >> d.next_start)
tess_forward_edge(d::TessDawg, edge::Int64) =
	tess_occupied(d, edge) && d.edges[edge + 1] & (UInt64(2) << d.flag_start) == 0

function tess_forward_edges(d::TessDawg, node::Int64)
	edge, count = node, 0
	if tess_forward_edge(d, edge)
		while true
			count += 1
			last = tess_last_edge(d, edge)
			edge += 1
			last && break
		end
	end
	count
end

"""SquishedDawg::edge_char_of: the edge from `node` with the letter `unichar` (ending a word if `word_end`)."""
function tess_edge_char_of(d::TessDawg, node::Int64, unichar::Int, word_end::Bool)
	if node == 0
		# A binary search among the edges of the first node
		start, stop = Int64(0), Int64(d.node0 - 1)
		while start <= stop
			edge = (start + stop) >> 1
			letter = tess_letter(d, edge)
			ends = tess_end_of_word(d, edge)
			if letter == unichar && (!word_end || ends)
				return edge
			elseif unichar > letter || (unichar == letter && word_end > ends)
				start = edge + 1
			else
				stop = edge - 1
			end
		end
	elseif node != TESS_NO_EDGE && tess_occupied(d, node)
		edge = node
		while true
			(tess_letter(d, edge) == unichar && (!word_end || tess_end_of_word(d, edge))) && return edge
			last = tess_last_edge(d, edge)
			edge += 1
			last && break
		end
	end
	TESS_NO_EDGE
end

"""Dict::GetStartingNode: the node an edge leads to, the first node for none, none at the end of a word."""
function tess_starting_node(d::TessDawg, edge::Int64)
	edge == TESS_NO_EDGE && return Int64(0)
	node = tess_next_node(d, edge)
	node == 0 ? TESS_NO_EDGE : node
end

"""
Tesseract's lexicon for its beam search (Dict as LSTMRecognizer loads it): its graphs, those a word may go on in
from each, and the characters of the model, whose digits the graph of numbers reads as one pattern.
"""
struct TessDict
	dawgs::Vector{TessDawg}
	punctuation::Int
	successors::Vector{Vector{Int}}
	digits::BitVector
end

"""
	tess_dict(model) -> TessDict or nothing

The lexicon of a model of tessdata_best, as Dict::LoadLSTM loads it: its graphs of punctuation (part 18), words
(part 19) and numbers (part 20), those it has; `nothing` if it has none.
"""
function tess_dict(model::TessModel)
	dawgs = TessDawg[]
	punctuation = -1
	for (part, kind, permuter) in ((18, TESS_DAWG_PUNCTUATION, TESS_PUNC_PERM),
		(19, TESS_DAWG_WORD, TESS_SYSTEM_DAWG_PERM), (20, TESS_DAWG_NUMBER, TESS_NUMBER_PERM))
		haskey(model.parts, part) || continue
		push!(dawgs, tess_dawg(model.parts[part], kind, permuter))
		kind == TESS_DAWG_PUNCTUATION && (punctuation = length(dawgs) - 1)
	end
	isempty(dawgs) && return nothing
	successors = [[j - 1 for j in eachindex(dawgs) if TESS_SUCCESSORS[d.kind + 1, dawgs[j].kind + 1]] for d in dawgs]
	TessDict(dawgs, punctuation, successors, BitVector(tess_isdigit(c) for c in model.characters))
end

"""Dict::default_dawgs: where a word starts, in the punctuation if it may start there, else in each graph."""
function tess_default_dawgs(dict::TessDict)
	positions = TessDawgPosition[]
	punctuation = dict.punctuation >= 0 &&
		tess_edge_char_of(dict.dawgs[dict.punctuation + 1], Int64(0), 0, true) != TESS_NO_EDGE
	for (i, dawg) in enumerate(dict.dawgs)
		if dawg.kind == TESS_DAWG_PUNCTUATION
			push!(positions, TessDawgPosition(TESS_NO_EDGE, TESS_NO_EDGE, Int8(-1), Int8(i - 1), false))
		elseif !punctuation || !TESS_SUCCESSORS[TESS_DAWG_PUNCTUATION + 1, dawg.kind + 1]
			push!(positions, TessDawgPosition(TESS_NO_EDGE, TESS_NO_EDGE, Int8(i - 1), Int8(-1), false))
		end
	end
	positions
end

function tess_add_unique!(positions::Vector{TessDawgPosition}, position::TessDawgPosition)
	position in positions || push!(positions, position)
	positions
end

# Dict::char_for_dawg: the graph of numbers reads every digit as the pattern's character, 0
tess_char_for_dawg(dict::TessDict, unichar::Int, dawg::TessDawg) =
	(dawg.kind == TESS_DAWG_NUMBER && dict.digits[unichar + 1]) ? 0 : unichar

"""
	tess_letter_is_okay(dict, active, unichar, word_end) -> (permuter, updated, valid_end)

Dict::def_letter_is_okay: whether the character `unichar` continues a word from the places `active` in the
lexicon's graphs; the best permuter it gets, the places it reaches, and whether a word may end there.
"""
function tess_letter_is_okay(dict::TessDict, active::Vector{TessDawgPosition}, unichar::Int, word_end::Bool)
	updated = TessDawgPosition[]
	(unichar == 0 || unichar == TESS_INVALID) && return TESS_NO_PERM, updated, false
	permuter = TESS_NO_PERM
	valid_end = false
	for pos in active
		punc = pos.punc_index >= 0 ? dict.dawgs[pos.punc_index + 1] : nothing
		dawg = pos.dawg_index >= 0 ? dict.dawgs[pos.dawg_index + 1] : nothing
		(dawg === nothing && punc === nothing) && continue
		if dawg === nothing
			# In the punctuation before a word: the word may start, or the punctuation go on
			punc_node = tess_starting_node(punc, pos.punc_ref)
			transition = tess_edge_char_of(punc, punc_node, 0, word_end)
			if transition != TESS_NO_EDGE
				for index in dict.successors[pos.punc_index + 1]
					sdawg = dict.dawgs[index + 1]
					edge = tess_edge_char_of(sdawg, Int64(0), tess_char_for_dawg(dict, unichar, sdawg), word_end)
					if edge != TESS_NO_EDGE
						tess_add_unique!(updated, TessDawgPosition(edge, transition, Int8(index), pos.punc_index, false))
						sdawg.permuter > permuter && (permuter = sdawg.permuter)
						(tess_end_of_word(sdawg, edge) && tess_end_of_word(punc, transition)) && (valid_end = true)
					end
				end
			end
			punc_edge = tess_edge_char_of(punc, punc_node, unichar, word_end)
			if punc_edge != TESS_NO_EDGE
				tess_add_unique!(updated, TessDawgPosition(TESS_NO_EDGE, punc_edge, Int8(-1), pos.punc_index, false))
				TESS_PUNC_PERM > permuter && (permuter = TESS_PUNC_PERM)
				tess_end_of_word(punc, punc_edge) && (valid_end = true)
			end
			continue
		end
		if punc !== nothing && tess_end_of_word(dawg, pos.dawg_ref)
			# Back to the punctuation after the word
			punc_node = tess_starting_node(punc, pos.punc_ref)
			punc_edge = punc_node == TESS_NO_EDGE ? TESS_NO_EDGE : tess_edge_char_of(punc, punc_node, unichar, word_end)
			if punc_edge != TESS_NO_EDGE
				tess_add_unique!(updated, TessDawgPosition(pos.dawg_ref, punc_edge, pos.dawg_index, pos.punc_index, true))
				dawg.permuter > permuter && (permuter = dawg.permuter)
				tess_end_of_word(punc, punc_edge) && (valid_end = true)
			end
		end
		pos.back_to_punc && continue
		dawg.kind == TESS_DAWG_PATTERN && error("Seshat does not read Tesseract's graphs of patterns.")
		node = tess_starting_node(dawg, pos.dawg_ref)
		edge = node == TESS_NO_EDGE ? TESS_NO_EDGE :
			tess_edge_char_of(dawg, node, tess_char_for_dawg(dict, unichar, dawg), word_end)
		if edge != TESS_NO_EDGE
			(word_end && punc !== nothing && !tess_end_of_word(punc, pos.punc_ref)) && continue
			dawg.permuter > permuter && (permuter = dawg.permuter)
			if tess_end_of_word(dawg, edge) && (punc === nothing || tess_end_of_word(punc, pos.punc_ref))
				valid_end = true
			end
			tess_add_unique!(updated, TessDawgPosition(edge, pos.punc_ref, pos.dawg_index, pos.punc_index, false))
		end
	end
	permuter, updated, valid_end
end

const TESS_CASE_STATES = (
	(0, 1, 5, 4), # the beginning of a word
	(0, 3, 2, 4), # after an initial capital
	(0, -1, 2, -1), # after a lower case letter
	(0, 3, -1, 4), # after an upper case letter
	(0, -1, -1, 4), # after a digit
	(5, -1, 2, -1), # after an initial lower case letter
)

"""Dict::case_ok: whether the cases of a word's letters follow one another as in a word (`characters` its letters)."""
function tess_case_ok(characters::Vector{TessCharacter}, ids::AbstractVector{Int})
	state = 0
	for id in ids
		c = characters[id + 1]
		column = tess_isupper(c) ? 2 : tess_islower(c) ? 3 : tess_isdigit(c) ? 4 : 1
		state = TESS_CASE_STATES[state + 1][column]
		state == -1 && return false
	end
	state != 5
end

"""Dict::LengthOfShortestAlphaRun: the length of the shortest run of letters of a word, 0 if it has none."""
function tess_shortest_alpha_run(characters::Vector{TessCharacter}, ids::AbstractVector{Int})
	shortest, current = typemax(Int32), 0
	for id in ids
		if tess_isalpha(characters[id + 1])
			current += 1
		elseif current > 0
			current < shortest && (shortest = current)
			current = 0
		end
	end
	if current > 0 && current < shortest
		shortest = current
	elseif shortest == typemax(Int32)
		shortest = 0
	end
	Int(shortest)
end

# Dict::valid_word_permuter, numbers not allowed
tess_valid_permuter(permuter::Int8) = permuter in (TESS_SYSTEM_DAWG_PERM, TESS_FREQ_DAWG_PERM, Int8(9), TESS_USER_DAWG_PERM,
	Int8(7), TESS_COMPOUND_PERM)

"""
Dict::valid_word: whether `ids` is a word of the lexicon, each letter followed through its graphs, the last as the end
of a word; the permuter it gets carried from letter to letter as Dict::def_letter_is_okay carries it.
"""
function tess_valid_word(dict::Union{Nothing, TessDict}, ids::AbstractVector{Int})
	(dict === nothing || isempty(ids)) && return false
	active = tess_default_dawgs(dict)
	permuter = TESS_NO_PERM
	for (i, id) in enumerate(ids)
		if id == 0 || id == TESS_INVALID
			permuter = TESS_NO_PERM
			break
		end
		current, updated, _ = tess_letter_is_okay(dict, active, id, i == length(ids))
		if permuter == TESS_NO_PERM || current == TESS_NO_PERM ||
		   (current != TESS_PUNC_PERM && permuter != TESS_COMPOUND_PERM)
			permuter = current
		end
		permuter == TESS_NO_PERM && break
		active = updated
	end
	tess_valid_permuter(permuter)
end
