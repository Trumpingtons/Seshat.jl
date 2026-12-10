# Tesseract's beam search (RecodeBeamSearch, src/lstm/recodebeam.cpp of Tesseract 5.1.0), ported to Julia step by
# step, with its heap (GenericHeap, src/ccutil/genericheap.h): the same nodes, in the same order, with the same
# arithmetic in Float32 and Float64, so that it reads a line as Tesseract reads it. Tesseract is under the Apache
# License 2.0.

# ---------------------------------------------------------------------------------------------------------------------
# The heap: a binary heap whose top is its least key, as GenericHeap keeps it
# ---------------------------------------------------------------------------------------------------------------------

"""A heap of keys and data whose top is the least key, sifted as Tesseract's GenericHeap sifts it."""
struct TessHeap{K, D}
	keys::Vector{K}
	data::Vector{D}
end

TessHeap{K, D}() where {K, D} = TessHeap{K, D}(K[], D[])

Base.length(heap::TessHeap) = length(heap.keys)
Base.isempty(heap::TessHeap) = isempty(heap.keys)

function Base.empty!(heap::TessHeap)
	empty!(heap.keys)
	empty!(heap.data)
	heap
end

# Indices from 0, as in C++
tess_parent(index::Int) = (index + 1) ÷ 2 - 1

function tess_sift_up!(heap::TessHeap, hole::Int, key)
	while hole > 0
		parent = tess_parent(hole)
		key < heap.keys[parent + 1] || break
		heap.keys[hole + 1], heap.data[hole + 1] = heap.keys[parent + 1], heap.data[parent + 1]
		hole = parent
	end
	hole
end

function tess_sift_down!(heap::TessHeap, hole::Int, key)
	size = length(heap)
	while (child = 2hole + 1) < size
		if child + 1 < size && heap.keys[child + 2] < heap.keys[child + 1]
			child += 1
		end
		heap.keys[child + 1] < key || break
		heap.keys[hole + 1], heap.data[hole + 1] = heap.keys[child + 1], heap.data[child + 1]
		hole = child
	end
	hole
end

function tess_push!(heap::TessHeap, key, data)
	push!(heap.keys, key)
	push!(heap.data, data)
	hole = tess_sift_up!(heap, length(heap) - 1, key)
	heap.keys[hole + 1], heap.data[hole + 1] = key, data
	heap
end

"""Takes the top (the least key) off the heap and returns its key and data."""
function tess_pop!(heap::TessHeap)
	top = (heap.keys[1], heap.data[1])
	size = length(heap) - 1
	if size > 0
		key, data = heap.keys[end], heap.data[end]
		resize!(heap.keys, size)
		resize!(heap.data, size)
		hole = tess_sift_down!(heap, 0, key)
		heap.keys[hole + 1], heap.data[hole + 1] = key, data
	else
		empty!(heap)
	end
	top
end

"""Puts the entry at `index` (from 0), whose key has changed, back in its place."""
function tess_reshuffle!(heap::TessHeap, index::Int)
	key, data = heap.keys[index + 1], heap.data[index + 1]
	index = tess_sift_down!(heap, index, key)
	index = tess_sift_up!(heap, index, key)
	heap.keys[index + 1], heap.data[index + 1] = key, data
	heap
end

# ---------------------------------------------------------------------------------------------------------------------
# The nodes of the beam
# ---------------------------------------------------------------------------------------------------------------------

# Tesseract's PermuterType
const TESS_NO_PERM = Int8(0)
const TESS_PUNC_PERM = Int8(1)
const TESS_TOP_CHOICE_PERM = Int8(2)
const TESS_NUMBER_PERM = Int8(6)
const TESS_SYSTEM_DAWG_PERM = Int8(8)
const TESS_USER_DAWG_PERM = Int8(10)
const TESS_FREQ_DAWG_PERM = Int8(11)
const TESS_COMPOUND_PERM = Int8(12)

const TESS_INVALID = -1 # INVALID_UNICHAR_ID
const TESS_SPACE = 0 # UNICHAR_SPACE

"""
A place in a lexicon's graph (DawgPosition): the graph and its edge, and the edge of the punctuation graph a word
began in, with whether the word goes back to it.
"""
struct TessDawgPosition
	dawg_ref::Int64
	punc_ref::Int64
	dawg_index::Int8
	punc_index::Int8
	back_to_punc::Bool
end

"""
A node of the beam (RecodeNode): the label it reads, the character it ends (or `TESS_INVALID`), how the lexicon
judges the word so far, whether it starts a word of the lexicon, starts a word or ends one, whether it repeats the
label before it, its certainty and the score of the path it ends, the node before it, its places in the lexicon,
and a hash of the labels of its path.
"""
struct TessNode
	code::Int
	unichar::Int
	permuter::Int8
	start_of_dawg::Bool
	start_of_word::Bool
	end_of_word::Bool
	duplicate::Bool
	certainty::Float32
	score::Float32
	prev::Union{Nothing, TessNode}
	dawgs::Union{Nothing, Vector{TessDawgPosition}}
	hash::UInt64
end

# NodeContinuation and TopNState
const TESS_ANYTHING, TESS_ONLY_DUP, TESS_NO_DUP = 0, 1, 2
const TESS_TOP2, TESS_TOPN, TESS_ALSO_RAN = Int8(0), Int8(1), Int8(2)

const TESS_MAX_CODE = 9
const TESS_LENGTHS = TESS_MAX_CODE + 1
const TESS_BEAMS = 2 * 3 * TESS_LENGTHS
const TESS_BEAM_WIDTHS = (5, 10, 16, 16, 16, 16, 16, 16, 16, 16)
const TESS_MIN_CERTAINTY = -20f0

tess_beam_index(dawg::Bool, continuation::Int, length::Int) = (dawg * 3 + continuation) * TESS_LENGTHS + length
tess_beam_length(index::Int) = index % TESS_LENGTHS
tess_beam_continuation(index::Int) = (index ÷ TESS_LENGTHS) % 3
tess_beam_dawg(index::Int) = index ÷ (TESS_LENGTHS * 3) > 0

"""The beams of one step of the beam search (RecodeBeam), and its best node to start a word of the lexicon."""
struct TessStep
	beams::Vector{TessHeap{Float64, TessNode}}
	initial::Vector{Union{Nothing, TessNode}}
end

TessStep() = TessStep([TessHeap{Float64, TessNode}() for _ in 1:TESS_BEAMS], Union{Nothing, TessNode}[nothing, nothing, nothing])

tess_logf(x::Float32) = ccall(:logf, Float32, (Float32,), x)

"""NetworkIO::ProbToCertainty: the log of a probability, -20 below exp(-20)."""
tess_certainty(p::Float32) = p > tess_exp(TESS_MIN_CERTAINTY) ? tess_logf(p) : TESS_MIN_CERTAINTY

# ---------------------------------------------------------------------------------------------------------------------
# The characters' scripts: where words break
# ---------------------------------------------------------------------------------------------------------------------

"""
The script of each character as a number, as UNICHARSET numbers them (`"NULL"` first, then by first use), and
whether each is written with spaces between words (not Han, Thai, Hangul, Hiragana or Katakana).
"""
function tess_space_delimited(characters::Vector{TessCharacter})
	scripts = ["NULL"]
	ids = map(characters) do c
		index = findfirst(==(c.script), scripts)
		index === nothing && (push!(scripts, c.script); index = length(scripts))
		index - 1
	end
	sid(name) = (index = findfirst(==(name), scripts); index === nothing ? 0 : index - 1)
	unspaced = Set(sid.(("Han", "Thai", "Hangul", "Hiragana", "Katakana")))
	delimited = BitVector(id ∉ unspaced for id in ids)
	# Dict::IsSpaceDelimitedLang: the language has no Han, Katakana or Thai
	language = !(sid("Han") > 0 || sid("Katakana") > 0 || sid("Thai") > 0)
	delimited, language
end

# ---------------------------------------------------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------------------------------------------------

"""
Tesseract's beam search over the outputs of a recoding network (RecodeBeamSearch), with a lexicon `dict` or
without one (`nothing`).
"""
mutable struct TessBeamSearch{D}
	recoder::TessRecoder
	null_char::Int
	simple_text::Bool
	dict::D
	delimited::BitVector
	space_delimited::Bool
	steps::Vector{TessStep}
	top_n::Vector{Int8}
	top_code::Int
	second_code::Int
	top_heap::TessHeap{Float32, Int}
end

function TessBeamSearch(model::TessModel, dict = nothing)
	delimited, language = tess_space_delimited(model.characters)
	TessBeamSearch(model.recoder, Int(model.null_char), false, dict, delimited, dict === nothing || language,
		TessStep[], Int8[], -1, -1, TessHeap{Float32, Int}())
end

tess_delimited(search::TessBeamSearch, unichar::Int) = unichar == TESS_INVALID || search.delimited[unichar + 1]

"""
	tess_decode!(search, output; dict_ratio = 2.25, cert_offset = -0.085, worst_dict_cert = -25f0 / 7f0)

Runs the beam search over `output`, the network's outputs (classes × time), as RecodeBeamSearch::Decode does with
the constants LSTMRecognizer gives it.
"""
function tess_decode!(search::TessBeamSearch, output::AbstractMatrix{Float32}; dict_ratio::Float64 = 2.25,
	cert_offset::Float64 = -0.085, worst_dict_cert::Float64 = Float64(-25f0 / 7f0))
	empty!(search.steps)
	for t in 1:size(output, 2)
		outputs = view(output, :, t)
		tess_top_n!(search, outputs, TESS_BEAM_WIDTHS[1])
		tess_decode_step!(search, outputs, t - 1, dict_ratio, cert_offset, worst_dict_cert)
	end
	search
end

# ComputeTopN: the top two outputs, the rest of the top n and the others, the null always among the top two
function tess_top_n!(search::TessBeamSearch, outputs::AbstractVector{Float32}, top_n::Int)
	flags = search.top_n
	resize!(flags, length(outputs))
	fill!(flags, TESS_ALSO_RAN)
	search.top_code = search.second_code = -1
	heap = empty!(search.top_heap)
	for i in 0:length(outputs) - 1
		if length(heap) < top_n || outputs[i + 1] > heap.keys[1]
			tess_push!(heap, outputs[i + 1], i)
			length(heap) > top_n && tess_pop!(heap)
		end
	end
	while !isempty(heap)
		_, code = tess_pop!(heap)
		if length(heap) > 1
			flags[code + 1] = TESS_TOPN
		else
			flags[code + 1] = TESS_TOP2
			if isempty(heap)
				search.top_code = code
			else
				search.second_code = code
			end
		end
	end
	flags[search.null_char + 1] = TESS_TOP2
	search
end

function tess_decode_step!(search::TessBeamSearch, outputs, t::Int, dict_ratio::Float64, cert_offset::Float64,
	worst_dict_cert::Float64)
	step = TessStep()
	push!(search.steps, step)
	if t == 0
		# The first step can only use singles and initials
		tess_continue_context!(search, nothing, tess_beam_index(false, TESS_ANYTHING, 0), outputs, TESS_TOP2,
			dict_ratio, cert_offset, worst_dict_cert, step)
		if search.dict !== nothing
			tess_continue_context!(search, nothing, tess_beam_index(true, TESS_ANYTHING, 0), outputs, TESS_TOP2,
				dict_ratio, cert_offset, worst_dict_cert, step)
		end
	else
		prev = search.steps[t]
		total = 0
		# By group (top two, top n, the rest) while the beam is empty
		tn = TESS_TOP2
		while tn <= TESS_ALSO_RAN && total == 0
			for index in 0:TESS_BEAMS - 1
				heap = prev.beams[index + 1]
				for i in length(heap):-1:1
					tess_continue_context!(search, heap.data[i], index, outputs, tn, dict_ratio, cert_offset,
						worst_dict_cert, step)
				end
			end
			for index in 0:TESS_BEAMS - 1
				if tess_beam_continuation(index) == TESS_ANYTHING
					total += length(step.beams[index + 1])
				end
			end
			tn += Int8(1)
		end
		# The best initial node of the lexicon, pushed if good enough
		for c in 0:2
			node = step.initial[c + 1]
			if node !== nothing
				tess_push_if_better!(search, TESS_BEAM_WIDTHS[1], node, step.beams[tess_beam_index(true, c, 0) + 1])
			end
		end
	end
	search
end

function tess_continue_context!(search::TessBeamSearch, prev::Union{Nothing, TessNode}, index::Int, outputs,
	top_n_flag::Int8, dict_ratio::Float64, cert_offset::Float64, worst_dict_cert::Float64, step::TessStep)
	null = search.null_char
	flags = search.top_n
	# RecodedCharID: nine codes and a length
	prefix = zeros(Int, TESS_MAX_CODE)
	prefix_length = 0
	previous = prev
	length_ = tess_beam_length(index)
	use_dawgs = tess_beam_dawg(index)
	prev_cont = tess_beam_continuation(index)
	for p in length_ - 1:-1:0
		while previous !== nothing && (previous.duplicate || previous.code == null)
			previous = previous.prev
		end
		if previous !== nothing
			prefix[p + 1] = previous.code
			prefix_length = max(prefix_length, p + 1)
		end
		previous = previous === nothing ? nothing : previous.prev
	end
	full_code = copy(prefix)
	cert_(p::Float32) = Float32(Float64(tess_certainty(p)) + cert_offset)
	if prev !== nothing && !search.simple_text
		if flags[prev.code + 1] == top_n_flag
			if prev_cont != TESS_NO_DUP
				cert = cert_(outputs[prev.code + 1])
				tess_push_dup_or_no_dawg!(search, length_, true, prev.code, prev.unichar, cert, worst_dict_cert,
					dict_ratio, use_dawgs, TESS_ANYTHING, prev, step)
			end
			if prev_cont == TESS_ANYTHING && top_n_flag == TESS_TOP2 && prev.code != null
				cert = cert_(outputs[prev.code + 1] + outputs[null + 1])
				tess_push_dup_or_no_dawg!(search, length_, true, prev.code, prev.unichar, cert, worst_dict_cert,
					dict_ratio, use_dawgs, TESS_NO_DUP, prev, step)
			end
		end
		prev_cont == TESS_ONLY_DUP && return
		if prev.code != null && length_ > 0 && flags[null + 1] == top_n_flag
			# Nulls within codes of several labels
			cert = cert_(outputs[null + 1])
			tess_push_dup_or_no_dawg!(search, length_, false, null, TESS_INVALID, cert, worst_dict_cert, dict_ratio,
				use_dawgs, TESS_ANYTHING, prev, step)
		end
	end
	key = prefix[1:prefix_length]
	final_codes = get(search.recoder.final_codes, key, nothing)
	if final_codes !== nothing
		for code in final_codes
			flags[code + 1] == top_n_flag || continue
			(prev !== nothing && prev.code == code && !search.simple_text) && continue
			cert = cert_(outputs[code + 1])
			(cert < TESS_MIN_CERTAINTY && code != null) && continue
			full_code[length_ + 1] = code
			full_length = max(prefix_length, length_ + 1)
			unichar = get(search.recoder.decoder, full_code[1:full_length], TESS_INVALID)
			# The null alone is no character
			(length_ == 0 && code == null) && (unichar = TESS_INVALID)
			tess_continue_unichar!(search, code, unichar, cert, Float32(worst_dict_cert), Float32(dict_ratio),
				use_dawgs, TESS_ANYTHING, prev, step)
			if top_n_flag == TESS_TOP2 && code != null
				prob = outputs[code + 1] + outputs[null + 1]
				if prev !== nothing && prev_cont == TESS_ANYTHING && prev.code != null &&
				   ((prev.code == search.top_code && code == search.second_code) ||
					(code == search.top_code && prev.code == search.second_code))
					prob += outputs[prev.code + 1]
				end
				cert = cert_(prob)
				tess_continue_unichar!(search, code, unichar, cert, Float32(worst_dict_cert), Float32(dict_ratio),
					use_dawgs, TESS_ONLY_DUP, prev, step)
			end
		end
	end
	next_codes = get(search.recoder.next_codes, key, nothing)
	if next_codes !== nothing
		for code in next_codes
			flags[code + 1] == top_n_flag || continue
			(prev !== nothing && prev.code == code && !search.simple_text) && continue
			cert = cert_(outputs[code + 1])
			tess_push_dup_or_no_dawg!(search, length_ + 1, false, code, TESS_INVALID, cert, worst_dict_cert,
				dict_ratio, use_dawgs, TESS_ANYTHING, prev, step)
			if top_n_flag == TESS_TOP2 && code != null
				prob = outputs[code + 1] + outputs[null + 1]
				if prev !== nothing && prev_cont == TESS_ANYTHING && prev.code != null &&
				   ((prev.code == search.top_code && code == search.second_code) ||
					(code == search.top_code && prev.code == search.second_code))
					prob += outputs[prev.code + 1]
				end
				cert = cert_(prob)
				tess_push_dup_or_no_dawg!(search, length_ + 1, false, code, TESS_INVALID, cert, worst_dict_cert,
					dict_ratio, use_dawgs, TESS_ONLY_DUP, prev, step)
			end
		end
	end
	search
end

# ContinueUnichar: a new character, in the lexicon's beams or the others
function tess_continue_unichar!(search::TessBeamSearch, code::Int, unichar::Int, cert::Float32,
	worst_dict_cert::Float32, dict_ratio::Float32, use_dawgs::Bool, cont::Int, prev, step::TessStep)
	if use_dawgs
		cert > worst_dict_cert && tess_continue_dawg!(search, code, unichar, cert, cont, prev, step)
	else
		heap = step.beams[tess_beam_index(false, cont, 0) + 1]
		tess_push_if_better!(search, TESS_BEAM_WIDTHS[1], code, unichar, TESS_TOP_CHOICE_PERM, false, false, false,
			false, cert * dict_ratio, prev, nothing, heap)
		if search.dict !== nothing &&
		   ((unichar == TESS_SPACE && cert > worst_dict_cert) || !tess_delimited(search, unichar))
			# A place where a word may start: the lexicon's search starts there too
			dawg_cert = cert
			permuter = TESS_TOP_CHOICE_PERM
			if unichar == TESS_SPACE
				permuter = TESS_NO_PERM
			else
				dawg_cert *= dict_ratio
			end
			tess_push_initial_dawg!(search, code, unichar, permuter, false, false, dawg_cert, cont, prev, step)
		end
	end
	search
end

# ContinueDawg: a character that continues a word of the lexicon, or starts one
function tess_continue_dawg!(search::TessBeamSearch, code::Int, unichar::Int, cert::Float32, cont::Int, prev,
	step::TessStep)
	dawg_heap = step.beams[tess_beam_index(true, cont, 0) + 1]
	nodawg_heap = step.beams[tess_beam_index(false, cont, 0) + 1]
	width = TESS_BEAM_WIDTHS[1]
	if unichar == TESS_INVALID
		tess_push_if_better!(search, width, code, unichar, TESS_NO_PERM, false, false, false, false, cert, prev,
			nothing, dawg_heap)
		return search
	end
	# No lookup in the lexicon if the score is lost anyway
	score = prev === nothing ? cert : cert + prev.score
	if length(dawg_heap) >= width && score <= dawg_heap.data[1].score && length(nodawg_heap) >= width &&
	   score <= nodawg_heap.data[1].score
		return search
	end
	uni_prev = prev
	while uni_prev !== nothing && (uni_prev.unichar == TESS_INVALID || uni_prev.duplicate)
		uni_prev = uni_prev.prev
	end
	if unichar == TESS_SPACE
		if uni_prev !== nothing && uni_prev.end_of_word
			# A space after a word: a new word may start, and the space goes to the other beam as well
			tess_push_initial_dawg!(search, code, unichar, uni_prev.permuter, false, false, cert, cont, prev, step)
			tess_push_if_better!(search, width, code, unichar, uni_prev.permuter, false, false, false, false, cert,
				prev, nothing, nodawg_heap)
		end
		return search
	elseif uni_prev !== nothing && uni_prev.start_of_dawg && uni_prev.unichar != TESS_SPACE &&
		   tess_delimited(search, uni_prev.unichar) && tess_delimited(search, unichar)
		return search # no word break between characters written with spaces
	end
	dict = search.dict
	if uni_prev === nothing
		active = tess_default_dawgs(dict)
		word_start = true
	elseif uni_prev.dawgs !== nothing
		active = uni_prev.dawgs
		word_start = uni_prev.start_of_dawg
	else
		return search # not a word of the lexicon
	end
	permuter, updated, valid_end = tess_letter_is_okay(dict, active, unichar, false)
	if permuter != TESS_NO_PERM
		tess_push_if_better!(search, width, code, unichar, permuter, false, word_start, valid_end, false, cert, prev,
			updated, dawg_heap)
		if valid_end && !search.space_delimited
			# Another word may start at once
			tess_push_initial_dawg!(search, code, unichar, permuter, word_start, true, cert, cont, prev, step)
			tess_push_if_better!(search, width, code, unichar, permuter, false, word_start, true, false, cert, prev,
				nothing, nodawg_heap)
		end
	end
	search
end

function tess_push_initial_dawg!(search::TessBeamSearch, code::Int, unichar::Int, permuter::Int8, start::Bool,
	end_::Bool, cert::Float32, cont::Int, prev, step::TessStep)
	best = step.initial[cont + 1]
	score = prev === nothing ? cert : cert + prev.score
	if best === nothing || score > best.score
		step.initial[cont + 1] = TessNode(code, unichar, permuter, true, start, end_, false, cert, score, prev,
			tess_default_dawgs(search.dict), tess_code_hash(search, code, false, prev))
	end
	search
end

function tess_push_dup_or_no_dawg!(search::TessBeamSearch, length_::Int, dup::Bool, code::Int, unichar::Int,
	cert::Float32, worst_dict_cert::Float64, dict_ratio::Float64, use_dawgs::Bool, cont::Int, prev,
	step::TessStep)
	heap = step.beams[tess_beam_index(use_dawgs, cont, length_) + 1]
	width = TESS_BEAM_WIDTHS[length_ + 1]
	if use_dawgs
		if cert > Float32(worst_dict_cert)
			tess_push_if_better!(search, width, code, unichar, prev === nothing ? TESS_NO_PERM : prev.permuter,
				false, false, false, dup, cert, prev, nothing, heap)
		end
	else
		cert *= Float32(dict_ratio)
		if cert >= TESS_MIN_CERTAINTY || code == search.null_char
			tess_push_if_better!(search, width, code, unichar,
				prev === nothing ? TESS_TOP_CHOICE_PERM : prev.permuter, false, false, false, dup, cert, prev,
				nothing, heap)
		end
	end
	search
end

function tess_push_if_better!(search::TessBeamSearch, max_size::Int, code::Int, unichar::Int, permuter::Int8,
	dawg_start::Bool, word_start::Bool, end_::Bool, dup::Bool, cert::Float32, prev, dawgs,
	heap::TessHeap{Float64, TessNode})
	score = prev === nothing ? cert : cert + prev.score
	if length(heap) < max_size || score > heap.data[1].score
		node = TessNode(code, unichar, permuter, dawg_start, word_start, end_, dup, cert, score, prev, dawgs,
			tess_code_hash(search, code, dup, prev))
		tess_update_if_matched!(node, heap) && return search
		tess_push!(heap, Float64(score), node)
		length(heap) > max_size && tess_pop!(heap)
	end
	search
end

function tess_push_if_better!(search::TessBeamSearch, max_size::Int, node::TessNode,
	heap::TessHeap{Float64, TessNode})
	if length(heap) < max_size || node.score > heap.data[1].score
		tess_update_if_matched!(node, heap) && return search
		tess_push!(heap, Float64(node.score), node)
		length(heap) > max_size && tess_pop!(heap)
	end
	search
end

# UpdateHeapIfMatched: a node of the same labels and kind already in the heap keeps the better score
function tess_update_if_matched!(node::TessNode, heap::TessHeap{Float64, TessNode})
	for i in eachindex(heap.data)
		other = heap.data[i]
		if other.code == node.code && other.hash == node.hash && other.permuter == node.permuter &&
		   other.start_of_dawg == node.start_of_dawg
			if node.score > other.score
				heap.data[i] = node
				heap.keys[i] = Float64(node.score)
				tess_reshuffle!(heap, i - 1)
			end
			return true
		end
	end
	false
end

function tess_code_hash(search::TessBeamSearch, code::Int, dup::Bool, prev)
	hash = prev === nothing ? UInt64(0) : prev.hash
	if !dup && code != search.null_char
		classes = UInt64(search.recoder.code_range)
		carry = ((hash >> 32) * classes) >> 32
		hash = hash * classes + carry + UInt64(code)
	end
	hash
end

# ---------------------------------------------------------------------------------------------------------------------
# The best path, its characters and its words
# ---------------------------------------------------------------------------------------------------------------------

function tess_path(node::Union{Nothing, TessNode})
	path = TessNode[]
	while node !== nothing
		push!(path, node)
		node = node.prev
	end
	reverse!(path)
end

"""ExtractBestPaths: the best path through the last step's beams (a node of the lexicon only if it ends a word)."""
function tess_best_paths(search::TessBeamSearch)
	best = second = nothing
	last = search.steps[end]
	for c in (TESS_ANYTHING, TESS_NO_DUP), dawg in (false, true)
		heap = last.beams[tess_beam_index(dawg, c, 0) + 1]
		for node in heap.data
			if dawg
				dawg_node = node
				while dawg_node !== nothing && (dawg_node.unichar == TESS_INVALID || dawg_node.duplicate)
					dawg_node = dawg_node.prev
				end
				(dawg_node === nothing || (!dawg_node.end_of_word && dawg_node.unichar != TESS_SPACE)) && continue
			end
			if best === nothing || node.score > best.score
				second = best
				best = node
			elseif second === nothing || node.score > second.score
				second = node
			end
		end
	end
	tess_path(best), tess_path(second)
end

"""ExtractBestPathAsLabels: the labels of the best path, as CTC reads them, and where each starts."""
function tess_best_labels(search::TessBeamSearch)
	nodes, _ = tess_best_paths(search)
	labels, xs = Int[], Int[]
	t, width = 0, length(nodes)
	while t < width
		label = nodes[t + 1].code
		if label != search.null_char
			push!(labels, label)
			push!(xs, t)
		end
		while (t += 1) < width && !search.simple_text && nodes[t + 1].code == label
		end
	end
	push!(xs, width)
	labels, xs
end

"""
ExtractPathAsUnicharIds: the characters of a path, the certainty and rating of each, where each starts, and the
boundaries between them (calculateCharBoundaries), all from 0.
"""
function tess_path_characters(nodes::Vector{TessNode})
	ids, certs, ratings, xs = Int[], Float32[], Float32[], Int[]
	starts, ends = Int[], Int[]
	t, width = 0, length(nodes)
	while t < width
		certainty = 0.0
		rating = 0.0
		while t < width && nodes[t + 1].unichar == TESS_INVALID
			cert = Float64(nodes[t + 1].certainty)
			t += 1
			cert < certainty && (certainty = cert)
			rating -= cert
		end
		push!(starts, t)
		if t < width
			unichar = nodes[t + 1].unichar
			if unichar == TESS_SPACE && !isempty(certs) && nodes[t + 1].permuter != TESS_NO_PERM
				# The rating and certainty before a space go to the character before it
				certainty < certs[end] && (certs[end] = Float32(certainty))
				ratings[end] = Float32(Float64(ratings[end]) + rating)
				certainty = 0.0
				rating = 0.0
			end
			push!(ids, unichar)
			push!(xs, t)
			while true
				cert = Float64(nodes[t + 1].certainty)
				t += 1
				if cert < certainty || (unichar == TESS_SPACE && nodes[t].permuter == TESS_NO_PERM)
					certainty = cert
				end
				rating -= cert
				(t < width && nodes[t + 1].duplicate) || break
			end
			push!(ends, t)
			push!(certs, Float32(certainty))
			push!(ratings, Float32(rating))
		elseif !isempty(certs)
			certainty < certs[end] && (certs[end] = Float32(certainty))
			ratings[end] = Float32(Float64(ratings[end]) + rating)
		end
	end
	push!(starts, width)
	boundaries = [0]
	for i in eachindex(ends)
		push!(boundaries, ends[i] + (starts[i + 1] - ends[i]) ÷ 2)
	end
	pop!(boundaries)
	push!(boundaries, width)
	push!(xs, width)
	ids, certs, ratings, xs, boundaries
end

"""
A word as Tesseract reads it from a line (a WERD_RES with its best choice): its characters (ids in the
unicharset), the certainty and rating of each, the word's certainty (the least) and rating (their sum), how the
lexicon judged it, the certainty of the spaces around it, whether a space comes before it, and the box of each
character in the line's pixels, as (left, right).
"""
struct TessWord
	characters::Vector{Int}
	certainties::Vector{Float32}
	ratings::Vector{Float32}
	certainty::Float32
	rating::Float32
	permuter::Int8
	space_certainty::Float32
	leading_space::Bool
	boxes::Vector{Tuple{Int, Int}}
end

"""
	tess_words(search, scale_factor; left = 0)

ExtractBestPathAsWords: the words of the best path, split at spaces, at the start of a word of the lexicon, and
around each character of a script written without spaces when the lexicon did not choose it; the boxes of their
characters from the boundaries times `scale_factor`, from `left`.
"""
function tess_words(search::TessBeamSearch, scale_factor::Float32; left::Int = 0)
	best, _ = tess_best_paths(search)
	ids, certs, ratings, xs, boundaries = tess_path_characters(best)
	words = TessWord[]
	n = length(ids)
	word_end = 0
	prev_space_cert = 0f0
	word_start = 0
	while word_start < n
		word_end = word_start + 1
		while word_end < n
			ids[word_end + 1] == TESS_SPACE && break
			node = best[xs[word_end + 1] + 1]
			node.start_of_word && break
			if node.permuter == TESS_TOP_CHOICE_PERM &&
			   (!tess_delimited(search, ids[word_end + 1]) || !tess_delimited(search, ids[word_end]))
				break
			end
			word_end += 1
		end
		space_cert = (word_end < n && ids[word_end + 1] == TESS_SPACE) ? certs[word_end + 1] : 0f0
		leading = word_start > 0 && ids[word_start] == TESS_SPACE
		boxes = Tuple{Int, Int}[]
		for i in word_start:word_end - 1
			if i + 1 < length(boundaries)
				push!(boxes, (Int(unsafe_trunc(Int16, floor(boundaries[i + 1] * scale_factor))) + left,
					Int(unsafe_trunc(Int16, ceil(boundaries[i + 2] * scale_factor))) + left))
			end
		end
		range = word_start + 1:word_end
		rating = 0f0
		certainty = floatmax(Float32)
		for i in range
			rating += ratings[i]
			certs[i] < certainty && (certainty = certs[i])
		end
		permuter = best[xs[word_end] + 1].permuter
		push!(words, TessWord(ids[range], certs[range], ratings[range], certainty, rating, permuter,
			min(space_cert, prev_space_cert), leading, boxes))
		prev_space_cert = space_cert
		(word_end < n && ids[word_end + 1] == TESS_SPACE) && (word_end += 1)
		word_start = word_end
	end
	words
end
