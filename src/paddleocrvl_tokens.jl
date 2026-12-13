# Ported from Hugging Face's tokenizers (the BPE model with byte fallback, its added tokens, and the decoders Replace,
# ByteFallback and Fuse), as transformers 5.8.1 reads PaddleOCR-VL's tokenizer.json, Copyright 2020-2026 The Hugging Face
# Team, Apache License 2.0, changed in being written in Julia: see NOTICE.md.
#
# PaddleOCR-VL's tokens are those of ERNIE-4.5: pieces of a SentencePiece vocabulary, a space written `▁`, merged by
# BPE, a character not in the vocabulary written as its bytes (`<0x41>`); and added tokens, the special ones (the
# image's, the text's start and end) and others (the digits, each a token, and the cells and rows of OTSL tables),
# found in a text before BPE reads the rest.

"""
The tokenizer of PaddleOCR-VL: the text of each token (`pieces`, from token 0), the token of each text (`ids`), the
rank of each merge of two pieces (`ranks`), the added tokens, longest first (`added`), which tokens are special
(`special`), and the token of each byte (`bytes`, `<0x00>` first).
"""
struct PaddleOCRVLTokenizer
	pieces::Vector{String}
	ids::Dict{String, Int}
	ranks::Dict{Tuple{String, String}, Int}
	added::Vector{Pair{String, Int}}
	special::BitVector
	bytes::Vector{Int}
end

"""
	paddleocrvl_tokenizer(path) -> PaddleOCRVLTokenizer

The tokenizer of PaddleOCR-VL's `tokenizer.json` at `path`: a BPE model with byte fallback, its normaliser writing
each space as `▁`, without a pre-tokeniser.
"""
function paddleocrvl_tokenizer(path::AbstractString)
	t = JSON.parse(read(path, String))
	model = t["model"]
	model["type"] == "BPE" && get(model, "byte_fallback", false) || error("$(path) is not a BPE tokenizer with byte fallback.")
	t["pre_tokenizer"] === nothing || error("$(path) has a pre-tokenizer, which Seshat does not read.")
	vocabulary = model["vocab"]
	added_tokens = t["added_tokens"]
	n = max(maximum(values(vocabulary)), maximum(a["id"] for a in added_tokens)) + 1
	pieces = fill("", n)
	ids = Dict{String, Int}()
	for (piece, id) in vocabulary
		pieces[id + 1] = piece
		ids[piece] = id
	end
	special = falses(n)
	added = Pair{String, Int}[]
	for a in added_tokens
		pieces[a["id"] + 1] = a["content"]
		special[a["id"] + 1] = a["special"]
		push!(added, a["content"] => a["id"])
	end
	sort!(added; by = a -> -ncodeunits(first(a)))
	ranks = Dict{Tuple{String, String}, Int}()
	for (rank, merge) in enumerate(model["merges"])
		a, b = merge isa AbstractString ? split(merge, ' '; limit = 2) : merge
		ranks[(String(a), String(b))] = rank
	end
	bytes = [ids["<0x" * uppercase(string(b; base = 16, pad = 2)) * ">"] for b in 0x00:0xff]
	PaddleOCRVLTokenizer(pieces, ids, ranks, added, special, bytes)
end

"""
The tokens of the text `text` without added tokens, by BPE: its characters, each a piece of the vocabulary or its
bytes; then, again and again, the two pieces side by side whose merge ranks first joined, until none merges.
"""
function bpe_tokens(tokenizer::PaddleOCRVLTokenizer, text::AbstractString)
	isempty(text) && return Int[]
	symbols = String[]
	for c in replace(text, ' ' => '▁')
		push!(symbols, string(c))
	end
	while length(symbols) > 1
		best, at = typemax(Int), 0
		for i in 1:length(symbols) - 1
			r = get(tokenizer.ranks, (symbols[i], symbols[i + 1]), typemax(Int))
			if r < best
				best, at = r, i
			end
		end
		at == 0 && break
		symbols[at] = symbols[at] * symbols[at + 1]
		deleteat!(symbols, at + 1)
	end
	tokens = Int[]
	for s in symbols
		id = get(tokenizer.ids, s, nothing)
		id === nothing ? append!(tokens, tokenizer.bytes[Int.(codeunits(s)) .+ 1]) : push!(tokens, id)
	end
	tokens
end

"""
	encode(tokenizer::PaddleOCRVLTokenizer, text) -> Vector{Int}

The tokens of `text`: its added tokens found first, the longest where several start at the same place, and the
text between them read by BPE.
"""
function encode(tokenizer::PaddleOCRVLTokenizer, text::AbstractString)
	tokens = Int[]
	i = firstindex(text)
	start = i
	while i <= ncodeunits(text)
		found = nothing
		for (content, id) in tokenizer.added
			if startswith(SubString(text, i), content)
				found = content => id
				break
			end
		end
		if found === nothing
			i = nextind(text, i)
		else
			append!(tokens, bpe_tokens(tokenizer, SubString(text, start, prevind(text, i))))
			push!(tokens, last(found))
			i += ncodeunits(first(found))
			start = i
		end
	end
	append!(tokens, bpe_tokens(tokenizer, SubString(text, start)))
	tokens
end

"""
	decode(tokenizer::PaddleOCRVLTokenizer, tokens; special = false) -> String

The text of `tokens`, its special tokens left out unless `special`: `▁` read as a space, the pieces of bytes
(`<0x41>`) as their bytes, which are read as UTF-8, a byte that is not valid UTF-8 read as `�`.
"""
function decode(tokenizer::PaddleOCRVLTokenizer, tokens::AbstractVector{<:Integer}; special::Bool = false)
	out = IOBuffer()
	bytes = UInt8[]
	flush_bytes() = (isempty(bytes) || (write(out, isvalid(String(copy(bytes))) ? String(copy(bytes)) : "�"^length(bytes)); empty!(bytes)))
	for t in tokens
		piece = tokenizer.pieces[t + 1]
		!special && tokenizer.special[t + 1] && continue
		m = match(r"^<0x(?<byte>[0-9A-F]{2})>$", piece)
		if m !== nothing
			push!(bytes, parse(UInt8, m[:byte]; base = 16))
			continue
		end
		flush_bytes()
		write(out, replace(piece, '▁' => ' '))
	end
	flush_bytes()
	String(take!(out))
end
