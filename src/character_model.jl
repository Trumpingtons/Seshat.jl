# A language model of characters: the probability of a character after those before it on a line, as n-grams of
# characters, read from a file in the ARPA format that SRILM and KenLM write, or estimated from transcriptions by
# interpolated modified Kneser-Ney smoothing as KenLM's lmplz estimates it (Heafield, Pouzyrevsky, Clark and Koehn
# 2013), without pruning. The beam search of a model trained with CTC adds its weighted logarithm at each character it
# reads (`LexiconSearch`), as PyLaia and the decoders of Kaldi add a language model of characters to the network's
# outputs.

# The start and the end of a line in the n-grams, ARPA's <s> and </s>
const LINE_START, LINE_END = '\x02', '\x03'

"""
	CharacterLanguageModel

A language model of characters: its `name`, its `order` (the longest n-gram), the Unicode form its characters are
written in (`form`), and its n-grams (`entries`), each the string of its characters, with the start of a line as
`'\\x02'` and its end as `'\\x03'`, and the natural logarithms of its probability and of its backoff weight; `unknown` is
the natural logarithm of the probability of a character it has not seen. Made with
`CharacterLanguageModel(texts; order = 8)`, estimated from lines of text, or `CharacterLanguageModel(path)`, read from
a file in the ARPA format; written with `write_arpa`. Given to `recognise` as `language_model`.
"""
struct CharacterLanguageModel
	name::String
	order::Int
	form::Symbol
	entries::Dict{String, NTuple{2, Float32}}
	unknown::Float32
end

Base.show(io::IO, model::CharacterLanguageModel) = print(io, "CharacterLanguageModel(", repr(model.name), ", order ",
	model.order, ", ", length(model.entries), " n-grams)")

"""
	character_log_probability(model, context, c) -> Float64

The natural logarithm of the probability of the character `c` after the characters `context` (the start of the line
written `'\\x02'`), as ARPA reads it: the probability of the longest n-gram of the model that ends the context with
`c`, times the backoff weights of the longer contexts that end it and are followed by no such n-gram.
"""
function character_log_probability(model::CharacterLanguageModel, context::AbstractString, c::Char)
	backoff = 0.0
	n = min(length(context), model.order - 1)
	while n >= 0
		history = last(context, n)
		entry = get(model.entries, history * c, nothing)
		entry === nothing || return backoff + entry[1]
		previous = get(model.entries, history, nothing)
		previous === nothing || (backoff += previous[2])
		n -= 1
	end
	backoff + model.unknown
end

"""The characters a model of order `order` keeps as the context of the next, after `c` follows `context`."""
language_context(model::CharacterLanguageModel, context::AbstractString, c::Char) = last(context * c, model.order - 1)

# A line of text as the model reads it: in its Unicode form, each run of spaces one space, without spaces at its ends
model_line(text::AbstractString, form::Symbol) = replace(Base.Unicode.normalize(String(strip(text)), form), r"\s+" => " ")

"""
	CharacterLanguageModel(texts; order = 8, name = "characters", form = :NFC)

The language model of the characters of `texts`, each a line, in Unicode's form `form`, its n-grams up to `order`
characters long (each line starting with `'\\x02'` and ending with `'\\x03'`), estimated by interpolated modified
Kneser-Ney smoothing as KenLM's lmplz estimates it: an n-gram's count is the number of characters it follows (its
count in the lines for the longest n-grams and those that start a line); the counts of each order discounted by D1,
D2 and D3+, from the numbers of n-grams seen once to four times, or 0.5, 1 and 1.5 where these give discounts outside
0 to 1, 2 and 3, as lmplz's `--discount_fallback`; each probability interpolated with that of the n-gram one
character shorter, and the characters' with the same probability for each character and the unknown one.
"""
function CharacterLanguageModel(texts::AbstractVector{<:AbstractString}; order::Integer = 8,
		name::AbstractString = "characters", form::Symbol = :NFC)
	order >= 1 || throw(ArgumentError("order is at least 1, not $(order)."))
	lines = [collect(LINE_START * line * LINE_END) for line in (model_line(text, form) for text in texts) if !isempty(line)]
	isempty(lines) && throw(ArgumentError("There is no line of text to estimate the model from."))
	# The counts of each order: in the lines for the longest n-grams and those that start a line, the others counted
	# by the characters they follow, from the n-grams one character longer
	counts = [Dict{String, Int}() for _ in 1:order]
	for characters in lines, i in eachindex(characters), n in 1:order
		j = i + n - 1
		j > length(characters) && continue
		(n == order || i == 1) || continue
		gram = String(characters[i:j])
		counts[n][gram] = get(counts[n], gram, 0) + 1
	end
	for n in order-1:-1:1, gram in keys(counts[n + 1])
		suffix = chop(gram; head = 1, tail = 0)
		counts[n][suffix] = get(counts[n], suffix, 0) + 1
	end
	start = string(LINE_START)
	entries = Dict{String, NTuple{2, Float32}}()
	probability = Dict{String, Float64}()
	gamma = Dict{String, Float64}()
	unknown = 0.0
	for n in 1:order
		grams = filter(((gram, _),) -> gram != start, counts[n])
		discount = kneser_ney_discounts(values(grams))
		cut(count) = count == 0 ? 0.0 : discount[min(count, 3)]
		# The n-grams of each context: their counts' sum and their discounts' sum
		totals = Dict{String, NTuple{2, Float64}}()
		for (gram, count) in grams
			history = chop(gram; head = 0, tail = 1)
			total, discounted = get(totals, history, (0.0, 0.0))
			totals[history] = (total + count, discounted + cut(count))
		end
		for (history, (total, discounted)) in totals
			gamma[history] = discounted / total
		end
		if n == 1
			# The characters, the end of a line and the unknown character, each given the same share of the mass left
			uniform = 1 / (length(grams) + 1)
			unknown = gamma[""] * uniform
		end
		for (gram, count) in grams
			history = chop(gram; head = 0, tail = 1)
			total = totals[history][1]
			lower = n == 1 ? uniform : probability[chop(gram; head = 1, tail = 0)]
			probability[gram] = (count - cut(count)) / total + gamma[history] * lower
		end
	end
	for (gram, p) in probability
		entries[gram] = (Float32(log(p)), Float32(log(get(gamma, gram, 1.0))))
	end
	# The start of a line is never read: ARPA gives it a probability of 10^-99
	entries[start] = (Float32(-99 * log(10)), Float32(log(get(gamma, start, 1.0))))
	CharacterLanguageModel(String(name), order, form, entries, Float32(log(unknown)))
end

"""
The discounts D1, D2 and D3+ of modified Kneser-Ney smoothing from the counts of the n-grams of an order, as lmplz
computes them: Y = t1 / (t1 + 2 t2), Dk = k - (k + 1) Y t(k+1) / tk, tk the number of n-grams counted k times; 0.5, 1
and 1.5 where a discount Dk is not between 0 and k, as lmplz's `--discount_fallback`.
"""
function kneser_ney_discounts(counts)
	t = zeros(Int, 4)
	for count in counts
		count <= 4 && (t[count] += 1)
	end
	fallback = (0.5, 1.0, 1.5)
	any(==(0), t[1:3]) && return fallback
	y = t[1] / (t[1] + 2 * t[2])
	discounts = ntuple(k -> k - (k + 1) * y * t[k + 1] / t[k], 3)
	all(k -> 0 <= discounts[k] <= k, 1:3) ? discounts : fallback
end

# The tokens of an ARPA file that write a space
const SPACE_TOKENS = ("<space>", "<SPACE>", "▁", "⎵", "<sp>")

"""
	CharacterLanguageModel(path; name = basename(path), form = :NFC, space = $(SPACE_TOKENS))

The language model of characters of the ARPA file at `path` (not compressed by gzip), each token a character, `<s>` and `</s>`
the start and end of a line, `<unk>` the unknown character, and the tokens `space` a space; its characters in the
Unicode form `form`. Without `<unk>`, an unknown character has the probability of the least likely character.
"""
function CharacterLanguageModel(path::AbstractString; name::AbstractString = basename(path), form::Symbol = :NFC,
		space = SPACE_TOKENS)
	isfile(path) || throw(ArgumentError("There is no language model $(path)."))
	# compressed by gzip, whatever its name (Teklia's language_model.arpa.gz is not)
	signature = open(io -> read(io, 2), path)
	signature == UInt8[0x1f, 0x8b] && throw(ArgumentError("$(path) is compressed: decompress it first (gunzip)."))
	entries = Dict{String, NTuple{2, Float32}}()
	order = 0
	section = 0
	unknown = nothing
	ln10 = log(10)
	function token_character(token)
		token == "<s>" && return LINE_START
		token == "</s>" && return LINE_END
		token in space && return ' '
		length(token) == 1 || throw(ArgumentError("$(path): the token $(repr(token)) is not a character."))
		first(token)
	end
	for line in eachline(path)
		text = strip(line, ('\t', ' ', '\r'))
		isempty(text) && continue
		header = match(r"^\\(?<order>\d+)-grams:$", text)
		if header !== nothing
			section = parse(Int, header[:order])
			order = max(order, section)
			continue
		end
		text == "\\end\\" && break
		(section == 0 || startswith(text, "\\")) && continue
		fields = split(text, ('\t', ' '); keepempty = false)
		length(fields) in (section + 1, section + 2) || throw(ArgumentError("$(path): the line $(repr(text)) is not an n-gram of $(section)."))
		p = parse(Float64, fields[1]) * ln10
		backoff = length(fields) == section + 2 ? parse(Float64, fields[end]) * ln10 : 0.0
		tokens = fields[2:section + 1]
		if "<unk>" in tokens
			section == 1 && (unknown = p)
			continue
		end
		entries[String([token_character(token) for token in tokens])] = (Float32(p), Float32(backoff))
	end
	order == 0 && throw(ArgumentError("$(path) holds no n-grams."))
	if unknown === nothing
		unknown = minimum(p for (gram, (p, _)) in entries if length(gram) == 1 && first(gram) != LINE_START)
	end
	CharacterLanguageModel(String(name), order, form, entries, Float32(unknown))
end

"""
	write_arpa(path, model::CharacterLanguageModel) -> path

Writes `model` to `path` in the ARPA format, its probabilities and backoff weights as logarithms to base 10, each
character a token, a space `<space>`, the start and end of a line `<s>` and `</s>`, the unknown character `<unk>`.
"""
function write_arpa(path::AbstractString, model::CharacterLanguageModel)
	orders = [String[] for _ in 1:model.order]
	for gram in keys(model.entries)
		push!(orders[length(gram)], gram)
	end
	token(c) = c == LINE_START ? "<s>" : c == LINE_END ? "</s>" : c == ' ' ? "<space>" : string(c)
	decimal(x) = @sprintf("%.7g", x / log(10))
	open(path, "w") do io
		println(io, "\\data\\")
		for n in 1:model.order
			println(io, "ngram ", n, "=", length(orders[n]) + (n == 1))
		end
		for n in 1:model.order
			println(io, "\n\\", n, "-grams:")
			n == 1 && println(io, decimal(model.unknown), "\t<unk>")
			for gram in sort!(orders[n])
				p, backoff = model.entries[gram]
				print(io, decimal(p), "\t", join(token.(collect(gram)), ' '))
				n < model.order && backoff != 0 && print(io, "\t", decimal(backoff))
				println(io)
			end
		end
		println(io, "\n\\end\\")
	end
	path
end
