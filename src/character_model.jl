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

"""
	language_model_log_probabilities(model::CharacterLanguageModel, texts) -> Vector{Float64}

The natural logarithm of the probability of each character of each line of `texts`, and of the end of each line, after
the characters before it on the line, as [`character_log_probability`](@ref) reads them, the lines in the model's
Unicode form, each run of spaces one space.
"""
function language_model_log_probabilities(model::CharacterLanguageModel, texts)
	logs = Float64[]
	for text in texts
		line = model_line(text, model.form)
		isempty(line) && continue
		context = string(LINE_START)
		for c in line
			push!(logs, character_log_probability(model, context, c))
			context = language_context(model, context, c)
		end
		push!(logs, character_log_probability(model, context, LINE_END))
	end
	isempty(logs) && throw(ArgumentError("There is no line of text to measure the model on."))
	logs
end

"""
	perplexity(model::CharacterLanguageModel, texts) -> Float64

The perplexity of `model` on the lines `texts`: e to the mean of minus the natural logarithm of the probability of each
character of each line, and of its end, after the characters before it on the line. The number of characters, on
average, among which the model hesitates at each: the lower, the better it foresees the lines. Measured on lines it was
not estimated from, it says how well it will foresee the lines of a reading.
"""
function perplexity(model::CharacterLanguageModel, texts)
	logs = language_model_log_probabilities(model, texts)
	exp(-sum(logs) / length(logs))
end

"""
	mixture_weight(a::CharacterLanguageModel, b::CharacterLanguageModel, texts; iterations = 100) -> Float64

The weight of `a`, from 0 to 1, in the mixture of `a` and `b` ([`mix_language_models`](@ref)) that gives the lines
`texts` the lowest perplexity, found by expectation-maximisation, as SRILM's `compute-best-mix` finds it: from 0.5,
the mean over the characters of the share of the mixture's probability that comes from `a`, again and again, until it
changes by less than 10^-6.
"""
function mixture_weight(a::CharacterLanguageModel, b::CharacterLanguageModel, texts; iterations::Integer = 100)
	pa, pb = exp.(language_model_log_probabilities(a, texts)), exp.(language_model_log_probabilities(b, texts))
	weight = 0.5
	for _ in 1:iterations
		next = sum(@. weight * pa / (weight * pa + (1 - weight) * pb)) / length(pa)
		converged = abs(next - weight) < 1e-6
		weight = next
		converged && break
	end
	weight
end

"""
	mix_language_models(a, b; weight, name = a.name * " + " * b.name) -> CharacterLanguageModel

One language model of characters, in the ARPA form, from `a` and `b` mixed by linear interpolation, as SRILM's
`ngram -mix-lm -lambda` writes one: each n-gram of either, up to the longer order, given `weight` times its probability
in `a` and `1 - weight` times its probability in `b`, each read by back-off; the unknown character mixed alike; and the
back-off weight of each history computed again, so that the probabilities after it add up to one: what the n-grams
that follow it leave, over what the history one character shorter gives the same characters. Both must write their
characters in the same Unicode form.
"""
function mix_language_models(a::CharacterLanguageModel, b::CharacterLanguageModel; weight::Real,
		name::AbstractString = a.name * " + " * b.name)
	0 <= weight <= 1 || throw(ArgumentError("weight is from 0 to 1, not $(weight)."))
	a.form == b.form || throw(ArgumentError("The models write their characters in different Unicode forms, $(a.form) and $(b.form)."))
	order = max(a.order, b.order)
	start = string(LINE_START)
	grams = union(keys(a.entries), keys(b.entries))
	# every history of an n-gram is an n-gram of the model, as ARPA has them
	for gram in collect(grams), n in 1:length(gram) - 1
		push!(grams, first(gram, n))
	end
	mixed(pa, pb) = log(weight * exp(pa) + (1 - weight) * exp(pb))
	probability(model, gram) = character_log_probability(model, chop(gram; head = 0, tail = 1), last(gram))
	entries = Dict{String, NTuple{2, Float32}}()
	for gram in grams
		p = gram == start ? Float64(-99 * log(10)) : mixed(probability(a, gram), probability(b, gram))
		entries[gram] = (Float32(p), 0.0f0)
	end
	model = CharacterLanguageModel(String(name), order, a.form, entries, Float32(mixed(a.unknown, b.unknown)))
	# the characters that follow each history, by the history's length
	following = Dict{String, Vector{Char}}()
	for gram in grams
		length(gram) >= 2 && push!(get!(following, chop(gram; head = 0, tail = 1), Char[]), last(gram))
	end
	for n in 1:order - 1, (history, characters) in following
		length(history) == n || continue
		shorter = chop(history; head = 1, tail = 0)
		kept = sum(c -> exp(entries[history * c][1]), characters)
		lower = sum(c -> exp(character_log_probability(model, shorter, c)), characters)
		backoff = log(max(1 - kept, 1e-12) / max(1 - lower, 1e-12))
		entries[history] = (entries[history][1], Float32(backoff))
	end
	model
end

"""
	split_lines(texts; share = 0.1, seed = 1) -> (training, validation)

The lines `texts` parted at random, the same way for the same `seed`: `share` of them, at least one, set aside to
measure a language model on (`validation`), the others to estimate it from (`training`).
"""
function split_lines(texts; share::Real = 0.1, seed::Integer = 1)
	0 < share < 1 || throw(ArgumentError("share is between 0 and 1, not $(share)."))
	lines = [String(text) for text in texts if !isempty(strip(text))]
	length(lines) >= 2 || throw(ArgumentError("At least two lines of text are needed, to estimate from and to measure on."))
	order = Random.shuffle(Random.MersenneTwister(seed), eachindex(lines))
	k = clamp(round(Int, share * length(lines)), 1, length(lines) - 1)
	lines[sort(order[k + 1:end])], lines[sort(order[1:k])]
end

"""
	fine_tune_language_model(base, texts; validation_share = 0.1, weight = nothing, seed = 1, name)
		-> NamedTuple

A language model of characters `base` adapted to the lines `texts`: a model of the same order estimated from them
([`CharacterLanguageModel`](@ref)), less `validation_share` of them set aside ([`split_lines`](@ref)), mixed with `base`
([`mix_language_models`](@ref)) by `weight`, the share of the new one, or, when it is `nothing`, by the weight that
gives the lines set aside the lowest perplexity ([`mixture_weight`](@ref)). Gives `model`, the mixture; `weight`;
`perplexity`, that of `base`, of the model of `texts` alone and of the mixture on the lines set aside; and the numbers
of `training` and `validation` lines.

```julia
base = CharacterLanguageModel(model_path(:himanis_language_model))
tuned = fine_tune_language_model(base, transcription_lines("my_pages"); name = "Himanis 6-Gram + my pages")
write_arpa("himanis_my_pages.arpa", tuned.model)
```
"""
function fine_tune_language_model(base::CharacterLanguageModel, texts; validation_share::Real = 0.1, weight = nothing,
		seed::Integer = 1, name::AbstractString = base.name * " + texts")
	training, validation = split_lines(texts; share = validation_share, seed)
	own = CharacterLanguageModel(training; order = base.order, name, form = base.form)
	chosen = weight === nothing ? mixture_weight(own, base, validation) : Float64(weight)
	model = mix_language_models(own, base; weight = chosen, name)
	(model = model, weight = chosen,
		perplexity = (base = perplexity(base, validation), own = perplexity(own, validation), mixed = perplexity(model, validation)),
		training = length(training), validation = length(validation))
end

"""
	estimate_language_model(texts; order = 6, validation_share = 0.1, seed = 1, name = "characters", form = :NFC)
		-> NamedTuple

A new language model of characters of the lines `texts`, as [`CharacterLanguageModel`](@ref) estimates it, from all of
them (`model`), with its perplexity on `validation_share` of them ([`split_lines`](@ref)) measured with a model of the
others alone, so that it is measured on lines it was not estimated from; and the numbers of `training` and
`validation` lines.
"""
function estimate_language_model(texts; order::Integer = 6, validation_share::Real = 0.1, seed::Integer = 1,
		name::AbstractString = "characters", form::Symbol = :NFC)
	training, validation = split_lines(texts; share = validation_share, seed)
	measured = CharacterLanguageModel(training; order, name, form)
	(model = CharacterLanguageModel([training; validation]; order, name, form), perplexity = perplexity(measured, validation),
		training = length(training), validation = length(validation))
end

"""
	transcription_lines(path) -> Vector{String}

The lines of text of a transcription, to estimate a language model of characters from: those of the ALTO or PAGE files,
or of the `.txt` files, one line of writing to a line, of the folder or file `path` ([`transcription_text`](@ref)), the
empty ones left out.
"""
transcription_lines(path::AbstractString) = [String(line) for line in split(transcription_text(path), '\n') if !isempty(strip(line))]

"""
	save_language_model(path, model::CharacterLanguageModel; description...) -> path

Writes `model` to `path` in the ARPA format ([`write_arpa`](@ref)), and beside it, under the same name with `.json`,
its description, which Pollis reads to offer it: its name, order and number of n-grams, with the entries of
`description` (as `recognition_model`, `base`, `weight`, `perplexity`, `source`, `lines`).
"""
function save_language_model(path::AbstractString, model::CharacterLanguageModel; description...)
	mkpath(dirname(abspath(path)))
	write_arpa(path, model)
	entries = Dict{String, Any}("name" => model.name, "order" => model.order, "ngrams" => length(model.entries), "form" => string(model.form),
		"file" => basename(path))
	for (key, value) in description
		entries[String(key)] = value isa NamedTuple ? Dict(String(k) => v for (k, v) in pairs(value)) : value
	end
	write(splitext(path)[1] * ".json", JSON.json(entries))
	path
end
