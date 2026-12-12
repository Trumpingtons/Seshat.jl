# The language model of characters: estimated by interpolated modified Kneser-Ney smoothing on three lines, its
# probabilities worked out by hand from the formulas of Chen and Goodman (1998) as KenLM's lmplz applies them; read from
# an ARPA file written by hand; written and read again; and added to the beam search of a model trained with CTC, on
# network outputs written by hand, the scores worked out in the comments.

@testset "Language model of characters" begin
	S, E = Seshat.LINE_START, Seshat.LINE_END
	p(model, context, c) = exp(character_log_probability(model, context, c))
	# The discounts of the bigrams of "ab", "ab" and "b" (␂a 2, ab 2, b␃ 3, ␂b 1): t1 = 1, t2 = 2, t3 = 1, t4 = 0, Y = 1/5,
	# D1 = 1 - 2 Y 2/1 = 0.2, D2 = 2 - 3 Y 1/2 = 1.7, D3+ = 3 - 4 Y 0/1 = 3; with no n-gram seen twice, lmplz's fallback
	@test all(Seshat.kneser_ney_discounts([2, 2, 3, 1]) .≈ (0.2, 1.7, 3.0))
	@test Seshat.kneser_ney_discounts([1, 1, 3]) == (0.5, 1.0, 1.5)
	model = CharacterLanguageModel(["ab", " ab ", "b"]; order = 2)
	# The characters' counts are the numbers of characters they follow: a 1 (␂), b 2 (a, ␂), ␃ 1 (b); t1 = 2, t2 = 1,
	# t3 = 0, the fallback discounts 0.5, 1 and 1.5; the mass left (0.5 × 2 + 1 × 1)/4 = 0.5 shared by a, b, ␃ and the
	# unknown character: a (1 - 0.5)/4 + 0.5/4 = 0.25, b (2 - 1)/4 + 0.125 = 0.375, ␃ 0.25, unknown 0.125. After ␂ (␂a 2,
	# ␂b 1): γ = (0.2 + 1.7)/3, a (2 - 1.7)/3 + γ 0.25, b (1 - 0.2)/3 + γ 0.375, ␃ γ 0.25; after a (ab 2): b
	# (2 - 1.7)/2 + 0.85 × 0.375; after b (b␃ 3, discounted by 3): γ = 1, a its probability alone, 0.25
	γ = 1.9 / 3
	expected = [(string(S), 'a', 0.1 + γ * 0.25), (string(S), 'b', 0.8 / 3 + γ * 0.375), (string(S), E, γ * 0.25),
		(string(S), 'z', γ * 0.125), ("a", 'b', 0.15 + 0.85 * 0.375), ("b", 'a', 0.25), ("b", E, 0.25), ("", 'z', 0.125)]
	@test [p(model, context, c) for (context, c, _) in expected] ≈ [q for (_, _, q) in expected]
	# After each context, the probabilities of a, b, the end of the line and the unknown character add up to 1
	@test [sum(p(model, context, c) for c in ('a', 'b', E, 'z')) for context in (string(S), "a", "b")] ≈ ones(3)
	# Written in the ARPA format and read again
	path = joinpath(mktempdir(), "characters.arpa")
	write_arpa(path, model)
	again = CharacterLanguageModel(path)
	@test again.order == 2
	@test [p(again, context, c) for (context, c, _) in expected] ≈ [q for (_, _, q) in expected] rtol = 1e-5
	# An ARPA file written by hand, with a space written <space>: a found, or backed off through a's weight, ␂'s weight
	arpa = joinpath(mktempdir(), "hand.arpa")
	write(arpa, """
		\\data\\
		ngram 1=5
		ngram 2=2

		\\1-grams:
		-1.0\t<unk>
		-99\t<s>\t-0.3
		-0.5\ta\t-0.2
		-0.4\t<space>
		-0.6\t</s>

		\\2-grams:
		-0.1\t<s> a
		-0.25\ta <space>

		\\end\\
		""")
	hand = CharacterLanguageModel(arpa)
	@test [p(hand, context, c) for (context, c) in ((string(S), 'a'), ("a", ' '), ("a", 'a'), (string(S), ' '), ("a", 'z'))] ≈
		exp10.([-0.1, -0.25, -0.2 - 0.5, -0.3 - 0.4, -0.2 - 1.0])

	# The beam search with the model of "cat" three times, of order 3. a after ␂c: 1.5/3 + 0.5 p(a|c), p(a|c) =
	# 0.5 + 0.5 × 0.225 (c, a, t and ␃ each counted once, 0.5/4 + 0.5/5 = 0.225 each, an unknown character 0.5/5 = 0.1),
	# 0.80625; t after ca and ␃ after at, the same; o, unknown, after ␂c: 0.5 × 0.5 × 0.1 = 0.025, t after co 0.225, ␃
	# after ot 0.5 + 0.5 × 0.225 = 0.6125
	labels = ["", " ", "a", "b", "c", "o", "t", "C", "ſ", "1", ",", "-"]
	index = Dict(label => i for (i, label) in enumerate(labels))
	function outputs(steps...)
		q = zeros(Float32, length(labels), length(steps))
		for (t, step) in enumerate(steps)
			for (label, r) in step
				q[index[label], t] = r
			end
			q[1, t] = 1 - sum(q[:, t])
		end
		q
	end
	read(search, q) = Seshat.transcription(Seshat.lexicon_beam_search(search, q))
	cats = CharacterLanguageModel(["cat", "cat", "cat"]; order = 3)
	@test [p(cats, string(S, 'c'), 'a'), p(cats, string(S, 'c'), 'o'), p(cats, "co", 't'), p(cats, "ot", E)] ≈
		[0.5 + 0.5 * (0.5 + 0.5 * 0.225), 0.025, 0.225, 0.6125]
	search = LexiconSearch(labels, nothing; language_model = cats)
	# cot: log 0.5 + log 0.025 + log 0.225 + log 0.6125 = -6.36; cat: log 0.45 + 3 log 0.80625 = -1.45
	unsure = outputs(Dict("c" => 1), Dict("o" => 0.5, "a" => 0.45), Dict("t" => 1))
	@test read(search, unsure) == "cat"
	# A network that is sure keeps its reading: cot log 0.999 - 5.67 = -5.67; cat log 0.0005 + 3 log 0.80625 = -8.25
	@test read(search, outputs(Dict("c" => 1), Dict("o" => 0.999, "a" => 0.0005), Dict("t" => 1))) == "cot"
	# With a weight of 0, the language model counts for nothing: greedy decoding's characters, steps and confidences
	random = rand(MersenneTwister(7), Float32, length(labels), 60) .^ 4
	random ./= sum(random; dims = 1)
	greedy = Seshat.ctc_greedy(labels, random)
	beam = Seshat.lexicon_beam_search(LexiconSearch(labels, nothing; language_model = cats, language_weight = 0), random)
	@test [(c.text, c.first, c.last, c.confidence) for c in beam] == [(c.text, c.first, c.last, c.confidence) for c in greedy]
	@test read(LexiconSearch(labels, nothing; language_model = cats, language_weight = 0), unsure) == "cot"
	# With a lexicon too, and the search's description
	both = LexiconSearch(labels, Lexicon(["cot"]); language_model = cats)
	@test both.description == "beam search with the lexicon words (1 word) and the language model characters (characters, order 3, weight 1.0)"
	@test_throws ArgumentError LexiconSearch(labels, nothing)
end
