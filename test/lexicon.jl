# The beam search with a lexicon of the models trained with CTC, on network outputs written by hand: each step a few
# labels with their probabilities, the rest of the step the blank's. The texts expected follow from the scores worked
# out by hand in the comments, a word outside the lexicon counted 2.25 times.

@testset "Beam search with a lexicon" begin
	labels = ["", " ", "a", "b", "c", "o", "t", "C", "ſ", "1", ",", "-"]
	index = Dict(label => i for (i, label) in enumerate(labels))
	# The network's outputs: a step for each dictionary of labels to probabilities
	function outputs(steps...)
		p = zeros(Float32, length(labels), length(steps))
		for (t, step) in enumerate(steps)
			for (label, q) in step
				p[index[label], t] = q
			end
			p[1, t] = 1 - sum(p[:, t])
		end
		p
	end
	read(search, p) = Seshat.transcription(Seshat.lexicon_beam_search(search, p))
	search(words; ratio = 2.25) = LexiconSearch(labels, Lexicon(words); ratio)
	cat = search(["cat", "bat", "sat"])
	unsure = outputs(Dict("c" => 1), Dict("o" => 0.5, "a" => 0.45), Dict("t" => 1))
	# cot outside the lexicon: 2.25 log 0.5 = -1.56; cat in it: log 0.45 = -0.80
	@test read(cat, unsure) == "cat"
	# cot: 2.25 log 0.9 = -0.24; cat: log 0.05 = -3.00
	@test read(cat, outputs(Dict("c" => 1), Dict("o" => 0.9, "a" => 0.05), Dict("t" => 1))) == "cot"
	# With a ratio of 1, the lexicon counts for nothing: greedy decoding's characters, steps and confidences
	random = rand(MersenneTwister(7), Float32, length(labels), 60) .^ 4
	random ./= sum(random; dims = 1)
	greedy = Seshat.ctc_greedy(labels, random)
	beam = Seshat.lexicon_beam_search(search(["cat", "bat"]; ratio = 1), random)
	@test [(c.text, c.first, c.last, c.confidence) for c in beam] == [(c.text, c.first, c.last, c.confidence) for c in greedy]
	@test read(search(["cat"]; ratio = 1), unsure) == "cot"
	# Punctuation after a word and a number before it keep it in the lexicon
	@test read(cat, outputs(Dict("1" => 1), Dict(" " => 1), Dict("c" => 1), Dict("o" => 0.5, "a" => 0.45), Dict("t" => 1),
		Dict("," => 1))) == "1 cat,"
	# A digit does not end a word: bac outside the lexicon, 2.25 log 0.6 = -1.15, wins over ba1, a word of letters and
	# digits, 2.25 log 0.4 = -2.06, which a lexicon word followed by a number (log 0.4 = -0.92) would have beaten
	@test read(search(["ba"]), outputs(Dict("b" => 1), Dict("a" => 1), Dict("c" => 0.6, "1" => 0.4))) == "bac"
	# A word cut by a hyphen at the end of a line: cat- the start of catboat
	@test read(search(["catboat"]), outputs(Dict("c" => 1), Dict("o" => 0.5, "a" => 0.45), Dict("t" => 1), Dict("-" => 1))) == "cat-"
	# A capital at the start of a word, and ſ, stand for the lexicon's small letter and s
	@test read(cat, outputs(Dict("C" => 1), Dict("o" => 0.5, "a" => 0.45), Dict("t" => 1))) == "Cat"
	@test read(cat, outputs(Dict("ſ" => 1), Dict("o" => 0.5, "a" => 0.45), Dict("t" => 1))) == "ſat"
	# The lexicon's words no label writes are left out and counted
	@test search(["cat", "zebra", "1st"]).description == "beam search with the lexicon words (1 word, 1 the model's characters cannot write)"
	# Only a model trained with CTC reads with a lexicon
	@test !Seshat.ctc_trained(DrawnRecogniser())
	@test_throws ArgumentError Seshat.lexicon_decoding(DrawnRecogniser(), Lexicon(["cat"]))
	@test Seshat.lexicon_decoding(DrawnRecogniser(), nothing) === nothing
end
