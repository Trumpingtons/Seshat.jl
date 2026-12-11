# What a transcription holds: words and their frequencies, a concordance, and the lines read with the least confidence,
# on a text whose counts are worked out by hand.

@testset "Analysis of a transcription" begin
	# two pages: a word in capitals and in lower case, punctuation, and an accent written apart (e + U+0301) that NFC joins
	page_one = Page("pages/one.jpg", 100, 100, [TextLine("l1", [(0, 10), (90, 10)], nothing, ""), TextLine("l2", [(0, 30), (90, 30)], [(0, 20), (90, 20), (90, 32), (0, 32)], "")])
	page_two = Page("pages/two.jpg", 100, 100, [TextLine("m1", [(0, 10), (90, 10)], nothing, ""), TextLine("m2", [(0, 30), (90, 30)], nothing, "")])
	texts = [["Dominus vobiscum.", "Et cum spiritu tuo, dominus."], ["DOMINUS ét", ""]]

	@test transcription_words("Et cum spiritu tuo, dominus.") == ["et", "cum", "spiritu", "tuo", "dominus"]
	@test transcription_words("DOMINUS ét"; fold_case = false) == ["DOMINUS", "ét"]

	frequencies = word_frequencies(texts)
	@test frequencies == ["dominus" => 3, "cum" => 1, "et" => 1, "spiritu" => 1, "tuo" => 1, "vobiscum" => 1, "ét" => 1]
	@test word_frequencies(texts; fold_case = false)[1:2] == ["DOMINUS" => 1, "Dominus" => 1]
	@test endswith(sprint(io -> show_word_frequencies(io, frequencies; top = 2)), "9 words, 7 different\n")

	found = concordance([page_one, page_two], texts, "Dominus"; width = 10)
	@test found == [
		(page = "one.jpg", line = 1, before = "", match = "Dominus", after = " vobiscum."),
		(page = "one.jpg", line = 2, before = "ritu tuo, ", match = "dominus", after = "."),
		(page = "two.jpg", line = 1, before = "", match = "DOMINUS", after = " ét ")]  # the empty second line joined by a space too
	# as many places as word_frequencies counts
	@test length(found) == Dict(frequencies)["dominus"]
	@test concordance([page_one, page_two], texts, "dominus"; fold_case = false) |> length == 1
	@test_throws ArgumentError concordance([page_one], texts, "Et cum")

	character(text, confidence) = Character(text, 0, 0, Float32(confidence))
	predictions = [
		[Prediction("l1", "a b", [character("a", 0.9), character(" ", 0.1), character("b", 0.7)]), Prediction("l2", "c", [character("c", 0.5)])],
		[Prediction("m1", "de", [character("d", 0.95), character("e", 0.75)]), Prediction("m2", "", Character[])]]
	lines = uncertain_lines([page_one, page_two], predictions; top = 2)
	@test [(basename(line.page), line.line, line.id, line.text) for line in lines] == [("one.jpg", 2, "l2", "c"), ("one.jpg", 1, "l1", "a b")]
	# the space left out: (0.9 + 0.7) / 2, not (0.9 + 0.1 + 0.7) / 3
	@test [line.confidence for line in lines] ≈ [0.5, 0.8] atol = 1e-6
	@test lines[1].boundary == [(0, 20), (90, 20), (90, 32), (0, 32)]
	# the line with no character read left out
	@test length(uncertain_lines([page_one, page_two], predictions; top = 10)) == 3
	@test_throws ArgumentError uncertain_lines([page_one], [predictions[1][1:1]])
	@test occursin("50.0 %", sprint(show_uncertain_lines, lines))
end
