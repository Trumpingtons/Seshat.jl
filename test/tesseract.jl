# Tesseract through Seshat: the Latin model of tessdata_best (lat, 9.7 MB) and its vertical model of Japanese
# (jpn_vert), the first installed with Seshat and the second downloaded the first time it is used, and Tesseract's layout analysis. tesseract_print.png: two lines of the title page of Newton's Principia set in
# Latin Modern by Tectonic and drawn in grey at 200 dots per inch by pdftocairo; each line given as the box of its ink.

# Seshat computes Tesseract's networks in Julia's own arithmetic (tanh and the logistic function exactly, where Tesseract
# reads them from tables, and the matrix library's sums), Tesseract's logic kept: its readings are checked against
# Tesseract's own by their words, and the largest difference of the characters' confidences printed beside them.

"""
The largest difference, in percentage points, between the confidence of each character of the lines `read` and
Tesseract's in `reference`, printed.
"""
function confidence_difference(read, reference)
	largest = maximum((abs(c.confidence * 100 - r) for (p, ref) in zip(read, reference)
		for (c, r) in zip(filter(c -> c.text != " ", p.characters), [c[2] for w in ref for c in w[2]])); init = 0.0)
	println("Tesseract's confidences: the largest difference is ", round(largest; digits = 3), " points")
	largest
end

@testset "Tesseract: its Latin model on two printed lines" begin
	model = load_tesseract("lat")
	specification = only(tesseract_specification(model))
	@test (specification.language, specification.version, specification.lstm, specification.lexicon, length(specification.characters)) ==
		("lat", "4.00.00alpha:lat:synth20170629", true, true, 98)
	@test load_model(tesseract_path("lat")) isa TesseractRecogniser
	image = read_image(joinpath(DATA, "tesseract_print.png"))
	lines = [TextLine("l1", [(68, 119), (834, 119)], [(68, 86), (834, 86), (834, 119), (68, 119)], ""),
		TextLine("l2", [(68, 186), (718, 186)], [(68, 153), (718, 153), (718, 186), (68, 186)], "")]
	# As printed, each line read with a margin of white around it (without one, the model took the capital I of Isaaco
	# for a one)
	read = recognise(model, image, lines)
	@test ([p.text for p in read], unique(p.decoding for p in read)) ==
		(["Philosophiae naturalis principia mathematica", "auctore Isaaco Newtono, equite aurato"],
			["Tesseract's beam search, with the lexicon of lat"])
	@test (unique(p.decoding for p in recognise(model, image, lines; lexicon = nothing)),
		unique(p.decoding for p in recognise(model, image, lines; ratio = 3)), unique(p.decoding for p in recognise(model, image, lines; lexicon = nothing, ratio = 3))) ==
		(["Tesseract's beam search, without a lexicon"], ["Tesseract's beam search, with the lexicon of lat, ratio 3.0"], ["Tesseract's beam search, without a lexicon"])
	@test_throws ArgumentError recognise(model, image, lines; ratio = 0.5)
	# Tesseract reads with its own lexicon in its own search: no Reading of its outputs
	@test_throws ArgumentError read_outputs(model, image, lines)
end

# A model of Tesseract described as the Transcription panel describes a model (Steps 4.1 to 4.6): its VGSL specification
# with its layers apart, the weights of its layers as Tesseract counts them against the count Tesseract wrote in the header
# of its network (934,148 for lat, 419,700 for grc), its weight matrices against the shapes its specification implies,
# and the outputs of the Ancient Greek model (grc, 5.2 MB) that come only after a capital in its codes: the combining
# perispomeni (U+0342), psili (U+0313) and acute accent (U+0301)
@testset "Tesseract: its Latin and Ancient Greek models described as the Transcription panel describes a model" begin
	@test tesseract_vgsl("[1,36,0,1Ct3,3,16Mp3,3Lfys64Lfx96Lrx96Lfx384O1c1]"; outputs = 100) ==
		"[1,36,0,1 Ct3,3,16 Mp3,3 Lfys64 Lfx96 Lrx96 Lfx384 O1c100]"
	described = Any[]
	for language in ("lat", "grc")
		file = tesseract_path(language)
		model = load_model(file)
		m = only(model.models)
		specification = model_specification(file)
		checks = check_model(model; text = language == "lat" ? "Philosophiae naturalis" : "ΠΤΟΛΕΜΑΙΟΥ ἀθανάτου", source = file)
		push!(described, (specification.architecture, specification.height, specification.outputs, specification.blank,
			sum(layer -> layer["weights"], tesseract_layers(Seshat.model_vgsl(model)); init = 0) == m.network.header.weights,
			sum(t -> t.count, weight_tensors(model)) == m.network.header.weights,
			checks.architecture_matches, checks.alphabet_matches, isempty(checks.coverage.lacking)))
	end
	@test described == [("Tesseract", 36, 100, 99, true, true, true, true, true), ("Tesseract", 48, 212, 211, true, true, true, true, true)]
	@test Seshat.tesseract_labels(only(load_model(tesseract_path("grc")).models))[[23, 54, 55]] == ["͂", "̓", "́"]
end

# Each line read as Tesseract 5 reads it (Tesseract_jll, its line read alone, page segmentation mode 13): the same
# words, with the model's lexicon, without one, and with words of the user's added to it (Tesseract's user_words_file),
# and the largest difference of the confidences printed
@testset "Tesseract: its Latin model read as Tesseract reads it" begin
	Seshat.require_tesseract()
	model = load_tesseract("lat")
	image = read_image(joinpath(DATA, "tesseract_print.png"))
	lines = [TextLine("l1", [(68, 119), (834, 119)], [(68, 86), (834, 86), (834, 119), (68, 119)], ""),
		TextLine("l2", [(68, 186), (718, 186)], [(68, 153), (718, 153), (718, 186), (68, 186)], "")]
	greys = [Seshat.line_image(model, Seshat.line_cut(model, image, line)) for line in lines]
	words_file = tempname()
	write(words_file, "Newtono\nIsaaco\n")
	# Without a lexicon, Tesseract is given a model of the network, its characters and its recoder alone (parts 17, 21
	# and 22), as it cannot be told to leave out the graphs of a model's words
	alone = mktempdir()
	parts = Seshat.tesseract_parts(model.files[1])
	write(joinpath(alone, "lat.traineddata"),
		Seshat.tesseract_file(Dict(p => Seshat.tesseract_part(model.files[1], parts[p]) for p in (17, 21, 22))))
	for (lexicon, datapath, user_words) in ((:model, dirname(model.files[1]), ""), (nothing, alone, ""),
			(union(Lexicon(model), Lexicon(["Newtono", "Isaaco"])), dirname(model.files[1]), words_file))
		reference = Base.invokelatest(Seshat.tesseract_reference, datapath, "lat", greys; user_words)
		read = recognise(model, image, lines; lexicon)
		@test [split(p.text) for p in read] == [[w[1] for w in r] for r in reference]
		confidence_difference(read, reference)
	end
end

# Devanagari, as Tesseract reads it: tessdata_best's Hindi model (hin) and its model of the script (script/Devanagari),
# downloaded the first time they are used, on the six lines PP-OCRv6_medium_det found in ppocrv5_devanagari.png when
# tesseract_devanagari.toml was made, the first lines of page 4 of Gaurishankar Hirachand Ojha's Bhāratīya Prācīna
# Lipimālā (test/ppocrv5.jl), each with its lexicon, against Tesseract's reading of the same lines, run here. The lines
# PP-OCRv6_medium_det finds now are printed against those, and Seshat's reading against Tesseract's, its CER and the
# largest difference of the confidences: Julia's arithmetic and Tesseract's tables and kernels choose some other
# characters on these lines.
@testset "Tesseract: Devanagari read as Tesseract reads it" begin
	Seshat.require_tesseract()
	image = read_image(joinpath(DATA, "ppocrv5_devanagari.png"))
	recorded = Seshat.TOML.parsefile(joinpath(DATA, "tesseract_devanagari.toml"))
	lines = [TextLine(l["id"], [(p[1], p[2]) for p in l["baseline"]], [(p[1], p[2]) for p in l["boundary"]], "")
		for l in recorded["lines"]]
	found = segment(load_segmenter(:pp_ocrv6_medium_det), image).lines
	moved = length(found) == length(lines) ? maximum(maximum(abs.(a .- b)) for (f, l) in zip(found, lines)
		for (a, b) in zip([f.baseline; f.boundary], [l.baseline; l.boundary])) : missing
	println("PP-OCRv6_medium_det's lines: ", length(found), " found, their points at most ", moved, " pixels from those recorded")
	for (name, datapath) in (("hin", dirname), ("script/Devanagari", dirname ∘ dirname))
		model = load_tesseract(name)
		greys = [Seshat.line_image(model, Seshat.line_cut(model, image, line)) for line in lines]
		reference = Base.invokelatest(Seshat.tesseract_reference, datapath(model.files[1]), name, greys; user_words = "")
		read = recognise(model, image, lines)
		difference = Seshat.reading_difference([p.text for p in read], [join((w[1] for w in r), " ") for r in reference])
		println(name, " against Tesseract: CER ", round(100 * difference.cer; digits = 2), " %, lines not the same ", difference.changed)
		@test (length(read), length(reference)) == (6, 6)
		confidence_difference(read, reference)
	end
end

@testset "Tesseract: its layout analysis on two printed lines" begin
	image = read_image(joinpath(DATA, "tesseract_print.png"))
	segmentation = segment(TesseractSegmenter(), image)
	# Each line found around the box of its ink, within 3 pixels, in a block of text of its own, and read as printed
	ink = [(68, 86, 834, 119), (68, 153, 718, 186)]
	found = [(l.boundary[1]..., l.boundary[3]...) for l in segmentation.lines]
	@test (length(found), all(maximum(abs.(f .- i)) <= 3 for (f, i) in zip(found, ink)), [r.kind for r in segmentation.regions],
		[p.text for p in recognise(load_tesseract("lat"), image, segmentation.lines)]) ==
		(2, true, ["text", "text"], ["Philosophiae naturalis principia mathematica", "auctore Isaaco Newtono, equite aurato"])
end

# tesseract_vertical.png: two lines of Japanese set from top to bottom, with furigana beside their kanji (東京, 日本語,
# 新聞), by upLaTeX (utarticle, pxrubrica, HaranoAji Mincho) and drawn in grey at 200 dots per inch by pdftocairo; each
# line given as the box of its main text, without the furigana, its baseline down the middle
@testset "Tesseract: vertical Japanese read by jpn_vert in mode 5" begin
	image = read_image(joinpath(DATA, "tesseract_vertical.png"))
	lines = [TextLine("l1", [(195, 68), (195, 573)], [(179, 68), (211, 68), (211, 573), (179, 573)], ""),
		TextLine("l2", [(147, 68), (147, 525)], [(132, 68), (162, 68), (162, 525), (132, 525)], "")]
	# Read as printed, without the furigana and without spaces
	@test [p.text for p in recognise(load_tesseract("jpn_vert"), image, lines)] ==
		["私は東京の大学で日本語を学んだ。", "毎朝新聞を読んでから出かける。"]
end

# Fine-tuning lat as Tesseract 5's lstmtraining fine-tunes it (--continue_from), on the two lines of tesseract_print.png:
# six training steps, the lines in turn, then the model saved as a .traineddata file, which Tesseract reads as Seshat
# reads it
@testset "Tesseract: fine-tuning its Latin model as Tesseract trains it" begin
	model = load_tesseract("lat")
	image = read_image(joinpath(DATA, "tesseract_print.png"))
	lines = [TextLine("l1", [(68, 119), (834, 119)], [(68, 86), (834, 86), (834, 119), (68, 119)], ""),
		TextLine("l2", [(68, 186), (718, 186)], [(68, 153), (718, 153), (718, 186), (68, 186)], "")]
	texts = ["Philosophiae naturalis principia mathematica", "auctore Isaaco Newtono, equite aurato"]
	greys = [Seshat.line_image(model, Seshat.line_cut(model, image, line)) for line in lines]
	trainer = Seshat.TessTrainer(only(model.models))
	statuses = [Seshat.tess_train_line!(trainer, greys[k], texts[k]).status for k in (1, 2, 1, 2, 1, 2)]
	saved = joinpath(mktempdir(), "lat.traineddata")
	save_model(saved, Seshat.tess_with_model(model, Seshat.tess_snapshot(trainer)))
	@test statuses == [:perfect, :trained, :trained, :trained, :trained, :trained]

	# fine_tune: an epoch on the two lines, and the model saved, which Tesseract reads as Seshat reads it
	tuned, report = fine_tune(model, Seshat.TrainingLine.(greys, texts); validation = Seshat.TrainingLine.(greys, texts),
		epochs = 1, verbose = false)
	@test (length(report.epochs), report.best, report.training_lines, report.validation_lines, report.skipped_lines) == (1, 1, 2, 2, 0)
	Seshat.require_tesseract()
	saved = joinpath(mktempdir(), "lat.traineddata")
	save_model(saved, tuned)
	reference = Base.invokelatest(Seshat.tesseract_reference, dirname(saved), "lat", greys)
	read = recognise(load_tesseract(saved), image, lines)
	@test [split(p.text) for p in read] == [[w[1] for w in r] for r in reference]
	confidence_difference(read, reference)
	# a character lat has no label for
	@test_throws ArgumentError fine_tune(model, [Seshat.TrainingLine(greys[1], "Philosophiae ☃")]; verbose = false)

	# æ, è, ò and × added, as tesstrain adds the characters of its texts (merge_unicharsets, combine_lang_model's
	# properties of the characters and recoder, lstmtraining --old_traineddata), then the same six steps. Tesseract's
	# own code, with ICU for the properties, gave a recoder (part 22) of SHA-256 ea6f67f4…, a blank of label 103, and the four characters after lat's own in its unicharset (part 21), with these
	# lines; Tesseract 5.1 writes the properties in decimal, which Seshat writes in hexadecimal, as Tesseract reads them
	added, code_map = Seshat.tess_add_characters(only(model.models), ["æ", "è", "ò", "×"])
	trainer = Seshat.TessTrainer(added)
	foreach(k -> Seshat.tess_train_line!(trainer, greys[k], texts[k]), (1, 2, 1, 2, 1, 2))
	saved = joinpath(mktempdir(), "lat.traineddata")
	save_model(saved, Seshat.tess_with_model(model, Seshat.tess_snapshot(trainer)))
	parts = Seshat.tesseract_part_bytes(saved)
	@test (length(code_map), Int(added.null_char),
		bytes2hex(Seshat.SHA.sha256(parts[22])), split(String(copy(parts[21])), '\n')[end - 4:end]) ==
		(104, 103,
			"ea6f67f496b3f76fd2065e50d054e0bc638b700e6ae0d046cceec50094dc7326",
			["æ 3 0,255,0,255,0,0,0,0,0,0 Latin 101 0 101 æ\t# æ [e6 ]a", "è 3 0,255,0,255,0,0,0,0,0,0 Latin 102 0 102 è\t# è [e8 ]a",
				"ò 3 0,255,0,255,0,0,0,0,0,0 Latin 103 0 103 ò\t# ò [f2 ]a", "× 0 0,255,0,255,0,0,0,0,0,0 Common 104 10 104 ×\t# × [d7 ]", ""])
	@test [p.text for p in recognise(load_tesseract(saved), image, lines)] == texts
end
