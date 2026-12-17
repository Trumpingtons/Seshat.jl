# TRIDIS v2, TrOCR Medieval Base, NDLkotenOCR, Gujarati OCR, ru-trocr-1700s, cyrillic-htr-model and cyrillic-large-handwritten through Seshat, downloaded the first time they are used (2.3 GB, 1.3 GB, 397 MB, 1.3 GB, 1.3 GB, 2.2 GB and 2.4 GB). TRIDIS v2: against transformers 5.8.1 (trocr_transformers.toml),
# as TRIDIS v2's README loads it, on trocr_line.png, a line of Leipzig, Universitätsbibliothek, Ms 758, folio 228r,
# scaled to half its size, from CREMMA Medieval LAT (CC BY 4.0). Run with SESHAT_TEST_TROCR=true, for their downloads.

@testset "TRIDIS v2: TrOCR's network, beam search and text" begin
	model = load_model(:tridis_v2)
	reference = Seshat.TOML.parsefile(joinpath(DATA, "trocr_transformers.toml"))
	image = read_image(joinpath(DATA, "trocr_line.png"))
	n = model.network
	x = Seshat.trocr_input(n, Float32.(image))
	cache = Seshat.TrOCRCache(n, Seshat.trocr_encode(n, x), length(reference["ids"]), 1)
	logits = [Seshat.trocr_step!(cache, n, [token], p - 1)[:, 1] for (p, token) in enumerate(reference["ids"][1:end - 1])]
	# The five greatest outputs of each step, given transformers' tokens before it, in transformers' order, within 0.001
	close = all(zip(logits, reference["steps"])) do (l, step)
		partialsortperm(l, 1:5; rev = true) .- 1 == step["tokens"] && maximum(abs.(l[step["tokens"] .+ 1] .- step["logits"])) <= 1.0e-3
	end
	output = Seshat.network_output(model, Seshat.network_input(model, image))
	# transformers' text with the spaces of clean_up_tokenization dropped, as TRIDIS v2's tokenizer asks
	text = foldl((t, p) -> replace(t, p => replace(p, " " => "")), Seshat.CLEAN_UP_TOKENIZATION; init = reference["text"])
	@test (abs(sum(Float64, x) - reference["pixel_sum"]) < 1.0e-6, close, [n.start; [argmax(c) - 1 for c in eachcol(output)]],
		join(c.text for c in Seshat.decode(model, output))) == (true, true, reference["ids"], text)
end

@testset "TRIDIS v2: TrOCR described as the Transcription panel describes a recognition model" begin
	path = model_path(:tridis_v2)
	model = load_model(path)
	spec = model_specification(path)
	checks = check_model(model, spec.vgsl; source = path, text = "sicut ait p̃s")
	record = model_record(model; source = path)
	# Its 636 tensors against the shapes of TrOCR-large (a Vision Transformer of 24 blocks, a decoder of 12 layers, 1024 wide);
	# 8000 tokens, the first 256 of one byte each, so that it writes any character
	@test (spec.task, spec.architecture, spec.height, length(spec.alphabet), spec.alphabet[1:3], checks.architecture_matches,
		length(checks.architecture), checks.outputs, checks.coverage.lacking, Seshat.trocr_weights(model),
		[record[k] for k in ("label", "architecture", "languages", "references")]) ==
		("recognition", "TrOCR", 384, 8000, ["<s>", "<pad>", "</s>"], true, 636, 8000, Pair{Char, Int}[], 522097472,
			["tridis-v2", "TrOCR", "Latin, Old French, Middle High German, Spanish", "Tor2024a; Tor2025a; LLCCL...2023a"])
end

# TrOCR Medieval Base through Seshat, downloaded the first time it is used (1.3 GB): an encoder of TrOCR-base, narrower
# than its decoder, whose attention to the image reads the encoder's output as it is, and an output layer tied to its
# input embeddings; on trocr_line.png, against CREMMA Medieval LAT's authoritative transcription of the line

@testset "TrOCR Medieval Base: TrOCR-base read, its beam search from its configuration" begin
	path = model_path(:trocr_medieval_base)
	model = load_model(path)
	checks = check_model(model; source = path, text = "sicut ait p̃s")
	record = model_record(model; source = path)
	output = Seshat.network_output(model, Seshat.network_input(model, read_image(joinpath(DATA, "trocr_line.png"))))
	text = join(c.text for c in Seshat.decode(model, output))
	authoritative = "sicut ait p̃s. Quoniam apud te est fons vite. ideo"
	# The 478 tensors of its file but the encoder's pooler, unused, against the shapes of TrOCR-base (a Vision
	# Transformer of 12 blocks, 768 wide, a decoder of 12 layers, 1024 wide); RoBERTa's 50265 tokens; the beam search
	# of its config.json; at most 2 of the line's 50 characters read otherwise than CREMMA's transcription has them
	@test (length(model.network.blocks), length(model.network.cls), size(model.network.embedding, 1), checks.architecture_matches,
		length(checks.architecture), checks.outputs, checks.coverage.lacking, model.generation,
		[record[k] for k in ("label", "architecture", "languages", "references")],
		Seshat.edit_distance(collect(text), collect(authoritative)) <= 2) ==
		(12, 768, 1024, true, 478, 50265, Pair{Char, Int}[], (beams = 4, length_penalty = 2.0, no_repeat = 3, max_length = 64, early_stopping = true),
			["trocr-medieval-base", "TrOCR", "Latin, French, Spanish", "LLCCL...2023a; CPVCC...2024a"], true)
end

# NDLkotenOCR's recognition model through Seshat, downloaded the first time it is used (397 MB): against transformers
# 5.8.1 (ndlkotenocr_transformers.toml), as NDLkotenOCR's text_recognition.py cuts and reads the lines of
# ndlkotenocr_page.jpg that NDLkotenOCR-Lite's RTMDet finds

@testset "NDLkotenOCR: TrOCR's network with a RoBERTa decoder, its beam search and texts" begin
	model = load_model(:ndlkotenocr)
	reference = Seshat.TOML.parsefile(joinpath(DATA, "ndlkotenocr_transformers.toml"))
	image = read_image(joinpath(DATA, "ndlkotenocr_page.jpg"))
	page = segment(load_segmenter(:ndlkotenocr_lite_layout), image; text_direction = "vertical-rl")
	n = model.network
	xs = [Seshat.trocr_input(n, Seshat.network_input(model, Seshat.line_cut(model, image, l))) for l in page.lines]
	ids = reference["ids"][2]
	ids = ids[1:findnext(==(n.eos), ids, 2)]
	cache = Seshat.TrOCRCache(n, Seshat.trocr_encode(n, xs[2]), length(ids), 1)
	logits = [Seshat.trocr_step!(cache, n, [token], p - 1)[:, 1] for (p, token) in enumerate(ids[1:end - 1])]
	# The five greatest outputs of each step of the second line, given transformers' tokens before it, in transformers'
	# order, within 0.02; the sums of the lines' pixels within 10 of sums of 125,000 to 227,000, as the page is decoded
	# from its JPEG by OpenCV there and by Seshat here
	close = all(zip(logits, reference["steps"])) do (l, step)
		partialsortperm(l, 1:5; rev = true) .- 1 == step["tokens"] && maximum(abs.(l[step["tokens"] .+ 1] .- step["logits"])) <= 0.02
	end
	texts = [p.text for p in recognise(model, image, page.lines)]
	@test (maximum(abs.(sum.(Float64, xs) .- reference["pixel_sums"])) < 10, length(logits), close, texts) ==
		(true, length(reference["steps"]), true, reference["texts"])
end

@testset "NDLkotenOCR: TrOCR described as the Transcription panel describes a recognition model" begin
	path = model_path(:ndlkotenocr)
	model = load_model(path)
	spec = model_specification(path)
	checks = check_model(model, spec.vgsl; source = path, text = "いまはむかしたけとりのおきなといふ")
	record = model_record(model; source = path)
	# Its 487 tensors against the shapes of a Vision Transformer of 12 blocks, 768 wide, and a RoBERTa of 12 layers,
	# 256 wide; 5000 outputs, of which the last 198 have no token in the tokenizer, a character each of the others
	@test (spec.task, spec.architecture, spec.height, length(spec.alphabet), spec.alphabet[1:3], checks.architecture_matches,
		length(checks.architecture), checks.outputs, checks.coverage.lacking, length(checks.unlabelled), Seshat.trocr_weights(model),
		[record[k] for k in ("label", "architecture", "languages", "references")]) ==
		("recognition", "TrOCR", 384, 4802, ["[PAD]", "[UNK]", "[CLS]"], true, 487, 5000, Pair{Char, Int}[], 198, 99990664,
			["ndlkotenocr", "TrOCR", "Japanese", "LLCCL...2023a"])
end

# NDLkotenOCR fine-tuned: its tokenizer, WordPiece of one character a token, against the tokens transformers wrote on
# the page's lines after its starting one; one epoch on four of the page's lines, saved and read again

@testset "NDLkotenOCR: its tokenizer, fine-tuned, saved and read again" begin
	model = load_model(:ndlkotenocr)
	n = model.network
	reference = Seshat.TOML.parsefile(joinpath(DATA, "ndlkotenocr_transformers.toml"))
	image = read_image(joinpath(DATA, "ndlkotenocr_page.jpg"))
	page = segment(load_segmenter(:ndlkotenocr_lite_layout), image; text_direction = "vertical-rl")
	tokenizer = Seshat.trocr_tokenizer(Seshat.trocr_tokenizer_path(model))
	written = [ids[2:findnext(==(n.eos), ids, 2)] for ids in reference["ids"]]
	# one epoch on four of the page's lines, the texts transformers read, saved as NDLkotenOCR's folder and read again
	lines = [Seshat.TrainingLine(Seshat.line_cut(model, image, l), t) for (l, t) in zip(page.lines[1:4], reference["texts"][1:4])]
	tuned, report = fine_tune(model, lines; validation = lines, epochs = 1, batch_size = 2, verbose = false, rng = Xoshiro(1))
	folder = save_model(joinpath(mktempdir(), "tuned"), tuned)
	saved = load_model(folder)
	@test ([Seshat.encode(tokenizer, t) for t in reference["texts"]] == written,
		length(report.epochs), tuned.network.embedding != n.embedding, saved.network.embedding == tuned.network.embedding,
		saved.network.output_bias == tuned.network.output_bias, saved.network.token_type == tuned.network.token_type,
		saved.network.bridge == tuned.network.bridge, saved.network.tied, sort(readdir(folder)),
		saved.metadata["seshat"]["label"], [p.text for p in recognise(saved, image, page.lines[1:4])] ==
		[p.text for p in recognise(tuned, image, page.lines[1:4])]) ==
		(true, 1, true, true, true, true, true, true,
			["NOTICE.md", "decoder-roberta-v3", "kotenseki-trocr-honkoku-ver2"], "ndlkotenocr:fine-tuned", true)
end

# Gujarati OCR through Seshat, downloaded the first time it is used (1.3 GB): a TrOCR model of TrOCR-base's design,
# read by the greedy search of its model card, against transformers 5.8.1 (trocr_gujarati_transformers.toml) on
# trocr_gujarati.png, a line of printed Gujarati of 1887: its eleven words, each alone, as the model was trained to read
# them, and the whole line, which it cannot read, cut at 64 tokens; and the line read by recognise, which cuts it into
# its words and joins their texts

const GUJARATI = load_model(:gujarati_ocr)

@testset "Gujarati OCR: $(name), its network, greedy search and text" for name in ["word$(k)" for k in 1:11] ∪ ["line"]
	model = GUJARATI
	case = Seshat.TOML.parsefile(joinpath(DATA, "trocr_gujarati_transformers.toml"))["cases"][name]
	image = read_image(joinpath(DATA, "trocr_gujarati.png"))
	if haskey(case, "box")
		left, top, right, bottom = case["box"]
		image = image[:, left + 1:right, top + 1:bottom]
	end
	n = model.network
	x = Seshat.trocr_input(n, Float32.(image))
	cache = Seshat.TrOCRCache(n, Seshat.trocr_encode(n, x), length(case["ids"]), 1)
	logits = [Seshat.trocr_step!(cache, n, [token], p - 1)[:, 1] for (p, token) in enumerate(case["ids"][1:end - 1])]
	# The five greatest outputs of each step, given transformers' tokens before it, in transformers' order, within 0.001
	close = all(zip(logits, case["steps"])) do (l, step)
		partialsortperm(l, 1:5; rev = true) .- 1 == step["tokens"] && maximum(abs.(l[step["tokens"] .+ 1] .- step["logits"])) <= 1.0e-3
	end
	output = Seshat.network_output(model, Seshat.network_input(model, image))
	@test (abs(sum(Float64, x) - case["pixel_sum"]) < 1.0e-6, close, [n.start; [argmax(c) - 1 for c in eachcol(output)]],
		join(c.text for c in Seshat.decode(model, output))) == (true, true, case["ids"], case["text"])
end

@testset "Gujarati OCR: a line read word by word" begin
	cases = Seshat.TOML.parsefile(joinpath(DATA, "trocr_gujarati_transformers.toml"))["cases"]
	image = read_image(joinpath(DATA, "trocr_gujarati.png"))
	line = TextLine("l1", [(0, 60), (1361, 60)], [(0, 0), (1361, 0), (1361, 79), (0, 79)], "")
	# the words of the line, from the boxes of the reference, and its text, those of the words read by transformers joined
	words = line_words(image, line)
	read = recognise(GUJARATI, image, [line])
	@test (reads_words(GUJARATI), [w.boundary for w in words], read[1].id, read[1].text) ==
		(true, [let (a, _, b, _) = cases["word$(k)"]["box"]; [(a, 0), (b, 0), (b, 79), (a, 79)] end for k in 1:11], "l1",
			join((cases["word$(k)"]["text"] for k in 1:11), ' '))
end

@testset "Gujarati OCR: described as the Transcription panel describes a recognition model" begin
	path = model_path(:gujarati_ocr)
	model = GUJARATI
	checks = check_model(model; source = path, text = "વર્ગની સ્વચ્છંદ")
	record = model_record(model; source = path)
	# The 478 tensors of TrOCR-base's shapes, 333,331,200 weights; RoBERTa's 50265 tokens of bytes, which write any character
	@test (checks.architecture_matches, length(checks.architecture), checks.outputs, checks.coverage.lacking, Seshat.trocr_weights(model),
		model.generation, [record[k] for k in ("label", "architecture", "languages")]) ==
		(true, 478, 50265, Pair{Char, Int}[], 333331200, (beams = 1, length_penalty = 1.0, no_repeat = 0, max_length = 65, early_stopping = false),
			["gujarati-ocr", "TrOCR", "Gujarati"])
end

# ru-trocr-1700s through Seshat, downloaded the first time it is used (1.3 GB): a TrOCR model of TrOCR-base's design,
# read from the token 0 by the beam search of its generation configuration, against transformers 5.8.1
# (trocr_russian_transformers.toml) on trocr_russian.png, the first seven lines of page 40 of Lomonosov's Russian Grammar
# (1755), each cut to its box; transformers' texts with the spaces of clean_up_tokenization dropped, as its tokenizer
# asks and as transformers 4.44.1, which it was trained with, drops them

const RU_TROCR = load_model(:ru_trocr_1700s)

@testset "ru-trocr-1700s: line $(k), its network, beam search and text" for k in 1:7
	model = RU_TROCR
	case = Seshat.TOML.parsefile(joinpath(DATA, "trocr_russian_transformers.toml"))["cases"]["line$(k)"]
	left, top, right, bottom = case["box"]
	image = read_image(joinpath(DATA, "trocr_russian.png"))[:, left + 1:right, top + 1:bottom]
	n = model.network
	x = Seshat.trocr_input(n, Float32.(image))
	cache = Seshat.TrOCRCache(n, Seshat.trocr_encode(n, x), length(case["ids"]), 1)
	logits = [Seshat.trocr_step!(cache, n, [token], p - 1)[:, 1] for (p, token) in enumerate(case["ids"][1:end - 1])]
	# The five greatest outputs of each step, given transformers' tokens before it, in transformers' order, within 0.001
	close = all(zip(logits, case["steps"])) do (l, step)
		partialsortperm(l, 1:5; rev = true) .- 1 == step["tokens"] && maximum(abs.(l[step["tokens"] .+ 1] .- step["logits"])) <= 1.0e-3
	end
	output = Seshat.network_output(model, Seshat.network_input(model, image))
	text = foldl((t, p) -> replace(t, p => replace(p, " " => "")), Seshat.CLEAN_UP_TOKENIZATION; init = case["text"])
	@test (abs(sum(Float64, x) - case["pixel_sum"]) < 1.0e-6, close, [n.start; [argmax(c) - 1 for c in eachcol(output)]],
		join(c.text for c in Seshat.decode(model, output))) == (true, true, case["ids"], text)
end

@testset "ru-trocr-1700s: described as the Transcription panel describes a recognition model" begin
	path = model_path(:ru_trocr_1700s)
	model = RU_TROCR
	checks = check_model(model; source = path, text = "человѣческомъ")
	record = model_record(model; source = path)
	# The 478 tensors of TrOCR-base's shapes (of its file's 480, all but the encoder's pooler, which TrOCR does not use),
	# 333,331,200 weights, its output tied to its input embeddings; RoBERTa's 50265 tokens of bytes
	@test (checks.architecture_matches, length(checks.architecture), checks.outputs, checks.coverage.lacking, Seshat.trocr_weights(model),
		model.network.start, model.generation, [record[k] for k in ("label", "architecture", "languages", "references")]) ==
		(true, 478, 50265, Pair{Char, Int}[], 333331200, 0, (beams = 4, length_penalty = 1.0, no_repeat = 0, max_length = 256, early_stopping = true),
			["ru-trocr-1700s", "TrOCR", "Russian", "LLCCL...2023a"])
end

# cyrillic-htr-model through Seshat, downloaded the first time it is used (2.2 GB): a TrOCR model of TrOCR-large's design,
# its weights saved by PyTorch, read from the token 0 by the beam search of its generation configuration, against
# transformers 5.8.1 (trocr_cyrillic_hand_transformers.toml) on trocr_cyrillic_hand.png, the ten lines of Alexander
# Pushkin's autograph of the Akathist to Ekaterina Nikolaevna Karamzina (1827), each cut to its box; transformers' texts
# with the spaces of clean_up_tokenization dropped, as for ru-trocr-1700s

const CYRILLIC_HTR = load_model(:cyrillic_htr)

@testset "cyrillic-htr-model: line $(k), its network, beam search and text" for k in 1:10
	model = CYRILLIC_HTR
	case = Seshat.TOML.parsefile(joinpath(DATA, "trocr_cyrillic_hand_transformers.toml"))["cases"]["line$(k)"]
	left, top, right, bottom = case["box"]
	image = read_image(joinpath(DATA, "trocr_cyrillic_hand.png"))[:, left + 1:right, top + 1:bottom]
	n = model.network
	x = Seshat.trocr_input(n, Float32.(image))
	cache = Seshat.TrOCRCache(n, Seshat.trocr_encode(n, x), length(case["ids"]), 1)
	logits = [Seshat.trocr_step!(cache, n, [token], p - 1)[:, 1] for (p, token) in enumerate(case["ids"][1:end - 1])]
	# The five greatest outputs of each step, given transformers' tokens before it, in transformers' order, within 0.001
	close = all(zip(logits, case["steps"])) do (l, step)
		partialsortperm(l, 1:5; rev = true) .- 1 == step["tokens"] && maximum(abs.(l[step["tokens"] .+ 1] .- step["logits"])) <= 1.0e-3
	end
	output = Seshat.network_output(model, Seshat.network_input(model, image))
	text = foldl((t, p) -> replace(t, p => replace(p, " " => "")), Seshat.CLEAN_UP_TOKENIZATION; init = case["text"])
	@test (abs(sum(Float64, x) - case["pixel_sum"]) < 1.0e-6, close, [n.start; [argmax(c) - 1 for c in eachcol(output)]],
		join(c.text for c in Seshat.decode(model, output))) == (true, true, case["ids"], text)
end

@testset "cyrillic-htr-model: described as the Transcription panel describes a recognition model" begin
	path = model_path(:cyrillic_htr)
	model = CYRILLIC_HTR
	checks = check_model(model; source = path, text = "Тебѣ высокое свѣтило")
	record = model_record(model; source = path)
	# The 635 tensors of TrOCR-large's shapes (of its file's 637, all but the encoder's pooler, which TrOCR does not use),
	# its output layer without a bias, 608,793,600 weights; RoBERTa's 50265 tokens of bytes and the 71 it adds
	@test (checks.architecture_matches, length(checks.architecture), checks.outputs, checks.coverage.lacking, Seshat.trocr_weights(model),
		model.network.start, model.generation, [record[k] for k in ("label", "architecture", "languages", "references")]) ==
		(true, 635, 50336, Pair{Char, Int}[], 608793600, 0, (beams = 4, length_penalty = 2.0, no_repeat = 3, max_length = 128, early_stopping = true),
			["cyrillic-htr-model", "TrOCR", "Russian", "LLCCL...2023a"])
end

# cyrillic-large-handwritten through Seshat, downloaded the first time it is used (2.4 GB): a DINOv2 encoder, which reads a
# line scaled to 182 by 1022 pixels by Pillow's bicubic filter and normalised by ImageNet's mean and standard deviation,
# its positions interpolated to that image, and a RoBERTa decoder whose padding index is 0, read from the token 1 by the
# greedy search of its generation configuration, against transformers 5.8.1 (trocr_cyrillic_hand_large_transformers.toml)
# on the ten lines of Pushkin's autograph of trocr_cyrillic_hand.png; transformers' texts with the spaces of
# clean_up_tokenization dropped, as for ru-trocr-1700s

const CYRILLIC_LARGE = load_model(:cyrillic_large)

@testset "cyrillic-large-handwritten: line $(k), its encoder, greedy search and text" for k in 1:10
	model = CYRILLIC_LARGE
	case = Seshat.TOML.parsefile(joinpath(DATA, "trocr_cyrillic_hand_large_transformers.toml"))["cases"]["line$(k)"]
	left, top, right, bottom = case["box"]
	image = read_image(joinpath(DATA, "trocr_cyrillic_hand.png"))[:, left + 1:right, top + 1:bottom]
	n = model.network
	x = Seshat.trocr_input(n, Float32.(image))
	encoded = Seshat.trocr_encode(n, x)
	cache = Seshat.TrOCRCache(n, encoded, length(case["ids"]), 1)
	logits = [Seshat.trocr_step!(cache, n, [token], p - 1)[:, 1] for (p, token) in enumerate(case["ids"][1:end - 1])]
	# The encoder's first values within 1e-4, and the five greatest outputs of each step, given transformers' tokens
	# before it, in transformers' order, within 0.001
	same_encoding = maximum(abs.(encoded[1:4, 1:2] .- reduce(hcat, case["encoded_first"]))) <= 1.0e-4
	close = all(zip(logits, case["steps"])) do (l, step)
		partialsortperm(l, 1:5; rev = true) .- 1 == step["tokens"] && maximum(abs.(l[step["tokens"] .+ 1] .- step["logits"])) <= 1.0e-3
	end
	output = Seshat.network_output(model, Seshat.network_input(model, image))
	text = foldl((t, p) -> replace(t, p => replace(p, " " => "")), Seshat.CLEAN_UP_TOKENIZATION; init = case["text"])
	@test (abs(sum(Float64, x) - case["pixel_sum"]) < 1.0e-6, same_encoding, close, [n.start; [argmax(c) - 1 for c in eachcol(output)]],
		join(c.text for c in Seshat.decode(model, output))) == (true, true, true, case["ids"], text)
end

@testset "cyrillic-large-handwritten: described as the Transcription panel describes a recognition model" begin
	path = model_path(:cyrillic_large)
	model = CYRILLIC_LARGE
	checks = check_model(model; source = path, text = "Тебѣ высокое свѣтило")
	record = model_record(model; source = path)
	specification = Seshat.model_specification(path)
	# The 762 tensors of its file's 763 that it reads, all but lm_head.bias, which transformers does not use;
	# 610,502,745 weights; 50265 outputs, of which the last 8 have no token in its tokenizer of 50257
	@test (checks.architecture_matches, length(checks.architecture), checks.outputs, checks.unlabelled, checks.coverage.lacking,
		Seshat.trocr_weights(model), model.network.start, model.generation, (specification.height, specification.widths),
		[record[k] for k in ("label", "architecture", "languages", "references")]) ==
		(true, 762, 50265, collect(50257:50264), Pair{Char, Int}[], 610502745, 1,
			(beams = 1, length_penalty = 1.0, no_repeat = 0, max_length = 128, early_stopping = false), (182, [1022]),
			["cyrillic-large-handwritten", "TrOCR", "Russian", "LLCCL...2023a"])
end

@testset "a new TrOCR model of XLM-RoBERTa's tokens, its texts written as transformers decodes them" begin
	# a model of 2.2 GB; the tokens of 28 texts by XLM-RoBERTa's tokenizer and their texts, by tokenizers 0.23.3
	reference = JSON.parsefile(joinpath(DATA, "trocr_tokens.json"))
	model = new_model(TrOCRRecogniser, joinpath(mktempdir(), "xlmr"); tokens = :xlm_roberta, rng = Xoshiro(1))
	texts = map(reference["unigram"]) do u
		output = zeros(Float32, length(model.network.output_bias), length(u["ids"]))
		foreach(((k, i),) -> output[i + 1, k] = 1, enumerate(u["ids"]))
		join(c.text for c in Seshat.decode(model, output))
	end
	@test (length(model.tokens), size(model.network.embedding), all(iszero, model.network.embedding[:, 2]), model.decoding,
		texts == [u["decoded"] for u in reference["unigram"]]) == (250002, (1024, 250002), true, (metaspace = true, clean_up = false), true)
end

# cyrillic-large-handwritten fine-tuned: its RoBERTa decoder one epoch on four of the lines of Pushkin's autograph, the
# texts transformers read, its DINOv2 encoder kept as it is, as training both needs some 10 GB for the 610 million weights,
# their gradients and AdamW's state; saved and read again

@testset "cyrillic-large-handwritten: its decoder fine-tuned, saved and read again" begin
	model = CYRILLIC_LARGE
	cases = Seshat.TOML.parsefile(joinpath(DATA, "trocr_cyrillic_hand_large_transformers.toml"))["cases"]
	image = read_image(joinpath(DATA, "trocr_cyrillic_hand.png"))
	lines = map(1:4) do k
		left, top, right, bottom = cases["line$(k)"]["box"]
		Seshat.TrainingLine(image[:, left + 1:right, top + 1:bottom], cases["line$(k)"]["text"])
	end
	tuned, report = fine_tune(model, lines; validation = lines, encoder = false, epochs = 1, batch_size = 2, verbose = false,
		rng = Xoshiro(1))
	saved = load_model(save_model(joinpath(mktempdir(), "tuned"), tuned))
	read_line(m) = join(c.text for c in Seshat.decode(m, Seshat.network_output(m, Seshat.network_input(m, lines[1].image))))
	@test (length(report.epochs), tuned.network.patch_weight == model.network.patch_weight,
		tuned.network.output_weight != model.network.output_weight, saved.network.output_weight == tuned.network.output_weight,
		saved.network.embedding == tuned.network.embedding, saved.network.tied, read_line(saved) == read_line(tuned)) ==
		(1, true, true, true, true, false, true)
end

@testset "cyrillic-large-handwritten: LoRA on its encoder and decoder, the model saved and its adapter merged again" begin
	model = CYRILLIC_LARGE
	cases = Seshat.TOML.parsefile(joinpath(DATA, "trocr_cyrillic_hand_large_transformers.toml"))["cases"]
	image = read_image(joinpath(DATA, "trocr_cyrillic_hand.png"))
	lines = map(1:4) do k
		left, top, right, bottom = cases["line$(k)"]["box"]
		Seshat.TrainingLine(image[:, left + 1:right, top + 1:bottom], cases["line$(k)"]["text"])
	end
	tuned, report = fine_tune(model, lines; validation = lines, lora = 8, epochs = 1, batch_size = 2, learning_rate = 1e-3,
		verbose = false, rng = Xoshiro(1))
	saved = load_model(save_model(joinpath(mktempdir(), "tuned"), tuned))
	again = load_adapter(model, save_adapter(joinpath(mktempdir(), "adapter"), report.lora))
	read_line(m) = join(c.text for c in Seshat.decode(m, Seshat.network_output(m, Seshat.network_input(m, lines[1].image))))
	b, m = tuned.network.blocks[1], model.network.blocks[1]
	# the linear layers changed, the rest kept, and the adapter merged again into the published model giving the same weights
	@test (length(report.lora.adapters), Seshat.lora_size(report.lora), b.attention.q_weight != m.attention.q_weight,
		b.attention.q_bias == m.attention.q_bias, b.norm1.weight == m.norm1.weight, tuned.network.embedding == model.network.embedding,
		saved.network.blocks[1].attention.q_weight == b.attention.q_weight, again.network.blocks[1].attention.q_weight == b.attention.q_weight,
		read_line(saved) == read_line(tuned)) == (265, 6111232, true, true, true, true, true, true, true)
end
