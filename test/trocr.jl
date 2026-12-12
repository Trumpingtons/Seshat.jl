# TRIDIS v2, TrOCR Medieval Base and NDLkotenOCR through Seshat, downloaded the first time they are used (2.3 GB, 1.3 GB and 397 MB). TRIDIS v2: against transformers 5.8.1 (trocr_transformers.toml),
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
