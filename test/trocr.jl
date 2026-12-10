# TRIDIS v2 through Seshat, downloaded the first time (2.3 GB): against transformers 5.8.1 (trocr_transformers.toml),
# as TRIDIS v2's README loads it, on trocr_line.png, a line of Leipzig, Universitätsbibliothek, Ms 758, folio 228r,
# scaled to half its size, from CREMMA Medieval LAT (CC BY 4.0). Run with SESHAT_TEST_TROCR=true, for its download.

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
