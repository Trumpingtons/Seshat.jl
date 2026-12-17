# PaddleOCR-VL-1.8 through Seshat, downloaded the first time it is used (1.9 GB), against transformers 5.8.1
# (paddleocrvl_transformers.toml), on three crops: trocr_line.png, a line of Leipzig, Universitätsbibliothek, Ms 758,
# folio 228r, from CREMMA Medieval LAT (CC BY 4.0), read with the prompt OCR:; a paragraph of two lines of
# doclayout_page.jpg, a page of this package's vignette, read with OCR:; and a formula of two cases of formula_bent.jpg,
# read with Formula Recognition:. Run with SESHAT_TEST_PADDLEOCRVL=true, for its download.

const PADDLEOCRVL_REFERENCE = Seshat.TOML.parsefile(joinpath(DATA, "paddleocrvl_transformers.toml"))
const PADDLEOCRVL = load_model(:paddleocr_vl)

# The image of the crop `case`, cut to its box (left, top, right and bottom, as PIL's crop)
function paddleocrvl_case(case)
	image = read_image(joinpath(DATA, case["file"]))
	haskey(case, "box") || return image
	left, top, right, bottom = case["box"]
	image[:, left + 1:right, top + 1:bottom]
end

@testset "PaddleOCR-VL-1.8: its tokenizer" begin
	tokenizer = PADDLEOCRVL.tokenizer
	reference = PADDLEOCRVL_REFERENCE["tokenizer"]
	# the prompts of the six tasks, and texts of Latin, of medieval abbreviations, Greek, Chinese, OTSL's tags and spaces
	@test ([Seshat.encode(tokenizer, text) for text in reference["texts"]], [Seshat.decode(tokenizer, ids) for ids in reference["ids"]]) ==
		(reference["ids"], reference["decoded"])
end

@testset "PaddleOCR-VL-1.8: $(name), its network and text" for name in ("line", "paragraph", "formula")
	case = PADDLEOCRVL_REFERENCE["cases"][name]
	n = PADDLEOCRVL.network
	image = paddleocrvl_case(case)
	x = Seshat.paddleocrvl_input(image)
	rows, columns = size(x, 2) ÷ n.patch, size(x, 1) ÷ n.patch
	projected = Seshat.paddleocrvl_project(n, Seshat.paddleocrvl_encode(n, x), rows, columns)
	prompt = Seshat.paddleocrvl_prompt(PADDLEOCRVL, size(projected, 2); task = case["task"])
	# each step given transformers' tokens before it
	embedded, positions = Seshat.paddleocrvl_embed(n, prompt, projected, rows ÷ n.merge, columns ÷ n.merge)
	cache = Seshat.PaddleOCRVLCache(n, length(prompt) + 64)
	logits = [copy(Seshat.paddleocrvl_decode!(cache, n, embedded, positions))]
	for token in case["generated"][1:end - 1]
		push!(logits, copy(Seshat.paddleocrvl_decode!(cache, n, Seshat.paddleocrvl_embedding(n, [token]), fill(cache.next, 3, 1))))
	end
	# The five greatest outputs of each step, in transformers' order, within 0.001
	close = all(zip(logits, case["steps"])) do (l, step)
		partialsortperm(l, 1:5; rev = true) .- 1 == step["tokens"] && maximum(abs.(l[step["tokens"] .+ 1] .- step["logits"])) <= 1.0e-3
	end
	@test ([size(image, 2), size(image, 3)], [rows, columns], abs(sum(Float64, x) - case["pixel_sum"]) < 1.0e-6, prompt, close,
		Seshat.decode(PADDLEOCRVL.tokenizer, case["generated"])) == (case["size"], case["grid"][2:3], true, case["input_ids"], true, case["text"])
end

@testset "PaddleOCR-VL-1.8: the training forward pass of its decoder, the whole sequence at once, gives the logits of reading it token by token" begin
	case = PADDLEOCRVL_REFERENCE["cases"]["line"]
	n = PADDLEOCRVL.network
	x = Seshat.paddleocrvl_input(paddleocrvl_case(case))
	rows, columns = size(x, 2) ÷ n.patch, size(x, 1) ÷ n.patch
	projected = Seshat.paddleocrvl_project(n, Seshat.paddleocrvl_encode(n, x), rows, columns)
	prompt = Seshat.paddleocrvl_prompt(PADDLEOCRVL, size(projected, 2); task = case["task"])
	text = case["generated"]
	# token by token, as the model reads
	embedded, positions = Seshat.paddleocrvl_embed(n, prompt, projected, rows ÷ n.merge, columns ÷ n.merge)
	cache = Seshat.PaddleOCRVLCache(n, length(prompt) + 64)
	stepped = [copy(Seshat.paddleocrvl_decode!(cache, n, embedded, positions))]
	for token in text[1:end - 1]
		push!(stepped, copy(Seshat.paddleocrvl_decode!(cache, n, Seshat.paddleocrvl_embedding(n, [token]), fill(cache.next, 3, 1))))
	end
	# all at once, as it is trained
	sequence, places, outputs = Seshat.paddleocrvl_sequence(n, prompt, projected, rows ÷ n.merge, columns ÷ n.merge, text)
	logits, saved = Seshat.paddleocrvl_decoder_forward(n, sequence, places, outputs)
	@test (size(logits, 2), length(saved.layers), maximum(maximum(abs.(logits[:, i] .- stepped[i])) for i in eachindex(stepped)) <= 1.0e-3) ==
		(length(text), length(n.layers), true)
	# the loss of the line's tokens, their end left out, against the probabilities the reading gives each token it writes
	_, probabilities, _ = Seshat.paddleocrvl_generate(n, prompt, projected, rows ÷ n.merge, columns ÷ n.merge)
	loss = Seshat.token_cross_entropy!(copy(logits), [text[1:end - 1] .+ 1; 0])
	targets = Seshat.paddleocrvl_targets(PADDLEOCRVL, Seshat.decode(PADDLEOCRVL.tokenizer, text))
	@test (abs(loss + sum(log, Float64.(probabilities))) < 1.0e-3, last(targets) == n.eos, first(targets) != 1) == (true, true, true)
end

@testset "PaddleOCR-VL-1.8: a line read as recognise reads it" begin
	case = PADDLEOCRVL_REFERENCE["cases"]["line"]
	image = paddleocrvl_case(case)
	output = Seshat.network_output(PADDLEOCRVL, Seshat.network_input(PADDLEOCRVL, image))
	@test ([argmax(c) - 1 for c in eachcol(output)], join(c.text for c in Seshat.decode(PADDLEOCRVL, output))) ==
		(case["generated"][1:end - 1], case["text"])
end

@testset "PaddleOCR-VL-1.8: described as the Transcription panel describes a recognition model" begin
	path = model_path(:paddleocr_vl)
	spec = model_specification(path)
	checks = check_model(PADDLEOCRVL; source = path, text = "ſicut ait p̄ſ")
	record = model_record(PADDLEOCRVL; source = path)
	# 608 of the 620 tensors of its file, 905,601,648 weights, all but SigLIP's pooling head and the positions of packed
	# images, which it does not use; the 101,316 tokens of its tokenizer, of an output layer of 103,424
	@test (spec.task, spec.architecture, length(spec.alphabet), checks.architecture_matches, length(checks.architecture), checks.outputs,
		checks.coverage.lacking, sum(t.count for t in weight_tensors(PADDLEOCRVL)),
		[record[k] for k in ("label", "architecture", "languages", "references")]) ==
		("recognition", "PaddleOCR-VL", 101316, true, 608, 103424, Pair{Char, Int}[], 905601648,
			["paddleocr-vl-1.8", "PaddleOCR-VL", "English, Chinese, multilingual", "CLZWZ...2026a"])
end
