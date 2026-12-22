# PaddlePaddle's PP-OCRv6 through Seshat, its detection and recognition models installed with Seshat (88 MB and
# 77 MB): against PaddleOCR 3.8.0 (paddleocr_reference.toml) on paddleocr_page.jpg, a cut of a page of the State
# Council Gazette of 1990 (issue 7) in Chinese Wikisource, rows 900 to 1,500 of the page, the decision of the National
# People's Congress on the Committee for the Basic Law of Hong Kong; and OpenCV 4.10's minAreaRect on four-sided
# boxes, as PaddleOCR calls it, bit for bit.

@testset "PP-OCRv6: PaddleOCR's lines and text" begin
	detector = load_segmenter(:pp_ocrv6_medium_det)
	model = load_model(:pp_ocrv6_medium_rec)
	reference = Seshat.TOML.parsefile(joinpath(DATA, "paddleocr_reference.toml"))
	image = read_image(joinpath(DATA, "paddleocr_page.jpg"))
	page = segment(detector, image)
	@test [[collect(p) for p in l.boundary] for l in page.lines] == reference["boxes"]
	@test [p.text for p in recognise(model, image, page.lines)] == reference["texts"]
end

# One reading of the page, its views decoded from it: without language context, PaddleOCR's text; with a lexicon and
# with a language model of characters (both of the reference's lines), the text recognise reads with them
@testset "PP-OCRv6: views of one reading" begin
	model = load_model(:pp_ocrv6_medium_rec)
	reference = Seshat.TOML.parsefile(joinpath(DATA, "paddleocr_reference.toml"))
	image = read_image(joinpath(DATA, "paddleocr_page.jpg"))
	lines = segment(load_segmenter(:pp_ocrv6_medium_det), image).lines
	reading = read_outputs(model, image, lines)
	lexicon = Lexicon(reference["texts"]; name = "page")
	characters = CharacterLanguageModel(reference["texts"]; order = 3, name = "page")
	plain, with_lexicon = recognise(reading), apply_lexicon(reading, lexicon)
	with_characters = apply_language_model(reading, characters; weight = 0.5, bonus = 1)
	@test ([p.text for p in plain], [p.text for p in with_lexicon], [p.text for p in with_characters]) ==
		(reference["texts"], [p.text for p in recognise(model, image, lines; lexicon)],
			[p.text for p in recognise(model, image, lines; language_model = characters, language_weight = 0.5, insertion_bonus = 1)])
	@test (unique(p.decoding for p in plain), unique(p.decoding for p in with_characters),
		endswith(apply_lexicon(reading, lexicon; ratio = 3)[1].decoding, ", ratio 3.0)")) ==
		(["greedy"], ["beam search with the language model page (characters, order 3, weight 0.5, insertion bonus 1.0)"], true)
	# The weight of the lexicon given to recognise, on the page or on its reading, as to apply_lexicon
	heavier = [p.text for p in apply_lexicon(reading, lexicon; ratio = 3)]
	@test ([p.text for p in recognise(model, image, lines; lexicon, ratio = 3)], [p.text for p in recognise(reading; lexicon, ratio = 3)]) ==
		(heavier, heavier)
end

@testset "PP-OCRv6: OpenCV's rectangle of least area" begin
	# cv2.minAreaRect of OpenCV 4.10 on boxes of four corners, as single-precision bits: the centre, the size, the angle;
	# Seshat's in Float64, its centre and size within 0.001 of OpenCV's and its angle within 0.0001 degrees. And an
	# upright rectangle 4 wide and 2 high, its width the side at 90 degrees, and a square of side √2 at 45 degrees
	cases = [
		([(529, 502), (2807, 598), (2796, 867), (517, 771)], UInt32[1154467154, 1143676698, 1158582358, 1132896803, 1075470240]),
		([(536, 503), (2505, 252), (2524, 401), (555, 651)], UInt32[1153384448, 1138884610, 1125528800, 1157111317, 1118140544]),
		([(524, 521), (1620, 1214), (1508, 1391), (412, 698)], UInt32[1149108223, 1148125184, 1151473937, 1129411956, 1107376246]),
		([(870, 556), (2630, 641), (2625, 744), (865, 659)], UInt32[1155166208, 1143111679, 1155285622, 1120812568, 1076950371]),
		([(521, 485), (2177, -614), (2248, -507), (592, 592)], UInt32[1152192510, 3241148416, 1124100559, 1157132317, 1113700398])]
	near = map(cases) do (corners, bits)
		(c, s, a) = Seshat.min_area_rect(corners)
		opencv = Float64.(reinterpret.(Float32, bits))
		maximum(abs.([c..., s...] .- opencv[1:4])) < 1.0e-3 && abs(a - opencv[5]) < 1.0e-4
	end
	upright = Seshat.min_area_rect([(0, 0), (4, 0), (4, 2), (0, 2)])
	turned = Seshat.min_area_rect([(0, 1), (1, 0), (2, 1), (1, 2)])
	@test (near, upright, all(turned[1] .≈ (1.0, 1.0)) && all(turned[2] .≈ (sqrt(2), sqrt(2))), turned[3]) ==
		(fill(true, length(cases)), ((2.0, 1.0), (2.0, 4.0), 90.0), true, 45.0)
end

@testset "PP-OCRv6: described as the Transcription panel describes a model" begin
	for (name, task, architecture, tensors, weights, label) in (
			(:pp_ocrv6_medium_det, "segmentation", "PP-OCRv6_medium_det", 350, 21_993_025, "pp-ocrv6-medium-det"),
			(:pp_ocrv6_medium_rec, "recognition", "PP-OCRv6_medium_rec", 269, 19_176_118, "pp-ocrv6-medium-rec"))
		path = model_path(name)
		model = task == "segmentation" ? load_segmenter(path) : load_model(path)
		spec = model_specification(path)
		checks = check_model(model; source = joinpath(path, "model.safetensors"))
		record = model_record(model; source = path)
		# each tensor of the file against the shape the network of its configuration reads it at
		@test (spec.task, spec.architecture, length(weight_tensors(model)), sum(t -> t.count, weight_tensors(model)),
			checks.architecture_matches, record["label"], record["architecture"]) == (task, architecture, tensors, weights, true, label, architecture)
	end
	@test length(model_specification(model_path(:pp_ocrv6_medium_rec)).alphabet) == 18_709
end

@testset "PP-OCRv6: saved in PaddlePaddle's format" begin
	# the recognition model saved unchanged gives back PaddlePaddle's file, tensor for tensor, and reads as it did
	source = model_path(:pp_ocrv6_medium_rec)
	model = load_model(source)
	folder = mktempdir()
	save_model(joinpath(folder, "model.safetensors"), model)
	_, before = Seshat.read_safetensors(read(joinpath(source, "model.safetensors")), "before")
	_, after = Seshat.read_safetensors(read(joinpath(folder, "model.safetensors")), "after")
	characters(f) = Seshat.JSON.parsefile(joinpath(f, "preprocessor_config.json"))["character_list"]
	@test (sort(collect(keys(after))) == sort(collect(keys(before))),
		all(k -> after[k].shape == before[k].shape && after[k].values == before[k].values, keys(before)),
		characters(folder) == characters(source)) == (true, true, true)
	image = read_image(joinpath(DATA, "paddleocr_page.jpg"))
	lines = segment(load_segmenter(:pp_ocrv6_medium_det), image).lines[1:3]
	@test [p.text for p in recognise(load_model(folder), image, lines)] == [p.text for p in recognise(model, image, lines)]
	# saved under another name, as the training keeps its best epoch, alone in its folder, it reads as it did: its
	# characters and configuration are in its own metadata; model_save_path gives it a folder of its own
	alone = joinpath(mktempdir(), "best.safetensors")
	save_model(alone, model)
	@test (readdir(dirname(alone)), model_specification(alone).architecture, relpath(model_save_path(folder, "tuned", model), folder),
		[p.text for p in recognise(load_model(alone), image, lines)] == [p.text for p in recognise(model, image, lines)]) ==
		(["best.safetensors"], "PP-OCRv6_medium_rec", joinpath("tuned", "model.safetensors"), true)
end

# PP-OCRv6 Medium Cyrillic, PaddlePaddle's PP-OCRv6_medium_rec trained by Metrika Labs for Cyrillic and read from
# PaddlePaddle's own format, downloaded the first time (63 MB): against ONNX Runtime running the same model, with
# PaddleX's cut and preparation of a line as its model card gives them (ppocrv6_cyrillic_reference.toml), on the lines
# PP-OCRv6_medium_det finds in ppocrv6_cyrillic.jpg, rows 150 to 1,060 of page 121 of volume 2 of Vsevolod
# Krestovsky's 20 месяцев в действующей армии (1877—1878) (1879), from its scan in Wikimedia Commons, in the public
# domain; its tensors and weights against the header of the same model in safetensors, as Metrika Labs published it
# (huggingface.co/metrika-labs/PP-OCRv6_medium_rec_cyrillic_safetensors, at the commit 960bcce).
@testset "PP-OCRv6 Medium Cyrillic: the text and canvas of ONNX Runtime" begin
	model = load_model(:ppocrv6_cyrillic)
	reference = Seshat.TOML.parsefile(joinpath(DATA, "ppocrv6_cyrillic_reference.toml"))
	image = read_image(joinpath(DATA, "ppocrv6_cyrillic.jpg"))
	lines = segment(load_segmenter(:pp_ocrv6_medium_det), image).lines
	width(line) = size(Seshat.network_input(model, Seshat.line_image(model, Seshat.line_cut(model, image, line))), 1)
	# the texts as ONNX Runtime's, the width of each line's input within a column of its, as Seshat finds the boxes of
	# the lines in Float64 and OpenCV in single precision, a box's corner sometimes a pixel apart
	@test ([p.text for p in recognise(model, image, lines)], maximum(abs.(width.(lines) .- reference["widths"])) <= 1) ==
		(reference["texts"], true)
	path = model_path(:ppocrv6_cyrillic)
	spec = model_specification(path)
	checks = check_model(model; source = path)
	@test (spec.task, spec.architecture, length(spec.alphabet), length(weight_tensors(model)), sum(t -> t.count, weight_tensors(model)),
		checks.architecture_matches, checks.alphabet_matches) == ("recognition", "PP-OCRv6_medium_rec", 851, 269, 15_729_524, true, true)
end
