# PaddlePaddle's mobile recognition models of PP-OCRv5 of Devanagari, Thai, Telugu and Tamil through Seshat, downloaded
# the first time (23 MB each): against PaddleOCR 3.8.0, with the same models in PaddlePaddle's own format
# (ppocrv5_reference.toml), on the lines PP-OCRv6_medium_det finds in ppocrv5_devanagari.png, the first lines of page 4
# of Gaurishankar Hirachand Ojha's Bhāratīya Prācīna Lipimālā; in ppocrv5_thai.jpg, the first lines of page 25 of
# volume 72 of Prachum Phongsawadan (1939); in ppocrv5_telugu.jpg, the first lines of page 2 of Guntupalli
# Gopalakrishna's Chamatkara Nidanamu (1910); and in ppocrv5_tamil.jpg, lines of chapter 4 of a Tamil Gospel of Matthew
# (Mattēyu elutina Cuvicēṣam); all in the public domain, from their scans in Wikimedia Commons. PaddlePaddle's server
# recognition model, PP-OCRv5_server_rec (85 MB), and KoHandOCR (82 MB), PP-OCRv5_server_rec fine-tuned for Korean
# handwriting and read from PaddlePaddle's own format, downloaded the first time: against PaddleOCR 3.8.0, with both in
# PaddlePaddle's own format (ppocrv5_server_reference.toml), on the lines PP-OCRv6_medium_det finds in
# paddleocr_page.jpg and in ppocrv5_korean.png, the left column of page 1 of the National Assembly of Korea's record of
# its 5th session of 8 June 1948, in its transcription into Hangul (국회회의록 제헌 1회 5차 국회본회의, 한글 텍스트화), by
# the National Assembly of the Republic of Korea, under the Korea Open Government Licence Type 1, from Wikimedia Commons.
# PaddlePaddle's mobile recognition model of PP-OCRv5 of Korean, korean_PP-OCRv5_mobile_rec (28 MB), and
# korean-handwriting-rec (15 MB), korean_PP-OCRv5_mobile_rec fine-tuned for Korean handwriting and read from an ONNX
# file, downloaded the first time: on the same lines of ppocrv5_korean.png, against PaddleOCR 3.8.0 with
# korean_PP-OCRv5_mobile_rec in PaddlePaddle's own format, and against PaddleOCR's preparation and decoding of a line
# with ONNX Runtime running korean-handwriting-rec (ppocrv5_korean_reference.toml).

@testset "PP-OCRv5: PaddleOCR's text in Devanagari, Thai, Telugu and Tamil" begin
	detector = load_segmenter(:pp_ocrv6_medium_det)
	reference = Seshat.TOML.parsefile(joinpath(DATA, "ppocrv5_reference.toml"))
	function texts(name, file)
		image = read_image(joinpath(DATA, file))
		[p.text for p in recognise(load_model(name), image, segment(detector, image).lines)]
	end
	# as many lines as PaddleOCR on each page, and their texts within a character error rate of 2% of its, as Seshat
	# finds the boxes of the lines in Float64 and OpenCV in single precision, a box's corner sometimes a pixel apart
	function near(got, want)
		errors = sum(Seshat.edit_distance(collect(a), collect(b)) for (a, b) in zip(got, want); init = 0)
		length(got) == length(want) && errors <= 0.02 * sum(length, want)
	end
	@test (near(texts(:ppocrv5_devanagari, "ppocrv5_devanagari.png"), reference["devanagari"]),
		near(texts(:ppocrv5_thai, "ppocrv5_thai.jpg"), reference["th"]), near(texts(:ppocrv5_telugu, "ppocrv5_telugu.jpg"), reference["te"]),
		near(texts(:ppocrv5_tamil, "ppocrv5_tamil.jpg"), reference["ta"])) == (true, true, true, true)
end

@testset "PP-OCRv5: PaddleOCR's text with PP-OCRv5_server_rec and KoHandOCR" begin
	detector = load_segmenter(:pp_ocrv6_medium_det)
	reference = Seshat.TOML.parsefile(joinpath(DATA, "ppocrv5_server_reference.toml"))
	function texts(name, file)
		image = read_image(joinpath(DATA, file))
		[p.text for p in recognise(load_model(name), image, segment(detector, image).lines)]
	end
	@test (texts(:pp_ocrv5_server_rec, "paddleocr_page.jpg"), texts(:kohandocr, "ppocrv5_korean.png")) ==
		(reference["server"], reference["kohandocr"])
end

@testset "PP-OCRv5: PaddleOCR's text with korean_PP-OCRv5_mobile_rec and korean-handwriting-rec" begin
	detector = load_segmenter(:pp_ocrv6_medium_det)
	reference = Seshat.TOML.parsefile(joinpath(DATA, "ppocrv5_korean_reference.toml"))
	image = read_image(joinpath(DATA, "ppocrv5_korean.png"))
	lines = segment(detector, image).lines
	texts(name) = [p.text for p in recognise(load_model(name), image, lines)]
	@test (texts(:ppocrv5_korean), texts(:korean_handwriting_rec)) == (reference["korean"], reference["korean_handwriting_rec"])
end

@testset "PP-OCRv5: described as the Transcription panel describes a model" begin
	# the tensors and weights of each file, from its header, the counts of batches of its normalisations left out; of
	# KoHandOCR's, as PaddlePaddle 3.3.1 reads its program; of korean-handwriting-rec's, as the Python package onnx reads
	# its initializers; the characters, the space with them
	for (name, architecture, tensors, weights, characters) in (
			(:ppocrv5_devanagari, "devanagari_PP-OCRv5_mobile_rec", 884, 5_596_974, 569),
			(:ppocrv5_thai, "th_PP-OCRv5_mobile_rec", 884, 5_591_650, 525),
			(:ppocrv5_telugu, "te_PP-OCRv5_mobile_rec", 884, 5_593_586, 541),
			(:ppocrv5_tamil, "ta_PP-OCRv5_mobile_rec", 884, 5_590_319, 514),
			(:pp_ocrv5_server_rec, "PP-OCRv5_server_rec", 458, 21_094_553, 18_384),
			(:ppocrv5_korean, "korean_PP-OCRv5_mobile_rec", 884, 6_973_591, 11_946),
			(:kohandocr, "PP-OCRv5_server_rec", 458, 20_315_555, 11_946),
			(:korean_handwriting_rec, "korean_PP-OCRv5_mobile_rec", 216, 3_677_457, 11_948))
		path = model_path(name)
		model = load_model(name)
		spec = model_specification(path)
		checks = check_model(model; source = path)
		record = model_record(model; source = path)
		@test (spec.task, spec.architecture, length(spec.alphabet), length(weight_tensors(model)), sum(t -> t.count, weight_tensors(model)),
			checks.architecture_matches, checks.alphabet_matches, record["architecture"]) ==
			("recognition", architecture, characters, tensors, weights, true, true, architecture)
	end
end
