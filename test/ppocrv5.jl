# PaddlePaddle's mobile recognition models of PP-OCRv5 of Devanagari, Thai, Telugu and Tamil through Seshat, downloaded
# the first time (23 MB each): against PaddleOCR 3.8.0, with the same models in PaddlePaddle's own format
# (ppocrv5_reference.toml), on the lines PP-OCRv6_medium_det finds in ppocrv5_devanagari.png, the first lines of page 4
# of Gaurishankar Hirachand Ojha's Bhāratīya Prācīna Lipimālā; in ppocrv5_thai.jpg, the first lines of page 25 of
# volume 72 of Prachum Phongsawadan (1939); in ppocrv5_telugu.jpg, the first lines of page 2 of Guntupalli
# Gopalakrishna's Chamatkara Nidanamu (1910); and in ppocrv5_tamil.jpg, lines of chapter 4 of a Tamil Gospel of Matthew
# (Mattēyu elutina Cuvicēṣam); all in the public domain, from their scans in Wikimedia Commons.

@testset "PP-OCRv5: PaddleOCR's text in Devanagari, Thai, Telugu and Tamil" begin
	detector = load_segmenter(:pp_ocrv6_medium_det)
	reference = Seshat.TOML.parsefile(joinpath(DATA, "ppocrv5_reference.toml"))
	function texts(name, file)
		image = read_image(joinpath(DATA, file))
		[p.text for p in recognise(load_model(name), image, segment(detector, image).lines)]
	end
	@test (texts(:ppocrv5_devanagari, "ppocrv5_devanagari.png"), texts(:ppocrv5_thai, "ppocrv5_thai.jpg"),
		texts(:ppocrv5_telugu, "ppocrv5_telugu.jpg"), texts(:ppocrv5_tamil, "ppocrv5_tamil.jpg")) ==
		(reference["devanagari"], reference["th"], reference["te"], reference["ta"])
end

@testset "PP-OCRv5: described as the Transcription panel describes a model" begin
	# the tensors and weights of each file, from its header, the counts of batches of its normalisations left out
	for (name, architecture, tensors, weights, characters) in (
			(:ppocrv5_devanagari, "devanagari_PP-OCRv5_mobile_rec", 884, 5_596_974, 569),
			(:ppocrv5_thai, "th_PP-OCRv5_mobile_rec", 884, 5_591_650, 525),
			(:ppocrv5_telugu, "te_PP-OCRv5_mobile_rec", 884, 5_593_586, 541),
			(:ppocrv5_tamil, "ta_PP-OCRv5_mobile_rec", 884, 5_590_319, 514))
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
