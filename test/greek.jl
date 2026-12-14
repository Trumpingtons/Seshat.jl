# Three models of Greek, each downloaded from where it was published the first time, on lines of pages in the public
# domain from Wikimedia Commons, cut in grey. CLLG Polytonic Greek Model (Zenodo 10.5281/zenodo.23999544), a network of
# PP-OCRv6 [Medium] of printed polytonic Greek, which load_model(:cllg_polytonic_greek) loads, on six lines of page 43 of
# Gottfried Kinkel's Epicorum Graecorum Fragmenta (Teubner, 1877; greek_print.png); and Annette von Stockhausen's model
# of Greek minuscule hands of the 9th to the 12th century (Zenodo 10.5281/zenodo.15838142), which
# load_model(:greek_minuscule) loads, on five lines of the beginning of the Crito in the Clarke Plato (Oxford, Bodleian
# Library, MS. E. D. Clarke 39, of 895; greek_minuscule.png): on the baselines and boundaries Seshat's default
# segmentation model found on the whole page, against Kraken 7.2's reading of them, its text and the confidence of each
# character (greek_print_kraken.json and greek_minuscule_kraken.json, by greek_reference.py of the Kraken reference).
# PaddlePaddle's el_PP-OCRv5_mobile_rec, which load_model(:ppocrv5_greek) loads, on the eight lines PP-OCRv6_medium_det
# finds in a cut of page 1370 of the Government Gazette of the Hellenic Republic, issue A 84 of 13 April 2020
# (greek_modern.png): against PaddleOCR 3.8.0's TextRecognition with the same model in PaddlePaddle's own format
# (huggingface.co/PaddlePaddle/el_PP-OCRv5_mobile_rec, at the commit b15bcf2), on the line images Seshat cuts, its text
# of each line (greek_modern_paddleocr.json, by ppocrv5_lines_reference.py of the Kraken reference).

@testset "CLLG Polytonic Greek Model and Greek minuscule 9th-12th century, as Kraken 7.2 reads them" begin
	for (name, file) in ((:cllg_polytonic_greek, "greek_print_kraken.json"), (:greek_minuscule, "greek_minuscule_kraken.json"))
		case = JSON.parsefile(joinpath(DATA, file))
		page = read_image(joinpath(DATA, case["image"]))
		lines = [TextLine("line_$(i)", points(l["baseline"]), points(l["boundary"]), "") for (i, l) in enumerate(case["lines"])]
		got = recognise(load_model(name), page, lines)
		@test [p.text for p in got] == [l["text"] for l in case["lines"]]
		@test all(isapprox([Float64(c.confidence) for c in p.characters], Float64.(l["confidences"]); atol = 1e-4)
			for (p, l) in zip(got, case["lines"]))
	end
end

@testset "PP-OCRv5 Greek: PaddleOCR's text on the Government Gazette" begin
	image = read_image(joinpath(DATA, "greek_modern.png"))
	lines = segment(load_segmenter(:pp_ocrv6_medium_det), image).lines
	reference = JSON.parsefile(joinpath(DATA, "greek_modern_paddleocr.json"))["readings"]
	@test [p.text for p in recognise(load_model(:ppocrv5_greek), image, lines)] == [r["text"] for r in reference]
end

@testset "Greek models: described as the Transcription panel describes a recognition model" begin
	described = map((:cllg_polytonic_greek, :greek_minuscule, :ppocrv5_greek)) do name
		path = model_path(name)
		model, specification = load_model(name), model_specification(path)
		checks = isempty(specification.vgsl) ? check_model(model; source = path) : check_model(model, specification.vgsl; source = path)
		record = model_record(model; source = path)
		(basename(path), specification.architecture, checks.architecture_matches, record["label"], record["languages"],
			sum(t -> t.count, weight_tensors(model)))
	end
	@test described == (("CLLG - 3.safetensors", "PP-OCRv6 [Medium]", true, "cllg-polytonic-greek", "Ancient Greek, Latin", 15_661_498),
		("greek_minuscule_s9-12_NFC.mlmodel", "VGSL", true, "greek-minuscule", "Ancient Greek", 5_038_670),
		("ppocrv5-greek", "el_PP-OCRv5_mobile_rec", true, "ppocrv5-greek", "Greek", 5_571_080))
end
