# Tesseract through Seshat: the Latin model of tessdata_best (lat, 9.7 MB), downloaded the first time, and Tesseract's
# layout analysis, on tesseract_print.png, two lines of the title page of Newton's Principia set in Latin Modern by
# XeLaTeX and drawn in grey at 200 dots per inch by pdftocairo.

@testset "Tesseract: its Latin model and its layout analysis on two printed lines" begin
	model = load_tesseract("lat")
	specification = only(tesseract_specification(model))
	@test (specification.language, specification.version, specification.lstm, specification.lexicon, length(specification.characters)) ==
		("lat", "4.00.00alpha:lat:synth20170629", true, true, 98)
	@test load_model(tesseract_path("lat")) isa TesseractRecogniser
	image = read_image(joinpath(DATA, "tesseract_print.png"))
	segmentation = segment(TesseractSegmenter(), image)
	predictions = recognise(model, image, segmentation.lines)
	# All as printed but the capital I of Isaaco, which the model takes for a one in Latin Modern (for an l at 300 dots
	# per inch)
	@test [p.text for p in predictions] ==
		["Philosophiae naturalis principia mathematica", "auctore 1saaco Newtono, equite aurato"]
end
