# Tesseract through Seshat: the Latin model of tessdata_best (lat, 9.7 MB) and its vertical model of Japanese
# (jpn_vert), downloaded the first time, and Tesseract's layout analysis. tesseract_print.png: two lines of the title page of Newton's Principia set in
# Latin Modern by XeLaTeX and drawn in grey at 200 dots per inch by pdftocairo; each line given as the box of its ink.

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
	@test [p.text for p in recognise(model, image, lines)] ==
		["Philosophiae naturalis principia mathematica", "auctore Isaaco Newtono, equite aurato"]
	@test_throws ArgumentError load_tesseract("lat"; page_segmentation = 3)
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
