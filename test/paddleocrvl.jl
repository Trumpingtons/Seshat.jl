# PaddleOCR-VL's parts that need not its model: the size it scales an image to, bfloat16 read as Float32, the prompt
# of each kind of region, and PaddleX's pipeline: tables from OTSL to HTML, answers that repeat themselves cut, LaTeX
# delimiters, a formula cut to its ink. Each value worked out by hand from transformers' smart_resize and PaddleX 3.8's
# code, or, for the size, the grids of patches transformers 5.8.1 gives (paddleocrvl_transformers.toml)

@testset "PaddleOCR-VL: the size an image is scaled to" begin
	# trocr_line.png (69 by 1305) and the crops of doclayout_page.jpg (99 by 1036) and formula_bent.jpg (109 by 523),
	# whose grids of 14-pixel patches transformers gives as 6 by 106, 8 by 74 and 12 by 54; a page of 2000 by 1500, too
	# large, scaled down to 41 by 30 blocks of 28; a line 10 pixels high, made 28 high and 1400 long, then scaled up
	@test (Seshat.paddleocrvl_size(69, 1305), Seshat.paddleocrvl_size(99, 1036), Seshat.paddleocrvl_size(109, 523),
		Seshat.paddleocrvl_size(2000, 1500), Seshat.paddleocrvl_size(10, 500)) ==
		((84, 1484), (112, 1036), (168, 756), (1148, 840), (56, 2380))
	# an aspect of 214
	@test_throws ArgumentError Seshat.paddleocrvl_size(28, 6000)
end

@testset "PaddleOCR-VL: bfloat16 read as Float32" begin
	# 0x3F80, 0xC000, 0x4049 and 0x0000, little-endian: 1, -2, 3.140625 (1.5703125 times 2) and 0
	@test Seshat.tensor_values(UInt8[0x80, 0x3F, 0x00, 0xC0, 0x49, 0x40, 0x00, 0x00], "BF16") == Float32[1, -2, 3.140625, 0]
end

@testset "PaddleOCR-VL: the prompt of each kind of region" begin
	@test Seshat.paddleocrvl_task.(["text", "paragraph_title", "table", "display_formula", "inline_formula", "formula_number",
		"image", "chart", "seal"]) == ["OCR:", "OCR:", "Table Recognition:", "Formula Recognition:", "Formula Recognition:", "OCR:",
		nothing, nothing, nothing]
end

@testset "PaddleOCR-VL: tables from OTSL to HTML" begin
	tables = ["<fcel>Name<fcel>Year<nl><fcel>Kraken<fcel>2015<nl>",
		# a cell going on to the right, and one going on below
		"<fcel>Engines<lcel><nl><fcel>Kraken<fcel>Tesseract<nl>",
		"<fcel>Year<fcel>1687<nl><ucel><fcel>1713<nl>",
		# a short row made as wide as the other, an empty cell, a text escaped, and no cell
		"<fcel>a<fcel>b<nl><fcel>c<nl>",
		"<fcel>R&D<ecel><nl>",
		""]
	@test Seshat.otsl_to_html.(tables) == [
		"<table><tr><td>Name</td><td>Year</td></tr><tr><td>Kraken</td><td>2015</td></tr></table>",
		"<table><tr><td colspan=\"2\">Engines</td></tr><tr><td>Kraken</td><td>Tesseract</td></tr></table>",
		"<table><tr><td rowspan=\"2\">Year</td><td>1687</td></tr><tr><td>1713</td></tr></table>",
		"<table><tr><td>a</td><td>b</td></tr><tr><td>c</td><td></td></tr></table>",
		"<table><tr><td>R&amp;D</td><td></td></tr></table>",
		""]
end

@testset "PaddleOCR-VL: answers that repeat themselves cut" begin
	cut(s) = Seshat.truncate_repetitive_content(s; min_count = 10)
	same = join(fill("same line", 12), "\n") * "\nanother"
	# a line ending in a phrase of 20 characters five times over, more than half of it; a line of one text 30 times;
	# lines of which one is 12 of 13; lines of no repeat; an answer shorter than `min_count`, left as it is
	@test (cut("Intro text " * "abcdefghij"^10), cut("ab"^30), cut(same), cut("one\ntwo\nthree"),
		Seshat.truncate_repetitive_content("ab"^30)) == ("Intro text ", "ab", "same line", "one\ntwo\nthree", "ab"^30)
end

@testset "PaddleOCR-VL: LaTeX delimiters and tables of the answers" begin
	@test (Seshat.paddleocrvl_answer("area \\(x^2\\)", "text"), Seshat.paddleocrvl_answer("\\[a+b\\]", "display_formula"),
		Seshat.paddleocrvl_answer("\\((1)\\)", "formula_number"), Seshat.paddleocrvl_answer("no formula, \$5", "text"),
		Seshat.paddleocrvl_answer("<fcel>a<nl>", "table")) ==
		("area  \$ x^2 \$", " \$\$ a+b \$\$ ", "  (1) ", "no formula, \$5", "<table><tr><td>a</td></tr></table>")
end

@testset "PaddleOCR-VL: a formula cut to its ink" begin
	# white, with a black block over columns 3 to 5 and rows 2 to 4; one of one grey is left as it is
	image = fill(0xff, 3, 10, 8)
	image[:, 3:5, 2:4] .= 0x00
	grey = fill(0x80, 3, 10, 8)
	@test (Seshat.crop_margin(image), Seshat.crop_margin(grey)) == (image[:, 3:5, 2:4], grey)
end

# PaddleOCR-VL-1.8, downloaded the first time it is used (1.9 GB): with SESHAT_TEST_PADDLEOCRVL=true
get(ENV, "SESHAT_TEST_PADDLEOCRVL", "false") == "true" && include("paddleocrvl_model.jl")
