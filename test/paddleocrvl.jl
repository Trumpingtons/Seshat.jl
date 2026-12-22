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

# PaddleX 3.8's PaddleOCR-VL pipeline on the regions Seshat found and the answers its PaddleOCR-VL-1.8 wrote
# (paddleocrvl_paddlex.json): on doclayout_page.jpg, formula_bent.jpg, paddleocr_page.jpg and a page of Seshat's
# documentation, the Markdown PaddleX's MarkdownConverter wrote from the answers as its pipeline cleans them up; and, on
# made-up regions of a made-up page, the regions PaddleX's merge_blocks joins and a checksum of each image it gives

@testset "PaddleOCR-VL: pages written in Markdown as PaddleX writes them" begin
	reference = Seshat.JSON.parsefile(joinpath(DATA, "paddleocrvl_paddlex.json"))
	block(i, b) = (region = LayoutRegion(b["label"], 0, 0.9f0, Tuple(Int.(b["box"])), nothing, i), group = b["group"],
		text = b["raw"] === nothing ? "" : Seshat.paddleocrvl_answer(b["raw"], b["label"]))
	written = Dict(name => paddleocrvl_markdown([block(i, b) for (i, b) in enumerate(p["blocks"])], p["width"]) for (name, p) in reference["pages"])
	@test written == Dict(name => p["markdown"] for (name, p) in reference["pages"])
end

@testset "PaddleOCR-VL: regions of text joined as PaddleX joins them" begin
	reference = Seshat.JSON.parsefile(joinpath(DATA, "paddleocrvl_paddlex.json"))["merges"]
	# a page of 1000 by 1000 pixels whose every pixel differs from its neighbours, so that the images joined are checked
	page = Array{UInt8, 3}(undef, 3, 1000, 1000)
	for x in 0:999, y in 0:999
		page[:, x + 1, y + 1] = UInt8.([(x + 11y) % 256, (3x + 5y) % 256, (7x + 13y) % 256])
	end
	function joined(regions)
		found = [LayoutRegion(String(r[1]), 0, 0.9f0, Tuple(Int.(r[2])), nothing, i) for (i, r) in enumerate(regions)]
		# as PaddleX gives them: the group the place of its first region from 0, an image's size as (height, width)
		[Dict("label" => b.region.label, "box" => collect(b.region.box), "group" => b.group === nothing ? nothing : b.group - 1,
			"size" => b.image === nothing ? nothing : [size(b.image, 3), size(b.image, 2)],
			"sha" => b.image === nothing ? nothing : bytes2hex(Seshat.SHA.sha256(vec(b.image)))) for b in Seshat.merge_blocks(region_crops(page, found))]
	end
	@test Dict(name => joined(case["regions"]) for (name, case) in reference) == Dict(name => case["paddlex"] for (name, case) in reference)
end

# PaddleOCR-VL-1.8, downloaded the first time it is used (1.9 GB), and PaddleOCR-VL-1.6-Bangla (1.9 GB):
# with SESHAT_TEST_PADDLEOCRVL=true
if get(ENV, "SESHAT_TEST_PADDLEOCRVL", "false") == "true"
	include("paddleocrvl_model.jl")
	include("paddleocrvl_bangla.jl")
end

@testset "PaddleOCR-VL: a document read region by region written as Markdown, plain text and tables" begin
	image = fill(0x80, 3, 40, 30)
	regions = [(region = LayoutRegion("doc_title", 0, 0.9f0, (0, 0, 40, 4), nothing, 1), group = nothing, text = "A Title"),
		(region = LayoutRegion("text", 0, 0.9f0, (0, 5, 9, 30), nothing, 2), group = nothing, text = "One line\nanother"),
		(region = LayoutRegion("image", 0, 0.9f0, (10, 5, 20, 15), nothing, 3), group = nothing, text = ""),
		(region = LayoutRegion("table", 0, 0.9f0, (20, 16, 40, 30), nothing, 4), group = nothing, text = "<table><tr><td>1</td></tr></table>")]
	page = (regions = regions, markdown = paddleocrvl_markdown(regions, 40))
	folder = mktempdir()
	written = redirect_stdout(devnull) do
		write_parsed_document(folder, "doc", ["p1.png"], [page], [image])
	end
	@test relpath.(written, folder) == [joinpath("p1", "p1.md"), joinpath("p1", "imgs", "img_in_image_box_10_5_20_15.jpg"),
		joinpath("p1", "p1.table1.html"), "doc.md", "doc.txt"]
	@test read(joinpath(folder, "doc.txt"), String) == "[p1.png]\nA Title\n\nOne line\nanother\n\n"
	@test read(joinpath(folder, "p1", "p1.md"), String) == page.markdown
	document = read(joinpath(folder, "doc.md"), String)
	@test occursin("src=\"p1/imgs/img_in_image_box_10_5_20_15.jpg\"", document) && !occursin("src=\"imgs/", document)
	@test size(Seshat.read_image(joinpath(folder, "p1", "imgs", "img_in_image_box_10_5_20_15.jpg"))) == (3, 10, 10)
	@test occursin("<body>\n<table><tr><td>1</td></tr></table>\n</body>", read(joinpath(folder, "p1", "p1.table1.html"), String))
end

# PaddleX 3.8's merge_tables_across_pages, assign_levels_to_parsing_res and MarkdownConverter, as its pipeline's
# restructure_pages calls them, on made-up documents (tables that run on to the next page and tables that do not,
# titles of each kind of numbering and of different heights), and sklearn 1.10's KMeans, through PaddleX's
# cluster_global_heights, on lists of heights (paddleocrvl_restructure.json), against which Seshat's clusters are counted

@testset "PaddleOCR-VL: pages put together as PaddleX puts them together" begin
	reference = Seshat.JSON.parsefile(joinpath(DATA, "paddleocrvl_restructure.json"))
	page(p) = (regions = [(region = LayoutRegion(b["label"], 0, 0.9f0, Tuple(Int.(b["box"])), nothing, i), group = nothing,
		text = b["text"]) for (i, b) in enumerate(p["blocks"])], markdown = "", width = p["width"])
	result(pages) = [Dict("texts" => [r.text for r in p.regions], "levels" => [r.level for r in p.regions],
		"joined" => [r.joined === nothing ? nothing : collect(r.joined) for r in p.regions], "markdown" => p.markdown) for p in pages]
	documents = reference["documents"]
	@test Dict(name => result(restructure_pages(page.(d["pages"]))) for (name, d) in documents) == Dict(name => d["paddlex"] for (name, d) in documents)
	# sklearn's KMeans starts from numpy's random draws, Seshat's from Julia's, so that some lists settle into other
	# clusters: each list of heights in min(4, its distinct heights) clusters, levels 1 to that from the tallest, each
	# height in one and none taller at a lower level; how many lists cluster as sklearn's printed
	levels = [Seshat.height_levels(Int.(c["heights"])) for c in reference["heights"]]
	ranked(l) = sort(unique(values(l))) == 1:min(4, length(l)) && issorted([l[h] for h in sort(collect(keys(l)); rev = true)])
	@test (all(ranked, levels), [sort(collect(keys(l))) for l in levels] == [sort(unique(Int.(c["heights"]))) for c in reference["heights"]]) ==
		(true, true)
	same = count(((l, c),) -> sort([[h, v] for (h, v) in l]) == c["levels"], zip(levels, reference["heights"]))
	println("Heights clustered as sklearn's KMeans clusters them: ", same, " of ", length(levels), " lists")
	# with neither, each page as it was read, written again
	pages = page.(documents["report"]["pages"])
	@test [(p.markdown, [(r.text, r.level, r.joined) for r in p.regions]) for p in restructure_pages(pages; merge_tables = false, relevel_titles = false)] ==
		[(paddleocrvl_markdown(p.regions, p.width), [(r.text, nothing, nothing) for r in p.regions]) for p in pages]
end
