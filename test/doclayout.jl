# PaddlePaddle's PP-DocLayoutV4 through Seshat, installed with Seshat (138 MB): its regions, kinds, reading order
# and geometry against PaddleOCR 3.8.0 and PaddleX 3.8.0 (doclayout_reference.toml) on paddleocr_page.jpg and
# doclayout_page.jpg, page 3 of Seshat's vignette, with LayoutDetection's defaults, PaddleOCR-VL-1.8's settings and nine
# others; PaddleX's formula splitting and crops of the regions (formula_reference.toml) on formula_bent.jpg and
# formula_tilt.jpg, a page of formulas typeset for these tests, bent and tilted; numpy's argsort, by which PaddleX sorts
# its regions; PaddleX's plan to straighten a page; the lines of a page put in the order of its regions, or found
# region by region; and the Layout Phase of transcribe.

"""A segmenter for the tests: one line under the ink of the page it is given, from its first column of ink to its last."""
struct InkSegmenter <: Seshat.AbstractSegmenter end

function Seshat.segment(::InkSegmenter, image::Array{UInt8, 3}; path::AbstractString = "", kwargs...)
	ink = findall(<(0x80), image[1, :, :])
	lines = isempty(ink) ? TextLine[] :
		[TextLine("ink", [(minimum(first.(Tuple.(ink))) - 1, maximum(last.(Tuple.(ink))) - 1), (maximum(first.(Tuple.(ink))) - 1, maximum(last.(Tuple.(ink))) - 1)], nothing, "")]
	Seshat.Segmentation(path, size(image, 2), size(image, 3), lines, fill("ink", length(lines)), Seshat.Region[], [Int[] for _ in lines])
end

@testset "PP-DocLayoutV4: PaddleOCR's regions" begin
	model = load_segmenter(:pp_doclayoutv4)
	reference = Seshat.TOML.parsefile(joinpath(DATA, "doclayout_reference.toml"))
	vlmerge = Dict(k => k in (3, 5, 6, 15, 17) ? "large" : "union" for k in 0:24)
	settings = Dict("default" => (;), "vl" => PADDLEOCR_VL_LAYOUT,
		"low_nms" => (threshold = 0.05, layout_nms = true),
		"low_nms_large" => (threshold = 0.1, layout_nms = true, layout_merge_bboxes_mode = "large"),
		"small_unclip" => (threshold = 0.1, layout_merge_bboxes_mode = "small", layout_unclip_ratio = (1.2, 1.05)),
		"dicts" => (threshold = Dict(22 => 0.2, 17 => 0.4, 14 => 0.25, 21 => 0.1), layout_unclip_ratio = Dict(22 => (1.1, 1.3), 21 => (0.9, 1.0)),
			layout_merge_bboxes_mode = Dict(22 => "small", 21 => "large", 17 => "union")),
		"rect_low" => (threshold = 0.1, layout_nms = true, layout_merge_bboxes_mode = "large", layout_shape_mode = "rect"),
		"rect_nofilter" => (threshold = 0.3, layout_shape_mode = "rect", filter_overlap_boxes = false),
		"nofilter_noskip" => (threshold = 0.2, filter_overlap_boxes = false, skip_order_labels = String[]),
		"vl_low" => (threshold = 0.05, layout_nms = true, layout_unclip_ratio = (1.0, 1.0), layout_merge_bboxes_mode = vlmerge),
		"unclip_float" => (threshold = 0.15, layout_unclip_ratio = 1.3))
	for page in ("paddleocr_page", "doclayout_page")
		image = read_image(joinpath(DATA, "$(page).jpg"))
		found = Dict(name => analyse_layout(model, image; s...) for (name, s) in settings)
		described(regions) = (labels = [r.label for r in regions], boxes = [collect(r.box) for r in regions],
			orders = [something(r.order, 0) for r in regions])
		expected(name) = (labels = reference[page][name]["labels"], boxes = reference[page][name]["boxes"],
			orders = reference[page][name]["orders"])
		@test Dict(name => described(f.regions) for (name, f) in found) == Dict(name => expected(name) for name in keys(settings))
		@test all(isapprox.(collect(values(found["default"].geometry)), reference[page]["geometry"]; atol = 1e-4))
	end
	# segment gives the regions, in reading order, with their kinds and corners, and no lines
	s = segment(model, read_image(joinpath(DATA, "paddleocr_page.jpg")))
	@test (length(s.lines), [r.kind for r in s.regions], length.(getfield.(s.regions, :boundary))) == (0, ["text", "text", "text"], [4, 4, 4])
end

@testset "PP-DocLayoutV4: PaddleX's formula splitting and crops of the regions" begin
	model = load_segmenter(:pp_doclayoutv4)
	reference = Seshat.TOML.parsefile(joinpath(DATA, "formula_reference.toml"))
	settings = Dict("default" => (threshold = 0.5,), "vl" => (PADDLEOCR_VL_LAYOUT..., filter_overlap_boxes = false),
		"vl_filtered" => PADDLEOCR_VL_LAYOUT, "rect" => (threshold = 0.3, layout_shape_mode = "rect"),
		"low" => (threshold = 0.2, layout_nms = true),
		"large" => (threshold = 0.3, layout_nms = true, layout_merge_bboxes_mode = "large", filter_overlap_boxes = false))
	corners(r) = r.quad === nothing ? Float64[] : Float64[v for c in r.quad for v in c]
	# the reference made on the Mac, with Accelerate: the same there to a thousandth of a pixel; to a tenth elsewhere, where
	# the matrix library adds in another order
	exact = Sys.isapple()
	function corner_difference(found, reference)
		largest = maximum((maximum(abs.(corners(x) .- c); init = 0.0) for name in keys(settings) for (x, c) in zip(found[name], reference[name]["corners"])); init = 0.0)
		exact || println("PP-DocLayoutV4's corners on this computer: the largest difference is ", largest, " pixels")
		largest
	end
	# a crop's bytes as OpenCV holds them: rows, columns, and blue, green, red
	digest(crop) = bytes2hex(Seshat.SHA.sha256(reshape(crop[[3, 2, 1], :, :], :)))
	described(crops) = (shapes = [[size(c.image, 3), size(c.image, 2)] for c in crops], digests = [digest(c.image) for c in crops])
	for page in ("formula_bent", "formula_tilt")
		image = read_image(joinpath(DATA, "$(page).jpg"))
		output = Seshat.network_output(model, Seshat.segmentation_input(model, image))
		found = Dict(name => Seshat.doclayout_regions(output.logits, output.boxes, output.successor, output.relative, model.labels,
			size(image, 2), size(image, 3); merge(model.settings, s)..., layout_split_formula = true, image) for (name, s) in settings)
		r = reference[page]
		@test Dict(name => ([x.label for x in f], [collect(x.box) for x in f], [something(x.order, 0) for x in f])
			for (name, f) in found) == Dict(name => (r[name]["labels"], r[name]["boxes"], r[name]["orders"]) for name in keys(settings))
		# the corners, from Seshat's network rather than Transformers'
		@test corner_difference(found, r) <= (exact ? 1e-3 : 0.1)
		# crops by boxes and quarter turns, of the regions Seshat finds, to the byte; straightened crops, which follow the
		# corners to the pixel, of PaddleX's regions
		c = r["crops"]
		regions = Seshat.doclayout_regions(output.logits, output.boxes, output.successor, output.relative, model.labels,
			size(image, 2), size(image, 3); merge(model.settings, PADDLEOCR_VL_LAYOUT)...)
		paddlex = [Seshat.LayoutRegion(l, 0, 0.0f0, Tuple(b), isempty(q) ? nothing : Tuple((Float32(q[2k - 1]), Float32(q[2k])) for k in 1:4), nothing)
			for (l, b, q) in zip(c["labels"], c["boxes"], c["corners"])]
		planned = (homography = permutedims(reduce(hcat, [Float64.(row) for row in c["homography"]])), quarter_turns = 0)
		ways = Dict("auto" => (regions, nothing, "auto"), "rect" => (regions, nothing, "rect"),
			"turn1" => (regions, (homography = nothing, quarter_turns = 1), "auto"),
			"turn3" => (regions, (homography = nothing, quarter_turns = 3), "auto"),
			"planned" => (paddlex, planned, "auto"), "planned_rect" => (regions, planned, "rect"))
		crops = Dict(way => region_crops(image, g; correction, layout_shape_mode) for (way, (g, correction, layout_shape_mode)) in ways)
		@test Dict(way => described(k) for (way, k) in crops) == Dict(way => (shapes = c[way]["shapes"], digests = c[way]["digests"]) for way in keys(ways))
		@test all(all(isempty(m) ? k.matrix === nothing : isapprox(reshape(permutedims(k.matrix), :), m; rtol = 1e-9)
			for (k, m) in zip(crops[way], c[way]["matrices"])) for way in keys(ways))
	end
	# splitting asks for the page
	@test_throws ArgumentError Seshat.doclayout_regions(zeros(Float32, 25, 1), zeros(Float32, 4, 1), zeros(Float32, 1, 1),
		zeros(Float32, 1, 1), load_segmenter(:pp_doclayoutv4).labels, 100, 100; layout_split_formula = true)
end

@testset "PP-DocLayoutV4: the lines of a page in the order of its regions, or found region by region" begin
	square(x1, y1, x2, y2) = ((Float32(x1), Float32(y1)), (Float32(x2), Float32(y1)), (Float32(x2), Float32(y2)), (Float32(x1), Float32(y2)))
	regions = [Seshat.LayoutRegion("text", 22, 0.9f0, (0, 0, 100, 50), nothing, 1),
		Seshat.LayoutRegion("text", 22, 0.9f0, (0, 60, 100, 110), square(0, 60, 100, 110), 2),
		Seshat.LayoutRegion("header", 12, 0.9f0, (0, 120, 100, 140), nothing, nothing)]
	# a line in the second region, one in the first, one in none, one more in the first than in the second, one in the third
	baselines = [[(10, 80), (90, 80)], [(10, 20), (90, 20)], [(10, 200), (90, 200)], [(10, 30), (10, 70)], [(10, 130), (90, 130)]]
	lines = [TextLine("l$(k)", b, nothing, "") for (k, b) in enumerate(baselines)]
	s = Seshat.Segmentation("page.png", 100, 220, lines, ["k1", "k2", "k3", "k4", "k5"], Seshat.Region[], [Int[] for _ in lines])
	b = order_lines(s, regions)
	@test ([l.baseline for l in b.lines], [l.id for l in b.lines], b.kinds, b.line_regions, [r.kind for r in b.regions], b.regions[2].boundary) ==
		(baselines[[2, 4, 1, 5, 3]], ["line_1", "line_2", "line_3", "line_4", "line_5"], ["k2", "k4", "k1", "k5", "k3"],
			[[1], [1], [2], [3], Int[]], ["text", "text", "header"], [(0, 60), (100, 60), (100, 110), (0, 110)])
	# ink in each region and outside them all: each region is seen alone, the page whitened around it, at the page's size
	image = fill(0xff, 3, 100, 220)
	image[:, 11:40, 11:30] .= 0x00
	image[:, 11:60, 71:90] .= 0x00
	image[:, 11:40, 125:135] .= 0x00
	image[:, 11:90, 171:180] .= 0x00
	c = segment_regions(InkSegmenter(), image, regions; kinds = ["text"])
	@test ([l.baseline for l in c.lines], c.line_regions, [l.id for l in c.lines]) ==
		([[(10, 29), (39, 29)], [(10, 89), (59, 89)]], [[1], [2]], ["line_1", "line_2"])
	@test [l.baseline for l in segment_regions(InkSegmenter(), image, regions).lines] == [[(10, 29), (39, 29)], [(10, 89), (59, 89)], [(10, 134), (39, 134)]]
	# the same page as a file: its one line of ink, in no region, or its lines found region by region; its regions alone
	# written for drawing, beside it in .regions, naming it from there
	mktempdir() do folder
		file = joinpath(folder, "page.png")
		Seshat.FileIO.save(file, Seshat.ColorTypes.Gray.(permutedims(image[1, :, :]) ./ 255))
		ordered = only(segment_pages(InkSegmenter(), [file]; regions = [regions]))
		by_region = only(segment_pages(InkSegmenter(), [file]; regions = [regions], by_region = true))
		written = only(write_regions([file], [regions]))
		text = read(written, String)
		@test (ordered.line_regions, length(ordered.regions), by_region.line_regions, written, count("<TextBlock ", text),
			occursin("<fileName>../page.png</fileName>", text), occursin("LABEL=\"header\"", text), occursin("<TextLine", text)) ==
			([Int[]], 3, [[1], [2], [3]], joinpath(folder, ".regions", "page.alto.xml"), 3, true, true, false)
		# read back, as analyse_pages reuses them: kinds, outlines in whole pixels and order kept, a score of 1, the header
		# outside the order; none for another image, nor for a page without them
		saved = saved_regions(file; labels = ["header", "text"])
		@test ([(r.label, r.class, r.score, r.box, r.quad, r.order) for r in saved], saved_regions(file, joinpath(folder, "other.png")),
			saved_regions(joinpath(folder, "none.png"))) ==
			([("text", 1, 1.0f0, (0, 0, 100, 50), square(0, 0, 100, 50), 1), ("text", 1, 1.0f0, (0, 60, 100, 110), square(0, 60, 100, 110), 2),
				("header", 0, 1.0f0, (0, 120, 100, 140), square(0, 120, 100, 140), nothing)], nothing, nothing)
		model = load_segmenter(:pp_doclayoutv4)
		@test only(analyse_pages(model, [file]; reuse = true)) ==
			saved_regions(file; labels = model.labels, skip_order_labels = model.settings.skip_order_labels)
	end
end

@testset "PP-DocLayoutV4: the Layout Phase of transcribe" begin
	mktempdir() do folder
		file = joinpath(folder, "page.jpg")
		cp(joinpath(DATA, "doclayout_page.jpg"), file)
		@test_throws ArgumentError transcribe(folder; by_region = true)
		@test_throws ArgumentError segment(document(folder); by_region = true)
		found = analyse_layout(load_segmenter(:pp_doclayoutv4), read_image(file)).regions
		result = transcribe(folder; layout = :pp_doclayoutv4)
		page = only(result.lines.segmentations)
		text = read(only(result.lines.files), String)
		# the regions of the Layout Phase are those of the model, written in .regions, and the lines put in their order
		@test (only(result.regions.regions) == found, only(result.regions.files), [r.kind for r in page.regions] == [r.label for r in found],
			count("<TextBlock ", text) == length(found), length(only(result.texts.predictions)) == length(page.lines), result.rates) ==
			(true, joinpath(folder, ".regions", "page.alto.xml"), true, true, true, nothing)
		# each line of a region comes before the lines of the regions after it
		owners = [isempty(r) ? typemax(Int) : only(r) for r in page.line_regions]
		@test issorted(owners) && count(<(typemax(Int)), owners) > 0
	end
end

@testset "PP-DocLayoutV4: numpy's argsort and PaddleX's page correction" begin
	reference = Seshat.TOML.parsefile(joinpath(DATA, "doclayout_reference.toml"))
	@test [Seshat.numpy_argsort(Float32.(v)) for v in reference["argsort"]["values"]] == reference["argsort"]["permutations"]
	c = reference["correction"]
	plans = map(zip(c["geometries"], c["sizes"])) do (g, (w, h))
		page_correction((; zip((:roll, :confidence, :shear, :kx, :ky), Float64.(g))...), w, h)
	end
	@test [p === nothing ? -1 : p.quarter_turns for p in plans] == c["quarter_turns"]
	@test all(zip(plans, c["homographies"])) do (p, m)
		isempty(m) ? (p === nothing || p.homography === nothing) :
			isapprox(p.homography, permutedims(reduce(hcat, [Float64.(r) for r in m])); rtol = 1e-12)
	end
end

@testset "PP-DocLayoutV4: described as the Transcription panel describes a model" begin
	path = model_path(:pp_doclayoutv4)
	model = load_segmenter(path)
	spec = model_specification(path)
	checks = check_model(model; source = path)
	record = model_record(model; source = path)
	# each tensor of the file, those that serve only in training among them, at the shape its configuration implies
	@test (spec.task, spec.architecture, length(spec.class_mapping["regions"]), length(weight_tensors(model)),
		sum(t -> t.count, weight_tensors(model)), checks.architecture_matches, checks.classes_match, record["label"],
		record["architecture"]) == ("segmentation", "PP-DocLayoutV4", 25, 889, 34_397_848, true, true, "pp-doclayoutv4", "PP-DocLayoutV4")
end
