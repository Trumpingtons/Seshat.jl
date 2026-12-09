# PaddlePaddle's PP-DocLayoutV4 through Seshat, downloaded the first time (138 MB): its regions, kinds, reading order
# and geometry against PaddleOCR 3.8.0 and PaddleX 3.8.0 (doclayout_reference.toml) on paddleocr_page.jpg and
# doclayout_page.jpg, page 3 of Seshat's vignette, with LayoutDetection's defaults, PaddleOCR-VL-1.8's settings and nine
# others; PaddleX's formula splitting and crops of the regions (formula_reference.toml) on formula_bent.jpg and
# formula_tilt.jpg, a page of formulas typeset for these tests, bent and tilted; numpy's argsort, by which PaddleX sorts
# its regions; and PaddleX's plan to straighten a page.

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
		# the corners, from Seshat's network rather than Transformers', to a thousandth of a pixel
		@test all(all(isapprox.(corners(x), c; atol = 1e-3)) for name in keys(settings) for (x, c) in zip(found[name], r[name]["corners"]))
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
