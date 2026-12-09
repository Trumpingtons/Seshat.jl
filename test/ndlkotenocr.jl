# NDLkotenOCR-Lite through Seshat, its RTMDet and its PARSeq networks downloaded the first time (40 MB and 42 MB, and
# its characters): against ONNX Runtime 1.32 and NDLkotenOCR-Lite's own code (ndlkotenocr_onnxruntime.toml) on
# ndlkotenocr_page.jpg, a page of the Taketori monogatari in the National Diet Library's Digital Collections, one of the
# examples of NDLkotenOCR-Lite (resource/1287221_0002.jpg, CC BY 4.0).

@testset "NDLkotenOCR-Lite: RTMDet's lines, their reading order and PARSeq's text" begin
	layout = load_segmenter(:ndlkotenocr_lite_layout)
	n = layout.network
	@test (n.side, n.strides, n.classes, n.pre_top, n.iou, n.score, n.keep, layout.threshold) ==
		(1024, [8, 16, 32], 1, 3000, 0.65f0, 0.001f0, 200, 0.3f0)
	reference = Seshat.TOML.parsefile(joinpath(DATA, "ndlkotenocr_onnxruntime.toml"))
	image = read_image(joinpath(DATA, "ndlkotenocr_page.jpg"))
	boxes, scores, labels = Seshat.network_output(layout, Seshat.segmentation_input(layout, image))
	# Every box the graph keeps, found within 0.05 pixels with its score within 0.0001: two boxes whose scores differ by
	# less than ONNX Runtime and Seshat do may come in the other order
	found = map(zip(reference["boxes"], reference["scores"])) do (box, score)
		j = argmin(j -> maximum(abs.(boxes[:, j] .- box)), axes(boxes, 2))
		maximum(abs.(boxes[:, j] .- box)) <= 0.05 && abs(scores[j] - score) <= 1.0e-4
	end
	@test (length(scores), all(found), all(==(0), labels)) == (200, true, true)
	# The lines of NDLkotenOCR-Lite's ocr.py, in its reading order, cut to the page, and the text read on each
	page = segment(layout, image; text_direction = "vertical-rl")
	width, height = size(image, 2), size(image, 3)
	@test [(l.boundary[1]..., l.boundary[3]...) for l in page.lines] ==
		[(clamp(b[1], 0, width), clamp(b[2], 0, height), clamp(b[3], 0, width), clamp(b[4], 0, height)) for b in reference["lines"]]
	model = load_model(:ndlkotenocr_lite)
	@test [p.text for p in recognise(model, image, page.lines)] == reference["texts"]
end

@testset "NDLkotenOCR-Lite: RTMDet described as the Transcription panel describes a segmentation model" begin
	path = model_path(:ndlkotenocr_lite_layout)
	layout = load_segmenter(path)
	spec = model_specification(path)
	tensors = weight_tensors(layout)
	checks = check_model(layout; source = path)
	_, graph = Seshat.model_graph(path)
	record = model_record(layout; source = path)
	# Its 92 convolutions, a weight and a bias each, against the shapes MMDetection's RTMDet-s implies (a stem of 16 and 32
	# channels, stages of 64 to 512, a neck of 128); every operator of its graph one Seshat computes; one kind of object
	@test (spec.task, spec.architecture, spec.side, spec.strides, spec.class_mapping, length(tensors), sum(t -> t.count, tensors),
		checks.architecture_matches, checks.classes_match, graph.unknown, length(graph.networks), record["label"], record["kinds"]) ==
		("segmentation", "RTMDet", 1024, [8, 16, 32], Dict("boxes" => Dict("line_main" => 0)), 184, 10_023_551, true, true, String[], 1,
			"ndlkotenocr-lite-layout", "line_main")
end
