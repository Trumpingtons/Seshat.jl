# NDLOCR-Lite's three PARSeq networks through Seshat, downloaded the first time (117 MB, and its characters): against
# ONNX Runtime 1.32's outputs (parseq_onnxruntime.toml) on three lines of the National Diet Library's OCR dataset of
# books of the 1870s to the 1940s (public domain), each turned as NDLOCR-Lite turns a vertical line and scaled by
# OpenCV to the input of one network (parseq_30.png, parseq_50.png, parseq_100.png); and on tesseract_vertical.png,
# the vertical Japanese of tesseract.jl, its lines as Tesseract finds them.

@testset "PARSeq: NDLOCR-Lite's networks against ONNX Runtime, and vertical Japanese" begin
	model = load_model(:ndlocr_lite)
	@test (length(model.characters), [(n.height, n.width, n.length, n.cloze, n.refinements) for n in model.networks]) ==
		(7141, [(24, 256, 30, -Inf32, 10), (24, 384, 50, -Inf32, 1), (24, 768, 100, 1.0f0, 1)])
	# Each network on the line of its size: the token ONNX Runtime finds most probable at each place, up to the end of
	# the line, and its output within 0.01 (ONNX Runtime's own two levels of optimisation differ by 0.005 on the network
	# of 100 characters)
	reference = Seshat.TOML.parsefile(joinpath(DATA, "parseq_onnxruntime.toml"))["lines"]
	@test all(reference) do line
		network = only(n for n in model.networks if n.length == line["network"])
		logits = Seshat.parseq_logits(network, Seshat.parseq_input(network, read_image(joinpath(DATA, line["image"]))))
		places = eachindex(line["tokens"])
		[argmax(view(logits, :, i)) - 1 for i in places] == line["tokens"] &&
			maximum(abs(logits[t + 1, i] - line["logits"][i]) for (i, t) in zip(places, line["tokens"])) <= 0.01
	end
	# Vertical Japanese, each line cut along its baseline, from top to bottom, and so turned with its top on the left,
	# read whole by the network of 30 characters
	image = read_image(joinpath(DATA, "tesseract_vertical.png"))
	lines = [TextLine("l1", [(195, 68), (195, 573)], [(179, 68), (211, 68), (211, 573), (179, 573)], ""),
		TextLine("l2", [(147, 68), (147, 525)], [(132, 68), (162, 68), (162, 525), (132, 525)], "")]
	@test [p.text for p in recognise(model, image, lines)] == ["私は東京の大学で日本語を学んだ。", "毎朝新聞を読んでから出かける。"]
	@test_throws ArgumentError load_model(joinpath(DATA, "parseq_30.onnx"))
	# The operators of the three graphs, all of them computed by Seshat, and the nodes of each graph, as onnx.load counts them
	graph = Seshat.parseq_graph(model_path(:ndlocr_lite))
	@test (length(graph.operators), graph.unknown, [n.nodes for n in graph.networks], [n.opset for n in graph.networks]) ==
		(32, String[], [9397, 11986, 22936], [18, 17, 17])
end
