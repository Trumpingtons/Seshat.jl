# PP-OCRv6 recognition models saved as ONNX: PP-OCRv6 [Medium], as Kraken saved it, and PP-OCRv6_medium_rec, as
# PaddlePaddle published it, each saved and read back, its tensors, labels, height, metadata, way of reading and the names
# of its tensors the same, reading as it did; the nodes of each graph; and the reading of each, read back, of the two lines
# of the drawn page and the first 300 columns of the first, against ONNX Runtime 1.32's of its file, the three lines read
# together, each padded to the widest (ppocr_onnxruntime.toml).

@testset "PP-OCRv6 recognition models saved as ONNX and read back, against ONNX Runtime" begin
	reference = Seshat.TOML.parsefile(joinpath(DATA, "ppocr_onnxruntime.toml"))
	page = read_image(joinpath(DATA, FIXTURES["page"]))
	tensors(m) = Dict(p.name => Seshat.torch_values(p) for p in Seshat.ppocr_parameters(Seshat.PPOCRBody(m.variant, m.stem, m.blocks, m.neck)))
	summary(m) = (tensors(m), m.head_weight, m.head_bias, m.codec, m.variant, m.height, m.metadata, m.prefix, m.tensors, m.counts, m.reading)
	mktempdir() do dir
		for key in ("ppocr_medium", "pp_ocrv6_medium_rec")
			model, case = load_model(Symbol(key)), reference[key]
			file = save_model(joinpath(dir, "$(key).onnx"), model)
			saved = load_model(file)
			@test summary(saved) == summary(model)
			_, nodes, counts = Seshat.onnx_operators(file)
			@test (nodes, counts) == (case["nodes"], case["operators"])
			inputs = [Seshat.network_input(model, Seshat.line_image(model, cut_line(page, points(l["baseline"]), points(l["boundary"]))))
				for l in FIXTURES["lines"]]
			push!(inputs, inputs[1][1:case["widths"][3], :, :])
			read = [Seshat.network_output(saved, x) for x in inputs]
			@test read == [Seshat.network_output(model, x) for x in inputs]
			@test ([size(x, 1) for x in inputs], [size(p, 2) for p in read], [[argmax(view(p, :, t)) - 1 for t in axes(p, 2)] for p in read]) ==
				(case["widths"], case["steps"], case["labels"])
			@test all(isapprox(vec(maximum(p; dims = 1)), Float64.(m); atol = 1e-4) for (p, m) in zip(read, case["maximum"]))
		end
	end
end
