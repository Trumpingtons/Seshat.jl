# Recognition models in Kraken's format saved as ONNX: CATMuS Medieval and the network of groupnorm.mlmodel, with a group
# normalisation after each convolution, each saved and read back, its tensors, biases, codec, VGSL specification and
# metadata the same; the nodes of each graph; and the reading of each, read back, of the two lines of the drawn page and
# the first columns of the first, against ONNX Runtime 1.32's of its file, the three lines read together, each padded to
# the widest (kraken_onnxruntime.toml).

@testset "recognition models in Kraken's format saved as ONNX and read back, against ONNX Runtime" begin
	reference = Seshat.TOML.parsefile(joinpath(DATA, "kraken_onnxruntime.toml"))
	page = read_image(joinpath(DATA, FIXTURES["page"]))
	tensors(m) = Dict(k => (t.shape, t.values) for (k, t) in Seshat.layer_tensors(Seshat.vgsl_blocks(m.vgsl, "m"), m.layers, m.biases, "p"))
	summary(m) = (tensors(m), m.biases, m.codec, m.height, m.channels, m.vgsl, m.metadata, map(typeof, m.layers))
	mktempdir() do dir
		for (key, model) in (("catmus_medieval", load_model(:catmus_medieval)), ("groupnorm", load_model(joinpath(DATA, "groupnorm.mlmodel"))))
			case = reference[key]
			file = save_model(joinpath(dir, "$(key).onnx"), model)
			saved = load_model(file)
			@test summary(saved) == summary(model)
			_, nodes, counts = Seshat.onnx_operators(file)
			@test (nodes, counts) == (case["nodes"], case["operators"])
			lines = first(drawn_lines(model, page))
			push!(lines, lines[1][:, 1:case["widths"][3]])
			read = [probabilities(saved, x) for x in lines]
			@test ([size(x, 2) for x in lines], [size(p, 2) for p in read], [[argmax(view(p, :, t)) - 1 for t in axes(p, 2)] for p in read]) ==
				(case["widths"], case["steps"], case["labels"])
			@test all(isapprox(vec(maximum(p; dims = 1)), Float64.(m); atol = 1e-4) for (p, m) in zip(read, case["maximum"]))
		end
	end
end
