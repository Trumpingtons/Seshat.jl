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

# Segmentation models in Kraken's format saved as ONNX: the network of segmentation.safetensors and BLLA, each saved and
# read back, its tensors, biases, class mapping, VGSL specification and metadata the same; the nodes of each graph;
# the heatmaps of the first, read back, on the drawn page and segment_page.png, and the lines BLLA, read back, finds on
# segment_page.png, against ONNX Runtime 1.32's of its file (kraken_segmentation_onnxruntime.toml). BLLA's heatmaps
# change with the order of its sums at a few of the network's pixels, as they change with the number of PyTorch's
# threads, so that its baselines are compared to a pixel.

@testset "segmentation models in Kraken's format saved as ONNX and read back, against ONNX Runtime" begin
	reference = Seshat.TOML.parsefile(joinpath(DATA, "kraken_segmentation_onnxruntime.toml"))
	function tensors(m)
		blocks = Seshat.vgsl_blocks(m.vgsl, "m")
		biases = isempty(m.biases) ? Seshat.coreml_biases(blocks, m.layers) : m.biases
		Dict(k => (t.shape, t.values) for (k, t) in Seshat.layer_tensors(blocks, m.layers, biases, "p"))
	end
	kept(m) = Dict(k => v for (k, v) in m.metadata if !(k in ("class_mapping", "topline", "bounding_regions", "vgsl")))
	summary(m) = (tensors(m), m.class_mapping, m.topline, m.bounding_regions, m.height, m.channels, m.vgsl, kept(m), map(typeof, m.layers),
		[l.channels_last for l in m.layers if l isa Seshat.GroupNorm])
	pages = Dict("drawn" => joinpath(DATA, FIXTURES["page"]), "segment_page" => joinpath(DATA, "segment_page.png"))
	mktempdir() do dir
		for (key, model) in (("segmentation", load_segmenter(joinpath(DATA, "segmentation.safetensors"))), ("blla", load_segmenter(:default_segmentation)))
			case = reference[key]
			file = save_model(joinpath(dir, "$(key).onnx"), model)
			saved = load_segmenter(file)
			@test summary(saved) == summary(model)
			@test_throws ErrorException load_model(file)
			_, nodes, counts = Seshat.onnx_operators(file)
			@test (nodes, counts) == (case["nodes"], case["operators"])
			if key == "segmentation"
				for (page, values) in ((p, case[p]) for p in ("drawn", "segment_page"))
					prepared = Seshat.segmentation_input(saved, read_image(pages[page]))
					maps = Seshat.heatmaps(Seshat.network_output(saved, prepared), size(prepared.scaled)...)
					w, h, classes = size(maps)
					@test [classes, h, w] == values["size"]
					@test isapprox(vec(maximum(maps; dims = (1, 2))), Float64.(values["maximum"]); atol = 1e-4)
					@test isapprox(vec(sum(Float64.(maps); dims = (1, 2))), Float64.(values["sum"]); rtol = 1e-4)
				end
			else
				lines = segment(saved, read_image(pages["segment_page"])).lines
				expected = [[Tuple(p) for p in line] for line in case["baselines"]]
				@test [length(l.baseline) for l in lines] == length.(expected)
				@test all(maximum(maximum(abs.(p .- q)) for (p, q) in zip(l.baseline, e)) <= 1 for (l, e) in zip(lines, expected))
			end
		end
	end
end
