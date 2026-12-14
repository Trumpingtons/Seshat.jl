# Generic Old Cyrillic (Zenodo 10.5281/zenodo.7755483), Achim Rabus, Walker Riggs Thompson and Daniel Stökl Ben Ezra's
# model of Old Cyrillic uncial and semi-uncial hands, which load_model(:generic_old_cyrillic) downloads from its record,
# on three lines of the Codex Suprasliensis (oldcyr_page.png: a grey cut of a page the National Library of Poland
# scanned, in the public domain, from Wikimedia Commons; the codex is among the manuscripts the model was trained on),
# whose baselines and boundaries Seshat's default segmentation model found on the whole page, against Kraken 7.2's
# reading of them (oldcyr_kraken.json, by oldcyr_reference.py of the Kraken reference): each line cut from its baseline
# and boundary and prepared for the network, the likeliest label at each step and its probability, and the text.

@testset "Generic Old Cyrillic on three lines of the Codex Suprasliensis, as Kraken 7.2 reads them" begin
	model = load_model(:generic_old_cyrillic)
	case = JSON.parsefile(joinpath(DATA, "oldcyr_kraken.json"))
	page = read_image(joinpath(DATA, case["image"]))
	lines = [TextLine("line_$(i)", points(l["baseline"]), points(l["boundary"]), "") for (i, l) in enumerate(case["lines"])]
	got = map(lines) do line
		x = prepare_line(cut_line(page, line.baseline, line.boundary), model.height)
		probs = probabilities(model, x)
		(size(x, 2), vec(map(i -> i[1] - 1, argmax(probs; dims = 1))), transcription(decode(model, probs)), sum(Float64, x),
			vec(maximum(probs; dims = 1)))
	end
	@test [g[1:3] for g in got] == [(l["tensor_width"], Vector{Int}(l["labels"]), l["network_text"]) for l in case["lines"]]
	@test all(isapprox(g[4], l["tensor_sum"]; rtol = 1e-6) for (g, l) in zip(got, case["lines"]))
	@test all(isapprox(g[5], Float64.(l["peaks"]); atol = 1e-4) for (g, l) in zip(got, case["lines"]))
	@test [p.text for p in recognise(model, page, lines)] == [l["text"] for l in case["lines"]]
end

@testset "Generic Old Cyrillic: described as the Transcription panel describes a recognition model" begin
	path = model_path(:generic_old_cyrillic)
	record = model_record(load_model(:generic_old_cyrillic); source = path)
	@test (basename(path), [record[k] for k in ("label", "languages", "training_data")]) ==
		("Cyr02full_best.mlmodel", ["generic-old-cyrillic", "Old Church Slavonic, Russian Church Slavonic",
			"Great Reading Menology, Codex Suprasliensis, Catecheses of Cyril of Jerusalem"])
end

# crnn-ctc-church-slavonic (huggingface.co/achimrabus/crnn-ctc-church-slavonic, Apache 2.0), Achim Rabus's CRNN of Church
# Slavonic manuscripts, PyLaia's network in his own PyTorch, which load_model(:crnn_church_slavonic) downloads from its
# repository, on the same three lines against his network's reading of them (crnn_church_slavonic_reference.json, by
# crnn_reference.py of the Kraken reference, his network, preparation and decoding written out in PyTorch from
# polyscriptor's code, his checkpoint loaded strictly): each line cut to the box of its outline, scaled to 128 rows and
# taken to −1 to 1, the likeliest label at each step and its probability, and the text; and the model as Seshat writes
# it, its tab written as "<tab>", a PyLaia folder and an ONNX file, read back with its leaky ReLUs of slope 0.2 and its centred input.

@testset "crnn-ctc-church-slavonic on three lines of the Codex Suprasliensis, as Achim Rabus's network reads them" begin
	model = load_model(:crnn_church_slavonic)
	case = JSON.parsefile(joinpath(DATA, "crnn_church_slavonic_reference.json"))
	page = read_image(joinpath(DATA, case["image"]))
	lines = [TextLine("line_$(i)", points(l["baseline"]), points(l["boundary"]), "") for (i, l) in enumerate(case["lines"])]
	inputs = [Seshat.network_input(model, Seshat.line_image(model, Seshat.line_cut(model, page, line))) for line in lines]
	probs = [Seshat.network_output(model, x) for x in inputs]
	@test [(size(x, 2), vec(map(i -> i[1] - 1, argmax(p; dims = 1)))) for (x, p) in zip(inputs, probs)] ==
		[(l["tensor_width"], Vector{Int}(l["labels"])) for l in case["lines"]]
	@test all(isapprox(sum(Float64, x), l["tensor_sum"]; rtol = 1e-6) for (x, l) in zip(inputs, case["lines"]))
	@test all(isapprox(vec(maximum(p; dims = 1)), Float64.(l["peaks"]); atol = 1e-4) for (p, l) in zip(probs, case["lines"]))
	@test [p.text for p in recognise(model, page, lines)] == [l["text"] for l in case["lines"]]
	# described and checked as the Transcription panel describes and checks it
	path = model_path(:crnn_church_slavonic)
	@test (model_specification(path).architecture, model_specification(path).height, check_model(model; source = path).architecture_matches) ==
		("CRNN", 128, true)
	# its label 131 is a tab, which PyLaia's syms.txt cannot hold: written here as "<tab>"
	writable = Seshat.PyLaiaRecogniser(model.network, replace(model.codec, "\t" => "<tab>"), model.height, model.settings, model.name, model.kept)
	mktempdir() do folder
		saved = [load_model(save_model(joinpath(folder, "crnn"), writable)), load_model(save_model(joinpath(folder, "crnn.onnx"), writable))]
		@test [([l.activation for l in m.layers if l isa Seshat.Convolution], Seshat.centred_input(m),
			maximum(abs.(Seshat.network_output(m, first(inputs)) .- first(probs)))) for m in saved] ==
			fill((fill(:leaky_relu_02, 4), true, 0.0f0), 2)
	end
end
