# OpenITI Printed Arabic (Zenodo 10.5281/zenodo.7050296, CC0 1.0), Benjamin Kiessling's base model of printed Arabic,
# which load_model(:openiti_arabic) reads from its artifact, on a drawn line of Arabic (openiti_line.png: a proverb,
# drawn by macOS's CoreText in Geeza Pro, right to left) against Kraken 7.2's reading of it (openiti_arabic_kraken.json,
# by openiti_reference.py of the Kraken reference): the line cut from its baseline and boundary and prepared for the
# network, the likeliest label at each step and its probability, the text in the network's order, from left to right,
# and in the order of reading, as Kraken's rpred puts it back with its version of the Unicode Bidirectional Algorithm;
# and the model described as the Transcription panel describes a recognition model.

@testset "OpenITI Printed Arabic on a drawn line of Arabic, as Kraken 7.2 reads it" begin
	model = load_model(:openiti_arabic)
	case = JSON.parsefile(joinpath(DATA, "openiti_arabic_kraken.json"))
	page = read_image(joinpath(DATA, case["image"]))
	baseline, boundary = points(case["baseline"]), points(case["boundary"])
	x = prepare_line(cut_line(page, baseline, boundary), model.height)
	probs = probabilities(model, x)
	@test (size(x, 2), vec(map(i -> i[1] - 1, argmax(probs; dims = 1))), transcription(decode(model, probs))) ==
		(case["tensor_width"], Vector{Int}(case["labels"]), case["network_text"])
	@test isapprox(sum(Float64, x), case["tensor_sum"]; rtol = 1e-6)
	@test isapprox(vec(maximum(probs; dims = 1)), Float64.(case["peaks"]); atol = 1e-4)
	@test only(recognise(model, page, [TextLine("line_0", baseline, boundary, "")])).text == case["text"]
end

@testset "OpenITI Printed Arabic: described as the Transcription panel describes a recognition model" begin
	path = model_path(:openiti_arabic)
	record = model_record(load_model(:openiti_arabic); source = path)
	@test (basename(path), [record[k] for k in ("label", "languages", "training_data", "references")]) ==
		("arabic_best.mlmodel", ["openiti-printed-arabic", "Arabic", "OpenITI arabic_print_data", "Kie2022a"])
end
