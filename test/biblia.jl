# BiblIA_01 (Zenodo 10.5281/zenodo.5468286, CC BY-SA 4.0), Daniel Stökl Ben Ezra's general model of medieval Hebrew
# manuscripts, which load_model(:biblia) downloads from its record, on a drawn line of Hebrew (biblia_line.png: Genesis
# 1:1, its consonants, in SF Hebrew, right to left) against Kraken 7.2's reading of it (biblia_kraken.json, by
# biblia_reference.py of the Kraken reference): the line cut from its baseline and boundary and prepared for the network,
# the likeliest label at each step and its probability, the text in the network's order, from left to right, and in the
# order of reading, as Kraken's rpred puts it back with its version of the Unicode Bidirectional Algorithm; and the model
# described as the Transcription panel describes a recognition model.

@testset "BiblIA_01 on a drawn line of Hebrew, as Kraken 7.2 reads it" begin
	model = load_model(:biblia)
	case = JSON.parsefile(joinpath(DATA, "biblia_kraken.json"))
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

@testset "BiblIA_01: described as the Transcription panel describes a recognition model" begin
	path = model_path(:biblia)
	record = model_record(load_model(:biblia); source = path)
	@test (basename(path), [record[k] for k in ("label", "languages", "training_data", "references")]) ==
		("BiblIA_01.mlmodel", ["biblia-01", "Hebrew, Aramaic", "BiblIA", "SBJLK...2021a"])
end

# BiblIAlong02 (the repository of Sofer Mahir at its commit 0a16ec6, CC BY-NC-SA 4.0), Daniel Stökl Ben Ezra's
# segmentation model of medieval Hebrew manuscripts, which load_segmenter(:biblialong02) downloads, on the drawn page of
# nlbin.jl against Kraken 7.2's lines of it (biblialong02_kraken.json, by nlbin_reference.py of the Kraken reference):
# the model takes binarised pages, which segment binarises with nlbin, as Kraken's users binarise a page before Kraken
# segments it, and finds toplines, whose outlines lie below them; read right to left, with 8 of PyTorch's threads, as
# one of its group normalisations sums in an order that depends on them.

@testset "BiblIAlong02 on a drawn page, as Kraken 7.2 finds its toplines and outlines" begin
	model = load_segmenter(:biblialong02)
	case = JSON.parsefile(joinpath(DATA, "biblialong02_kraken.json"))
	found = segment(model, read_image(joinpath(DATA, case["page"])); text_direction = "horizontal-rl", torch_threads = 8)
	@test (model.topline, Seshat.binarised(model)) == (true, true)
	@test [(l.baseline, l.boundary) for l in found.lines] == [(points(l["baseline"]), points(l["boundary"])) for l in case["lines"]]
	@test [(r.kind, r.boundary) for r in found.regions] == [(kind, points(b)) for (kind, boundaries) in case["regions"] for b in boundaries]
end
