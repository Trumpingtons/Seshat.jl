# The fine-tuning of PP-DocLayoutV4: the pages it is fine-tuned on, read from PAGE files written here on
# doclayout_page.jpg (each region's quadrilateral, kind and place in the reading order); the decoder in training, which
# gives the model's own outputs; the gradient of a batch; an epoch of fine-tuning with a kind the model does not have,
# the model saved and read back;
# the mean average precision and the distance of the reading order on cases worked out by hand; and, with SESHAT_TEST_BACKENDS=true, the gradients of the parts of the loss, written in Seshat, against Enzyme's and
# Mooncake's.

"""
A PAGE file of the image `image` (its file name) of `width` by `height` pixels with the regions `regions` (id, type, points) and the reading order
`order` (the XML of a `ReadingOrder`, or nothing).
"""
function layout_page_xml(image, width, height, regions, order)
	"""<?xml version="1.0" encoding="UTF-8"?>
	<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">
	<Metadata><Creator>Seshat</Creator><Created>2026-12-13T00:00:00</Created><LastChange>2026-12-13T00:00:00</LastChange></Metadata>
	<Page imageFilename="$(image)" imageWidth="$(width)" imageHeight="$(height)">
	$(order)
	$(join(["<TextRegion id=\"$(id)\" type=\"$(kind)\"><Coords points=\"$(points)\"/></TextRegion>" for (id, kind, points) in regions], "\n"))
	</Page></PcGts>"""
end

"""
What PP-DocLayoutV4 predicts for the corners `corners` (from the top left clockwise) on a page of `width` by `height`
pixels: the centre, then each corner's offset from it plus 0.5, as fractions of the page.
"""
function expected_quad(corners, width, height)
	cx, cy = sum(first, corners) / 4 / width, sum(last, corners) / 4 / height
	Float32[cx; cy; [v for (x, y) in corners for v in (x / width - cx + 0.5, y / height - cy + 0.5)]]
end

@testset "PP-DocLayoutV4's training pages, read from PAGE files" begin
	model = load_segmenter(:pp_doclayoutv4)
	mktempdir() do folder
		cp(joinpath(DATA, "doclayout_page.jpg"), joinpath(folder, "page.jpg"))
		image = read_image(joinpath(folder, "page.jpg"))
		width, height = size(image, 2), size(image, 3)
		regions = [
			# a rectangle, from its top left
			("r1", "paragraph", "100,200 500,200 500,300 100,300"),
			# a rectangle from its bottom right, the other way round
			("r2", "heading", "900,700 900,600 600,600 600,700"),
			# a rectangle drawn with six points, two on its edges
			("r3", "paragraph", "100,800 250,800 400,800 400,1000 250,1000 100,1000"),
			# a tilted quadrilateral, from its third corner
			("r4", "table", "1050,250 950,200 1000,100 1100,150"),
			# two points: no region
			("r5", "paragraph", "300,50 300,50 310,60")]
		# an ordered group whose first member is an unordered group; r3 outside the reading order
		order = """<ReadingOrder><OrderedGroup id="g0">
			<RegionRefIndexed index="2" regionRef="r1"/>
			<UnorderedGroupIndexed id="g1" index="0"><RegionRef regionRef="r4"/><RegionRef regionRef="r2"/></UnorderedGroupIndexed>
			<RegionRefIndexed index="1" regionRef="r5"/>
		</OrderedGroup></ReadingOrder>"""
		write(joinpath(folder, "ordered.xml"), layout_page_xml("page.jpg", width, height, regions, order))
		write(joinpath(folder, "plain.xml"), layout_page_xml("page.jpg", width, height, regions, ""))
		kinds = Dict("paragraph" => "text", "heading" => "paragraph_title")
		pages, labels = layout_pages(model, joinpath.(folder, ["ordered.xml", "plain.xml"]); kinds)
		class(label) = findfirst(==(label), model.labels) - 1
		corners = [[(100, 200), (500, 200), (500, 300), (100, 300)], [(600, 600), (900, 600), (900, 700), (600, 700)],
			[(100, 800), (400, 800), (400, 1000), (100, 1000)], [(1000, 100), (1100, 150), (1050, 250), (950, 200)]]
		@test (labels, [p.kinds for p in pages], [p.class for p in pages], [p.order for p in pages]) ==
			(model.labels, fill(["paragraph", "heading", "paragraph", "table"], 2),
			fill([class("text"), class("paragraph_title"), class("text"), class("table")], 2), [[2, 1, -1, 0], [0, 1, 2, 3]])
		@test all(isapprox(p.quad, reduce(hcat, [expected_quad(c, width, height) for c in corners]); atol = 1e-6) for p in pages)
		# a kind the model does not have: an error, unless it is mapped to one of the model's or added
		@test_throws ArgumentError layout_pages(model, [joinpath(folder, "plain.xml")])
		pages, labels = layout_pages(model, [joinpath(folder, "plain.xml")]; new_kinds = :add)
		@test (labels[length(model.labels) + 1:end], pages[1].class) ==
			(["paragraph", "heading"], [length(model.labels), length(model.labels) + 1, length(model.labels), class("table")])
	end
end

"""
The test page as PP-DocLayoutV4 reads it in training, its decoder and what it reads of the page, with a page made up
from the regions the model finds on it: each corner moved by its own amount, two kinds changed, read backwards.
"""
function layout_training_case(model)
	image = read_image(joinpath(DATA, "doclayout_page.jpg"))
	width, height = size(image, 2), size(image, 3)
	found = analyse_layout(model, image).regions
	quads = reduce(hcat, [Seshat.layout_target([(c[1] + 6 + 5k, c[2] + 4 - 3k) for (k, c) in enumerate(r.quad)], width, height)
		for r in found])
	class = [r.class for r in found]
	class[1], class[end] = 2, 0
	n = length(found)
	page = LayoutPage("doclayout_page.jpg", width, height, [r.label for r in found], class, quads, collect(n - 1:-1:0))
	image, Seshat.layout_decoder(model), Seshat.layout_memory(model, image), page
end

@testset "PP-DocLayoutV4's decoder in training, and the gradient of a batch" begin
	model = load_segmenter(:pp_doclayoutv4)
	image, decoder, memory, page = layout_training_case(model)
	# without dropout, the decoder in training gives the model's own outputs, from the same proposals
	outputs, saved = Seshat.layout_decoder_forward(decoder, model.network, memory)
	inference = Seshat.doclayout_outputs(model.network, Seshat.doclayout_input(image))
	@test saved.chosen == inference.proposals
	@test all(isapprox(getfield(outputs, f)[end], getfield(inference, f); rtol = 1e-6) for f in (:logits, :boxes, :successor, :relative))
	# the gradient of a batch of two pages: finite, and the same for the same dropout
	losses, gradient = Seshat.layout_gradient(decoder, model, [page, page], [memory, memory]; seed = UInt64(7))
	again, _ = Seshat.layout_gradient(decoder, model, [page, page], [memory, memory]; seed = UInt64(7))
	@test losses == again && isfinite(losses.total) &&
		losses.total ≈ losses.class + losses.coord + losses.geo + losses.relative + losses.successor
	@test all(isfinite, gradient.closure_weight) && all(all(isfinite, h.weight) for h in gradient.classes)
end

@testset "PP-DocLayoutV4 fine-tuned with LoRA: its decoder's linear layers changed by their adapters, the rest kept, and the adapter merged again gives them" begin
	model = load_segmenter(:pp_doclayoutv4)
	mktempdir() do folder
		files = map(["doclayout_page", "paddleocr_page", "doclayout_page"]) do name
			image = read_image(joinpath(DATA, name * ".jpg"))
			regions = [("r$(i)", r.label, join(["$(round(Int, x)),$(round(Int, y))" for (x, y) in r.quad], " "))
				for (i, r) in enumerate(analyse_layout(model, image).regions)]
			file = joinpath(folder, "$(name)_$(length(readdir(folder))).xml")
			write(file, layout_page_xml(joinpath(DATA, name * ".jpg"), size(image, 2), size(image, 3), regions, ""))
			file
		end
		tuned, report = fine_tune(model, files[1:2]; validation = files[3:3], lora = 8, epochs = 1, batch_size = 2, warmup = 0,
			cache = mkpath(joinpath(folder, "cache")), rng = Random.Xoshiro(1), verbose = false)
		base, dec = Seshat.layout_decoder(model), report.decoder
		names = Set(a.name for a in report.lora.adapters)
		# a layer adapted changes unless its gradient is 0, as the reading-order heads of the layers before the last
		changed = Set(n for ((n, w), (_, v)) in zip(Seshat.layout_linear_layers(base), Seshat.layout_linear_layers(dec)) if w != v)
		again = load_adapter(model, save_adapter(joinpath(folder, "adapter"), report.lora))
		@test (issubset(changed, names), length(changed) > 50, Seshat.layout_kind_heads(base) == Seshat.layout_kind_heads(dec),
			base.layers[1].attention.q.bias == dec.layers[1].attention.q.bias,
			again.network.layers[end].fc2.weight == tuned.network.layers[end].fc2.weight) == (true, true, true, true, true)
	end
end

@testset "PP-DocLayoutV4 fine-tuned one epoch, with a kind of its own, saved and read back" begin
	model = load_segmenter(:pp_doclayoutv4)
	mktempdir() do folder
		# the regions the model finds on each test page, the second given a kind the model does not have
		files = map(["doclayout_page", "paddleocr_page", "doclayout_page"]) do name
			image = read_image(joinpath(DATA, name * ".jpg"))
			found = analyse_layout(model, image).regions
			regions = [("r$(i)", i == 2 ? "catchword" : r.label, join(["$(round(Int, x)),$(round(Int, y))" for (x, y) in r.quad], " "))
				for (i, r) in enumerate(found)]
			file = joinpath(folder, "$(name)_$(length(readdir(folder))).xml")
			write(file, layout_page_xml(joinpath(DATA, name * ".jpg"), size(image, 2), size(image, 3), regions, ""))
			file
		end
		cache = mkpath(joinpath(folder, "cache"))
		progress = training_progress(joinpath(folder, "progress"))
		tuned, report = fine_tune(model, files[1:2]; validation = files[3:3], new_kinds = :add, epochs = 1, batch_size = 2,
			cache, rng = Random.Xoshiro(1), verbose = false, label = "test", languages = "English", on_epoch = progress)
		# the kind added has an output of each head of kinds; what the decoder read of the pages is removed
		@test (length(tuned.labels), last(tuned.labels), report.added_kinds, size(tuned.network.classes.weight, 1),
			size(report.decoder.enc_score.weight, 1), length(report.epochs), report.best, readdir(cache), length(model.labels)) ==
			(26, "catchword", ["catchword"], 26, 26, 1, 1, String[], 25)
		@test isfinite(report.epochs[1].loss) && isfinite(report.epochs[1].validation_loss) && 0 <= report.epochs[1].map <= 1
		image = read_image(joinpath(DATA, "doclayout_page.jpg"))
		@test !isempty(analyse_layout(tuned, image).regions)
		# saved as PaddlePaddle publishes it and read back: the same kinds, decoder with the heads of every layer and
		# regions; the best epoch kept while it trained; where it comes from
		saved = save_model(joinpath(folder, "tuned"), tuned)
		back = load_segmenter(saved)
		weights(m) = Seshat.decoder_weights(Seshat.layout_decoder(m))
		regions(m) = [(r.label, r.quad, r.order) for r in analyse_layout(m, image).regions]
		@test (sort(readdir(saved)), back.labels == tuned.labels, weights(back) == weights(tuned),
			weights(back) == Seshat.decoder_weights(report.decoder), regions(back) == regions(tuned),
			weights(load_segmenter(best_model_path(joinpath(folder, "progress")))) == weights(tuned)) ==
			(["LICENSE.txt", "NOTICE.md", "config.json", "model.safetensors", "preprocessor_config.json"], true, true, true, true, true)
		record = model_record(back; source = saved)
		@test (record["label"], record["base_model"], record["languages"], record["training_data"]) ==
			("pp-doclayoutv4:test", "pp-doclayoutv4", "English", folder)
	end
end

@testset "PP-DocLayoutV4's measures on held-out pages: mean average precision and reading order" begin
	# one kind, two regions; found: one on the first region, one on nothing, then one overlapping the second by 0.72; and a
	# kind no page has, found once. At 0.50 to 0.70 the precision is 1 up to a recall of 0.5 and 2/3 above, so the
	# average over COCOeval's 101 recalls is (51 + 50 * 2/3) / 101; at 0.75 to 0.95, 1 up to 0.5 and 0 above, 51 / 101
	truths = [[(0, (0.0, 0.0, 100.0, 100.0)), (0, (200.0, 0.0, 100.0, 100.0))]]
	detections = [[(0, 0.9, (0.0, 0.0, 100.0, 100.0)), (0, 0.8, (500.0, 500.0, 50.0, 50.0)), (0, 0.7, (200.0, 0.0, 100.0, 72.0)),
		(1, 0.6, (0.0, 0.0, 10.0, 10.0))]]
	m = coco_map(detections, truths, 2)
	high, low = (51 + 50 * 2 / 3) / 101, 51 / 101
	@test m.map ≈ (5high + 5low) / 10 && m.map50 ≈ high && m.kinds[1] ≈ m.map && m.kinds[2] === nothing
	# the reading order of four regions, r4, r2 and r1, and r3 outside it, against regions found in the order r4, r1, r2:
	# one swap, two edits of three; with r2's kind left out, r4 and r1, in order
	width, height = 1240, 1754
	corners = [[(100, 200), (500, 200), (500, 300), (100, 300)], [(600, 600), (900, 600), (900, 700), (600, 700)],
		[(100, 800), (400, 800), (400, 1000), (100, 1000)], [(1000, 100), (1100, 150), (1050, 250), (950, 200)]]
	page = LayoutPage("page.jpg", width, height, ["a", "b", "a", "c"], [0, 1, 0, 2],
		reduce(hcat, [Seshat.layout_target(c, width, height) for c in corners]), [2, 1, -1, 0])
	region(k, order) = Seshat.LayoutRegion("x", 0, 0.9f0, (0, 0, 1, 1), Tuple(Tuple(Float32.(c)) for c in corners[k]), order)
	found = [region(4, 0), region(1, 1), region(2, 2), region(3, nothing)]
	@test (reading_order_distance([found], [page]).distance, reading_order_distance([found], [page]; left_out = [1]).distance) ==
		(2 / 3, 0.0)
end

if BACKENDS
	@testset "PP-DocLayoutV4's loss: its gradients by $(name)" for (name, backend) in
			(("Enzyme", AutoEnzyme(; function_annotation = Seshat.Enzyme.Const)), ("Mooncake", AutoMooncake()))
		model = load_segmenter(:pp_doclayoutv4)
		_, decoder, memory, page = layout_training_case(model)
		outputs, _ = Seshat.layout_decoder_forward(decoder, model.network, memory)
		regions = Float64(length(page.class))
		# each part of the loss of the encoder's proposals and of the last decoder layer, its matches fixed, the targets'
		# overlaps fixed in the loss of the kinds (as PaddleDetection detaches them): the gradient written in Seshat
		# against the backend's, relative to the largest entry
		differences = Float64[]
		for (logits, boxes, successor, relative) in ((outputs.enc_logits, outputs.enc_boxes, nothing, nothing),
				(outputs.logits[end], outputs.boxes[end], outputs.successor[end], outputs.relative[end]))
			matches = Seshat.layout_matches(logits, boxes, page)
			parts = Any[((d, x) -> Seshat.layout_detection_loss!(d, zero(boxes), x, boxes, page, matches, regions).class, logits),
				((d, x) -> (l = Seshat.layout_detection_loss!(zero(logits), d, logits, x, page, matches, regions); l.coord + l.geo), boxes)]
			if successor !== nothing
				pairs = Seshat.relative_order_pairs(page, matches)
				rows = Seshat.successor_rows(page, matches)
				push!(parts, ((d, x) -> Seshat.relative_order_loss!(d, x, pairs, Float64(length(pairs))), relative),
					((d, x) -> Seshat.successor_loss!(d, x, rows, Float64(length(rows))), successor))
			end
			for (loss, x) in parts
				written = zero(x)
				loss(written, x)
				automatic = Seshat.DifferentiationInterface.gradient(y -> loss(zero(y), y), backend, copy(x))
				push!(differences, maximum(abs.(written .- automatic)) / maximum(abs.(automatic)))
			end
		end
		@test length(differences) == 6 && maximum(differences) < 1e-6
	end
end
