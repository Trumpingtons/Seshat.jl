# Seshat's tests, against values computed by Pillow 13 and Kraken 7.2 with CATMuS Medieval and BLLA (test/data,
# made by fixtures.py from the Kraken reference): polygon masks, Lanczos scaling, ALTO and PAGE reading, the lines of a
# small drawn page as Kraken cuts, prepares and reads them, a transcription cut into those lines and written into ALTO
# and PAGE files, the text read written in ALTO, PAGE XML, hOCR, plain text and LaTeX, the CTC loss of Kraken's training on those lines, its
# gradient and two steps of AdamW, a model saved as it was read and saved changed, BLLA's
# lines on doclayout_page.jpg as Kraken 7.2 finds them, and the lines and regions Kraken finds on drawn maps, which stand in for the network's, with their ALTO and PAGE files, and the
# lines of the drawn page read by PP-OCRv6 [Medium], its gradient on them and two steps of Kraken's AdamW+Muon, and a small
# segmentation network trained one epoch on the drawn page's lines and regions as Kraken's segtrain trains it. The models are installed with Seshat (Artifacts.toml), each from the archive of its
# published files. The gradient is
# Seshat's own backward pass; with SESHAT_TEST_BACKENDS=true, it is also tested by automatic differentiation,
# with Enzyme and Mooncake, which takes some minutes more, most of them compiling.
# Tesseract's Latin and vertical Japanese models and its layout analysis are tested in tesseract.jl, NDLOCR-Lite's PARSeq networks in parseq.jl, NDLkotenOCR-Lite's RTMDet and PARSeq in ndlkotenocr.jl, PaddlePaddle's PP-OCRv6 in paddleocr.jl, its PP-OCRv5 models of Devanagari, Thai, Telugu, Tamil and Korean, its server model PP-OCRv5_server_rec, KoHandOCR, read from PaddlePaddle's own format, and korean-handwriting-rec, read from an ONNX file, in ppocrv5.jl; PyTorch's legacy format, a PyTorch object kept with its state and tensors of 16-bit floats and bfloat16, the fine-tuning and saving of PyLaia's models, as folders and as ONNX, and with SESHAT_TEST_PYLAIA a PyLaia model, its gradient and its saving, in pylaia.jl; recognition and segmentation models in Kraken's format saved as ONNX, against ONNX Runtime, in kraken_onnx.jl; PP-OCRv6 recognition models saved as ONNX, against ONNX Runtime, in ppocr_onnx.jl; with SESHAT_TEST_TROCR=true, TRIDIS v2, NDLkotenOCR, Gujarati OCR, ru-trocr-1700s, cyrillic-htr-model and cyrillic-large-handwritten in trocr.jl; the fine-tuning of PP-DocLayoutV4, its pages, its decoder in training and the gradients of its loss, in doclayout_training.jl; Kraken's binarisation, nlbin, in nlbin.jl; the licences printed before a model is downloaded from where it was published in licences.jl; with SESHAT_TEST_BIBLIA=true, BiblIA_01 on a drawn line of Hebrew and BiblIAlong02's toplines on a drawn page in biblia.jl; with SESHAT_TEST_OLD_CYRILLIC=true, Generic Old Cyrillic and crnn-ctc-church-slavonic on three lines of the Codex Suprasliensis in old_cyrillic.jl; with SESHAT_TEST_GREEK=true, CLLG Polytonic Greek Model, Greek Minuscule 9th-12th Century (NFC) and PP-OCRv5 Greek on lines of a printed edition, a manuscript and a gazette in Greek in greek.jl; OpenITI Printed Arabic on a drawn line of Arabic in openiti.jl; the text of pages of Wikisource, and a transcription that writes words broken at the end of a line whole cut into the lines, in wikisource.jl; with SESHAT_WORKFLOW=true, Steps 1 to 4 on
# the example in workflow.jl. The kernels' types and allocations are tested in performance/runtests.jl, in an environment
# of its own.
using Seshat, Test, JSON, Random
using JLArrays: JLArray, GPUArrays
# OpenCL's arrays on pocl, the CPU compiled for as a GPU is; scalar indexing, which a GPU cannot do, fails on them and on
# JLArrays. pocl is loaded first: OpenCL.jl looks for its drivers once, when it is first used
import pocl_jll
using OpenCL: CLArray
import OpenCL
GPUArrays.allowscalar(false)
# whether OpenCL finds a platform: pocl's on Linux and macOS; none on GitHub's Windows runners, where pocl's driver does
# not load, so that there the tests on a GPU's arrays run on JLArrays' alone
const OPENCL = try
	!isempty(OpenCL.cl.platforms())
catch
	false
end
OPENCL || @info "OpenCL finds no platform on this computer: the tests on a GPU's arrays run without OpenCL's."

const BACKENDS = get(ENV, "SESHAT_TEST_BACKENDS", "false") == "true"
if BACKENDS
	using Mooncake
end

const DATA = joinpath(@__DIR__, "data")
const FIXTURES = JSON.parsefile(joinpath(DATA, "fixtures.json"))

"""A recognition model of no network, whose steps spread evenly over the line image: the default `cut_columns`."""
struct DrawnRecogniser <: Seshat.AbstractRecogniser end

points(v) = v === nothing ? nothing : [(Int(p[1]), Int(p[2])) for p in v]

"""
Functions reading the weights of `layers` at PyTorch's indices (from 0), in PyTorch's order of parameters, each with the
number of PyTorch's parameters it stands for: an LSTM's bias is the sum of PyTorch's two.
"""
function torch_order(layers)
	out = Tuple{Function, Int}[]
	for g in layers
		if g isa Seshat.Convolution
			push!(out, (i -> g.weight[i[4] + 1, i[3] + 1, i[2] + 1, i[1] + 1], 1), (i -> g.bias[i[1] + 1], 1))
		elseif g isa Seshat.GroupNorm
			push!(out, (i -> g.weight[i[1] + 1], 1), (i -> g.bias[i[1] + 1], 1))
		elseif g isa Seshat.BidirectionalLSTM
			for d in (g.forward, g.backward)
				push!(out, (i -> d.input[i[1] + 1, i[2] + 1], 1), (i -> d.recurrent[i[1] + 1, i[2] + 1], 1), (i -> d.bias[i[1] + 1], 2))
			end
		elseif g isa Seshat.Linear
			push!(out, (i -> g.weight[i[1] + 1, i[2] + 1], 1), (i -> g.bias[i[1] + 1], 1))
		end
	end
	out
end

"""The lines of the drawn page, prepared for `model`, and the texts of the gradient's fixtures."""
drawn_lines(model, page) = ([prepare_line(cut_line(page, points(l["baseline"]), points(l["boundary"])), model.height)
	for l in FIXTURES["lines"]], String.(FIXTURES["gradient"]["texts"]))

"""
The loss of `model` on `lines` with `texts` and its gradient by `backend`, and the largest difference of the gradient
from PyTorch's: of the sampled values of each gradient, in PyTorch's order of parameters (an LSTM's two biases are one
here, with the gradient of each), relative to its largest value. It is rounding, some millionths, up to a few hundred
thousandths in the first convolution, which sums over every pixel of the lines.
"""
function against_pytorch(model, lines, texts, backend, case = FIXTURES["gradient"])
	loss, gradients = ctc_gradient(model, lines, texts; backend)
	at = [f for (f, copies) in torch_order(gradients) for _ in 1:copies]
	difference(f, p) = maximum(abs(f(Int.(i)) - v) for (i, v) in zip(p["indices"], p["values"])) / maximum(abs, p["values"])
	loss, length(at) == length(case["parameters"]) ? maximum(difference.(at, case["parameters"])) : Inf
end

"""
Functions reading PP-OCRv6's weights in `layers` by PyTorch's name at PyTorch's indices (from 0): each tensor is laid
out as PyTorch's with its dimensions reversed, the linear layers' weights as PyTorch's.
"""
function ppocr_order(layers; like = layers)
	out = Dict{String, Function}()
	# which weights train is read from the model, `like`: the fields of a gradient hold derivatives, as its batch normalisations' eps
	for (p, q) in zip(Seshat.ppocr_parameters(layers[1]), Seshat.ppocr_parameters(like[1]))
		q.trainable || continue
		a, shape = p.array, p.shape
		out[p.name] = p.transposed ? i -> a[i[1] + 1, i[2] + 1] :
			i -> a[1 + sum(i[k] * prod(shape[k + 1:end]; init = 1) for k in eachindex(i); init = 0)]
	end
	head = layers[2]
	out["head.fc.weight"] = i -> head.weight[i[1] + 1, i[2] + 1]
	out["head.fc.bias"] = i -> head.bias[i[1] + 1]
	out
end

"""The filled runs [y, first x, last x] of a mask (width, height), counted from 0."""
function runs(mask::BitMatrix)
	out = Vector{Int}[]
	for y in axes(mask, 2)
		x = 1
		while x <= size(mask, 1)
			if mask[x, y]
				start = x
				while x < size(mask, 1) && mask[x + 1, y]
					x += 1
				end
				push!(out, [y - 1, start - 1, x - 1])
			end
			x += 1
		end
	end
	out
end

"""Each tensor of the NRTR decoder `d` (or of its gradient) by the name of Kraken's NRTRHead."""
function nrtr_tensors(d::Seshat.NRTRDecoder)
	out = Dict{String, Array{Float32}}("input_proj.weight" => d.input_weight, "embedding.embedding.weight" => d.embedding,
		"tgt_word_prj.weight" => d.output_weight)
	for (k, b) in enumerate(d.blocks)
		n = "decoder.$(k - 1)."
		for (name, a) in (("self_attn.qkv.weight", b.qkv_weight), ("self_attn.qkv.bias", b.qkv_bias),
				("self_attn.out_proj.weight", b.self_weight), ("self_attn.out_proj.bias", b.self_bias),
				("norm1.weight", b.norm1.weight), ("norm1.bias", b.norm1.bias), ("cross_attn.q.weight", b.q_weight),
				("cross_attn.q.bias", b.q_bias), ("cross_attn.kv.weight", b.kv_weight), ("cross_attn.kv.bias", b.kv_bias),
				("cross_attn.out_proj.weight", b.cross_weight), ("cross_attn.out_proj.bias", b.cross_bias),
				("norm2.weight", b.norm2.weight), ("norm2.bias", b.norm2.bias), ("mlp.fc1.weight", b.fc1_weight),
				("mlp.fc1.bias", b.fc1_bias), ("mlp.fc2.weight", b.fc2_weight), ("mlp.fc2.bias", b.fc2_bias),
				("norm3.weight", b.norm3.weight), ("norm3.bias", b.norm3.bias))
			out[n * name] = a
		end
	end
	out
end

"""
The arrays of the GPUs the tests run on: JLArrays', and OpenCL's on pocl where OpenCL finds it, on any computer, and those of Metal.jl, CUDA.jl,
AMDGPU.jl and oneAPI.jl when the package is loaded before the tests (`using Metal`) and finds a device.
"""
function gpu_arrays()
	names = (metal = ("Metal", :MtlArray), cuda = ("CUDA", :CuArray), rocm = ("AMDGPU", :ROCArray), oneapi = ("oneAPI", :oneArray))
	found = OPENCL ? Any[JLArray, CLArray] : Any[JLArray]
	for device in Seshat.devices()
		haskey(names, device.device) || continue
		package, array = names[device.device]
		push!(found, getfield(only(m for (id, m) in Base.loaded_modules if id.name == package), array))
	end
	found
end

@testset "Seshat" begin
	@testset "polygon masks as Pillow draws them" begin
		# The polygons of the fixtures: every pixel (x, y) at least a pixel inside the polygon filled, and every one at
		# least a pixel outside it not, by the even-odd rule and the distance to the nearest edge; and a rectangle and a
		# right-angled triangle filled as counted by hand, their edges included
		function distance(p, a, b)
			d = b .- a
			t = d == (0, 0) ? 0.0 : clamp(sum((p .- a) .* d) / sum(d .* d), 0.0, 1.0)
			hypot((p .- a .- t .* d)...)
		end
		function inside(p, polygon)
			crossings = 0
			for (a, b) in zip(polygon, circshift(polygon, -1))
				if (a[2] > p[2]) != (b[2] > p[2]) && p[1] < a[1] + (p[2] - a[2]) * (b[1] - a[1]) / (b[2] - a[2])
					crossings += 1
				end
			end
			isodd(crossings)
		end
		agrees = map(FIXTURES["masks"]) do c
			polygon = points(c["points"])
			mask = Seshat.polygon_mask(polygon, c["width"], c["height"])
			all(CartesianIndices(mask)) do i
				p = (i[1] - 1.0, i[2] - 1.0)
				minimum(distance(p, a, b) for (a, b) in zip(polygon, circshift(polygon, -1))) < 1 || mask[i] == inside(p, polygon)
			end
		end
		rectangle = Seshat.polygon_mask([(2, 3), (10, 3), (10, 8), (2, 8)], 15, 12)
		triangle = Seshat.polygon_mask([(0, 0), (8, 0), (0, 8)], 12, 12)
		@test (agrees, rectangle, triangle) == (fill(true, length(FIXTURES["masks"])),
			[2 <= x <= 10 && 3 <= y <= 8 for x in 0:14, y in 0:11], [x + y <= 8 for x in 0:11, y in 0:11])
	end

	@testset "Lanczos scaling as Pillow scales" begin
		got = [Seshat.resize(UInt8.(permutedims(reduce(hcat, c["pixels"]))'), c["width"], c["height"]) for c in FIXTURES["resize"]]
		@test got == [UInt8.(permutedims(reduce(hcat, c["scaled"]))') for c in FIXTURES["resize"]]
	end

	@testset "ALTO and PAGE lines as Kraken reads them" begin
		got = Dict(name => [(l.id, l.baseline, l.boundary, l.text) for l in read_page(joinpath(DATA, name)).lines]
			for name in keys(FIXTURES["xml"]))
		@test got == Dict(name => [(l["id"], points(l["baseline"]), points(l["boundary"]), l["text"]) for l in lines]
			for (name, lines) in FIXTURES["xml"])
	end

	@testset "lines cut, prepared and read as Kraken does" begin
		model = load_model(:catmus_medieval)
		page = read_image(joinpath(DATA, FIXTURES["page"]))
		for l in FIXTURES["lines"]
			cut = cut_line(page, points(l["baseline"]), points(l["boundary"]))
			x = prepare_line(cut, model.height)
			probs = probabilities(model, x)
			@test cut == read_image(joinpath(DATA, l["cut"]))
			@test (size(x, 2), vec(map(i -> i[1] - 1, argmax(probs; dims = 1))), transcription(decode(model, probs))) ==
				(l["tensor_width"], Vector{Int}(l["labels"]), l["text"])
			@test isapprox(sum(Float64, x), l["tensor_sum"]; rtol = 1e-6)
			@test isapprox(vec(maximum(probs; dims = 1)), Float64.(l["peaks"]); atol = 1e-4)
		end
		lines = [TextLine(l["id"], points(l["baseline"]), points(l["boundary"]), "") for l in FIXTURES["lines"]]
		@test [p.text for p in recognise(model, page, lines)] == [l["text"] for l in FIXTURES["lines"]]
	end

	@testset "PP-OCRv6 [Medium] on the lines of a drawn page, as Kraken 7.2 reads them" begin
		model = load_model(:ppocr_medium)
		page = read_image(joinpath(DATA, FIXTURES["page"]))
		case = FIXTURES["ppocr"]["lines"]
		workspace = Seshat.PPOCRWorkspace()
		for (l, k) in zip(FIXTURES["lines"], case)
			x = Seshat.network_input(model, Seshat.line_image(model, cut_line(page, points(l["baseline"]), points(l["boundary"]))))
			probs = Seshat.ppocr_probabilities(model, x, workspace)
			# Kraken reads every column of these lines: its output length, computed in single precision, is one short only for some widths
			@test k["output_length"] == k["columns"]
			@test (size(x, 1), size(probs, 2), vec(map(i -> i[1] - 1, argmax(probs; dims = 1)))) ==
				(k["input_width"], k["columns"], Vector{Int}(k["labels"]))
			# the probabilities add up in another order than PyTorch's, by some hundred thousandths at most
			@test maximum(abs.(vec(maximum(probs; dims = 1)) .- Float64.(k["peaks"]))) < 1e-4
			# the network of fused layers written in place, as Seshat runs it, against the network written layer by layer
			@test maximum(abs.(probs .- Seshat.faithful_probabilities(model, x))) < 1e-4
			# with its workspace kept, a line allocates little more than its probabilities
			@test (@allocated Seshat.ppocr_probabilities(model, x, workspace)) <= sizeof(probs) + 2^18
		end
		lines = [TextLine(l["id"], points(l["baseline"]), points(l["boundary"]), "") for l in FIXTURES["lines"]]
		predictions = recognise(model, page, lines)
		@test [(p.text, [collect(t) for t in p.positions]) for p in predictions] ==
			[(k["text"], [Int.(t) for t in k["positions"]]) for k in case]
		@test maximum(maximum(abs.([c.confidence for c in p.characters] .- Float64.(k["confidences"]))) for (p, k) in zip(predictions, case)) < 1e-4
	end

	@testset "a transcription without line breaks cut into the lines, and written into ALTO and PAGE files" begin
		# CATMuS Medieval reads the two drawn lines "in principio oral" and "Uorbum et dsus": 3 edits in 17 and 14 characters
		model = load_model(:catmus_medieval)
		page = read_image(joinpath(DATA, FIXTURES["page"]))
		lines = [TextLine(l["id"], points(l["baseline"]), points(l["boundary"]), "") for l in FIXTURES["lines"]]
		summary(aligned) = [(l.id, l.text, l.ground_truth, l.status) for l in aligned]
		@test summary(align_text(model, page, lines, "In principio erat verbum et deus"; max_cer = 0.25)) ==
			[("straight", "In principio erat", "In principio erat", :kept), ("bent", "verbum et deus", "verbum et deus", :kept)]
		@test summary(align_text(model, page, lines, "In principio erat verbum et deus")) ==
			[("straight", "In principio erat", "", :above_max_cer), ("bent", "verbum et deus", "", :above_max_cer)]
		@test summary(align_text(model, page, lines, "In principio erat verbum ⁽et⁾ deus"; max_cer = 0.25, exclude = r"[⁽⁾]")) ==
			[("straight", "In principio erat", "In principio erat", :kept), ("bent", "verbum ⁽et⁾ deus", "", :excluded)]
		# a line break inside a word ("erat|verbum"), as Sanskrit in Devanagari breaks its compounds: left out, or kept with
		# split_words, the join between the two characters
		@test [l.status for l in align_text(model, page, lines, "In principio eratverbum et deus"; max_cer = 0.25)] ==
			[:inside_word, :inside_word]
		@test summary(align_text(model, page, lines, "In principio eratverbum et deus"; max_cer = 0.25, split_words = true)) ==
			[("straight", "In principio erat", "In principio erat", :kept), ("bent", "verbum et deus", "verbum et deus", :kept)]
		@test Seshat.restore_characters("Arcus aequales AEB aer", "Arcus æquales ÆB aer", "æÆ", PRINT_EQUIVALENTS) ==
			("Arcus æquales ÆB aer", 2, 1)

		texts = Dict("l1" => "In principio erat", "l2" => "verbum et deus")
		folder = mktempdir()
		written = Dict(name => [(l.id, l.text) for l in read_page(write_texts(joinpath(DATA, name), joinpath(folder, name),
			texts; image = joinpath(DATA, "page.png"))).lines] for name in ("page.alto.xml", "page.page.xml"))
		@test written == Dict("page.alto.xml" => [("l1", "In principio erat"), ("l2", "verbum et deus"), ("l4", "no polygon")],
			"page.page.xml" => [("l1", "In principio erat"), ("l2", "verbum et deus")])
	end

	@testset "the text read written in one folder in ALTO, PAGE XML, hOCR, plain text and LaTeX" begin
		model = load_model(:catmus_medieval)
		files = [joinpath(DATA, "page.alto.xml")]
		pages = read_pages(files)
		predictions = recognise_pages(model, pages)
		read_text = Dict(p.id => p.text for p in predictions[1])
		folder = mktempdir()
		written = write_transcription(folder, "drawn", pages, predictions; files)
		@test basename.(written) == ["page.alto.xml", "page.page.xml", "drawn.hocr.html", "drawn.txt", "drawn.tex"]
		# ALTO, the format of the file read, kept whole, its line without an outline too; PAGE XML, the lines alone, which
		# leaves out a line without an outline, as Kraken does; both naming the page image
		back = Dict(name => read_page(joinpath(folder, name)) for name in ("page.alto.xml", "page.page.xml"))
		@test Dict(name => [(l.id, strip(l.text)) for l in page.lines] for (name, page) in back) ==
			Dict("page.alto.xml" => [(id, read_text[id]) for id in ("l1", "l2", "l4")], "page.page.xml" => [(id, read_text[id]) for id in ("l1", "l2")])
		@test all(realpath(page.image) == realpath(joinpath(DATA, "page.png")) for page in values(back))
		# hOCR: the page with its image and size, a line to each line with an outline, its words those read
		hocr = Seshat.EzXML.root(Seshat.EzXML.readxml(joinpath(folder, "drawn.hocr.html")))
		spans(class) = Seshat.EzXML.findall("//*[@class='$(class)']", hocr)
		# the image by its full path, as the temporary folder and the test's data share no folder but the root
		@test [n["title"] for n in spans("ocr_page")] == ["image \"$(joinpath(DATA, "page.png"))\"; bbox 0 0 420 130; ppageno 0"]
		@test [join(split(Seshat.EzXML.nodecontent(n)), " ") for n in spans("ocr_line")] ==
			[join(split(read_text[l.id]), " ") for l in pages[1].lines if haskey(read_text, l.id)]
		@test all(occursin(r"^bbox \d+ \d+ \d+ \d+; x_wconf (\d|[1-9]\d|100)$", n["title"]) for n in spans("ocrx_word"))
		@test read(joinpath(folder, "drawn.txt"), String) == sprint(show_transcription, pages, predictions) * "\n"
		# Never over the file the pages were read from, nor in a format it does not know
		@test_throws ArgumentError write_transcription(DATA, "drawn", pages, predictions; files, formats = (:alto,))
		@test_throws ArgumentError write_transcription(folder, "drawn", pages, predictions; formats = (:pdf,))
	end

	@testset "the CTC loss of Kraken's training on those lines and its gradient as PyTorch computes them" begin
		model = load_model(:catmus_medieval)
		lines, texts = drawn_lines(model, read_image(joinpath(DATA, FIXTURES["page"])))
		case = FIXTURES["gradient"]
		loss, difference = against_pytorch(model, lines, texts, NoAutoDiff())
		# the loss alone and the loss of the gradient's pass: the same to the last digits, which oneMKL rounds apart
		@test isapprox(ctc_loss(model, lines, texts), loss; rtol = 1e-6)
		@test [Seshat.encode(model, t) for t in texts] == [Int.(l) for l in case["labels"]]
		@test isapprox(loss, case["loss"]; rtol = 1e-5) && difference < 1e-4
	end

	if BACKENDS
		backends = (("Enzyme", AutoEnzyme()), ("Mooncake", AutoMooncake()))
		@testset "the gradient by $(name) as PyTorch computes it" for (name, backend) in backends
			model = load_model(:catmus_medieval)
			lines, texts = drawn_lines(model, read_image(joinpath(DATA, FIXTURES["page"])))
			loss, difference = against_pytorch(model, lines, texts, backend)
			@test isapprox(loss, FIXTURES["gradient"]["loss"]; rtol = 1e-5) && difference < 1e-4
		end
	end

	@testset "two steps of Kraken's training, with its gradient clipping and AdamW" begin
		model = load_model(:catmus_medieval)
		lines, texts = drawn_lines(model, read_image(joinpath(DATA, FIXTURES["page"])))
		case = FIXTURES["adamw"]
		before = deepcopy(model.layers)
		layers = Tuple(model.layers)
		weights = Seshat.weights(layers)
		optimizer = Seshat.Optimiser(Seshat.Optimisers.AdamW(1e-3, (0.9, 0.999), 0.01), weights)
		norms = map(lines, texts) do line, text
			_, gradient = Seshat.batch_gradient(layers, Seshat.padded_lines([line]), [size(line, 2)],
				[Seshat.encode(model, text)], [nothing])
			gradients = [g for (g, _) in Seshat.weights(gradient)]
			norm = Seshat.clip!(gradients, weights, 1.0)
			Seshat.step!(optimizer, weights, gradients)
			norm
		end
		@test isapprox(norms, case["norms"]; rtol = 1e-4)
		# the change of each weight against PyTorch's, an LSTM's bias against the sum of the changes of PyTorch's two: the
		# largest difference of the sampled changes, relative to the largest, is rounding, at most some ten thousandths
		expected = case["parameters"]
		j = 1
		differences = map(torch_order(layers), torch_order(before)) do (after, copies), (start, _)
			changes = sum(Float64.(expected[k]["changes"]) for k in j:j + copies - 1)
			indices = expected[j]["indices"]
			j += copies
			maximum(abs(after(Int.(i)) - start(Int.(i)) - c) for (i, c) in zip(indices, changes)) / maximum(abs, changes)
		end
		@test j == length(expected) + 1 && maximum(differences) < 1e-3
	end

	@testset "PP-OCRv6 [Medium]: its gradient on those lines and two steps of Kraken's AdamW+Muon, as PyTorch computes them" begin
		model = load_model(:ppocr_medium)
		page = read_image(joinpath(DATA, FIXTURES["page"]))
		case = FIXTURES["ppocr_training"]
		lines = [Seshat.network_input(model, Seshat.line_image(model, cut_line(page, points(l["baseline"]), points(l["boundary"]))))
			for l in FIXTURES["lines"]]
		texts = String.(case["texts"])
		@test [Seshat.encode(model, t) for t in texts] == [Int.(l) for l in case["labels"]]
		loss, gradients = ctc_gradient(model, lines, texts)
		@test isapprox(ctc_loss(model, lines, texts), loss; rtol = 1e-6)
		# the losses agree to some hundred thousandths
		@test isapprox(loss, sum(case["losses"]); rtol = 1e-4)
		# each gradient's sampled values against PyTorch's, relative to its largest: rounding, at most some ten thousandths
		at = ppocr_order(Tuple(gradients); like = Tuple(Seshat.network_layers(model)))
		@test Set(keys(at)) == Set(p["name"] for p in case["parameters"])
		difference(p) = maximum(abs(at[p["name"]](Int.(i)) - v) for (i, v) in zip(p["indices"], p["values"])) / maximum(abs, p["values"])
		@test maximum(difference, case["parameters"]) < 5e-4
		# two steps, one line each, the loss's mean over the labels of the line, the gradient clipped to a norm of 1
		layers = Tuple(Seshat.network_layers(model))
		before = ppocr_order(deepcopy(layers))
		weights = Seshat.weights(layers)
		optimizer = Seshat.Optimiser(KrakenMuon(5e-4), weights, Seshat.weight_groups(layers))
		norms = map(lines, texts) do line, text
			target = Seshat.encode(model, text)
			_, gradient = Seshat.batch_gradient(layers, Seshat.padded_lines([line]), [Seshat.input_width(line)], [target], [nothing];
				scales = [1.0f0 / length(target)])
			gradients = [g for (g, _) in Seshat.weights(gradient; like = layers)]
			norm = Seshat.clip!(gradients, weights, 1.0)
			Seshat.step!(optimizer, weights, gradients)
			norm
		end
		@test isapprox(norms, case["muon"]["norms"]; rtol = 1e-4)
		# the change of each weight against PyTorch's, relative to the largest change of its tensor. AdamW moves every
		# weight by about its learning rate, however small its gradient, so that a weight whose gradient is a few
		# thousandths of its tensor's largest moves by the rounding of that gradient: those weights are left out
		after = ppocr_order(layers)
		muon = Set(String.(case["muon"]["muon_names"]))
		steps = Dict(p["name"] => p for p in case["muon"]["parameters"])
		differences = map(case["parameters"]) do p
			name = p["name"]
			changes = Float64.(steps[name]["changes"])
			large = abs.(Float64.(p["values"])) .>= 1e-2 * maximum(abs, p["values"])
			kept = name in muon ? eachindex(changes) : findall(large)
			maximum(abs(after[name](Int.(i)) - before[name](Int.(i)) - c) for (i, c) in zip(steps[name]["indices"][kept], changes[kept])) /
				maximum(abs, changes)
		end
		@test sort!(collect(muon)) == sort!([p.name for p in Seshat.ppocr_parameters(layers[1]) if p.group === :muon])
		@test maximum(differences) < 1e-3
	end

	@testset "guided training of CTC: the decoder's loss and gradient as Kraken's NRTRHead computes them, and PP-OCRv6 trained with it" begin
		case = FIXTURES["gtc"]
		channels, tokens, width, columns = case["channels"], case["tokens"], case["width"], case["columns"]
		decoder = Seshat.nrtr_decoder(Xoshiro(1), channels, tokens - 2, width; layers = case["layers"])
		# each tensor of Kraken's NRTRHead, in its order, filled by the fixture's formula; a value's place in the decoder from
		# its place in PyTorch's tensor: (outputs, inputs) as it is, the embedding's (tokens, width) the other way round
		at(name, array, i) = name == "embedding.embedding.weight" ? array[i[2] + 1, i[1] + 1] : array[(i .+ 1)...]
		tensors = nrtr_tensors(decoder)
		for (j, p) in enumerate(case["parameters"])
			name, shape = p["name"], Int.(p["shape"])
			array = tensors[name]
			for k in 0:prod(shape) - 1
				wave = sin(0.7k + 1.3(j - 1) + 0.1)
				value = length(shape) == 2 ? wave * sqrt(2 / sum(shape)) : occursin("norm", name) && endswith(name, "weight") ?
					1 + 0.1wave : 0.05wave
				i = length(shape) == 2 ? divrem(k, shape[2]) : (k,)
				name == "embedding.embedding.weight" ? (array[i[2] + 1, i[1] + 1] = value) : (array[(i .+ 1)...] = value)
			end
		end
		features = Float32[0.5sin(0.37((c - 1) * columns + (w - 1)) + 0.2) for c in 1:channels, w in 1:columns]
		labels = Int.(case["labels"]) .+ 1
		gradient = Seshat.Enzyme.make_zero(decoder)
		dfeatures = Seshat.nrtr_gradient!(gradient, decoder, features, labels, nothing, 1.0f0 / (length(labels) + 1))
		# each gradient's sampled values, and the backbone output's, against PyTorch's, relative to the largest
		grads = nrtr_tensors(gradient)
		difference(p) = maximum(abs(at(p["name"], grads[p["name"]], Int.(i)) - v) for (i, v) in zip(p["indices"], p["values"])) /
			maximum(abs, p["values"])
		expected = reduce(vcat, [transpose(Float64.(row)) for row in case["features"]])
		groups = Dict(:muon => "muon_hidden_linear", :decay => "adamw_decay", :no_decay => "adamw_no_decay")
		names = Dict(objectid(a) => name for (name, a) in tensors)
		ours = Dict(v => sort([names[objectid(w)] for (w, g) in Seshat.decoder_weights(decoder) if g === k]) for (k, v) in groups)
		@test (isapprox(gradient.loss[1], case["loss"]; rtol = 1e-5), maximum(difference, case["parameters"]) < 1e-4,
				maximum(abs.(dfeatures .- expected)) / maximum(abs, expected) < 1e-4, ours) ==
			(true, true, true, Dict(k => sort(String.(v)) for (k, v) in case["groups"]))
		# an epoch of PP-OCRv6 [Medium] with it, at a constant learning rate (the cosine's first step is at 0): the
		# decoder's loss reported, and the model returned trained, without it
		model = load_model(:ppocr_medium)
		tuned, report = fine_tune(model, [joinpath(DATA, "page.alto.xml")]; epochs = 1, batch_size = 2, gtc = true,
			schedule = :constant, verbose = false, rng = Xoshiro(1))
		changed = any(pair -> first(pair[1]) != first(pair[2]), zip(Seshat.weights(Tuple(Seshat.network_layers(model))), Seshat.weights(Tuple(Seshat.network_layers(tuned)))))
		@test (isfinite(report.epochs[1].gtc_loss) && report.epochs[1].gtc_loss > 0, Seshat.network_layers(tuned)[1].decoder,
				changed, tuned isa PPOCRRecogniser) == (true, nothing, true, true)
	end

	@testset "LoRA on models of Kraken, PyLaia and PP-OCRv6: only the weights adapted change, and the adapter saved and merged again gives them, with the output layer and labels of a training that changed them" begin
		page = joinpath(DATA, "page.alto.xml")
		results = map((load_model(:catmus_medieval), new_model(PyLaiaRecogniser, "In principio"; rng = Xoshiro(1)), load_model(:ppocr_medium))) do model
			# the PyLaia model of random weights given the page's characters, its output layer then trained in full
			resize = model isa PyLaiaRecogniser ? :new : :fail
			tuned, report = fine_tune(model, [page]; validation = [page], lora = 4, resize, epochs = 1, batch_size = 2, warmup = 0,
				learning_rate = 1e-3, verbose = false, rng = Xoshiro(1))
			adapted = Set(c.index for c in Seshat.lora_candidates(model, Tuple(Seshat.network_layers(model)), 4))
			before, after = Seshat.weights(Tuple(Seshat.network_layers(model))), Seshat.weights(Tuple(Seshat.network_layers(tuned)))
			output = length(before) - 1:length(before)
			changed = [i for i in eachindex(before) if size(before[i][1]) != size(after[i][1]) || before[i][1] != after[i][1]]
			# the PyLaia model's adapter saved with its output layer, trained in full, and its labels
			again = load_adapter(model, save_adapter(joinpath(mktempdir(), "adapter"), report.lora; output = report.relabelled ? tuned : nothing))
			(length(report.lora.adapters) == length(adapted), Set(changed) == (resize === :fail ? adapted : union(adapted, output)),
				all(first(a) == first(b) for (a, b) in zip(Seshat.weights(Tuple(Seshat.network_layers(again))), after)),
				report.relabelled == (resize !== :fail), Seshat.labels(again) == Seshat.labels(tuned))
		end
		@test results == ((true, true, true, true, true), (true, true, true, true, true), (true, true, true, true, true))
	end

	@testset "The cross-entropy of tokens as PyTorch's cross_entropy, with an ignored place and label smoothing, on a GPU's arrays as on the CPU's" begin
		# PyTorch 2.12.1, in Float64: F.cross_entropy(logits.T, [3, -100, 1, 4], ignore_index = -100, label_smoothing = ε,
		# reduction = "sum"), the loss and the gradient of the logits, row by row
		logits = Float32[2.0 -1.0 0.5 3.0; 0.1 0.2 -0.3 1.0; -2.0 4.0 0.0 -1.5; 1.5 1.5 2.5 0.25; 0.0 -0.5 1.0 2.0]
		reference = Dict(0.0 => (5.809661789577385, [0.5236286921, 0.0, 0.0901417633, 0.633612544, 0.0783184205, 0.0, -0.9594966949,
				0.0857501331, 0.009590594, 0.0, 0.0546737432, 0.0070387996, -0.6824031439, 0.0, 0.6660625459, 0.0405054948, 0.0708654374,
				0.0, 0.1486186425, -0.7669069714]),
			0.1 => (5.928661789577385, [0.5036286921, 0.0, 0.0701417633, 0.613612544, 0.0583184205, 0.0, -0.8794966949, 0.0657501331,
				-0.010409406, 0.0, 0.0346737432, -0.0129612004, -0.6024031439, 0.0, 0.6460625459, 0.0205054948, 0.0508654374, 0.0,
				0.1286186425, -0.6869069714]))
		# on a device in Float32, the targets held on the CPU or on the device
		close = map([Array; gpu_arrays()]) do A
			nameof(A) => map(Iterators.product(sort(collect(keys(reference))), (identity, A))) do (ε, place)
				g = A(copy(logits))
				loss = Seshat.token_cross_entropy!(g, place([4, 0, 2, 5]); smoothing = ε, scale = 0.5)
				abs(loss - reference[ε][1]) < 1.0e-5 && maximum(abs.(vec(permutedims(Array(g))) .- 0.5 .* reference[ε][2])) < 1.0e-6
			end
		end
		@test close == [nameof(A) => trues(2, 2) for A in [Array; gpu_arrays()]]
	end

	@testset "a causal decoder of the Llama family, its loss and gradients as PyTorch computes them, its weights in Float32 and bfloat16, and with peft's LoRA" begin
		# test/data/causal_decoder: a tiny decoder of PaddleOCR-VL (transformers 5.27.1's PaddleOCRTextModel) with an output
		# layer, of random weights rounded to bfloat16, on fourteen embedded tokens, three of text, six of an image of 2 by 3
		# blocks and five of text; the summed cross-entropy of five tokens, the gradients of every weight and of the tokens by
		# PyTorch 2.14.0, and those of peft 0.22.0's adapters, rank 4 and alpha 8 on every linear layer, their B drawn at
		# random (~/Documents/KrakenPY/reference/causal_decoder/make_fixture.py)
		norm = Seshat.LinearAlgebra.norm
		folder = joinpath(DATA, "causal_decoder")
		reference = JSON.parsefile(joinpath(folder, "reference.json"))
		_, w = Seshat.read_safetensors(read(joinpath(folder, "weights.safetensors")), "weights")
		_, want = Seshat.read_safetensors(read(joinpath(folder, "reference.safetensors")), "reference")
		tensor(name) = reshape(copy(w[name].values), reverse(w[name].shape)...)
		bits(x::Matrix{Float32}) = reinterpret.(Seshat.BFloat16, UInt16.(reinterpret.(UInt32, x) .>> 16))
		function decoder(widen)
			layers = map(0:1) do l
				p = "model.layers.$(l)."
				(input_norm = tensor(p * "input_layernorm.weight"), q_weight = widen(tensor(p * "self_attn.q_proj.weight")),
					k_weight = widen(tensor(p * "self_attn.k_proj.weight")), v_weight = widen(tensor(p * "self_attn.v_proj.weight")),
					o_weight = widen(tensor(p * "self_attn.o_proj.weight")), post_norm = tensor(p * "post_attention_layernorm.weight"),
					gate_weight = widen(tensor(p * "mlp.gate_proj.weight")), up_weight = widen(tensor(p * "mlp.up_proj.weight")),
					down_weight = widen(tensor(p * "mlp.down_proj.weight")))
			end
			layers, tensor("model.norm.weight"), widen(tensor("lm_head.weight"))
		end
		named(layers, final, output) = [[("model.layers.$(l - 1).$(n)", getproperty(layer, f)) for (l, layer) in enumerate(layers)
			for (n, f) in (("input_layernorm", :input_norm), ("self_attn.q_proj", :q_weight), ("self_attn.k_proj", :k_weight),
				("self_attn.v_proj", :v_weight), ("self_attn.o_proj", :o_weight), ("post_attention_layernorm", :post_norm),
				("mlp.gate_proj", :gate_weight), ("mlp.up_proj", :up_weight), ("mlp.down_proj", :down_weight))];
			("model.norm", final); ("lm_head", output)]
		x = tensor("inputs")
		positions = reduce(hcat, [Int.(p) for p in reference["positions"]])'
		inv_freq = [1.0f0 / Float32(reference["rope_theta"])^(Float32(i) / 16) for i in 0:2:15]
		cosines, sines = Seshat.sectioned_rotary_angles(inv_freq, Tuple(reference["sections"]), positions)
		outputs, targets = Int.(reference["outputs"]), Int.(reference["targets"])
		settings(final, output) = (heads = 4, kv_heads = 2, head_size = 16, eps = 1.0f-5, norm = final, output_weight = output)
		relative(a, b) = norm(a .- b) / (norm(b) + 1.0f-6)
		# every weight trained, held in Float32 and as bfloat16
		full = map((identity, bits)) do widen
			layers, final, output = decoder(widen)
			parameters = named(layers, final, output)
			arrays = IdDict{Any, Any}(p => zeros(Float32, size(p)) for (_, p) in parameters)
			loss, dx = Seshat.causal_decoder_gradient!(Seshat.ParameterGradients(; arrays), layers, x, cosines, sines, outputs, targets;
				settings(final, output)...)
			worst = maximum(relative(vec(arrays[p]), want["grad.$(n).weight"].values) for (n, p) in parameters)
			(abs(loss - reference["loss"]) < 1.0e-4, worst < 1.0e-4, relative(vec(dx), want["grad.inputs"].values) < 1.0e-4)
		end
		# peft's adapters on every linear layer, the output layer's among them
		layers, final, output = decoder(identity)
		linear = [Seshat.causal_decoder_linear_layers(layers); [("lm_head", output, 1:size(output, 2), true)]]
		adapters = Seshat.lora(linear, [copy(l[2]) for l in linear]; rank = 4, alpha = 8)
		Seshat.read_adapter!(adapters, Seshat.read_adapter(joinpath(folder, "lora"))[2])
		_, lora_want = Seshat.read_safetensors(read(joinpath(folder, "lora", "reference.safetensors")), "reference")
		loss, dx = Seshat.causal_decoder_gradient!(Seshat.ParameterGradients(; lora = adapters), layers, x, cosines, sines, outputs, targets;
			settings(final, output)...)
		worst = maximum(relative(vec(permutedims(g)), lora_want["grad." * Seshat.lora_tensor_name(a, part)].values)
			for a in adapters.adapters for (g, part) in ((a.dA, "lora_A"), (a.dB, "lora_B")))
		@test (full, abs(loss - reference["lora_loss"]) < 1.0e-4, length(adapters.adapters), worst < 1.0e-4,
			relative(vec(dx), lora_want["grad.inputs"].values) < 1.0e-4) == (((true, true, true), (true, true, true)), true, 15, true, true)
	end

	@testset "PaddleOCR-VL in training, its vision encoder, projector and decoder together: loss and gradients as PyTorch computes them, its weights in bfloat16 and Float32, and with peft's LoRA" begin
		# test/data/paddleocrvl_training: a tiny PaddleOCR-VL (transformers 5.27.1's PaddleOCRVLForConditionalGeneration, a
		# vision encoder and a decoder of two layers each), of random weights rounded to bfloat16, saved as PaddlePaddle
		# publishes it; the summed cross-entropy of five tokens after a prompt holding an image of 6 by 8 patches, the
		# gradients of every weight but the tokens' embeddings by PyTorch 2.14.0, and those of peft 0.22.0's adapters, rank 4
		# and alpha 8 on every linear layer but the output layer, their B drawn at random
		# (~/Documents/KrakenPY/reference/paddleocrvl_training/make_fixture.py)
		norm = Seshat.LinearAlgebra.norm
		folder = joinpath(DATA, "paddleocrvl_training")
		reference = JSON.parsefile(joinpath(folder, "reference.json"))
		_, want = Seshat.read_safetensors(read(joinpath(folder, "reference.safetensors")), "reference")
		image = reshape(copy(want["image"].values), reverse(want["image"].shape)...)
		prompt, text = Int.(reference["prompt"]), Int.(reference["text"])
		relative(a, b) = norm(a .- b) / (norm(b) + 1.0f-6)
		# every parameter of the network with its name in the file
		function named(network)
			e = "visual.vision_model."
			n = Pair{String, Any}["$(e)embeddings.patch_embedding.weight" => network.patch_weight,
				"$(e)embeddings.patch_embedding.bias" => network.patch_bias, "$(e)embeddings.position_embedding.weight" => network.position]
			for (i, l) in enumerate(network.vision_layers), (part, w) in (("layer_norm1", l.norm1), ("layer_norm2", l.norm2))
				push!(n, "$(e)encoder.layers.$(i - 1).$(part).weight" => w.weight, "$(e)encoder.layers.$(i - 1).$(part).bias" => w.bias)
			end
			for (i, l) in enumerate(network.vision_layers), (part, f) in (("self_attn.q_proj", :q), ("self_attn.k_proj", :k),
					("self_attn.v_proj", :v), ("self_attn.out_proj", :out), ("mlp.fc1", :fc1), ("mlp.fc2", :fc2))
				push!(n, "$(e)encoder.layers.$(i - 1).$(part).weight" => getproperty(l, Symbol(f, :_weight)),
					"$(e)encoder.layers.$(i - 1).$(part).bias" => getproperty(l, Symbol(f, :_bias)))
			end
			push!(n, "$(e)post_layernorm.weight" => network.post_norm.weight, "$(e)post_layernorm.bias" => network.post_norm.bias,
				"mlp_AR.pre_norm.weight" => network.pre_norm.weight, "mlp_AR.pre_norm.bias" => network.pre_norm.bias,
				"mlp_AR.linear_1.weight" => network.linear1_weight, "mlp_AR.linear_1.bias" => network.linear1_bias,
				"mlp_AR.linear_2.weight" => network.linear2_weight, "mlp_AR.linear_2.bias" => network.linear2_bias)
			for (i, l) in enumerate(network.layers), (part, f) in (("input_layernorm", :input_norm), ("self_attn.q_proj", :q_weight),
					("self_attn.k_proj", :k_weight), ("self_attn.v_proj", :v_weight), ("self_attn.o_proj", :o_weight),
					("post_attention_layernorm", :post_norm), ("mlp.gate_proj", :gate_weight), ("mlp.up_proj", :up_weight),
					("mlp.down_proj", :down_weight))
				push!(n, "model.layers.$(i - 1).$(part).weight" => getproperty(l, f))
			end
			push!(n, "model.norm.weight" => network.norm, "lm_head.weight" => network.output_weight)
		end
		read_network = Seshat.paddleocrvl_network(folder)
		full = map((read_network, Seshat.paddleocrvl_float32(read_network))) do network
			parameters = named(network)
			arrays = IdDict{Any, Any}(p => zeros(Float32, size(p)) for (_, p) in parameters)
			loss = Seshat.paddleocrvl_gradient!(Seshat.ParameterGradients(; arrays), network, prompt, image, text)
			worst = maximum(relative(vec(arrays[p]), want["grad.$(n)"].values) for (n, p) in parameters)
			(abs(loss - reference["loss"]) < 1.0e-4, worst < 1.0e-4, length(parameters) == count(startswith("grad."), keys(want)))
		end
		# the image's tokens of the training forward pass as those of reading
		tokens, _ = Seshat.paddleocrvl_image_forward(read_network, image)
		reading = Seshat.paddleocrvl_project(read_network, Seshat.paddleocrvl_encode(read_network, image), 6, 8)
		# peft's adapters on the linear layers of the encoder, the projector and the decoder
		network = Seshat.paddleocrvl_float32(read_network)
		linear = Seshat.paddleocrvl_linear_layers(network)
		adapters = Seshat.lora(linear, [copy(l[2]) for l in linear]; rank = 4, alpha = 8)
		Seshat.read_adapter!(adapters, Seshat.read_adapter(joinpath(folder, "lora"))[2])
		_, lora_want = Seshat.read_safetensors(read(joinpath(folder, "lora", "reference.safetensors")), "reference")
		loss = Seshat.paddleocrvl_gradient!(Seshat.ParameterGradients(; lora = adapters), network, prompt, image, text)
		worst = maximum(relative(vec(permutedims(g)), lora_want["grad." * Seshat.lora_tensor_name(a, part)].values)
			for a in adapters.adapters for (g, part) in ((a.dA, "lora_A"), (a.dB, "lora_B")))
		@test (full, tokens == reading, abs(loss - reference["lora_loss"]) < 1.0e-4, length(adapters.adapters), worst < 1.0e-4) ==
			(((true, true, true), (true, true, true)), true, true, 28, true)
	end

	@testset "PaddleOCR-VL fine-tuned an epoch: with LoRA, only the layers adapted change, its adapter merged again and the model saved give them; every weight of the decoder alone, the encoder kept" begin
		# the tiny PaddleOCR-VL of test/data/paddleocrvl_training, with its tokenizer of bytes, on two lines of random pixels
		folder = joinpath(DATA, "paddleocrvl_training")
		model = load_paddleocr_vl(folder; max_tokens = 6)
		rng = Xoshiro(3)
		lines = [Seshat.TrainingLine(rand(rng, UInt8, 3, 200, 40), text) for text in ("ab", "cd")]
		tuned, report = fine_tune(model, lines; validation = lines, epochs = 1, batch_size = 2, verbose = false, rng = Xoshiro(1))
		old, new = Seshat.paddleocrvl_named_arrays(model.network), Seshat.paddleocrvl_named_arrays(tuned.network)
		adapted = Set(Seshat.paddleocrvl_file_name(a.name) * ".weight" for a in report.lora.adapters)
		widened(x) = Float32.(x)
		changed = Set(name for ((name, a), (_, b)) in zip(old, new) if widened(a) != widened(b))
		# the adapter as peft saves it, merged into the model again; the model saved and read again
		again = load_adapter(model, save_adapter(joinpath(mktempdir(), "adapter"), report.lora))
		merged = maximum(maximum(abs.(widened(a) .- widened(b))) for ((_, a), (_, b)) in zip(new, Seshat.paddleocrvl_named_arrays(again.network)))
		saved = load_paddleocr_vl(save_model(joinpath(mktempdir(), "tuned"), tuned))
		read_back = all(widened(a) == widened(b) for ((_, a), (_, b)) in zip(new, Seshat.paddleocrvl_named_arrays(saved.network)))
		kept = saved.network.embedding isa Matrix{Seshat.BFloat16} && saved.network.vision_layers[1].q_weight isa Matrix{Float32}
		# every weight of the decoder, the encoder and projector kept
		full, _ = fine_tune(model, lines; validation = lines, lora = nothing, encoder = false, epochs = 1, batch_size = 2,
			verbose = false, rng = Xoshiro(1))
		decoder = Set(name for ((name, a), (_, b)) in zip(old, Seshat.paddleocrvl_named_arrays(full.network)) if widened(a) != widened(b))
		@test (length(report.lora.adapters), changed == adapted, merged < 1.0f-6, read_back, kept, saved.metadata["seshat"]["label"],
			all(n -> startswith(n, "model.layers.") || n in ("model.norm.weight", "lm_head.weight"), decoder), length(decoder)) ==
			(28, true, true, true, true, "unknown:fine-tuned", true, 2 * 9 + 2)
	end

	@testset "Devices: the CPU listed first and OpenCL's device on pocl, a device of a package not loaded refused, and a TrOCR network and a PaddleOCR-VL model moved to the arrays of each GPU and back" begin
		# AMDGPU.jl is loaded nowhere the tests run: it has no Apple GPU, and Colab's are NVIDIA's
		errors(f) = try f(); "" catch e; sprint(showerror, e) end
		function leaves(x)
			x isa AbstractArray{<:Number} && return Any[x]
			x isa Union{AbstractArray, Tuple} && return reduce(vcat, map(leaves, collect(x)); init = Any[])
			parentmodule(typeof(x)) === Seshat || return Any[]
			reduce(vcat, (leaves(getfield(x, f)) for f in fieldnames(typeof(x))); init = Any[])
		end
		folder = joinpath(DATA, "paddleocrvl_training")
		vit, paddle = Seshat.trocr_network(joinpath(DATA, "vit_dinov3_gated")), load_model(folder; device = :cpu)
		arrays = gpu_arrays()
		results = map(arrays) do A
			nameof(A) => map((vit, paddle)) do model
				moved = Seshat.Adapt.adapt(A, model)
				back = Seshat.Adapt.adapt(Array, moved)
				on = leaves(moved)
				(any(a -> a isa A, on), typeof(back) == typeof(model),
					all(Array(a) == b for (a, b) in zip(on, leaves(model))), all(a == b for (a, b) in zip(leaves(back), leaves(model))))
			end
		end
		# OpenCL's device on pocl, where OpenCL finds it
		opencl = OPENCL ? only(d for d in Seshat.devices() if d.device === :opencl) : nothing
		moved = Seshat.Adapt.adapt(JLArray, paddle).network
		@test (first(Seshat.devices()).device, !OPENCL || !isempty(opencl.name), !OPENCL || opencl.memory isa Int && opencl.memory > 0, results,
			moved.embedding isa JLArray{Seshat.BFloat16}, !OPENCL || Seshat.Adapt.adapt(CLArray, paddle).network.embedding isa CLArray{Seshat.BFloat16},
			moved.inv_freq isa Vector{Float32}, Seshat.seshat_device(:auto) isa Seshat.CPUDevice, errors(() -> load_model(folder; device = :rocm)),
			errors(() -> Seshat.seshat_device(:tpu)), errors(() -> Seshat.check_device(paddle, (encoder = :cpu,), :reading)),
			errors(() -> fine_tune(paddle, String[]; device = Seshat.MetalDevice()))) ==
			(:cpu, true, true, [nameof(A) => ((true, true, true, true), (true, true, true, true)) for A in arrays], true, true, true, true,
				"ArgumentError: device = :rocm runs on AMDGPU.jl: load it first, with using AMDGPU.",
				"ArgumentError: device is :auto, :cpu, :gpu, :cuda, :rocm, :oneapi, :metal, :opencl, :reactant, not :tpu.",
				"ArgumentError: The components of PaddleOCRVLRecogniser are encoder and decoder: give a device for each, as device = (encoder = :gpu, decoder = :gpu).",
				"ArgumentError: PaddleOCRVLRecogniser is trained only on the CPU in this version of Seshat; use device = :cpu.")
	end

	@testset "Tolerances and transfers: the relative difference of arrays on a GPU's arrays and the CPU's, the CER and the lines changed of a reading against another, and the bytes moved back to the CPU" begin
		# ‖(1, 2, 2, 0, 0, 0) − (1, 2, 3, 0, 0, 0)‖ / ‖(1, 2, 3, 0, 0, 0)‖ = 1 / √14; "abc de" against "abd de", 1 error in 6 characters
		x = (JLArray(Float32[1, 2]), (weight = JLArray(Float32[2 0; 0 0]),))
		reference = (Float32[1, 2], (weight = Float32[3 0; 0 0],))
		vit = Seshat.trocr_network(joinpath(DATA, "vit_dinov3_gated"))
		# x's arrays back on the CPU: 2 + 4 values of Float32, 24 bytes
		Seshat.reset_transfers!()
		host = Seshat.to_host(x)
		@test (Seshat.relative_difference(x, reference), Seshat.relative_difference(Seshat.Adapt.adapt(JLArray, vit), vit),
			Seshat.reading_difference(["abc", "de"], ["abd", "de"]), Seshat.with_exact_arithmetic(() -> 2, Seshat.cpu_device()),
			host, Seshat.transfers().bytes, Seshat.to_device(Seshat.cpu_device(), reference) === reference) ==
			(1 / sqrt(14), 0.0, (cer = 1 / 6, changed = [1]), 2, (Float32[1, 2], (weight = Float32[2 0; 0 0],)), 24, true)
	end

	@testset "Products: a projection by bfloat16 weights in two blocks, its backward pass, the weights' gradient and LoRA's, on a GPU's arrays as on the CPU's" begin
		# weight (2 inputs, 600 outputs), its column j (1, j mod 7), widened in blocks of 512 and 88 outputs; x = [1 2; 3 4],
		# bias j: output j of column c is x[1, c] + (j mod 7) x[2, c] + j
		weight = Seshat.BFloat16.(vcat(ones(1, 600), reshape(mod.(1:600, 7), 1, 600)))
		x, bias = Float32[1 2; 3 4], Float32.(1:600)
		projected = Float32[x[1, c] + mod(j, 7) * x[2, c] + j for j in 1:600, c in 1:2]
		# with an output gradient of ones, the input's is (600, Σ j mod 7 = 85 × 21 + 15 = 1800), added to ones; the weights' is
		# x[i, 1] + x[i, 2] in each column, (3, 7)
		input_gradient, weight_gradient = Float32[601 601; 1801 1801], repeat(Float32[3, 7], 1, 600)
		# LoRA of rank 1, scale 2, on a bfloat16 base [1 0 0; 0 1 0], A = [1 2 3], B = [1, -1]: merged, base + 2 B A; with
		# x = ones(3) and d = (1, 2), u = A x = 6, dB = 2 d u = (12, 24) and dA = 2 (Bᵀ d) xᵀ = 2 × (-1) × ones
		merged, dA, dB = Float32[3 4 6; -2 -3 -6], fill(-2.0f0, 1, 3), reshape(Float32[12, 24], 2, 1)
		results = map([Array; gpu_arrays()]) do A
			w, xs, ds = A(weight), A(x), A(ones(Float32, 600, 2))
			y = Seshat.project_transposed!(A(zeros(Float32, 600, 2)), w, A(bias), xs)
			column = Seshat.project_transposed!(A(zeros(Float32, 600, 1)), w, A(bias), A(x[:, 1:1]))
			dx = Seshat.project_transposed_backward!(A(ones(Float32, 2, 2)), w, ds; add = true)
			g = A(zeros(Float32, 2, 600))
			Seshat.add_projection_gradient!(Seshat.ParameterGradients(arrays = IdDict{Any, Any}(w => g)), w, ds, xs)
			adapter = Seshat.LoRAAdapter("q", A(zeros(Float32, 2, 3)), 1:2, A(Seshat.BFloat16[1 0 0; 0 1 0]), A(Float32[1 2 3]),
				A(reshape(Float32[1, -1], 2, 1)), 2.0f0, A(zeros(Float32, 1, 3)), A(zeros(Float32, 2, 1)), false)
			Seshat.lora_gradient!(Seshat.lora_merge!(adapter), A(reshape(Float32[1, 2], 2, 1)), A(ones(Float32, 3, 1)))
			nameof(A) => (Array(y), Array(column), Array(dx), Array(g), Array(adapter.weight), Array(adapter.dA), Array(adapter.dB))
		end
		@test results == [nameof(A) => (projected, projected[:, 1:1], input_gradient, weight_gradient, merged, dA, dB)
			for A in [Array; gpu_arrays()]]
	end

	@testset "Normalisations: RMS and layer normalisation, forward and backward, on a GPU's arrays as on the CPU's" begin
		# eps 0, weight (1, 2, 3, 4), output gradient of ones. RMS: the columns (1, -1, 1, -1) and (2, 2, 2, 2), of root mean
		# squares 1 and 2; dx = r w - r³ x Σ(w x) / 4, (1.5, 1.5, 3.5, 3.5) and 0.5 w - 0.625 × 2; the weight's, Σ x r
		x, weight = Float32[1 2; -1 2; 1 2; -1 2], Float32[1, 2, 3, 4]
		rms = (Float32[1 1; -2 2; 3 3; -4 4], Float32[1, 0.5], Float32[1.5 -0.75; 1.5 -0.25; 3.5 0.25; 3.5 0.75], Float32[2, 0, 2, 0])
		# layer: the columns (1, 3, 1, 3) and (0, 0, 4, 4), of mean 2 and deviations 1 and 2, normalised (-1, 1, -1, 1) and
		# (-1, -1, 1, 1); bias (0, 0, 0, 1); dx = r (w - mean(w) - normed mean(w normed)), the means 2.5 and (0.5, 1)
		z, bias = Float32[1 0; 3 0; 1 4; 3 4], Float32[0, 0, 0, 1]
		normed = Float32[-1 -1; 1 -1; -1 1; 1 1]
		layer = (Float32[-1 -1; 2 -2; -3 3; 5 5], normed, Float32[1 0.5], Float32[-1 -0.25; -1 0.25; 1 -0.25; 1 0.25],
			Float32[-2, 0, 0, 2], Float32[2, 2, 2, 2])
		results = map([Array; gpu_arrays()]) do A
			dy = A(ones(Float32, 4, 2))
			y, inverse = A(zeros(Float32, 4, 2)), A(zeros(Float32, 2))
			w, gw = A(weight), A(zeros(Float32, 4))
			Seshat.rms_norm_saved!(y, inverse, w, A(x), 0.0f0)
			dx = Seshat.rms_norm_backward!(A(zeros(Float32, 4, 2)), dy, A(x), inverse, w, Seshat.ParameterGradients(arrays = IdDict{Any, Any}(w => gw)))
			norm = Seshat.LayerNorm(A(weight), A(bias), 0)
			out, n, r = Seshat.layer_norm_forward(norm, A(z))
			again = Seshat.layer_norm!(A(zeros(Float32, 4, 2)), norm, A(z))
			lw, lb = A(zeros(Float32, 4)), A(zeros(Float32, 4))
			ldx = Seshat.layer_norm_backward!(A(fill(1.0f0, 4, 2)), dy, n, r, norm,
				Seshat.ParameterGradients(arrays = IdDict{Any, Any}(norm.weight => lw, norm.bias => lb)); add = true)
			g = Seshat.LayerNorm(A(zeros(Float32, 4)), A(zeros(Float32, 4)), 0)
			tdx = Seshat.trocr_norm_backward!(A(zeros(Float32, 4, 2)), g, norm, n, r, dy)
			pdx = Seshat.layer_norm_backward!(Seshat.LayerNorm(A(zeros(Float32, 4)), A(zeros(Float32, 4)), 0), norm, n, r, dy)
			nameof(A) => ((Array(y), Array(inverse), Array(dx), Array(gw)),
				(Array(out), Array(n), Array(r), Array(ldx) .- 1, Array(lw), Array(lb)),
				(Array(again), Array(tdx), Array(g.weight), Array(g.bias), Array(pdx)))
		end
		@test results == [nameof(A) => (rms, layer, (layer[1], layer[4], layer[5], layer[6], layer[4])) for A in [Array; gpu_arrays()]]
	end

	@testset "Activations: GELU of tanh and of erf, quick GELU, SwiGLU and PP-OCR's with a bias, with their derivatives, on a GPU's arrays as on the CPU's, within 1e-5 of Float64's" begin
		# Float64's: the formulas with SpecialFunctions' erf, and the derivatives by central differences
		x, u = Float32[-3, -1, -0.5, 0, 0.5, 1, 3], Float32[2, -1, 0.5, 4, 1, -2, 0.25]
		X, U = Float64.(x), Float64.(u)
		σ(v) = 1 / (1 + exp(-v))
		gelu_tanh(v) = 0.5v * (1 + tanh(sqrt(2 / π) * (v + 0.044715v^3)))
		gelu(v) = 0.5v * (1 + Seshat.SpecialFunctions.erf(v / sqrt(2)))
		quick(v) = v * σ(1.702v)
		silu(v) = v * σ(v)
		hardswish(v) = v * clamp(v + 3, 0, 6) / 6
		derivative(f, v) = (f(v + 1e-6) - f(v - 1e-6)) / 2e-6
		# SwiGLU of the gates x and values u, and with the output's gradient u, its gates' and values' gradients
		expected = (gelu_tanh.(X), gelu.(X), quick.(X), derivative.(gelu_tanh, X) .* U, derivative.(gelu, X) .* U,
			derivative.(quick, X) .* U, silu.(X) .* U, U .* U .* derivative.(silu, X), U .* silu.(X),
			gelu.(X), silu.(X), hardswish.(X), max.(X, 0), gelu.(X), derivative.(gelu, X))
		errors = map([Array; gpu_arrays()]) do A
			y, d = A(x), A(u)
			activated, derivatives = copy(y), similar(y)
			Seshat.gelu_with_derivative!(activated, derivatives)
			got = (Seshat.gelu_tanh!(copy(y)), Seshat.trocr_gelu!(copy(y)), Seshat.activate!(copy(y), :quick_gelu),
				Seshat.activation_backward!(copy(d), y, :gelu_tanh), Seshat.activation_backward!(copy(d), y, :gelu),
				Seshat.activation_backward!(copy(d), y, :quick_gelu), Seshat.swiglu.(y, d), Seshat.swiglu_gradients(d, y, d)...,
				(Seshat.bias_activate!(reshape(y .- 1.0f0, 7, 1), A(ones(Float32, 7)), a) for a in (:gelu, :silu, :hardswish, :relu))...,
				activated, derivatives)
			nameof(A) => maximum(maximum(abs.(vec(Array(a)) .- e)) for (a, e) in zip(got, expected))
		end
		@test all(e < 1e-5 for (_, e) in errors)
	end

	@testset "Positions: rotary positions of the decoder and of DINOv3, and learned positions interpolated, bilinear and bicubic, forward and backward, on a GPU's arrays as on the CPU's" begin
		# rotate_half!, two heads of 4: at the first place the first pair turned by 90° ((a, b) to (-b, a)) and the second
		# by 0°; at the second, by 0° and 180°
		x, cosines, sines = Float32.(reshape(1:16, 8, 2)), Float32[0 1; 1 -1], Float32[1 0; 0 0]
		turned = Float32[-3 9; 2 -10; 1 11; 4 -12; -7 13; 6 -14; 5 15; 8 -16]
		# vit_rotate!, one head of 4, two lines of 3 places, the first the cls token: the first patch's first pair turned by
		# 90°, the rest kept; turned back with `transpose`
		z, cos, sin = Float32.(reshape(1:24, 4, 6)), Float32[0 1; 1 1; 0 1; 1 1], Float32[1 0; 0 0; 1 0; 0 0]
		rotated = copy(z)
		rotated[:, 2], rotated[:, 5] = Float32[-7, 6, 5, 8], Float32[-19, 18, 17, 20]
		# a grid of 2 by 2, (1, 2) over (3, 4), bilinear to 1 row of 4: the rows' mean (2, 3), then (2, 2.25, 2.75, 3), the
		# columns' weights (1, 0), (0.75, 0.25), (0.25, 0.75), (0, 1); its gradient from (1, 2, 3, 4), half to each row,
		# 3.25 / 2 and 6.75 / 2
		grid = reshape(Float32[1, 2, 3, 4], 1, 2, 2)
		bilinear, dgrid = Float32[2 2.25 2.75 3], reshape(Float32[1.625, 3.375, 1.625, 3.375], 1, 2, 2)
		# DINOv2's positions: the cls token's and a square of 2 by 2, bicubic to 3 rows of 4, compared with the CPU's loops
		table, taps = Float32[7 1 2 3 4; -1 0.5 -2 4 1], (Seshat.cubic_taps(2, 3), Seshat.cubic_taps(2, 4))
		position = Seshat.vit_positions!(zeros(Float32, 2, 13), table, taps)
		dposition = Float32.(reshape(1:26, 2, 13))
		dtable = Seshat.vit_positions_backward!(zeros(Float32, 2, 5), dposition, taps)
		results = map([Array; gpu_arrays()]) do A
			half = Array(Seshat.rotate_half!(A(x), A(cosines), A(sines), 4))
			v = Seshat.vit_rotate!(A(z), 1, 2, 3, 1, A(cos), A(sin))
			there = Array(v)
			back = Array(Seshat.vit_rotate!(v, 1, 2, 3, 1, A(cos), A(sin); transpose = true))
			g = Array(Seshat.bilinear_grid(A(grid), 1, 4))
			dg = Array(Seshat.bilinear_grid_backward!(A(zeros(Float32, 1, 2, 2)), A(Float32[1 2 3 4]), 1, 4))
			p = Array(Seshat.vit_positions!(A(zeros(Float32, 2, 13)), A(table), taps))
			dp = Array(Seshat.vit_positions_backward!(A(zeros(Float32, 2, 5)), A(dposition), taps))
			nameof(A) => (half, there, back, g, dg, maximum(abs, p .- position) < 1e-5, maximum(abs, dp .- dtable) < 1e-4)
		end
		@test results == [nameof(A) => (turned, rotated, z, bilinear, dgrid, true, true) for A in [Array; gpu_arrays()]]
	end

	@testset "Attention: grouped-query and TrOCR's, with and without a causal mask, forward and backward, on a GPU's arrays as on the CPU's" begin
		# two heads of 2 sharing one group of keys and values, the queries 0: every score 0, so each query's probabilities
		# are even over the keys it sees, its output their values' mean, (3, 7) of (2, 6) and (4, 8); with the causal mask,
		# the first query sees the first key alone, (2, 6)
		q, k, v = zeros(Float32, 4, 2), Float32[1 0; 0 1], Float32[2 4; 6 8]
		even, causal = repeat(Float32[3, 7], 2, 2), Float32[2 3; 6 7; 2 3; 6 7]
		# backward from an output gradient of ones, each query seeing both keys: dP = vᵀ d is (8, 12) in each column, of
		# mean 10, so dS = P (dP - 10) = (-1, 1); dq = k dS × 2^-0.5, k the identity; dk = q dSᵀ = 0; dv = d Pᵀ, 1 a head,
		# 2 for the group's two heads
		a = Float32(2^-0.5)
		dq, dk, dv = repeat(Float32[-a -a; a a], 2, 1), zeros(Float32, 2, 2), fill(2.0f0, 2, 2)
		# multi-head attention, two heads of 2, each its own keys and values (the same as above): as many groups as heads
		kt, vt = repeat(k, 2, 1), repeat(v, 2, 1)
		results = map([Array; gpu_arrays()]) do A
			forward = Array(Seshat.grouped_attention!(A(zeros(Float32, 4, 2)), A(q), A(k), A(v), 2, 1, 2))
			masked = Array(Seshat.grouped_attention!(A(zeros(Float32, 4, 2)), A(q), A(k), A(v), 2, 1, 2; causal = true, first = 0))
			gq, gk, gv = A(zeros(Float32, 4, 2)), A(zeros(Float32, 2, 2)), A(zeros(Float32, 2, 2))
			Seshat.grouped_attention_backward!(gq, gk, gv, A(ones(Float32, 4, 2)), A(q), A(k), A(v), 2, 1, 2; causal = false)
			scores = A(zeros(Float32, 2, 2))
			trocr = Array(Seshat.grouped_attention!(A(zeros(Float32, 4, 2)), A(q), A(kt), A(vt), 2, 2, 2; scores))
			trocr_masked = Array(Seshat.grouped_attention!(A(zeros(Float32, 4, 2)), A(q), A(kt), A(vt), 2, 2, 2; causal = true, first = 0, scores))
			tq, tk, tv = A(zeros(Float32, 4, 2)), A(zeros(Float32, 4, 2)), A(zeros(Float32, 4, 2))
			Seshat.trocr_attention_backward!(tq, tk, tv, A(ones(Float32, 4, 2)), A(q), A(kt), A(vt), 2, false, scores, A(zeros(Float32, 2, 2)))
			nameof(A) => (forward, masked, Array(gq), Array(gk), Array(gv), trocr, trocr_masked, Array(tq), Array(tk), Array(tv))
		end
		@test results == [nameof(A) => (even, causal, dq, dk, dv, even, causal, dq, zeros(Float32, 4, 2), ones(Float32, 4, 2))
			for A in [Array; gpu_arrays()]]
	end

	@testset "Dropout: SplitMix64's draws, and the masks of Kraken's, TrOCR's and PP-OCR's dropouts the same on a GPU's arrays as on the CPU's, bit for bit" begin
		# SplitMix64 from a state of 0 (Steele, Lea and Flood 2014; Vigna's splitmix64.c): its first two outputs are
		# 0xe220a8397b1dcdaf and 0x6e789e6aa1b965f4, and a draw is their top 24 bits over 2^24
		@test (Seshat.uniform(UInt64(0), 0, 0), Seshat.uniform(0x9e3779b97f4a7c15, 0, 0)) == (0xe220a8 / 2.0f0^24, 0x6e789e / 2.0f0^24)
		seed = 0x0123456789abcdef
		x = reshape(Float32.(1:120), 5, 4, 3, 2)
		by_value, by_channel = Seshat.Dropout(0.3, 1), Seshat.Dropout(0.5, 2)
		# the CPU's masks, by the comprehensions of the Enzyme path and of PP-OCR's neck
		cpu = (Seshat.dropout_mask(by_value, x, seed, 3), Seshat.dropout_mask(by_channel, x, seed, 4), x .* Seshat.dropout_mask(by_value, x, seed, 3),
			x .* Seshat.dropout_mask(by_channel, x, seed, 4), Seshat.neck_dropout(seed, 7, 6, 5))
		results = map([Array; gpu_arrays()]) do A
			trocr = Seshat.trocr_drop!(A(copy(x)), seed, 0.1f0, Seshat.TROCR_SITE)
			nameof(A) => (Array(Seshat.dropout_mask(by_value, A(x), seed, 3)), Array(Seshat.dropout_mask(by_channel, A(x), seed, 4)),
				Array(Seshat.dropout!(A(zeros(Float32, 5, 4, 3, 2)), by_value, A(x), seed, 3)),
				Array(Seshat.dropout!(A(zeros(Float32, 5, 4, 3, 2)), by_channel, A(x), seed, 4)),
				Array(Seshat.dropout_mask!(A(zeros(Float32, 6, 5)), Seshat.PPOCR_DROPOUT, seed, 7)), Array(trocr))
		end
		trocr = Seshat.trocr_drop!(copy(x), seed, 0.1f0, Seshat.TROCR_SITE)
		@test results == [nameof(A) => (cpu..., trocr) for A in [Array; gpu_arrays()]]
		# each mask 0 or 1 / (1 - p), and some values of each dropped and kept
		@test [sort(unique(m)) for m in cpu[[1, 2, 5]]] == [[0, 1 / 0.7f0], [0, 2.0f0], [0, 1 / 0.9f0]]
	end

	@testset "Optimiser, clipping and LoRA: AdamW's, Adam's and Muon's steps, the gradient's norm clipped, LoRA's merge and its adapters' gradients, on a GPU's arrays as on the CPU's" begin
		# AdamW (PyTorch's), a learning rate of 0.1 and a decay of 0.01, from no state: each weight decayed by 0.1 × 0.01
		# of itself and moved by 0.1 against the sign of its gradient, the first moment over the root of the second being
		# g / |g|; Adam, no decay, two steps of the same gradient: 0.2 against its sign
		w, g = Float32[1, -2], Float32[0.5, -4]
		adamw, adam = Float32[0.899, -1.898], Float32[0.8, -1.8]
		# the gradients (3, 0) and (2), the second counted 4 times, of norm √(9 + 4 × 4) = 5, clipped to a norm of 1
		clipped = (Float32[0.6, 0], Float32[0.4])
		# LoRA of rank 1 and a scale of 2 on a layer of 2 outputs and 3 inputs: base + 2 B A
		base, A1, B1 = Float32[1 2 3; 4 5 6], Float32[1 2 3], reshape(Float32[1, -1], 2, 1)
		merged = Float32[3 6 9; 2 1 0]
		# from the weights' gradient G: dB = 2 G Aᵀ, dA = 2 Bᵀ G; from the output's gradient d and the input x:
		# u = A x = -2, dB = 2 d u, dA = 2 (Bᵀ d) xᵀ
		G, d, x = Float32[1 0 1; 0 2 0], reshape(Float32[1, 2], 2, 1), reshape(Float32[1, 0, -1], 3, 1)
		projected, through = (Float32[2 -4 2], reshape(Float32[8, 8], 2, 1)), (Float32[-2 0 2], reshape(Float32[-4, -8], 2, 1))
		bits(x) = reinterpret.(Seshat.BFloat16, UInt16.(reinterpret.(UInt32, x) .>> 16))
		near(a, b) = size(a) == size(b) && maximum(abs.(Array(a) .- b)) < 1.0e-6
		# Muon (Kraken's AdamW+Muon, a weight matrix of the neck) of a 3 × 2 weight, two steps, as on the CPU
		muon_weight, muon_gradient = Float32[1 -1; 0.5 2; -0.25 0], Float32[0.3 -0.2; 0.1 0.4; -0.5 0.6]
		function muon_steps(A)
			v = A(copy(muon_weight))
			state = Seshat.Optimiser(Seshat.KrakenMuon(0.01), [(v, 1)], [:muon])
			foreach(_ -> Seshat.step!(state, [(v, 1)], [A(muon_gradient)]), 1:2)
			Array(v)
		end
		on_cpu = muon_steps(Array)
		results = map([Array; gpu_arrays()]) do A
			v, u = A(copy(w)), A(copy(w))
			Seshat.step!(Seshat.Optimiser(Seshat.Optimisers.AdamW(0.1, (0.9, 0.999), 0.01; couple = true), [(v, 1)]), [(v, 1)], [A(g)])
			state = Seshat.Optimiser(Seshat.Optimisers.Adam(0.1), [(u, 1)])
			foreach(_ -> Seshat.step!(state, [(u, 1)], [A(g)]), 1:2)
			gradients = [A(Float32[3, 0]), A(Float32[2])]
			norm = Seshat.clip!(gradients, [(A(zeros(Float32, 2)), 1), (A(zeros(Float32, 1)), 4)], 1.0)
			adapter(weight, own, transposed) = Seshat.LoRAAdapter("layer", weight, 1:2, own,
				A(A1), A(B1), 2.0f0, A(zeros(Float32, 1, 3)), A(zeros(Float32, 2, 1)), transposed)
			a = Seshat.lora_merge!(adapter(A(zeros(Float32, 2, 3)), A(base), false))
			wide = Seshat.lora_merge!(adapter(A(zeros(Float32, 2, 3)), A(bits(base)), false))
			t = Seshat.lora_merge!(adapter(A(zeros(Float32, 3, 2)), A(permutedims(base)), true))
			Seshat.lora_project!(a, A(G))
			Seshat.lora_gradient!(wide, A(d), A(x))
			nameof(A) => (near(v, adamw), near(u, adam), abs(norm - 5) < 1.0e-6, all(near.(gradients, clipped)), near(a.weight, merged),
				near(wide.weight, merged), near(t.weight, permutedims(merged)), near(a.dA, projected[1]), near(a.dB, projected[2]),
				near(wide.dA, through[1]), near(wide.dB, through[2]), maximum(abs.(muon_steps(A) .- on_cpu)) < 1.0e-5)
		end
		@test results == [nameof(A) => ntuple(_ -> true, 12) for A in [Array; gpu_arrays()]]
	end

	@testset "Images: convolutions, pooling, batch and group normalisation, forward and backward, on a GPU's arrays as on the CPU's" begin
		# the image 1 to 9 (3 by 3, its values along the width first) and a kernel of ones of 2 by 2: each output the sum of
		# its window, (12, 16; 24, 28) by columns; from an output gradient of ones, each weight's gradient the sum of the
		# values it met, the same, and each value's the number of windows it is in, 1 at a corner, 2 at an edge, 4 at
		# the centre; the max pooling of 2 by 2 at stride 1, the windows' last values (5, 6; 8, 9), its gradient on them;
		# the mean pooling, (3, 4; 6, 7)
		x = reshape(Float32.(1:9), 3, 3, 1, 1)
		sums, counts = reshape(Float32[12 24; 16 28], 2, 2, 1, 1), reshape(Float32[1 2 1; 2 4 2; 1 2 1], 3, 3, 1, 1)
		greatest, chosen = reshape(Float32[5 8; 6 9], 2, 2, 1, 1), reshape(Float32[0 0 0; 0 1 1; 0 1 1], 3, 3, 1, 1)
		means = reshape(Float32[3 6; 4 7], 2, 2, 1, 1)
		hand = map([Array; gpu_arrays()]) do A
			y = Seshat.convolution(A(x), A(ones(Float32, 2, 2, 1, 1)))
			dx, dw = Seshat.convolution_backward(A(ones(Float32, 2, 2, 1, 1)), A(x), A(ones(Float32, 2, 2, 1, 1)))
			p = Seshat.max_pool(A(x), (2, 2); stride = (1, 1))
			nameof(A) => (Array(y), Array(dx), Array(dw), Array(p), Array(Seshat.max_pool_backward(A(ones(Float32, 2, 2, 1, 1)), p, A(x), (2, 2); stride = (1, 1))),
				Array(Seshat.mean_pool(A(x), (2, 2); stride = (1, 1))))
		end
		@test hand == [nameof(A) => (sums, counts, sums, greatest, chosen, means) for A in [Array; gpu_arrays()]]
		# against the CPU's, NNlib's and Kraken's: convolutions with padding, strides, groups and a depthwise one, Kraken's
		# blocked convolution with its bias and ReLU, poolings, PP-OCR's batch normalisation, Kraken's group normalisation
		NNlib = Seshat.NNlib
		rng = Xoshiro(3)
		x = randn(rng, Float32, 7, 6, 4, 2)
		cases = [(randn(rng, Float32, 3, 3, 4, 5), (1, 1), 1, 1), (randn(rng, Float32, 3, 2, 4, 3), (2, 1), (1, 1, 0, 1), 1),
			(randn(rng, Float32, 3, 3, 2, 6), (1, 2), (1, 1), 2), (randn(rng, Float32, 3, 3, 1, 4), (1, 1), 1, 4)]
		gradients = [randn(rng, Float32, size(NNlib.conv(x, w; stride, pad, groups, flipped = true))) for (w, stride, pad, groups) in cases]
		bias = randn(rng, Float32, 5)
		layer = Seshat.Convolution(cases[1][1], bias, (1, 1), (1, 1), :relu)
		norm = Seshat.BatchNorm(randn(rng, Float32, 4), rand(rng, Float32, 4) .+ 0.5f0, randn(rng, Float32, 4), randn(rng, Float32, 4), 1.0f-5)
		groupnorm, dy = Seshat.GroupNorm(2, randn(rng, Float32, 4), randn(rng, Float32, 4)), randn(rng, Float32, size(x))
		ny, nmeans, nrstds = Seshat.normalise(groupnorm, x)
		gn = Seshat.GroupNorm(2, zeros(Float32, 4), zeros(Float32, 4))
		ndx = Seshat.layer_backward!(gn, groupnorm, (x, nmeans, nrstds, size(x, 1)), dy, false)
		pooled = NNlib.maxpool(x, (3, 2); stride = (1, 1))
		dpooled = randn(rng, Float32, size(pooled))
		cpu = (map(((w, stride, pad, groups),) -> NNlib.conv(x, w; stride, pad, groups, flipped = true), cases),
			map(((w, stride, pad, groups), g) -> (NNlib.∇conv_data(g, w, NNlib.DenseConvDims(x, w; stride, padding = pad, groups, flipkernel = true)),
				NNlib.∇conv_filter(x, g, NNlib.DenseConvDims(x, w; stride, padding = pad, groups, flipkernel = true))), cases, gradients),
			Seshat.blocked_convolution(layer, x), NNlib.maxpool(x, (2, 2)), pooled, NNlib.∇maxpool(dpooled, pooled, x, NNlib.PoolDims(x, (3, 2); stride = (1, 1))),
			NNlib.meanpool(x, (2, 6)), norm(x), ny, nmeans, nrstds, ndx, gn.weight, gn.bias)
		near(a, b) = size(a) == size(b) && maximum(abs.(Array(a) .- b)) <= 1.0e-5 * max(1, maximum(abs, b))
		results = map([Array; gpu_arrays()]) do A
			ys = map(((w, stride, pad, groups),) -> Seshat.convolution(A(x), A(w); stride, pad, groups), cases)
			backs = map(((w, stride, pad, groups), g) -> Seshat.convolution_backward(A(g), A(x), A(w); stride, pad, groups), cases, gradients)
			p = Seshat.max_pool(A(x), (3, 2); stride = (1, 1))
			y, m, r = Seshat.group_norm(A(x), 2, A(groupnorm.weight), A(groupnorm.bias))
			gx, gw, gb = Seshat.group_norm_backward(A(dy), A(x), m, r, 2, A(groupnorm.weight))
			got = (ys, backs, NNlib.relu.(Seshat.convolution(A(x), A(layer.weight); pad = layer.pad) .+ reshape(A(bias), 1, 1, :, 1)),
				Seshat.max_pool(A(x), (2, 2)), p, Seshat.max_pool_backward(A(dpooled), p, A(x), (3, 2); stride = (1, 1)), Seshat.mean_pool(A(x), (2, 6)),
				Seshat.batch_norm(A(x), A(norm.mean), A(norm.variance), A(norm.weight), A(norm.bias), norm.eps), y, m, r, gx, gw, gb)
			nameof(A) => (all(near.(got[1], cpu[1])), all(near(a[1], b[1]) && near(a[2], b[2]) for (a, b) in zip(got[2], cpu[2])),
				[near(a, b) for (a, b) in zip(got[3:end], cpu[3:end])]...)
		end
		@test results == [nameof(A) => ntuple(_ -> true, 14) for A in [Array; gpu_arrays()]]
	end

	@testset "LoRA on Kraken's segmentation model and on Tesseract: only the weights adapted change, Tesseract's biases kept, and the adapters merged again give them" begin
		page = joinpath(DATA, "page.alto.xml")
		segmenter = new_model(BaselineSegmenter; vgsl = "[1,120,0,3 Cr3,3,8,2,2 Gn4 Lbx8 Lby8]", rng = Xoshiro(2))
		tuned, report = fine_tune(segmenter, [page]; validation = [page], lora = 4, epochs = 1, verbose = false, rng = Xoshiro(1))
		before, after = Seshat.weights(Tuple(segmenter.layers)), Seshat.weights(Tuple(tuned.layers))
		adapted = Set(c.index for c in Seshat.lora_candidates(segmenter, Tuple(segmenter.layers), 4))
		again = load_adapter(segmenter, save_adapter(joinpath(mktempdir(), "adapter"), report.lora))
		blla = (Set(i for i in eachindex(before) if before[i][1] != after[i][1]) == adapted,
			all(first(a) == first(b) for (a, b) in zip(Seshat.weights(Tuple(again.layers)), after)))
		model = load_tesseract("lat")
		tuned, report = fine_tune(model, [page]; validation = [page], lora = 8, epochs = 1, verbose = false, rng = Xoshiro(1))
		names = Set(a.name for a in report.lora.adapters)
		before, after = Seshat.tess_named_weights(only(model.models).network), Seshat.tess_named_weights(only(tuned.models).network)
		kept = all(zip(before, after)) do ((n, w), (_, v))
			n in names ? (w.weights[1:end - 1, :] != v.weights[1:end - 1, :] && w.weights[end, :] == v.weights[end, :]) : w.weights == v.weights
		end
		again = load_adapter(model, save_adapter(joinpath(mktempdir(), "adapter"), report.lora))
		merged = all(a[2].weights == b[2].weights for (a, b) in zip(Seshat.tess_named_weights(only(again.models).network), after))
		@test (blla, length(names), kept, merged) == ((true, true), 16, true, true)
	end

	@testset "the learning rate of each step of Kraken's AdamW+Muon, as its LambdaLR gives it" begin
		# 10 steps, 4 of warmup, down to 1e-6 from 5e-4: the factors of PyTorch's LambdaLR with Kraken's lr_lambda
		cosine = [Seshat.muon_factor(:cosine, 4, 10, 1e-6 / 5e-4, t) for t in 0:9]
		constant = [Seshat.muon_factor(:constant, 4, 10, 1e-6 / 5e-4, t) for t in 0:9]
		@test (round.(cosine; digits = 4), constant) ==
			([0.0, 0.25, 0.5, 0.75, 1.0, 0.9331, 0.7505, 0.501, 0.2515, 0.0689], ones(10))
	end

	@testset "fine_tune reports each epoch, with the model of the best epoch when it is the best so far" begin
		page = joinpath(DATA, "page.alto.xml")
		calls = []
		folder = mktempdir()
		progress = training_progress(folder)
		_, report = fine_tune(load_model(:catmus_medieval), [page]; validation = [page], epochs = 2, batch_size = 2,
			verbose = false, rng = Xoshiro(1), on_epoch = (r, best) -> begin
				progress(r, best)
				push!(calls, (epochs = length(r.epochs), best = r.best, label = best === nothing ? nothing : best.metadata["seshat"]["label"]))
			end)
		progress(report, nothing; state = "finished")
		kept = JSON.parsefile(joinpath(folder, "progress.json"))
		@test (calls[1], length(calls), calls[end].best, calls[end].epochs, kept["state"], kept["best"], length(kept["epochs"]),
				load_model(joinpath(folder, "best.safetensors")).metadata["seshat"]["label"]) ==
			((epochs = 1, best = 1, label = "catmus-medieval-1.6.2:fine-tuned"), 2, report.best, length(report.epochs), "finished",
				report.best, length(report.epochs), "catmus-medieval-1.6.2:fine-tuned")
		# a character CATMuS Medieval has no label for, in a transcription of the page
		written = write_texts(page, joinpath(mktempdir(), "page.alto.xml"), Dict("l1" => "In principio ☙ erat");
			image = joinpath(DATA, "page.png"))
		@test missing_characters(load_model(:catmus_medieval), [written]) == ["☙"]
	end

	@testset "fine_tune on the lines of the pages, cut or drawn as pairs, trains as on the pages themselves" begin
		page = joinpath(DATA, "page.alto.xml")
		model = load_model(:catmus_medieval)
		lines, skipped = Seshat.training_lines(model, [page], Seshat.default_normalisation(model))
		tuned, report = fine_tune(model, [page]; validation = [page], epochs = 1, batch_size = 2, verbose = false, rng = Xoshiro(1))
		tuned_lines, report_lines = fine_tune(model, lines; validation = lines, epochs = 1, batch_size = 2, verbose = false, rng = Xoshiro(1))
		# the transcribed lines of the page drawn as pairs of the page and the line's number
		drawn = draw_lines([page]; validation = 0.5, held_out = 0.0)
		pairs = sort([drawn.training; drawn.validation])
		tuned_pairs, report_pairs = fine_tune(model, pairs; validation = pairs, epochs = 1, batch_size = 2, verbose = false, rng = Xoshiro(1))
		@test ([(line.page, line.line) for line in lines], pairs, report_lines.epochs[1].loss, report_lines.epochs[1].accuracy,
				report_pairs.epochs[1].loss, report_pairs.epochs[1].accuracy, tuned_lines.metadata["seshat"]["training_data"],
				tuned_pairs.metadata["seshat"]["training_data"]) ==
			([(page, k) for k in 1:length(lines)], [(page, k) for k in 1:length(lines)], report.epochs[1].loss,
				report.epochs[1].accuracy, report.epochs[1].loss, report.epochs[1].accuracy, DATA, DATA)
	end

	@testset "fine_tune on tokens separated by spaces, each token one label, and the tokens read joined by a space" begin
		model = load_model(:catmus_medieval)
		texts = Dict("l1" => "clef-G2 note-C4_quarter", "l2" => "note-C4_quarter barline", "l3" => "barline", "l4" => "barline")
		written = write_texts(joinpath(DATA, "page.alto.xml"), joinpath(mktempdir(), "page.alto.xml"), texts;
			image = joinpath(DATA, "page.png"))
		tokens = ["barline", "clef-G2", "note-C4_quarter"]
		tuned, report = fine_tune(model, [written]; validation = [written], separator = " ", resize = :new, epochs = 1,
			batch_size = 2, verbose = false, rng = Xoshiro(1))
		code(token) = findfirst(==(token), tuned.codec) - 1
		read = [Character(t, 0, 0, 1.0f0) for t in ("clef-G2", "note-C4_quarter")]
		saved = load_model(save_model(joinpath(mktempdir(), "tokens.safetensors"), tuned))
		@test (missing_characters(model, [written]; separator = " "), token_separator(model), token_separator(tuned),
				sort(filter(!isempty, tuned.codec)), Seshat.encode(tuned, "clef-G2  note-C4_quarter"), transcription(tuned, read),
				transcription(read), token_separator(saved), report.added_characters, length(report.epochs)) ==
			(tokens, nothing, " ", tokens, [code("clef-G2"), code("note-C4_quarter")], "clef-G2 note-C4_quarter",
				"clef-G2note-C4_quarter", " ", ["clef-G2", "note-C4_quarter", "barline"], 1)
		@test_throws ArgumentError Seshat.encode(tuned, "clef-F4")
		@test_throws ArgumentError with_token_separator(DrawnRecogniser(), " ")
	end

	@testset "fine_tune on lines whose images are prepared batch by batch trains as on lines prepared at once, and leaves out a line that cannot be prepared" begin
		model = new_model(LineRecogniser, ["a", "b"]; vgsl = "[1,16,0,1 Cr3,3,8 Mp2,2 S1(1x0)1,3 Lbx16]", separator = " ", rng = Xoshiro(1))
		draw = Xoshiro(2)
		images = [rand(draw, UInt8, 40, 16) for _ in 1:7]
		texts = ["a b", "b", "a", "b a", "a a", "b", "a"]
		at_once = [TrainingLine(image, text) for (image, text) in zip(images[1:6], texts[1:6])]
		prepared = Threads.Atomic{Int}(0)
		by_batch = [TrainingLine(PendingImage(() -> (Threads.atomic_add!(prepared, 1); k == 7 ? nothing : images[k])), texts[k]) for k in 1:7]
		train(lines, validation) = fine_tune(model, lines; validation, epochs = 2, batch_size = 2, verbose = false, rng = Xoshiro(3))
		tuned, report = train(at_once[1:4], at_once[5:6])
		pending, pending_report = train(by_batch[[1, 2, 7, 3, 4]], by_batch[5:6])
		scores(r) = [(e.loss, e.accuracy) for e in r.epochs]
		# each image prepared once to check it, then at each epoch, for training and validation, and once for the metadata
		@test (pending.layers[1].weight == tuned.layers[1].weight, scores(pending_report) == scores(report),
				pending_report.training_lines, pending_report.skipped_lines, prepared[]) == (true, true, 4, 1, 7 + 2 * 6 + 1)
	end

	@testset "the memory a model takes to train, as training_memory estimates it, whether a computer holds it, and advice with a reason for each piece" begin
		# 10,675 weights: the convolution's 8 × 1 × 3 × 3 and 8 biases; each direction of the LSTM, 64 inputs (8 rows of 8
		# channels) and 16 cells, 64 × 64, 64 × 16 and two biases of 64; the output layer's 3 × 32 and 3. Adapters of rank
		# 2: 2 × (8 + 9) beside the convolution, 2 × (64 + 64) and 2 × (64 + 16) in each direction, none beside the output
		model = new_model(LineRecogniser, ["a", "b"]; vgsl = "[1,16,0,1 Cr3,3,8 Mp2,2 S1(1x0)1,3 Lbx16]", rng = Xoshiro(1))
		lines = [TrainingLine(zeros(UInt8, 40, 16), "a"), TrainingLine(PendingImage(() -> zeros(UInt8, 40, 16)), "b")]
		e = training_memory(model; lora = 2, lines)
		weights, adapters = 80 + 2 * (4096 + 1024 + 128) + 99, 34 + 2 * (256 + 160)
		@test (e.weights, e.adapters, e.model, e.full, e.lora, e.lines) == (weights, adapters, 4weights, 16weights, 4weights + 16adapters, 2 * 640)
		machine(memory) = Hardware("Test system", :aarch64, "Test processor", 8, Pair{String, Int}[], 2, memory, memory ÷ 8, "Accelerate", false, nothing,
			NamedTuple[(device = :cpu, name = "Test processor", memory = memory)])
		small, large = machine(2 * (4weights + 4weights + 16adapters)), machine(2 * (4weights + 16weights))
		@test ([machine_fits(model; task, lora, hardware) for hardware in (small, large) for (task, lora) in ((:reading, nothing), (:training, nothing), (:training, 2))],
				[a.topic for a in hardware_advice(large; model, lora = 2, lines)],
				[first(split(a.advice, ':')) for a in hardware_advice(small; model, lora = 2)[[1, 3, 5]]]) ==
			([true, false, true, true, true, true], ["Threads", "Matrix library", "Available memory", "GPU", "Training", "Preparing lines"],
				["Start Julia with all 8 cores, `julia -t auto`", "0 MB of 0 GB is available", "Train this LineRecogniser with LoRA of rank 2"])
	end

	@testset "models of Kraken's format with random weights, drawn as Kraken draws a new recognition model and PyTorch a new segmentation model" begin
		page = joinpath(DATA, "page.alto.xml")
		I = Seshat.LinearAlgebra.I
		orthogonal(w) = maximum(abs, (size(w, 1) <= size(w, 2) ? w * transpose(w) : transpose(w) * w) - I) < 1e-5
		model = new_model(LineRecogniser, "In principio"; rng = Xoshiro(1))
		lstms = filter(l -> l isa Seshat.BidirectionalLSTM, model.layers)
		convolutions = filter(l -> l isa Seshat.Convolution, model.layers)
		ih, hh = model.biases["nn.L_12.layer.bias_ih_l0"]
		output = model.layers[end]
		saved = load_model(save_model(joinpath(mktempdir(), "new.safetensors"), model))
		tuned, report = fine_tune(model, [page]; validation = [page], resize = :new, epochs = 1, batch_size = 2, verbose = false, rng = Xoshiro(1))
		tokens = new_model(LineRecogniser, ["clef-G2", "barline", "clef-G2"]; separator = " ", rng = Xoshiro(1))
		@test (model.codec, last(split(model.vgsl, ' ')), all(maximum(abs, c.weight) <= 0.1 && maximum(abs, c.bias) <= 0.1 for c in convolutions),
				all(orthogonal(w) for l in lstms for d in (l.forward, l.backward) for w in (d.input, d.recurrent)),
				all(==(1), ih[201:400]), all(==(1), hh[201:400]), maximum(abs, vcat(ih[1:200], ih[401:800])) <= 1 / sqrt(200),
				all(iszero, output.bias), maximum(abs, output.weight) <= sqrt(6 / (400 + 9)),
				new_model(LineRecogniser, "In principio"; rng = Xoshiro(1)).layers[1].weight == convolutions[1].weight,
				saved.codec == model.codec && all(a.weight == b.weight for (a, b) in zip(saved.layers, model.layers) if hasproperty(a, :weight)),
				length(report.epochs), sort(report.added_characters), tokens.codec, token_separator(tokens)) ==
			(["", "I", "n", " ", "p", "r", "i", "c", "o"], "O1c9]", true, true, true, true, true, true, true, true, true, 1,
				["a", "b", "d", "e", "m", "s", "t", "u", "v"], ["", "clef-G2", "barline"], " ")
		# a small segmentation network, its classes those of the page's lines, trained one epoch
		segmenter = new_model(BaselineSegmenter; vgsl = "[1,120,0,3 Cr3,3,8,2,2 Gn4 Lbx8 Lby8]", rng = Xoshiro(2))
		norm = segmenter.layers[2]
		reloaded = load_segmenter(save_model(joinpath(mktempdir(), "new.safetensors"), segmenter))
		_, layout = fine_tune(segmenter, [page]; validation = [page], epochs = 1, verbose = false, rng = Xoshiro(1))
		@test (segmenter.class_mapping, segmenter.vgsl, maximum(abs, segmenter.layers[1].weight) <= 1 / sqrt(27),
				(all(==(1), norm.weight), all(iszero, norm.bias)), reloaded.class_mapping == segmenter.class_mapping,
				reloaded.layers[1].weight == segmenter.layers[1].weight, length(layout.epochs)) ==
			(Dict("aux" => Dict("_start_separator" => 0, "_end_separator" => 1), "baselines" => Dict("default" => 2),
				"regions" => Dict{String, Int}()), "[1,120,0,3 Cr3,3,8,2,2 Gn4 Lbx8 Lby8 O2l3]", true, (true, true), true, true, 1)
		@test_throws ArgumentError new_model(LineRecogniser, ["a", ""])
		@test_throws ArgumentError new_model(BaselineSegmenter; baselines = String[])
	end

	@testset "a PyLaia model with random weights, of pylaia-htr-create-model's settings, drawn as PyTorch draws them" begin
		page = joinpath(DATA, "page.alto.xml")
		model = new_model(PyLaiaRecogniser, "In principio"; rng = Xoshiro(1))
		convolutions = filter(l -> l isa Seshat.PyLaiaConvolution, model.network)
		lstms = filter(l -> l isa Seshat.BidirectionalLSTM, model.network)
		output = model.network[end]
		saved = load_model(save_model(joinpath(mktempdir(), "laia"), model))
		_, report = fine_tune(model, [page]; validation = [page], resize = :new, epochs = 1, verbose = false, rng = Xoshiro(1))
		normalised = new_model(PyLaiaRecogniser, "abc"; settings = Dict("cnn_batchnorm" => fill(true, 4), "rnn_units" => 64,
			"cnn_activation" => "ReLU"), height = 64, rng = Xoshiro(1))
		norm = normalised.network[1].norm
		@test (model.codec, model.height, [size(c.weight, 4) for c in convolutions], length(lstms),
				all(maximum(abs, c.weight) <= 1 / sqrt(9 * size(c.weight, 3)) && maximum(abs, c.bias) <= 1 / sqrt(9 * size(c.weight, 3)) for c in convolutions),
				all(maximum(abs, w) <= 1 / sqrt(256) for l in lstms for d in (l.forward, l.backward) for w in (d.input, d.recurrent)),
				maximum(abs, output.weight) <= 1 / sqrt(512), saved.settings == model.settings,
				all(a.weight == b.weight for (a, b) in zip(saved.network, model.network) if hasproperty(a, :weight)), length(report.epochs),
				normalised.height, normalised.network[1].activation, (norm.weight, norm.bias, norm.mean, norm.variance) == (ones(Float32, 16),
					zeros(Float32, 16), zeros(Float32, 16), ones(Float32, 16)), size(normalised.network[end].weight)) ==
			(["", "I", "n", " ", "p", "r", "i", "c", "o"], 0, [16, 16, 32, 32], 3, true, true, true, true, true, 1, 64, :relu, true, (4, 128))
		@test_throws ArgumentError new_model(PyLaiaRecogniser, "abc"; settings = Dict("cnn_layers" => 2))
	end

	@testset "a model of Tesseract with random weights, as Tesseract 5.1.0's lstmtraining makes one from nothing, read by Tesseract" begin
		# the recogniser of the characters and recoder of the model, as LSTMTrainer::InitCharSet and InitNetwork build it
		# with lstmtraining's defaults, its weights drawn by Julia's generator from the seed, uniformly within Tesseract's
		# --weight_range of 0.1: the same bytes from the same seed and others from another, and each model, saved as a
		# .traineddata file, loaded and run by Tesseract 5.1.0 itself on the two lines of tesseract_print.png
		characters = "In principio erat verbum, et verbum erat apud Deum. ÆæœŒſ"
		specs = [Seshat.TESSERACT_SPEC, "[1,48,0,1 Ct3,3,16 Mp3,3 Lfys48 Lbx96 S1,2 Lrx64 O1c###]",
			"[1,32,0,1 Cr3,3,8 Ct1,1,8 Mp2,2 Lbx16 Lbys16 Lfx32 O1c###]", "[1,16,0,1 Cs5,3,8 Mp2,2 Lfx16 O1c###]"]
		models = [new_model(TesseractRecogniser, characters; spec) for spec in specs]
		bytes(m) = Seshat.tess_model_bytes(only(m.models))
		again = new_model(TesseractRecogniser, characters; spec = specs[4])
		other = new_model(TesseractRecogniser, characters; spec = specs[4], seed = 2)
		within = all(maximum(abs, w.weights) <= 0.1 for m in models for (_, w) in Seshat.tess_named_weights(only(m.models).network))
		Seshat.require_tesseract()
		image = read_image(joinpath(DATA, "tesseract_print.png"))
		lines = [TextLine("l1", [(68, 119), (834, 119)], [(68, 86), (834, 86), (834, 119), (68, 119)], ""),
			TextLine("l2", [(68, 186), (718, 186)], [(68, 153), (718, 153), (718, 186), (68, 186)], "")]
		read_by_tesseract = map(models) do m
			saved = save_model(joinpath(mktempdir(), "new.traineddata"), m)
			greys = [Seshat.line_image(m, Seshat.line_cut(m, image, line)) for line in lines]
			length(Base.invokelatest(Seshat.tesseract_reference, dirname(saved), "new", greys))
		end
		page = joinpath(DATA, "page.alto.xml")
		saved = load_tesseract(save_model(joinpath(mktempdir(), "new.traineddata"), models[4]))
		_, report = fine_tune(models[4], [page]; validation = [page], resize = :union, epochs = 1, verbose = false)
		@test (bytes(again) == bytes(models[4]), bytes(other) != bytes(models[4]), within, read_by_tesseract, only(models[1].models).spec,
				Seshat.tess_model_bytes(only(saved.models)) == Seshat.tess_model_bytes(only(models[4].models)), length(report.epochs)) ==
			(true, true, true, [2, 2, 2, 2], "[1,36,0,1 Ct3,3,16 Mp3,3 Lfys48 Lfx96 Lrx96 Lfx192 O1c26]", true, 1)
		@test_throws ArgumentError new_model(TesseractRecogniser, "abc"; spec = "[1,36,0,1 L2xy16 O1c###]")
	end

	@testset "a PP-OCRv6 model with random weights, its network Kraken's and its weights as Kraken's modules set them" begin
		page = joinpath(DATA, "page.alto.xml")
		medium = new_model(PPOCRRecogniser, "In principio"; rng = Xoshiro(1))
		published = load_model(:ppocr_medium)
		model = new_model(PPOCRRecogniser, "In principio"; variant = "small", rng = Xoshiro(1))
		deviation(w) = sqrt(sum(abs2, w) / length(w))
		saved = load_model(save_model(joinpath(mktempdir(), "new.safetensors"), model))
		_, report = fine_tune(model, [page]; validation = [page], resize = :new, epochs = 1, batch_size = 2, verbose = false, rng = Xoshiro(1))
		# the first two blocks of the small backbone are residual, the fourth is not
		@test ([(t.name, t.shape) for t in medium.tensors[1:end - 2]] == [(t.name, t.shape) for t in published.tensors[1:end - 2]],
				size(medium.head_weight), model.codec, unique(model.blocks[1].compress.norm.weight), unique(model.blocks[4].compress.norm.weight),
				unique(model.head_bias), isapprox(deviation(model.head_weight), 0.02; rtol = 0.1),
				isapprox(deviation(model.stem.stem1.weight), sqrt(2 / (48 * 9)); rtol = 0.1), saved.metadata["variant"],
				saved.head_weight == model.head_weight, length(report.epochs)) ==
			(true, (9, 192), ["", "I", "n", " ", "p", "r", "i", "c", "o"], [0.0f0], [1.0f0], [0.0f0], true, true, "small", true, 1)
		@test_throws ArgumentError new_model(PPOCRRecogniser, "abc"; variant = "tiny")
	end

	@testset "a TrOCR model with random weights, of TrOCR Medieval Base's configuration and tokens, drawn as transformers draws them" begin
		# a model of 1.3 GB, written to a folder; the configuration, tokenizer and header of the weights read from the
		# installed TrOCR Medieval Base or from where it was published
		page = joinpath(DATA, "page.alto.xml")
		folder = joinpath(mktempdir(), "trocr")
		model = new_model(TrOCRRecogniser, folder; rng = Xoshiro(1))
		n = model.network
		deviation(w) = sqrt(sum(abs2, w) / length(w))
		files = sort(readdir(folder))
		# the embedding of the padding token (1, the second column) is 0
		made = (length(model.tokens), n.start, n.eos, n.pad, all(iszero, n.embedding[:, 2]), count(iszero, n.embedding),
			isapprox(deviation(n.cls), 0.02; rtol = 0.15), isapprox(deviation(n.patch_weight), 0.02; rtol = 0.05),
			isapprox(deviation(n.output_weight), 0.02; rtol = 0.05), unique(n.norm.weight), unique(n.norm.bias), unique(n.patch_bias),
			unique(n.layers[1].self_norm.weight), unique(n.layers[1].fc1_bias), model.metadata["seshat"]["label"], files, model.decoding)
		# each model let go once its values are taken, so that no more than three are held at once, within the memory of
		# GitHub's runners of 16 GB
		# a model of another folder already made is refused
		@test_throws ArgumentError new_model(TrOCRRecogniser, folder)
		# and its folder deleted, as those of the models below once they are read, so that the runner's disk keeps room
		model = n = nothing
		rm(dirname(folder); recursive = true)
		GC.gc()
		# a model of tokens trained on the page's lines, twice from the same seed, trained one epoch and saved
		trained = new_model(TrOCRRecogniser, joinpath(mktempdir(), "trocr"); tokens = [page], vocabulary = 300, rng = Xoshiro(1))
		again = new_model(TrOCRRecogniser, joinpath(mktempdir(), "trocr"); tokens = [page], vocabulary = 300, rng = Xoshiro(1))
		same_seed = again.network.embedding == trained.network.embedding && again.network.patch_weight == trained.network.patch_weight
		rm(dirname(again.folder); recursive = true)
		again = nothing
		GC.gc()
		tokenizer = Seshat.trocr_tokenizer(joinpath(trained.folder, "tokenizer.json"))
		lines = [line.text for line in read_page(page).lines]
		function written(ids)
			output = zeros(Float32, length(trained.network.output_bias), length(ids))
			foreach(((k, i),) -> output[i + 1, k] = 1, enumerate(ids))
			join(c.text for c in Seshat.decode(trained, output))
		end
		tuned, report = fine_tune(trained, [page]; validation = [page], epochs = 1, batch_size = 2, verbose = false, rng = Xoshiro(1))
		saved = load_trocr(save_model(joinpath(mktempdir(), "tuned"), tuned))
		@test (made..., length(trained.tokens) == size(trained.network.embedding, 2) <= 300, size(trained.network.embedding, 1),
				all(iszero, trained.network.embedding[:, 2]), trained.decoding, sort(readdir(trained.folder)),
				[written(Seshat.encode(tokenizer, line)) for line in lines] == lines, same_seed,
				length(report.epochs), saved.network.output_weight == tuned.network.output_weight, saved.decoding) ==
			(50265, 2, 2, 1, true, 1024, true, true, true, [1.0f0], [0.0f0], [0.0f0], [1.0f0], [0.0f0], "new",
				["NOTICE.md", "config.json", "model.safetensors", "tokenizer.json"], (metaspace = false, clean_up = true), true, 1024, true,
				(metaspace = false, clean_up = false), ["NOTICE.md", "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"],
				true, true, 1, true, (metaspace = false, clean_up = false))
		foreach(m -> rm(dirname(m.folder); recursive = true), (trained, saved))
		# a base of a DINOv2 encoder and a RoBERTa decoder is refused
		@test_throws ArgumentError new_model(TrOCRRecogniser, joinpath(mktempdir(), "trocr"); base = :cyrillic_large)
		@test_throws ArgumentError new_model(TrOCRRecogniser, joinpath(mktempdir(), "trocr"); base = :ppocr_medium)
		@test_throws ArgumentError new_model(TrOCRRecogniser, joinpath(mktempdir(), "trocr"); tokens = :english)
		@test_throws ArgumentError new_model(TrOCRRecogniser, joinpath(mktempdir(), "trocr"); tokens = [page], vocabulary = 100)
	end

	@testset "a Vision Transformer of DINOv2 with registers, its output, loss and gradients as transformers computes them" begin
		# test/data/vit_registers: a VisionEncoderDecoderModel of random weights made by transformers 5.27.1, of DINOv2 with
		# registers (SwiGLU, LayerScale, biases of its queries, keys and values, 3 register tokens, its positions of 5 by 5
		# patches interpolated with antialiasing to 3 by 7) and TrOCR's decoder; the encoder's output, the loss and the
		# gradient of each of its 74 weights by transformers and PyTorch 2.14.0 on two random images, dropout off
		# (~/Documents/KrakenPY/reference/vit/make_fixture.py)
		folder = joinpath(DATA, "vit_registers")
		n = Seshat.trocr_network(folder)
		_, r = Seshat.read_safetensors(read(joinpath(folder, "reference.safetensors")), "reference")
		reference = JSON.parsefile(joinpath(folder, "reference.json"))
		pixels = reshape(r["pixels"].values, 98, 42, 3, 2)
		images = [pixels[:, :, :, l] for l in 1:2]
		labels = [Int.(l) for l in reference["labels"]]
		tokens = sum(length, labels)
		encoded = cat(Seshat.trocr_encode(n, images)...; dims = 3)
		g = Seshat.trocr_gradient_buffer(n)
		loss = Seshat.trocr_gradient!(g, n, images, labels; scale = 1 / tokens)
		# the difference of each gradient, the norm of its difference over the norm of transformers', its own 0 for the
		# biases of the keys, whose gradient is 0
		norm = Seshat.LinearAlgebra.norm
		differences = map(Seshat.trocr_named_parameters(g)) do p
			want = r["grad." * p.name].values
			p.name => norm(vec(p.transposed ? permutedims(p.array) : p.array) .- want) / (norm(want) + 1.0f-3)
		end
		# the shapes of the encoder's tensors, its SwiGLU layers and registers among them, as Seshat checks a model
		shapes = Seshat.trocr_expected(n, 20, 20)
		@test (maximum(abs, encoded .- reshape(r["encoded"].values, 24, 25, 2)) < 1.0e-5, abs(loss / tokens - reference["loss"]) < 1.0e-5,
			filter(d -> d.second > 1.0e-4, differences), length(differences), [t.name for t in n.tensors if startswith(t.name, "encoder.") && get(shapes, t.name, nothing) != t.shape]) ==
			(true, true, Pair{String, Float32}[], 74, String[])
	end

	@testset "a Vision Transformer of DINOv3, its rotary positions, output, loss and gradients as transformers computes them" begin
		# test/data/vit_dinov3_gelu and vit_dinov3_gated: VisionEncoderDecoderModels of random weights made by transformers
		# 5.27.1, of DINOv3 (rotary positions of 3 by 7 patches, LayerScale, biases of its queries and values, 2 register
		# tokens), its feed-forward layer of GELU in one and gated SiLU in the other, and TrOCR's decoder; the encoder's
		# output, the loss and the gradient of each of their weights by transformers and PyTorch 2.14.0 on two random
		# images, dropout off (~/Documents/KrakenPY/reference/vit/make_dinov3_fixture.py)
		norm = Seshat.LinearAlgebra.norm
		results = map(("vit_dinov3_gelu", "vit_dinov3_gated")) do name
			folder = joinpath(DATA, name)
			n = Seshat.trocr_network(folder)
			_, r = Seshat.read_safetensors(read(joinpath(folder, "reference.safetensors")), "reference")
			reference = JSON.parsefile(joinpath(folder, "reference.json"))
			pixels = reshape(r["pixels"].values, 112, 48, 3, 2)
			images = [pixels[:, :, :, l] for l in 1:2]
			labels = [Int.(l) for l in reference["labels"]]
			tokens = sum(length, labels)
			encoded = cat(Seshat.trocr_encode(n, images)...; dims = 3)
			g = Seshat.trocr_gradient_buffer(n)
			loss = Seshat.trocr_gradient!(g, n, images, labels; scale = 1 / tokens)
			differences = map(Seshat.trocr_named_parameters(g)) do p
				want = r["grad." * p.name].values
				p.name => norm(vec(p.transposed ? permutedims(p.array) : p.array) .- want) / (norm(want) + 1.0f-3)
			end
			# in training, the positions shifted, jittered and rescaled at random, as transformers does
			shifted = Seshat.trocr_gradient!(Seshat.trocr_gradient_buffer(n), n, images, labels; scale = 1 / tokens, seed = UInt64(3), dropout = 0)
			shapes = Seshat.trocr_expected(n, 20, 20)
			(maximum(abs, encoded .- reshape(r["encoded"].values, 32, 24, 2)) < 1.0e-5, abs(loss / tokens - reference["loss"]) < 1.0e-5,
				filter(d -> d.second > 1.0e-4, differences), length(differences), isfinite(shifted) && shifted != loss,
				[t.name for t in n.tensors if startswith(t.name, "encoder.") && get(shapes, t.name, nothing) != t.shape])
		end
		@test results == ((true, true, Pair{String, Float32}[], 71, true, String[]), (true, true, Pair{String, Float32}[], 75, true, String[]))
	end

	@testset "Vision Transformers on a GPU: DINOv2 with registers and DINOv3 of GELU and of gated SiLU, their encoders' output as transformers computes it, on a GPU's arrays as on the CPU's" begin
		# the networks and images of the tests above, the networks moved to each array's kind, the images given on the CPU
		# and on the device
		results = map([Array; gpu_arrays()]) do A
			nameof(A) => map((("vit_registers", (98, 42), 25), ("vit_dinov3_gelu", (112, 48), 24), ("vit_dinov3_gated", (112, 48), 24))) do (name, size, places)
				folder = joinpath(DATA, name)
				n = Seshat.Adapt.adapt(A, Seshat.trocr_network(folder))
				_, r = Seshat.read_safetensors(read(joinpath(folder, "reference.safetensors")), "reference")
				pixels = reshape(r["pixels"].values, size..., 3, 2)
				want = reshape(r["encoded"].values, :, places, 2)
				map((identity, A)) do place
					encoded = cat(Array.(Seshat.trocr_encode(n, [place(pixels[:, :, :, l]) for l in 1:2]))...; dims = 3)
					maximum(abs, encoded .- want) < 1.0e-5
				end
			end
		end
		@test results == [nameof(A) => ((true, true), (true, true), (true, true)) for A in [Array; gpu_arrays()]]
	end

	@testset "TrOCR's decoder on a GPU: its loss a token at a time, keys and values cached, as transformers computes it, and the texts of its beam search, on a GPU's arrays as on the CPU's" begin
		# the networks, images and labels of the tests of DINOv2 and DINOv3 above: the decoder given the tokens before each
		# label a step at a time, the keys and values of the tokens and of the image cached on the device, room for 2
		# tokens at first; the mean of the labels' cross-entropy is transformers' loss. The texts of a beam search of 3
		# beams and of 1, against the CPU's
		generation = (beams = 3, length_penalty = 2.0, no_repeat = 3, max_length = 6, early_stopping = true)
		cases = (("vit_registers", (98, 42)), ("vit_dinov3_gelu", (112, 48)), ("vit_dinov3_gated", (112, 48)))
		function decoded(A)
			map(cases) do (name, size)
				folder = joinpath(DATA, name)
				network = Seshat.trocr_network(folder)
				n = Seshat.Adapt.adapt(A, network)
				_, r = Seshat.read_safetensors(read(joinpath(folder, "reference.safetensors")), "reference")
				reference = JSON.parsefile(joinpath(folder, "reference.json"))
				pixels = reshape(r["pixels"].values, size..., 3, 2)
				encoded = Seshat.trocr_encode(n, [pixels[:, :, :, l] for l in 1:2])
				loss, tokens = 0.0, 0
				for (e, labels) in zip(encoded, reference["labels"])
					taught = Seshat.trocr_teacher(network, Int.(labels))
					cache = Seshat.TrOCRCache(n, e, 2, 1)
					for (position, (input, target)) in enumerate(zip(taught.inputs, taught.targets))
						logits = Float64.(vec(Array(Seshat.trocr_step!(cache, n, [input], position - 1))))
						m = maximum(logits)
						loss += m + log(sum(exp.(logits .- m))) - logits[target + 1]
						tokens += 1
					end
				end
				texts = [Seshat.trocr_generate_lines(n, encoded, g) for g in (generation, merge(generation, (beams = 1,)))]
				abs(loss / tokens - reference["loss"]) < 1.0e-5, [[t for (t, _) in lines] for lines in texts], [[p for (_, p) in lines] for lines in texts]
			end
		end
		cpu = decoded(Array)
		results = map([Array; gpu_arrays()]) do A
			nameof(A) => map(decoded(A), cpu) do (close, tokens, logp), (_, want, want_logp)
				(close, tokens == want, maximum(abs, reduce(vcat, reduce(vcat, logp)) .- reduce(vcat, reduce(vcat, want_logp))) < 1.0e-4)
			end
		end
		@test results == [nameof(A) => ntuple(_ -> (true, true, true), 3) for A in [Array; gpu_arrays()]]
	end

	@testset "Fixed shapes on a GPU: groups padded, a cache of fixed size its places not written hidden, and TrOCR's lines read two at a time, on a GPU's arrays as on the CPU's" begin
		# a group of 2 padded to 4; queries of 0 seeing the cache's keys equally, its values 2, 6 and 100 in its three
		# places: with 2 places written, the mean of the first two, 4; with 3, 36, within 1e-5
		attention = first(Seshat.trocr_network(joinpath(DATA, "vit_registers")).layers).self_attention
		width = attention.heads * 4
		v = repeat(Float32[2 6 100], width)
		# three lines of the network of the DINOv2 test, read two at a time: on a device the second group padded with a
		# blank image, every step of the decoder of both lines, their caches of all of max_length's places
		network = Seshat.trocr_network(joinpath(DATA, "vit_registers"))
		generation = (beams = 3, length_penalty = 2.0, no_repeat = 3, max_length = 6, early_stopping = true)
		inputs = [Float32.(rand(Xoshiro(l), 0:255, 3, 60, 30)) for l in 1:3]
		cpu = Seshat.trocr_read_lines(network, generation, inputs; together = 2)
		results = map([Array; gpu_arrays()]) do A
			heads(written) = Array(Seshat.grouped_attention!(A(zeros(Float32, width, 1)), A(zeros(Float32, width, 1)),
				A(randn(Xoshiro(1), Float32, width, 3)), A(v), attention.heads, attention.heads, 4; causal = written < 3, first = written - 1))
			Seshat.reset_transfers!()
			read = Seshat.trocr_read_lines(Seshat.Adapt.adapt(A, network), generation, inputs; together = 2)
			nameof(A) => (Seshat.padded_group([1, 2], 4, 0), maximum(abs, heads(2) .- 4) < 1.0e-5 * 4, maximum(abs, heads(3) .- 36) < 1.0e-5 * 36, length(read),
				[[argmax(c) for c in eachcol(o)] for o in read] == [[argmax(c) for c in eachcol(o)] for o in cpu],
				maximum(maximum(abs, a .- b) for (a, b) in zip(read, cpu)) < 1.0e-4, (Seshat.transfers().bytes > 0) == (A !== Array))
		end
		@test results == [nameof(A) => ([1, 2, 0, 0], true, true, 3, true, true, true)
			for A in [Array; gpu_arrays()]]
	end

	@testset "Device settings: every choice of DeviceTuning the same output on a GPU's arrays as the CPU's, and the settings changed for a session, for one computation and back" begin
		# the defaults, those of Metal for every kind of device; a setting changed for the session, another for one
		# computation and put back after it, and the defaults again; an unknown setting, choice and kind of device refused
		defaults = Seshat.device_tuning(:cuda)
		session = Seshat.set_device_tuning!(:cuda; lstm_step = :fused).lstm_step
		inside = Seshat.with_device_tuning(() -> Seshat.device_tuning(:cuda).decoder_room, :cuda; decoder_room = 4)
		after = Seshat.device_tuning(:cuda)
		Seshat.reset_device_tuning!(:cuda)
		@test (defaults == Seshat.DeviceTuning(), session, inside, after.lstm_step, after.decoder_room, Seshat.device_tuning(:cuda) == defaults) ==
			(true, :fused, 4, :fused, 32, true)
		@test_throws ArgumentError Seshat.set_device_tuning!(:cuda; lstm = :fused)
		@test_throws ArgumentError Seshat.DeviceTuning(lstm_step = :kernel)
		@test_throws ArgumentError Seshat.device_tuning(:tpu)
		# with each choice: convolutions, one dense and one depthwise, against NNlib's; a bidirectional LSTM over the
		# columns and the rows of two images and over sequences of their own lengths, against the CPU's; and TrOCR's
		# three lines of the test above read two at a time, a cache of 2 places growing 3 times over with decoder_room
		rng = Xoshiro(5)
		x = randn(rng, Float32, 7, 6, 4, 2)
		kernels = [(randn(rng, Float32, 3, 3, 4, 5), (1, 1), 1, 1), (randn(rng, Float32, 3, 3, 1, 4), (2, 1), (1, 1, 0, 1), 4)]
		convolved = [Seshat.NNlib.conv(x, w; stride, pad, groups, flipped = true) for (w, stride, pad, groups) in kernels]
		r(dims...) = randn(rng, Float32, dims...)
		lstm = Seshat.BidirectionalLSTM(Seshat.LSTMDirection(r(16, 3), r(16, 4), r(16)), Seshat.LSTMDirection(r(16, 3), r(16, 4), r(16)))
		sequences, lengths = r(5, 4, 3, 2), [4, 2, 3, 1, 4]
		recurrent = (Seshat.lstm_sequences(lstm, sequences), Seshat.lstm_sequences(lstm, sequences[:, :, :, 1:1], lengths),
			Seshat.lstm_sequences(lstm, sequences; across = true))
		network = Seshat.trocr_network(joinpath(DATA, "vit_registers"))
		generation = (beams = 3, length_penalty = 2.0, no_repeat = 3, max_length = 6, early_stopping = true)
		inputs = [Float32.(rand(Xoshiro(l), 0:255, 3, 60, 30)) for l in 1:3]
		cpu = Seshat.trocr_read_lines(network, generation, inputs; together = 2)
		tokens(read) = [[argmax(c) for c in eachcol(o)] for o in read]
		near(a, b) = size(a) == size(b) && maximum(abs.(Array(a) .- b)) <= 1.0e-5 * max(1, maximum(abs, b))
		choices = [(;), (vendor_convolution = false,), (smallest_vendor_map = 0,), (encoder_attention = :batched,),
			(decoder_attention = :per_line,), (decoder_room = 2, decoder_growth = 3), (lstm_step = :fused,)]
		results = map(gpu_arrays()) do A
			n, layer = Seshat.Adapt.adapt(A, network), Seshat.Adapt.adapt(A, lstm)
			nameof(A) => map(choices) do choice
				Seshat.with_device_tuning(; choice...) do
					ys = [Seshat.convolution(A(x), A(w); stride, pad, groups) for (w, stride, pad, groups) in kernels]
					hs = (Seshat.lstm_sequences(layer, A(sequences)), Seshat.lstm_sequences(layer, A(sequences[:, :, :, 1:1]), lengths),
						Seshat.lstm_sequences(layer, A(sequences); across = true))
					read = Seshat.trocr_read_lines(n, generation, inputs; together = 2)
					(all(near.(ys, convolved)), all(near.(hs, recurrent)), tokens(read) == tokens(cpu),
						maximum(maximum(abs, a .- b) for (a, b) in zip(read, cpu)) < 1.0e-4)
				end
			end
		end
		@test results == [nameof(A) => fill((true, true, true, true), length(choices)) for A in gpu_arrays()]
		# the batched attention of the spans of a vision encoder given as a tuple, as PaddleOCR-VL's gives its one span,
		# and as a vector of two, against the CPU's, head by head
		q, k, v = r(8, 10), r(8, 10), r(8, 10)
		heads_of(spans) = (out = zeros(Float32, 8, 10); foreach(s -> Seshat.grouped_attention!(view(out, :, s), q[:, s], k[:, s], v[:, s], 2, 2, 4), spans); out)
		attended = map(gpu_arrays()) do A
			nameof(A) => map(((1:10,), [1:6, 7:10])) do spans
				near(Seshat.spans_attention!(A(zeros(Float32, 8, 10)), A(q), A(k), A(v), 2, 4, spans), heads_of(spans))
			end
		end
		@test attended == [nameof(A) => (true, true) for A in gpu_arrays()]
	end

	@testset "LoRA adapters of peft on two Vision Transformers and TrOCR's decoder, their loss and gradients as peft computes them" begin
		# test/data/lora_vit_registers and lora_vit_dinov3_gated: adapters of peft 0.22.0 of rank 4 and alpha 8 on every linear
		# layer ("all-linear") of the models of test/data/vit_registers and vit_dinov3_gated, their B drawn at random, the
		# loss and the gradients of each A and B by peft and PyTorch 2.14.0 on the models' two images, dropout off
		# (~/Documents/KrakenPY/reference/lora/make_lora_fixture.py)
		norm = Seshat.LinearAlgebra.norm
		results = map(("vit_registers", "vit_dinov3_gated")) do name
			folder = joinpath(DATA, "lora_" * name)
			n, base = Seshat.trocr_network(joinpath(DATA, name)), Seshat.trocr_network(joinpath(DATA, name))
			config, tensors = Seshat.read_adapter(folder)
			layers = Seshat.trocr_linear_layers(n)
			adapters = Seshat.lora(layers, [l[2] for l in Seshat.trocr_linear_layers(base)]; rank = config["r"], alpha = config["lora_alpha"])
			Seshat.read_adapter!(adapters, tensors)
			frozen = Seshat.lora_frozen(adapters)
			g = Seshat.trocr_gradient_buffer(n; frozen)
			Seshat.lora_attach!(adapters, frozen)
			_, r = Seshat.read_safetensors(read(joinpath(DATA, name, "reference.safetensors")), "reference")
			_, want = Seshat.read_safetensors(read(joinpath(folder, "reference.safetensors")), "reference")
			labels = [Int.(l) for l in JSON.parsefile(joinpath(DATA, name, "reference.json"))["labels"]]
			pixels = reshape(r["pixels"].values, reverse(r["pixels"].shape)...)
			tokens = sum(length, labels)
			loss = Seshat.trocr_gradient!(g, n, [pixels[:, :, :, l] for l in 1:2], labels; scale = 1 / tokens, lora = adapters)
			differences = map(((a, x, part) for a in adapters.adapters for (x, part) in ((a.dA, "lora_A"), (a.dB, "lora_B")))) do (a, x, part)
				w = want["grad." * Seshat.lora_tensor_name(a, part)].values
				"$(a.name).$(part)" => norm(vec(permutedims(x)) .- w) / (norm(w) + 1.0f-6)
			end
			# saved and read again, as peft saves an adapter
			again = Seshat.lora(Seshat.trocr_linear_layers(Seshat.trocr_network(joinpath(DATA, name))), [l[2] for l in Seshat.trocr_linear_layers(base)]; rank = 4, alpha = 8)
			Seshat.read_adapter!(again, Seshat.read_adapter(save_adapter(joinpath(mktempdir(), "adapter"), adapters))[2])
			(Set(Seshat.lora_layer_names(tensors)) == Set(first.(layers)), abs(loss / tokens - JSON.parsefile(joinpath(folder, "reference.json"))["loss"]) < 1.0e-5,
				filter(d -> d.second > 1.0e-4, differences), length(differences), all(a.A == b.A && a.B == b.B && a.weight == b.weight for (a, b) in zip(adapters.adapters, again.adapters)))
		end
		@test results == ((true, true, Pair{String, Float32}[], 48, true), (true, true, Pair{String, Float32}[], 48, true))
	end

	@testset "the tokens of a new TrOCR model: a byte-level BPE trained and XLM-RoBERTa's read, as tokenizers 0.23.3 trains and reads them" begin
		# test/data/trocr_tokens.json: BPEs of 300 and 420 tokens that tokenizers' BpeTrainer trains on 18 lines, as RoBERTa's
		# tokenizer is made, and the tokens of 28 texts by XLM-RoBERTa's tokenizer, its normalisation, spaces and unknown
		# characters among them
		reference = JSON.parsefile(joinpath(DATA, "trocr_tokens.json"))
		trained = Dict(size => Seshat.train_bpe(reference["lines"]; vocabulary = parse(Int, size)) for size in keys(reference["bpe"]))
		xlmr = Seshat.trocr_tokenizer(Seshat.published_file(:xlm_roberta_tokenizer, mktempdir()))
		@test (Dict(size => (pieces == reference["bpe"][size]["vocab"], [collect(m) for m in merges] == reference["bpe"][size]["merges"])
				for (size, (pieces, merges)) in trained), [Seshat.encode(xlmr, u["text"]) for u in reference["unigram"]] ==
				[u["ids"] for u in reference["unigram"]]) == (Dict("300" => (true, true), "420" => (true, true)), true)
	end

	@testset "lines chosen by hand for training, validation and testing" begin
		page = joinpath(DATA, "page.alto.xml")
		expected = (training = [(page, 1)], validation = [(page, 2)], held_out = Tuple{String, Int}[])
		@test (choose_lines([page]; validation = [("page.alto", 2)]), choose_lines([page]; training = ["page.alto:1-1"], validation = ["page.alto.xml:2"])) ==
			(expected, expected)
		# a page stands for all its transcribed lines, line 2 among them
		@test_throws ArgumentError choose_lines([page]; training = ["page.alto.xml"], validation = [(page, 2)])
		@test_throws ArgumentError choose_lines([page]; validation = ["page.alto:2"], held_out = [("page.alto", 2)])
		@test_throws ArgumentError choose_lines([page]; validation = ["folio_9r"])
		@test_throws ArgumentError choose_lines([page]; validation = ["page.alto:3"])
	end

	@testset "a line in colour distorted as Kraken distorts it, its colour jitter as torchvision's" begin
		A = Seshat.Augmentation
		# torchvision 0.29.2's adjust_brightness (1.1), adjust_contrast (0.75), adjust_saturation (1.4), adjust_hue (-0.08
		# and 0.1) and rgb_to_grayscale (3 channels) of an image of 3 by 6 by 9 drawn after torch.manual_seed(0), a pixel grey
		jitter = JSON.parsefile(joinpath(DATA, "colour_jitter.json"))
		planes(a) = Float32[a[c][i][j] for i in 1:6, j in 1:9, c in 1:3]  # (height, width, channels)
		x = planes(jitter["image"])
		ours = Dict("brightness" => A.blend(x, 0.0f0, 1.1), "contrast" => A.blend(x, A.mean_grey(x), 0.75),
			"saturation" => A.blend(x, A.grey(x), 1.4), "hue" => A.turn_hue(x, -0.08), "hue_plus" => A.turn_hue(x, 0.1),
			"grey" => A.grayscale(Xoshiro(1), x))
		# whole augmentations of a line in colour (width, height, 3), and PP-OCRv6 fine-tuned with them
		line = rand(Xoshiro(3), Float32, 300, 48, 3)
		distorted = [A.augment(Xoshiro(s), line; p = 1.0) for s in 1:50]
		_, report = fine_tune(load_model(:ppocr_medium), [joinpath(DATA, "page.alto.xml")]; epochs = 1, batch_size = 2,
			augment = true, verbose = false, rng = Xoshiro(1))
		@test (Dict(name => maximum(abs.(y .- planes(jitter[name]))) < 1e-6 for (name, y) in ours),
				all(y -> size(y) == size(line) && all(v -> 0 <= v <= 1, y), distorted), count(y -> y != line, distorted) > 40,
				length(report.epochs), isfinite(report.epochs[1].loss)) ==
			(Dict(name => true for name in keys(ours)), true, true, 1, true)
	end

	@testset "PP-OCRv6 [Medium] saved with labels added, its weights changed and its training recorded" begin
		model = load_model(:ppocr_medium)
		mktempdir() do dir
			added = ["☙", "⸿"]
			@test !any(in(model.codec), added)
			tuned = Seshat.add_labels(model, added, Xoshiro(1))
			layers = Tuple(Seshat.network_layers(tuned))
			for (w, _) in Seshat.weights(layers)
				w .+= 0.001f0 .* randn(Xoshiro(2), Float32, size(w))
			end
			tuned = Seshat.with_layers(tuned, collect(layers), tuned.codec)
			epochs = [(epoch = 1, loss = 1.0, accuracy = 0.9, word_accuracy = 0.7, seconds = 1.0)]
			tuned = Seshat.record_training(tuned, epochs, [Seshat.TrainingLine(fill(0xff, 40, model.height), "a")])
			saved = load_model(save_model(joinpath(dir, "tuned.safetensors"), tuned))
			summary(m) = (m.codec, m.metadata["num_classes"], m.metadata["metrics"], m.counts,
				[w for (w, _) in Seshat.weights(Tuple(Seshat.network_layers(m)))])
			@test summary(saved) == summary(tuned)
			@test (length(saved.codec), saved.codec[end - 1:end]) == (length(model.codec) + 2, added)
		end
	end

	@testset "a network with group normalisation: its gradient as PyTorch computes it, and saved with its weights changed" begin
		# a small network that Kraken built and saved, with a group normalisation after each convolution
		case = FIXTURES["groupnorm"]
		model = load_model(joinpath(DATA, case["model"]))
		lines, texts = drawn_lines(model, read_image(joinpath(DATA, FIXTURES["page"])))
		loss, difference = against_pytorch(model, lines, texts, NoAutoDiff(), case["gradient"])
		@test isapprox(loss, case["gradient"]["loss"]; rtol = 1e-5) && difference < 1e-4
		mktempdir() do dir
			changed = deepcopy(model)
			for layer in changed.layers
				layer isa Seshat.GroupNorm && (layer.weight .*= 2f0; layer.bias .+= 0.1f0)
			end
			saved = load_model(save_model(joinpath(dir, "changed.mlmodel"), changed))
			@test [w for (w, _) in Seshat.weights(saved.layers)] == [w for (w, _) in Seshat.weights(changed.layers)]
		end
	end

	@testset "a segmentation network trained one epoch on a page as Kraken's segtrain trains it" begin
		# a small network that Kraken built and saved, the drawn page's lines and regions, of kinds merged into its classes
		case = FIXTURES["segmentation_training"]
		@test [sort([[r - 1, c - 1] for (c, r) in Seshat.polygon_pixels(collect(zip(p["columns"], p["rows"])), 22, 18)])
			for p in case["polygons"]] == [p["pixels"] for p in case["polygons"]]
		model = load_segmenter(joinpath(DATA, case["model"]))
		page = joinpath(DATA, case["page"])
		classes = Dict(k => Dict{String, Int}(v) for (k, v) in case["class_mapping"])
		layout = Seshat.read_layout(page)
		image = read_image(layout.image)
		x = Seshat.segmentation_input(model, image).input
		target = Seshat.segmentation_target(layout, size(x, 1), size(x, 2), size(image, 2); classes)
		@test [runs(target[:, :, c] .> 0) for c in 1:size(target, 3)] == case["targets"]
		losses, gradient = Seshat.segmentation_gradient(Tuple(model.layers), x, target)
		read = [f for (f, copies) in torch_order(gradient) for _ in 1:copies]
		difference(fs, ps) = maximum(maximum(abs(f(Int.(i)) - v) for (i, v) in zip(p["indices"], p["values"])) /
			maximum(abs, p["values"]) for (f, p) in zip(fs, ps))
		@test isapprox(losses.loss, case["loss"]; rtol = 1e-5) && difference(read, case["gradient"]) < 1e-4
		# one epoch of fine_tune on the page, validated on it: the loss before its step, the weights after it (an LSTM's
		# bias the sum of PyTorch's two) and the validation metrics
		tuned, report = fine_tune(model, [page]; validation = [page], merge = Dict{String, Any}(case["merge"]), epochs = 1,
			verbose = false)
		e = only(report.epochs)
		stepped = [p for p in case["stepped"] if !occursin("bias_hh", p["name"])]
		for p in stepped
			occursin("bias_ih", p["name"]) || continue
			hh = only(q for q in case["stepped"] if q["name"] == replace(p["name"], "bias_ih" => "bias_hh"))
			p["values"] = p["values"] .+ hh["values"]
		end
		@test isapprox(e.loss, case["loss"]; rtol = 1e-5) && difference(first.(torch_order(tuned.layers)), stepped) < 1e-4
		@test isapprox([e.accuracy, e.mean_accuracy, e.mean_iu, e.freq_iu], case["metrics"]; rtol = 1e-5)
		net = Dict("aux" => Dict("_start_separator" => 0, "_end_separator" => 1), "baselines" => Dict("default" => 2, "heading" => 4),
			"regions" => Dict("text" => 3, "margin" => 5))
		fits = map(case["fits"]) do f
			try
				Any[Seshat.fit_class_mapping(net, String.(f["lines"]), String.(f["regions"]), Symbol(f["resize"]))...]
			catch e
				e isa ArgumentError ? nothing : rethrow()
			end
		end
		@test fits == [f["mapping"] === nothing ? nothing : Any[Dict(k => Dict{String, Int}(v) for (k, v) in f["mapping"]),
			f["outputs"], Int.(f["removed"])] for f in case["fits"]]
		polylines(ls) = [Seshat.interpolate_polyline([(Float64(p[1]), Float64(p[2])) for p in l]) for l in ls]
		@test all(isapprox(collect(Seshat.detection_metrics(polylines(d["found"]), polylines(d["truth"]), 10.0)),
			Float64.(d["metrics"]); atol = 1e-6) for d in case["detections"])
		mktempdir() do dir
			saved = load_segmenter(save_model(joinpath(dir, "tuned.safetensors"), tuned))
			# an LSTM's bias, saved as PyTorch's two and read as their sum, within a rounding
			@test all(isapprox(a, b; atol = 1e-6) for ((a, _), (b, _)) in zip(Seshat.weights(saved.layers), Seshat.weights(tuned.layers))) &&
				saved.class_mapping == tuned.class_mapping
		end
	end

	@testset "a model saved as it was read, and saved with labels added and its weights changed" begin
		model = load_model(:catmus_medieval)
		mktempdir() do dir
			@test read(save_model(joinpath(dir, "same.mlmodel"), model)) == model.file
			tuned = Seshat.add_labels(model, ["·", "\u0304"], Xoshiro(1))
			for (w, _) in Seshat.weights(tuned.layers)
				w .+= 0.01f0 .* randn(Xoshiro(2), Float32, size(w))
			end
			epochs = [(epoch = 1, loss = 1.0, accuracy = 0.9, word_accuracy = 0.7, seconds = 1.0)]
			lines = [Seshat.TrainingLine(fill(0xff, 40, model.height), "a")]
			tuned = Seshat.record_training(tuned, epochs, lines)
			saved = load_model(save_model(joinpath(dir, "tuned.mlmodel"), tuned))
			summary(m) = (m.codec, m.height, m.channels, m.vgsl, m.metadata, [w for (w, _) in Seshat.weights(m.layers)])
			@test summary(saved) == summary(tuned)
			@test (length(saved.codec), saved.metadata["metrics"], saved.metadata["accuracy"], saved.metadata["one_channel_mode"],
				length(saved.metadata["codec"]), saved.metadata["vgsl"], saved.metadata["hyper_params"]) ==
				(length(model.codec) + 2, [[0, Dict("val_accuracy" => 0.9, "val_word_accuracy" => 0.7, "val_metric" => 0.9)]], [], "L",
					length(model.codec) + 1, saved.vgsl, model.metadata["hyper_params"])
		end
	end

	@testset "BLLA's lines on a page of print as Kraken 7.2 finds them" begin
		# Kraken's blla.segment with the same model on doclayout_page.jpg (blla_reference.toml): the same lines, in the same
		# order, their baselines point for point
		reference = Seshat.TOML.parsefile(joinpath(DATA, "blla_reference.toml"))
		s = segment(load_segmenter(:default_segmentation), read_image(joinpath(DATA, "doclayout_page.jpg")))
		@test [[collect(p) for p in l.baseline] for l in s.lines] == reference["baselines"]
	end

	@testset "a convolution and its max pooling in one pass, as NNlib computes them one after the other" begin
		layer = Seshat.Convolution(randn(Xoshiro(31), Float32, 13, 3, 4, 6), randn(Xoshiro(32), Float32, 6), (6, 1), (1, 1), :relu)
		# odd sizes, so that a last row and column fall outside the windows, and blocks that cut the rows
		x = randn(Xoshiro(33), Float32, 37, 11, 4, 2)
		for block in (32, 64, 512)
			@test Seshat.blocked_convolution(layer, x; block, pool = (2, 2)) == Seshat.NNlib.maxpool(layer(x), (2, 2); stride = (2, 2))
		end
		layers = Any[layer, Seshat.Dropout(0.1, 2), Seshat.MaxPool((2, 2), (2, 2))]
		@test Seshat.run_layers(layers, x) == Seshat.NNlib.maxpool(layer(x), (2, 2); stride = (2, 2))
	end

	@testset "lines and regions on drawn maps, and their ALTO and PAGE files, as Kraken finds and writes them" begin
		model = load_segmenter(:default_segmentation)
		case = FIXTURES["segment"]
		stacked = read_image(joinpath(DATA, case["maps"]))[1, :, :]
		width, height = size(stacked, 1), size(stacked, 2) ÷ 4
		maps = cat((Float32.(stacked[:, (k - 1) * height + 1:k * height]) ./ 255f0 for k in 1:4)...; dims = 3)
		grey = read_image(joinpath(DATA, case["page"]))[1, :, :]
		s = Seshat.segment_maps(model, maps, grey, case["width"], case["height"]; path = case["page"])
		@test ([(l.baseline, l.boundary) for l in s.lines], s.kinds, [r .- 1 for r in s.line_regions], [(r.kind, r.boundary) for r in s.regions]) ==
			([(points(l["baseline"]), points(l["boundary"])) for l in case["lines"]], [l["kind"] for l in case["lines"]],
				[Vector{Int}(l["regions"]) for l in case["lines"]], [(r["kind"], points(r["boundary"])) for r in case["regions"]])
		# the layout after the description of the file (which names Kraken in Kraken's), one tag to a line
		layout(file, from) = split(replace(strip(split(read(file, String), from)[2]), r">\s*<" => ">\n<"), '\n')
		# Kraken's reader, like read_page, drops a point that repeats the one before it
		lines = [(l.id, l.baseline, Seshat.adjacent_unique(l.boundary)) for l in s.lines]
		mktempdir() do dir
			alto = write_alto(joinpath(dir, "page.alto.xml"), s)
			pagexml = write_page_xml(joinpath(dir, "page.page.xml"), s)
			@test (layout(alto, "</Description>"), layout(pagexml, "</Metadata>")) ==
				(layout(joinpath(DATA, case["alto"]), "</Description>"), layout(joinpath(DATA, case["page_xml"]), "</Metadata>"))
			@test [[(l.id, l.baseline, l.boundary) for l in read_page(file).lines] for file in (alto, pagexml)] == [lines, lines]
		end
	end
	@testset "the pages read matched to an authoritative transcription, a page with lines not transcribed left out" begin
		mktempdir() do folder
			# a .txt file with a blank line, and the ALTO file of the test page with its first line's words emptied
			write(joinpath(folder, "f1.txt"), "a b\n\nc\n")
			alto = read(joinpath(DATA, "page.alto.xml"), String)
			write(joinpath(folder, "page.alto.xml"), replace(alto, "CONTENT=\"In\"" => "CONTENT=\"\"", "CONTENT=\"principio\"" => "CONTENT=\"\"", "CONTENT=\"erat\"" => "CONTENT=\"\""))
			truth = transcribed_pages(folder)
			lines = length(FIXTURES["xml"]["page.alto.xml"])
			pages = [Page("f1.png", 0, 0, TextLine[]), Page("page.png", 0, 0, TextLine[]), Page("f3.png", 0, 0, TextLine[])]
			predictions = [[Prediction("l1", "a b", Character[]), Prediction("l2", "c", Character[])], [Prediction("l1", "x", Character[])], Prediction[]]
			@test (truth["f1"], compare_pages(pages, predictions, truth)) ==
				(["a b", "c"], ([("f1.png", ["a b", "c"], ["a b", "c"])], [("page.png", lines - 1, lines)]))
		end
	end

	@testset "the token error rate: the tokens of each line between the separators, a line break separating two" begin
		# 3 tokens read, 4 transcribed: note-D4 missing, one edit in 4; split at spaces, barline and note-D4 differ, two
		read, truth = ["clef-G2+note-C4", "barline"], ["clef-G2 + note-C4+", "note-D4+barline"]
		rates = error_rates(read, truth; separator = "+")
		spaced = error_rates(["clef-G2 note-C4 barline note-D4"], ["clef-G2 note-C4", "note-E4 barline"]; separator = " ")
		file = write_comparison(joinpath(mktempdir(), "comparison.json"), [("p.png", read, truth)]; separator = "+")
		written = JSON.parsefile(file)
		@test ((rates.ter, rates.tokens, rates.token_errors), (spaced.ter, spaced.tokens), haskey(error_rates(read, truth), :ter),
				(written["ter"], written["pages"][1]["tokens"]), haskey(JSON.parsefile(write_comparison(file, [("p.png", read, truth)])), "ter")) ==
			((0.25, 4, 1), (0.5, 4), false, (0.25, 4), false)
	end
	@testset "the colour of the ink of each word on a drawn line: black, red, struck through in red" begin
		# paper with words in black ink in columns 11 to 30, in red ink in 61 to 80, and in black ink in 111 to 130 struck
		# through by a red line two rows high; 75 steps, two columns each
		cut = repeat(UInt8[230, 215, 180], 1, 150, 20)
		cut[:, 11:30, 5:15] .= UInt8[50, 40, 30]
		cut[:, 61:80, 5:15] .= UInt8[190, 50, 40]
		cut[:, 111:130, 5:15] .= UInt8[50, 40, 30]
		cut[:, 108:132, 9:10] .= UInt8[190, 50, 40]
		characters = [Character(t, s, s, 0.9f0) for (t, s) in (("a", 8), ("b", 12), (" ", 22), ("c", 33), ("d", 37), (" ", 47), ("e", 58), ("f", 62))]
		colours = word_colours(DrawnRecogniser(), cut, 75, characters)
		@test (colours, Seshat.colour_runs(Prediction("l", "ab cd ef", characters, colours))) ==
			([:black, :black, :none, :red, :red, :none, :struck, :struck],
				[Dict("text" => "ab", "colour" => "black"), Dict("text" => " ", "colour" => ""), Dict("text" => "cd", "colour" => "red"),
					Dict("text" => " ", "colour" => ""), Dict("text" => "ef", "colour" => "struck")])
	end
	include("analysis.jl")
	include("benchmarks.jl")
	include("tesseract.jl")
	include("lexicon.jl")
	include("character_model.jl")
	include("pylaia.jl")
	include("kraken_onnx.jl")
	include("ppocr_onnx.jl")
	include("parseq.jl")
	include("ndlkotenocr.jl")
	include("paddleocr.jl")
	include("ppocrv5.jl")
	include("paddleocrvl.jl")
	include("doclayout_training.jl")
	include("finetuning_steps.jl")
	include("nlbin.jl")
	include("licences.jl")
	include("openiti.jl")
	include("line_words.jl")
	include("xml_schema.jl")
	include("wikisource.jl")
	# Steps 1 to 5 on page 228r of the example, run on GitHub on each system (SESHAT_WORKFLOW=true), or on its seven pages (SESHAT_WORKFLOW=all)
	get(ENV, "SESHAT_WORKFLOW", "false") in ("true", "all") && include("workflow.jl")
	# TRIDIS v2, TrOCR Medieval Base, NDLkotenOCR, Gujarati OCR, ru-trocr-1700s, cyrillic-htr-model and cyrillic-large-handwritten, downloads of 2.3 GB, 1.3 GB, 397 MB, 1.3 GB, 1.3 GB, 2.2 GB and 2.4 GB
	get(ENV, "SESHAT_TEST_TROCR", "false") == "true" && include("trocr.jl")
	# BiblIA_01, a download of 16 MB from Zenodo, on a drawn line of Hebrew, and BiblIAlong02, of 5 MB from GitHub, on a
	# drawn page, against Kraken 7.2
	get(ENV, "SESHAT_TEST_BIBLIA", "false") == "true" && include("biblia.jl")
	# Generic Old Cyrillic, a download of 16 MB from Zenodo, on three lines of the Codex Suprasliensis, against Kraken 7.2,
	# and crnn-ctc-church-slavonic, of 43 MB from Hugging Face, on the same lines, against Achim Rabus's network
	get(ENV, "SESHAT_TEST_OLD_CYRILLIC", "false") == "true" && include("old_cyrillic.jl")
	get(ENV, "SESHAT_TEST_GREEK", "false") == "true" && include("greek.jl")
end
