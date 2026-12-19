# PyTorch's legacy format, as PyTorch Lightning's checkpoints of PyLaia are written: a checkpoint written by PyTorch 1.13
# (`torch.save(...; _use_new_zipfile_serialization = False)`) of a tensor, a transposed one, whose values its strides
# place, and a tensor of integers, read as a `LongTensor`. With SESHAT_TEST_PYLAIA (`true`, Himanis's artifact, which
# load_model(:himanis) installs, or a folder of its files) Teklia's PyLaia model Himanis
# (huggingface.co/Teklia/pylaia-himanis, MIT), loaded by name, with its language models of characters, Teklia's NewsEye Austrian
# and CASIA-HWDB2 by name, with their language models, and Himanis's reading of trocr_line.png against PyLaia 1.1.2's own
# (pylaia_himanis.json, by PyLaia's LaiaCRNN on its line image, scaled to 128 rows by its `ToImageTensor`): the label and
# probability of the likeliest label at each of its 302 steps, and its text; and its training on that line against PyLaia
# 1.1.2's (pylaia_himanis_gradients.json, by LaiaCRNN in evaluation mode, PyLaia's CTCLoss, PyTorch's backward pass, on
# the text in the file): the loss, and of each parameter the norm of its gradient and 16 of its values. The fine-tuning
# of PyLaia's models: the backward pass of a small LaiaCRNN of random weights, with each of PyLaia's sequencers and two
# of its activations, against the derivative along a random direction of each weight by central differences; two steps
# of RMSprop at PyLaia's settings against PyTorch's (in the same file); a model's output layer drawn anew; and labels
# added from the mean of the rows of the model's characters. Saving a PyLaia model: ZIP's CRC-32 against the check value
# of its standard; a small model saved and read back, and saved again, byte for byte; and with SESHAT_TEST_PYLAIA,
# Himanis saved as it was read, every tensor of its checkpoint the same as Teklia's, and its reading the same. Saving a
# PyLaia model as ONNX: a LaiaCRNN of fixed weights saved and read back, its tensors, settings and outputs the same, its
# graph's nodes, and its reading of two lines against ONNX Runtime 1.32's of the file, the two lines read together, each
# padded to the wider (pylaia_onnxruntime.toml); and with SESHAT_TEST_PYLAIA, Himanis saved and read back, every tensor
# the same, and its reading of trocr_line.png against ONNX Runtime's of the file (in the same TOML file). A PyLaia
# model's specification, from its folder and from its ONNX file, without its weights; and the best model of a training
# of a PyLaia model, a folder, found and saved under a name, as the Fine-Tune panel's steps save it. A model whose
# sequencer pools the height, read from its folder as a model of lines at their own height: a line cut from a page read
# unscaled, a line lower than the network reads padded, the lines of a batch padded below to the highest, and its
# reading of three lines of different heights against ONNX Runtime's of its ONNX file, the lines read together (in
# pylaia_onnxruntime.toml), and by Seshat together as alone.

@testset "PyTorch's legacy format" begin
	checkpoint = Seshat.read_pytorch_object(joinpath(DATA, "legacy_checkpoint.pt"))
	state = checkpoint["state_dict"]
	@test (checkpoint["epoch"], checkpoint["version"], state["a"].shape, state["a"].values, state["b"].shape, state["b"].values,
		state["n"].shape, state["n"].values) ==
		(3, "1.1.0", [2, 3], Float32[0, 1, 2, 3, 4, 5], [4, 3], Float32[0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11], Int[], Int64[7])
end

@testset "A PyTorch object with its state, and tensors of 16-bit floats and bfloat16" begin
	# a module saved whole, as Ultralytics saves its models: a class called with no arguments, then its state (BUILD)
	path = joinpath(mktempdir(), "module.pt")
	net = Seshat.PickleObject(Seshat.PickleGlobal("models", "Net"), (),
		Dict{Any, Any}("_parameters" => Dict{Any, Any}("weight" => Seshat.Tensor([2], Float32[1.5, -3]))))
	Seshat.save_pytorch_object(path, Dict{Any, Any}("model" => net))
	kept, dropped = Seshat.read_pytorch_object(path; state = true)["model"], Seshat.read_pytorch_object(path)["model"]
	weight = kept.state["_parameters"]["weight"]
	# the same tensor in a storage of 16-bit floats, then of bfloat16: 0x3c00 is 1, 0xc100 is -2.5 and 0x3555 is
	# (1 + 341/1024)/4 = 1365/4096 in 16 bits; 0x3f80 is 1, 0xc020 is -2.5 and 0x3eab is (1 + 43/128)/4 = 171/512 in bfloat16
	storages = Pair{String, Vector{UInt8}}[]
	floats = Seshat.pickle_bytes(Seshat.Tensor([3], zeros(Float32, 3)), storages)
	read_kind(kind, raw, halves) = Seshat.read_pickle(replace_storage(floats, kind), Seshat.persistent_storage,
		Seshat.tensor_call(_ -> reinterpret(UInt8, htol.(raw)), "a test"; halves), "a test")
	function replace_storage(bytes, kind)
		at = findfirst(codeunits("FloatStorage\n"), bytes)
		vcat(bytes[1:first(at) - 1], codeunits(kind * "\n"), bytes[last(at) + 1:end])
	end
	half = read_kind("HalfStorage", UInt16[0x3c00, 0xc100, 0x3555], true)
	bfloat = read_kind("BFloat16Storage", UInt16[0x3f80, 0xc020, 0x3eab], true)
	unread = read_kind("HalfStorage", UInt16[0x3c00, 0xc100, 0x3555], false)
	@test (kept.callable.name, weight.shape, weight.values, dropped.state, half.shape, half.values, bfloat.values,
		unread isa Seshat.PickleObject) ==
		("Net", [2], Float32[1.5, -3], nothing, [3], Float32[1, -2.5, 1365 / 4096], Float32[1, -2.5, 171 / 512], true)
end

# Himanis: the folder SESHAT_TEST_PYLAIA names, or with `true` its artifact
const HIMANIS = haskey(ENV, "SESHAT_TEST_PYLAIA") ? (ENV["SESHAT_TEST_PYLAIA"] == "true" ? model_path(:himanis) : ENV["SESHAT_TEST_PYLAIA"]) : ""

if haskey(ENV, "SESHAT_TEST_PYLAIA")
	@testset "PyLaia: Himanis by name, with its language models" begin
		model = load_model(:himanis)
		characters = CharacterLanguageModel(model_path(:himanis_language_model))
		home_alcar = CharacterLanguageModel(model_path(:home_alcar_language_model))
		@test (model.name, load_model(:home_alcar).name, model.height, length(model.codec), characters.order, home_alcar.order) ==
			("Himanis", "Himanis", 128, 130, 6, 6)
	end
	@testset "PyLaia: NewsEye Austrian and CASIA-HWDB2 by name" begin
		newseye, casia = load_model(:newseye_austrian), load_model(:casia_hwdb2)
		characters = CharacterLanguageModel(model_path(:casia_hwdb2_language_model))
		estimated = CharacterLanguageModel(model_path(:newseye_austrian_language_model))
		@test (newseye.name, newseye.height, length(newseye.codec), casia.name, casia.height, length(casia.codec), characters.order, estimated.order) ==
			("NewsEye Austrian", 128, 160, "CASIA-HWDB2", 128, 2680, 6, 6)
	end
	@testset "PyLaia: Himanis against PyLaia 1.1.2" begin
		model = load_model(HIMANIS)
		reference = JSON.parsefile(joinpath(DATA, "pylaia_himanis.json"))
		image = Seshat.line_image(model, read_image(joinpath(DATA, "trocr_line.png")))
		output = Seshat.network_output(model, Seshat.network_input(model, image))
		best = [argmax(column) - 1 for column in eachcol(output)]
		@test (size(image), best, transcription(decode(model, output))) == ((2420, 128), reference["labels"], reference["text"])
		@test maximum(output; dims = 1)[:] ≈ reference["maximum"] atol = 1e-5
	end
end

# A LaiaCRNN of random weights: a convolution block with a batch normalisation and max pooling, one without, the
# sequencer `pooling`, two bidirectional LSTM layers of 4 units and an output of 5 labels, on lines 4 rows high
function small_laia(pooling::Symbol, activation::Symbol, rng)
	r(dims...) = 0.3f0 .* randn(rng, Float32, dims...)
	norm = Seshat.BatchNorm(r(3), 0.5f0 .+ rand(rng, Float32, 3), 1.0f0 .+ r(3), r(3), 1.0f-5)
	lstm(inputs) = Seshat.BidirectionalLSTM(Seshat.LSTMDirection(r(16, inputs), r(16, 4), r(16)), Seshat.LSTMDirection(r(16, inputs), r(16, 4), r(16)))
	rows = pooling === :none ? 2 : 1
	Any[Seshat.PyLaiaConvolution(r(3, 3, 1, 3), Float32[], norm, (1, 1), (1, 1), activation), Seshat.MaxPool((2, 2), (2, 2)),
		Seshat.PyLaiaConvolution(r(3, 3, 3, 2), r(2), nothing, (1, 1), (1, 1), activation), Seshat.ColumnFeatures(rows, pooling),
		Seshat.Dropout(0.5, 1), lstm(2rows), Seshat.Dropout(0.5, 1), lstm(8), Seshat.Linear(r(5, 8), r(5))]
end

@testset "PyLaia: backward pass against central differences" begin
	rng = Random.MersenneTwister(2)
	agree = Bool[]
	for pooling in (:none, :avg, :max), activation in (:tanh, :leaky_relu)
		layers = Tuple(small_laia(pooling, activation, rng))
		x = rand(rng, Float32, 12, 4, 1, 1)
		target = [1, 3, 2]
		loss(ls) = Float64(first(Seshat.ctc_loss_and_gradient(first(Seshat.training_logits(ls, x, 12)), target)))
		_, gradient = Seshat.backpropagation(layers, x, 12, nothing, target)
		for ((w, _), (g, _)) in zip(Seshat.weights(layers), Seshat.weights(gradient; like = layers))
			direction = randn(rng, Float32, size(w))
			w0 = copy(w)
			h = 3.0f-3
			w .= w0 .+ h .* direction
			up = loss(layers)
			w .= w0 .- h .* direction
			down = loss(layers)
			w .= w0
			numeric, analytic = (up - down) / 2h, sum(Float64.(g) .* direction)
			push!(agree, abs(numeric - analytic) <= 1e-3 + 0.02 * abs(analytic))
		end
	end
	@test (length(agree), all(agree)) == (6 * 19, true)
end

@testset "PyLaia: RMSprop against PyTorch's" begin
	reference = JSON.parsefile(joinpath(DATA, "pylaia_himanis_gradients.json"))["rmsprop"]
	weight = Float32.(reference["start"])
	model = Seshat.PyLaiaRecogniser(small_laia(:avg, :leaky_relu, Random.MersenneTwister(1)), ["", "a", "b", "c", "d"], 4,
		Dict{String, Any}(), "small")
	state = Seshat.Optimiser(Seshat.default_optimiser(model), [(weight, 1)])
	steps = map(reference["steps"]) do step
		Seshat.step!(state, [(weight, 1)], [Float32.(step["gradient"])])
		copy(weight)
	end
	@test steps ≈ [Float32.(step["after"]) for step in reference["steps"]] atol = 1e-7
end

@testset "PyLaia: output layer drawn anew" begin
	model = Seshat.PyLaiaRecogniser(small_laia(:max, :leaky_relu, Random.MersenneTwister(1)), ["", "a", "b", "c", "d"], 4,
		Dict{String, Any}("num_output_labels" => 5), "small")
	reset = Seshat.reset_labels(model, ["x", "a"], Random.MersenneTwister(3))
	output = reset.network[end]
	@test (Seshat.labels(reset), size(output.weight), reset.settings["num_output_labels"], maximum(abs, output.weight) <= sqrt(6 / 11),
		all(0 .<= output.bias .< 1), reset.layers[end] === output) == (["", "x", "a"], (3, 8), 3, true, true, true)
end

@testset "PyLaia: labels added from the mean row" begin
	layers = small_laia(:max, :leaky_relu, Random.MersenneTwister(1))
	# an output layer of 3 labels, the blank's row and bias left out of the mean: rows 1:8 and 9:16, biases -4 and -8
	layers[end] = Seshat.Linear(Float32[fill(100, 1, 8); reshape(1:16, 8, 2)'], Float32[50, -4, -8])
	model = Seshat.PyLaiaRecogniser(layers, ["", "a", "b"], 4, Dict{String, Any}("num_output_labels" => 3), "small")
	added = Seshat.add_labels(model, ["x"], Random.MersenneTwister(3))
	output = added.network[end]
	@test (Seshat.labels(added), size(output.weight), output.bias, maximum(abs, output.weight[4, :] .- Float32.(5:12)) <= sqrt(6 / 9),
		output.weight[1:3, :] == layers[end].weight) == (["", "a", "b", "x"], (4, 8), Float32[50, -4, -8, -6], true, true)
end

if haskey(ENV, "SESHAT_TEST_PYLAIA")
	@testset "PyLaia: Himanis's gradient against PyLaia 1.1.2's" begin
		model = load_model(HIMANIS)
		reference = JSON.parsefile(joinpath(DATA, "pylaia_himanis_gradients.json"))
		input = Seshat.network_input(model, Seshat.line_image(model, read_image(joinpath(DATA, "trocr_line.png"))))
		loss, gradient = Seshat.backpropagation(Tuple(Seshat.network_layers(model)), Seshat.padded_line(input, size(input, 2)),
			size(input, 2), nothing, Seshat.encode(model, reference["text"]))
		# each gradient in PyTorch's order, by PyTorch's name: a convolution's weights as they are, a matrix's by rows
		named = Pair{String, Vector{Float64}}[]
		convolutions, lstms = 0, 0
		for g in gradient
			if g isa Seshat.PyLaiaConvolution
				prefix = "conv.$(convolutions)."
				push!(named, prefix * "conv.weight" => vec(g.weight))
				g.norm === nothing ? push!(named, prefix * "conv.bias" => g.bias) :
					push!(named, prefix * "batchnorm.weight" => g.norm.weight, prefix * "batchnorm.bias" => g.norm.bias)
				convolutions += 1
			elseif g isa Seshat.BidirectionalLSTM
				for (d, suffix) in ((g.forward, ""), (g.backward, "_reverse"))
					push!(named, "rnn.weight_ih_l$(lstms)$(suffix)" => vec(permutedims(d.input)),
						"rnn.weight_hh_l$(lstms)$(suffix)" => vec(permutedims(d.recurrent)),
						"rnn.bias_ih_l$(lstms)$(suffix)" => d.bias, "rnn.bias_hh_l$(lstms)$(suffix)" => d.bias)
				end
				lstms += 1
			elseif g isa Seshat.Linear
				push!(named, "linear.weight" => vec(permutedims(g.weight)), "linear.bias" => g.bias)
			end
		end
		agree = map(named) do (name, values)
			r = reference["gradients"][name]
			norm = sqrt(sum(abs2, values))
			abs(norm - r["norm"]) <= 5e-4 * r["norm"] && maximum(abs.(values[r["places"] .+ 1] .- r["values"])) <= 5e-4 * r["norm"]
		end
		@test (Set(first.(named)) == Set(keys(reference["gradients"])), all(agree)) == (true, true)
		@test loss ≈ reference["loss"] rtol = 1e-5
	end
end

# The settings of small_laia's network as PyLaia's file `model` gives them, with the sequencer `sequencer`
function small_settings(sequencer::AbstractString)
	leaky = Seshat.PickleGlobal("torch.nn.modules.activation", "LeakyReLU")
	Dict{String, Any}("num_input_channels" => 1, "num_output_labels" => 5, "cnn_num_features" => Any[3, 2],
		"cnn_kernel_size" => Any[Any[3, 3], Any[3, 3]], "cnn_stride" => Any[Any[1, 1], Any[1, 1]],
		"cnn_dilation" => Any[Any[1, 1], Any[1, 1]], "cnn_activation" => Any[leaky, leaky], "cnn_poolsize" => Any[Any[2, 2], Any[0, 0]],
		"cnn_dropout" => Any[0.0, 0.0], "cnn_batchnorm" => Any[true, false], "image_sequencer" => sequencer, "rnn_units" => 4,
		"rnn_layers" => 2, "rnn_dropout" => 0.5, "lin_dropout" => 0.5, "rnn_type" => Seshat.PickleGlobal("torch.nn.modules.rnn", "LSTM"),
		"vertical_text" => false, "use_masks" => false)
end

@testset "PyLaia: saving a model" begin
	# the check value of the CRC-32 of ZIP, that of the nine digits
	@test Seshat.zip_crc32(Vector{UInt8}("123456789")) == 0xcbf43926
	settings = small_settings("maxpool-1")
	model = Seshat.PyLaiaRecogniser(small_laia(:max, :leaky_relu, Random.MersenneTwister(4)), ["", "a", " ", "ꝑ", "<unk>"], 4,
		settings, "small")
	folder = mktempdir()
	save_model(joinpath(folder, "small"), model)
	loaded = load_pylaia(joinpath(folder, "small"); height = 4)
	x = rand(Random.MersenneTwister(5), Float32, 4, 12)
	save_model(joinpath(folder, "again"), loaded)
	@test (Seshat.labels(loaded), loaded.settings == settings, Seshat.network_output(loaded, x) == Seshat.network_output(model, x),
		read(joinpath(folder, "small", "syms.txt"), String),
		[read(joinpath(folder, "small", f)) == read(joinpath(folder, "again", f)) for f in ("model", "weights.ckpt", "syms.txt")]) ==
		(["", "a", " ", "ꝑ", "<unk>"], true, true, "<ctc> 0\na 1\n<space> 2\nꝑ 3\n<unk> 4\n", [true, true, true])
end

# A LaiaCRNN of fixed weights, each a sine of its place, whose outputs by ONNX Runtime are kept: a convolution block with a
# batch normalisation, ReLU and max pooling, one without, of stride 2 along the width, PyLaia's sequencer `avgpool-4`
# (6 rows pooled to 4), two bidirectional LSTM layers of 4 units and an output of 5 labels, on lines 12 rows high; its
# settings as PyLaia's file `model` gives them; and a line of `width` columns (and `height` rows) for it
function fixed_laia()
	placed = Ref(0)
	w(dims...) = (n = prod(dims); placed[] += n; reshape(0.9f0 .* sin.(0.7f0 .* Float32.(placed[] - n + 1:placed[])), dims))
	norm = Seshat.BatchNorm(w(3), 1.0f0 .+ 0.5f0 .* w(3), 1.0f0 .+ w(3), w(3), 1.0f-5)
	lstm(inputs) = Seshat.BidirectionalLSTM(Seshat.LSTMDirection(w(16, inputs), w(16, 4), w(16)), Seshat.LSTMDirection(w(16, inputs), w(16, 4), w(16)))
	network = Any[Seshat.PyLaiaConvolution(w(3, 3, 1, 3), Float32[], norm, (1, 1), (1, 1), :relu), Seshat.MaxPool((2, 2), (2, 2)),
		Seshat.PyLaiaConvolution(w(3, 3, 3, 2), w(2), nothing, (1, 1), (2, 1), :relu), Seshat.ColumnFeatures(4, :avg),
		lstm(8), lstm(8), Seshat.Linear(4 .* w(5, 8), w(5))]
	relu = Seshat.PickleGlobal("torch.nn.modules.activation", "ReLU")
	settings = Dict{String, Any}("num_input_channels" => 1, "num_output_labels" => 5, "cnn_num_features" => Any[3, 2],
		"cnn_kernel_size" => Any[Any[3, 3], Any[3, 3]], "cnn_stride" => Any[Any[1, 1], Any[1, 2]],
		"cnn_dilation" => Any[Any[1, 1], Any[1, 1]], "cnn_activation" => Any[relu, relu], "cnn_poolsize" => Any[Any[2, 2], Any[0, 0]],
		"cnn_dropout" => Any[0.0, 0.0], "cnn_batchnorm" => Any[true, false], "image_sequencer" => "avgpool-4", "rnn_units" => 4,
		"rnn_layers" => 2, "rnn_dropout" => 0.0, "lin_dropout" => 0.0, "rnn_type" => Seshat.PickleGlobal("torch.nn.modules.rnn", "LSTM"),
		"vertical_text" => false, "use_masks" => false)
	Seshat.PyLaiaRecogniser(network, ["", "a", " ", "b", "c"], 12, settings, "fixed")
end

# The names, dimensions and values of the tensors of `model`'s checkpoint, in their order
state_values(model) = [(name, t.shape, t.values) for (name, t) in Seshat.pylaia_state(model)]

fixed_line(width::Int, height::Int = 12) = [0.5f0 + 0.5f0 * sin(0.3f0 * r + 0.9f0 * c) for r in 1:height, c in 1:width]

@testset "PyLaia: ONNX" begin
	model = fixed_laia()
	file = joinpath(mktempdir(), "fixed.onnx")
	save_model(file, model)
	loaded = load_model(file)
	reference = Seshat.TOML.parsefile(joinpath(DATA, "pylaia_onnxruntime.toml"))["fixed"]
	outputs = [Seshat.network_output(loaded, fixed_line(width)) for width in reference["widths"]]
	nodes = Seshat.read_onnx(file).nodes
	@test (Seshat.labels(loaded), loaded.settings == model.settings, state_values(loaded) == state_values(model),
		outputs == [Seshat.network_output(model, fixed_line(width)) for width in reference["widths"]],
		[count(n -> n.op == op, nodes) for op in ("Conv", "BatchNormalization", "MaxPool", "ReduceMean", "LSTM", "LogSoftmax")],
		size.(outputs, 2), [[argmax(column) - 1 for column in eachcol(o)] for o in outputs]) ==
		(["", "a", " ", "b", "c"], true, true, true, [2, 1, 1, 4, 2, 1], reference["steps"], reference["labels"])
	# each probability within 1e-5 of ONNX Runtime's
	@test maximum(abs.(reduce(vcat, [maximum(o; dims = 1)[:] for o in outputs]) .- reduce(vcat, reference["maximum"]))) <= 1e-5
end

@testset "PyLaia: a model's specification and the best model of a training" begin
	# the sequencer none-2, after pooling the height by 2: lines 4 rows high, which load_model reads without being told
	model = Seshat.PyLaiaRecogniser(small_laia(:none, :leaky_relu, Random.MersenneTwister(4)), ["", "a", " ", "ꝑ", "<unk>"], 4,
		small_settings("none-2"), "small")
	run, models = mktempdir(), mktempdir()
	@test_throws ArgumentError best_model_path(run)  # no training has kept a model
	# a training's best model, as training_progress keeps it for a PyLaia model
	save_model(joinpath(run, Seshat.saved_name(model, "best")), model)
	saved = save_best_model(run, models, "tuned")
	onnx = save_model(joinpath(models, "tuned.onnx"), model)
	described(path) = (s = model_specification(path); (s.task, s.architecture, s.height, s.channels, s.alphabet))
	x = rand(Random.MersenneTwister(5), Float32, 4, 12)
	@test (relpath(best_model_path(run), run), relpath(saved, models), relpath(model_save_path(models, "tuned", model), models),
		sort(readdir(saved)), described(saved), described(onnx), Seshat.network_output(load_model(saved), x) == Seshat.network_output(model, x)) ==
		("best", "tuned", "tuned", ["model", "syms.txt", "weights.ckpt"], ("recognition", "LaiaCRNN", 4, 1, ["a", " ", "ꝑ", "<unk>"]),
			("recognition", "LaiaCRNN", 4, 1, ["a", " ", "ꝑ", "<unk>"]), true)
	@test_throws ArgumentError save_best_model(run, models, "tuned")  # the name is taken
end

@testset "PyLaia: lines at their own height" begin
	# fixed_laia's network, whose sequencer avgpool-4 pools the height, saved as PyLaia publishes it: a folder that does
	# not keep the height of the lines, which load_model reads as a model that reads each line at its own height
	model = fixed_laia()
	folder, file = joinpath(mktempdir(), "fixed"), joinpath(mktempdir(), "fixed.onnx")
	save_model(folder, model)
	loaded = load_model(folder)
	save_model(file, loaded)
	reference = Seshat.TOML.parsefile(joinpath(DATA, "pylaia_onnxruntime.toml"))["fixed_heights"]
	lines = [fixed_line(width, height) for (width, height) in zip(reference["widths"], reference["heights"])]
	alone = [Seshat.network_output(loaded, x) for x in lines]
	together = Seshat.network_outputs(loaded, lines)
	# a line cut from a page, read in grey and unscaled, and one row high, padded to the 2 rows the network reads
	cut = rand(Random.MersenneTwister(6), UInt8, 3, 40, 7)
	@test (loaded.height, model_specification(folder).height, size(Seshat.line_image(loaded, cut)),
		Seshat.line_image(loaded, cut) == Seshat.grey(cut), size(Seshat.line_image(loaded, cut[:, :, 1:1])),
		[size(x)[1:2] for x in Seshat.padded_lines(lines)], [first(input) for input in Seshat.read_onnx(file).inputs],
		[Seshat.network_output(load_model(file), x) for x in lines] == alone, size.(alone, 2),
		[[argmax(column) - 1 for column in eachcol(o)] for o in alone]) ==
		(0, 0, (40, 7), true, (40, 2), [(31, 17), (31, 17), (31, 17)], ["image", "widths", "heights"], true, reference["steps"],
			reference["labels"])
	# each probability within 1e-5 of ONNX Runtime's, and the lines read together within 1e-6 of each read alone
	@test maximum(abs.(reduce(vcat, [maximum(o; dims = 1)[:] for o in alone]) .- reduce(vcat, reference["maximum"]))) <= 1e-5
	@test maximum(maximum(abs.(a .- t)) for (a, t) in zip(alone, together)) <= 1e-6
end

@testset "PyLaia: the model's tensors, summary and checks" begin
	# fixed_laia's trained weights, counted by hand: the first convolution 3 × 3 × 1 × 3 = 27 without bias and its batch
	# normalisation's 3 + 3; the second 3 × 3 × 3 × 2 + 2 = 56; each direction of each LSTM layer 16 × 8 + 16 × 4 + 16 + 16
	# = 224, four of them; the output 5 × 8 + 5 = 45: 1,030 in all, the running mean and variance not trained
	model = fixed_laia()
	tensors = weight_tensors(model)
	@test (Seshat.trained_weights(model), length(tensors), first(tensors).name, first(tensors).shape, tensors[4].name, last(tensors).name,
		sum(t -> t.count, tensors)) == (1030, 25, "conv.0.conv.weight", [3, 1, 3, 3], "conv.0.batchnorm.running_mean", "linear.bias", 1036)
	folder = joinpath(mktempdir(), "fixed")
	save_model(folder, model)
	loaded = load_model(folder)
	summary = joinpath(mktempdir(), "fixed.weights.json")
	write_model_summary(summary, loaded; name = "Fixed", code = "FIX1", source = folder)
	described = JSON.parsefile(summary)
	# The code given to the model in its record, and none without one
	@test (described["record"]["name"], described["record"]["code"], model_record(loaded; source = folder)["code"]) == ("Fixed", "FIX1", nothing)
	@test (described["architecture"], described["input"]["height"], length(described["labels"])) == ("LaiaCRNN", 0, 5)
	@test model_record(loaded; name = "Fixed", source = folder)["sha256"] == bytes2hex(open(Seshat.SHA.sha256, joinpath(folder, "weights.ckpt")))
	# Every tensor of weights.ckpt where the network expects it; a, b and c among the labels, d not: 1 of the 8 letters
	checks = check_model(loaded; text = "abc ab ca d", source = folder)
	@test (checks.architecture_matches, length(checks.architecture), checks.alphabet_matches, checks.coverage.lacking,
		checks.coverage.share) == (true, 25, true, ['d' => 1], 1 / 8)
end

@testset "Views of one reading" begin
	# fixed_laia reads the lines of a page once, its outputs kept: decoded, the text recognise_pages reads
	model = load_model(let folder = joinpath(mktempdir(), "fixed"); save_model(folder, fixed_laia()); folder; end)
	pages = read_pages([joinpath(DATA, "page.alto.xml")])
	outputs = redirect_stdout(devnull) do
		read_pages_outputs(model, pages)
	end
	@test (ctc_trained(model), length(outputs), [p.text for p in recognise(outputs[1])] == [p.text for p in only(recognise_pages(model, pages))]) ==
		(true, 1, true)
	# Two views of two pages of two lines, differing on page b's second line alone
	named = [(image = "/x/a.png",), (image = "/x/b.png",)]
	line(text) = (text = text,)
	plain, other = [[line("ab"), line("cd")], [line("ef"), line("gh")]], [[line("ab"), line("cd")], [line("ef"), line("gk")]]
	@test view_readings(named, other) == Dict("a" => ["ab", "cd"], "b" => ["ef", "gk"])
	file = tempname()
	open(io -> redirect_stdout(() -> show_view_differences(named, ["Plain" => plain, "Other" => other]), io), file, "w")
	printed = read(file, String)
	@test printed == "b.png, line 2:\n  Plain  gh\n  Other  gk\n1 of 4 lines differ between the views\n  Other: 1 lines changed from Plain\n"
	@test_throws ArgumentError show_view_differences(named, ["Plain" => plain])
end

if haskey(ENV, "SESHAT_TEST_PYLAIA")
	@testset "PyLaia: Himanis as ONNX" begin
		model = load_model(HIMANIS)
		file = joinpath(mktempdir(), "himanis.onnx")
		save_model(file, model)
		loaded = load_model(file)
		reference = Seshat.TOML.parsefile(joinpath(DATA, "pylaia_onnxruntime.toml"))["himanis"]
		output = Seshat.network_output(loaded, Seshat.network_input(loaded, Seshat.line_image(loaded, read_image(joinpath(DATA, "trocr_line.png")))))
		original, saved = Dict(Seshat.pylaia_state(model)), Dict(Seshat.pylaia_state(loaded))
		@test (count(k -> saved[k].shape == original[k].shape && saved[k].values == original[k].values, keys(original)), loaded.kept["epoch"],
			loaded.kept["global_step"], [argmax(column) - 1 for column in eachcol(output)]) == (50, 133, 326249, reference["labels"])
		# each probability within 1e-5 of ONNX Runtime's
		@test maximum(abs.(maximum(output; dims = 1)[:] .- reference["maximum"])) <= 1e-5
	end

	@testset "PyLaia: Himanis saved" begin
		model = load_model(HIMANIS)
		folder = joinpath(mktempdir(), "himanis")
		save_model(folder, model)
		original = Seshat.read_pytorch_object(joinpath(HIMANIS, "weights.ckpt"))["state_dict"]
		saved = Seshat.read_pytorch_object(joinpath(folder, "weights.ckpt"))
		same = [typeof(saved["state_dict"][k]) == typeof(v) && saved["state_dict"][k].shape == v.shape && saved["state_dict"][k].values == v.values
			for (k, v) in original]
		reread = load_model(folder)
		input = Seshat.network_input(model, Seshat.line_image(model, read_image(joinpath(DATA, "trocr_line.png"))))
		@test (length(saved["state_dict"]), count(same), saved["epoch"], saved["global_step"],
			read(joinpath(folder, "syms.txt")) == read(joinpath(HIMANIS, "syms.txt")),
			Seshat.network_output(reread, input) == Seshat.network_output(model, input)) == (50, 50, 133, 326249, true, true)
	end
end
