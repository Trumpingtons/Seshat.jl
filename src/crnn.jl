# Achim Rabus's CRNNs (on Hugging Face as achimrabus/crnn-ctc-church-slavonic and its other models), the network of
# PyLaia's LaiaCRNN written in his own PyTorch: convolution blocks (a 3×3 convolution with a bias, batch normalisation,
# a leaky ReLU of slope 0.2 and, where its pool size is not 0, 2×2 max pooling), the features of each column, channel
# after channel, a bidirectional LSTM of several layers and a linear output, read with CTC, on lines scaled to 128 rows
# and taken to −1 to 1, as his code (polyscriptor at its commit 35cf406, inference_pylaia_native.py) computes them. Read
# as a PyLaiaRecogniser, Seshat's port of PyLaia, from the folder he publishes: its weights in best_model.pt, its
# symbols in symbols.txt and its settings in model_config.json, without Python or PyTorch, no code of its files run.

"""
	is_crnn_folder(path) -> Bool

Whether `path` is the folder of one of Achim Rabus's CRNNs as he publishes them: `best_model.pt`, `symbols.txt` and
`model_config.json`.
"""
is_crnn_folder(path::AbstractString) =
	isdir(path) && all(f -> isfile(joinpath(path, f)), ("best_model.pt", "symbols.txt", "model_config.json"))

"""
	load_crnn(folder; name = basename(folder)) -> PyLaiaRecogniser

One of Achim Rabus's CRNNs from its `folder` ([`is_crnn_folder`](@ref)), as a PyLaia model, whose network it is
but for three things, which its settings say: the bias of each convolution, which PyLaia's convolutions before a batch
normalisation have not, taken into the normalisation's running mean (the mean less the bias), which gives the same
output; the slope of its leaky ReLUs, 0.2 (`cnn_leaky_slope`), not PyTorch's default 0.01; and its lines taken to −1
to 1, x/127.5 − 1, not inverted (`input_normalisation`, `"centred"`). Its lines are scaled to 128 rows by Pillow's
Lanczos filter, as his code scales them. Its labels are those of `symbols.txt`, which his checkpoint repeats. PyTorch's
dropout between the layers of his LSTM is PyLaia's before each of them, which only fine-tuning uses.
"""
function load_crnn(folder::AbstractString; name::AbstractString = basename(rstrip(folder, '/')))
	is_crnn_folder(folder) ||
		throw(ArgumentError("$(folder) is not the folder of a CRNN of Achim Rabus: it needs best_model.pt, symbols.txt and model_config.json."))
	config = JSON.parsefile(joinpath(folder, "model_config.json"))
	source = joinpath(folder, "best_model.pt")
	checkpoint = read_pytorch_object(source)
	checkpoint isa AbstractDict && haskey(checkpoint, "model_state_dict") || error("$(source) holds no model_state_dict.")
	state = Dict{String, Any}(String(k) => v for (k, v) in checkpoint["model_state_dict"])
	named = Dict{String, Tensor}(k => v for (k, v) in state if v isa Tensor)
	codec = read_syms(joinpath(folder, "symbols.txt"))
	filters, pools = Int.(config["cnn_filters"]), Int.(config["cnn_poolsize"])
	height = Int(config["img_height"])
	rows = height ÷ 2^count(>(0), pools)
	dropout = Float64(config["dropout"])
	leaky = PickleGlobal("torch.nn.modules.activation", "LeakyReLU")
	settings = Dict{String, Any}("num_input_channels" => 1, "num_output_labels" => length(codec),
		"cnn_num_features" => filters, "cnn_kernel_size" => fill(3, length(filters)), "cnn_stride" => fill(1, length(filters)),
		"cnn_dilation" => fill(1, length(filters)), "cnn_activation" => fill(leaky, length(filters)),
		"cnn_poolsize" => [p > 0 ? 2 : 0 for p in pools], "cnn_dropout" => fill(0, length(filters)),
		"cnn_batchnorm" => fill(true, length(filters)), "image_sequencer" => "none-$(rows)",
		"rnn_units" => Int(config["rnn_hidden"]), "rnn_layers" => Int(config["rnn_layers"]), "rnn_dropout" => dropout,
		"lin_dropout" => dropout, "rnn_type" => PickleGlobal("torch.nn.modules.rnn", "LSTM"), "vertical_text" => false,
		"use_masks" => false, "cnn_leaky_slope" => 0.2, "input_normalisation" => "centred")
	tensors = Dict{String, Tensor}()
	tracked = Dict{String, Int64}()
	for (i, (conv, norm, to)) in enumerate(crnn_blocks(pools))
		bias = tensor(named, conv * "bias", (filters[i],), source)
		tensors[to * "conv.weight"] = named[conv * "weight"]
		mean = tensor(named, norm * "running_mean", (filters[i],), source)
		tensors[to * "batchnorm.running_mean"] = Tensor([filters[i]], mean .- bias)
		for key in ("running_var", "weight", "bias")
			tensors[to * "batchnorm." * key] = named[norm * key]
		end
		counted = get(state, norm * "num_batches_tracked", nothing)
		counted isa LongTensor && length(counted.values) == 1 && (tracked[to * "batchnorm.num_batches_tracked"] = only(counted.values))
	end
	for (key, value) in named
		startswith(key, "rnn.") && (tensors[key] = value)
		startswith(key, "fc.") && (tensors["linear." * key[4:end]] = value)
	end
	kept = Dict{String, Any}("tracked" => tracked)
	get(checkpoint, "epoch", nothing) isa Integer && (kept["epoch"] = Int(checkpoint["epoch"]))
	pylaia_model(settings, tensors, codec, kept, height, String(name), joinpath(folder, "model_config.json"), source)
end

"""
The architecture of the CRNN of Achim Rabus in `folder`, as [`model_specification`](@ref) gives it, read without its
weights: a recognition model of the architecture `"CRNN"`, its input grey (one channel), as high as `model_config.json`
gives it, and as its `alphabet` the text of each of its labels after the blank, from `symbols.txt`.
"""
function crnn_specification(folder::AbstractString)
	config = JSON.parsefile(joinpath(folder, "model_config.json"))
	codec = read_syms(joinpath(folder, "symbols.txt"))
	(task = "recognition", architecture = "CRNN", vgsl = "", height = Int(config["img_height"]), channels = 1,
		layers = vgsl_layer.(SubString{String}[]), alphabet = codec[2:end], normalisation = nothing,
		classes = Dict{String, Vector{String}}(), class_mapping = Dict{String, Dict{String, Int}}(), topline = nothing,
		bounding_regions = String[], widths = Int[])
end

"""
The prefixes of the tensors of each convolution block of a CRNN of the pool sizes `pools`: its convolution's and its
batch normalisation's, as his PyTorch `Sequential` numbers them (a convolution, a batch normalisation, a leaky ReLU
and, where the pool size is not 0, a max pooling), and PyLaia's (`conv.0.` for the first).
"""
function crnn_blocks(pools::AbstractVector{<:Integer})
	at = cumsum([0; [p > 0 ? 4 : 3 for p in pools[1:end - 1]]])
	[("cnn.$(a).", "cnn.$(a + 1).", "conv.$(i - 1).") for (i, a) in enumerate(at)]
end

"""
The shapes of the tensors of the CRNN in `folder`, as its `best_model.pt` gives them, by the names PyLaia gives them:
each block's convolution weights and batch normalisation, its LSTM's as they are, its output layer's as `linear.`; the
bias of each convolution, which Seshat takes into the running mean of the normalisation after it, left out, as are the
batches each normalisation counted.
"""
function crnn_shapes(folder::AbstractString)
	config = JSON.parsefile(joinpath(folder, "model_config.json"))
	checkpoint = read_pytorch_object(joinpath(folder, "best_model.pt"))
	state = Dict{String, Vector{Int}}(String(k) => collect(Int, v.shape) for (k, v) in checkpoint["model_state_dict"] if v isa Tensor)
	shapes = Dict{String, Vector{Int}}()
	for (conv, norm, to) in crnn_blocks(Int.(config["cnn_poolsize"]))
		haskey(state, conv * "weight") && (shapes[to * "conv.weight"] = pop!(state, conv * "weight"))
		pop!(state, conv * "bias", nothing)
		for key in ("running_mean", "running_var", "weight", "bias")
			haskey(state, norm * key) && (shapes[to * "batchnorm." * key] = pop!(state, norm * key))
		end
	end
	for (key, shape) in state
		shapes[startswith(key, "fc.") ? "linear." * key[4:end] : key] = shape
	end
	shapes
end
