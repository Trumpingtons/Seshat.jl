# Networks with random weights, each family's drawn as the software it comes from draws them for a model it trains from
# nothing: Kraken's recognition models by its init_weights (kraken/lib/vgsl/model.py), its segmentation models by
# PyTorch's defaults, which Kraken leaves them with.

"""Kraken's default VGSL specification of a recognition model (kraken/configs/vgsl.py), before its output layer."""
const KRAKEN_RECOGNITION_SPEC = "[1,120,0,1 Cr3,13,32 Do0.1,2 Mp2,2 Cr3,13,32 Do0.1,2 Mp2,2 Cr3,9,64 Do0.1,2 Mp2,2 " *
	"Cr3,9,64 Do0.1,2 S1(1x0)1,3 Lbx200 Do0.1,2 Lbx200 Do0.1,2 Lbx200 Do]"

"""Kraken's default VGSL specification of a segmentation model (kraken/configs/vgsl.py), before its output layer."""
const KRAKEN_SEGMENTATION_SPEC = "[1,1800,0,3 Cr7,7,64,2,2 Gn32 Cr3,3,128,2,2 Gn32 Cr3,3,128 Gn32 Cr3,3,256 Gn32 " *
	"Cr3,3,256 Gn32 Lbx32 Lby32 Cr1,1,32 Gn32 Lby32 Lbx32]"

# ---------------------------------------------------------------------------------------------------------------------
# The draws, in PyTorch's layout: a tensor's values row by row (the last dimension fastest), as Tensor keeps them
# ---------------------------------------------------------------------------------------------------------------------

"""`n` values drawn uniformly between `-bound` and `bound`, as PyTorch's `uniform_`."""
uniform_values(rng::Random.AbstractRNG, n::Integer, bound::Real) = Float32.((2 .* rand(rng, Float64, n) .- 1) .* bound)

"""A tensor of `shape` (PyTorch's order) drawn uniformly between `-bound` and `bound`."""
uniform_tensor(rng::Random.AbstractRNG, shape, bound::Real) = Tensor(collect(Int, shape), uniform_values(rng, prod(shape), bound))

"""A tensor of `shape` all `value`."""
constant_tensor(shape, value::Real) = Tensor(collect(Int, shape), fill(Float32(value), prod(shape)))

"""
A matrix of `rows` rows and `columns` columns with orthonormal rows or columns, as PyTorch's `orthogonal_`: the Q of the QR
decomposition of a matrix of standard normal values (transposed first when it has fewer rows than columns), each column
of Q multiplied by the sign of the diagonal of R, so that Q is drawn uniformly among such matrices; as a tensor.
"""
function orthogonal_tensor(rng::Random.AbstractRNG, rows::Integer, columns::Integer)
	tall = rows >= columns
	a = randn(rng, Float64, tall ? (rows, columns) : (columns, rows))
	f = LinearAlgebra.qr(a)
	q = Matrix(f.Q) .* permutedims(sign.(LinearAlgebra.diag(f.R)))
	tall || (q = permutedims(q))
	Tensor([rows, columns], Float32.(vec(permutedims(q))))
end

"""
A weight of `shape` (outputs, inputs, kernel...) and its bias as PyTorch's `Conv2d` and `Linear` draw them by default
(`reset_parameters`): Kaiming's uniform draw with `a` = √5, which is uniform within 1/√fan_in, fan_in the inputs times the
size of the kernel, and the bias uniform within the same bound.
"""
function pytorch_default(rng::Random.AbstractRNG, shape)
	bound = 1 / sqrt(prod(shape[2:end]))
	uniform_tensor(rng, shape, bound), uniform_tensor(rng, (shape[1],), bound)
end

# ---------------------------------------------------------------------------------------------------------------------
# Kraken
# ---------------------------------------------------------------------------------------------------------------------

"""
The tensors, in PyTorch's layout under `prefix` as Kraken names them, of a network of the VGSL blocks `blocks` whose
input is `input` (width, height, channels, 1), drawn by `rule`: `:kraken`, Kraken's `init_weights`, which it applies to
a new recognition model, or `:pytorch`, PyTorch's defaults, which a new segmentation model of Kraken keeps. The size of
each layer's input is found by running the layers built so far on `input`.
"""
function random_vgsl_tensors(blocks::Vector{VGSLBlock}, input::Array{Float32, 4}, prefix::AbstractString, rule::Symbol,
		rng::Random.AbstractRNG, source::AbstractString)
	tensors = Dict{String, Tensor}()
	x = input
	key(block, rest) = "$(prefix).nn.$(block.name).$(rest)"
	for block in blocks
		p = block.parameters
		channels = size(x, 3)
		if block.kind === :conv || (block.kind === :output && p.dim == 2)
			(kh, kw), out = block.kind === :conv ? (p.kernel, p.out) : ((1, 1), p.out)
			shape = (out, channels, kh, kw)
			if rule === :kraken
				# Kraken: every parameter of a convolution uniform within 0.1
				tensors[key(block, "co.weight")] = uniform_tensor(rng, shape, 0.1)
				tensors[key(block, "co.bias")] = uniform_tensor(rng, (out,), 0.1)
			else
				tensors[key(block, "co.weight")], tensors[key(block, "co.bias")] = pytorch_default(rng, shape)
			end
		elseif block.kind === :output
			# the inputs of the output layer are the channels of the last layer, the height being 1 by then
			size(x, 2) == 1 || error("The output layer of $(source) takes $(size(x, 2)) rows: the network must leave a height of 1 before it.")
			if rule === :kraken
				# Kraken: Xavier's uniform draw, within √(6 / (inputs + outputs)), and a bias of 0
				tensors[key(block, "lin.weight")] = uniform_tensor(rng, (p.out, channels), sqrt(6 / (p.out + channels)))
				tensors[key(block, "lin.bias")] = constant_tensor((p.out,), 0)
			else
				tensors[key(block, "lin.weight")], tensors[key(block, "lin.bias")] = pytorch_default(rng, (p.out, channels))
			end
		elseif block.kind === :groupnorm
			tensors[key(block, "layer.weight")] = constant_tensor((channels,), 1)
			tensors[key(block, "layer.bias")] = constant_tensor((channels,), 0)
		elseif block.kind === :lstm
			h = p.hidden
			for reverse in (false, true)
				s = reverse ? "_reverse" : ""
				ih_name, hh_name = lstm_bias_names(block.name, reverse)
				for (name, columns) in (("weight_ih_l0$(s)", channels), ("weight_hh_l0$(s)", h))
					# PyTorch's default, uniform within 1/√hidden; Kraken's, orthogonal
					tensors[key(block, "layer.$(name)")] = rule === :kraken ? orthogonal_tensor(rng, 4h, columns) :
						uniform_tensor(rng, (4h, columns), 1 / sqrt(h))
				end
				for name in (ih_name, hh_name)
					bias = uniform_tensor(rng, (4h,), 1 / sqrt(h))
					# Kraken: the forget gate's bias 1 (Jozefowicz et al., 2015), the second of PyTorch's gates (i, f, g, o)
					rule === :kraken && (bias.values[h + 1:2h] .= 1)
					tensors["$(prefix).$(name)"] = bias
				end
			end
		end
		# the layer as it is read, to give the input of the next
		layer = only(first(safetensors_layers([block], tensors, prefix, source)))
		x = layer(x)
	end
	tensors
end

"""The input of a network of the VGSL specification `vgsl` whose input shape is (`height`, `width`, `channels`), to find the sizes of its layers: 64 columns when its width is free, 120 rows when its height is."""
vgsl_probe(height::Integer, width::Integer, channels::Integer) =
	zeros(Float32, width == 0 ? 64 : width, height == 0 ? 120 : height, channels, 1)

"""The labels of a new recognition model: the blank, `""`, then each of `characters` once, in their order."""
function new_codec(characters, source::AbstractString)
	texts = characters isa AbstractString ? [string(c) for c in characters] : String[String(c) for c in characters]
	any(isempty, texts) && throw(ArgumentError("The characters of $(source) include an empty text."))
	vcat("", unique(texts))
end

"""
	new_model(LineRecogniser, characters; vgsl = KRAKEN_RECOGNITION_SPEC, separator = nothing, rng = Random.default_rng()) -> LineRecogniser

A recognition model in Kraken's format with random weights, as Kraken makes one to train from nothing (`ketos train`
without `--load`): the network of the VGSL specification `vgsl`, Kraken's default when none is given, with an output
layer (`O1c`) of a label for each of `characters` (a string, each of its characters a label, or a vector of texts) and
the blank, its weights drawn by Kraken's `init_weights`:

- convolutions: every weight and bias uniform between -0.1 and 0.1;
- the output layer (linear): Xavier's uniform draw, between ±√(6 / (inputs + outputs)), and a bias of 0;
- LSTMs: the input and recurrent weights of each gate orthogonal matrices; the biases PyTorch's, uniform between
  ±1/√hidden, but for the forget gate's, 1 (Jozefowicz et al., 2015), so that the network keeps its state at first;
- group normalisation: a scale of 1 and a shift of 0.

[`fine_tune`](@ref) then trains it on transcribed pages, as it fine-tunes a model, and [`save_model`](@ref) writes it as
Kraken saves a model, which Kraken reads. With `separator`, each label is a token of texts in which `separator` parts
the tokens ([`with_token_separator`](@ref)). `rng` draws the weights: a seeded one gives the same model each time.

```julia
model = new_model(LineRecogniser, "abcdefghijklmnopqrstuvwxyz "; rng = Random.Xoshiro(1))
```
"""
function new_model(::Type{LineRecogniser}, characters; vgsl::AbstractString = KRAKEN_RECOGNITION_SPEC,
		separator::Union{Nothing, AbstractString} = nothing, rng::Random.AbstractRNG = Random.default_rng())
	source = "the new model"
	codec = new_codec(characters, source)
	spec = String(strip(vgsl))
	(startswith(spec, "[") && endswith(spec, "]")) || throw(ArgumentError("$(repr(vgsl)) is not a VGSL specification in brackets."))
	# Kraken's output layer, a label for each character and the blank, added unless the specification has one
	spec = occursin(r"\sO(\{\w+\})?1c\d+\]$", spec) ? output_labels(spec, length(codec)) : "[$(spec[2:end - 1]) O1c$(length(codec))]"
	height, width, channels = input_shape(spec, source)
	blocks = vgsl_blocks(spec, source)
	tensors = random_vgsl_tensors(blocks, vgsl_probe(height, width, channels), "", :kraken, rng, source)
	layers, biases = safetensors_layers(blocks, tensors, "", source)
	metadata = Dict{String, Any}("model_type" => ["recognition"], "seg_type" => "baselines", "metrics" => Any[])
	model = LineRecogniser(layers, codec, height, channels, spec, metadata, UInt8[], "", biases)
	with_token_separator(model, separator)
end

"""
	new_model(BaselineSegmenter; baselines = ["default"], regions = String[], vgsl = KRAKEN_SEGMENTATION_SPEC, topline = false, rng = Random.default_rng()) -> BaselineSegmenter

A segmentation model in Kraken's format with random weights, as Kraken makes one to train from nothing (`ketos
segtrain` without `--load`): the network of the VGSL specification `vgsl`, Kraken's default when none is given, with
an output layer (`O2l`) of a heatmap for each kind of object: the starts and ends of lines (Kraken's `aux` classes, 0 and
1), then each of the kinds of line `baselines` and of region `regions`, numbered on from 2 in that order, as Kraken
numbers the kinds it finds in its training pages. `topline` marks a model that finds the line above the letters, as for
Hebrew, rather than the baseline. Kraken leaves the weights of a new segmentation model as PyTorch draws them, which
they are here:

- convolutions, the output layer among them: Kaiming's uniform draw of PyTorch, each weight and bias uniform within
  1/√fan_in, fan_in the inputs times the size of the kernel;
- LSTMs: every weight and bias uniform within 1/√hidden;
- group normalisation: a scale of 1 and a shift of 0.

[`fine_tune`](@ref) then trains it on pages with their lines and regions, whose kinds are to be those of `baselines`
and `regions` (a line of no kind is of the kind `"default"`), or else are fitted to them by its `resize`; and
[`save_model`](@ref) writes it as Kraken saves a segmentation model. A page as large as Kraken's default height, 1,800
rows, takes minutes an epoch.
"""
function new_model(::Type{BaselineSegmenter}; baselines = ["default"], regions = String[],
		vgsl::AbstractString = KRAKEN_SEGMENTATION_SPEC, topline::Bool = false, rng::Random.AbstractRNG = Random.default_rng())
	source = "the new segmentation model"
	lines, areas = String.(collect(baselines)), String.(collect(regions))
	isempty(lines) && isempty(areas) && throw(ArgumentError("A segmentation model finds at least one kind of line or region."))
	allunique(vcat(lines, areas)) || throw(ArgumentError("The kinds of line and region of a segmentation model each have a name of their own."))
	mapping = Dict{String, Dict{String, Int}}("aux" => Dict("_start_separator" => 0, "_end_separator" => 1),
		"baselines" => Dict(name => 1 + i for (i, name) in enumerate(lines)),
		"regions" => Dict(name => 1 + length(lines) + i for (i, name) in enumerate(areas)))
	classes = 2 + length(lines) + length(areas)
	spec = String(strip(vgsl))
	(startswith(spec, "[") && endswith(spec, "]")) || throw(ArgumentError("$(repr(vgsl)) is not a VGSL specification in brackets."))
	spec = occursin(r"\sO(\{\w+\})?2l\d+\]$", spec) ? replace(spec, r"2l\d+\]$" => "2l$(classes)]") : "[$(spec[2:end - 1]) O2l$(classes)]"
	height, width, channels = input_shape(spec, source)
	blocks = vgsl_blocks(spec, source)
	tensors = random_vgsl_tensors(blocks, vgsl_probe(height, width, channels), "", :pytorch, rng, source)
	layers, biases = safetensors_layers(blocks, tensors, "", source)
	metadata = Dict{String, Any}("model_type" => ["segmentation"], "class_mapping" => mapping, "topline" => topline,
		"metrics" => Any[])
	baseline_segmenter(layers, spec, metadata, "", biases, source)
end

# ---------------------------------------------------------------------------------------------------------------------
# PyLaia
# ---------------------------------------------------------------------------------------------------------------------

"""
The settings of LaiaCRNN as `pylaia-htr-create-model` writes them by default (PyLaia 1.1's CreateCRNNArgs, without a
fixed height of the lines, so with its adaptive pooling, `avgpool-16`): four convolution blocks of 16, 16, 32 and 32
features, 3 by 3, with leaky ReLUs, the first three max-pooled by 2; three bidirectional LSTMs of 256 units; a dropout
of 0.5 before each LSTM and before the linear layer.
"""
const PYLAIA_DEFAULTS = Dict{String, Any}("num_input_channels" => 1, "vertical_text" => false,
	"cnn_num_features" => Any[16, 16, 32, 32], "cnn_kernel_size" => Any[3, 3, 3, 3], "cnn_stride" => Any[1, 1, 1, 1],
	"cnn_dilation" => Any[1, 1, 1, 1], "cnn_activation" => Any[PickleGlobal("torch.nn.modules.activation", "LeakyReLU") for _ in 1:4],
	"cnn_poolsize" => Any[2, 2, 2, 0], "cnn_dropout" => Any[0.0, 0.0, 0.0, 0.0], "cnn_batchnorm" => Any[false, false, false, false],
	"rnn_layers" => 3, "rnn_units" => 256, "rnn_dropout" => 0.5, "rnn_type" => PickleGlobal("torch.nn.modules.rnn", "LSTM"),
	"lin_dropout" => 0.5, "image_sequencer" => "avgpool-16")

"""A setting of LaiaCRNN as PyLaia keeps it: an activation of the convolution blocks named by its class in `torch.nn` (`"ReLU"`) as that class, others as they are."""
function pylaia_setting(key::AbstractString, value)
	key == "cnn_activation" || return value isa Union{AbstractVector, Tuple} ? Any[v for v in value] : value
	named(v) = v isa AbstractString ? PickleGlobal("torch.nn.modules.activation", String(v)) : v
	value isa Union{AbstractVector, Tuple} ? Any[named(v) for v in value] : named(value)
end

"""
	new_model(PyLaiaRecogniser, characters; settings = Dict(), height = 0, name = "new", rng = Random.default_rng()) -> PyLaiaRecogniser

A PyLaia model with random weights, as `pylaia-htr-create-model` makes one to train from nothing: LaiaCRNN of PyLaia's
default settings ([`PYLAIA_DEFAULTS`](@ref Seshat.PYLAIA_DEFAULTS)), each of which `settings` may change by its name in
PyLaia (`"cnn_batchnorm" => [true, true, true, true]`, `"rnn_units" => 128`, an activation by its class in `torch.nn`,
`"ReLU"`), with an output for each of `characters` (a string, each of its characters a label, or a vector of texts) and
the blank. PyLaia draws no weight of its own: they are PyTorch's defaults,

- convolutions and the linear layer: Kaiming's uniform draw of PyTorch, each weight and bias uniform within
  1/√fan_in, fan_in the inputs times the size of the kernel;
- LSTMs: every weight and bias uniform within 1/√units;
- batch normalisation: a scale of 1 and a shift of 0, its running mean 0 and variance 1.

Lines are read at their own height (`height` 0), or scaled to `height`; with a sequencer of no pooling (`"none-<rows>"`),
the lines are as high as it takes. [`fine_tune`](@ref) trains it, and [`save_model`](@ref) writes it as PyLaia
publishes a model, which PyLaia reads and trains further.
"""
function new_model(::Type{PyLaiaRecogniser}, characters; settings::AbstractDict = Dict{String, Any}(), height::Integer = 0,
		name::AbstractString = "new", rng::Random.AbstractRNG = Random.default_rng())
	source = "the new PyLaia model"
	codec = new_codec(characters, source)
	s = Dict{String, Any}(PYLAIA_DEFAULTS)
	for (key, value) in settings
		haskey(PYLAIA_DEFAULTS, String(key)) || throw(ArgumentError("LaiaCRNN has no setting $(key)."))
		s[String(key)] = pylaia_setting(String(key), value)
	end
	s["num_output_labels"] = length(codec)
	tensors = Dict{String, Tensor}()
	channels = Int(s["num_input_channels"])
	for i in 0:length(s["cnn_num_features"]) - 1
		at(key) = (v = s[key]; v isa AbstractVector ? v[i + 1] : v)
		out = Int(at("cnn_num_features"))
		kh, kw = pylaia_pair(at("cnn_kernel_size"))
		weight, bias = pytorch_default(rng, (out, channels, kh, kw))
		tensors["conv.$(i).conv.weight"] = weight
		if at("cnn_batchnorm") === true
			# PyLaia's convolution has no bias before a batch normalisation
			for (key, value) in (("weight", 1), ("bias", 0), ("running_mean", 0), ("running_var", 1))
				tensors["conv.$(i).batchnorm.$(key)"] = constant_tensor((out,), value)
			end
		else
			tensors["conv.$(i).conv.bias"] = bias
		end
		channels = out
	end
	sequencer = match(r"-(?<rows>[1-9][0-9]*)$", string(s["image_sequencer"]))
	sequencer === nothing && throw(ArgumentError("$(repr(s["image_sequencer"])) is not a sequencer of PyLaia, as avgpool-16."))
	units = Int(s["rnn_units"])
	inputs = parse(Int, sequencer[:rows]) * channels
	for l in 0:Int(s["rnn_layers"]) - 1, suffix in ("", "_reverse")
		tensors["rnn.weight_ih_l$(l)$(suffix)"] = uniform_tensor(rng, (4units, l == 0 ? inputs : 2units), 1 / sqrt(units))
		tensors["rnn.weight_hh_l$(l)$(suffix)"] = uniform_tensor(rng, (4units, units), 1 / sqrt(units))
		tensors["rnn.bias_ih_l$(l)$(suffix)"] = uniform_tensor(rng, (4units,), 1 / sqrt(units))
		tensors["rnn.bias_hh_l$(l)$(suffix)"] = uniform_tensor(rng, (4units,), 1 / sqrt(units))
	end
	tensors["linear.weight"], tensors["linear.bias"] = pytorch_default(rng, (length(codec), 2units))
	pylaia_model(s, tensors, codec, Dict{String, Any}("tracked" => Dict{String, Int64}()), height == 0 ? nothing : height,
		String(name), source, source)
end
