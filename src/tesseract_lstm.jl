# Tesseract's LSTM networks computed in Julia, as Tesseract 5.1.0 computes them on an ARM processor (its FAST_FLOAT
# build, in Float32): a model of tessdata_best read from its .traineddata file, its network, its characters
# (unicharset) and the recoder that turns the network's codes into characters. Each layer is computed as Tesseract's
# own code computes it: the dot products in the order of its NEON kernel, tanh and the logistic function from its
# tables, the random numbers it puts beyond the borders of a convolution from its generator and seed.

# ---------------------------------------------------------------------------------------------------------------------
# Reading Tesseract's serialised objects (TFile): little-endian numbers, strings as a length and their bytes
# ---------------------------------------------------------------------------------------------------------------------

mutable struct TessFile
	data::Vector{UInt8}
	position::Int
end

TessFile(data::Vector{UInt8}) = TessFile(data, 0)

function tess_read(file::TessFile, ::Type{T}) where {T <: Union{Int8, UInt8, Int16, Int32, UInt32, Int64, UInt64, Float32, Float64}}
	n = sizeof(T)
	file.position + n <= length(file.data) || error("A model of Tesseract ends before its network does.")
	value = ltoh(reinterpret(T, file.data[file.position + 1:file.position + n])[1])
	file.position += n
	value
end

function tess_read(file::TessFile, ::Type{T}, count::Integer) where {T}
	n = sizeof(T) * count
	file.position + n <= length(file.data) || error("A model of Tesseract ends before its network does.")
	values = ltoh.(collect(reinterpret(T, file.data[file.position + 1:file.position + n])))
	file.position += n
	values
end

function tess_read(file::TessFile, ::Type{String})
	length = Int(tess_read(file, UInt32))
	text = String(file.data[file.position + 1:file.position + length])
	file.position += length
	text
end

# ---------------------------------------------------------------------------------------------------------------------
# The network: Tesseract's kinds of layer, read as Network::CreateFromFile reads them
# ---------------------------------------------------------------------------------------------------------------------

# The names Tesseract writes for its kinds of layer, in the order of its NetworkType
const TESS_TYPE_NAMES = ["Invalid", "Input", "Convolve", "Maxpool", "Parallel", "Replicated", "ParBidiLSTM",
	"DepParUDLSTM", "Par2dLSTM", "Series", "Reconfig", "RTLReversed", "TTBReversed", "XYTranspose", "LSTM", "SummLSTM",
	"Logistic", "LinLogistic", "LinTanh", "Tanh", "Relu", "Linear", "Softmax", "SoftmaxNoCTC", "LSTMSoftmax",
	"LSTMBinarySoftmax", "TensorFlow"]

# Network flags: a learning rate of its own for each layer of a Series or Parallel, and Adam
const TESS_LAYER_SPECIFIC_LR = 64
const TESS_ADAM = 128

"""What every layer of Tesseract's network writes before its own data: its kind, training state, flags and sizes."""
struct TessHeader
	kind::String
	training::Int8
	backprop::Int8
	flags::Int32
	ni::Int32
	no::Int32
	weights::Int32
	name::String
end

abstract type TessLayer end

struct TessInput <: TessLayer
	header::TessHeader
	# batch, height, width, depth and loss type, as StaticShape
	shape::NTuple{5, Int32}
end

"""A Series or Parallel (of any kind): its layers, and their learning rates when the network keeps one for each."""
struct TessPlumbing <: TessLayer
	header::TessHeader
	layers::Vector{TessLayer}
	learning_rates::Vector{Float32}
end

"""A reversed or transposed layer (RTLReversed, TTBReversed, XYTranspose): its layer, and its learning rate when the
network keeps one for each layer."""
struct TessReversed <: TessLayer
	header::TessHeader
	layer::TessLayer
	learning_rates::Vector{Float32}
end

struct TessConvolve <: TessLayer
	header::TessHeader
	half_x::Int32
	half_y::Int32
end

"""Maxpool, or Reconfig, which puts a rectangle of steps side by side as the features of one."""
struct TessReconfig <: TessLayer
	header::TessHeader
	x_scale::Int32
	y_scale::Int32
end

"""
A matrix of weights, as WeightMatrix keeps it: `weights` (inputs + 1, outputs), each column the weights of one output,
its bias last, in Float32 as Tesseract computes with it, read from the doubles of the file; `mode`, the byte of flags
the file gives it (Adam, doubles); and, for a network saved to go on training, the updates and Adam's sums.
"""
struct TessWeights
	weights::Matrix{Float32}
	mode::UInt8
	updates::Union{Nothing, Matrix{Float32}}
	squares::Union{Nothing, Matrix{Float32}}
end

struct TessFullyConnected <: TessLayer
	header::TessHeader
	weights::TessWeights
end

"""An LSTM: the weights of its gates CI, GI, GF1 and GO (and GFS, two-dimensional), and its softmax, if it has one."""
struct TessLSTM <: TessLayer
	header::TessHeader
	na::Int32
	gates::Vector{TessWeights}
	softmax::Union{Nothing, TessFullyConnected}
end

tess_kind(layer::TessLayer) = layer.header.kind

const TESS_INT8 = 0x01
const TESS_ADAM_MODE = 0x04
const TESS_DOUBLE = 0x80

"""A GENERIC_2D_ARRAY of doubles: its two sizes, its empty value and its values, row by row; as Float32, transposed."""
function tess_matrix(file::TessFile)
	rows, columns = Int(tess_read(file, UInt32)), Int(tess_read(file, UInt32))
	tess_read(file, Float64) # the value of an empty element
	values = tess_read(file, Float64, rows * columns)
	# Row i of Tesseract's array (an output) becomes column i
	Float32.(reshape(values, columns, rows))
end

function tess_weights(file::TessFile, training::Bool)
	mode = tess_read(file, UInt8)
	mode & TESS_DOUBLE != 0 || error("This model of Tesseract keeps its weights in an older format, which Tesseract 5 reads only in double precision.")
	mode & TESS_INT8 == 0 || error("This model of Tesseract keeps its weights as 8-bit integers (tessdata_fast): Seshat reads the models of tessdata_best.")
	weights = tess_matrix(file)
	updates = squares = nothing
	if training
		updates = tess_matrix(file)
		mode & TESS_ADAM_MODE != 0 && (squares = tess_matrix(file))
	end
	TessWeights(weights, mode, updates, squares)
end

"""The next layer of a network, as Network::CreateFromFile reads it."""
function tess_layer(file::TessFile)
	code = tess_read(file, Int8)
	kind = code == 0 ? tess_read(file, String) : TESS_TYPE_NAMES[code + 1]
	kind in TESS_TYPE_NAMES || error("Tesseract has no kind of layer $(repr(kind)).")
	training = tess_read(file, Int8)
	# A layer in any state but TS_ENABLED (1) is read as disabled
	training = training == 1 ? Int8(1) : Int8(0)
	backprop = tess_read(file, Int8) != 0 ? Int8(1) : Int8(0)
	flags = tess_read(file, Int32)
	ni, no, count = tess_read(file, Int32), tess_read(file, Int32), tess_read(file, Int32)
	name = tess_read(file, String)
	header = TessHeader(kind, training, backprop, flags, ni, no, count, name)
	trains = training == 1
	if kind == "Input"
		shape = ntuple(_ -> tess_read(file, Int32), 5)
		return TessInput(header, shape)
	elseif kind == "Convolve"
		half_x, half_y = tess_read(file, Int32), tess_read(file, Int32)
		header = TessHeader(kind, training, backprop, flags, ni, ni * (2half_x + 1) * (2half_y + 1), count, name)
		return TessConvolve(header, half_x, half_y)
	elseif kind in ("Maxpool", "Reconfig")
		x_scale, y_scale = tess_read(file, Int32), tess_read(file, Int32)
		header = TessHeader(kind, training, backprop, flags, ni, kind == "Maxpool" ? ni : ni * x_scale * y_scale, count, name)
		return TessReconfig(header, x_scale, y_scale)
	elseif kind in ("Parallel", "Replicated", "ParBidiLSTM", "DepParUDLSTM", "Par2dLSTM", "Series")
		layers = TessLayer[tess_layer(file) for _ in 1:tess_read(file, UInt32)]
		rates = flags & TESS_LAYER_SPECIFIC_LR != 0 ? tess_read(file, Float32, Int(tess_read(file, UInt32))) : Float32[]
		return TessPlumbing(header, layers, rates)
	elseif kind in ("RTLReversed", "TTBReversed", "XYTranspose")
		layers = [tess_layer(file) for _ in 1:tess_read(file, UInt32)]
		length(layers) == 1 || error("A reversed layer of Tesseract holds one layer, not $(length(layers)).")
		rates = flags & TESS_LAYER_SPECIFIC_LR != 0 ? tess_read(file, Float32, Int(tess_read(file, UInt32))) : Float32[]
		return TessReversed(header, only(layers), rates)
	elseif kind in ("LSTM", "SummLSTM", "LSTMSoftmax", "LSTMBinarySoftmax")
		na = tess_read(file, Int32)
		gates = TessWeights[]
		# CI, GI, GF1, GO; GFS too in a two-dimensional LSTM, after GF1, known once CI gives the size of the state
		push!(gates, tess_weights(file, trains))
		ns = size(gates[1].weights, 2)
		nf = kind == "LSTMSoftmax" ? no : kind == "LSTMBinarySoftmax" ? ceil(Int, log2(no)) : 0
		two_dimensional = na - nf == ni + 2ns
		two_dimensional && error("Two-dimensional LSTMs are not in the models of tessdata_best, and Seshat does not compute them.")
		for _ in 2:4
			push!(gates, tess_weights(file, trains))
		end
		softmax = kind in ("LSTMSoftmax", "LSTMBinarySoftmax") ? tess_layer(file)::TessFullyConnected : nothing
		return TessLSTM(header, na, gates, softmax)
	elseif kind in ("Logistic", "LinLogistic", "LinTanh", "Tanh", "Relu", "Linear", "Softmax", "SoftmaxNoCTC")
		return TessFullyConnected(header, tess_weights(file, trains))
	end
	error("Seshat does not compute Tesseract's layers of kind $(kind).")
end

# ---------------------------------------------------------------------------------------------------------------------
# Characters: the unicharset (its characters and their properties) and the recoder (UnicharCompress)
# ---------------------------------------------------------------------------------------------------------------------

"""
A character of Tesseract's unicharset: its text (`" "` for the space, NULL in the file), its normalised form, its
properties (alphabetic, lower and upper case, digit, punctuation), its script, its other case and its mirror (as
indices from 0), and its direction; and the line of the file it was read from, written back as it was.
"""
struct TessCharacter
	text::String
	normed::String
	properties::UInt32
	script::String
	other_case::Int
	direction::Int
	mirror::Int
	line::String
end

tess_isalpha(c::TessCharacter) = c.properties & 0x1 != 0
tess_islower(c::TessCharacter) = c.properties & 0x2 != 0
tess_isupper(c::TessCharacter) = c.properties & 0x4 != 0
tess_isdigit(c::TessCharacter) = c.properties & 0x8 != 0
tess_ispunctuation(c::TessCharacter) = c.properties & 0x10 != 0

"""The unicharset of a model, as UNICHARSET::load_via_fgets reads it: one line for each character after their count."""
function tess_unicharset(text::AbstractString)
	lines = split(text, '\n')
	count = parse(Int, strip(first(lines)))
	characters = TessCharacter[]
	for id in 0:count - 1
		line = String(lines[id + 2])
		fields = split(line)
		unichar = String(fields[1])
		properties = parse(UInt32, fields[2]; base = 16)
		rest = fields[3:end]
		script, other_case, direction, mirror, normed = "Common", id, 0, id, ""
		# The full form: its metrics (min_bottom,max_bottom,min_top,max_top,width,...) as one field with commas, then
		# script, other case, direction, mirror and normed form; shorter forms leave some out
		if !isempty(rest) && occursin(',', rest[1])
			rest = rest[2:end]
		end
		length(rest) >= 1 && (script = String(rest[1]))
		length(rest) >= 2 && (other_case = parse(Int, rest[2]))
		length(rest) >= 3 && (direction = parse(Int, rest[3]))
		length(rest) >= 4 && (mirror = parse(Int, rest[4]))
		length(rest) >= 5 && (normed = String(rest[5]))
		other_case < count || (other_case = id)
		mirror < count || (mirror = id)
		text_ = unichar == "NULL" ? " " : unichar
		push!(characters, TessCharacter(text_, isempty(normed) ? text_ : normed, properties, script, other_case,
			direction, mirror, line))
	end
	characters
end

"""
The recoder of a model (UnicharCompress): `codes`, the code (one or more labels of the network, from 0) of each
character of the unicharset by its id; `decoder`, each code back to its character; `first_codes`, the labels a
code can start with; `next_codes` and `final_codes`, for each prefix of a code, the labels that continue it to a
longer prefix or end it as a character.
"""
struct TessRecoder
	codes::Vector{Vector{Int}}
	normalised::Vector{Int8}
	decoder::Dict{Vector{Int}, Int}
	is_first::BitVector
	next_codes::Dict{Vector{Int}, Vector{Int}}
	final_codes::Dict{Vector{Int}, Vector{Int}}
	code_range::Int
end

function tess_recoder(file::TessFile)
	count = Int(tess_read(file, UInt32))
	codes, normalised = Vector{Vector{Int}}(undef, count), Vector{Int8}(undef, count)
	for i in 1:count
		normalised[i] = tess_read(file, Int8)
		length = Int(tess_read(file, Int32))
		codes[i] = Int.(tess_read(file, Int32, length))
	end
	tess_recoder(codes, normalised)
end

# As UnicharCompress::SetupDecoder: the decoder, and the codes that may follow each prefix
function tess_recoder(codes::Vector{Vector{Int}}, normalised::Vector{Int8})
	code_range = maximum(maximum, filter(!isempty, codes); init = -1) + 1
	decoder = Dict{Vector{Int}, Int}()
	is_first = falses(code_range)
	next_codes = Dict{Vector{Int}, Vector{Int}}()
	final_codes = Dict{Vector{Int}, Vector{Int}}()
	for (id, code) in enumerate(codes)
		isempty(code) && continue
		decoder[code] = id - 1
		is_first[code[1] + 1] = true
		# The prefix without the last label ends with it; the shorter prefixes are walked back until one is known,
		# in the order SetupDecoder walks them, which sets the order of the lists
		len = lastindex(code) - 1
		list = get(final_codes, code[1:len], nothing)
		if list === nothing
			final_codes[code[1:len]] = [code[len + 1]]
			while (len -= 1) >= 0
				next = get(next_codes, code[1:len], nothing)
				if next === nothing
					next_codes[code[1:len]] = [code[len + 1]]
				else
					code[len + 1] in next || push!(next, code[len + 1])
					break
				end
			end
		else
			code[len + 1] in list || push!(list, code[len + 1])
		end
	end
	TessRecoder(codes, normalised, decoder, is_first, next_codes, final_codes, code_range)
end

# ---------------------------------------------------------------------------------------------------------------------
# The model: its network and characters, as LSTMRecognizer::DeSerialize reads them from a .traineddata file
# ---------------------------------------------------------------------------------------------------------------------

"""
A recognition model of Tesseract (LSTMRecognizer): its `network`; its `spec`, the VGSL specification it was built
from; its training flags and iterations (`sample_iteration` seeds its random numbers); `null_char`, the label of the
blank; Adam's beta, the learning rate and the momentum it was trained with; its characters and recoder; and the
other parts of its file, by their number in Tesseract's table of contents, kept to write it back.
"""
struct TessModel
	network::TessLayer
	spec::String
	training_flags::Int32
	training_iteration::Int32
	sample_iteration::Int32
	null_char::Int32
	adam_beta::Float32
	learning_rate::Float32
	momentum::Float32
	characters::Vector{TessCharacter}
	recoder::TessRecoder
	parts::Dict{Int, Vector{UInt8}}
end

const TESS_RECODING = 64 # training flag TF_COMPRESS_UNICHARSET
const TESS_INT_MODE = 1 # training flag TF_INT_MODE, the weights as 8-bit integers

"""All the parts of a .traineddata file, by their number in Tesseract's table of contents."""
function tesseract_part_bytes(path::AbstractString)
	parts = tesseract_parts(path)
	Dict(number => tesseract_part(path, range) for (number, range) in parts)
end

"""
	read_tesseract_model(path) -> TessModel

The recognition model of the .traineddata file at `path`: its LSTM network (part 17), its characters (part 21) and
its recoder (part 22), read as Tesseract reads them.
"""
function read_tesseract_model(path::AbstractString)
	parts = tesseract_part_bytes(path)
	haskey(parts, 17) || error("$(path) holds no LSTM network: it is a model of Tesseract's older engine.")
	(haskey(parts, 21) && haskey(parts, 22)) || error("$(path) lacks the characters or the recoder of its network.")
	file = TessFile(parts[17])
	network = tess_layer(file)
	spec = tess_read(file, String)
	flags = tess_read(file, Int32)
	training_iteration, sample_iteration = tess_read(file, Int32), tess_read(file, Int32)
	null_char = tess_read(file, Int32)
	adam_beta, learning_rate, momentum = tess_read(file, Float32), tess_read(file, Float32), tess_read(file, Float32)
	characters = tess_unicharset(String(copy(parts[21])))
	flags & TESS_RECODING != 0 || error("$(path) does not recode its characters, as the models of tessdata_best do.")
	recoder = tess_recoder(TessFile(parts[22]))
	TessModel(network, spec, flags, training_iteration, sample_iteration, null_char, adam_beta, learning_rate,
		momentum, characters, recoder, parts)
end

# ---------------------------------------------------------------------------------------------------------------------
# Tesseract's arithmetic: its random numbers, its tables of tanh and the logistic function, its dot product
# ---------------------------------------------------------------------------------------------------------------------

"""
Tesseract's random numbers (TRand): the C++ standard library's minstd_rand, x ← 48271 x mod (2³¹ - 1), seeded with
a 64-bit number cut to the 32 bits of its state, as libc++ seeds it.
"""
mutable struct TessRandom
	state::UInt32
end

function TessRandom(seed::Integer)
	s = UInt32(UInt64(seed) & 0xffffffff) % UInt32(2147483647)
	TessRandom(s == 0 ? UInt32(1) : s)
end

"""The random numbers of a model as LSTMRecognizer::SetRandomSeed sets them: seeded by its sample iteration, one drawn."""
function tess_random(model::TessModel)
	random = TessRandom(reinterpret(UInt64, Int64(model.sample_iteration) * Int64(0x10000001)))
	tess_int(random)
	random
end

function tess_int(random::TessRandom)
	random.state = UInt32((UInt64(random.state) * 48271) % 2147483647)
	Int32(random.state)
end

"""A random number in [-range, range], as TRand::SignedRand computes it in double precision."""
tess_signed(random::TessRandom, range::Float64 = 1.0) = range * 2.0 * tess_int(random) / 2147483647 - range

const TESS_TABLE_SIZE = 4096
const TESS_SCALE = 256f0
# The tables of functions.cpp, written by generate_lut.py: tanh and the logistic function at i/256, in Float32
const TESS_TANH = Float32[tanh(i / 256.0) for i in 0:TESS_TABLE_SIZE - 1]
const TESS_LOGISTIC = Float32[1 / (1 + exp(-i / 256.0)) for i in 0:TESS_TABLE_SIZE - 1]

"""tanh as Tesseract computes it: from its table, linearly interpolated between i/256 and (i+1)/256."""
function tess_tanh(x::Float32)
	x < 0 && return -tess_tanh(-x)
	x *= TESS_SCALE
	index = unsafe_trunc(UInt32, x)
	index >= TESS_TABLE_SIZE - 1 && return 1f0
	@inbounds a, b = TESS_TANH[index + 1], TESS_TANH[index + 2]
	a + (b - a) * (x - Float32(index))
end

"""The logistic function as Tesseract computes it, from its table."""
function tess_logistic(x::Float32)
	x < 0 && return 1f0 - tess_logistic(-x)
	x *= TESS_SCALE
	index = unsafe_trunc(UInt32, x)
	index >= TESS_TABLE_SIZE - 1 && return 1f0
	@inbounds a, b = TESS_LOGISTIC[index + 1], TESS_LOGISTIC[index + 2]
	a + (b - a) * (x - Float32(index))
end

"""
The dot product of `w[:, column]` (its first `n` values) and `u`, as Tesseract's DotProductNEON computes it: eight
products at a time fused into two vectors of four sums, each summed in pairs, then the rest added one by one.
"""
@inline function tess_dot(w::Matrix{Float32}, column::Int, u::AbstractVector{Float32}, n::Int)
	a1 = a2 = a3 = a4 = b1 = b2 = b3 = b4 = 0f0
	k = 0
	base = (column - 1) * size(w, 1)
	@inbounds while n - k > 7
		a1 = fma(w[base + k + 1], u[k + 1], a1)
		a2 = fma(w[base + k + 2], u[k + 2], a2)
		a3 = fma(w[base + k + 3], u[k + 3], a3)
		a4 = fma(w[base + k + 4], u[k + 4], a4)
		b1 = fma(w[base + k + 5], u[k + 5], b1)
		b2 = fma(w[base + k + 6], u[k + 6], b2)
		b3 = fma(w[base + k + 7], u[k + 7], b3)
		b4 = fma(w[base + k + 8], u[k + 8], b4)
		k += 8
	end
	total = ((a1 + a2) + (a3 + a4)) + ((b1 + b2) + (b3 + b4))
	@inbounds while k < n
		total += w[base + k + 1] * u[k + 1]
		k += 1
	end
	total
end

"""The outputs of a matrix of weights on `u`, each its dot product and its bias, as MatrixDotVector computes them."""
function tess_matrix_vector!(v::AbstractVector{Float32}, w::Matrix{Float32}, u::AbstractVector{Float32})
	n = size(w, 1) - 1
	@inbounds for i in axes(w, 2)
		v[i] = tess_dot(w, i, u, n) + w[n + 1, i]
	end
	v
end

"""expf of Apple's libm, which Tesseract's softmax calls."""
tess_exp(x::Float32) = ccall(:expf, Float32, (Float32,), x)

"""The softmax of `v` in place, as SoftmaxInPlace: its largest value subtracted, each exponent at least -86."""
function tess_softmax!(v::AbstractVector{Float32})
	isempty(v) && return v
	largest = maximum(v)
	total = 0f0
	@inbounds for i in eachindex(v)
		p = tess_exp(clamp(v[i] - largest, -86f0, 0f0))
		total += p
		v[i] = p
	end
	if total > 0
		@inbounds for i in eachindex(v)
			v[i] /= total
		end
	end
	v
end

# ---------------------------------------------------------------------------------------------------------------------
# The fast forward pass (exact = false): the same layers, their sums not in Tesseract's order but as Seshat's other
# models take them, through the matrix library of the session (Accelerate on macOS, oneMKL on Intel and AMD processors, else
# OpenBLAS): the products of the inputs of every step one product, the rows of an LSTM (sequences of their own) a step
# at a time together, those of each of Julia's threads, so that the outputs differ from Tesseract's in the last digits
# of single precision
# ---------------------------------------------------------------------------------------------------------------------

"""The outputs (outputs, steps) of a fully connected layer on every step of `input` at once, one product."""
function tess_fast_fc(layer::TessFullyConnected, input::Array{Float32, 3})
	ni, width, height = size(input)
	w = layer.weights.weights
	output = transpose(view(w, 1:ni, :)) * reshape(input, ni, width * height)
	output .+= view(w, ni + 1, :)
	kind = tess_kind(layer)
	for t in axes(output, 2)
		tess_activate!(kind, view(output, :, t))
	end
	output
end

"""
The output of an LSTM (without a softmax of its own) on `input`, the products of the inputs of every step with the
input weights of its four gates one product, then its rows a step at a time together, on Julia's threads. Gives the
output, the gates' activations (4 × states, steps), and with `keep`, as training needs them, the inputs of each step
and the states (else `nothing`), and the four gates' weights side by side.
"""
function tess_fast_lstm(layer::TessLSTM, input::Array{Float32, 3}; keep::Bool = false)
	ni, width, height = size(input)
	ns = size(layer.gates[1].weights, 2)
	na = Int(layer.na)
	no = Int(layer.header.no)
	summary = tess_kind(layer) == "SummLSTM"
	steps = width * height
	# the four gates side by side (inputs + 1, 4 × states): CI, GI, GF, GO
	weights = reduce(hcat, (g.weights for g in layer.gates))
	x = reshape(input, ni, steps)
	nodes = transpose(view(weights, 1:ni, :)) * x
	nodes .+= view(weights, na + 1, :)
	sources = keep ? Matrix{Float32}(undef, na, steps) : nothing
	keep && (sources[1:ni, :] .= x)
	states = keep ? Matrix{Float32}(undef, ns, steps) : nothing
	output = summary ? Array{Float32}(undef, no, 1, height) : Array{Float32}(undef, no, width, height)
	recurrent = permutedims(weights[ni + 1:na, :])
	# the rows are sequences of their own (each starts from a zero state), taken a step at a time together, those of
	# a thread
	parts = collect(Iterators.partition(1:height, cld(height, Threads.nthreads())))
	Threads.@threads for part in parts
		tess_fast_rows!(nodes, states, sources, output, recurrent, part, width, ni, ns, summary)
	end
	output, nodes, sources, states, weights
end

"""
The rows `part` of an LSTM's forward pass (exact = false), a step at a time together: the products of their last
outputs with the recurrent weights `recurrent` (4 × states, states) one product, for a single row too (Accelerate's
is 8 to 13 times as fast as a loop over the columns of the weights at the sizes of tessdata_best); then each gate's
activation in `nodes` (4 × states, steps), which hold the products of the inputs, and the outputs; and in training, the
`states` and the inputs of each step, `sources` (`nothing` in reading).
"""
function tess_fast_rows!(nodes::Matrix{Float32}, states::Union{Nothing, Matrix{Float32}},
		sources::Union{Nothing, Matrix{Float32}}, output::Array{Float32, 3}, recurrent::Matrix{Float32}, part::UnitRange{Int},
		width::Int, ni::Int, ns::Int, summary::Bool)
	m = length(part)
	h, c = zeros(Float32, ns, m), zeros(Float32, ns, m)
	z = zeros(Float32, 4ns, m)
	for x in 1:width
		x > 1 && LinearAlgebra.mul!(z, recurrent, h)
		@inbounds for (j, y) in enumerate(part)
			t = (y - 1) * width + x
			if sources !== nothing
				for i in 1:ns
					sources[ni + i, t] = h[i, j]
				end
			end
			for i in 1:ns
				cg = tess_tanh(nodes[i, t] + z[i, j])
				ig = tess_logistic(nodes[ns + i, t] + z[ns + i, j])
				fg = tess_logistic(nodes[2ns + i, t] + z[2ns + i, j])
				og = tess_logistic(nodes[3ns + i, t] + z[3ns + i, j])
				nodes[i, t], nodes[ns + i, t], nodes[2ns + i, t], nodes[3ns + i, t] = cg, ig, fg, og
				s = clamp(c[i, j] * fg + cg * ig, -100f0, 100f0)
				c[i, j] = s
				states === nothing || (states[i, t] = s)
				h[i, j] = tess_tanh(s) * og
			end
			if summary
				x == width && (@views output[:, 1, y] .= h[:, j])
			else
				@views output[:, x, y] .= h[:, j]
			end
		end
	end
	nothing
end

# ---------------------------------------------------------------------------------------------------------------------
# The forward pass. Data flow as Tesseract's NetworkIO: an array (features, width, height), its steps t taken along
# the width first, then the height
# ---------------------------------------------------------------------------------------------------------------------

"""
	tess_forward(layer, input, random, exact = true) -> Array{Float32, 3}

The output of `layer` on `input` (features, width, height), as its Forward computes it; `random`, Tesseract's random
numbers, drawn where it draws them (beyond the borders of a convolution). With `exact`, every sum in Tesseract's own
order, so that the outputs are Tesseract's to the bit; else by the fast pass, and the layers of a Parallel on Julia's
threads when none of them draws random numbers.
"""
function tess_forward end

tess_forward(layer::TessInput, input::Array{Float32, 3}, random::TessRandom, exact::Bool = true) = input

"""Whether `layer` draws random numbers (a convolution, beyond the borders), so that its layers run in their order."""
tess_draws(layer::TessLayer) = layer isa TessConvolve || (layer isa TessPlumbing && any(tess_draws, layer.layers)) ||
	(layer isa TessReversed && tess_draws(layer.layer))

function tess_forward(layer::TessPlumbing, input::Array{Float32, 3}, random::TessRandom, exact::Bool = true)
	if tess_kind(layer) == "Series"
		x = input
		for sub in layer.layers
			x = tess_forward(sub, x, random, exact)
		end
		return x
	end
	# Parallel: each layer on the same input, their outputs side by side as features
	if !exact && !tess_draws(layer)
		tasks = [Threads.@spawn tess_forward(sub, input, random, false) for sub in layer.layers[2:end]]
		outputs = Array{Float32, 3}[tess_forward(first(layer.layers), input, random, false); fetch.(tasks)]
		return cat(outputs...; dims = 1)
	end
	outputs = [tess_forward(sub, input, random, exact) for sub in layer.layers]
	cat(outputs...; dims = 1)
end

function tess_forward(layer::TessReversed, input::Array{Float32, 3}, random::TessRandom, exact::Bool = true)
	if tess_kind(layer) == "RTLReversed"
		return reverse(tess_forward(layer.layer, reverse(input; dims = 2), random, exact); dims = 2)
	elseif tess_kind(layer) == "TTBReversed"
		return reverse(tess_forward(layer.layer, reverse(input; dims = 3), random, exact); dims = 3)
	end
	permutedims(tess_forward(layer.layer, permutedims(input, (1, 3, 2)), random, exact), (1, 3, 2))
end

function tess_forward(layer::TessConvolve, input::Array{Float32, 3}, random::TessRandom, exact::Bool = true)
	ni, width, height = size(input)
	hx, hy = Int(layer.half_x), Int(layer.half_y)
	ys = 2hy + 1
	output = Array{Float32}(undef, ni * (2hx + 1) * ys, width, height)
	for y in 1:height, x in 1:width
		offset = 0
		for dx in -hx:hx
			if !(1 <= x + dx <= width)
				for i in 1:ys * ni
					output[offset + i, x, y] = Float32(tess_signed(random))
				end
			else
				for dy in -hy:hy
					block = offset + (dy + hy) * ni
					if !(1 <= y + dy <= height)
						for i in 1:ni
							output[block + i, x, y] = Float32(tess_signed(random))
						end
					else
						@views output[block + 1:block + ni, x, y] .= input[:, x + dx, y + dy]
					end
				end
			end
			offset += ys * ni
		end
	end
	output
end

function tess_forward(layer::TessReconfig, input::Array{Float32, 3}, random::TessRandom, exact::Bool = true)
	ni, width, height = size(input)
	xs, ys = Int(layer.x_scale), Int(layer.y_scale)
	ow, oh = width ÷ xs, height ÷ ys
	if tess_kind(layer) == "Maxpool"
		output = Array{Float32}(undef, ni, ow, oh)
		for y in 1:oh, x in 1:ow
			sx, sy = (x - 1) * xs + 1, (y - 1) * ys + 1
			@views output[:, x, y] .= input[:, sx, sy]
			for dx in 0:xs - 1, dy in 0:ys - 1
				(sx + dx <= width && sy + dy <= height) || continue
				for i in 1:ni
					output[i, x, y] < input[i, sx + dx, sy + dy] && (output[i, x, y] = input[i, sx + dx, sy + dy])
				end
			end
		end
		return output
	end
	output = zeros(Float32, ni * xs * ys, ow, oh)
	for y in 1:oh, x in 1:ow, dx in 0:xs - 1, dy in 0:ys - 1
		sx, sy = (x - 1) * xs + 1 + dx, (y - 1) * ys + 1 + dy
		(sx <= width && sy <= height) || continue
		block = (dx * ys + dy) * ni
		@views output[block + 1:block + ni, x, y] .= input[:, sx, sy]
	end
	output
end

function tess_activate!(kind::String, v::AbstractVector{Float32})
	if kind == "Tanh"
		@inbounds for i in eachindex(v)
			v[i] = tess_tanh(v[i])
		end
	elseif kind == "Logistic"
		@inbounds for i in eachindex(v)
			v[i] = tess_logistic(v[i])
		end
	elseif kind == "LinLogistic"
		v .= clamp.(v, 0f0, 1f0)
	elseif kind == "LinTanh"
		v .= clamp.(v, -1f0, 1f0)
	elseif kind == "Relu"
		v .= max.(v, 0f0)
	elseif kind in ("Softmax", "SoftmaxNoCTC")
		tess_softmax!(v)
	end
	v
end

function tess_forward(layer::TessFullyConnected, input::Array{Float32, 3}, random::TessRandom, exact::Bool = true)
	_, width, height = size(input)
	exact || return reshape(tess_fast_fc(layer, input), :, width, height)
	w = layer.weights.weights
	output = Array{Float32}(undef, size(w, 2), width, height)
	for y in 1:height, x in 1:width
		v = @view output[:, x, y]
		tess_matrix_vector!(v, w, @view input[:, x, y])
		tess_activate!(tess_kind(layer), v)
	end
	output
end

function tess_forward(layer::TessLSTM, input::Array{Float32, 3}, random::TessRandom, exact::Bool = true)
	# an LSTM with a softmax of its own, whose output goes back into its next step, by Tesseract's own steps
	exact || layer.softmax !== nothing || return first(tess_fast_lstm(layer, input))
	ni, width, height = size(input)
	ci, gi, gf, go = (g.weights for g in layer.gates)
	ns = size(ci, 2)
	softmax = layer.softmax
	no = Int(layer.header.no)
	nf = Int(layer.na) - ni - ns
	summary = tess_kind(layer) == "SummLSTM"
	output = summary ? Array{Float32}(undef, no, 1, height) : Array{Float32}(undef, no, width, height)
	source = zeros(Float32, Int(layer.na))
	state, out = zeros(Float32, ns), zeros(Float32, ns)
	lines = [zeros(Float32, ns) for _ in 1:4]
	softmax_output = zeros(Float32, softmax === nothing ? 0 : no)
	for y in 1:height
		for x in 1:width
			# The input: the step's features, the softmax of the last step (an LSTM with one), the last output
			@views source[1:ni] .= input[:, x, y]
			nf > 0 && (@views source[ni + 1:ni + nf] .= softmax_output)
			@views source[ni + nf + 1:end] .= out
			tess_matrix_vector!(lines[1], ci, source)
			lines[1] .= tess_tanh.(lines[1])
			tess_matrix_vector!(lines[2], gi, source)
			lines[2] .= tess_logistic.(lines[2])
			tess_matrix_vector!(lines[3], gf, source)
			lines[3] .= tess_logistic.(lines[3])
			tess_matrix_vector!(lines[4], go, source)
			lines[4] .= tess_logistic.(lines[4])
			@inbounds for i in 1:ns
				state[i] *= lines[3][i]
			end
			@inbounds for i in 1:ns
				state[i] += lines[1][i] * lines[2][i]
			end
			state .= clamp.(state, -100f0, 100f0)
			@inbounds for i in 1:ns
				out[i] = tess_tanh(state[i]) * lines[4][i]
			end
			if softmax !== nothing
				tess_matrix_vector!(softmax_output, softmax.weights.weights, out)
				tess_softmax!(softmax_output)
				@views output[:, x, y] .= softmax_output
				if tess_kind(layer) == "LSTMBinarySoftmax"
					best = argmax(softmax_output) - 1
					for i in 1:nf
						softmax_output[i] = (best >> (i - 1)) & 1 == 1 ? 1f0 : 0f0
					end
				end
			elseif summary
				x == width && (@views output[:, 1, y] .= out)
			else
				@views output[:, x, y] .= out
			end
		end
		state .= 0f0
		out .= 0f0
	end
	output
end

# ---------------------------------------------------------------------------------------------------------------------
# The line as the network takes it: scaled to its height by Leptonica (PrepareLSTMInputs), its contrast stretched
# between the black and white of its middle row (NetworkIO::FromPix)
# ---------------------------------------------------------------------------------------------------------------------

"""The height a network takes its lines at (NumInputs), as its input layer gives it."""
tess_height(model::TessModel) = Int(model.network.header.ni)

"""The factor by which a network shortens a line (XScaleFactor): the product of the widths of its pooling."""
tess_x_scale(layer::TessReconfig) = Int(layer.x_scale)
tess_x_scale(layer::TessPlumbing) = tess_kind(layer) == "Series" ? prod(tess_x_scale, layer.layers; init = 1) : tess_x_scale(first(layer.layers))
tess_x_scale(layer::TessReversed) = tess_kind(layer) == "XYTranspose" ? 1 : tess_x_scale(layer.layer)
tess_x_scale(layer::TessLayer) = 1

"""
The fractile of a histogram of the values 0 to 255 below which `fraction` of its values lie, interpolated within
its bucket, as STATS::ile computes it.
"""
function tess_ile(buckets::Vector{Int}, fraction::Float64)
	total = sum(buckets)
	total == 0 && return 0.0
	target = clamp(fraction * total, 1.0, Float64(total))
	s, index = 0, 0
	while index <= length(buckets) - 1 && s < target
		s += buckets[index + 1]
		index += 1
	end
	index > 0 ? index - (s - target) / buckets[index] : 0.0
end

"""
The black and white of a line, as ComputeBlackWhite finds them on its middle row: the first quartile of its local
minima and the third quartile of its local maxima.
"""
function tess_black_white(pix::AbstractMatrix{UInt8})
	width, height = size(pix)
	mins, maxes = zeros(Int, 256), zeros(Int, 256)
	if width >= 3
		y = height ÷ 2 + 1
		previous, current = Int(pix[1, y]), Int(pix[2, y])
		for x in 2:width - 1
			next = Int(pix[x + 1, y])
			if (current < previous && current <= next) || (current <= previous && current < next)
				mins[current + 1] += 1
			end
			if (current > previous && current >= next) || (current >= previous && current > next)
				maxes[current + 1] += 1
			end
			previous, current = current, next
		end
	end
	sum(mins) == 0 && (mins[1] += 1)
	sum(maxes) == 0 && (maxes[256] += 1)
	Float32(tess_ile(mins, 0.25)), Float32(tess_ile(maxes, 0.75))
end

"""The network's input from a line of grey prepared at its height (features, width, height), as FromPix makes it."""
function tess_input(pix::AbstractMatrix{UInt8})
	black, white = tess_black_white(pix)
	contrast = (white - black) / 2f0
	contrast <= 0 && (contrast = 1f0)
	input = Array{Float32}(undef, 1, size(pix)...)
	@inbounds for i in eachindex(pix)
		input[i] = (Float32(pix[i]) - black) / contrast - 1f0
	end
	input
end

"""
	tess_prepare(model, grey) -> Union{Nothing, Tuple{Matrix{UInt8}, Float32}}

A line of grey (width, height) scaled to the network's height as Tesseract scales it (ImageData::PreScale, then
PreparePixInput if it is not yet at that height), and the factor that scaled it; `nothing` when the scaled line is
narrower or lower than the network shortens it by, which Tesseract does not read.
"""
function tess_prepare(model::TessModel, grey::AbstractMatrix{UInt8})
	target = tess_height(model)
	width, height = size(grey)
	(width == 0 || height == 0) && return nothing
	factor = Float32(target) / Float32(height)
	pix = lept_scale(Matrix{UInt8}(grey), factor)
	minimum = tess_x_scale(model.network)
	(size(pix, 1) < minimum || size(pix, 2) < minimum) && return nothing
	size(pix, 2) != target && (pix = lept_scale(pix, Float32(target) / Float32(size(pix, 2))))
	pix, factor
end

"""
The mean of the best output of each step that is not the blank, as LSTMRecognizer::OutputStats computes it in
hundred-and-twenty-sevenths: how sure the network is of its reading.
"""
function tess_output_mean(model::TessModel, output::AbstractMatrix{Float32})
	buckets = zeros(Int, 128)
	for t in axes(output, 2)
		best, score = -1, -floatmax(Float32)
		for i in axes(output, 1)
			output[i, t] > score && (score = output[i, t]; best = i - 1)
		end
		best == model.null_char && continue
		buckets[clamp(unsafe_trunc(Int32, 127f0 * score), 0, 127) + 1] += 1
	end
	total = sum(buckets)
	total == 0 && return 0f0
	Float32((sum((i - 1) * buckets[i] for i in eachindex(buckets)) / total) / 127)
end

"""
	tess_outputs(model, pix; invert = true, exact = false) -> (output, input, inverted)

The network's output (classes, steps) on a line prepared at its height, as LSTMRecognizer::RecognizeLine computes
it: when its mean best output is below one half, the line is read again inverted, and that reading kept if it is
surer. `exact` as [`tess_forward`](@ref).
"""
function tess_outputs(model::TessModel, pix::Matrix{UInt8}; invert::Bool = true, exact::Bool = false)
	input = tess_input(pix)
	output = dropdims(tess_forward(model.network, input, tess_random(model), exact); dims = 3)
	inverted = false
	if invert
		mean = tess_output_mean(model, output)
		if mean < 0.5f0
			inverse_input = tess_input(0xff .- pix)
			inverse = dropdims(tess_forward(model.network, inverse_input, tess_random(model), exact); dims = 3)
			if tess_output_mean(model, inverse) > mean
				output, input, inverted = inverse, inverse_input, true
			end
		end
	end
	output, input, inverted
end
