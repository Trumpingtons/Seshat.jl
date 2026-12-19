# Ported from Kraken 7.2 (kraken/lib/ppocr: backbone.py, necks.py, heads.py, network.py and model.py), Copyright Benjamin
# Kiessling, Apache License 2.0: see NOTICE.md. Kraken builds there the recognition network of PaddleOCR's PP-OCRv6.
# PP-OCRv6, a recognition model of another kind than Kraken's VGSL models: a convolutional backbone (PPLCNetV4) that
# turns the line, in colour and 96 pixels high, into one column of features for every 8 pixels of its width; a neck
# (LightSVTR) of Transformer blocks, in which each column attends to every other column of the line; and a linear
# head, read by CTC as the output of Kraken's VGSL models is. The layers are written as Kraken's modules compute them
# in inference, each batch normalisation with its running mean and variance.

"""
The stages of the backbone and the neck of each size of PP-OCRv6 that Seshat reads (Kraken's `NET_CONFIG_REC` and
`MODEL_VARIANTS`): the stem's middle and output channels; each block of the backbone, by its name, with its kernel,
input and output channels, stride (height, width) and whether it has a squeeze-and-excitation; and the neck's channels,
Transformer blocks, ratio of its MLP's hidden channels and the width of its local convolution.
"""
const PPOCR_VARIANTS = let
	block(stage, k, kernel, in, out, stride, se) = (name = "$(stage).$(k)", kernel = kernel, in = in, out = out, stride = stride, se = se)
	stage(name, specs) = [block(name, k - 1, s...) for (k, s) in enumerate(specs)]
	Dict(
		"small" => (stem = (48, 96), neck = (dims = 120, depth = 2, mlp_ratio = 2.0, kernel = 7), blocks = [
			stage("blocks2", [(3, 96, 96, (1, 1), true)]);
			stage("blocks3", [(3, 96, 96, (1, 1), false), (3, 96, 96, (1, 1), false)]);
			stage("blocks4", [(3, 96, 192, (2, 1), false), (3, 192, 192, (1, 1), true), (3, 192, 192, (1, 1), false),
				(3, 192, 192, (1, 1), true), (3, 192, 192, (1, 1), false), (3, 192, 192, (1, 1), true), (3, 192, 192, (1, 1), false)]);
			stage("blocks5", [(3, 192, 384, (2, 1), false), (3, 384, 384, (1, 1), true), (3, 384, 384, (1, 1), false)])]),
		"medium" => (stem = (64, 128), neck = (dims = 192, depth = 2, mlp_ratio = 4.0, kernel = 7), blocks = [
			stage("blocks2", [(3, 128, 128, (1, 1), true)]);
			stage("blocks3", [(3, 128, 256, (1, 1), false), (3, 256, 256, (1, 1), false), (3, 256, 256, (1, 1), true)]);
			stage("blocks4", [(3, 256, 512, (2, 1), false), (3, 512, 512, (1, 1), true), (3, 512, 512, (1, 1), false),
				(3, 512, 512, (1, 1), true), (3, 512, 512, (1, 1), false), (3, 512, 512, (1, 1), true), (3, 512, 512, (1, 1), false)]);
			stage("blocks5", [(3, 512, 768, (2, 1), false), (3, 768, 768, (1, 1), true), (3, 768, 768, (1, 1), false)])]))
end

# The heads of attention of each Transformer block of the neck, as Kraken builds them (LightSVTRNeck's default)
const PPOCR_HEADS = 8

"""A batch normalisation in inference: each channel scaled by its running variance and weight, after its running mean."""
struct BatchNorm
	mean::Vector{Float32}
	variance::Vector{Float32}
	weight::Vector{Float32}
	bias::Vector{Float32}
	eps::Float32
end

"""
`x` (width, height, channels, batch) normalised as PyTorch's batch normalisation computes it in inference: each
channel times `weight / sqrt(variance + eps)`, plus `bias - mean` times that.
"""
(norm::BatchNorm)(x::Array{Float32, 4}) = batch_norm(x, norm.mean, norm.variance, norm.weight, norm.bias, norm.eps)

"""
A convolution without bias, then a batch normalisation and an activation (`:none`, `:relu`, `:gelu`, `:silu`):
Kraken's `Conv2DBN`, `ConvBNAct` and `ConvBNLayer`. `weight` is (kernel width, kernel height, input channels of a
group, output channels), `stride` and `pad` (left, right, top, bottom) PyTorch's, and `groups` the groups of channels,
as many as the channels for a depthwise convolution.
"""
struct ConvNorm
	weight::Array{Float32, 4}
	stride::NTuple{2, Int}
	pad::NTuple{4, Int}
	groups::Int
	norm::BatchNorm
	activation::Symbol
end

"""PyTorch's exact GELU, `x / 2 (1 + erf(x / √2))`, in its order of operations."""
gelu(x::Float32) = x * 0.5f0 * (1.0f0 + SpecialFunctions.erf(x * Float32(1 / sqrt(2))))

"""The activation `name` (`:none`, `:relu`, `:gelu`, PyTorch's exact GELU, `:silu`, `:hardsigmoid`) applied to `y`."""
function ppocr_activate(y, name::Symbol)
	name === :none && return y
	name === :relu && return NNlib.relu.(y)
	name === :gelu && return gelu.(y)
	name === :silu && return y .* NNlib.sigmoid.(y)
	name === :hardsigmoid && return clamp.(y .+ 3.0f0, 0.0f0, 6.0f0) ./ 6.0f0
	error("The activation $(name) is not one Seshat computes.")
end

"""The convolution `weight` (without bias) on `x`, with PyTorch's `stride` (height, width), `pad` and `groups`."""
convolve(x::Array{Float32, 4}, weight::Array{Float32, 4}, stride::NTuple{2, Int}, pad::NTuple{4, Int}, groups::Int) =
	NNlib.conv(x, weight; stride = (stride[2], stride[1]), pad = pad, groups = groups, flipped = true)

(layer::ConvNorm)(x::Array{Float32, 4}) =
	ppocr_activate(layer.norm(convolve(x, layer.weight, layer.stride, layer.pad, layer.groups)), layer.activation)

"""
Kraken's `RepDWConv`, the token mixer of a block whose input and output are of the same size: a depthwise convolution
with its batch normalisation (`conv`), plus a depthwise convolution of 1 by 1 (`pointwise`, one weight to a channel),
plus the input, then a batch normalisation (`norm`).
"""
struct RepDepthwise
	conv::ConvNorm
	pointwise::Vector{Float32}
	norm::BatchNorm
end

(layer::RepDepthwise)(x::Array{Float32, 4}) = layer.norm(layer.conv(x) .+ x .* reshape(layer.pointwise, 1, 1, :, 1) .+ x)

"""
Kraken's `SELayer`: each channel scaled by a gate computed from the means of all the channels. Its arrays are of types
`M` and `V` (`Matrix{Float32}` and `Vector{Float32}` as it is read).
"""
struct SqueezeExcitation{M <: AbstractMatrix, V <: AbstractVector}
	weight1::M
	bias1::V
	weight2::M
	bias2::V
	SqueezeExcitation{M, V}(weight1, bias1, weight2, bias2) where {M, V} = new{M, V}(weight1, bias1, weight2, bias2)
end

function SqueezeExcitation(weight1::AbstractMatrix, bias1::AbstractVector, weight2::AbstractMatrix, bias2::AbstractVector)
	w1, b1, w2, b2 = layer_storage(weight1), layer_storage(bias1), layer_storage(weight2), layer_storage(bias2)
	SqueezeExcitation{typeof(w1), typeof(b1)}(w1, b1, w2, b2)
end

function (layer::SqueezeExcitation)(x::Array{Float32, 4})
	means = vec(sum(x; dims = (1, 2))) ./ Float32(size(x, 1) * size(x, 2))
	gate = ppocr_activate(layer.weight2 * NNlib.relu.(layer.weight1 * means .+ layer.bias1) .+ layer.bias2, :hardsigmoid)
	x .* reshape(gate, 1, 1, :, 1)
end

"""
Kraken's `LCNetV4Block`: a token mixer (a depthwise convolution, `RepDepthwise` when the block keeps its size, then a
squeeze-and-excitation or none), then a channel mixer (a convolution of 1 by 1 to twice the channels, GELU, and one
back), added to its input when the block keeps its size (`residual`).
"""
struct LCNetBlock
	token::Union{ConvNorm, RepDepthwise}
	se::Union{SqueezeExcitation, Nothing}
	expand::ConvNorm
	compress::ConvNorm
	residual::Bool
end

function (block::LCNetBlock)(x::Array{Float32, 4})
	x = block.token(x)
	block.se === nothing || (x = block.se(x))
	y = block.compress(block.expand(x))
	block.residual ? x .+ y : y
end

"""
Kraken's `StemBlock`, the stem of the small and medium sizes, which quarters the height and the width: a convolution
of stride 2, then two branches side by side, a max pooling and two convolutions of 2 by 2, each padded at the right
and the bottom, then a convolution of stride 2 and one of 1 by 1.
"""
struct BranchStem
	stem1::ConvNorm
	stem2a::ConvNorm
	stem2b::ConvNorm
	stem3::ConvNorm
	stem4::ConvNorm
end

function (stem::BranchStem)(x::Array{Float32, 4})
	x = stem.stem1(x)
	x2 = stem.stem2b(stem.stem2a(x))
	# a max pooling of 2 by 2 and stride 1, padded at the right and the bottom with -Inf, which never wins
	padded = fill(-Inf32, size(x, 1) + 1, size(x, 2) + 1, size(x, 3), size(x, 4))
	padded[1:size(x, 1), 1:size(x, 2), :, :] = x
	x1 = NNlib.maxpool(padded, (2, 2); stride = 1)
	stem.stem4(stem.stem3(cat(x1, x2; dims = 3)))
end

"""
Buffers that the reading of PP-OCRv6 reuses from line to line on the CPU, one for each part of the network (`buffer`), grown
when a line needs more, so that a page's lines do not allocate their large arrays afresh. One task uses a workspace
at a time.
"""
struct PPOCRWorkspace
	buffers::Dict{Symbol, Vector{Float32}}
end

PPOCRWorkspace() = PPOCRWorkspace(Dict{Symbol, Vector{Float32}}())

"""
The workspace of a reading on a device: each buffer asked for a new array of the kind of `like` (a device's
allocator keeps the memory of the arrays it frees for the next).
"""
struct DeviceWorkspace{A <: AbstractArray}
	like::A
end

"""A workspace of the reading of PP-OCR's networks, on the CPU ([`PPOCRWorkspace`](@ref)) or on a device ([`DeviceWorkspace`](@ref))."""
const Workspace = Union{PPOCRWorkspace, DeviceWorkspace}

"""A workspace for arrays of the kind of `like`: the CPU's, its buffers reused, or a device's."""
workspace_for(like::AbstractArray) = host_array(like) ? PPOCRWorkspace() : DeviceWorkspace(like)

"""
An array of size `dims` over the buffer `name` of `workspace`, grown when it is too small. It holds the buffer's
memory without keeping it alive, so it is used only while `workspace` is, and only until `name` is asked for again.
"""
function buffer(workspace::PPOCRWorkspace, name::Symbol, dims::Vararg{Int, N}) where {N}
	memory = get!(Vector{Float32}, workspace.buffers, name)
	length(memory) < prod(dims) && resize!(memory, prod(dims))
	unsafe_wrap(Array, pointer(memory), dims)
end

buffer(workspace::DeviceWorkspace, name::Symbol, dims::Vararg{Int, N}) where {N} = similar(workspace.like, Float32, dims)

"""
Kraken's `LayerNorm` of the channels of each column of `x` (channels, columns): its `weight` and `bias`, of element type
`T`, and `eps`.
"""
struct LayerNorm{T, V <: AbstractVector{T}}
	weight::V
	bias::V
	eps::T
	LayerNorm{T, V}(weight, bias, eps) where {T, V <: AbstractVector{T}} = new{T, V}(weight, bias, eps)
end

"""
	LayerNorm(weight, bias, eps)

A layer normalisation of the arrays `weight` and `bias`, of the same type, held as they are, `eps` in their element
type; of arrays of other types, in `Vector{Float32}`s.
"""
LayerNorm(weight::V, bias::V, eps::Real) where {T, V <: DenseVector{T}} = LayerNorm{T, V}(weight, bias, T(eps))
LayerNorm(weight::AbstractVector, bias::AbstractVector, eps::Real) = LayerNorm(Vector{Float32}(weight), Vector{Float32}(bias), eps)

"""A layer normalisation of `Float32` weights in the CPU's memory, as the models read with it hold theirs."""
const LayerNorm32 = LayerNorm{Float32, Vector{Float32}}

function (norm::LayerNorm)(x::AbstractMatrix{Float32})
	means = sum(x; dims = 1) ./ Float32(size(x, 1))
	centred = x .- means
	variances = sum(abs2, centred; dims = 1) ./ Float32(size(x, 1))
	centred ./ sqrt.(variances .+ norm.eps) .* norm.weight .+ norm.bias
end

"""
Kraken's `SVTRBlock`, a Transformer block: multi-head self-attention over the columns of the line, then an MLP of
SiLU, each after a layer normalisation and added to its input. `qkv` (three times the channels, channels) gives the
queries, keys and values of all the heads, `heads` of them; `proj` mixes their outputs. Its arrays are of types `M` and
`V` and its layer normalisations of type `L` (`Matrix{Float32}`, `Vector{Float32}` and `LayerNorm32` as it is read).
"""
struct SVTRBlock{L <: LayerNorm, M <: AbstractMatrix, V <: AbstractVector}
	norm1::L
	qkv_weight::M
	qkv_bias::V
	proj_weight::M
	proj_bias::V
	heads::Int
	norm2::L
	fc1_weight::M
	fc1_bias::V
	fc2_weight::M
	fc2_bias::V
	SVTRBlock{L, M, V}(fields...) where {L, M, V} = new{L, M, V}(fields...)
end

function SVTRBlock(norm1::LayerNorm, qkv_weight::AbstractMatrix, qkv_bias::AbstractVector, proj_weight::AbstractMatrix,
		proj_bias::AbstractVector, heads::Integer, norm2::LayerNorm, fc1_weight::AbstractMatrix, fc1_bias::AbstractVector,
		fc2_weight::AbstractMatrix, fc2_bias::AbstractVector)
	m = layer_storage.((qkv_weight, proj_weight, fc1_weight, fc2_weight))
	v = layer_storage.((qkv_bias, proj_bias, fc1_bias, fc2_bias))
	SVTRBlock{typeof(norm1), typeof(m[1]), typeof(v[1])}(norm1, m[1], v[1], m[2], v[2], Int(heads), norm2, m[3], v[3], m[4], v[4])
end

"""
Multi-head self-attention on `x` (channels, columns), as Kraken's `Attention` computes it: for each head, its queries
scaled by the inverse square root of its channels, the softmax over the keys of their products with them, and the
values weighed by it; the heads' outputs one above the other, then mixed by `proj`.
"""
function attention(block::SVTRBlock, x::AbstractMatrix{Float32})
	channels, columns = size(x)
	size_head = channels ÷ block.heads
	scale = Float32(size_head^-0.5)
	qkv = block.qkv_weight * x .+ block.qkv_bias
	out = similar(x)
	for h in 1:block.heads
		rows = (h - 1) * size_head + 1:h * size_head
		q = qkv[rows, :] .* scale
		k = qkv[channels .+ rows, :]
		v = qkv[2channels .+ rows, :]
		# scores (keys, queries): the softmax runs over the keys of each query
		weights = NNlib.softmax(transpose(k) * q; dims = 1)
		out[rows, :] = v * weights
	end
	block.proj_weight * out .+ block.proj_bias
end

"""
`norm` of `x` (channels, columns) into `y`, as [`LayerNorm`](@ref) computes it, in the same order of operations; `y`
may be `x`.
"""
function layer_norm!(y::AbstractMatrix, norm::LayerNorm, x::AbstractMatrix)
	means = sum(x; dims = 1) ./ size(x, 1)
	y .= x .- means
	variances = sum(abs2, y; dims = 1) ./ size(y, 1)
	y .= y ./ sqrt.(variances .+ norm.eps) .* norm.weight .+ norm.bias
end

"""A matrix in the CPU's memory, or a view of one."""
const HostMatrix = Union{Matrix, SubArray{<:Any, 2, <:Array}}

"""
The rows `rows` of `x`: a view of them in the CPU's memory; a copy of them on a device, whose products of matrices
take whole arrays.
"""
row_block(x::HostMatrix, rows::UnitRange{Int}) = view(x, rows, :)
row_block(x::AbstractMatrix, rows::UnitRange{Int}) = x[rows, :]

"""The columns `columns` of `x`: a view of them in the CPU's memory, a copy of them on a device."""
column_block(x::HostMatrix, columns::UnitRange{Int}) = view(x, :, columns)
column_block(x::AbstractMatrix, columns::UnitRange{Int}) = x[:, columns]

"""The product of `a` and `b` written into the rows `rows` of `y`: in place in the CPU's memory, copied there on a device."""
rows_product!(y::Array, rows::UnitRange{Int}, a, b) = LinearAlgebra.mul!(view(y, rows, :), a, b)
rows_product!(y::AbstractMatrix, rows::UnitRange{Int}, a, b) = (y[rows, :] = a * b; y)

"""
`block` on `x` (channels, columns), in place, as `SVTRBlock` computes it, in the same order of operations, its arrays
in the buffers of `workspace`.
"""
function svtr_block!(x::AbstractMatrix{Float32}, block::SVTRBlock, workspace::Workspace)
	channels, columns = size(x)
	normed = layer_norm!(buffer(workspace, :normed, channels, columns), block.norm1, x)
	qkv = LinearAlgebra.mul!(buffer(workspace, :qkv, size(block.qkv_weight, 1), columns), block.qkv_weight, normed)
	qkv .+= block.qkv_bias
	heads = buffer(workspace, :heads, channels, columns)
	scores = buffer(workspace, :scores, columns, columns)
	size_head = channels ÷ block.heads
	scale = Float32(size_head^-0.5)
	for h in 1:block.heads
		rows = (h - 1) * size_head + 1:h * size_head
		q = row_block(qkv, rows)
		q .*= scale
		LinearAlgebra.mul!(scores, transpose(row_block(qkv, channels .+ rows)), q)
		NNlib.softmax!(scores; dims = 1)
		rows_product!(heads, rows, row_block(qkv, 2channels .+ rows), scores)
	end
	mixed = LinearAlgebra.mul!(buffer(workspace, :mixed, channels, columns), block.proj_weight, heads)
	mixed .+= block.proj_bias
	x .+= mixed
	normed = layer_norm!(normed, block.norm2, x)
	hidden = LinearAlgebra.mul!(buffer(workspace, :mlp, size(block.fc1_weight, 1), columns), block.fc1_weight, normed)
	hidden .+= block.fc1_bias
	hidden .= hidden .* NNlib.sigmoid.(hidden)
	mixed = LinearAlgebra.mul!(mixed, block.fc2_weight, hidden)
	mixed .+= block.fc2_bias
	x .+= mixed
end

function (block::SVTRBlock)(x::AbstractMatrix{Float32})
	x = x .+ attention(block, block.norm1(x))
	hidden = ppocr_activate(block.fc1_weight * block.norm2(x) .+ block.fc1_bias, :silu)
	x .+ (block.fc2_weight * hidden .+ block.fc2_bias)
end

"""
Kraken's `LightSVTRNeck`: the backbone's features reduced to the neck's channels by a convolution of 1 by 1, a
depthwise convolution along the line added to them, the Transformer blocks over the columns, a layer normalisation, and
a reduction of the backbone's features by another convolution of 1 by 1 added (`skip`). Gives (channels, columns). Its
Transformer blocks are of type `B` and its layer normalisation of type `L`, which a device holds when the network laid
out for speed reads there; its convolutions, as Kraken's modules compute them, stay in the CPU's memory.
"""
struct LightSVTR{B <: SVTRBlock, L <: LayerNorm}
	reduce::ConvNorm
	local_conv::ConvNorm
	blocks::Vector{B}
	norm::L
	skip::ConvNorm
end

function (neck::LightSVTR)(x::Array{Float32, 4})
	skip = neck.skip(x)
	z = neck.reduce(x)
	z = z .+ neck.local_conv(z)
	# the features (width, 1, channels, 1) as columns (channels, width)
	seq = permutedims(reshape(z, size(z, 1), size(z, 3)))
	for block in neck.blocks
		seq = block(seq)
	end
	seq = neck.norm(seq)
	seq .+ permutedims(reshape(skip, size(skip, 1), size(skip, 3)))
end

# The network laid out for speed, which PP-OCRv6 reads with: the backbone's features channels first (channels, width,
# height), so that a convolution of 1 by 1 is one product of matrices and a depthwise convolution runs along the
# channels in memory; each batch normalisation folded into the convolution before it, and each `RepDepthwise` into
# one depthwise convolution, as PaddleOCR reparametrises it for inference; the full convolutions of the stem run as
# products, a block of rows at a time; GELU and SiLU by Julia's `exp` and SpecialFunctions' `erf`.

const INVERSE_SQRT2 = Float32(1 / sqrt(2))

@inline fast_activation(x, ::Val{:none}) = x
@inline fast_activation(x, ::Val{:relu}) = max(x, zero(x))
@inline fast_activation(x::Float32, ::Val{:gelu}) = x * 0.5f0 * (1.0f0 + SpecialFunctions.erf(x * INVERSE_SQRT2))
@inline fast_activation(x::Float32, ::Val{:silu}) = x / (1.0f0 + exp(-x))
@inline fast_activation(x, ::Val{:hardswish}) = x * clamp(x + 3.0f0, 0.0f0, 6.0f0) / 6.0f0

"""Each value of `y` (channels, ...) plus its channel's `bias`, through the activation `A`, in place."""
function bias_activate!(y::Array{Float32}, bias::Vector{Float32}, ::Val{A}) where {A}
	m = reshape(y, size(y, 1), :)
	@inbounds for p in axes(m, 2)
		@simd for o in axes(m, 1)
			m[o, p] = fast_activation(m[o, p] + bias[o], Val(A))
		end
	end
	y
end

"""
Each value of `y` (channels, ...) plus its channel's `bias`, through the activation `A`, in place, by a broadcast: on
any device.
"""
bias_activate!(y::AbstractArray, bias::AbstractVector, ::Val{A}) where {A} = (y .= fast_activation.(y .+ bias, Val(A)))

function bias_activate!(y::AbstractArray, bias::AbstractVector, activation::Symbol)
	activation === :none && return bias_activate!(y, bias, Val(:none))
	activation === :relu && return bias_activate!(y, bias, Val(:relu))
	activation === :gelu && return bias_activate!(y, bias, Val(:gelu))
	activation === :silu && return bias_activate!(y, bias, Val(:silu))
	activation === :hardswish && return bias_activate!(y, bias, Val(:hardswish))
	error("The activation $(activation) is not one Seshat computes.")
end

"""The scale and shift of each channel that the batch normalisation `norm` comes to."""
function folded(norm::BatchNorm)
	scale = norm.weight ./ sqrt.(norm.variance .+ norm.eps)
	scale, norm.bias .- norm.mean .* scale
end

"""The size of the output of a convolution of `kernel` and `stride` (height, width) and `pad` (left, right, top, bottom) on `x` (channels, width, height), with `outputs` channels."""
function convolution_size(x::AbstractArray{Float32, 3}, outputs::Int, kernel::NTuple{2, Int}, stride::NTuple{2, Int}, pad::NTuple{4, Int})
	_, width, height = size(x)
	(kh, kw), (sh, sw), (pl, pr, pt, pb) = kernel, stride, pad
	(outputs, (width + pl + pr - kw) ÷ sw + 1, (height + pt + pb - kh) ÷ sh + 1)
end

"""
A convolution of 1 by 1 with its batch normalisation folded in: `weight` (outputs, inputs), `bias`, `activation`, its
arrays of types `M` and `V` (`Matrix{Float32}` and `Vector{Float32}` as it is read).
"""
struct Pointwise{M <: AbstractMatrix, V <: AbstractVector}
	weight::M
	bias::V
	activation::Symbol
	Pointwise{M, V}(weight, bias, activation) where {M, V} = new{M, V}(weight, bias, activation)
end

function Pointwise(weight::AbstractMatrix, bias::AbstractVector, activation::Symbol)
	w, b = layer_storage(weight), layer_storage(bias)
	Pointwise{typeof(w), typeof(b)}(w, b, activation)
end

function Pointwise(layer::ConvNorm)
	scale, shift = folded(layer.norm)
	Pointwise(permutedims(reshape(layer.weight, size(layer.weight, 3), size(layer.weight, 4))) .* scale, shift, layer.activation)
end

"""`layer` on `x` (channels, width, height) into `y`: one product of matrices, on any device."""
function pointwise!(y::AbstractArray{Float32, 3}, layer::Pointwise, x::AbstractArray{Float32, 3})
	LinearAlgebra.mul!(reshape(y, size(y, 1), :), layer.weight, reshape(x, size(x, 1), :))
	bias_activate!(y, layer.bias, layer.activation)
end

output_size(layer::Pointwise, x::AbstractArray{Float32, 3}) = (size(layer.weight, 1), size(x, 2), size(x, 3))

(layer::Pointwise)(x::AbstractArray{Float32, 3}) = pointwise!(similar(x, Float32, output_size(layer, x)), layer, x)

"""
A depthwise convolution with its batch normalisation folded in: `weight` (channels, kernel width, kernel height),
`bias`, `stride` (height, width), `pad` (left, right, top, bottom) and `activation`, its arrays of types `A` and `V`
(`Array{Float32, 3}` and `Vector{Float32}` as it is read).
"""
struct Depthwise{A <: AbstractArray{<:Real, 3}, V <: AbstractVector}
	weight::A
	bias::V
	stride::NTuple{2, Int}
	pad::NTuple{4, Int}
	activation::Symbol
	Depthwise{A, V}(weight, bias, stride, pad, activation) where {A, V} = new{A, V}(weight, bias, stride, pad, activation)
end

function Depthwise(weight::AbstractArray{<:Real, 3}, bias::AbstractVector, stride::NTuple{2, Int}, pad::NTuple{4, Int}, activation::Symbol)
	w, b = layer_storage(weight), layer_storage(bias)
	Depthwise{typeof(w), typeof(b)}(w, b, stride, pad, activation)
end

function Depthwise(layer::ConvNorm)
	scale, shift = folded(layer.norm)
	kw, kh, _, channels = size(layer.weight)
	Depthwise(permutedims(reshape(layer.weight, kw, kh, channels), (3, 1, 2)) .* scale, shift, layer.stride, layer.pad, layer.activation)
end

"""
`RepDepthwise` as one depthwise convolution: its three branches, the convolution, the one of 1 by 1 and the input,
each linear, added into the kernel, the last two at its centre, and its two batch normalisations folded in.
"""
function Depthwise(layer::RepDepthwise)
	s1, t1 = folded(layer.conv.norm)
	s2, t2 = folded(layer.norm)
	kw, kh, _, channels = size(layer.conv.weight)
	weight = permutedims(reshape(layer.conv.weight, kw, kh, channels), (3, 1, 2)) .* (s1 .* s2)
	weight[:, (kw + 1) ÷ 2, (kh + 1) ÷ 2] .+= s2 .* (layer.pointwise .+ 1.0f0)
	Depthwise(weight, s2 .* t1 .+ t2, layer.conv.stride, layer.conv.pad, :none)
end

output_size(layer::Depthwise, x::AbstractArray{Float32, 3}) =
	convolution_size(x, size(x, 1), (size(layer.weight, 3), size(layer.weight, 2)), layer.stride, layer.pad)

"""`layer` on `x` (channels, width, height) into `y`."""
function depthwise!(y::Array{Float32, 3}, layer::Depthwise, x::Array{Float32, 3})
	_, kw, kh = size(layer.weight)
	depthwise!(y, layer.weight, x, layer.stride, layer.pad, Val(kw), Val(kh))
	bias_activate!(y, layer.bias, layer.activation)
end

"""
`layer` on `x` (channels, width, height) into `y` on a device: for each place of the kernel, its weights times the
values of the padded map it meets at every output ([`each_place`](@ref)), added to the output, by broadcasts.
"""
function depthwise!(y::AbstractArray{Float32, 3}, layer::Depthwise, x::AbstractArray{Float32, 3})
	channels, kw, kh = size(layer.weight)
	if native_map_convolution(x, layer.weight)
		# a group for each channel, its kernel (width, height, 1, channel) as NNlib takes it
		y .= map_convolution(x, reshape(permutedims(layer.weight, (2, 3, 1)), kw, kh, 1, channels), layer.stride, layer.pad, channels)
		return bias_activate!(y, layer.bias, layer.activation)
	end
	fill!(y, 0.0f0)
	kernel = (size(layer.weight, 3), size(layer.weight, 2))
	each_place(x, size(y, 2), size(y, 3), kernel, layer.stride, layer.pad) do j, i, values
		y .+= view(layer.weight, :, j:j, i:i) .* values
	end
	bias_activate!(y, layer.bias, layer.activation)
end

(layer::Depthwise)(x::AbstractArray{Float32, 3}) = depthwise!(similar(x, Float32, output_size(layer, x)), layer, x)

"""
The places (width × height) from which a map is convolved by the device's own convolution: its fixed cost for each
call pays on the maps of a page, not on those of a line. On Metal, PP-OCRv6's detection of a page 1.5 times as fast by
it, its recognition of six lines 1.2 times as slow, PP-OCRv5's 1.5 times; their maps of hundreds of thousands of places
and of a few thousand.
"""
const NATIVE_MAP_PLACES = 128 * 128

"""
Whether the map `x` (channels, width, height), with weights of the kind of `weight`, is convolved by the device's own
convolution ([`native_convolution`](@ref): Metal.jl's, CUDA.jl's with cuDNN, AMDGPU.jl's): a map of
`NATIVE_MAP_PLACES` places or more.
"""
native_map_convolution(x::AbstractArray{Float32, 3}, weight::AbstractArray) = size(x, 2) * size(x, 3) >= NATIVE_MAP_PLACES &&
	native_convolution(reshape(x, size(x)..., 1), reshape(weight, size(weight, 1), size(weight, 2), :, 1))

"""
The convolution of the map `x` (channels, width, height) by `weight` (kernel width, kernel height, input channels of a
group, outputs), with `stride` (height, width), `pad` (left, right, top, bottom) and `groups`, by NNlib on the device:
the map rearranged as NNlib's (width, height, channels, 1) and the output back as (outputs, width, height), a copy
each, where [`each_place`](@ref) takes a product or a broadcast for each place of the kernel.
"""
function map_convolution(x::AbstractArray{Float32, 3}, weight::AbstractArray{Float32, 4}, stride::NTuple{2, Int}, pad::NTuple{4, Int},
		groups::Int)
	x4 = reshape(permutedims(x, (2, 3, 1)), size(x, 2), size(x, 3), size(x, 1), 1)
	y4 = NNlib.conv(x4, weight; stride = (stride[2], stride[1]), pad, groups, flipped = true)
	permutedims(reshape(y4, size(y4, 1), size(y4, 2), size(y4, 3)), (3, 1, 2))
end

"""
For each place of a kernel of `kernel` (height, width), the column `j` and row `i` of the place and the values of `x`
(channels, width, height), padded with zeros by `pad` (left, right, top, bottom), that it meets at each of
`out_width` by `out_height` outputs at `stride` (height, width), a strided view of the padded map, given to
`f(j, i, values)`; on any device, as [`shifted_convolution`](@ref) takes them.
"""
function each_place(f, x::AbstractArray{Float32, 3}, out_width::Int, out_height::Int, kernel::NTuple{2, Int}, stride::NTuple{2, Int},
		pad::NTuple{4, Int})
	channels, width, height = size(x)
	(kh, kw), (sh, sw), (pl, pr, pt, pb) = kernel, stride, pad
	padded = fill!(similar(x, channels, width + pl + pr, height + pt + pb), 0.0f0)
	view(padded, :, pl + 1:pl + width, pt + 1:pt + height) .= x
	for i in 1:kh, j in 1:kw
		f(j, i, view(padded, :, kernel_places(j, sw, out_width), kernel_places(i, sh, out_height)))
	end
end

"""
The sums of the taps of the kernel `w` (channels, kernel width, kernel height) for channel `c` of `N` outputs side by
side along the width, the first at (`wo`, `ho`), whose taps start at the column `ws0 + 1` and the row `hs0 + 1` of `x`
and all fall inside it, written into `y`. Each output sums its taps in the same order, as one chain of its own, so
that the `N` chains run side by side; the taps are unrolled, so that the loop over the channels it is called in
vectorises.
"""
@generated function depthwise_taps!(y, w, x, c, wo, ho, ws0, hs0, sw, ::Val{KW}, ::Val{KH}, ::Val{N}) where {KW, KH, N}
	sums = [Symbol(:sum, k) for k in 1:N]
	taps = Expr[]
	for i in 1:KH, j in 1:KW
		push!(taps, :(weight = w[c, $j, $i]))
		for k in 1:N
			push!(taps, :($(sums[k]) = muladd(weight, x[c, ws0 + $j + $(k - 1) * sw, hs0 + $i], $(sums[k]))))
		end
	end
	quote
		Base.@_inline_meta
		@inbounds begin
			$([:($(a) = 0.0f0) for a in sums]...)
			$(taps...)
			$([:(y[c, wo + $(k - 1), ho] = $(sums[k])) for k in 1:N]...)
		end
		nothing
	end
end

"""
The depthwise convolution of `x` (channels, width, height) by the kernel `w` (channels, kernel width, kernel height),
of `stride` (height, width) and `pad` (left, right, top, bottom), into `y`: the outputs whose taps all fall inside `x`
four at a time, the others, at the edges, tap by tap, each sum in the same order.
"""
function depthwise!(y::Array{Float32, 3}, w::Array{Float32, 3}, x::Array{Float32, 3}, stride::NTuple{2, Int},
		pad::NTuple{4, Int}, kw::Val{KW}, kh::Val{KH}) where {KW, KH}
	channels, width, height = size(x)
	sh, sw = stride
	pl, _, pt, _ = pad
	out_width, out_height = size(y, 2), size(y, 3)
	# the outputs along the width whose taps all fall inside the input's width
	inside = max(1, cld(pl, sw) + 1):min(out_width, fld(width - KW + pl, sw) + 1)
	@inbounds for ho in 1:out_height
		hs0 = (ho - 1) * sh - pt
		rows_inside = hs0 >= 0 && hs0 + KH <= height
		for wo in 1:out_width
			rows_inside && wo in inside && continue
			ws0 = (wo - 1) * sw - pl
			for c in 1:channels
				y[c, wo, ho] = 0.0f0
			end
			for i in 1:KH
				hs = hs0 + i
				1 <= hs <= height || continue
				for j in 1:KW
					ws = ws0 + j
					1 <= ws <= width || continue
					@simd ivdep for c in 1:channels
						y[c, wo, ho] = muladd(w[c, j, i], x[c, ws, hs], y[c, wo, ho])
					end
				end
			end
		end
		rows_inside || continue
		wo = first(inside)
		while wo + 3 <= last(inside)
			ws0 = (wo - 1) * sw - pl
			@simd ivdep for c in 1:channels
				depthwise_taps!(y, w, x, c, wo, ho, ws0, hs0, sw, kw, kh, Val(4))
			end
			wo += 4
		end
		for v in wo:last(inside)
			ws0 = (v - 1) * sw - pl
			@simd ivdep for c in 1:channels
				depthwise_taps!(y, w, x, c, v, ho, ws0, hs0, sw, kw, kh, Val(1))
			end
		end
	end
	y
end

"""
A full convolution with its batch normalisation folded in, run as products: `weight` (outputs, inputs of all the
places of the kernel, place by place, the channels of a place together), `kernel` and `stride` (height, width), `pad`
(left, right, top, bottom) and `activation`, its arrays of types `M` and `V` (`Matrix{Float32}` and `Vector{Float32}`
as it is read).
"""
struct Dense{M <: AbstractMatrix, V <: AbstractVector}
	weight::M
	bias::V
	kernel::NTuple{2, Int}
	stride::NTuple{2, Int}
	pad::NTuple{4, Int}
	activation::Symbol
	Dense{M, V}(weight, bias, kernel, stride, pad, activation) where {M, V} = new{M, V}(weight, bias, kernel, stride, pad, activation)
end

function Dense(weight::AbstractMatrix, bias::AbstractVector, kernel::NTuple{2, Int}, stride::NTuple{2, Int}, pad::NTuple{4, Int},
		activation::Symbol)
	w, b = layer_storage(weight), layer_storage(bias)
	Dense{typeof(w), typeof(b)}(w, b, kernel, stride, pad, activation)
end

function Dense(layer::ConvNorm)
	scale, shift = folded(layer.norm)
	kw, kh, inputs, outputs = size(layer.weight)
	weight = permutedims(reshape(permutedims(layer.weight, (3, 1, 2, 4)), inputs * kw * kh, outputs)) .* scale
	Dense(weight, shift, (kh, kw), layer.stride, layer.pad, layer.activation)
end

output_size(layer::Dense, x::AbstractArray{Float32, 3}) = convolution_size(x, size(layer.weight, 1), layer.kernel, layer.stride, layer.pad)

"""
`layer` on `x` (channels, width, height) into `y`: the patches of a block of output rows copied side by side into the
buffer `:patch` of `workspace`, then one product.
"""
function dense!(y::Array{Float32, 3}, layer::Dense, x::Array{Float32, 3}, workspace::Workspace)
	channels, width, height = size(x)
	kh, kw = layer.kernel
	sh, sw = layer.stride
	pl, pr, pt, pb = layer.pad
	outputs, out_width, out_height = size(y)
	rows = max(1, 1024 ÷ out_width)
	patch = buffer(workspace, :patch, channels * kw * kh, out_width * rows)
	for first_row in 1:rows:out_height
		n = min(rows, out_height - first_row + 1)
		@inbounds for r in 1:n, i in 1:kh, j in 1:kw
			hs = (first_row + r - 2) * sh + i - pt
			offset = channels * ((j - 1) + kw * (i - 1))
			for wo in 1:out_width
				ws = (wo - 1) * sw + j - pl
				column = (r - 1) * out_width + wo
				if 1 <= hs <= height && 1 <= ws <= width
					copyto!(patch, offset + 1 + (column - 1) * size(patch, 1), x, 1 + channels * ((ws - 1) + width * (hs - 1)), channels)
				else
					fill!(view(patch, offset + 1:offset + channels, column), 0.0f0)
				end
			end
		end
		LinearAlgebra.mul!(reshape(view(y, :, :, first_row:first_row + n - 1), outputs, :), layer.weight, view(patch, :, 1:n * out_width))
	end
	bias_activate!(y, layer.bias, layer.activation)
end

"""
`layer` on `x` (channels, width, height) into `y` on a device: for each place of the kernel, the values of the padded
map it meets at every output ([`each_place`](@ref)) side by side, times the place's weights, one product added to the
output.
"""
function dense!(y::AbstractArray{Float32, 3}, layer::Dense, x::AbstractArray{Float32, 3}, workspace::Workspace)
	channels = size(x, 1)
	kh, kw = layer.kernel
	if native_map_convolution(x, layer.weight)
		# the weights (outputs, channel, then width, then height) as NNlib's kernel (width, height, channels, outputs)
		weight = permutedims(reshape(layer.weight, size(layer.weight, 1), channels, kw, kh), (3, 4, 2, 1))
		y .= map_convolution(x, weight, layer.stride, layer.pad, 1)
		return bias_activate!(y, layer.bias, layer.activation)
	end
	out = reshape(fill!(y, 0.0f0), size(y, 1), :)
	values = buffer(workspace, :patch, channels, size(y, 2), size(y, 3))
	each_place(x, size(y, 2), size(y, 3), layer.kernel, layer.stride, layer.pad) do j, i, places
		values .= places
		offset = channels * ((j - 1) + kw * (i - 1))
		LinearAlgebra.mul!(out, layer.weight[:, offset + 1:offset + channels], reshape(values, channels, :), true, true)
	end
	bias_activate!(y, layer.bias, layer.activation)
end

(layer::Dense)(x::AbstractArray{Float32, 3}) = dense!(similar(x, Float32, output_size(layer, x)), layer, x, workspace_for(x))

"""
The max pooling of 2 by 2 and stride 1 of `x` (channels, width, height), padded at the right and the bottom with
-Inf, into the first channels of `y`.
"""
function same_maxpool!(y::Array{Float32, 3}, x::Array{Float32, 3})
	channels, width, height = size(x)
	@inbounds for h in 1:height, w in 1:width
		right, below = min(w + 1, width), min(h + 1, height)
		@simd for c in 1:channels
			y[c, w, h] = max(x[c, w, h], x[c, right, h], x[c, w, below], x[c, right, below])
		end
	end
	y
end

"""
The max pooling of `same_maxpool!` on a device: the larger of each value and the one at its right (itself at the
last column), then of each of those and the one below it (itself at the last row), by broadcasts; the same values,
the largest of the same four.
"""
function same_maxpool!(y::AbstractArray{Float32, 3}, x::AbstractArray{Float32, 3})
	channels, width, height = size(x)
	across = copy(x)
	width > 1 && (view(across, :, 1:width - 1, :) .= max.(view(x, :, 1:width - 1, :), view(x, :, 2:width, :)))
	out = view(y, 1:channels, :, :)
	out .= across
	height > 1 && (view(out, :, :, 1:height - 1) .= max.(view(across, :, :, 1:height - 1), view(across, :, :, 2:height)))
	y
end

same_maxpool(x::AbstractArray{Float32, 3}) = same_maxpool!(similar(x), x)

"""`layer` on `x` (channels, width, height), in place, on any device."""
function squeeze_excite!(x::AbstractArray{Float32, 3}, layer::SqueezeExcitation)
	means = vec(sum(x; dims = (2, 3))) ./ Float32(size(x, 2) * size(x, 3))
	gate = ppocr_activate(layer.weight2 * NNlib.relu.(layer.weight1 * means .+ layer.bias1) .+ layer.bias2, :hardsigmoid)
	x .*= gate
end

squeeze_excite(layer::SqueezeExcitation, x::AbstractArray{Float32, 3}) = squeeze_excite!(copy(x), layer)

"""
The types of the layers laid out for speed whose arrays are of the kinds of `weight` and `bias`, so that a layer that
may be absent (a squeeze-and-excitation, a downsampling) has a type of the same arrays as the others.
"""
function fast_layer_types(weight::AbstractMatrix, bias::AbstractVector)
	M, V, A = typeof(weight), typeof(bias), typeof(similar(weight, 0, 0, 0))
	(dense = Dense{M, V}, pointwise = Pointwise{M, V}, depthwise = Depthwise{A, V}, se = SqueezeExcitation{M, V})
end

"""
A block of the backbone, laid out for speed (`LCNetBlock`): its token mixer (`token`, of type `D`), its
squeeze-and-excitation (`se`, of type `S`, or `nothing`) and its channel mixer (`expand` and `compress`, of type `P`).
"""
struct FastBlock{D <: Depthwise, S <: SqueezeExcitation, P <: Pointwise}
	token::D
	se::Union{S, Nothing}
	expand::P
	compress::P
	residual::Bool
	FastBlock{D, S, P}(token, se, expand, compress, residual) where {D, S, P} = new{D, S, P}(token, se, expand, compress, residual)
end

FastBlock(token::Depthwise, se::Union{SqueezeExcitation, Nothing}, expand::Pointwise, compress::Pointwise, residual::Bool) =
	FastBlock{typeof(token), fast_layer_types(expand.weight, expand.bias).se, typeof(expand)}(token, se, expand, compress, residual)

FastBlock(block::LCNetBlock) = FastBlock(Depthwise(block.token), block.se, Pointwise(block.expand), Pointwise(block.compress), block.residual)

function (block::FastBlock)(x::AbstractArray{Float32, 3})
	x = block.token(x)
	block.se === nothing || squeeze_excite!(x, block.se)
	y = block.compress(block.expand(x))
	block.residual ? (y .+= x) : y
end

"""
`block` on `x` (channels, width, height), the buffer `name` of `workspace`, its output written over it: the token
mixer into the buffer `:token`, the channel mixer's hidden channels into `:hidden`.
"""
function block!(block::FastBlock, x::AbstractArray{Float32, 3}, name::Symbol, workspace::Workspace)
	token = depthwise!(buffer(workspace, :token, output_size(block.token, x)...), block.token, x)
	block.se === nothing || squeeze_excite!(token, block.se)
	hidden = pointwise!(buffer(workspace, :hidden, output_size(block.expand, token)...), block.expand, token)
	y = pointwise!(buffer(workspace, name, output_size(block.compress, hidden)...), block.compress, hidden)
	block.residual ? (y .+= token) : y
end

"""
The network of a `PPOCRRecogniser`, laid out for speed: its convolutions of types `C` (`Dense`), `P` (`Pointwise`) and
`D` (`Depthwise`), and its blocks of type `B`.
"""
struct FastNetwork{C <: Dense, P <: Pointwise, B <: FastBlock, D <: Depthwise}
	stem::NTuple{4, C}
	stem4::P
	blocks::Vector{B}
	reduce::P
	local_conv::D
	skip::P
end

FastNetwork(stem::BranchStem, blocks::Vector{LCNetBlock}, neck::LightSVTR) =
	FastNetwork((Dense(stem.stem1), Dense(stem.stem2a), Dense(stem.stem2b), Dense(stem.stem3)), Pointwise(stem.stem4),
		FastBlock.(blocks), Pointwise(neck.reduce), Depthwise(neck.local_conv), Pointwise(neck.skip))

"""
	PPOCRRecogniser

A PP-OCRv6 recognition model, of the small or medium size (`variant`), read from a safetensors file Kraken saved, or
one PaddlePaddle published ([`load_paddleocr`](@ref)): its
backbone (`stem` and `blocks`), `neck` and head (`head_weight`, `head_bias`, an output for each label, the blank first),
its `codec` (the text of each label), the `height` it scales its lines to, in colour, and Kraken's `metadata`; and its
network laid out for speed (`fast`), which reads its lines; the tensors it was read from (`tensors`), as
[`weight_tensors`](@ref) gives them; and the workspaces its readings reuse (`workspaces`, one for each thread reading at
a time, guarded by `workspaces_lock`), kept from page to page until [`free_buffers!`](@ref) releases them; the
checksum of the file it was read from (`sha256`, empty when unknown), the counts of training batches of its batch
normalisations (`counts`, by the names of their tensors), which it does not use but saves again; and how it reads a
line (`reading`): `:kraken`, as Kraken prepares the lines of a model it saved, or `:paddleocr`, as PaddleOCR prepares
them for a model PaddlePaddle published. Its neck is of type `N`, its head's arrays of types `M` and `V` and its
network laid out for speed of type `F`, which a device holds when the model reads there; its backbone as Kraken's
modules compute it stays in the CPU's memory.
"""
struct PPOCRRecogniser{N <: LightSVTR, M <: AbstractMatrix, V <: AbstractVector, F <: FastNetwork} <: AbstractRecogniser
	variant::String
	stem::BranchStem
	blocks::Vector{LCNetBlock}
	neck::N
	head_weight::M
	head_bias::V
	codec::Vector{String}
	height::Int
	metadata::Dict{String, Any}
	prefix::String
	tensors::Vector{NamedTuple{(:name, :shape, :dtype, :count), Tuple{String, Vector{Int}, String, Int}}}
	fast::F
	workspaces::Vector{PPOCRWorkspace}
	workspaces_lock::ReentrantLock
	sha256::String
	counts::Dict{String, Int64}
	reading::Symbol
	PPOCRRecogniser{N, M, V, F}(fields...) where {N, M, V, F} = new{N, M, V, F}(fields...)
end

function PPOCRRecogniser(variant, stem, blocks, neck::LightSVTR, head_weight::AbstractMatrix, head_bias::AbstractVector, codec, height,
		metadata, prefix, tensors, fast::FastNetwork, workspaces, workspaces_lock, sha256, counts, reading)
	w, b = layer_storage(head_weight), layer_storage(head_bias)
	PPOCRRecogniser{typeof(neck), typeof(w), typeof(b), typeof(fast)}(variant, stem, blocks, neck, w, b, codec, height, metadata, prefix,
		tensors, fast, workspaces, workspaces_lock, sha256, counts, reading)
end

function Base.show(io::IO, model::PPOCRRecogniser)
	print(io, "PPOCRRecogniser(", model.variant, ", ", length(model.codec), " labels, height ", model.height,
		model.reading === :paddleocr ? ", PaddleOCR)" : ")")
end

"""
The PP-OCRv6 model `kraken` (Kraken's metadata) of the tensors `tensors` of the safetensors file `source`, its tensors
named after `prefix`, with the labels `codec`, the checksum `sha256` of the file and the counts of training batches
of its batch normalisations, `counts`. With `draw`, a function of a tensor's name (without `nn.`) and shape, each tensor
is drawn by it rather than read from `tensors`, for a model of Kraken's network with weights of its own.
"""
function ppocr_model(kraken::AbstractDict, tensors::AbstractDict{String, Tensor}, prefix::AbstractString, codec::Vector{String},
		source::AbstractString; sha256::AbstractString = "", counts::AbstractDict{String, Int64} = Dict{String, Int64}(),
		draw::Union{Nothing, Function} = nothing)
	variant = String(get(kraken, "variant", ""))
	haskey(PPOCR_VARIANTS, variant) ||
		error("The PP-OCRv6 model of $(source) is of the size $(repr(variant)); Seshat reads the sizes small and medium.")
	spec = PPOCR_VARIANTS[variant]
	name(n) = "$(prefix).nn.$(n)"
	read = NamedTuple{(:name, :shape, :dtype, :count), Tuple{String, Vector{Int}, String, Int}}[]
	function get_tensor(n, shape)
		push!(read, (name = "nn.$(n)", shape = collect(Int, shape), dtype = "F32", count = prod(shape)))
		draw === nothing ? tensor(tensors, name(n), shape, source) : draw(n, collect(Int, shape))::Vector{Float32}
	end
	norm(n, channels; eps = 1.0f-5) = BatchNorm(get_tensor("$(n).running_mean", (channels,)), get_tensor("$(n).running_var", (channels,)),
		get_tensor("$(n).weight", (channels,)), get_tensor("$(n).bias", (channels,)), eps)
	function conv(n, in, out, kernel; stride = (1, 1), pad = nothing, groups = 1, activation = :none, norm_name = "bn", eps = 1.0f-5)
		kh, kw = kernel isa Tuple ? kernel : (kernel, kernel)
		weight = reshape(get_tensor("$(n).conv.weight", (out, in ÷ groups, kh, kw)), kw, kh, in ÷ groups, out)
		pad = something(pad, ((kw - 1) ÷ 2, (kw - 1) ÷ 2, (kh - 1) ÷ 2, (kh - 1) ÷ 2))
		ConvNorm(weight, stride, pad, groups, norm("$(n).$(norm_name)", out; eps), activation)
	end
	linear(n, in, out) = (permutedims(reshape(get_tensor("$(n).weight", (out, in)), in, out)), get_tensor("$(n).bias", (out,)))
	middle, out = spec.stem
	stem = BranchStem(conv("backbone.conv1.stem1", 3, middle, 3; stride = (2, 2), activation = :relu),
		conv("backbone.conv1.stem2a", middle, middle ÷ 2, 2; pad = (0, 1, 0, 1), activation = :relu),
		conv("backbone.conv1.stem2b", middle ÷ 2, middle, 2; pad = (0, 1, 0, 1), activation = :relu),
		conv("backbone.conv1.stem3", 2middle, middle, 3; stride = (2, 2), activation = :relu),
		conv("backbone.conv1.stem4", middle, out, 1; activation = :relu))
	blocks = map(spec.blocks) do b
		n = "backbone.$(b.name)"
		residual = b.in == b.out && b.stride == (1, 1)
		token = if residual && draw === nothing && !haskey(tensors, name("$(n).token_mixer.rep_dw.conv1.weight"))
			# PaddlePaddle's token mixer, the three branches of RepDepthwise fused into one depthwise convolution with a bias
			# (bias_norm), as save_onnx writes a model read from PaddlePaddle's files
			conv("$(n).token_mixer.dw_conv", b.in, b.in, b.kernel; groups = b.in, eps = 0.0f0)
		elseif residual
			pointwise = get_tensor("$(n).token_mixer.rep_dw.conv1.weight", (b.in, 1, 1, 1))
			RepDepthwise(conv("$(n).token_mixer.rep_dw.conv", b.in, b.in, b.kernel; groups = b.in), copy(pointwise),
				norm("$(n).token_mixer.rep_dw.bn", b.in))
		else
			conv("$(n).token_mixer.dw_conv", b.in, b.in, b.kernel; stride = b.stride, groups = b.in)
		end
		se = if b.se
			s = "$(n).token_mixer.se"
			reduced = b.in ÷ 4
			SqueezeExcitation(permutedims(reshape(get_tensor("$(s).conv1.weight", (reduced, b.in, 1, 1)), b.in, reduced)), get_tensor("$(s).conv1.bias", (reduced,)),
				permutedims(reshape(get_tensor("$(s).conv2.weight", (b.in, reduced, 1, 1)), reduced, b.in)), get_tensor("$(s).conv2.bias", (b.in,)))
		else
			nothing
		end
		LCNetBlock(token, se, conv("$(n).channel_mixer.expand", b.in, 2b.in, 1; activation = :gelu),
			conv("$(n).channel_mixer.compress", 2b.in, b.out, 1), residual)
	end
	features = spec.blocks[end].out
	dims, kernel = spec.neck.dims, spec.neck.kernel
	hidden = round(Int, dims * spec.neck.mlp_ratio)
	svtr = map(0:spec.neck.depth - 1) do k
		n = "neck.svtr_block.$(k)"
		qkv, proj, fc1, fc2 = linear("$(n).mixer.qkv", dims, 3dims), linear("$(n).mixer.proj", dims, dims),
			linear("$(n).mlp.fc1", dims, hidden), linear("$(n).mlp.fc2", hidden, dims)
		SVTRBlock(LayerNorm(get_tensor("$(n).norm1.weight", (dims,)), get_tensor("$(n).norm1.bias", (dims,)), 1.0f-5),
			qkv..., proj..., PPOCR_HEADS,
			LayerNorm(get_tensor("$(n).norm2.weight", (dims,)), get_tensor("$(n).norm2.bias", (dims,)), 1.0f-5), fc1..., fc2...)
	end
	local_weight = reshape(get_tensor("neck.local_conv.0.weight", (dims, 1, 1, kernel)), kernel, 1, 1, dims)
	neck = LightSVTR(conv("neck.conv_reduce", features, dims, 1; activation = :silu, norm_name = "norm"),
		ConvNorm(local_weight, (1, 1), (kernel ÷ 2, kernel ÷ 2, 0, 0), dims, norm("neck.local_conv.1", dims), :silu),
		svtr, LayerNorm(get_tensor("neck.norm.weight", (dims,)), get_tensor("neck.norm.bias", (dims,)), 1.0f-6),
		conv("neck.skip_conv", features, dims, 1; activation = :silu, norm_name = "norm"))
	head_weight, head_bias = linear("head.fc", dims, length(codec))
	PPOCRRecogniser(variant, stem, blocks, neck, head_weight, head_bias, codec, Int(get(kraken, "height", 96)),
		Dict{String, Any}(String(k) => v for (k, v) in kraken), String(prefix), read, FastNetwork(stem, blocks, neck),
		PPOCRWorkspace[], ReentrantLock(), String(sha256), Dict{String, Int64}(counts), :kraken)
end

"""
The backbone's features of `x` (width, height, 3, 1): the stem, the blocks, and an average pooling of the whole height
and 2 columns, which halves the width, as Kraken's `PPLCNetV4` computes them (width ÷ 8, 1, channels, 1).
"""
function backbone_features(model::PPOCRRecogniser, x::Array{Float32, 4})
	x = model.stem(x)
	for block in model.blocks
		x = block(x)
	end
	NNlib.meanpool(x, (2, size(x, 2)))
end

"""
The probability of each label of `model` (rows, the blank first) at each column of the output (columns), for
the prepared line `x` (width, height, 3), ink high, by the layers as Kraken's modules compute them, nothing folded: the
backbone, the neck, the head and a softmax over the labels. Slower than [`ppocr_probabilities`](@ref), and the
reference it is checked against.
"""
function faithful_probabilities(model::PPOCRRecogniser, x::AbstractArray{Float32, 3})
	features = backbone_features(model, reshape(x, size(x)..., 1))
	seq = model.neck(features)
	NNlib.softmax(model.head_weight * seq .+ model.head_bias; dims = 1)
end

"""
The probability of each label of `model` (rows, the blank first) at each column of the output (columns), for
the prepared line `x` (width, height, 3), ink high, by its network laid out for speed (`FastNetwork`): the stem, the
blocks, the average pooling of the whole height and 2 columns, the neck, the head and a softmax over the labels. Every
column of the backbone's output is kept: Kraken 7.2 computes the length of the output in single precision
(`_lengths_and_mask`), which for some widths of line comes out one column short, and then leaves the last column out of
the neck's local convolution, its attention and the text read, and scales the positions of the characters by the
shorter length.
"""
function ppocr_probabilities(model::PPOCRRecogniser, x::AbstractArray{Float32, 3}, workspace::Workspace = PPOCRWorkspace(),
		neck_workspace::Workspace = workspace)
	seq = ppocr_sequence(model.fast, model.neck, x, workspace, neck_workspace)
	logits = LinearAlgebra.mul!(buffer(neck_workspace, :logits, size(model.head_weight, 1), size(seq, 2)), model.head_weight, seq)
	logits .+= model.head_bias
	NNlib.softmax!(similar(logits), logits; dims = 1)
end

"""
The output of the neck (channels, columns) for the prepared line `x` (width, height, 3), by the network laid out for
speed `net` and the Transformer blocks and layer normalisation of `neck`, in the buffers of `workspace`, the Transformer
blocks' and the normalisation's in those of `neck_workspace` (the same, unless `neck` is on another device than
`net`), the output in its buffer `:norm`, as [`ppocr_probabilities`](@ref) reads it before the head.
"""
function ppocr_sequence(net::FastNetwork, neck::LightSVTR, x::AbstractArray{Float32, 3}, workspace::Workspace,
		neck_workspace::Workspace = workspace)
	stem1, stem2a, stem2b, stem3 = net.stem
	input = permutedims!(buffer(workspace, :input, size(x, 3), size(x, 1), size(x, 2)), x, (3, 1, 2))
	a = dense!(buffer(workspace, :stem1, output_size(stem1, input)...), stem1, input, workspace)
	b = dense!(buffer(workspace, :stem2a, output_size(stem2a, a)...), stem2a, a, workspace)
	c = dense!(buffer(workspace, :stem2b, output_size(stem2b, b)...), stem2b, b, workspace)
	# the max pooling of stem1's output and the branch of stem2 one above the other
	joined = same_maxpool!(buffer(workspace, :joined, size(a, 1) + size(c, 1), size(a, 2), size(a, 3)), a)
	joined[size(a, 1) + 1:end, :, :] = c
	d = dense!(buffer(workspace, :stem3, output_size(stem3, joined)...), stem3, joined, workspace)
	y = pointwise!(buffer(workspace, :features, output_size(net.stem4, d)...), net.stem4, d)
	for block in net.blocks
		y = block!(block, y, :features, workspace)
	end
	# the average of the whole height and 2 columns: one column of features for every 8 pixels of the line
	features = column_pair_means(y, size(y, 3), workspace)
	z = pointwise!(buffer(workspace, :reduce, output_size(net.reduce, features)...), net.reduce, features)
	z .+= depthwise!(buffer(workspace, :local, output_size(net.local_conv, z)...), net.local_conv, z)
	seq = reshape(z, size(z, 1), size(z, 2))
	skip = pointwise!(buffer(workspace, :skip, output_size(net.skip, features)...), net.skip, features)
	# the Transformer blocks on a device of their own: the columns and the skip moved there
	if neck_workspace !== workspace
		seq, skip = as_kind_of(neck.norm.weight, seq), as_kind_of(neck.norm.weight, skip)
	end
	for block in neck.blocks
		svtr_block!(seq, block, neck_workspace)
	end
	seq = layer_norm!(buffer(neck_workspace, :norm, size(seq)...), neck.norm, seq)
	seq .+= reshape(skip, size(seq))
end

"""
The average of the first `rows` rows and of each 2 columns of `y` (channels, width, height), a last odd column left
out, in the buffer `:pooled` of `workspace` (channels, width ÷ 2, 1): on the CPU, each sum in the order of the rows
and the columns; on a device, by a sum over the dimensions of the pairs.
"""
function column_pair_means(y::Array{Float32, 3}, rows::Int, workspace::Workspace)
	channels, width, _ = size(y)
	features = fill!(buffer(workspace, :pooled, channels, width ÷ 2, 1), 0.0f0)
	@inbounds for t in 1:width ÷ 2, h in 1:rows, j in 1:2
		@simd for c in 1:channels
			features[c, t, 1] += y[c, 2(t - 1) + j, h]
		end
	end
	features ./= Float32(2rows)
end

function column_pair_means(y::AbstractArray{Float32, 3}, rows::Int, workspace::Workspace)
	channels, width, _ = size(y)
	pairs = reshape(y[:, 1:2(width ÷ 2), 1:rows], channels, 2, width ÷ 2, rows)
	reshape(sum(pairs; dims = (2, 4)), channels, width ÷ 2, 1) ./ Float32(2rows)
end

# PPOCRRecogniser's methods of the interface of a recognition model (see AbstractRecogniser)

"""
The line image `cut` (bands, width, height) in colour, a page in grey made colour as Pillow's `convert("RGB")` makes
it, scaled to the height of `model` by Pillow's Lanczos filter, band by band, and padded with 16 white columns on each
side, as Kraken prepares the lines of a model in colour (bands, width, height); or `nothing` for a line Pillow cannot
scale.
"""
function line_image(model::PPOCRRecogniser, cut::Array{UInt8, 3})
	w, h = size(cut, 2), size(cut, 3)
	# PaddleOCR prepares a line from its cut itself (network_input)
	model.reading === :paddleocr && return w == 0 || h == 0 ? nothing : cut
	(w == 0 || h == 0 || trunc(Int, w * model.height / h) == 0) && return nothing
	colour_line(size(cut, 1) == 3 ? cut : repeat(cut[1:1, :, :], 3, 1, 1), model.height)
end

"""
The network's input (width, height, 3) for a scaled and padded line in colour (3, width, height): each value from 0
to 1, then taken from the largest of all, as Kraken's `tensor_invert` inverts it, ink high.
"""
function network_input(model::PPOCRRecogniser, image::Array{UInt8, 3})
	model.reading === :paddleocr && return paddleocr_input(image, model.height; paddleocr_canvas(model)...)
	bands, width, height = size(image)
	# the largest value scaled is the scaled largest value, the scaling increasing
	top = Float32(maximum(image)) * Float32(1 / 255)
	x = Array{Float32}(undef, width, height, bands)
	@inbounds for b in 1:bands, h in 1:height, w in 1:width
		x[w, h, b] = top - Float32(image[b, w, h]) * Float32(1 / 255)
	end
	x
end

"""A workspace of `model`'s pool, or a new one when all are in use."""
take_workspace(model::PPOCRRecogniser) =
	lock(() -> isempty(model.workspaces) ? PPOCRWorkspace() : pop!(model.workspaces), model.workspaces_lock)

"""`workspace` back into `model`'s pool."""
give_back(model::PPOCRRecogniser, workspace::PPOCRWorkspace) = lock(() -> push!(model.workspaces, workspace), model.workspaces_lock)

"""Whether `model` reads wholly in the CPU's memory, its backbone and its neck and head."""
reads_on_host(model::PPOCRRecogniser) = host_array(layer_array(model.fast)) && host_array(model.head_weight)

"""An array the network laid out for speed holds, of the kind of all of its arrays."""
layer_array(net::FastNetwork) = net.stem4.weight

function network_output(model::PPOCRRecogniser, input::AbstractArray{Float32, 3})
	if !reads_on_host(model)
		backbone, neck = workspace_for(layer_array(model.fast)), workspace_for(model.head_weight)
		return GC.@preserve backbone neck on_host(ppocr_probabilities(model, as_kind_of(layer_array(model.fast), input), backbone, neck))
	end
	workspace = take_workspace(model)
	try
		ppocr_probabilities(model, input, workspace)
	finally
		give_back(model, workspace)
	end
end

"""
The probabilities of each of the lines `inputs`, read on Julia's threads, each thread with a workspace of `model`'s
pool that it reuses from line to line, the widest lines first, so that its buffers are as large as they need be from
the first.
"""
function network_outputs(model::PPOCRRecogniser, inputs::AbstractVector)
	# on a device one line after another, each its own arrays
	reads_on_host(model) || return Matrix{Float32}[network_output(model, x) for x in inputs]
	outputs = Vector{Matrix{Float32}}(undef, length(inputs))
	order = sortperm(inputs; by = x -> size(x, 1), rev = true)
	next = Threads.Atomic{Int}(1)
	@sync for _ in 1:min(Threads.nthreads(), length(inputs))
		Threads.@spawn begin
			workspace = take_workspace(model)
			try
				while (k = Threads.atomic_add!(next, 1)) <= length(order)
					outputs[order[k]] = ppocr_probabilities(model, inputs[order[k]], workspace)
				end
			finally
				give_back(model, workspace)
			end
		end
	end
	outputs
end

free_buffers!(model::PPOCRRecogniser) = (lock(() -> empty!(model.workspaces), model.workspaces_lock); model)

decode(model::PPOCRRecogniser, probabilities::AbstractMatrix{Float32}) = ctc_greedy(model.codec, probabilities)

labels(model::PPOCRRecogniser) = model.codec

step_position(model::PPOCRRecogniser, cut::Array{UInt8, 3}, steps::Integer, step::Integer) =
	model.reading === :paddleocr ? paddleocr_step_position(model.height, cut, steps, step; paddleocr_canvas(model)...) :
	padded_step_position(model.height, cut, steps, step)

"""The name of `model`'s network, as PP-OCRv6 [Medium], or as PaddlePaddle names its model, as PP-OCRv6_medium_rec."""
ppocr_name(model::PPOCRRecogniser) =
	model.reading === :paddleocr ? "PP-OCRv6_$(model.variant)_rec" : "PP-OCRv6 [$(uppercasefirst(model.variant))]"

weight_tensors(model::PPOCRRecogniser) = copy(model.tensors)

# The entries of the metadata worth reading of a PP-OCRv6 model: its size, the kind of line it reads, its colour mode,
# and its accuracy in training when its metadata has it
function metadata_entries(model::PPOCRRecogniser)
	metadata = model.metadata
	# PaddlePaddle's characters are written in NFC, letters with their accents; Kraken's model names no form
	form = model.reading === :paddleocr ? "NFC, as PaddlePaddle's characters are written (none named)" : "none"
	entries = Pair{String, Any}["normalization" => form, "variant" => model.variant]
	for key in ("seg_type", "one_channel_mode")
		value = get(metadata, key, nothing)
		value isa AbstractString && push!(entries, key => value)
	end
	training = training_measures(metadata)
	if training.best_accuracy !== nothing
		push!(entries, "best_accuracy" => training.best_accuracy)
		push!(entries, "checkpoints" => training.checkpoints)
	end
	entries
end

"""
The parts of the network of `model`, in order, each with what it is, its weights and its output (height, channels and
how many times narrower than the line it is), for `write_model_summary` and the checks.
"""
function ppocr_layers(model::PPOCRRecogniser)
	count(prefix) = sum(t -> t.count, (t for t in model.tensors if startswith(t.name, tensor_prefix(model, prefix))); init = 0)
	spec = PPOCR_VARIANTS[model.variant]
	height = model.height ÷ 4
	layers = Dict{String, Any}[]
	output(h, c, d) = Dict("height" => h, "channels" => c, "width_divisor" => d)
	push!(layers, Dict{String, Any}("kind" => "stem", "filters" => spec.stem[2], "weights" => count("nn.backbone.conv1."),
		"output" => output(height, spec.stem[2], 4)))
	for b in spec.blocks
		height = height ÷ b.stride[1]
		push!(layers, Dict{String, Any}("kind" => "lcnet block", "name" => b.name, "kernel" => [b.kernel, b.kernel],
			"filters" => b.out, "stride" => collect(b.stride), "squeeze_excitation" => b.se, "residual" => b.in == b.out && b.stride == (1, 1),
			"weights" => count("nn.backbone.$(b.name)."), "output" => output(height, b.out, 4)))
	end
	push!(layers, Dict{String, Any}("kind" => "avgpool", "window" => [height, 2], "weights" => 0, "output" => output(1, spec.blocks[end].out, 8)))
	dims = spec.neck.dims
	push!(layers, Dict{String, Any}("kind" => "convolution", "name" => "neck.conv_reduce", "kernel" => [1, 1], "filters" => dims,
		"activation" => "silu", "weights" => count("nn.neck.conv_reduce."), "output" => output(1, dims, 8)))
	push!(layers, Dict{String, Any}("kind" => "convolution", "name" => "neck.local_conv", "kernel" => [1, spec.neck.kernel], "filters" => dims,
		"activation" => "silu", "weights" => count("nn.neck.local_conv."), "output" => output(1, dims, 8)))
	for k in 0:spec.neck.depth - 1
		push!(layers, Dict{String, Any}("kind" => "transformer", "name" => "neck.svtr_block.$(k)", "heads" => PPOCR_HEADS, "units" => dims,
			"mlp" => round(Int, dims * spec.neck.mlp_ratio), "weights" => count("nn.neck.svtr_block.$(k)."), "output" => output(1, dims, 8)))
	end
	push!(layers, Dict{String, Any}("kind" => "layernorm", "name" => "neck.norm", "weights" => count("nn.neck.norm."), "output" => output(1, dims, 8)))
	push!(layers, Dict{String, Any}("kind" => "convolution", "name" => "neck.skip_conv", "kernel" => [1, 1], "filters" => dims,
		"activation" => "silu", "weights" => count("nn.neck.skip_conv."), "output" => output(1, dims, 8)))
	push!(layers, Dict{String, Any}("kind" => "linear", "outputs" => length(model.codec), "weights" => count("nn.head."),
		"output" => output(1, length(model.codec), 8)))
	layers
end

function model_summary(model::PPOCRRecogniser, name::AbstractString)
	layers = ppocr_layers(model)
	Dict("name" => name, "model_type" => "recognition", "vgsl" => nothing, "architecture" => ppocr_name(model),
		"input" => Dict("height" => model.height, "channels" => 3), "layers" => layers,
		"weights" => sum(t -> t.count, model.tensors; init = 0),
		"labels" => [label_summary(index - 1, text) for (index, text) in enumerate(model.codec)],
		"metadata" => metadata_summary(model), "tensors" => tensors_summary(model))
end

"""
	write_model_summary(path, model::PPOCRRecogniser; name = "", code = "", checks = nothing, source = nothing) -> path

Write to `path` a JSON description of the PP-OCRv6 model `model`, as for a model of Kraken's VGSL format, with
`architecture`, its network (as PP-OCRv6 [Medium]), in place of a VGSL specification, and its parts in `layers`.
"""
function write_model_summary(path::AbstractString, model::PPOCRRecogniser; name::AbstractString = "", code::AbstractString = "", checks = nothing,
		source::Union{Nothing, AbstractString} = nothing)
	summary = model_summary(model, name)
	summary["record"] = model_record(model; name, code, source, weights = summary["weights"])
	checks === nothing || (summary["checks"] = checks_summary(checks))
	write(path, JSON.json(summary))
	path
end

"""
	check_model(model::PPOCRRecogniser; text = nothing, source = nothing) -> NamedTuple

The checks of the PP-OCRv6 model `model`, as [`check_model`](@ref) makes them of a VGSL model: with `source`, the file
it was loaded from (or the folder of PaddlePaddle's, in safetensors or in PaddlePaddle's own format, its tensors as
Seshat names them), its weights against the network of its size, tensor by tensor (each of the file's tensors read, by
its name and shape, and none left over but the counts of batches of its batch normalisations); its character set
against its output layer; with `text`, the characters of `text` it lacks, in NFD for Kraken's models and NFC for
PaddlePaddle's, as each writes letters with accents; and the entries of its metadata.
"""
function check_model(model::PPOCRRecogniser; text::Union{AbstractString, Nothing} = nothing, source::Union{AbstractString, Nothing} = nothing)
	rows = Any[]
	if source !== nothing
		found = if isdir(source) && is_paddle_inference_folder(source) && !is_paddleocr_folder(source)
			# a model in PaddlePaddle's own format: its tensors as Seshat names them, the shape of each as the program gives it
			Dict{String, Vector{Int}}(k => t.shape for (k, t) in paddle_inference_tensors(source).tensors)
		else
			# a folder as PaddlePaddle publishes a model in safetensors, or a safetensors file
			bytes = read(isdir(source) ? joinpath(source, "model.safetensors") : source)
			n = Int(ltoh(reinterpret(UInt64, bytes[1:8])[1]))
			header = JSON.parse(String(bytes[9:8 + n]))
			# the tensors of the model, by their names after its prefix when it has one, as Kraken's models have
			skip = isempty(model.prefix) ? 0 : length(model.prefix) + 1
			Dict{String, Vector{Int}}(String(k)[skip + 1:end] => Int.(e["shape"]) for (k, e) in header
				if k != "__metadata__" && (skip == 0 || startswith(k, model.prefix * ".")) && !endswith(k, "num_batches_tracked"))
		end
		expected = Dict(t.name => t.shape for t in model.tensors)
		for (index, name) in enumerate(sort!(collect(union(keys(found), keys(expected)))))
			e, f = get(expected, name, nothing), get(found, name, nothing)
			push!(rows, (index = index, expected = e === nothing ? "" : join(e, "×"), found = f === nothing ? "" : join(f, "×"),
				layer = name, expected_weights = e === nothing ? Vector{Int}[] : [e], found_weights = f === nothing ? Vector{Int}[] : [f],
				matches = e !== nothing && e == f))
		end
	end
	outputs = size(model.head_weight, 1)
	codec = model.codec
	blank_free = isempty(codec[1])
	unlabelled = [unit for unit in 1:outputs - 1 if unit + 1 > length(codec) || isempty(codec[unit + 1])]
	beyond = [unit for unit in outputs:length(codec) - 1 if !isempty(codec[unit + 1])]
	coverage = nothing
	if text !== nothing
		# Kraken's models write their texts in NFD, PaddlePaddle's in NFC, letters with their accents
		form = model.reading === :paddleocr ? :NFC : :NFD
		wanted = count_characters(text, form)
		held = Set(codec)
		lacking = filter(((character, _),) -> !(string(character) in held), wanted)
		coverage = (form = form, characters = length(wanted), lacking = lacking,
			share = isempty(wanted) ? 0.0 : sum(last, lacking; init = 0) / sum(last, wanted))
	end
	(architecture = rows, architecture_matches = all(row -> row.matches, rows), outputs = outputs, normalisation = nothing,
		coverage = coverage, metadata = metadata_entries(model), source = source === nothing ? nothing : String(source),
		same_file = false, expected_layers = ppocr_layers(model), expected_input = (height = model.height, channels = 3),
		network = "the network of $(ppocr_name(model))", unit = "tensor", task = "recognition",
		labels = count(!isempty, codec), alphabet_matches = blank_free && isempty(unlabelled) && isempty(beyond),
		blank_free = blank_free, unlabelled = unlabelled, beyond = beyond)
end

model_vgsl(model::PPOCRRecogniser) = nothing
model_architecture(model::PPOCRRecogniser) = ppocr_name(model)
