# The devices a model can be held and run on: the CPU, and the GPUs and accelerators of the packages MLDataDevices.jl
# knows (CUDA.jl, AMDGPU.jl, oneAPI.jl, Metal.jl, OpenCL.jl, Reactant.jl), named by a symbol, as `device = :metal`. A
# model is moved to a device by Adapt.jl, its layers rebuilt with the types of the device's arrays as their parameters.

using MLDataDevices: AbstractDevice, CPUDevice, CUDADevice, AMDGPUDevice, oneAPIDevice, MetalDevice, OpenCLDevice,
	ReactantDevice, cpu_device

"""
The devices other than the CPU, each with its symbol, its type in MLDataDevices.jl and the package that makes it work.
"""
const DEVICE_KINDS = (
	(device = :cuda, type = CUDADevice, package = "CUDA"),
	(device = :rocm, type = AMDGPUDevice, package = "AMDGPU"),
	(device = :oneapi, type = oneAPIDevice, package = "oneAPI"),
	(device = :metal, type = MetalDevice, package = "Metal"),
	(device = :opencl, type = OpenCLDevice, package = "OpenCL"),
	(device = :reactant, type = ReactantDevice, package = "Reactant"))

"""
	seshat_device(device) -> MLDataDevices.AbstractDevice

The device `device` names: `:auto`, the CPU, until Seshat measures which device is fastest for a model; `:cpu`; `:gpu`,
the computer's GPU, whichever it is: the first of CUDA.jl's (NVIDIA), AMDGPU.jl's (AMD), oneAPI.jl's (Intel), Metal.jl's
(Apple) and OpenCL.jl's whose package is loaded beforehand (`using CUDA`, `using Metal`) and finds one; `:cuda`, `:rocm`,
`:oneapi`, `:metal`, `:opencl` or `:reactant`, the device of that package by name; or a device of MLDataDevices.jl, as
it is. A named tuple names a device for each component of a model, as `(encoder = :gpu, decoder = :cpu)`
([`components`](@ref)).
"""
seshat_device(device::AbstractDevice) = device

seshat_device(devices::NamedTuple) = map(seshat_device, devices)

function seshat_device(device::Symbol)
	device in (:auto, :cpu) && return cpu_device()
	if device === :gpu
		for kind in DEVICE_KINDS
			kind.device === :reactant && continue
			MLDataDevices.loaded(kind.type) && MLDataDevices.functional(kind.type) && return kind.type()
		end
		throw(ArgumentError("device = :gpu finds no GPU: load the package of the computer's GPU first, with using CUDA (NVIDIA), " *
			"using AMDGPU (AMD), using oneAPI (Intel) or using Metal (Apple)."))
	end
	kind = findfirst(k -> k.device === device, DEVICE_KINDS)
	kind === nothing &&
		throw(ArgumentError("device is :auto, :cpu, :gpu, $(join((repr(k.device) for k in DEVICE_KINDS), ", ")), not $(repr(device))."))
	kind = DEVICE_KINDS[kind]
	MLDataDevices.loaded(kind.type) ||
		throw(ArgumentError("device = $(repr(device)) runs on $(kind.package).jl: load it first, with using $(kind.package)."))
	MLDataDevices.functional(kind.type) ||
		throw(ArgumentError("$(kind.package).jl finds no device to run on in this computer."))
	kind.type()
end

"""
	device_name(device) -> String

The name of the device `device`: the CPU's model for the CPU; the GPU's, as its driver names it, for CUDA.jl, AMDGPU.jl,
oneAPI.jl, Metal.jl and OpenCL.jl, each given by Seshat's extension for that package; the kind of device XLA compiles for,
for Reactant.jl.
"""
device_name(::CPUDevice) = String(strip(Sys.cpu_info()[1].model))
device_name(device::AbstractDevice) = string(DEVICE_KINDS[findfirst(k -> device isa k.type, DEVICE_KINDS)].package)

"""
	device_memory(device) -> Union{Int, Missing}

The memory of the device `device`, in bytes: the computer's for the CPU; the GPU's for CUDA.jl, AMDGPU.jl, oneAPI.jl
and OpenCL.jl; for Metal.jl, the share of the memory shared with the CPU that the GPU can use without slowing the
computer; `missing` for Reactant.jl, and for a device whose package's extension is not loaded.
"""
device_memory(::CPUDevice) = Int(Sys.total_memory())
device_memory(::AbstractDevice) = missing

"""
	Seshat.devices() -> Vector{NamedTuple}

The devices Seshat can hold a model on, each with its symbol (`device`, as the keyword `device` of [`load_model`](@ref),
[`load_segmenter`](@ref), [`segment`](@ref), [`recognise`](@ref) and [`fine_tune`](@ref) takes it), its name and its
memory in bytes: the CPU first, then the device of each package of a GPU or accelerator that is loaded (`using Metal`,
`using CUDA`...) and finds one it can run on.

```julia
using Metal, Seshat
Seshat.devices()
```
"""
function devices()
	found = NamedTuple{(:device, :name, :memory), Tuple{Symbol, String, Union{Int, Missing}}}[]
	push!(found, (device = :cpu, name = device_name(cpu_device()), memory = device_memory(cpu_device())))
	for kind in DEVICE_KINDS
		MLDataDevices.loaded(kind.type) && MLDataDevices.functional(kind.type) || continue
		device = kind.type()
		push!(found, (device = kind.device, name = device_name(device), memory = device_memory(device)))
	end
	found
end

"""
The structs a device can hold. Their fields whose declared types name one of the struct's parameters (the element
type, the types of its arrays) are moved; the others, such as the tables that prepare an image on the CPU, stay.
"""
const DeviceStructs = Union{LayerNorm, PARSeqAttention, ViTBlock, ViTRope, TrOCRDecoderLayer, TrOCRNetwork, TrOCRRecogniser,
	PaddleVisionLayer, PaddleDecoderLayer, PaddleOCRVLNetwork, PaddleOCRVLRecogniser, Convolution, GroupNorm, LSTMDirection,
	BidirectionalLSTM, Linear, Pointwise, Depthwise, Dense, SqueezeExcitation, SVTRBlock, LightSVTR, FastBlock, FastNetwork,
	PPOCRRecogniser, LearnableRep, LCNetV3Block, LCNetV3Backbone, SVTREncoder, PPOCRV5Recogniser, HGLayer, HGBlock, HGStage, HGNetV2,
	PARSeqBlock, PARSeqNetwork, PARSeqRecogniser, DBIntraclass, UpConvolution, DBNetwork, PaddleDetSegmenter, RTMDetConv,
	RTMDetNetwork, RTMDetSegmenter, AffineLayer, AttentionLayer, EncoderLayer, CSPRep, DocLayoutNetwork, DocLayoutSegmenter}

"""
The models whose network is a vector of layers read in turn (`layers`, of `network.jl`): Kraken's recognition models,
PyLaia's and the CRNNs, and BLLA. They are moved layer by layer, the rest of them as it is; PyLaia's layers as it trains
them (`network`) stay in the CPU's memory.
"""
const LayeredModels = Union{LineRecogniser, PyLaiaRecogniser, BaselineSegmenter}

MLDataDevices.isleaf(::LayeredModels) = true

Adapt.adapt_structure(to, model::LayeredModels) = with_reading_layers(model, Any[Adapt.adapt(to, layer) for layer in model.layers])

"""`model` with the layers it reads by, `layers`, in place of its own, the rest of it shared."""
with_reading_layers(model, layers::Vector{Any}) =
	Base.typename(typeof(model)).wrapper((name === :layers ? layers : getfield(model, name) for name in fieldnames(typeof(model)))...)

# moved whole by Adapt, not field by field by Functors
MLDataDevices.isleaf(::DeviceStructs) = true

# Compiled once for every struct, not for each of their concrete types, whose parameters nest the types of their layers
# (PP-DocLayoutV4's, deepest): moving a model is a few calls by dispatch at run time, which inference of each type would
# take minutes over.
function Adapt.adapt_structure(to, @nospecialize(x::DeviceStructs))
	S = typeof(x)
	declared = Base.unwrap_unionall(Base.typename(S).wrapper)
	fields = ntuple(fieldcount(S)) do i
		value = getfield(x, i)
		Base.has_free_typevars(fieldtype(declared, i)) ? adapt_field(to, value) : value
	end
	Base.typename(S).wrapper{map(P -> adapt_type(to, P), Tuple(S.parameters))...}(fields...)
end

# a vector of numbers moved as one array; one of layers, of vectors or of tuples of them element by element
adapt_field(to, value::AbstractVector{<:Number}) = Adapt.adapt(to, value)
function adapt_field(to, @nospecialize(value::AbstractVector))
	moved = Vector{Any}(undef, length(value))
	for (i, element) in enumerate(value)
		moved[i] = adapt_field(to, element)
	end
	# the element type of the elements moved, as map gives it
	identity.(moved)
end
adapt_field(to, @nospecialize(value::AbstractDict)) = Dict(key => adapt_field(to, element) for (key, element) in value)
adapt_field(to, @nospecialize(value)) = Adapt.adapt(to, value)

"""
	adapt_type(to, P)

The parameter `P` of a struct moved to `to`: the type an array of type `P` becomes there, each member of a union of
types of arrays, a struct's type with its parameters adapted, and an element type as it is.
"""
function adapt_type(to, P)
	# a union first, which is also a subtype of AbstractArray when its members are
	P isa Union && return Union{map(Q -> adapt_type(to, Q), Base.uniontypes(P))...}
	# an empty array of the type, moved as the fields of that type are
	if P isa Type && P <: AbstractArray
		dims = ntuple(Returns(0), ndims(P))
		return typeof(Adapt.adapt(to, applicable(P, undef, dims...) ? P(undef, dims...) : Array{eltype(P)}(undef, dims...)))
	end
	# a struct's type of free parameters (the element type of a vector of layers of several types) as any of the struct
	P isa UnionAll && P <: DeviceStructs && return Base.typename(Base.unwrap_unionall(P)).wrapper
	P isa Type && P <: DeviceStructs && return Base.typename(P).wrapper{map(Q -> adapt_type(to, Q), Tuple(P.parameters))...}
	P
end

"""
	runs_on(model, device, task::Symbol) -> Bool

Whether `model` runs `task` (`:reading` or `:training`) on `device`: every model on the CPU; on a GPU (CUDA.jl,
AMDGPU.jl, oneAPI.jl, Metal.jl, OpenCL.jl) a model of a family whose passes are written for one ([`on_gpus`](@ref)); not
yet with Reactant.jl, whose programs are compiled.
"""
runs_on(model, device::AbstractDevice, task::Symbol) = device isa CPUDevice || on_gpus(model, task) && !(device isa ReactantDevice)

"""
	on_gpus(model, task::Symbol) -> Bool

Whether `model` runs `task` (`:reading` or `:training`) on a GPU in this version: the TrOCR, PaddleOCR-VL, PP-OCRv6,
PP-OCRv5 and PARSeq recognition models, Kraken's recognition models, PyLaia's, the CRNNs, BLLA, PP-OCRv6's detection,
RTMDet and PP-DocLayoutV4 (its backbone and hybrid encoder) read there.
"""
on_gpus(model, task::Symbol) = false
on_gpus(model::Union{TrOCRRecogniser, PaddleOCRVLRecogniser, LayeredModels, PPOCRRecogniser, PPOCRV5Recogniser, PARSeqRecogniser,
		PaddleDetSegmenter, RTMDetSegmenter, DocLayoutSegmenter}, task::Symbol) =
	task === :reading

"""
	components(model) -> Tuple{Vararg{Symbol}}

The parts of `model` that can each be held and read on a device of their own, as `device = (encoder = :gpu, decoder =
:cpu)` names them: a TrOCR model's `encoder` (the Vision Transformer) and `decoder` (the decoder of tokens, with its
attention to the image); a PaddleOCR-VL model's `encoder` (the vision encoder and the projector) and `decoder` (the
language model); a PARSeq model's `encoder` (the Vision Transformer of each of its networks) and `decoder`; Kraken's recognition models', PyLaia's and the CRNNs' `convolutions` (the layers before the first
LSTM layer) and `recurrent` (that layer and those after it); a PP-OCRv6 or PP-OCRv5 recognition model's `backbone`
(its convolutions, PP-OCRv6's neck's among them) and `neck` (the neck's Transformer blocks and the rest of the neck,
with the head); PP-DocLayoutV4's `backbone` (its HGNetV2) and `encoder` (the hybrid encoder), its decoder reading on
the CPU; none for a model held whole on one device, as BLLA. They are those of the
[`network_components`](@ref) of its network (of each, for a model of several networks), or of the model itself when it
has no network of its own, or of its layers.
"""
components(model) = keys(network_components(split_part(model)))
components(model::Union{LineRecogniser, PyLaiaRecogniser}) = (:convolutions, :recurrent)

"""
	network_components(network) -> NamedTuple

The fields of each component of `network`, by component, in a family's one declaration of them: a tuple of field names,
or `:rest` for the component of the fields no other names (one at most); an empty named tuple for a network held whole
on one device. [`split_network`](@ref) moves each component's fields to its device, and works out the struct's type
parameters from them.
"""
network_components(network) = NamedTuple()

"""
The struct of `model` that is split by component: its `network`, the first of its `networks` (each split alike), or
the model itself when it has neither.
"""
split_part(model) = hasfield(typeof(model), :network) ? model.network : hasfield(typeof(model), :networks) ? first(model.networks) : model

network_components(::TrOCRNetwork) = (encoder = (:patch_weight, :patch_bias, :cls, :position, :blocks, :norm, :registers,
	:table, :rope), decoder = :rest)

network_components(::PaddleOCRVLNetwork) = (encoder = (:patch_weight, :patch_bias, :position, :vision_layers, :post_norm,
	:pre_norm, :linear1_weight, :linear1_bias, :linear2_weight, :linear2_bias), decoder = :rest)

network_components(::PARSeqNetwork) = (encoder = (:patch_weight, :patch_bias, :position, :blocks, :norm), decoder = :rest)

network_components(::PPOCRRecogniser) = (backbone = (:fast,), neck = :rest)

network_components(::DocLayoutNetwork) = (backbone = (:backbone,), encoder = (:encoder_input, :aifi, :lateral, :fpn, :downsample, :pan))

network_components(::PPOCRV5Recogniser) = (backbone = (:backbone,), neck = :rest)

"""
	check_device(model, device, task::Symbol) -> MLDataDevices.AbstractDevice

The device `device` names (as [`seshat_device`](@ref) names it), when `model` runs `task` (`:reading` or `:training`)
there; an error otherwise.
"""
function check_device(model, device, task::Symbol)
	device = seshat_device(device)
	verb = task === :training ? "is trained" : "reads"
	runs_on(model, device, task) || throw(ArgumentError(on_gpus(model, task) ?
		"$(nameof(typeof(model))) $verb on the CPU and on GPUs, not with Reactant.jl, in this version of Seshat; use device = :cpu or device = :gpu." :
		"$(nameof(typeof(model))) $verb only on the CPU in this version of Seshat; use device = :cpu."))
	device
end

# a device for each component of `model`, in the order of its components
function check_device(model, devices::NamedTuple, task::Symbol)
	name, parts = nameof(typeof(model)), components(model)
	isempty(parts) && throw(ArgumentError("$name is held whole on one device: give one, as device = :gpu."))
	task === :training && throw(ArgumentError("$name is trained on one device: give one, as device = :gpu."))
	sort!(collect(keys(devices))) == sort!(collect(parts)) ||
		throw(ArgumentError("The components of $name are $(join(parts, " and ")): give a device for each, as device = ($(join(("$p = :gpu" for p in parts), ", ")))."))
	map(device -> check_device(model, device, task), devices[parts])
end

"""
	on_device(model, device; task = :reading)

`model` on the device `device`: `model` itself on the CPU, else its arrays moved to the device's, for a model that runs
`task` there ([`check_device`](@ref)).
"""
function on_device(model, device; task::Symbol = :reading)
	to_device(check_device(model, device, task), model)
end

# each component of `model` on its device (`to_components`); `model` itself when all are the CPU
function on_device(model, devices::NamedTuple; task::Symbol = :reading)
	devices = check_device(model, devices, task)
	all(device -> device isa CPUDevice, devices) ? model : to_components(devices, model)
end

"""
	to_components(devices, model)

`model` with each of its components ([`components`](@ref)) on its device of `devices`, the arrays of each moved there,
their time and bytes counted in [`transfers`](@ref): its network split ([`split_network`](@ref)), the rest of it as it is.
"""
function to_components(devices::NamedTuple, model)
	S = typeof(model)
	field = hasfield(S, :network) ? :network : hasfield(S, :networks) ? :networks : nothing
	field === nothing && return split_network(model, devices)
	split = field === :network ? split_network(model.network, devices) : [split_network(n, devices) for n in model.networks]
	Base.typename(S).wrapper((name === field ? split : getfield(model, name) for name in fieldnames(S))...)
end

# the layers of a recognition model made of layers, each on the device of its component: the convolutions before the
# first LSTM layer, the recurrent layers from it on
function to_components(devices::NamedTuple, model::Union{LineRecogniser, PyLaiaRecogniser})
	first_lstm = something(findfirst(layer -> layer isa BidirectionalLSTM, model.layers), length(model.layers) + 1)
	seconds = @elapsed layers = Any[(device = devices[k < first_lstm ? :convolutions : :recurrent];
		device isa CPUDevice ? layer : Adapt.adapt(device, layer)) for (k, layer) in enumerate(model.layers)]
	count_transfer(seconds, layers)
	with_reading_layers(model, layers)
end

"""
	split_network(network, devices) -> network

`network` with the fields of each of its components ([`network_components`](@ref)) on that component's device of
`devices`. Each type parameter of the struct is worked out from the fields whose declared types name it: of the arrays
of the device of their component, or as it is when it is no array's type (an element type); an error when the fields
of components on two kinds of device share it, or when a component names a field the struct has not, so that a change
of the struct cannot put an array on the wrong device unseen.
"""
function split_network(network, devices::NamedTuple)
	parts = network_components(network)
	S = typeof(network)
	declared = Base.unwrap_unionall(Base.typename(S).wrapper)
	names = fieldnames(S)
	unknown = setdiff((f for fields in values(parts) if fields !== :rest for f in fields), names)
	isempty(unknown) || error("The components of $(nameof(S)) name fields it has not: $(join(unknown, ", ")).")
	count(==(:rest), values(parts)) <= 1 || error("The components of $(nameof(S)) give :rest to more than one.")
	rest = findfirst(==(:rest), parts)
	function owner(name)
		found = findfirst(fields -> fields !== :rest && name in fields, parts)
		found === nothing && (found = rest)
		found === nothing && error("The field $(name) of $(nameof(S)) is in none of its components.")
		found
	end
	moved(device, value) = device isa CPUDevice ? value : adapt_field(device, value)
	seconds = @elapsed fields = ntuple(fieldcount(S)) do i
		value = getfield(network, i)
		Base.has_free_typevars(fieldtype(declared, i)) || return value
		moved(devices[owner(names[i])], value)
	end
	types = ntuple(length(S.parameters)) do i
		P, variable = S.parameters[i], declared.parameters[i]
		users = [names[k] for k in 1:fieldcount(S) if Base.has_typevar(fieldtype(declared, k), variable)]
		kinds = unique(device isa CPUDevice ? P : adapt_type(device, P) for device in (devices[owner(name)] for name in users))
		length(kinds) <= 1 || error("The parameter $(variable.name) of $(nameof(S)) is shared by components held on two kinds of device: " *
			"give each component its own.")
		isempty(kinds) ? P : only(kinds)
	end
	split = Base.typename(S).wrapper{types...}(fields...)
	count_transfer(seconds, split)
	split
end

"""
	as_kind_of(like, x)

`x` as an array of the kind of `like`: `x` itself when they are of one kind (both the CPU's, both one device's), else
copied there, through the CPU's memory from another device, its time and bytes counted in [`transfers`](@ref).
"""
function as_kind_of(like::AbstractArray, x::AbstractArray)
	typeof(similar(like, 0, 0)) === typeof(similar(x, eltype(like), 0, 0)) && return x
	seconds = @elapsed begin
		host = host_array(x) ? x : Array(copy(x))
		moved = host_array(like) ? convert(Array{eltype(like)}, host) : copyto!(similar(like, size(x)), host)
	end
	count_transfer(seconds, host_array(moved) ? x : moved)
	moved
end

# The arrays moved between the computer's memory and a device's, since Seshat was loaded or reset_transfers!
const TRANSFER_SECONDS = Threads.Atomic{Float64}(0.0)
const TRANSFER_BYTES = Threads.Atomic{Int}(0)

"""
	Seshat.transfers() -> NamedTuple

The arrays moved between the computer's memory and a device's since Seshat was loaded, or since
[`reset_transfers!`](@ref): their `seconds` and their `bytes`, those of the arrays on the device. A model moved to a
device by `load_model(...; device)` counts, and each batch moved there or back while it reads or trains.
"""
transfers() = (seconds = TRANSFER_SECONDS[], bytes = TRANSFER_BYTES[])

"""
	Seshat.reset_transfers!()

Counts the transfers of [`transfers`](@ref) from zero again.
"""
function reset_transfers!()
	TRANSFER_SECONDS[] = 0.0
	TRANSFER_BYTES[] = 0
	nothing
end

"""
	to_device(device, x)

`x` (an array, a tuple of arrays, a model) moved to the arrays of `device`, its time and bytes counted in
[`transfers`](@ref); `x` itself on the CPU.
"""
function to_device(device::AbstractDevice, x)
	device isa CPUDevice && return x
	seconds = @elapsed moved = device(x)
	count_transfer(seconds, moved)
	moved
end

"""
	to_host(x)

`x` (an array, a tuple of arrays, a model) moved to the computer's memory, as `Array`s, its time and bytes counted in
[`transfers`](@ref).
"""
function to_host(x)
	seconds = @elapsed moved = Adapt.adapt(Array, x)
	count_transfer(seconds, x)
	moved
end

# the seconds of a transfer and the bytes of the arrays of `x` held on a device
function count_transfer(seconds, x)
	bytes = Ref(0)
	each_array_pair(x, x) do a, _
		a isa Array || (bytes[] += length(a) * sizeof(eltype(a)))
	end
	Threads.atomic_add!(TRANSFER_SECONDS, Float64(seconds))
	Threads.atomic_add!(TRANSFER_BYTES, bytes[])
	nothing
end

"""
	device_memory_used(device) -> Union{Int, Missing}

The memory in use on `device` now, in bytes: the memory CUDA.jl's arrays take for CUDA.jl, that Metal allocated on
the GPU for Metal.jl; `missing` for the CPU, whose peak the process's own measures give, and for the other devices.
"""
device_memory_used(::AbstractDevice) = missing

# How far a device's results may be from the CPU's: its gradients by a relative norm, within a tolerance set by the
# element type of the model's arithmetic, and its reading by CER and by the lines whose text changes. The checks run
# with each device's exact arithmetic (with_exact_arithmetic).

"""
	gradient_tolerance(T) -> Float64

The largest relative difference ([`relative_difference`](@ref)) allowed between a gradient computed on a device and
the CPU's, when the model's arithmetic is in `T`: 1e-4 in Float32, 1e-2 in bfloat16, whose 8 bits of significand
round each value to about 0.4%.
"""
gradient_tolerance(::Type{Float32}) = 1e-4
gradient_tolerance(::Type{BFloat16}) = 1e-2

"""
	relative_difference(x, reference) -> Float64

‖x − reference‖ / ‖reference‖, the norms taken over every number of their arrays together, in Float64 on the CPU:
`x` and `reference` are arrays, tuples, named tuples or vectors of them, or Seshat's structs (a model, a gradient),
alike in form, each on any device. Their other fields (sizes, names, settings) are not compared.
"""
function relative_difference(x, reference)
	sums = [0.0, 0.0]
	each_array_pair(x, reference) do a, b
		a, b = Array(a), Array(b)
		size(a) == size(b) || throw(DimensionMismatch("arrays of sizes $(size(a)) and $(size(b)) compared"))
		sums[1] += sum(i -> abs2(Float64(a[i]) - Float64(b[i])), eachindex(a, b); init = 0.0)
		sums[2] += sum(v -> abs2(Float64(v)), b; init = 0.0)
	end
	sqrt(sums[1]) / sqrt(sums[2])
end

# `f` on each pair of arrays of numbers that stand at the same place in `x` and `y`
function each_array_pair(f, x, y)
	if x isa AbstractArray{<:Number}
		y isa AbstractArray{<:Number} || throw(ArgumentError("an array compared with a $(typeof(y))"))
		f(x, y)
	elseif x isa Union{AbstractArray, Tuple, NamedTuple}
		length(x) == length(y) || throw(ArgumentError("$(length(x)) values compared with $(length(y))"))
		foreach((a, b) -> each_array_pair(f, a, b), collect(x), collect(y))
	elseif parentmodule(typeof(x)) === Seshat && isstructtype(typeof(x))
		nameof(typeof(x)) === nameof(typeof(y)) || throw(ArgumentError("a $(nameof(typeof(x))) compared with a $(nameof(typeof(y)))"))
		foreach(name -> each_array_pair(f, getfield(x, name), getfield(y, name)), fieldnames(typeof(x)))
	end
	nothing
end

"""
	reading_difference(texts, reference) -> NamedTuple

The lines `texts` read on a device against the same lines read on the CPU, `reference`: `cer`, the CER of `texts`
against `reference` ([`error_rates`](@ref)), and `changed`, the indices of the lines whose text is not the same.
"""
function reading_difference(texts::AbstractVector{<:AbstractString}, reference::AbstractVector{<:AbstractString})
	length(texts) == length(reference) || throw(ArgumentError("$(length(texts)) lines compared with $(length(reference))"))
	(cer = error_rates(texts, reference).cer, changed = findall(texts .!= reference))
end

"""
	with_exact_arithmetic(f, device)

`f()` with the arithmetic of `device` as exact as it goes, for checking its results against the CPU's: on CUDA.jl,
its math mode at its default, without TensorFloat-32 (TF32) in products; on Reactant.jl, the products and
convolutions of XLA at their highest precision. The CPU, Metal.jl, AMDGPU.jl, oneAPI.jl and OpenCL.jl compute in the
element type asked for already; Metal.jl's approximate functions are used only where code asks for them
(`@fastmath`), and Metal has no Float64, so a sum kept in Float64 is kept on the CPU.
"""
with_exact_arithmetic(f, ::AbstractDevice) = f()
