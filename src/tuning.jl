# The choices of how Seshat computes on a GPU, each a setting of `DeviceTuning`, by the kind of device: those whose best
# value depends on the GPU (a vendor's convolution against Seshat's own, batched attention against one span at a time,
# a fused kernel against broadcasts, the size of a cache). Every kind of device starts from the same defaults, the
# best measured on Apple's GPUs (Metal.jl) and the same output as the CPU's with every choice; a user changes them for
# a session, for one computation, or for good (in Preferences.jl's LocalPreferences.toml).

"""
	DeviceTuning(; vendor_convolution = true, smallest_vendor_map = 16384, encoder_attention = :per_span,
		decoder_attention = :batched, decoder_room = 32, decoder_growth = 2, lstm_step = :broadcasts)

How Seshat computes on a kind of GPU ([`device_tuning`](@ref)). Every choice gives the same output, within the rounding
of single precision; they differ in speed alone, by the GPU. The defaults are the fastest measured on Apple's GPUs (an
M4, Metal.jl 1.13), taken by every kind of device until it is measured itself.

- `vendor_convolution`: convolutions by the device's own (Metal.jl's by MPSGraph, CUDA.jl's by cuDNN, AMDGPU.jl's by
  MIOpen), through NNlib, where the device's package gives NNlib one ([`native_convolution`](@ref)); `false`, by
  Seshat's products and broadcasts ([`shifted_convolution`](@ref)). On Metal, 10 to 60 times as fast.
- `smallest_vendor_map`: the fewest places (width × height) of a map of PP-OCR's networks convolved by the device's own
  convolution, the rest by Seshat's (`each_place`): on Metal its fixed cost of each call pays on the maps of a page
  (PP-OCRv6's detection 1.5 times as fast), not on those of a line (recognition 1.2 to 1.5 times as slow). 0 for all.
- `encoder_attention`: the attention of a Transformer encoder's spans of tokens (TrOCR's lines, the images of
  PaddleOCR-VL's and PARSeq's encoders): `:per_span`, each span, and each head of it, on its own
  ([`grouped_attention!`](@ref)); `:batched`, every head of every span in batched products ([`batched_product`](@ref)), a
  few launches in place of four for each head of each span. On Metal, as fast as each other.
- `decoder_attention`: TrOCR's decoder reading its lines on a device: `:batched`, every line, beam and head of a group
  in one cache and one batched attention a layer ([`TrOCRGroupCache`](@ref)); `:per_line`, a cache for each line and
  its beams and heads attending at once ([`TrOCRCache`](@ref)). On Metal, a step of 8 lines of 3 beams 7 times as
  fast batched.
- `decoder_room`, `decoder_growth`: the places of a TrOCR group's cache at first, and the times it grows when a text is
  longer: the attention of each step reads the room of the cache, not the longest text.
- `lstm_step`: a step of a bidirectional LSTM's sequences on a device: `:broadcasts`, for each direction a product and
  the gates' broadcasts; `:fused`, both directions in one batched product and one kernel of their cells
  (KernelAbstractions.jl). On Metal, as fast as each other: its dispatches, not its arithmetic, take the time.
"""
Base.@kwdef struct DeviceTuning
	vendor_convolution::Bool = true
	smallest_vendor_map::Int = 128 * 128
	encoder_attention::Symbol = :per_span
	decoder_attention::Symbol = :batched
	decoder_room::Int = 32
	decoder_growth::Int = 2
	lstm_step::Symbol = :broadcasts
	function DeviceTuning(vendor_convolution, smallest_vendor_map, encoder_attention, decoder_attention, decoder_room,
			decoder_growth, lstm_step)
		check_choice(:encoder_attention, encoder_attention, (:per_span, :batched))
		check_choice(:decoder_attention, decoder_attention, (:batched, :per_line))
		check_choice(:lstm_step, lstm_step, (:broadcasts, :fused))
		smallest_vendor_map >= 0 || throw(ArgumentError("smallest_vendor_map is $(smallest_vendor_map), not 0 or more."))
		decoder_room >= 1 || throw(ArgumentError("decoder_room is $(decoder_room), not 1 or more."))
		decoder_growth >= 2 || throw(ArgumentError("decoder_growth is $(decoder_growth), not 2 or more."))
		new(vendor_convolution, smallest_vendor_map, encoder_attention, decoder_attention, decoder_room, decoder_growth, lstm_step)
	end
end

function check_choice(name::Symbol, value::Symbol, choices::Tuple)
	value in choices || throw(ArgumentError("$(name) is :$(value), not one of $(join((":$(c)" for c in choices), ", "))."))
	nothing
end

"""The settings of `tuning` as a named tuple, each by its name."""
settings(tuning::DeviceTuning) = NamedTuple{fieldnames(DeviceTuning)}(ntuple(i -> getfield(tuning, i), fieldcount(DeviceTuning)))

"""`tuning` with the settings `changes` (names and values) changed."""
function changed(tuning::DeviceTuning, changes)
	unknown = setdiff(keys(changes), fieldnames(DeviceTuning))
	isempty(unknown) || throw(ArgumentError("$(join(unknown, ", ")) is not a setting of DeviceTuning: its settings are " *
		"$(join(fieldnames(DeviceTuning), ", "))."))
	DeviceTuning(; settings(tuning)..., changes...)
end

function Base.show(io::IO, ::MIME"text/plain", tuning::DeviceTuning)
	println(io, "DeviceTuning:")
	for (name, value) in pairs(settings(tuning))
		println(io, "  ", rpad(name, 21), value isa Symbol ? ":$(value)" : value)
	end
end

"""
The kinds of device a tuning is of: those of [`DEVICE_KINDS`](@ref) whose arrays Seshat computes on, and `:other`,
the GPU arrays of no package MLDataDevices.jl knows (JLArrays.jl's, which stand for a GPU in the tests).
"""
const TUNED_DEVICES = (:cuda, :rocm, :oneapi, :metal, :opencl, :other)

"""
	default_tuning(device) -> DeviceTuning

The settings `device` (`:cuda`, `:rocm`, `:oneapi`, `:metal`, `:opencl` or `:other`) starts from: for every kind, those
measured fastest on Apple's GPUs (`DeviceTuning()`), as no other has been measured.
"""
default_tuning(device::Symbol) = (tuned_device(device); DeviceTuning())

function tuned_device(device::Symbol)
	device in TUNED_DEVICES || throw(ArgumentError("$(device) is not a kind of device Seshat tunes: those are " *
		"$(join((":$(d)" for d in TUNED_DEVICES), ", "))."))
	device
end

const DEVICE_TUNINGS = Dict{Symbol, DeviceTuning}()
const ARRAY_DEVICES = Dict{DataType, Symbol}()
const TUNINGS_LOCK = ReentrantLock()

const PREFERENCE = "device_tuning"

"""The settings of `device` saved in the preferences (LocalPreferences.toml), as a named tuple: none saved, empty."""
function saved_settings(device::Symbol)
	saved = Preferences.load_preference(@__MODULE__, PREFERENCE, Dict{String, Any}())
	mine = get(saved, String(device), Dict{String, Any}())
	names = Tuple(Symbol(name) for name in keys(mine))
	values = Tuple(fieldtype(DeviceTuning, Symbol(name)) === Symbol ? Symbol(value) : value for (name, value) in mine)
	NamedTuple{names}(values)
end

"""
	device_tuning(device) -> DeviceTuning
	device_tuning(x::AbstractArray) -> DeviceTuning

The settings Seshat computes by on `device` (`:cuda`, `:rocm`, `:oneapi`, `:metal`, `:opencl`, or `:other` for GPU
arrays of no package MLDataDevices.jl knows), or on the device of the array `x`: those of [`set_device_tuning!`](@ref)
when it has set them in this session, else the defaults ([`default_tuning`](@ref)) with the settings saved in the
preferences.
"""
function device_tuning(device::Symbol)
	tuned_device(device)
	lock(TUNINGS_LOCK) do
		get!(() -> changed(default_tuning(device), saved_settings(device)), DEVICE_TUNINGS, device)
	end
end

device_tuning(x::AbstractArray) = device_tuning(array_device(x))

"""The kind of device of the array `x` ([`TUNED_DEVICES`](@ref)), found once for each type of array."""
function array_device(x::AbstractArray)
	lock(TUNINGS_LOCK) do
		get!(ARRAY_DEVICES, typeof(x)) do
			device = MLDataDevices.get_device_type(x)
			kind = findfirst(k -> device <: k.type, DEVICE_KINDS)
			kind === nothing || DEVICE_KINDS[kind].device === :reactant ? :other : DEVICE_KINDS[kind].device
		end
	end
end

"""
	set_device_tuning!(device; save = false, settings...) -> DeviceTuning

The settings `settings` of `device` (`:cuda`, `:rocm`, `:oneapi`, `:metal`, `:opencl` or `:other`) changed, those not
given kept, for the rest of the session: `set_device_tuning!(:cuda; encoder_attention = :batched, lstm_step = :fused)`.
With `save`, the settings of `device` saved as they then are in the preferences (LocalPreferences.toml of the active
project), so that they are its settings in later sessions too. A model reads with them from its next computation.
"""
function set_device_tuning!(device::Symbol; save::Bool = false, settings...)
	tuning = lock(TUNINGS_LOCK) do
		DEVICE_TUNINGS[device] = changed(device_tuning(device), values(settings))
	end
	save && save_tuning(device, tuning)
	tuning
end

"""
	reset_device_tuning!(device; save = false) -> DeviceTuning

The settings of `device` made its defaults ([`default_tuning`](@ref)) again for the rest of the session; with `save`,
its settings saved in the preferences deleted too, else they come back in the next session.
"""
function reset_device_tuning!(device::Symbol; save::Bool = false)
	save && save_tuning(device, nothing)
	lock(TUNINGS_LOCK) do
		DEVICE_TUNINGS[device] = save ? default_tuning(device) : changed(default_tuning(device), saved_settings(device))
	end
end

# the settings of `device` that differ from its defaults written in the preferences, those of the other devices kept;
# `nothing`, none
function save_tuning(device::Symbol, tuning::Union{Nothing, DeviceTuning})
	saved = Dict{String, Any}(Preferences.load_preference(@__MODULE__, PREFERENCE, Dict{String, Any}()))
	delete!(saved, String(device))
	if tuning !== nothing
		defaults = settings(default_tuning(device))
		mine = Dict{String, Any}(String(name) => value isa Symbol ? String(value) : value
			for (name, value) in pairs(settings(tuning)) if value != defaults[name])
		isempty(mine) || (saved[String(device)] = mine)
	end
	Preferences.set_preferences!(@__MODULE__, PREFERENCE => saved; force = true)
	nothing
end

"""
	with_device_tuning(f, devices = TUNED_DEVICES; settings...)

`f()` computed with the settings `settings` on `devices` (a kind of device, or several), their settings before put back
after it, whether it returns or throws: `with_device_tuning(() -> recognise(model, page), :cuda; lstm_step = :fused)`.
The settings are of the session, not of the task: other tasks computing on those devices meanwhile use them too.
"""
function with_device_tuning(f, devices = TUNED_DEVICES; settings...)
	kinds = devices isa Symbol ? (devices,) : Tuple(devices)
	before = Dict(device => device_tuning(device) for device in kinds)
	try
		for device in kinds
			set_device_tuning!(device; settings...)
		end
		f()
	finally
		lock(TUNINGS_LOCK) do
			merge!(DEVICE_TUNINGS, before)
		end
	end
end
