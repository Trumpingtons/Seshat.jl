# The computer Seshat runs on (its system, processor, memory, matrix library and devices), the memory a model takes to
# read and to train, and advice drawn from both, each piece with its reason, so that a choice is understood as well as
# made. Everything is read on the computer itself, from Julia and the system's own files; nothing is sent anywhere.

"""
	Hardware

The computer Seshat runs on, as [`hardware`](@ref) reads it: its operating system (`system`), the architecture of its
processor (`architecture`, as `:aarch64`), the processor's name (`processor`), its cores (`cores`, the threads the
processor runs at once) and their kinds (`core_kinds`, as `["performance" => 4, "efficiency" => 6]`, empty where the
system does not say; [`core_kinds`](@ref)), the threads Julia was started with (`threads`), its memory and the memory free when it was
read (`memory`, `free`, in bytes; `free` what the system can give a program now, [`available_memory`](@ref)), the matrix library of the Julia session (`matrix_library`), whether the processor and
the GPU share the memory (`shared_memory`, as on Apple's M processors), the GPU the system reports (`gpu`, its name and
its cores, or `nothing`; [`system_gpu`](@ref)), and the devices Seshat finds ([`Seshat.devices`](@ref)).
"""
struct Hardware
	system::String
	architecture::Symbol
	processor::String
	cores::Int
	core_kinds::Vector{Pair{String, Int}}
	threads::Int
	memory::Int
	free::Int
	matrix_library::String
	shared_memory::Bool
	gpu::Union{NamedTuple, Nothing}
	devices::Vector{NamedTuple}
end

"""
	hardware() -> Hardware

The computer Seshat runs on ([`Hardware`](@ref)), read now: shown, each part says what it means for Seshat.

```julia
hardware()
```
"""
hardware() = Hardware(system_name(), Sys.ARCH, device_name(cpu_device()), Sys.CPU_THREADS, core_kinds(), Threads.nthreads(),
	Int(Sys.total_memory()), available_memory(), matrix_library(), Sys.isapple() && Sys.ARCH === :aarch64, system_gpu(), devices())

"""The operating system and its version, from the system's own files: macOS's SystemVersion.plist, Linux's os-release."""
function system_name()
	if Sys.isapple()
		file = "/System/Library/CoreServices/SystemVersion.plist"
		version = isfile(file) ? match(r"<key>ProductVersion</key>\s*<string>([^<]+)</string>", read(file, String)) : nothing
		return version === nothing ? "macOS" : "macOS " * version[1]
	elseif Sys.islinux()
		file = "/etc/os-release"
		name = isfile(file) ? match(r"(?m)^PRETTY_NAME=\"?([^\"\n]+)\"?$", read(file, String)) : nothing
		return name === nothing ? "Linux" : String(name[1])
	end
	Sys.iswindows() ? "Windows" : string(Sys.KERNEL)
end

"""
The kinds of the processor's cores and how many of each, the fastest first: on macOS, the performance levels `sysctl`
reports (`hw.perflevel0` the performance cores, `hw.perflevel1` the efficiency cores of Apple's M processors); empty
elsewhere, and on a Mac whose cores are all of one kind.
"""
function core_kinds()
	try
		if Sys.isapple()
			levels = parse(Int, readchomp(`sysctl -n hw.nperflevels`))
			levels > 1 && return [lowercase(readchomp(`sysctl -n hw.perflevel$(level).name`)) =>
				parse(Int, readchomp(`sysctl -n hw.perflevel$(level).physicalcpu`)) for level in 0:levels-1]
		end
	catch
	end
	Pair{String, Int}[]
end

"""
The GPU the system reports, whether or not a GPU package is loaded: its name and its cores (`(name, cores)`, `cores`
`missing` where the system does not say), or `nothing` when none is found. On macOS with an Apple M processor, the
GPU's model and `gpu-core-count` in the I/O registry (`ioreg`); on Linux, the name `nvidia-smi` gives of an NVIDIA GPU,
which does not count its cores.
"""
function system_gpu()
	try
		if Sys.isapple()
			text = read(`ioreg -rc AGXAccelerator -d1`, String)
			name, cores = match(r"\"model\" = \"([^\"]+)\"", text), match(r"\"gpu-core-count\" = (\d+)", text)
			name === nothing || return (name = String(name[1]), cores = cores === nothing ? missing : parse(Int, cores[1]))
		elseif Sys.islinux() && Sys.which("nvidia-smi") !== nothing
			name = strip(first(eachline(`nvidia-smi --query-gpu=name --format=csv,noheader`), ""))
			isempty(name) || return (name = String(name), cores = missing)
		end
	catch
	end
	nothing
end

"""
The memory a program can have now, in bytes. On macOS, the pages free, inactive, speculative and purgeable, which the
system gives a program that asks (`vm_stat`), where Julia's `Sys.free_memory` counts only those in no use at all; on
Linux, `MemAvailable` of /proc/meminfo, the kernel's own estimate; elsewhere, the memory free.
"""
function available_memory()
	try
		if Sys.isapple()
			text = read(`vm_stat`, String)
			page = parse(Int, match(r"page size of (\d+) bytes", text)[1])
			pages(name) = (m = match(Regex("Pages $(name):\\s+(\\d+)"), text); m === nothing ? 0 : parse(Int, m[1]))
			return page * sum(pages, ("free", "inactive", "speculative", "purgeable"))
		elseif Sys.islinux() && isfile("/proc/meminfo")
			m = match(r"MemAvailable:\s+(\d+) kB", read("/proc/meminfo", String))
			m === nothing || return 1024 * parse(Int, m[1])
		end
	catch
	end
	Int(Sys.free_memory())
end

"""The memory of a computer as it is sold, in gibibytes called gigabytes (16 GB for 17.2 × 10⁹ bytes)."""
memory_size(bytes::Real) = "$(round(bytes / 2^30; digits = bytes < 2^34 ? 1 : 0) |> x -> isinteger(x) ? Int(x) : x) GB"

"""A number of bytes in gigabytes (10⁹ bytes, as the memory of computers is sold) or megabytes, rounded."""
gigabytes(bytes::Real) = bytes >= 1e9 ? "$(round(bytes / 1e9; digits = 1)) GB" : "$(round(Int, bytes / 1e6)) MB"

"""The memory a training can take: half the computer's, the other half for the system, Julia, other programs and the values each line keeps for the backward pass."""
memory_budget(h::Hardware) = h.memory ÷ 2

function Base.show(io::IO, ::MIME"text/plain", h::Hardware)
	kinds = isempty(h.core_kinds) ? "" : " (" * join(("$(n) $(kind)" for (kind, n) in h.core_kinds), ", ") * ")"
	println(io, h.processor, ", ", h.cores, " cores", kinds, ", ", memory_size(h.memory), " of memory, ", h.system, " (", h.architecture, ")")
	part(name, value, meaning) = println(io, "  ", rpad(name, 18), value, "\n  ", " "^18, meaning)
	part("Julia's threads", "$(h.threads) of $(h.cores) cores",
		"Seshat cuts, prepares, reads and differentiates lines in parallel, a line on each thread." *
		(isempty(h.core_kinds) ? "" : "\n  " * " "^18 * "The $(first(first(h.core_kinds))) cores are the fastest and do most of the work; the others are slower and use less power."))
	part("Memory", "$(memory_size(h.memory)), $(gigabytes(h.free)) of it available now",
		"A model is held in it to read; to train, with its gradients and its optimiser's state, and the lines.")
	part("Matrix library", h.matrix_library,
		"Most of a network's time goes on products of matrices, which this library computes.")
	part("Shared memory", h.shared_memory ? "yes" : "no",
		h.shared_memory ? "The processor and the GPU share one memory: a model on the GPU takes from the same memory." :
			"A GPU, if any, has a memory of its own, beside the computer's.")
	part("GPU", h.gpu === nothing ? "none found" : h.gpu.cores === missing ? h.gpu.name : "$(h.gpu.name), $(h.gpu.cores) cores",
		"A GPU's cores each compute a small part of a product of matrices, all at once.")
	devices_found = join(("$(d.name)$(d.memory === missing ? "" : " ($(memory_size(d.memory)))")" for d in h.devices), "; ")
	part("Devices", devices_found, "Seshat reads with the TrOCR, PaddleOCR-VL, PP-OCRv6, PP-OCRv5, PARSeq, Kraken, PyLaia and CRNN models, BLLA, PP-OCRv6's detection, RTMDet and PP-DocLayoutV4 on a GPU, and reads and trains the other models on the CPU in this version.")
	nothing
end

Base.show(io::IO, h::Hardware) = print(io, "Hardware(", repr(h.processor), ", ", h.cores, " cores, ", memory_size(h.memory), ")")

"""
	Advice

A piece of [`hardware_advice`](@ref): its `topic`, the `advice` itself, and the `reason` for it.
"""
struct Advice
	topic::String
	advice::String
	reason::String
end

Base.show(io::IO, ::MIME"text/plain", a::Advice) = print(io, a.topic, ": ", a.advice, "\n  Why: ", a.reason)

function Base.show(io::IO, ::MIME"text/plain", advice::AbstractVector{Advice})
	for (k, a) in enumerate(advice)
		k > 1 && print(io, "\n\n")
		show(io, MIME"text/plain"(), a)
	end
end

"""
	MemoryEstimate

The memory a model takes to train, by the rule of Seshat's vignette (section Which models gain from LoRA), as
[`training_memory`](@ref) estimates it: its weights trained (`weights`), the values of its adapters (`adapters`, 0
without LoRA), the bytes of the model as it is given (`model`, beside the training's own, which does not change it), of
a training of every weight (`full`), of a training with LoRA (`lora`, `nothing` without a rank), and of the training
lines prepared at once (`lines`, 0 when none are given).
"""
struct MemoryEstimate
	weights::Int
	adapters::Int
	rank::Union{Nothing, Int}
	model::Int
	full::Int
	lora::Union{Nothing, Int}
	lines::Int
end

"""The bytes of a number of the type of a tensor of a model's file: 2 for bfloat16 and Float16, 1 for 8-bit numbers, else 4."""
dtype_bytes(dtype::AbstractString) = dtype in ("BF16", "F16") ? 2 : dtype in ("I8", "U8", "F8_E4M3", "F8_E5M2") ? 1 : 4

"""
The tensors of `model` a training of every weight trains: all but the tokens' embeddings of a model that keeps them,
as PaddleOCR-VL's (`embed_tokens`).
"""
trained_tensors(model) = [t for t in weight_tensors(model) if !occursin("embed_tokens", t.name)]

"""
Whether a training of `model` with LoRA holds in 32-bit numbers only the weights of the layers adapted, beside the
model's own (PaddleOCR-VL's, in bfloat16), or all its weights (`false`, the others).
"""
lora_holds_adapted(model) = model isa PaddleOCRVLRecogniser

"""The name of the output layer's weight of `model`, which no adapter is beside, or `""` when it has none to leave out."""
output_tensor_name(model) = model isa Union{LineRecogniser, PyLaiaRecogniser, PPOCRRecogniser} ? output_layer_name(model) * ".weight" : ""

"""
	training_memory(model; lora = nothing, lines = TrainingLine[]) -> MemoryEstimate

The memory `model` takes to train ([`MemoryEstimate`](@ref)), by the rule of Seshat's vignette: to train every weight,
16 bytes a weight, the weight, its gradient and AdamW's two averages, each a 32-bit number; with LoRA of rank `lora`,
4 bytes a weight and 16 for each value of the adapters, A and B with their gradients and averages: an adapter of rank r
beside a matrix of m outputs by n inputs (a convolution's inputs times its kernel) has r × (m + n) values, and is put
beside every matrix but the output layer's and those it would be no smaller than. Beside these, the model as it is
given, and the values each line keeps for the backward pass, which depend on the network and the line's width and are
not counted (the vignette's Profiling gives those measured). With `lines`, the [`TrainingLine`](@ref)s to train on,
the memory their images take prepared at once: those given as a [`PendingImage`](@ref) are estimated from up to 32 of
them, prepared now.

```julia
training_memory(load_model(:catmus_medieval); lora = 8)
```
"""
function training_memory(model; lora::Union{Nothing, Integer} = nothing, lines::AbstractVector{TrainingLine} = TrainingLine[])
	lora === nothing || lora >= 1 || throw(ArgumentError("lora is a rank, 1 or more, or nothing, not $(lora)."))
	all_tensors = try
		weight_tensors(model)
	catch error
		error isa MethodError || rethrow()
		throw(ArgumentError("Seshat cannot count the weights of a $(nameof(typeof(model)))."))
	end
	given = sum(t -> t.count * dtype_bytes(t.dtype), all_tensors; init = 0)
	trained = trained_tensors(model)
	weights = sum(t -> t.count, trained; init = 0)
	adapters, adapted = 0, 0
	if lora !== nothing
		output = output_tensor_name(model)
		for t in trained
			length(t.shape) >= 2 && t.name != output || continue
			m, n = t.shape[1], prod(t.shape[2:end])
			lora * (m + n) < m * n || continue
			adapters += lora * (m + n)
			adapted += t.count
		end
	end
	held = lora !== nothing && lora_holds_adapted(model) ? adapted : weights
	MemoryEstimate(weights, adapters, lora === nothing ? nothing : Int(lora), given, 16 * weights,
		lora === nothing ? nothing : 4 * held + 16 * adapters, lines_memory(lines))
end

"""The bytes of the images of `lines` prepared at once: those held, and of those prepared on use, the mean of up to 32 of them, prepared now, times their number."""
function lines_memory(lines::AbstractVector{TrainingLine})
	held = sum(line -> line.image isa PendingImage ? 0 : sizeof(line.image), lines; init = 0)
	pending = [line for line in lines if line.image isa PendingImage]
	isempty(pending) && return held
	sample = pending[round.(Int, range(1, length(pending); length = min(32, length(pending))))]
	images = [line_pixels(line) for line in sample]
	prepared = [image for image in images if image !== nothing]
	isempty(prepared) && return held
	held + round(Int, sum(sizeof, prepared) / length(prepared) * length(pending))
end

function Base.show(io::IO, ::MIME"text/plain", e::MemoryEstimate)
	println(io, "Training memory, by the rule of Seshat's vignette (Which models gain from LoRA):")
	println(io, "  ", rpad("Every weight", 22), gigabytes(e.full), ": $(round(e.weights / 1e6; digits = 1)) million weights × 16 bytes",
		" (each weight, its gradient and AdamW's two averages, 32-bit numbers)")
	e.lora === nothing || println(io, "  ", rpad("LoRA of rank $(e.rank)", 22), gigabytes(e.lora),
		": the weights × 4 bytes, and $(round(e.adapters / 1e6; digits = 2)) million values of the adapters × 16 bytes")
	println(io, "  ", rpad("The model given", 22), gigabytes(e.model), ", beside the training, which does not change it")
	e.lines > 0 && println(io, "  ", rpad("Lines prepared at once", 22), gigabytes(e.lines), ", or a batch's at a time prepared batch by batch")
	print(io, "  Not counted: the values each line keeps for the backward pass, which grow with the line's width.")
end

"""
	machine_fits(model; task = :training, lora = nothing, lines = TrainingLine[], hardware = hardware()) -> Bool

Whether this computer can `task` (`:reading` or `:training`) `model`, with LoRA of rank `lora`, on `lines` prepared at
once: whether the memory it takes ([`training_memory`](@ref), the model given and, to train, the training and the
lines) is within half the computer's memory, the other half left to the system, Julia, other programs and the values
each line keeps for the backward pass. For a choice of models made by a program, such as one that picks the model to
read or train with: a model the computer cannot hold is left out before the others are weighed.
"""
function machine_fits(model; task::Symbol = :training, lora::Union{Nothing, Integer} = nothing,
		lines::AbstractVector{TrainingLine} = TrainingLine[], hardware::Hardware = hardware())
	task in (:reading, :training) || throw(ArgumentError("task is :reading or :training, not $(repr(task))."))
	estimate = training_memory(model; lora, lines)
	need = estimate.model + (task === :reading ? 0 : (lora === nothing ? estimate.full : estimate.lora) + estimate.lines)
	need <= memory_budget(hardware)
end

"""
	hardware_advice(hardware = hardware(); model = nothing, lora = 8, lines = TrainingLine[]) -> Vector{Advice}

Advice on using this computer with Seshat, each piece with its reason ([`Advice`](@ref)): Julia's threads, the matrix
library, the memory free, the GPU; with `model`, whether to train every weight of it or train it with LoRA of rank
`lora` ([`training_memory`](@ref)); with `lines`, the training lines, whether to prepare their images at once or batch by
batch ([`PendingImage`](@ref)). The memory a training may take is half the computer's.

```julia
hardware_advice(; model = load_model(:catmus_medieval))
```
"""
function hardware_advice(h::Hardware = hardware(); model = nothing, lora::Integer = 8, lines::AbstractVector{TrainingLine} = TrainingLine[])
	advice = Advice[]
	budget = memory_budget(h)
	threads_reason = "Seshat cuts, prepares, reads and differentiates lines in parallel, a line on each of Julia's threads. " *
		"Julia starts with one thread unless told otherwise, and cannot add threads once it runs."
	push!(advice, h.threads < h.cores ?
		Advice("Threads", "Start Julia with all $(h.cores) cores, `julia -t auto`: it runs on $(h.threads) now.", threads_reason) :
		Advice("Threads", "Julia runs on all $(h.cores) cores.", threads_reason))
	library_reason = "Most of a network's time goes on products of matrices. Seshat makes the system's own library the " *
		"session's: Apple's Accelerate on macOS, Intel's oneMKL on Intel and AMD processors under Linux and Windows, " *
		"each tuned to its processors; elsewhere OpenBLAS, which Julia comes with."
	package = matrix_package()
	push!(advice, package !== nothing && h.matrix_library == "OpenBLAS" ?
		Advice("Matrix library", "OpenBLAS computes the products now, where $(package.name).jl would give " *
			"$(package === ACCELERATE_PACKAGE ? "Accelerate" : "oneMKL"): unless the environment variable SESHAT_BLAS is " *
			"OpenBLAS on purpose, start Julia without it.", library_reason) :
		Advice("Matrix library", "$(h.matrix_library) computes the products of matrices.", library_reason))
	free_reason = "Available memory is what other programs leave, with what the system keeps of files it has read and " *
		"gives back when asked. When a training needs more, the system moves memory to the disk and back, and the " *
		"training runs many times slower."
	push!(advice, h.free < h.memory ÷ 4 ?
		Advice("Available memory", "$(gigabytes(h.free)) of $(memory_size(h.memory)) is available: close programs you do not need before a long training.", free_reason) :
		Advice("Available memory", "$(gigabytes(h.free)) of $(memory_size(h.memory)) is available.", free_reason))
	gpus = [d for d in h.devices if d.device !== :cpu]
	gpu_found = h.gpu === nothing ? "" : h.gpu.cores === missing ? "The $(h.gpu.name) GPU stays idle: " :
		"The GPU, $(h.gpu.name) with $(h.gpu.cores) cores, stays idle: "
	push!(advice, Advice("GPU", isempty(gpus) ? gpu_found * "Seshat runs on the CPU; no GPU package is loaded. The TrOCR, PaddleOCR-VL, PP-OCRv6, PP-OCRv5, PARSeq, Kraken, PyLaia and CRNN models, BLLA, PP-OCRv6's detection, RTMDet and PP-DocLayoutV4 read on the GPU once one is (using Metal, using CUDA)." :
			"$(join((d.name for d in gpus), ", ")) is found: the TrOCR, PaddleOCR-VL, PP-OCRv6, PP-OCRv5, PARSeq, Kraken, PyLaia and CRNN models, BLLA, PP-OCRv6's detection, RTMDet and PP-DocLayoutV4 read on it (device = :gpu); Seshat reads and trains the other models on the CPU in this version.",
		"A GPU computes many products at once, but a model runs there only once its family's layers are written for the " *
		"GPU's arrays, and the time to move lines and weights there pays off only for large models and batches." *
		(h.shared_memory ? " On this computer the GPU shares the memory with the processor: what a model takes there, the processor no longer has." : "")))
	if model !== nothing
		e = training_memory(model; lora, lines)
		name = string(nameof(typeof(model)))
		reason = "To train every weight takes 16 bytes a weight: the weight, its gradient and AdamW's two averages. LoRA " *
			"trains small adapters beside the weights in their place, and takes 4 bytes a weight and 16 for each value of " *
			"the adapters. A training may take half the computer's memory, $(gigabytes(budget)) here, beside the model " *
			"given ($(gigabytes(e.model))); the values each line keeps for the backward pass come on top."
		text = e.model + e.full <= budget ?
			"Train every weight of this $(name): $(gigabytes(e.full)) for its $(round(e.weights / 1e6; digits = 1)) million weights." *
				(e.lora !== nothing && e.full - e.lora > 1e9 ? " LoRA of rank $(lora) would take $(gigabytes(e.lora)), to adapt it to little data." : "") :
			e.lora !== nothing && e.model + e.lora <= budget ?
				"Train this $(name) with LoRA of rank $(lora): $(gigabytes(e.lora)), where every weight would take $(gigabytes(e.full))." :
				"This $(name) does not fit the training memory of this computer: $(gigabytes(e.full)) for every weight" *
					(e.lora === nothing ? "" : ", $(gigabytes(e.lora)) with LoRA") * ". Choose a smaller model, or a computer with more memory."
		push!(advice, Advice("Training", text, reason))
	end
	if !isempty(lines)
		held = lines_memory(lines)
		push!(advice, Advice("Preparing lines", held <= budget ÷ 2 ?
				"Prepare the $(grouped(length(lines))) lines at once: their images take $(gigabytes(held))." :
				"Prepare the $(grouped(length(lines))) lines batch by batch: at once their images would take $(gigabytes(held)).",
			"Prepared at once, every line's image is read, cut and scaled once, and stays in memory for the whole " *
			"training. Prepared batch by batch, only a batch's images are in memory at a time, but each is prepared " *
			"again at each epoch, which takes time. At once is faster when the images fit in a quarter of the memory."))
	end
	advice
end
