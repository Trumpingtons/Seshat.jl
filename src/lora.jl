# Low-rank adaptation (LoRA) of the linear layers of a network (Hu et al., 2022), as Hugging Face's peft 0.22.0 adapts
# them (src/peft/tuners/lora/layer.py and model.py, Copyright 2023-2026 The Hugging Face Team, Apache License 2.0), and
# its adapters saved and read as peft saves and reads them; changed in being written in Julia: see NOTICE.md. Each
# layer chosen keeps its weights W, which are not trained, and gains two matrices, A (rank, inputs) and B (outputs,
# rank), which are: its output is W x + s B A x, s the adapter's scale, alpha / rank (or alpha / √rank, rsLoRA).
#
# The functions here know nothing of a network but its linear layers, each a name (that of its module in transformers,
# as peft names it, e.g. `decoder.model.decoder.layers.0.self_attn.q_proj`), the weights (outputs, inputs) a network's
# own code multiplies an input by, and the rows of them that are the layer's, all of them but where one matrix holds
# two layers, as DINOv2's SwiGLU holds its gate and the rest. The network reads W + s B A, each adapter merged into its
# weights ([`lora_merge!`](@ref)), so that its forward pass and the gradients of its inputs are those of any network;
# its backward pass gives the gradient of each layer's weights to [`add_weight_gradient!`](@ref), which, for a layer
# adapted, adds the gradients of A and B in its place, without the gradient of W, whose array is never made.

"""
The low-rank adapter of one linear layer of a network: `name`, its module's name in transformers; `weight`, the array
the network reads, whose rows `rows` are the layer's (outputs, inputs), kept equal to `base + scale * B * A` there
([`lora_merge!`](@ref)); `base`, the layer's own weights, of the size of `weight`, not trained, in `Float32` or, as a model's file holds them, in
bfloat16, turned into `Float32` as they are merged; `A` (rank, inputs) and
`B` (outputs, rank), which are, with `dA` and `dB` their gradients; `scale`, by which `B * A` is multiplied; and
`transposed`, true when `weight` holds the layer's weights the other way round (inputs, outputs), its columns `rows`
the layer's, as Julia holds a convolution's (its inputs times its kernel, by its outputs), the adapter's product then
added as its transpose. `weight` is of type `W`, `base` of type `S`, and `A`, `B` and their gradients of type `M`,
arrays of the kind of `weight`.
"""
struct LoRAAdapter{W <: AbstractMatrix, S <: AbstractMatrix, M <: AbstractMatrix}
	name::String
	weight::W
	rows::UnitRange{Int}
	base::S
	A::M
	B::M
	scale::Float32
	dA::M
	dB::M
	transposed::Bool
end

"""
The low-rank adapters of a network's linear layers ([`LoRAAdapter`](@ref)), of rank `rank` and `alpha`, with
`rslora` the scale alpha / √rank, else alpha / rank, and the layers chosen (`targets`, as [`lora_target`](@ref) takes
them). `gradients` finds, from the empty array in a network's gradient where the gradient of an adapted layer's
weights would be, the adapters to which it goes instead ([`lora_attach!`](@ref)).
"""
struct LoRA
	adapters::Vector{LoRAAdapter}
	rank::Int
	alpha::Float64
	rslora::Bool
	targets::Any
	gradients::IdDict{Any, Vector{LoRAAdapter}}
end

"""
Whether the linear layer named `name` is one of `targets`, as peft's `target_modules` chooses: a vector of names, each
the whole name or its last parts after a dot (`"q_proj"` is `"decoder.model.decoder.layers.0.self_attn.q_proj"`'s); a
`String` or `Regex`, the whole name matched by it as a regular expression; a function of the name, true for those
chosen; or `:all_linear`, every linear layer given, as peft's `"all-linear"` chooses all but the output layer, which
the network leaves out of those it gives.
"""
lora_target(name::AbstractString, targets::Symbol) = targets === :all_linear ? true :
	throw(ArgumentError("The layers of LoRA are :all_linear, names, a regular expression or a function, not $(repr(targets))."))
lora_target(name::AbstractString, targets::AbstractVector) = any(t -> name == t || endswith(name, "." * t), targets)
lora_target(name::AbstractString, targets::AbstractString) = lora_target(name, Regex(targets))
lora_target(name::AbstractString, targets::Regex) = occursin(Regex("^(?:" * targets.pattern * ")\$"), name)
lora_target(name::AbstractString, targets::Function) = targets(name)::Bool

"""
    lora(layers, bases; rank = 8, alpha = 8, rslora = false, targets = :all_linear, rng = Random.default_rng()) -> LoRA

Low-rank adapters of the linear layers `layers` that `targets` chooses ([`lora_target`](@ref)), each `(name, weight,
rows)`, `weight` the array the network reads and `rows` those of it that are the layer's, or `(name, weight, rows,
transposed)`, `weight` (inputs, outputs) and `rows` its columns when `transposed` ([`LoRAAdapter`](@ref)), with `bases` the arrays of
the layers' own weights, in the same order (the same arrays, or copies, as when the network trained is a copy of the
one read): A drawn as peft draws it, PyTorch's `kaiming_uniform_` with `a` √5, each value uniform within ±1/√inputs,
and B 0, so that the network is at first the network read. peft's defaults: a rank of 8, an alpha of 8.
"""
function lora(layers::AbstractVector, bases::AbstractVector; rank::Int = 8, alpha::Real = 8, rslora::Bool = false,
		targets = :all_linear, rng = Random.default_rng())
	rank >= 1 || throw(ArgumentError("The rank of LoRA is 1 or more, not $(rank)."))
	length(layers) == length(bases) || throw(ArgumentError("$(length(layers)) layers and $(length(bases)) weights of their own."))
	scale = Float32(rslora ? alpha / sqrt(rank) : alpha / rank)
	adapters = LoRAAdapter[]
	for (layer, base) in zip(layers, bases)
		name, weight, rows = layer
		transposed = length(layer) > 3 && layer[4]
		lora_target(name, targets) || continue
		weight isa AbstractMatrix{Float32} || throw(ArgumentError("The weights of $(name) are not Float32, which LoRA merges its adapters into."))
		size(base) == size(weight) || throw(ArgumentError("$(name) has weights of $(size(weight)) and of its own $(size(base))."))
		inputs = size(weight, transposed ? 1 : 2)
		bound = 1.0f0 / sqrt(Float32(inputs))
		A = copyto!(similar(weight, rank, inputs), (2.0f0 .* rand(rng, Float32, rank, inputs) .- 1.0f0) .* bound)
		push!(adapters, LoRAAdapter(name, weight, rows, base, A, zeros_like(weight, length(rows), rank), scale,
			zeros_like(weight, rank, inputs), zeros_like(weight, length(rows), rank), transposed))
	end
	isempty(adapters) && throw(ArgumentError("No linear layer is one of the layers of LoRA, $(repr(targets))."))
	lora_merge!(LoRA(adapters, rank, Float64(alpha), rslora, targets, IdDict{Any, Vector{LoRAAdapter}}()))
end

"""
The weights of each layer of `lora` that its network reads set to its own plus its adapter, `base + scale * B * A`,
as peft's `merge_and_unload` merges them; done after each step of training.
"""
lora_merge!(lora::LoRA) = (foreach(lora_merge!, lora.adapters); lora)

function lora_merge!(a::LoRAAdapter)
	if a.transposed
		w = view(a.weight, :, a.rows)
		lora_base!(w, view(a.base, :, a.rows))
		LinearAlgebra.mul!(w, transpose(a.A), transpose(a.B), a.scale, 1.0f0)
	else
		w = view(a.weight, a.rows, :)
		lora_base!(w, view(a.base, a.rows, :))
		LinearAlgebra.mul!(w, a.B, a.A, a.scale, 1.0f0)
	end
	a
end

# A layer's own weights copied into the weights its network reads, those of bfloat16 turned into Float32
lora_base!(w::AbstractMatrix, base::AbstractMatrix) = (w .= base)

"""
The gradients of the A and B of `adapter` from `g`, the gradient of the weights its network reads (of the size of its
`weight`), added to `dA` and `dB`: with G its layer's rows of `g` (outputs, inputs), dB += s G Aᵀ and dA += s Bᵀ G,
the gradients of A and B of the product added to the weights. For a network whose backward pass computes the gradient
of the weights, as those of Kraken's, PyLaia's and PP-OCRv6's models do; a network that does not
uses [`add_weight_gradient!`](@ref).
"""
function lora_project!(adapter::LoRAAdapter, g::AbstractMatrix)
	s = adapter.scale
	if adapter.transposed
		G = view(g, :, adapter.rows)
		LinearAlgebra.mul!(adapter.dB, transpose(G), transpose(adapter.A), s, 1.0f0)
		LinearAlgebra.mul!(adapter.dA, transpose(adapter.B), transpose(G), s, 1.0f0)
	else
		G = view(g, adapter.rows, :)
		LinearAlgebra.mul!(adapter.dB, G, transpose(adapter.A), s, 1.0f0)
		LinearAlgebra.mul!(adapter.dA, transpose(adapter.B), G, s, 1.0f0)
	end
	adapter
end

"""The gradients of the A and B of every adapter of `lora` set to zero."""
function lora_zero!(lora::LoRA)
	for a in lora.adapters
		fill!(a.dA, 0.0f0)
		fill!(a.dB, 0.0f0)
	end
	lora
end

"""
An `IdDict` from the weights of each layer `lora` adapts to `nothing`, from which a network's gradient is made
([`trocr_gradient_buffer`](@ref)): for each, an empty array in place of its gradient, put in the dictionary, which
[`lora_attach!`](@ref) then gives to `lora`.
"""
lora_frozen(lora::LoRA) = IdDict{Any, Any}(a.weight => nothing for a in lora.adapters)

"""The adapters of `lora` found from the empty arrays of `frozen` ([`lora_frozen`](@ref)) in place of their layers' gradients."""
function lora_attach!(lora::LoRA, frozen::IdDict)
	empty!(lora.gradients)
	for a in lora.adapters
		place = frozen[a.weight]
		place === nothing && throw(ArgumentError("The gradient has no place for the weights of $(a.name)."))
		push!(get!(() -> LoRAAdapter[], lora.gradients, place), a)
	end
	lora
end

"""
`d * transpose(x)`, the gradient of the weights of a linear layer whose output's gradient is `d` and input `x`, each
a column of each place, added to `gw`. Of a layer that `lora` adapts, whose place `gw` is empty, the gradients of its
adapters' A and B are added instead ([`lora_gradient!`](@ref)), each from its rows of `d`; of another empty `gw`, a
layer not trained, nothing.
"""
function add_weight_gradient!(gw::AbstractMatrix, d::AbstractMatrix, x::AbstractMatrix, lora = nothing)
	isempty(gw) || return LinearAlgebra.mul!(gw, d, transpose(x), 1.0f0, 1.0f0)
	lora === nothing && return gw
	for adapter in get(lora.gradients, gw, LoRAAdapter[])
		lora_gradient!(adapter, view(d, adapter.rows, :), x)
	end
	gw
end

"""
The gradients of the A and B of `adapter` from `d`, the gradient of its layer's output, and `x`, its input, added to
`dA` and `dB`: with u = A x, dB += s d uᵀ and dA += s (Bᵀ d) xᵀ, without the gradient of the layer's weights.
"""
function lora_gradient!(adapter::LoRAAdapter, d::AbstractMatrix, x::AbstractMatrix)
	u = adapter.A * x
	LinearAlgebra.mul!(adapter.dB, d, transpose(u), adapter.scale, 1.0f0)
	v = transpose(adapter.B) * d
	LinearAlgebra.mul!(adapter.dA, v, transpose(x), adapter.scale, 1.0f0)
	adapter
end

"""The arrays `lora` trains, each adapter's A and B, in that order."""
lora_parameters(lora::LoRA) = [w for a in lora.adapters for w in (a.A, a.B)]

"""The gradients of the arrays `lora` trains, in the order of [`lora_parameters`](@ref)."""
lora_gradients(lora::LoRA) = [w for a in lora.adapters for w in (a.dA, a.dB)]

"""The number of values `lora` trains."""
lora_size(lora::LoRA) = sum(length(a.A) + length(a.B) for a in lora.adapters)

"""A copy of the A and B of each adapter of `lora`, which [`lora_restore!`](@ref) puts back."""
lora_state(lora::LoRA) = [(copy(a.A), copy(a.B)) for a in lora.adapters]

"""The A and B of each adapter of `lora` set to those of `state` ([`lora_state`](@ref)), and merged into its layers."""
function lora_restore!(lora::LoRA, state)
	for (a, (A, B)) in zip(lora.adapters, state)
		copyto!(a.A, A)
		copyto!(a.B, B)
	end
	lora_merge!(lora)
end

# The name of the tensor of an adapter's A or B in peft's adapter_model.safetensors
lora_tensor_name(a::LoRAAdapter, part::AbstractString) = "base_model.model.$(a.name).$(part).weight"

"""
    save_adapter(folder, lora::LoRA; base = "", output = nothing) -> folder

Writes the adapters of `lora` to the folder `folder`, made when it is not there, as peft's `save_pretrained` saves a
LoRA adapter, which peft's `PeftModel.from_pretrained` reads onto the model it adapts, and [`load_adapter`](@ref):
`adapter_model.safetensors`, each A and B as `base_model.model.`, its layer's name and `.lora_A.weight` or
`.lora_B.weight`, as PyTorch holds them, and `adapter_config.json`, its rank, alpha and layers (`target_modules`,
their names), with `base`, the model they adapt (`base_model_name_or_path`).

`output`, the recognition model [`fine_tune`](@ref) returned from a training that changed its labels (its report's
`relabelled`), whose output layer was trained in full beside the adapters: that layer is saved with them, as peft
saves a layer trained in full (`modules_to_save`, its name as [`output_layer_name`](@ref) gives it), its weights and
biases as `base_model.model.`, its name and `.weight` or `.bias`, and the model's labels in the file's metadata
(`seshat_labels`), so that [`load_adapter`](@ref) gives the base model those labels again.

```julia
tuned, report = fine_tune(model, pages; lora = 8, resize = :union)
save_adapter("my-adapter", report.lora; output = report.relabelled ? tuned : nothing)
```
"""
function save_adapter(folder::AbstractString, lora::LoRA; base::AbstractString = "", output = nothing)
	isfile(folder) && throw(ArgumentError("$(folder) is a file: an adapter is saved as a folder."))
	tensors = Dict{String, Tensor}()
	for a in lora.adapters
		# PyTorch holds a matrix (rows, columns) row by row, Julia column by column: its values are those of the transpose
		tensors[lora_tensor_name(a, "lora_A")] = Tensor([size(a.A)...], vec(permutedims(a.A)))
		tensors[lora_tensor_name(a, "lora_B")] = Tensor([size(a.B)...], vec(permutedims(a.B)))
	end
	metadata = Dict("format" => "pt")
	saved = nothing
	if output !== nothing
		# the output layer trained in full, as peft saves a module of modules_to_save, and the labels it gives
		name, layer = output_layer_name(output), network_layers(output)[end]
		tensors["base_model.model.$(name).weight"] = Tensor([size(layer.weight)...], vec(permutedims(layer.weight)))
		tensors["base_model.model.$(name).bias"] = Tensor([length(layer.bias)], copy(layer.bias))
		metadata["seshat_labels"] = JSON.json(labels(output))
		saved = [name]
	end
	config = Dict{String, Any}("peft_type" => "LORA", "r" => lora.rank, "lora_alpha" => lora.alpha, "use_rslora" => lora.rslora,
		"target_modules" => [a.name for a in lora.adapters], "lora_dropout" => 0.0, "bias" => "none", "fan_in_fan_out" => false,
		"init_lora_weights" => true, "use_dora" => false, "rank_pattern" => Dict{String, Any}(), "alpha_pattern" => Dict{String, Any}(),
		"modules_to_save" => saved, "base_model_name_or_path" => base, "task_type" => nothing)
	mkpath(folder)
	write_safetensors(joinpath(folder, "adapter_model.safetensors"), metadata, tensors)
	write(joinpath(folder, "adapter_config.json"), JSON.json(config))
	folder
end

"""
The configuration of the peft adapter in `folder` (`adapter_config.json`), the tensors of its A and B
(`adapter_model.safetensors`) and that file's metadata, checked to be a LoRA adapter Seshat reads: one rank and alpha
for all its layers, no DoRA, no biases of its own and no other layers trained beside it, but, with `output`, an output
layer ([`save_adapter`](@ref)).
"""
function read_adapter(folder::AbstractString; output::Bool = false)
	config = JSON.parsefile(joinpath(folder, "adapter_config.json"))
	get(config, "peft_type", "") == "LORA" || throw(ArgumentError("$(folder) is not a LoRA adapter, but $(get(config, "peft_type", "unknown"))."))
	for (key, none) in (("rank_pattern", Dict()), ("alpha_pattern", Dict()), ("use_dora", false), ("bias", "none"), ("lora_bias", false),
			("modules_to_save", nothing), ("fan_in_fan_out", false))
		output && key == "modules_to_save" && continue
		value = get(config, key, none)
		(value === nothing || isempty(value) || value == false || value == "none") && continue
		throw(ArgumentError("$(folder)'s adapter has $(key) = $(repr(value)), which Seshat does not read."))
	end
	metadata, tensors = read_safetensors(read(joinpath(folder, "adapter_model.safetensors")), folder)
	config, tensors, metadata
end

"""
The A and B of the adapters of `lora` set to those of `tensors`, a peft adapter's ([`read_adapter`](@ref)), and merged
into its layers; an adapter whose tensors are not there is an error.
"""
function read_adapter!(lora::LoRA, tensors::AbstractDict)
	for a in lora.adapters, (array, part) in ((a.A, "lora_A"), (a.B, "lora_B"))
		name = lora_tensor_name(a, part)
		haskey(tensors, name) || throw(ArgumentError("The adapter has no tensor $(name)."))
		t = tensors[name]
		Tuple(t.shape) == size(array) || throw(ArgumentError("$(name) is $(Tuple(t.shape)), and the adapter's $(size(array))."))
		copyto!(array, permutedims(reshape(t.values, reverse(size(array))...)))
	end
	lora_merge!(lora)
end

"""The names of the layers a peft adapter's tensors adapt, each once ([`read_adapter`](@ref))."""
lora_layer_names(tensors::AbstractDict) = sort!([chop(k; head = length("base_model.model."), tail = length(".lora_A.weight"))
	for k in keys(tensors) if startswith(k, "base_model.model.") && endswith(k, ".lora_A.weight")])
