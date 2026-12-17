# New models of PP-DocLayoutV4, kept apart until Seshat can train its backbone and hybrid encoder; not included.

# ---------------------------------------------------------------------------------------------------------------------
# PP-DocLayoutV4
# ---------------------------------------------------------------------------------------------------------------------

"""
`n` values evenly from `a` to `b`, in `Float32`, as PyTorch's `linspace` computes them on Apple's processors: the step
(b − a)/(n − 1), the first half `a` plus the step times their place and the second `b` less it, each product and sum
rounded once, as a fused multiply-add.
"""
function linspace_fused(a::Float32, b::Float32, n::Int)
	step = (b - a) / Float32(n - 1)
	[i < n ÷ 2 ? fma(step, Float32(i), a) : fma(-step, Float32(n - 1 - i), b) for i in 0:n - 1]
end

"""
The offsets at which each head of a deformable attention first samples, as transformers sets the bias of its
`sampling_offsets`: head h looks in the direction of the angle 2πh/heads, scaled so that its larger coordinate is 1,
at 1, 2... `points` times that, the same at each of the `levels` scales; heads, scales, points and (x, y) in that
order, the last fastest, each computed in `Float32`, as PyTorch computes them.
"""
function sampling_grid(heads::Integer, levels::Integer, points::Integer)
	values = Float32[]
	for h in 0:heads - 1
		theta = Float32(h) * Float32(2pi / heads)
		x, y = cos(theta), sin(theta)
		m = max(abs(x), abs(y))
		for _ in 1:levels, p in 1:points
			push!(values, x / m * p, y / m * p)
		end
	end
	values
end

"""
The draw of the tensor `name` of a new PP-DocLayoutV4 of the configuration `config` and the header `header`, as
transformers draws a `PPDocLayoutV4ForObjectDetection`: in the HGNetV2 backbone, its convolutions normal of the
backbone's `initializer_range` and its frozen batch normalisations 1, 0, a mean 0 and a variance 1; elsewhere, every
convolution, linear layer and embedding normal of the deviation `initializer_range`, their biases 0, the scale of each
batch normalisation normal of that deviation, its shift 0, mean 0 and variance 1, and each layer normalisation 1 and 0;
but the class heads (`enc_score_head`, `class_embed`) by Xavier's uniform draw, their biases −log((1 − p)/p) for
`initializer_bias_prior_prob` p; in each deformable attention, the weights of its offsets and of its attention 0, the
bias of its offsets the grid of [`sampling_grid`](@ref), that of its attention 0, and its value and output layers by
Xavier's uniform draw, their biases 0; the weight of the S2R closure (`s2r_fusion.a`) `s2r_closure_weight_init`; and
the centres of the geometry head's bins evenly from −`deform_krange` to `deform_krange` ([`linspace_fused`](@ref)).
"""
function doclayout_rule(name::AbstractString, shape, config::AbstractDict, header::AbstractDict)
	prefix, field = (i = findlast('.', name); (name[1:i - 1], name[i + 1:end]))
	batch_norm = haskey(header, prefix * ".running_mean")
	if startswith(name, "model.backbone.")
		batch_norm && return norm_rule(name)
		return field == "bias" ? (:constant, 0) : (:normal, Float64(get(config["backbone_config"], "initializer_range", 0.02)))
	end
	std = Float64(config["initializer_range"])
	name == "model.deform_head.bin_centers" &&
		return (:values, linspace_fused(-Float32(config["deform_krange"]), Float32(config["deform_krange"]), Int(config["deform_kbins"])))
	name == "model.s2r_fusion.a" && return (:constant, config["s2r_closure_weight_init"])
	if batch_norm
		return field == "weight" ? (:normal, std) : norm_rule(name)
	end
	if occursin(r"^model\.(enc_score_head|decoder\.class_embed\.\d+)$", prefix)
		p = Float64(config["initializer_bias_prior_prob"])
		return field == "weight" ? (:xavier,) : (:constant, -log((1 - p) / p))
	end
	if occursin(r"\.encoder_attn\.(sampling_offsets|attention_weights|value_proj|output_proj)$", prefix)
		part = prefix[findlast('.', prefix) + 1:end]
		part == "sampling_offsets" && return field == "weight" ? (:constant, 0) :
			(:values, sampling_grid(Int(config["decoder_attention_heads"]), Int(config["num_feature_levels"]), Int(config["decoder_n_points"])))
		part == "attention_weights" && return (:constant, 0)
		return field == "weight" ? (:xavier,) : (:constant, 0)
	end
	# a layer normalisation: a weight of one dimension with no batch normalisation's mean beside it
	field == "weight" && length(shape) == 1 && return (:constant, 1)
	field == "bias" ? (:constant, 0) : (:normal, std)
end

"""
	new_model(DocLayoutSegmenter, folder; labels = nothing, base = :pp_doclayoutv4, rng = Random.default_rng()) -> DocLayoutSegmenter

A PP-DocLayoutV4 with random weights, written to `folder` (made when it is not there) as its safetensors repository
holds it (`model.safetensors`, `config.json` and `preprocessor_config.json`), which transformers and
[`load_doclayout`](@ref) read and [`fine_tune`](@ref) trains: the architecture and configuration of PaddlePaddle's
PP-DocLayoutV4 (`base`), each of its tensors drawn anew as transformers draws those of a model it makes from that
configuration ([`doclayout_rule`](@ref)), in Julia's random numbers (`rng`). `labels`, the kinds of region it finds, in
their order; by default the 25 of PP-DocLayoutV4. With other kinds, the class heads and the embedding of the classes
of the denoising queries have one row for each, and `initializer_bias_prior_prob` is 1/(kinds + 1), the value
transformers takes when a configuration gives none. Only the configuration, the preprocessing and the header of the
weights of `base` are read, from its installed files or, when it is not installed, from where it was published.
"""
function new_model(::Type{DocLayoutSegmenter}, folder::AbstractString; labels::Union{Nothing, AbstractVector{<:AbstractString}} = nothing,
		base::Symbol = :pp_doclayoutv4, rng::Random.AbstractRNG = Random.default_rng())
	base == :pp_doclayoutv4 || throw(ArgumentError("The base of a new PP-DocLayoutV4 is :pp_doclayoutv4, not $(repr(base))."))
	labels === nothing || (!isempty(labels) && allunique(labels)) ||
		throw(ArgumentError("labels are the kinds of region, one or more, each once."))
	new_model_folder(folder)
	mktempdir() do scratch
		config = JSON.parsefile(published_file(:pp_doclayoutv4_config, scratch))
		header = published_header(:pp_doclayoutv4_weights)
		published = length(config["id2label"])
		shapes = Dict{String, Vector{Int}}()
		if labels !== nothing && String.(labels) != [String(config["id2label"][string(i)]) for i in 0:published - 1]
			config["id2label"] = Dict(string(i - 1) => String(label) for (i, label) in enumerate(labels))
			config["label2id"] = Dict(String(label) => i - 1 for (i, label) in enumerate(labels))
			haskey(config, "num_labels") && (config["num_labels"] = length(labels))
			config["initializer_bias_prior_prob"] = 1 / (length(labels) + 1)
			for (name, entry) in header
				occursin(r"^model\.(enc_score_head|decoder\.class_embed\.\d+|denoising_class_embed)\.(weight|bias)$", name) || continue
				shape = Int.(entry["shape"])
				shape[1] == published || error("$(name) of PP-DocLayoutV4 has $(shape[1]) rows, not one for each of its $(published) kinds.")
				shapes[name] = [length(labels); shape[2:end]]
			end
		end
		write_drawn_safetensors(joinpath(folder, "model.safetensors"), rng, header, (name, shape) -> doclayout_rule(name, shape, config, header); shapes)
		write(joinpath(folder, "config.json"), JSON.json(config))
		cp(published_file(:pp_doclayoutv4_preprocessor, scratch), joinpath(folder, "preprocessor_config.json"); force = true)
		write(joinpath(folder, "NOTICE.md"), new_model_notice("PP-DocLayoutV4", "pp-doclayoutv4", ["configuration", "preprocessing"]))
	end
	load_doclayout(folder)
end
