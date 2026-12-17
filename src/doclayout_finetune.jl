# Ported in part from PaddleDetection (github.com/PaddlePaddle/PaddleDetection at 65e6435: ppdet/optimizer/ema.py,
# ppdet/optimizer/optimizer.py), Copyright the PaddlePaddle Authors, Apache License 2.0: see NOTICE.md.
# Fine-tuning PP-DocLayoutV4 on pages of regions: its decoder and heads trained with the loss of PaddlePaddle's
# technical report of PaddleOCR-VL-1.8 (section 2.2.4), as PaddleDetection trains PP-DocLayoutV3: AdamW at a learning
# rate of 0.0004 and a weight decay of 0.0001 on every weight, the gradient clipped to a norm of 0.1, the learning rate
# raised linearly from a thousandth over the first 100 steps, batches of 4 pages, and an exponential moving average
# (EMA) of the weights, which is what is validated, by the mean average precision of its boxes, and kept. The backbone and the hybrid encoder are not trained, so
# what the decoder reads of each page is computed once and kept on disk, in Float16, for the training. The pages are
# not distorted, at one size, and with no denoising queries.

"""The decay of the moving average of the weights and the steps over which it rises to it (PaddleDetection's `gamma`)."""
const LAYOUT_EMA = (decay = 0.9999, steps = 2000)

"""
What the decoder of PP-DocLayoutV4 reads of each of a list of pages ([`layout_memory`](@ref)), kept on disk in the
folder `folder`, one file a page, in Float16; the sizes, starts, anchors and valid anchors, which are those of every
page, as the model reads each at the same size.
"""
struct LayoutMemoryCache
	folder::String
	files::Vector{String}
	channels::Int
	positions::Int
	shapes::Vector{NTuple{2, Int}}
	starts::Vector{Int}
	anchors::Matrix{Float32}
	valid::Vector{Bool}
end

"""
What the decoder of `model` reads of the images of `pages` ([`LayoutPage`](@ref)s), computed page by page and written
to `folder` in Float16, a [`LayoutMemoryCache`](@ref). Stops before it starts when the disk has not room for it.
"""
function layout_memory_cache(model::DocLayoutSegmenter, pages::AbstractVector{LayoutPage}, folder::AbstractString;
		verbose::Bool = true)
	mkpath(folder)
	first_memory = layout_memory(model, read_image(first(pages).image))
	channels, positions = size(first_memory.memory)
	needed = length(pages) * channels * positions * 2
	available = Base.Filesystem.diskstat(folder).available
	needed < available || throw(ArgumentError("What the decoder reads of the $(length(pages)) pages takes " *
		"$(round(needed / 2^30; digits = 1)) GiB, and $(folder) has $(round(available / 2^30; digits = 1)) GiB free: give " *
		"another folder with cache = \"...\"."))
	verbose && println("Reading ", length(pages), length(pages) == 1 ? " page" : " pages", " with the model's encoder, kept in ",
		folder, " (", round(needed / 2^30; digits = 2), " GiB).")
	files = String[]
	for (k, page) in enumerate(pages)
		m = k == 1 ? first_memory : layout_memory(model, read_image(page.image))
		size(m.memory) == (channels, positions) || throw(ArgumentError("$(page.image) is read at another size."))
		file = joinpath(folder, string("page-", lpad(k, 5, '0'), ".f16"))
		open(io -> write(io, Float16.(m.memory)), file, "w")
		push!(files, file)
	end
	LayoutMemoryCache(abspath(folder), files, channels, positions, first_memory.shapes, first_memory.starts,
		first_memory.anchors, first_memory.valid)
end

"""What the decoder reads of the `k`th page of `cache`, read back from its file, a [`LayoutMemory`](@ref)."""
function layout_memory(cache::LayoutMemoryCache, k::Int)
	memory = Matrix{Float16}(undef, cache.channels, cache.positions)
	open(io -> read!(io, memory), cache.files[k])
	LayoutMemory(Float32.(memory), cache.shapes, cache.starts, cache.anchors, cache.valid)
end

"""
The weights of `x`, a [`DocLayoutDecoder`](@ref) or its gradient, in the order of its fields, each an array that a
step changes in place.
"""
function decoder_weights(x, out::Vector{Array{Float32}} = Array{Float32}[])
	if x isa Array{Float32}
		push!(out, x)
	elseif x isa AbstractVector
		foreach(y -> decoder_weights(y, out), x)
	elseif !(x isa Number || x isa AbstractString || x isa Symbol) && isstructtype(typeof(x))
		foreach(f -> decoder_weights(getfield(x, f), out), fieldnames(typeof(x)))
	end
	out
end

"""
The linear layers of the decoder `dec` of PP-DocLayoutV4 that low-rank adapters can be beside ([`lora`](@ref)), each
its name in the safetensors file of the Transformers port, without `.weight`, and its weights (outputs, inputs): the
encoder's output, its heads of boxes and the queries' positions, each decoder layer's attention, deformable attention
and feed-forward layers, the heads of boxes and of the reading order and the global pointers; not the heads of kinds
([`layout_kind_heads`](@ref)), which give the outputs.
"""
function layout_linear_layers(dec::DocLayoutDecoder)
	out = Tuple{String, Matrix{Float32}}[]
	add!(name, a::Affine) = push!(out, (name, a.weight))
	add!("model.enc_output.0", dec.enc_output)
	foreach(((k, a),) -> add!("model.enc_bbox_head.layers.$(k - 1)", a), enumerate(dec.enc_box))
	foreach(((k, a),) -> add!("model.decoder.query_pos_head.layers.$(k - 1)", a), enumerate(dec.query_pos))
	for (l, layer) in enumerate(dec.layers)
		n = "model.decoder.layers.$(l - 1)"
		a = layer.attention
		for (part, x) in (("self_attn.q_proj", a.q), ("self_attn.k_proj", a.k), ("self_attn.v_proj", a.v), ("self_attn.out_proj", a.o),
				("encoder_attn.sampling_offsets", layer.offsets), ("encoder_attn.attention_weights", layer.weights),
				("encoder_attn.value_proj", layer.value), ("encoder_attn.output_proj", layer.output), ("fc1", layer.fc1), ("fc2", layer.fc2))
			add!("$(n).$(part)", x)
		end
	end
	for (l, head) in enumerate(dec.box_heads), (k, a) in enumerate(head)
		add!("model.decoder.bbox_embed.$(l - 1).layers.$(k - 1)", a)
	end
	foreach(((l, a),) -> add!("model.decoder_roor_order_head.$(l - 1)", a), enumerate(dec.successor_proj))
	foreach(((l, a),) -> add!("model.decoder_order_head.$(l - 1)", a), enumerate(dec.relative_proj))
	add!("model.decoder_roor_global_pointer.q_proj", dec.successor_q)
	add!("model.decoder_roor_global_pointer.k_proj", dec.successor_k)
	add!("model.decoder_global_pointer.q_proj", dec.relative_q)
	add!("model.decoder_global_pointer.k_proj", dec.relative_k)
	out
end

"""The weights and biases of the heads of kinds of the decoder `dec`, the encoder's and each layer's, which give its outputs."""
layout_kind_heads(dec::DocLayoutDecoder) = Array{Float32}[w for a in [dec.enc_score; dec.classes] for w in (a.weight, a.bias)]

"""
Low-rank adapters of rank `rank` beside the linear layers of `dec` that `targets` chooses ([`layout_linear_layers`](@ref)),
but those an adapter would be no smaller than.
"""
function layout_lora(dec::DocLayoutDecoder; rank::Int, alpha::Real, rslora::Bool, targets, rng)
	chosen = [(n, w) for (n, w) in layout_linear_layers(dec) if lora_target(n, targets) && rank * sum(size(w)) < length(w)]
	isempty(chosen) && throw(ArgumentError("No layer of the model is one of the layers of LoRA, $(repr(targets))."))
	lora([(n, w, 1:size(w, 1)) for (n, w) in chosen], [copy(w) for (_, w) in chosen]; rank, alpha, rslora, targets, rng)
end

"""
    load_adapter(model::DocLayoutSegmenter, folder) -> DocLayoutSegmenter

PP-DocLayoutV4 `model` with the LoRA adapter in `folder` that [`fine_tune`](@ref) trained on its decoder with `lora`
and [`save_adapter`](@ref) saved, merged into a copy of its weights, its layers named as
[`layout_linear_layers`](@ref) names them. A layer the model does not have is an error. Of a training that added kinds,
whose heads of kinds were trained in full, the model `fine_tune` returned is the one to keep.
"""
function load_adapter(model::DocLayoutSegmenter, folder::AbstractString)
	config, tensors = read_adapter(folder)
	names = Set(lora_layer_names(tensors))
	dec = deepcopy(layout_decoder(model))
	unknown = setdiff(names, first.(layout_linear_layers(dec)))
	isempty(unknown) || throw(ArgumentError("$(folder)'s adapter adapts layers the model does not have: $(join(sort!(collect(unknown)), ", "))."))
	chosen = [(n, w) for (n, w) in layout_linear_layers(dec) if n in names]
	adapters = lora([(n, w, 1:size(w, 1)) for (n, w) in chosen], [copy(w) for (_, w) in chosen]; rank = Int(config["r"]),
		alpha = config["lora_alpha"], rslora = get(config, "use_rslora", false), targets = n -> n in names)
	read_adapter!(adapters, tensors)
	with_decoder(model, dec, model.labels, denoising_embedding(model, length(model.labels)))
end

"""
The decoder `dec` with `added` more kinds, an output of each head of kinds (the encoder's and each layer's) for each:
its weights drawn uniformly within 1 / sqrt(inputs), as PaddleDetection draws a linear layer's, and its bias that of a
probability of 0.01, as it starts the heads of kinds.
"""
function with_added_kinds(dec::DocLayoutDecoder, added::Int, rng)
	added == 0 && return dec
	bias = Float32(-log((1 - 0.01) / 0.01))
	function grown(head::Affine)
		inputs = size(head.weight, 2)
		limit = 1 / sqrt(Float32(inputs))
		Affine([head.weight; (2 .* rand(rng, Float32, added, inputs) .- 1) .* limit], [head.bias; fill(bias, added)])
	end
	DocLayoutDecoder(dec.enc_output, dec.enc_norm, grown(dec.enc_score), dec.enc_box, dec.query_pos, dec.layers,
		dec.box_heads, grown.(dec.classes), dec.successor_proj, dec.relative_proj, dec.successor_q, dec.successor_k,
		dec.relative_q, dec.relative_k, dec.closure_weight)
end

"""The tensors of the affine layer `layer`, named `name`, in PyTorch's layout: its weight, outputs by inputs, and its bias."""
affine_tensors(name::AbstractString, layer::Affine) =
	(string(name, ".weight") => Tensor(collect(size(layer.weight)), vec(permutedims(layer.weight))),
		string(name, ".bias") => Tensor([length(layer.bias)], copy(layer.bias)))

"""
The weights of the embedding of the kinds of PP-DocLayoutV4's denoising queries for `kinds` kinds, which only
PaddleDetection's training uses: those of `model`, a row of zeros for each kind added.
"""
function denoising_embedding(model::DocLayoutSegmenter, kinds::Int)
	name = "model.denoising_class_embed.weight"
	t = haskey(model.training_tensors, name) ? model.training_tensors[name] : read_safetensors(read(model.path), model.path)[2][name]
	rows, d = t.shape
	kinds >= rows || throw(ArgumentError("The model has $(rows) kinds, more than $(kinds)."))
	Tensor([kinds, d], [t.values; zeros(Float32, (kinds - rows) * d)])
end

"""
`model` with the decoder and heads of `dec` in place of its own and the kinds `labels`: the heads of the last layer
those the model finds regions with, those of the layers before kept for a further training and for its file
(`training_tensors`), as is `denoising` ([`denoising_embedding`](@ref)); `origin`, where the model comes from, kept
in its metadata as `seshat`.
"""
function with_decoder(model::DocLayoutSegmenter, dec::DocLayoutDecoder, labels::Vector{String}, denoising::Tensor;
		origin::Union{Nothing, AbstractDict} = nothing)
	net = model.network
	dec = deepcopy(dec)
	parts = Dict{Symbol, Any}(:enc_output => dec.enc_output, :enc_norm => dec.enc_norm, :enc_score => dec.enc_score,
		:enc_box => dec.enc_box, :query_pos => dec.query_pos, :layers => dec.layers, :box_heads => dec.box_heads,
		:classes => dec.classes[end], :successor_proj => dec.successor_proj[end], :successor_q => dec.successor_q,
		:successor_k => dec.successor_k, :relative_proj => dec.relative_proj[end], :relative_q => dec.relative_q,
		:relative_k => dec.relative_k, :closure_weight => dec.closure_weight[1])
	network = DocLayoutNetwork((get(parts, f, getfield(net, f)) for f in fieldnames(DocLayoutNetwork))...)
	training = Dict{String, Tensor}("model.denoising_class_embed.weight" => denoising)
	for l in 1:length(dec.layers) - 1
		push!(training, affine_tensors("model.decoder.class_embed.$(l - 1)", dec.classes[l])...,
			affine_tensors("model.decoder_roor_order_head.$(l - 1)", dec.successor_proj[l])...,
			affine_tensors("model.decoder_order_head.$(l - 1)", dec.relative_proj[l])...)
	end
	metadata = copy(model.metadata)
	origin === nothing || (metadata["seshat"] = JSON.json(origin))
	# the shapes of the tensors as they now are, a kind added
	now = merge(layout_network_tensors(network), training)
	listed = [haskey(now, t.name) ? (name = t.name, shape = copy(now[t.name].shape), dtype = t.dtype, count = length(now[t.name].values)) : t
		for t in model.tensors]
	DocLayoutSegmenter(network, labels, model.settings, listed, model.path, model.sha256, metadata, training)
end

"""
The tensors of the parts of the network `net` of PP-DocLayoutV4 that fine-tuning trains, its decoder and heads, named
as in the safetensors file of the Transformers port, in PyTorch's layout, as [`load_doclayout`](@ref) reads them.
"""
function layout_network_tensors(net::DocLayoutNetwork)
	t = Dict{String, Tensor}()
	add!(name, a::Affine) = push!(t, affine_tensors(name, a)...)
	function add!(name, n::LayerNorm)
		t["$(name).weight"] = Tensor([length(n.weight)], copy(n.weight))
		t["$(name).bias"] = Tensor([length(n.bias)], copy(n.bias))
	end
	add!("model.enc_output.0", net.enc_output)
	add!("model.enc_output.1", net.enc_norm)
	add!("model.enc_score_head", net.enc_score)
	for (k, a) in enumerate(net.enc_box)
		add!("model.enc_bbox_head.layers.$(k - 1)", a)
	end
	for (k, a) in enumerate(net.query_pos)
		add!("model.decoder.query_pos_head.layers.$(k - 1)", a)
	end
	for (l, layer) in enumerate(net.layers)
		n = "model.decoder.layers.$(l - 1)"
		a = layer.attention
		for (part, x) in (("self_attn.q_proj", a.q), ("self_attn.k_proj", a.k), ("self_attn.v_proj", a.v), ("self_attn.out_proj", a.o),
				("self_attn_layer_norm", layer.norm1), ("encoder_attn.sampling_offsets", layer.offsets),
				("encoder_attn.attention_weights", layer.weights), ("encoder_attn.value_proj", layer.value),
				("encoder_attn.output_proj", layer.output), ("encoder_attn_layer_norm", layer.norm2), ("fc1", layer.fc1),
				("fc2", layer.fc2), ("final_layer_norm", layer.norm3))
			add!("$(n).$(part)", x)
		end
	end
	for (l, head) in enumerate(net.box_heads), (k, a) in enumerate(head)
		add!("model.decoder.bbox_embed.$(l - 1).layers.$(k - 1)", a)
	end
	last = length(net.layers) - 1
	add!("model.decoder.class_embed.$(last)", net.classes)
	add!("model.decoder_roor_order_head.$(last)", net.successor_proj)
	add!("model.decoder_roor_global_pointer.q_proj", net.successor_q)
	add!("model.decoder_roor_global_pointer.k_proj", net.successor_k)
	add!("model.decoder_order_head.$(last)", net.relative_proj)
	add!("model.decoder_global_pointer.q_proj", net.relative_q)
	add!("model.decoder_global_pointer.k_proj", net.relative_k)
	t["model.s2r_fusion.a"] = Tensor([1], [net.closure_weight])
	t
end

"""
	save_model(folder, model::DocLayoutSegmenter) -> folder

Writes the layout analysis model `model` (PP-DocLayoutV4) to the folder `folder`, made when it is not there, as
PaddlePaddle publishes it, which [`load_doclayout`](@ref) reads: `model.safetensors`, the tensors of the file it was
read from with those fine-tuning trained in their place, all named as there, with the file's metadata
and, for a model fine-tuned by Seshat, where it comes from (`seshat`); `config.json`, its configuration with its kinds
as they now are; and the file's other files beside it (`preprocessor_config.json`, `LICENSE.txt`, `NOTICE.md`), as
they are.
"""
function save_model(folder::AbstractString, model::DocLayoutSegmenter)
	isfile(folder) && throw(ArgumentError("$(folder) is a file: PP-DocLayoutV4 is saved as a folder."))
	bytes = read(model.path)
	_, tensors = read_safetensors(bytes, model.path)
	for (name, t) in merge(layout_network_tensors(model.network), model.training_tensors)
		haskey(tensors, name) || error("$(model.path) has no tensor $(name) to put the trained one in place of.")
		# the shape of the file's, unless a kind added changed it
		tensors[name] = length(t.values) == length(tensors[name].values) ? Tensor(tensors[name].shape, t.values) : t
	end
	source = dirname(model.path)
	config = JSON.parsefile(joinpath(source, "config.json"))
	config["id2label"] = Dict(string(i - 1) => label for (i, label) in enumerate(model.labels))
	config["label2id"] = Dict(label => i - 1 for (i, label) in enumerate(model.labels))
	haskey(config, "num_labels") && (config["num_labels"] = length(model.labels))
	mkpath(folder)
	write_safetensors(joinpath(folder, "model.safetensors"), model.metadata, tensors, batch_counts(bytes, "model"))
	write(joinpath(folder, "config.json"), JSON.json(config))
	for file in ("preprocessor_config.json", "LICENSE.txt", "NOTICE.md")
		isfile(joinpath(source, file)) && abspath(source) != abspath(folder) &&
			cp(joinpath(source, file), joinpath(folder, file); force = true)
	end
	folder
end

saved_name(model::DocLayoutSegmenter, stem::AbstractString) = stem
model_save_path(folder::AbstractString, name::AbstractString, model::DocLayoutSegmenter) = joinpath(folder, name)

"""
The decoder `dec` of `model` on the pages `pages` of the kinds `labels`, whose memories are those of `cache` from
`first`, with no dropout: the mean over the pages of each page's loss, part by part, and the mean average precision of
the boxes its last layer finds, at overlaps of 0.50 to 0.95 (`map`) and at 0.50 (`map50`), as PaddleDetection
measures it ([`coco_map`](@ref)).
"""
function layout_validation(dec::DocLayoutDecoder, model::DocLayoutSegmenter, pages::AbstractVector{LayoutPage},
		labels::Vector{String}, cache::LayoutMemoryCache, first::Int; order_layers::Symbol = :last)
	parts = (:class, :coord, :geo, :relative, :successor, :total)
	sums = Dict(p => 0.0 for p in parts)
	detections = map(enumerate(pages)) do (k, page)
		outputs, _ = layout_decoder_forward(dec, model.network, layout_memory(cache, first + k - 1))
		losses, _, _ = layout_loss([outputs], [page]; order_layers)
		foreach(p -> sums[p] += getfield(losses, p), parts)
		layout_detections(outputs.logits[end], outputs.boxes[end], page.width, page.height)
	end
	m = layout_map_of(detections, pages, labels)
	merge(NamedTuple{parts}(Tuple(sums[p] / length(pages) for p in parts)), (map = something(m.map, 0.0), map50 = something(m.map50, 0.0)))
end

"""
	fine_tune(model::DocLayoutSegmenter, pages; validation = String[], kwargs...) -> (model, report)

The layout analysis model `model` (PP-DocLayoutV4, as `load_segmenter(:pp_doclayoutv4)` loads it) trained further on
the regions of the pages of `pages` (paths of ALTO or PAGE files, each beside its image, or naming it), their kinds and
their reading order ([`layout_pages`](@ref)), as PaddleDetection trains PP-DocLayoutV3, with the loss of PaddlePaddle's
technical report of PaddleOCR-VL-1.8: the decoder and its heads trained, the backbone and the hybrid encoder kept as
they are. What the decoder reads of each page is computed once, before the first epoch, and kept on disk in Float16
(6.4 MiB a page) until the training ends. Each epoch, the pages in an order drawn anew, in batches of `batch_size`; the
loss of each batch ([`layout_gradient`](@ref)), its gradient clipped to a norm of `clip`, a step of AdamW, then of the
moving average of the weights. The pages of `validation` measure the moving average after each epoch, with no dropout,
by the mean average precision of the boxes it finds, as PaddleDetection measures it ([`coco_map`](@ref)), and by their
mean loss; without them, a random tenth of `pages` does (`partition`, the share kept for training). The model given is
not changed: the model returned is that of the moving average of the epoch of the highest mean average precision, its
heads of the last layer those it finds regions with.

Keywords, PaddleDetection's settings of PP-DocLayoutV3 first:

- `learning_rate = 4e-4` (the report's), `weight_decay = 1e-4`, `clip = 0.1`: AdamW with PyTorch's and Paddle's rule,
  on every weight.
- `warmup = 100` and `warmup_factor = 0.001`: the learning rate raised linearly from `warmup_factor` times it over the
  first `warmup` steps.
- `batch_size = 4`: the pages of a step, the last batch of an epoch perhaps fewer.
- `ema = 0.9999`: the decay of the moving average of the weights, which rises to it over the first 2,000 steps, as
  PaddleDetection's `exponential` average does.
- `epochs = 12`: the most epochs trained; `lag = 5`: training stops before that once the mean average precision on the
  validation pages has not risen for `lag` epochs, after at least `min_epochs = 0`; `lag = nothing` trains every epoch.
- `kinds = Dict()` and `new_kinds = :fail`: the kinds of region of the pages put in the model's, `kind => model's
  kind`; with `new_kinds = :add`, a kind the model does not have becomes a new kind, each head of kinds given an output
  for it, else it is an error ([`layout_pages`](@ref)).
- `order_layers = :last`: the decoder layers whose reading order is scored ([`layout_loss`](@ref)).
- `cache = tempdir()`: the folder in which what the decoder reads of the pages is kept while the training runs, in a
  folder of its own, removed at the end.
- `device = :auto`: the device the model is trained on, as [`load_segmenter`](@ref) takes it.
- `lora = nothing`: a rank, to train low-rank adapters in place of the decoder's weights, with `lora_alpha`,
  `lora_rslora` and `lora_targets`, as [`fine_tune`](@ref) of a recognition model trains them: beside its linear layers
  ([`layout_linear_layers`](@ref), named as the Transformers port names them, as
  `model.decoder.layers.0.self_attn.q_proj`), but the heads of kinds, which are trained in full when kinds are added,
  and kept otherwise. The moving average is that of the adapters' A and B (and of the heads of kinds trained), merged
  into the averaged decoder, which is validated and kept; `report.lora` holds its adapters of the best epoch.
- `label = "fine-tuned"` and `languages = ""`: where the model comes from, kept in its metadata (`seshat`), its label
  that of `model` followed by `:` and `label`. `base_label`, the label of `model`: by default from its metadata, or
  that of the published model it is, else `unknown`.
- `rng = Random.default_rng()`: the order of the pages, the dropout, the validation pages drawn and the outputs added.
- `verbose = true`: a line for each epoch; `on_epoch = nothing`: called after each epoch as `on_epoch(report, best)`,
  `best` the model of the epoch when it is the best so far, else `nothing`, as [`training_progress`](@ref) keeps a
  training's progress.

`report` gives the epochs (each with its mean training loss per page, the mean average precision on the validation
pages at overlaps of 0.50 to 0.95 and at 0.50, the validation loss and its parts, its seconds and learning rate), the
best of them, the training and validation pages, the model's kinds with those added, and the
decoder of the best epoch with the heads of all its layers (`decoder`, a [`DocLayoutDecoder`](@ref)).
"""
function fine_tune(model::DocLayoutSegmenter, pages::AbstractVector{<:AbstractString}; validation::AbstractVector{<:AbstractString} = String[],
		learning_rate::Real = 4e-4, weight_decay::Real = 1e-4, clip::Real = 0.1, warmup::Int = 100, warmup_factor::Real = 0.001,
		batch_size::Int = 4, ema::Real = LAYOUT_EMA.decay, epochs::Int = 12, lag::Union{Nothing, Int} = 5, min_epochs::Int = 0,
		partition::Real = 0.9, kinds::AbstractDict = Dict{String, String}(), new_kinds::Symbol = :fail,
		order_layers::Symbol = :last, cache::AbstractString = tempdir(), label::AbstractString = "fine-tuned",
		languages::AbstractString = "", base_label::AbstractString = "", rng = Random.default_rng(), verbose::Bool = true,
		on_epoch = nothing, lora::Union{Nothing, Int} = nothing, lora_alpha::Real = 8, lora_rslora::Bool = false,
		lora_targets = :all_linear, device = :auto)
	check_device(model, device, :training)
	epochs >= 1 && (lag === nothing || lag >= 1) && batch_size >= 1 && warmup >= 0 ||
		throw(ArgumentError("epochs, lag and batch_size are 1 or more, and warmup 0 or more."))
	order_layers in (:last, :all) || throw(ArgumentError("order_layers is :last or :all, not $(repr(order_layers))."))
	train = String.(collect(pages))
	valid = String.(collect(validation))
	if isempty(valid)
		order = Random.randperm(rng, length(train))
		kept = trunc(Int, length(train) * partition)
		train, valid = train[order[1:kept]], train[order[kept + 1:end]]
	end
	isempty(train) && throw(ArgumentError("No pages to train on."))
	isempty(valid) && throw(ArgumentError("No pages to validate on."))
	# the pages, read together so that a kind added is the same kind in both
	all_pages, labels = layout_pages(model, [train; valid]; kinds, new_kinds)
	added = labels[length(model.labels) + 1:end]
	dec = with_added_kinds(layout_decoder(model), length(added), rng)
	denoising = denoising_embedding(model, length(labels))
	base = model_origin(record_metadata(model), model.sha256)
	isempty(base_label) && (base_label = isempty(base.label) ? "unknown" : base.label)
	origin = Dict{String, Any}("label" => string(base_label, ":", label), "base_model" => base_label,
		"training_data" => join(unique(dirname.(abspath.([train; valid]))), "; "), "languages" => languages,
		"references" => base.references)
	tuned(d) = with_decoder(model, d, labels, denoising; origin)
	averaged = deepcopy(dec)
	parameters = decoder_weights(dec)
	moving = decoder_weights(averaged)
	adapters, averaged_adapters, best_adapters = nothing, nothing, nothing
	if lora === nothing
		trained, averaged_trained = parameters, moving
	else
		# LoRA: adapters beside the linear layers chosen, trained in their place, and the heads of kinds in full when kinds
		# are added; the moving average that of the adapters' A and B and of those heads, merged into the averaged decoder
		adapters = layout_lora(dec; rank = lora, alpha = lora_alpha, rslora = lora_rslora, targets = lora_targets, rng)
		averaged_adapters = layout_lora(averaged; rank = lora, alpha = lora_alpha, rslora = lora_rslora,
			targets = a -> any(x -> x.name == a, adapters.adapters), rng = Random.Xoshiro(0))
		full = isempty(added) ? Array{Float32}[] : layout_kind_heads(dec)
		trained = vcat(lora_parameters(adapters), full)
		averaged_trained = vcat(lora_parameters(averaged_adapters), isempty(added) ? Array{Float32}[] : layout_kind_heads(averaged))
		place = IdDict{Any, Int}(w => k for (k, w) in enumerate(parameters))
		adapted, full_places = [place[a.weight] for a in adapters.adapters], [place[w] for w in full]
		best_adapters = lora_state(averaged_adapters)
		origin["lora"] = Dict{String, Any}("rank" => lora, "alpha" => lora_alpha, "rslora" => lora_rslora, "layers" => length(adapters.adapters))
	end
	# PaddleDetection's moving average starts from zero
	foreach(w -> fill!(w, 0), averaged_trained)
	averaged_adapters === nothing || lora_merge!(averaged_adapters)
	rule = Optimisers.AdamW(Float64(learning_rate), (0.9, 0.999), Float64(weight_decay); couple = true)
	weighted = [(w, 1) for w in trained]
	state = Optimiser(rule, weighted)
	plural(n, word) = string(n, " ", word, n == 1 ? "" : "s")
	history = NamedTuple{(:epoch, :loss, :map, :map50, :validation_loss, :class, :coord, :geo, :relative, :successor, :seconds,
		:learning_rate), Tuple{Int, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64}}[]
	best, best_decoder, best_map = 0, deepcopy(dec), -Inf
	report() = (epochs = copy(history), best = best, training_pages = train, validation_pages = valid, labels = labels,
		added_kinds = added, decoder = best_decoder, lora = averaged_adapters)
	folder = mktempdir(cache; prefix = "seshat-layout-")
	try
		memories = layout_memory_cache(model, all_pages, folder; verbose)
		training = all_pages[1:length(train)]
		validating = all_pages[length(train) + 1:end]
		all(p -> isempty(p.class), validating) && throw(ArgumentError("The validation pages have no regions to measure the model on."))
		verbose && println("Training on ", plural(length(training), "page"), ", validating on ", plural(length(validating), "page"),
			isempty(added) ? "" : ", with $(plural(length(added), "new kind")) ($(join(added, ", ")))", ".")
		steps, score_to_beat, waiting = 0, -Inf, 0
		# the gradient of a batch and the arrays of its pass, used again from batch to batch
		kept_gradient, workspace = Enzyme.make_zero(dec), TrainingWorkspace()
		for epoch in 1:epochs
			started = time()
			total = 0.0
			rate = Float64(learning_rate)
			order = Random.randperm(rng, length(training))
			for batch in Iterators.partition(order, batch_size)
				rate = steps < warmup ? learning_rate * (warmup_factor + (1 - warmup_factor) * steps / warmup) : Float64(learning_rate)
				losses, gradient = layout_gradient(dec, model, training[batch], [layout_memory(memories, k) for k in batch];
					seed = rand(rng, UInt64), order_layers, gradient = kept_gradient, workspace)
				total += losses.total * length(batch)
				gradients = decoder_weights(gradient)
				adapters === nothing || (gradients = lora_step_gradients(adapters, adapted, gradients, full_places))
				clip!(gradients, weighted, Float64(clip))
				step!(state, weighted, gradients; rule = Optimisers.adjust(rule, rate))
				adapters === nothing || lora_merge!(adapters)
				# PaddleDetection's exponential moving average, with no correction of its start
				decay = Float32(ema * (1 - exp(-(steps + 1) / LAYOUT_EMA.steps)))
				for (v, w) in zip(averaged_trained, trained)
					v .= decay .* v .+ (1 - decay) .* w
				end
				averaged_adapters === nothing || lora_merge!(averaged_adapters)
				steps += 1
			end
			v = layout_validation(averaged, model, validating, labels, memories, length(training) + 1; order_layers)
			push!(history, (epoch = epoch, loss = total / length(training), map = v.map, map50 = v.map50, validation_loss = v.total, class = v.class,
				coord = v.coord, geo = v.geo, relative = v.relative, successor = v.successor, seconds = time() - started,
				learning_rate = rate))
			verbose && println("Epoch ", epoch, ": mean loss ", round(total / length(training); digits = 4), ", mAP ",
				round(v.map; digits = 4), ", mAP50 ", round(v.map50; digits = 4), ", validation loss ",
				round(v.total; digits = 4), " (kinds ", round(v.class; digits = 3), ", quadrilaterals ",
				round(v.coord + v.geo; digits = 3), ", reading order ", round(v.relative + v.successor; digits = 3), "), ",
				round(time() - started; digits = 1), " s")
			verbose && flush(stdout)
			improved = v.map > best_map
			improved && ((best, best_decoder, best_map) = (epoch, deepcopy(averaged), v.map))
			improved && averaged_adapters !== nothing && (best_adapters = lora_state(averaged_adapters))
			on_epoch === nothing || on_epoch(report(), improved ? tuned(best_decoder) : nothing)
			lag === nothing && continue
			if v.map > score_to_beat
				score_to_beat, waiting = v.map, 0
			else
				waiting += 1
				waiting >= lag && epoch >= min_epochs && break
			end
		end
	finally
		rm(folder; recursive = true, force = true)
	end
	# the averaged adapters of the best epoch, which its decoder holds merged
	averaged_adapters === nothing || lora_restore!(averaged_adapters, best_adapters)
	tuned(best_decoder), report()
end
