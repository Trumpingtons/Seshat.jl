# Ported from PaddlePaddle's PaddleOCR-VL (huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8: modeling_paddleocr_vl.py,
# image_processing_paddleocr_vl.py, chat_template.jinja), Copyright 2025 PaddlePaddle Authors, and from Hugging Face's
# transformers 5.8.1 (models/paddleocr_vl), Copyright 2025 The PaddlePaddle Team and The Hugging Face Team, both under
# the Apache License 2.0, changed in being written in Julia: see NOTICE.md.
#
# PaddleOCR-VL reads a region of a page, or a line, as a whole and writes its text, a table or a formula, as a language
# model answers a question about an image (Cui et al., 2025). Its vision encoder, as SigLIP's, cuts the region, scaled
# to a multiple of 28 pixels each way, into patches of 14 by 14 pixels, each a token, which attend to one another with
# rotary positions in two dimensions; a projector joins each 2 by 2 block of patches into one token of the decoder;
# and the decoder, ERNIE-4.5 0.3B, reads the prompt, the image's tokens in it, and writes the answer token after
# token, each the most probable, its positions rotary in three sections (time, row and column), as Qwen2-VL's.

"""
A layer of PaddleOCR-VL's vision encoder, as SigLIP's: attention among the patches after a layer normalisation
(`norm1`), its queries, keys and values (`q_weight`... `v_bias`) turned by the patches' rotary positions, then an MLP
of GELU (tanh) after another (`norm2`), each added to its input. Weights are held as PyTorch stores them, (inputs,
outputs), and applied transposed.
"""
# A weight as the file holds it: Float32, or bfloat16 as its bits (UInt16), turned into Float32 as it is used
const PaddleWeight = Union{Matrix{Float32}, Matrix{UInt16}}

struct PaddleVisionLayer
	norm1::LayerNorm
	q_weight::PaddleWeight
	q_bias::Vector{Float32}
	k_weight::PaddleWeight
	k_bias::Vector{Float32}
	v_weight::PaddleWeight
	v_bias::Vector{Float32}
	out_weight::PaddleWeight
	out_bias::Vector{Float32}
	norm2::LayerNorm
	fc1_weight::PaddleWeight
	fc1_bias::Vector{Float32}
	fc2_weight::PaddleWeight
	fc2_bias::Vector{Float32}
end

"""
A layer of ERNIE-4.5, PaddleOCR-VL's decoder: attention to the tokens before after an RMS normalisation
(`input_norm`), its queries in `heads` heads and its keys and values in fewer (grouped-query attention), all turned by
rotary positions, then a SwiGLU feed-forward layer (`gate`, `up`, `down`) after another (`post_norm`), each added to
its input; no biases. Weights as PyTorch stores them, (inputs, outputs).
"""
struct PaddleDecoderLayer
	input_norm::Vector{Float32}
	q_weight::PaddleWeight
	k_weight::PaddleWeight
	v_weight::PaddleWeight
	o_weight::PaddleWeight
	post_norm::Vector{Float32}
	gate_weight::PaddleWeight
	up_weight::PaddleWeight
	down_weight::PaddleWeight
end

"""
The network of PaddleOCR-VL: the vision encoder (the patches, `patch` pixels square, embedded by `patch_weight` and
`patch_bias`; the learned `position` of each patch of a grid of 27 by 27 (width, columns, rows), interpolated to the
region's grid; the `vision_layers`, of `vision_heads` heads, and the `post_norm`), the projector (`pre_norm`, then each
`merge` by `merge` block of patches joined, `linear1`, GELU, `linear2`), and the decoder (the `embedding` of each token,
the `layers`, `heads` heads of queries and `kv_heads` of keys and values, each of `head_size`, the RMS normalisations'
`rms_eps`, the last `norm` and the output layer, `output_weight`); the rotary frequencies of the decoder (`inv_freq`,
in the three `sections` of time, row and column) and of the encoder (`vision_inv_freq`); the tokens of the image and
of the text's end; and the tensors read from its file (`tensors`).
"""
struct PaddleOCRVLNetwork
	patch::Int
	patch_weight::Matrix{Float32}
	patch_bias::Vector{Float32}
	position::Array{Float32, 3}
	vision_layers::Vector{PaddleVisionLayer}
	vision_heads::Int
	post_norm::LayerNorm
	merge::Int
	pre_norm::LayerNorm
	linear1_weight::PaddleWeight
	linear1_bias::Vector{Float32}
	linear2_weight::PaddleWeight
	linear2_bias::Vector{Float32}
	embedding::PaddleWeight
	layers::Vector{PaddleDecoderLayer}
	heads::Int
	kv_heads::Int
	head_size::Int
	rms_eps::Float32
	norm::Vector{Float32}
	output_weight::PaddleWeight
	inv_freq::Vector{Float32}
	sections::NTuple{3, Int}
	vision_inv_freq::Vector{Float32}
	image_token::Int
	vision_start::Int
	vision_end::Int
	eos::Int
	tensors::Vector{NamedTuple{(:name, :shape, :dtype, :count), Tuple{String, Vector{Int}, String, Int}}}
end

# The tensors of PaddleOCR-VL's file it does not use: the pooling head of SigLIP and the positions of packed images
const PADDLEOCRVL_UNUSED = ("visual.vision_model.head.", "visual.vision_model.embeddings.packing_position_embedding.")

"""
	paddleocrvl_network(folder) -> PaddleOCRVLNetwork

The network of PaddleOCR-VL in `folder` (`config.json` and `model.safetensors`, as PaddlePaddle publishes it, of
bfloat16), each tensor checked against the shape its configuration gives: its weight matrices and embeddings mapped from
the file as bfloat16, the rest read as `Float32`.
"""
function paddleocrvl_network(folder::AbstractString)
	config = JSON.parse(read(joinpath(folder, "config.json"), String))
	v = config["vision_config"]
	get(config, "use_bias", false) && error("The decoder of $(folder) has biases, which Seshat does not read.")
	get(config, "hidden_act", "silu") == "silu" && get(v, "hidden_act", "gelu_pytorch_tanh") == "gelu_pytorch_tanh" ||
		error("$(folder) has activations other than PaddleOCR-VL's, which Seshat does not read.")
	get(config, "tie_word_embeddings", false) && error("$(folder) ties its output layer to its embeddings, which Seshat does not read.")
	path = joinpath(folder, "model.safetensors")
	# each tensor read from the file in turn, so that the file is not held whole beside the weights
	io = open(path)
	n = Int(ltoh(read(io, UInt64)))
	header = JSON.parse(String(read(io, n)))
	t = Dict{String, Any}(name => entry for (name, entry) in header if name != "__metadata__")
	found = NamedTuple{(:name, :shape, :dtype, :count), Tuple{String, Vector{Int}, String, Int}}[]
	function tensor(name, shape; keep::Bool = false)
		haskey(t, name) || error("$(path) has no tensor $(name): it is not a PaddleOCR-VL model as Seshat reads it.")
		entry = pop!(t, name)
		Int.(entry["shape"]) == shape || error("The tensor $(name) of $(path) has the shape $(Int.(entry["shape"])), not $(shape).")
		from, to = entry["data_offsets"]
		seek(io, 8 + n + from)
		# a weight of bfloat16 kept as the file holds it, turned into Float32 as it is used: mapped from the file, so that
		# the system reads it again from the file when memory is short, rather than keep it in swap
		values = if keep && entry["dtype"] == "BF16"
			ENDIAN_BOM == 0x04030201 ? Mmap.mmap(io, Vector{UInt16}, (to - from) ÷ 2, 8 + n + from) : ltoh.(reinterpret(UInt16, read(io, to - from)))
		else
			tensor_values(read(io, to - from), entry["dtype"])
		end
		length(values) == prod(shape) || error("The tensor $(name) of $(path) is cut short.")
		push!(found, (name = name, shape = copy(shape), dtype = String(entry["dtype"]), count = length(values)))
		values
	end
	# a weight of PyTorch's (outputs, inputs), held as (inputs, outputs)
	weight(name, outputs, inputs) = reshape(tensor(name, [outputs, inputs]; keep = true), inputs, outputs)
	vector(name, length) = tensor(name, [length])
	layer_norm(name, width, eps) = LayerNorm(vector("$(name).weight", width), vector("$(name).bias", width), eps)
	width, heads = Int(v["hidden_size"]), Int(v["num_attention_heads"])
	inner, channels, patch = Int(v["intermediate_size"]), Int(v["num_channels"]), Int(v["patch_size"])
	eps = Float32(v["layer_norm_eps"])
	grid = Int(v["image_size"]) ÷ patch
	e = "visual.vision_model."
	patch_weight = reshape(tensor("$(e)embeddings.patch_embedding.weight", [width, channels, patch, patch]), channels * patch * patch, width)
	patch_bias = vector("$(e)embeddings.patch_embedding.bias", width)
	position = reshape(tensor("$(e)embeddings.position_embedding.weight", [grid * grid, width]), width, grid, grid)
	vision_layers = PaddleVisionLayer[]
	for i in 0:Int(v["num_hidden_layers"]) - 1
		l = "$(e)encoder.layers.$(i)"
		push!(vision_layers, PaddleVisionLayer(layer_norm("$(l).layer_norm1", width, eps),
			weight("$(l).self_attn.q_proj.weight", width, width), vector("$(l).self_attn.q_proj.bias", width),
			weight("$(l).self_attn.k_proj.weight", width, width), vector("$(l).self_attn.k_proj.bias", width),
			weight("$(l).self_attn.v_proj.weight", width, width), vector("$(l).self_attn.v_proj.bias", width),
			weight("$(l).self_attn.out_proj.weight", width, width), vector("$(l).self_attn.out_proj.bias", width),
			layer_norm("$(l).layer_norm2", width, eps), weight("$(l).mlp.fc1.weight", inner, width), vector("$(l).mlp.fc1.bias", inner),
			weight("$(l).mlp.fc2.weight", width, inner), vector("$(l).mlp.fc2.bias", width)))
	end
	post_norm = layer_norm("$(e)post_layernorm", width, eps)
	merge = Int(v["spatial_merge_size"])
	joined = width * merge * merge
	hidden = Int(config["hidden_size"])
	pre_norm = layer_norm("mlp_AR.pre_norm", width, 1.0f-5)
	linear1_weight, linear1_bias = weight("mlp_AR.linear_1.weight", joined, joined), vector("mlp_AR.linear_1.bias", joined)
	linear2_weight, linear2_bias = weight("mlp_AR.linear_2.weight", hidden, joined), vector("mlp_AR.linear_2.bias", hidden)
	tokens = Int(config["vocab_size"])
	decoder_heads, kv_heads = Int(config["num_attention_heads"]), Int(config["num_key_value_heads"])
	head_size = Int(get(config, "head_dim", hidden ÷ decoder_heads))
	feed = Int(config["intermediate_size"])
	embedding = reshape(tensor("model.embed_tokens.weight", [tokens, hidden]; keep = true), hidden, tokens)
	layers = PaddleDecoderLayer[]
	for i in 0:Int(config["num_hidden_layers"]) - 1
		l = "model.layers.$(i)"
		push!(layers, PaddleDecoderLayer(vector("$(l).input_layernorm.weight", hidden),
			weight("$(l).self_attn.q_proj.weight", decoder_heads * head_size, hidden),
			weight("$(l).self_attn.k_proj.weight", kv_heads * head_size, hidden),
			weight("$(l).self_attn.v_proj.weight", kv_heads * head_size, hidden),
			weight("$(l).self_attn.o_proj.weight", hidden, decoder_heads * head_size),
			vector("$(l).post_attention_layernorm.weight", hidden), weight("$(l).mlp.gate_proj.weight", feed, hidden),
			weight("$(l).mlp.up_proj.weight", feed, hidden), weight("$(l).mlp.down_proj.weight", hidden, feed)))
	end
	norm = vector("model.norm.weight", hidden)
	output_weight = weight("lm_head.weight", tokens, hidden)
	close(io)
	unused = filter(name -> !any(p -> startswith(name, p), PADDLEOCRVL_UNUSED), collect(keys(t)))
	isempty(unused) || error("$(path) has tensors Seshat does not read: $(join(sort!(unused), ", ")).")
	sections = Tuple(Int.(config["rope_scaling"]["mrope_section"]))
	length(sections) == 3 && 2sum(sections) == head_size || error("$(folder) has rotary sections Seshat does not read.")
	theta = Float32(config["rope_theta"])
	inv_freq = [1.0f0 / theta^(Float32(i) / head_size) for i in 0:2:head_size - 1]
	vision_rotary = width ÷ heads ÷ 2
	vision_inv_freq = [1.0f0 / 10000.0f0^(Float32(i) / vision_rotary) for i in 0:2:vision_rotary - 1]
	PaddleOCRVLNetwork(patch, patch_weight, patch_bias, position, vision_layers, heads, post_norm, merge, pre_norm,
		linear1_weight, linear1_bias, linear2_weight, linear2_bias, embedding, layers, decoder_heads, kv_heads, head_size,
		Float32(config["rms_norm_eps"]), norm, output_weight, inv_freq, sections, vision_inv_freq,
		Int(config["image_token_id"]), Int(config["vision_start_token_id"]), Int(config["vision_end_token_id"]),
		Int(get(config, "eos_token_id", 2)), found)
end

"""
	paddleocrvl_size(height, width; factor = 28, min_pixels = 112896, max_pixels = 1003520) -> (height, width)

The size to which PaddleOCR-VL scales an image of `height` by `width` pixels, as its image processor's `smart_resize`:
each a multiple of `factor`, the area between `min_pixels` and `max_pixels`, the aspect kept as near as it can be; a
side shorter than `factor` first made `factor` long, the other scaled with it. An aspect beyond 200 is an error.
"""
function paddleocrvl_size(height::Integer, width::Integer; factor::Int = 28, min_pixels::Int = 112896, max_pixels::Int = 1003520)
	if height < factor
		width = round(Int, width * factor / height)
		height = factor
	end
	if width < factor
		height = round(Int, height * factor / width)
		width = factor
	end
	max(height, width) / min(height, width) > 200 &&
		throw(ArgumentError("PaddleOCR-VL reads images of an aspect up to 200; this one is $(max(height, width) / min(height, width))."))
	h = round(Int, height / factor) * factor
	w = round(Int, width / factor) * factor
	if h * w > max_pixels
		beta = sqrt(height * width / max_pixels)
		h = max(factor, floor(Int, height / beta / factor) * factor)
		w = max(factor, floor(Int, width / beta / factor) * factor)
	elseif h * w < min_pixels
		beta = sqrt(min_pixels / (height * width))
		h = ceil(Int, height * beta / factor) * factor
		w = ceil(Int, width * beta / factor) * factor
	end
	h, w
end

"""
	paddleocrvl_input(image; min_pixels = 112896, max_pixels = 1003520) -> Array{Float32, 3}

The image `image` (bands, width, height; one band for grey, read as three alike) as PaddleOCR-VL's image processor of
PIL prepares it: scaled to `paddleocrvl_size` by Pillow's bicubic filter, its values over 255, less 0.5, over 0.5
(width, height, 3).
"""
function paddleocrvl_input(image::AbstractArray{<:Real, 3}; min_pixels::Int = 112896, max_pixels::Int = 1003520)
	bands = size(image, 1)
	h, w = paddleocrvl_size(size(image, 3), size(image, 2); min_pixels, max_pixels)
	x = Array{Float32}(undef, w, h, 3)
	for band in 1:3
		scaled = resize(UInt8.(image[min(band, bands), :, :]), w, h; filter = :bicubic)
		x[:, :, band] = (Float32.(scaled .* 0.00392156862745098) .- 0.5f0) ./ 0.5f0
	end
	x
end

"""
The learned positions of the encoder (width, 27, 27) interpolated to a grid of `rows` by `columns` patches, as
PyTorch's bilinear `interpolate` without aligned corners computes them: one column for each patch, row by row.
"""
function paddleocrvl_positions(position::Array{Float32, 3}, rows::Int, columns::Int)
	width, across, down = size(position)
	function sources(n, out)
		scale = Float32(n) / Float32(out)
		map(0:out - 1) do i
			real = max(scale * (Float32(i) + 0.5f0) - 0.5f0, 0.0f0)
			i0 = unsafe_trunc(Int, real)
			lambda1 = min(max(real - Float32(i0), 0.0f0), 1.0f0)
			(i0 + 1, i0 + (i0 < n - 1 ? 1 : 0) + 1, 1.0f0 - lambda1, lambda1)
		end
	end
	ys, xs = sources(down, rows), sources(across, columns)
	out = Matrix{Float32}(undef, width, rows * columns)
	@inbounds for r in 1:rows, c in 1:columns
		y0, y1, h0, h1 = ys[r]
		x0, x1, w0, w1 = xs[c]
		j = (r - 1) * columns + c
		@simd for d in 1:width
			out[d, j] = h0 * (w0 * position[d, x0, y0] + w1 * position[d, x1, y0]) + h1 * (w0 * position[d, x0, y1] + w1 * position[d, x1, y1])
		end
	end
	out
end

"""GELU of the tanh approximation, as PyTorch's `gelu(approximate = "tanh")`, in place."""
function paddleocrvl_gelu_tanh!(y::AbstractArray{Float32})
	@inbounds for i in eachindex(y)
		x = y[i]
		y[i] = 0.5f0 * x * (1.0f0 + tanh(0.7978846f0 * (x + 0.044715f0 * x * x * x)))
	end
	y
end

"""`transpose(weight) * x .+ bias` (weight as PyTorch stores it, (inputs, outputs)), written into `y`."""
function paddleocrvl_project!(y::AbstractMatrix{Float32}, weight::Matrix{Float32}, bias::Union{Nothing, Vector{Float32}}, x::AbstractMatrix{Float32})
	LinearAlgebra.mul!(y, transpose(weight), x)
	bias === nothing || (y .+= bias)
	y
end

"""The value of the bfloat16 `h` (its bits), as a Float32: exactly, as bfloat16 is Float32 cut to its first 16 bits."""
bf16(h::UInt16) = reinterpret(Float32, UInt32(h) << 16)

"""
`transpose(weight) * x .+ bias` for a weight held as bfloat16 (its bits): for one column, each output a sum over the
weight's column, the columns shared among the threads; for more, the weight turned into Float32 a block of outputs at a
time and multiplied by BLAS.
"""
function paddleocrvl_project!(y::AbstractMatrix{Float32}, weight::Matrix{UInt16}, bias::Union{Nothing, Vector{Float32}}, x::AbstractMatrix{Float32})
	inputs, outputs = size(weight)
	if size(x, 2) == 1
		chunks = collect(Iterators.partition(1:outputs, cld(outputs, 4 * Threads.nthreads())))
		Threads.@threads for chunk in chunks
			@inbounds for j in chunk
				s = 0.0f0
				@simd for i in 1:inputs
					s = muladd(bf16(weight[i, j]), x[i, 1], s)
				end
				y[j, 1] = s
			end
		end
	else
		block = min(outputs, 512)
		widened = Matrix{Float32}(undef, inputs, block)
		for from in 1:block:outputs
			to = min(from + block - 1, outputs)
			w = view(widened, :, 1:to - from + 1)
			@inbounds for (k, j) in enumerate(from:to)
				@simd for i in 1:inputs
					w[i, k] = bf16(weight[i, j])
				end
			end
			LinearAlgebra.mul!(view(y, from:to, :), transpose(w), x)
		end
	end
	bias === nothing || (y .+= bias)
	y
end

"""The embeddings of the tokens `tokens` (ids from 0), one column each, as Float32."""
paddleocrvl_embedding(network, tokens::AbstractVector{Int}) = paddleocrvl_widen(network.embedding[:, tokens .+ 1])

paddleocrvl_widen(w::Matrix{Float32}) = w
paddleocrvl_widen(w::Matrix{UInt16}) = bf16.(w)


"""
`x` (heads × size, places) turned by the rotary angles `angles` (size ÷ 2, places) in place, as `rotate_half` turns
it: in each head, the dimension `d` of the first half and `d` of the second turned together by the angle `d`.
"""
function paddleocrvl_rotate!(x::AbstractMatrix{Float32}, cosines::AbstractMatrix{Float32}, sines::AbstractMatrix{Float32}, size_head::Int)
	half = size_head ÷ 2
	@inbounds for j in axes(x, 2), h in 0:Base.size(x, 1) ÷ size_head - 1
		o = h * size_head
		@simd for d in 1:half
			a, b = x[o + d, j], x[o + d + half, j]
			c, s = cosines[d, j], sines[d, j]
			x[o + d, j] = a * c - b * s
			x[o + d + half, j] = b * c + a * s
		end
	end
	x
end

"""
The attention of the queries `q` (heads × size, queries) to the keys `k` and values `v` (groups × size, keys), each
group of keys and values shared by `heads ÷ groups` heads of queries, written into `out` (heads × size, queries); with
`causal`, query `i` sees the keys up to `first + i` alone.
"""
function paddleocrvl_attention!(out::AbstractMatrix{Float32}, q::AbstractMatrix{Float32}, k::AbstractMatrix{Float32},
		v::AbstractMatrix{Float32}, heads::Int, groups::Int, size_head::Int; causal::Bool = false, first::Int = 1,
		scores::Matrix{Float32} = Matrix{Float32}(undef, size(k, 2), size(q, 2)))
	scale = Float32(size_head^-0.5)
	per = heads ÷ groups
	keys, queries = size(k, 2), size(q, 2)
	s = view(scores, 1:keys, 1:queries)
	for h in 1:heads
		r = (h - 1) * size_head + 1:h * size_head
		g = ((h - 1) ÷ per) * size_head + 1:((h - 1) ÷ per + 1) * size_head
		LinearAlgebra.mul!(s, transpose(view(k, g, :)), view(q, r, :), scale, false)
		if causal
			@inbounds for j in 1:queries, i in first + j + 1:keys
				s[i, j] = -Inf32
			end
		end
		trocr_softmax!(s)
		LinearAlgebra.mul!(view(out, r, :), view(v, g, :), s)
	end
	out
end

"""
	paddleocrvl_encode(network, x; layers = length(network.vision_layers)) -> Matrix{Float32}

The image `x` (width, height, 3), as `paddleocrvl_input` prepares it, encoded by the vision encoder of `network`: one
column for each patch, row by row, after the last normalisation; or, with fewer `layers`, the output of that layer,
before it.
"""
function paddleocrvl_encode(network::PaddleOCRVLNetwork, x::Array{Float32, 3}; layers::Int = length(network.vision_layers))
	p = network.patch
	columns, rows = size(x, 1) ÷ p, size(x, 2) ÷ p
	n = rows * columns
	patches = Matrix{Float32}(undef, p * p * 3, n)
	for row in 0:rows - 1, column in 0:columns - 1
		# each patch's values by band, row and column, as PyTorch flattens the weights of its convolution
		patches[:, row * columns + column + 1] = vec(view(x, column * p + 1:column * p + p, row * p + 1:row * p + p, :))
	end
	width = length(network.patch_bias)
	h = paddleocrvl_project!(Matrix{Float32}(undef, width, n), network.patch_weight, network.patch_bias, patches)
	h .+= paddleocrvl_positions(network.position, rows, columns)
	# the rotary angles of each patch: its row, then its column, by each frequency, for each half of a head
	f = length(network.vision_inv_freq)
	angles = Matrix{Float32}(undef, 2f, n)
	for row in 0:rows - 1, column in 0:columns - 1
		j = row * columns + column + 1
		for i in 1:f
			angles[i, j] = Float32(row) * network.vision_inv_freq[i]
			angles[f + i, j] = Float32(column) * network.vision_inv_freq[i]
		end
	end
	cosines, sines = cos.(angles), sin.(angles)
	size_head = width ÷ network.vision_heads
	normed, q, k, v, heads, projected = (Matrix{Float32}(undef, width, n) for _ in 1:6)
	hidden = Matrix{Float32}(undef, length(first(network.vision_layers).fc1_bias), n)
	scores = Matrix{Float32}(undef, n, n)
	for layer in network.vision_layers[1:layers]
		layer_norm!(normed, layer.norm1, h)
		paddleocrvl_rotate!(paddleocrvl_project!(q, layer.q_weight, layer.q_bias, normed), cosines, sines, size_head)
		paddleocrvl_rotate!(paddleocrvl_project!(k, layer.k_weight, layer.k_bias, normed), cosines, sines, size_head)
		paddleocrvl_project!(v, layer.v_weight, layer.v_bias, normed)
		paddleocrvl_attention!(heads, q, k, v, network.vision_heads, network.vision_heads, size_head; scores)
		h .+= paddleocrvl_project!(projected, layer.out_weight, layer.out_bias, heads)
		layer_norm!(normed, layer.norm2, h)
		paddleocrvl_gelu_tanh!(paddleocrvl_project!(hidden, layer.fc1_weight, layer.fc1_bias, normed))
		h .+= paddleocrvl_project!(projected, layer.fc2_weight, layer.fc2_bias, hidden)
	end
	layers < length(network.vision_layers) && return h
	layer_norm!(normed, network.post_norm, h)
end

"""
	paddleocrvl_project(network, encoded, rows, columns) -> Matrix{Float32}

The encoded patches `encoded` of a grid of `rows` by `columns` joined by the projector of `network` into the
decoder's tokens of the image: normalised, each 2 by 2 block of patches side by side (its top row, then its bottom
one), then `linear1`, GELU and `linear2`; one column for each block, row by row.
"""
function paddleocrvl_project(network::PaddleOCRVLNetwork, encoded::AbstractMatrix{Float32}, rows::Int, columns::Int)
	m = network.merge
	width = size(encoded, 1)
	normed = layer_norm!(similar(encoded), network.pre_norm, encoded)
	down, across = rows ÷ m, columns ÷ m
	joined = Matrix{Float32}(undef, width * m * m, down * across)
	for r in 0:down - 1, c in 0:across - 1, i in 0:m - 1, j in 0:m - 1
		joined[(i * m + j) * width + 1:(i * m + j + 1) * width, r * across + c + 1] = view(normed, :, (r * m + i) * columns + c * m + j + 1)
	end
	hidden = trocr_gelu!(paddleocrvl_project!(Matrix{Float32}(undef, length(network.linear1_bias), size(joined, 2)),
		network.linear1_weight, network.linear1_bias, joined))
	paddleocrvl_project!(Matrix{Float32}(undef, length(network.linear2_bias), size(joined, 2)), network.linear2_weight, network.linear2_bias, hidden)
end

"""
The keys and values the decoder's layers have computed of the tokens so far (`keys[l]` and `values[l]`, (kv heads ×
size, places), of layer `l`, rotated), `length` of their columns filled, made longer as the text grows; and the
position of the next token (`next`).
"""
mutable struct PaddleOCRVLCache
	keys::Vector{Matrix{Float32}}
	values::Vector{Matrix{Float32}}
	length::Int
	next::Int
end

function PaddleOCRVLCache(network::PaddleOCRVLNetwork, places::Int)
	rows = network.kv_heads * network.head_size
	PaddleOCRVLCache([Matrix{Float32}(undef, rows, places) for _ in network.layers],
		[Matrix{Float32}(undef, rows, places) for _ in network.layers], 0, 0)
end

function make_room!(cache::PaddleOCRVLCache, places::Int)
	size(cache.keys[1], 2) >= places && return cache
	n = max(places, 2size(cache.keys[1], 2))
	for l in eachindex(cache.keys)
		keys, values = cache.keys[l], cache.values[l]
		cache.keys[l] = Matrix{Float32}(undef, size(keys, 1), n)
		cache.values[l] = Matrix{Float32}(undef, size(values, 1), n)
		copyto!(view(cache.keys[l], :, 1:cache.length), view(keys, :, 1:cache.length))
		copyto!(view(cache.values[l], :, 1:cache.length), view(values, :, 1:cache.length))
	end
	cache
end

"""The RMS normalisation of each column of `x` by `weight`, written into `y`, in `Float32` as ERNIE-4.5 computes it."""
function paddleocrvl_rms!(y::AbstractMatrix{Float32}, weight::Vector{Float32}, x::AbstractMatrix{Float32}, eps::Float32)
	n = Float32(size(x, 1))
	@inbounds for j in axes(x, 2)
		s = 0.0f0
		@simd for i in axes(x, 1)
			s += x[i, j] * x[i, j]
		end
		r = 1.0f0 / sqrt(s / n + eps)
		@simd for i in axes(x, 1)
			y[i, j] = weight[i] * (x[i, j] * r)
		end
	end
	y
end

"""
The rotary cosines and sines of the decoder (size ÷ 2, places) for the `positions` (3, places) of time, row and
column: frequency `i` turned by the position of its section (`network.sections`).
"""
function paddleocrvl_angles(network::PaddleOCRVLNetwork, positions::AbstractMatrix{Int})
	f = length(network.inv_freq)
	a, b, _ = network.sections
	angles = Matrix{Float32}(undef, f, size(positions, 2))
	for j in axes(positions, 2), i in 1:f
		section = i <= a ? 1 : i <= a + b ? 2 : 3
		angles[i, j] = Float32(positions[section, j]) * network.inv_freq[i]
	end
	cos.(angles), sin.(angles)
end

"""
The decoder of `network` on the embedded tokens `x` (width, tokens), of `positions` (3, tokens), after those of
`cache`, which it extends: the logits of the last token.
"""
function paddleocrvl_decode!(cache::PaddleOCRVLCache, network::PaddleOCRVLNetwork, x::AbstractMatrix{Float32}, positions::AbstractMatrix{Int})
	tokens = size(x, 2)
	start = cache.length
	make_room!(cache, start + tokens)
	cosines, sines = paddleocrvl_angles(network, positions)
	width = size(x, 1)
	h = copy(x)
	normed = similar(h)
	q = Matrix{Float32}(undef, network.heads * network.head_size, tokens)
	heads = similar(q)
	kv = network.kv_heads * network.head_size
	feed = size(first(network.layers).gate_weight, 2)
	gate, up = Matrix{Float32}(undef, feed, tokens), Matrix{Float32}(undef, feed, tokens)
	projected = similar(h)
	scores = Matrix{Float32}(undef, start + tokens, tokens)
	for (l, layer) in enumerate(network.layers)
		paddleocrvl_rms!(normed, layer.input_norm, h, network.rms_eps)
		paddleocrvl_rotate!(paddleocrvl_project!(q, layer.q_weight, nothing, normed), cosines, sines, network.head_size)
		k = view(cache.keys[l], :, start + 1:start + tokens)
		v = view(cache.values[l], :, start + 1:start + tokens)
		paddleocrvl_rotate!(paddleocrvl_project!(k, layer.k_weight, nothing, normed), cosines, sines, network.head_size)
		paddleocrvl_project!(v, layer.v_weight, nothing, normed)
		paddleocrvl_attention!(heads, q, view(cache.keys[l], :, 1:start + tokens), view(cache.values[l], :, 1:start + tokens),
			network.heads, network.kv_heads, network.head_size; causal = true, first = start, scores)
		h .+= paddleocrvl_project!(projected, layer.o_weight, nothing, heads)
		paddleocrvl_rms!(normed, layer.post_norm, h, network.rms_eps)
		paddleocrvl_project!(gate, layer.gate_weight, nothing, normed)
		paddleocrvl_project!(up, layer.up_weight, nothing, normed)
		@inbounds @simd for i in eachindex(gate)
			g = gate[i]
			gate[i] = g / (1.0f0 + exp(-g)) * up[i]
		end
		h .+= paddleocrvl_project!(projected, layer.down_weight, nothing, gate)
	end
	cache.length = start + tokens
	cache.next = maximum(positions) + 1
	final = paddleocrvl_rms!(Matrix{Float32}(undef, width, 1), network.norm, view(h, :, tokens:tokens), network.rms_eps)
	vec(paddleocrvl_project!(Matrix{Float32}(undef, size(network.output_weight, 2), 1), network.output_weight, nothing, final))
end

"""
The prompt's tokens `prompt`, its image tokens (`network.image_token`) standing for the columns of `image` (the
projector's tokens, of a grid of `rows` by `columns` blocks), embedded, and their positions (3, tokens): the text's
the same in the three sections, counting on; the image's (0, row, column) after the text before it; the text after it
counting on from the greatest position before.
"""
function paddleocrvl_embed(network::PaddleOCRVLNetwork, prompt::AbstractVector{Int}, image::AbstractMatrix{Float32}, rows::Int, columns::Int)
	x = paddleocrvl_embedding(network, prompt)
	places = findall(==(network.image_token), prompt)
	length(places) == size(image, 2) || error("The prompt has $(length(places)) tokens of the image for its $(size(image, 2)) tokens.")
	x[:, places] = image
	positions = Matrix{Int}(undef, 3, length(prompt))
	next = 0
	i = 1
	while i <= length(prompt)
		if prompt[i] == network.image_token
			start = next
			for r in 0:rows - 1, c in 0:columns - 1
				positions[:, i] = [start, start + r, start + c]
				i += 1
			end
			next = start + max(rows, columns)
		else
			positions[:, i] .= next
			next += 1
			i += 1
		end
	end
	x, positions
end

"""
	paddleocrvl_generate(network, prompt, image, rows, columns; max_tokens = 4096) -> (tokens, probabilities, first_logits)

The tokens PaddleOCR-VL writes after `prompt`, its image tokens standing for `image` (the projector's output on a grid
of `rows` by `columns` blocks), each the most probable, until the end of the text or `max_tokens`; the probability of
each; and the logits of the first.
"""
function paddleocrvl_generate(network::PaddleOCRVLNetwork, prompt::AbstractVector{Int}, image::AbstractMatrix{Float32},
		rows::Int, columns::Int; max_tokens::Int = 4096)
	x, positions = paddleocrvl_embed(network, prompt, image, rows, columns)
	cache = PaddleOCRVLCache(network, length(prompt) + 64)
	logits = paddleocrvl_decode!(cache, network, x, positions)
	first_logits = copy(logits)
	written = Int[]
	probabilities = Float32[]
	while length(written) < max_tokens
		token = argmax(logits) - 1
		token == network.eos && break
		push!(written, token)
		push!(probabilities, 1.0f0 / sum(l -> exp(l - logits[token + 1]), logits))
		length(written) == max_tokens && break
		p = cache.next
		logits = paddleocrvl_decode!(cache, network, paddleocrvl_embedding(network, [token]), fill(p, 3, 1))
	end
	written, probabilities, first_logits
end

"""
	PaddleOCRVLRecogniser

A recognition model of PaddleOCR-VL ([`PaddleOCRVLNetwork`](@ref)), which reads a line, or a region, as a whole: its
`network`, its `tokenizer`, the bytes each token writes (`token_bytes`, none for a special token), the `task` its
prompt asks (`"OCR:"` for text), the most tokens it writes (`max_tokens`) and its `metadata`. Made by
[`load_paddleocr_vl`](@ref); run by `recognise`.

A line is cut as the box around its outline, as TrOCR's, and read whole: PaddleOCR-VL scales it to a multiple of 28
pixels each way, its area between 112,896 and 1,003,520 pixels, keeping its aspect. It does not say where on the line
it read a character: its characters are spread evenly along the line. Its `network_output` is the probability of
each token written (rows, token 0 first), with the probability of the others 0, one column for each token.
"""
struct PaddleOCRVLRecogniser <: AbstractRecogniser
	network::PaddleOCRVLNetwork
	tokenizer::PaddleOCRVLTokenizer
	token_bytes::Vector{Vector{UInt8}}
	task::String
	max_tokens::Int
	metadata::Dict{String, Any}
end

function Base.show(io::IO, model::PaddleOCRVLRecogniser)
	n = model.network
	print(io, "PaddleOCRVLRecogniser(", length(n.vision_layers), " encoder layers, ", length(n.layers), " decoder layers, ",
		size(n.embedding, 2), " tokens, task ", repr(model.task), ")")
end

# The bytes each token writes: a piece's text, `▁` a space; a byte's piece (`<0x41>`) its byte; none of a special token
function paddleocrvl_token_bytes(tokenizer::PaddleOCRVLTokenizer)
	map(eachindex(tokenizer.pieces)) do i
		piece = tokenizer.pieces[i]
		tokenizer.special[i] && return UInt8[]
		m = match(r"^<0x(?<byte>[0-9A-F]{2})>$", piece)
		m === nothing ? Vector{UInt8}(codeunits(replace(piece, '▁' => ' '))) : [parse(UInt8, m[:byte]; base = 16)]
	end
end

"""Whether `folder` holds a LoRA adapter of PaddleOCR-VL, as PEFT saves one (`adapter_config.json`, `adapter_model.safetensors`)."""
function is_paddleocrvl_adapter_folder(folder::AbstractString)
	isdir(folder) && all(f -> isfile(joinpath(folder, f)), ("adapter_config.json", "adapter_model.safetensors")) || return false
	config = JSON.parse(read(joinpath(folder, "adapter_config.json"), String))
	occursin("PaddleOCR-VL", string(get(config, "base_model_name_or_path", "")))
end

# The projections of a layer of PaddleOCR-VL's decoder a LoRA adapter may change, as PEFT names them, and the field of
# PaddleDecoderLayer of each
const PADDLEOCRVL_LORA_TARGETS = Dict("self_attn.q_proj" => :q_weight, "self_attn.k_proj" => :k_weight,
	"self_attn.v_proj" => :v_weight, "self_attn.o_proj" => :o_weight, "mlp.gate_proj" => :gate_weight,
	"mlp.up_proj" => :up_weight, "mlp.down_proj" => :down_weight)

"""
	paddleocrvl_adapt!(network, folder) -> network

The decoder of `network` changed by the LoRA adapter in `folder`, as PEFT saves one (`adapter_config.json`,
`adapter_model.safetensors`): each projection it adapts, W of (inputs, outputs), becomes W + (alpha / r) Aᵀ Bᵀ, its
low-rank matrices A (r, inputs) and B (outputs, r) and their scale `lora_alpha` / `r` from the adapter, as PEFT's
`merge_and_unload` merges them; in `Float32`, as a change of rank r is mostly smaller than the steps of bfloat16. A
plain LoRA only (no DoRA, rsLoRA, biases or modules saved whole), of the decoder's projections; another is an error.
"""
function paddleocrvl_adapt!(network::PaddleOCRVLNetwork, folder::AbstractString)
	config = JSON.parse(read(joinpath(folder, "adapter_config.json"), String))
	plain = get(config, "peft_type", "") == "LORA" && get(config, "use_dora", false) == false &&
		get(config, "use_rslora", false) == false && get(config, "fan_in_fan_out", false) == false &&
		get(config, "bias", "none") == "none" && get(config, "lora_bias", false) == false && get(config, "modules_to_save", nothing) === nothing &&
		isempty(something(get(config, "rank_pattern", nothing), Dict())) && isempty(something(get(config, "alpha_pattern", nothing), Dict()))
	plain || error("The adapter in $(folder) is not a plain LoRA, which Seshat reads.")
	scale = Float32(config["lora_alpha"]) / Float32(config["r"])
	path = joinpath(folder, "adapter_model.safetensors")
	_, tensors = read_safetensors(read(path), path)
	pattern = r"^base_model\.model\.model\.language_model\.layers\.(?<layer>\d+)\.(?<target>(?:self_attn|mlp)\.[a-z_]+)\.lora_(?<part>[AB])\.weight$"
	pairs = Dict{Tuple{Int, String}, Dict{String, Tensor}}()
	for (name, tensor) in tensors
		m = match(pattern, name)
		(m === nothing || !haskey(PADDLEOCRVL_LORA_TARGETS, m[:target])) && error("$(path) has the tensor $(name), which Seshat does not read.")
		layer = parse(Int, m[:layer])
		0 <= layer < length(network.layers) || error("$(path) adapts the layer $(layer), which $(length(network.layers)) layers do not have.")
		get!(Dict{String, Tensor}, pairs, (layer, m[:target]))[m[:part]] = tensor
	end
	for ((layer, target), parts) in sort!(collect(pairs); by = first)
		haskey(parts, "A") && haskey(parts, "B") || error("$(path) has only one of the two matrices of layer $(layer), $(target).")
		field = PADDLEOCRVL_LORA_TARGETS[target]
		weight = getfield(network.layers[layer + 1], field)
		inputs, outputs = size(weight)
		a, b = parts["A"], parts["B"]
		rank = a.shape[1]
		(a.shape == [rank, inputs] && b.shape == [outputs, rank]) ||
			error("The matrices of layer $(layer), $(target), of $(path) have the shapes $(a.shape) and $(b.shape), not ($(rank), $(inputs)) and ($(outputs), $(rank)).")
		# PyTorch's (rows, columns) read in Julia's order: Aᵀ (inputs, r) and Bᵀ (r, outputs)
		merged = weight isa Matrix{UInt16} ? bf16.(weight) : copy(weight)
		LinearAlgebra.mul!(merged, reshape(a.values, inputs, rank), reshape(b.values, rank, outputs), scale, 1.0f0)
		old = network.layers[layer + 1]
		network.layers[layer + 1] = PaddleDecoderLayer((name == field ? merged : getfield(old, name) for name in fieldnames(PaddleDecoderLayer))...)
	end
	network
end

"""
	load_paddleocr_vl(folder; adapter = nothing, task = "OCR:", max_tokens = 4096, metadata) -> PaddleOCRVLRecogniser

The PaddleOCR-VL model in `folder`, as PaddlePaddle publishes it (`config.json`, `model.safetensors`, `tokenizer.json`),
which reads with the prompt `task`: `"OCR:"` (text), `"Table Recognition:"` (a table, in OTSL's tokens), `"Formula
Recognition:"` (a formula, in LaTeX), `"Chart Recognition:"`, `"Seal Recognition:"` or `"Spotting:"`; writing at most
`max_tokens` tokens, as PaddleX allows. With `adapter`, the folder of a LoRA adapter of its decoder, as PEFT saves one, the
adapter is merged into its weights ([`paddleocrvl_adapt!`](@ref)). An adapter is trained on the weights of one version
of PaddleOCR-VL, and reads well only merged into them.
"""
function load_paddleocr_vl(folder::AbstractString; adapter::Union{AbstractString, Nothing} = nothing, task::AbstractString = "OCR:",
		max_tokens::Int = 4096, metadata::AbstractDict = Dict{String, Any}())
	network = paddleocrvl_network(folder)
	if adapter !== nothing
		paddleocrvl_adapt!(network, adapter)
		# where the merged model comes from: the adapter's origin, a published adapter known by its checksum, and the model
		# it was merged into as its base, unless `metadata` says it
		origin = model_origin(Dict{String, Any}(), folder_sha256(adapter))
		if !isempty(origin.label) && !haskey(metadata, "seshat")
			base = model_origin(Dict{String, Any}(), folder_sha256(folder))
			metadata = merge(Dict{String, Any}(metadata), Dict{String, Any}("seshat" => Dict{String, Any}("label" => origin.label,
				"base_model" => base.label, "languages" => origin.languages, "training_data" => origin.training_data,
				"references" => origin.references)))
		end
	end
	tokenizer = paddleocrvl_tokenizer(joinpath(folder, "tokenizer.json"))
	length(tokenizer.pieces) <= size(network.embedding, 2) ||
		error("The tokenizer of $(folder) has $(length(tokenizer.pieces)) tokens, more than the $(size(network.embedding, 2)) of its network.")
	PaddleOCRVLRecogniser(network, tokenizer, paddleocrvl_token_bytes(tokenizer), String(task), max_tokens, Dict{String, Any}(metadata))
end

"""Whether `folder` holds a PaddleOCR-VL model, as PaddlePaddle publishes it, with its weights and tokenizer."""
function is_paddleocrvl_folder(folder::AbstractString)
	isdir(folder) && all(f -> isfile(joinpath(folder, f)), ("config.json", "model.safetensors", "tokenizer.json")) || return false
	get(JSON.parse(read(joinpath(folder, "config.json"), String)), "model_type", "") == "paddleocr_vl"
end

"""
	paddleocrvl_prompt(model, blocks; task = model.task) -> Vector{Int}

The tokens of PaddleOCR-VL's prompt for an image of `blocks` tokens, as its chat template writes it for one user's
message of the image and `task`, then the assistant's turn: `<|begin_of_sentence|>User: <|IMAGE_START|>`, the image's
tokens, `<|IMAGE_END|>`, the task, a new line, `Assistant:` and a new line.
"""
function paddleocrvl_prompt(model::PaddleOCRVLRecogniser, blocks::Int; task::AbstractString = model.task)
	tokens = encode(model.tokenizer, "<|begin_of_sentence|>User: <|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>" * task * "\nAssistant:\n")
	i = findfirst(==(model.network.image_token), tokens)
	[tokens[1:i - 1]; fill(model.network.image_token, blocks); tokens[i + 1:end]]
end

"""
	paddleocrvl_read(model, image; task = model.task, max_tokens = model.max_tokens) -> (tokens, probabilities)

The tokens PaddleOCR-VL writes for the image `image` (bands, width, height) asked `task`, each the most probable, and
the probability of each.
"""
function paddleocrvl_read(model::PaddleOCRVLRecogniser, image::AbstractArray{<:Real, 3}; task::AbstractString = model.task,
		max_tokens::Int = model.max_tokens)
	network = model.network
	x = paddleocrvl_input(image)
	rows, columns = size(x, 2) ÷ network.patch, size(x, 1) ÷ network.patch
	projected = paddleocrvl_project(network, paddleocrvl_encode(network, x), rows, columns)
	m = network.merge
	prompt = paddleocrvl_prompt(model, size(projected, 2); task)
	tokens, probabilities, _ = paddleocrvl_generate(network, prompt, projected, rows ÷ m, columns ÷ m; max_tokens)
	tokens, probabilities
end

line_image(model::PaddleOCRVLRecogniser, cut::Array{UInt8, 3}) = size(cut, 2) == 0 || size(cut, 3) == 0 ? nothing : cut

network_input(model::PaddleOCRVLRecogniser, image::Array{UInt8, 3}) = Float32.(image)

"""The line `line` of `image` as PaddleOCR-VL reads it: the pixels of the box around its outline, as TrOCR's."""
line_cut(model::PaddleOCRVLRecogniser, image::Array{UInt8, 3}, line::TextLine) = outline_box_cut(image, line)

"""
The tokens `model` writes for the line image `input` (bands, width, height), as a matrix (tokens, places): for each
token written, its probability in its row, the other rows 0.
"""
function network_output(model::PaddleOCRVLRecogniser, input::Array{Float32, 3})
	tokens, probabilities = paddleocrvl_read(model, input)
	output = zeros(Float32, size(model.network.embedding, 2), length(tokens))
	for (k, (t, p)) in enumerate(zip(tokens, probabilities))
		output[t + 1, k] = max(p, nextfloat(0.0f0))
	end
	output
end

"""
The characters of the text of the tokens of `output`, each the token of its column, as transformers decodes them
(`skip_special_tokens`): the special tokens dropped, the bytes of the others joined and read as UTF-8 (a byte that is
not, U+FFFD); each character's confidence the probability of its token, its `first` and `last` the columns of the
tokens of its bytes.
"""
function decode(model::PaddleOCRVLRecogniser, output::AbstractMatrix{Float32})
	bytes = UInt8[]
	owner = Int[]
	for (i, column) in enumerate(eachcol(output))
		t = argmax(column) - 1
		append!(bytes, model.token_bytes[t + 1])
		append!(owner, fill(i, length(model.token_bytes[t + 1])))
	end
	text = String(copy(bytes))
	characters = Character[]
	for i in eachindex(text)
		c = text[i]
		first_column, last_column = owner[i], owner[nextind(text, i) - 1]
		push!(characters, Character(isvalid(c) ? string(c) : "�", first_column, last_column, maximum(view(output, :, first_column))))
	end
	characters
end

labels(model::PaddleOCRVLRecogniser) = [token_text(t) for t in model.token_bytes]
model_vgsl(model::PaddleOCRVLRecogniser) = nothing
model_architecture(model::PaddleOCRVLRecogniser) = "PaddleOCR-VL"
weight_tensors(model::PaddleOCRVLRecogniser) = [(name = t.name, shape = copy(t.shape), dtype = t.dtype, count = t.count) for t in model.network.tensors]
metadata_entries(model::PaddleOCRVLRecogniser) = Pair{String, Any}["normalization" => "as written", "task" => model.task,
	"max_new_tokens" => model.max_tokens, "decoding" => "greedy"]

"""
The specification of the PaddleOCR-VL model in `folder`, as [`model_specification`](@ref) gives it: the architecture
`"PaddleOCR-VL"`, its input of any height (0), scaled keeping its aspect, and as its `alphabet` the text of each of its
tokens.
"""
function paddleocrvl_specification(folder::AbstractString)
	tokenizer = paddleocrvl_tokenizer(joinpath(folder, "tokenizer.json"))
	(task = "recognition", architecture = "PaddleOCR-VL", vgsl = "", height = 0, channels = 3, layers = vgsl_layer.(SubString{String}[]),
		alphabet = token_text.(paddleocrvl_token_bytes(tokenizer)), normalisation = nothing, classes = Dict{String, Vector{String}}(),
		class_mapping = Dict{String, Dict{String, Int}}(), topline = nothing, bounding_regions = String[], widths = Int[])
end

"""
The parts of the network of `model`, in order, each with what it is, its weights and its output (height, of any
height 0, channels and how many times narrower than the input it is), for `write_model_summary` and the checks: the
patches embedded, the layers of the vision encoder and its normalisation, the projector (`mlp_AR`), which joins each 2
by 2 block of patches, the embeddings of the decoder, its layers, its normalisation and its output layer (`lm_head`).
"""
function paddleocrvl_layers(model::PaddleOCRVLRecogniser)
	n = model.network
	count(prefix) = sum(t -> t.count, (t for t in n.tensors if startswith(t.name, prefix)); init = 0)
	width = length(n.patch_bias)
	hidden = size(n.embedding, 1)
	output(c, d) = Dict("height" => 0, "channels" => c, "width_divisor" => d)
	e = "visual.vision_model."
	layers = Dict{String, Any}[]
	push!(layers, Dict{String, Any}("kind" => "convolution", "name" => "$(e)embeddings", "kernel" => [n.patch, n.patch], "filters" => width,
		"stride" => [n.patch, n.patch], "weights" => count("$(e)embeddings."), "output" => output(width, n.patch)))
	for (i, l) in enumerate(n.vision_layers)
		push!(layers, Dict{String, Any}("kind" => "transformer", "name" => "$(e)encoder.layers.$(i - 1)", "heads" => n.vision_heads,
			"units" => width, "mlp" => length(l.fc1_bias), "weights" => count("$(e)encoder.layers.$(i - 1)."), "output" => output(width, n.patch)))
	end
	push!(layers, Dict{String, Any}("kind" => "layernorm", "name" => "$(e)post_layernorm", "weights" => count("$(e)post_layernorm."),
		"output" => output(width, n.patch)))
	push!(layers, Dict{String, Any}("kind" => "linear", "name" => "mlp_AR", "outputs" => hidden, "weights" => count("mlp_AR."),
		"output" => output(hidden, n.patch * n.merge)))
	push!(layers, Dict{String, Any}("kind" => "embedding", "name" => "model.embed_tokens", "tokens" => size(n.embedding, 2),
		"weights" => count("model.embed_tokens."), "output" => Dict("height" => 1, "channels" => hidden, "width_divisor" => 1)))
	for (i, l) in enumerate(n.layers)
		push!(layers, Dict{String, Any}("kind" => "decoder", "name" => "model.layers.$(i - 1)", "heads" => n.heads, "kv_heads" => n.kv_heads,
			"units" => hidden, "mlp" => size(l.gate_weight, 2), "weights" => count("model.layers.$(i - 1)."),
			"output" => Dict("height" => 1, "channels" => hidden, "width_divisor" => 1)))
	end
	push!(layers, Dict{String, Any}("kind" => "layernorm", "name" => "model.norm", "weights" => count("model.norm."),
		"output" => Dict("height" => 1, "channels" => hidden, "width_divisor" => 1)))
	push!(layers, Dict{String, Any}("kind" => "linear", "name" => "lm_head", "outputs" => size(n.output_weight, 2), "weights" => count("lm_head."),
		"output" => Dict("height" => 1, "channels" => size(n.output_weight, 2), "width_divisor" => 1)))
	layers
end

function model_summary(model::PaddleOCRVLRecogniser, name::AbstractString)
	layers = paddleocrvl_layers(model)
	Dict("name" => name, "model_type" => "recognition", "vgsl" => nothing, "architecture" => model_architecture(model),
		"input" => Dict("height" => 0, "channels" => 3, "multiple" => model.network.patch * model.network.merge),
		"layers" => layers, "weights" => sum(l -> l["weights"], layers),
		"labels" => [label_summary(i - 1, text) for (i, text) in enumerate(labels(model))], "metadata" => metadata_summary(model),
		"tensors" => tensors_summary(model))
end

"""
	write_model_summary(path, model::PaddleOCRVLRecogniser; name = "", code = "", checks = nothing, source = nothing) -> path

Write to `path` a JSON description of the PaddleOCR-VL model `model`, as for TrOCR: `architecture`, PaddleOCR-VL, in
place of a VGSL specification, the parts of its network in `layers`, its input of any size, scaled to a multiple of
28 pixels each way, its tokens in `labels`, and the tensors of its file it reads.
"""
function write_model_summary(path::AbstractString, model::PaddleOCRVLRecogniser; name::AbstractString = "", code::AbstractString = "", checks = nothing,
		source::Union{Nothing, AbstractString} = nothing)
	summary = model_summary(model, name)
	summary["record"] = model_record(model; name, code, source, weights = summary["weights"])
	checks === nothing || (summary["checks"] = checks_summary(checks))
	write(path, JSON.json(summary))
	path
end

"""
The shape of each tensor of `network` that PaddleOCR-VL's architecture implies, by its name, as PyTorch's, given the
widths, heads, layers and tokens of its encoder, projector and decoder: the queries, keys and values of the encoder as
wide as it, its MLP as wide as its first layer's, the projector's first layer as wide as the 2 by 2 block of patches it
reads, the keys and values of the decoder as wide as its key-value heads, and no biases in the decoder.
"""
function paddleocrvl_expected(network::PaddleOCRVLNetwork)
	n = network
	width, hidden, p = length(n.patch_bias), size(n.embedding, 1), n.patch
	inner = isempty(n.vision_layers) ? 0 : length(first(n.vision_layers).fc1_bias)
	feed = isempty(n.layers) ? 0 : size(first(n.layers).gate_weight, 2)
	joined = width * n.merge^2
	tokens = size(n.embedding, 2)
	queries, keys = n.heads * n.head_size, n.kv_heads * n.head_size
	e = "visual.vision_model."
	shapes = Dict{String, Vector{Int}}("$(e)embeddings.patch_embedding.weight" => [width, 3, p, p], "$(e)embeddings.patch_embedding.bias" => [width],
		"$(e)embeddings.position_embedding.weight" => [size(n.position, 2) * size(n.position, 3), width],
		"$(e)post_layernorm.weight" => [width], "$(e)post_layernorm.bias" => [width],
		"mlp_AR.pre_norm.weight" => [width], "mlp_AR.pre_norm.bias" => [width], "mlp_AR.linear_1.weight" => [joined, joined],
		"mlp_AR.linear_1.bias" => [joined], "mlp_AR.linear_2.weight" => [hidden, joined], "mlp_AR.linear_2.bias" => [hidden],
		"model.embed_tokens.weight" => [tokens, hidden], "model.norm.weight" => [hidden], "lm_head.weight" => [tokens, hidden])
	for i in 0:length(n.vision_layers) - 1
		l = "$(e)encoder.layers.$(i)"
		for projection in ("q_proj", "k_proj", "v_proj", "out_proj")
			shapes["$(l).self_attn.$(projection).weight"] = [width, width]
			shapes["$(l).self_attn.$(projection).bias"] = [width]
		end
		for norm in ("layer_norm1", "layer_norm2")
			shapes["$(l).$(norm).weight"] = [width]
			shapes["$(l).$(norm).bias"] = [width]
		end
		merge!(shapes, Dict("$(l).mlp.fc1.weight" => [inner, width], "$(l).mlp.fc1.bias" => [inner], "$(l).mlp.fc2.weight" => [width, inner],
			"$(l).mlp.fc2.bias" => [width]))
	end
	for i in 0:length(n.layers) - 1
		l = "model.layers.$(i)"
		merge!(shapes, Dict("$(l).input_layernorm.weight" => [hidden], "$(l).post_attention_layernorm.weight" => [hidden],
			"$(l).self_attn.q_proj.weight" => [queries, hidden], "$(l).self_attn.k_proj.weight" => [keys, hidden],
			"$(l).self_attn.v_proj.weight" => [keys, hidden], "$(l).self_attn.o_proj.weight" => [hidden, queries],
			"$(l).mlp.gate_proj.weight" => [feed, hidden], "$(l).mlp.up_proj.weight" => [feed, hidden], "$(l).mlp.down_proj.weight" => [hidden, feed]))
	end
	shapes
end

"""
	check_model(model::PaddleOCRVLRecogniser; text = nothing, source = nothing) -> NamedTuple

The checks of the PaddleOCR-VL model `model`, as [`check_model`](@ref) makes them of TrOCR: the tensors it reads, as its
file holds them, against the shapes PaddleOCR-VL's architecture implies (`paddleocrvl_expected`), tensor by tensor; its
tokens against the outputs of its network, one for each; with `text`, the characters of `text` it cannot write, none,
as its tokenizer falls back on bytes; and the entries of its metadata. `source` is the folder it was loaded from.
"""
function check_model(model::PaddleOCRVLRecogniser; text::Union{AbstractString, Nothing} = nothing, source::Union{AbstractString, Nothing} = nothing)
	n = model.network
	outputs = size(n.output_weight, 2)
	found = Dict(t.name => t.shape for t in n.tensors)
	expected = paddleocrvl_expected(n)
	rows = Any[]
	for name in sort!(collect(union(keys(found), keys(expected))))
		e, f = get(expected, name, nothing), get(found, name, nothing)
		push!(rows, (index = length(rows) + 1, expected = e === nothing ? "" : join(e, "×"), found = f === nothing ? "" : join(f, "×"),
			layer = name, expected_weights = e === nothing ? Vector{Int}[] : [e], found_weights = f === nothing ? Vector{Int}[] : [f],
			matches = e !== nothing && e == f))
	end
	written = Set(b for t in model.token_bytes if length(t) == 1 for b in t)
	whole = Set(c for t in model.token_bytes if !isempty(t) && isvalid(String(copy(t))) for c in String(copy(t)))
	coverage = nothing
	if text !== nothing
		wanted = count_characters(text, nothing)
		lacking = filter(((character, _),) -> !(character in whole) && !all(in(written), codeunits(string(character))), wanted)
		coverage = (form = nothing, characters = length(wanted), lacking = lacking,
			share = isempty(wanted) ? 0.0 : sum(last, lacking; init = 0) / sum(last, wanted))
	end
	unlabelled = [unit for unit in 0:length(model.token_bytes) - 1 if isempty(model.token_bytes[unit + 1]) && !model.tokenizer.special[unit + 1]]
	(architecture = rows, architecture_matches = all(row -> row.matches, rows), outputs = outputs, normalisation = nothing,
		coverage = coverage, metadata = metadata_entries(model), source = source === nothing ? nothing : String(source),
		same_file = false, expected_layers = paddleocrvl_layers(model), expected_input = (height = 0, channels = 3),
		first_output = "the start of a text", network = "the network of PaddleOCR-VL", unit = "tensor", task = "recognition", labels = outputs,
		alphabet_matches = length(model.token_bytes) <= outputs && isempty(unlabelled), blank_free = true, unlabelled = unlabelled,
		beyond = Int[])
end
