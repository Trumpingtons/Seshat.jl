# PP-OCRv5's mobile recognition models as ONNX files exported from PyTorch, their modules named as PaddleOCR names
# them (`backbone.blocks2.0.dw_conv.reparam_conv`, `encoder.encoder.svtr_block.0.mixer.qkv`, `head.fc`), as
# korean-handwriting-rec holds korean_PP-OCRv5_mobile_rec fine-tuned for Korean handwriting. Each layer of the backbone
# is already one convolution with a bias (`reparam_conv`), PaddleOCR's reparametrisation for inference, followed by the
# affine of the sum (`lab`), hardswish and the affine after it (`act.lab`); the network is the same as that of the
# safetensors files (ppocrv5.jl), and is read into the same `PPOCRV5Recogniser`.

"""Whether `folder` holds a PP-OCRv5 recognition model as an ONNX file: its `inference.onnx` and its `inference.yml`, which lists its characters."""
is_ppocrv5_onnx_folder(folder::AbstractString) =
	isfile(joinpath(folder, "inference.onnx")) && isfile(joinpath(folder, "inference.yml")) && !isfile(joinpath(folder, "model.safetensors"))

"""
	ppocrv5_onnx_model(folder) -> PPOCRV5Recogniser

The PP-OCRv5 mobile recognition model of the ONNX file `inference.onnx` of `folder`, exported from PyTorch with
PaddleOCR's names of its modules, and its characters, the `character_dict` of the `inference.yml` beside it (the blank
before them, the space after them, as PaddleOCR adds them). Its configuration is read from the graph: each layer of its
backbone, PP-LCNetV3, with its kernel, channels and stride and whether it has a squeeze-and-excitation; its neck's
channels and Transformer blocks; its outputs. Its heads of attention, 8, and the epsilons of its layer normalisations,
1e-5 and 1e-6, are PP-OCRv5's, which the file does not hold as numbers Seshat reads.
"""
function ppocrv5_onnx_model(folder::AbstractString)
	path = joinpath(folder, "inference.onnx")
	graph = read_onnx(path)
	nodes = Dict(n.name => n for n in graph.nodes)
	weights = graph.file_tensors
	read = NamedTuple{(:name, :shape, :dtype, :count), Tuple{String, Vector{Int}, String, Int}}[]
	function get_tensor(name)
		haskey(weights, name) || error("$(path) has no tensor $(name).")
		t = weights[name]
		push!(read, (name = name, shape = reverse(collect(size(t))), dtype = "F32", count = length(t)))
		t
	end
	node(name) = haskey(nodes, name) ? nodes[name] : error("$(path) has no node $(name): it is not a PP-OCRv5 mobile recognition model exported with PaddleOCR's names.")
	# a convolution, its weight (width, height, inputs, outputs) and its bias, with the stride and padding of its node
	# (ONNX's (top, left, bottom, right) as Seshat's (left, right, top, bottom))
	function conv(name; activation = :none)
		n = node(name)
		weight, shift = get_tensor(n.inputs[2]), get_tensor(n.inputs[3])
		top, left, bottom, right = get(n.ints, "pads", [0, 0, 0, 0])
		stride = Tuple(get(n.ints, "strides", [1, 1]))
		ConvNorm(weight, (stride[1], stride[2]), (left, right, top, bottom), only(get(n.ints, "group", [1])), bias_norm(copy(vec(shift))), activation)
	end
	scalar(name) = Float32(only(get_tensor(name)))
	function rep(n, depthwise)
		layer = conv("/backbone/$(n)/reparam_conv/Conv"; activation = :hardswish)
		m = replace(replace(n, r"^blocks\d/" => ""), '/' => '.')
		a, b = scalar("backbone.$(m).lab.scale"), scalar("backbone.$(m).lab.bias")
		scale, shift = scalar("backbone.$(m).act.lab.scale"), scalar("backbone.$(m).act.lab.bias")
		inner = depthwise ? Depthwise(layer) : Pointwise(layer)
		inner = depthwise ? Depthwise(a .* inner.weight, a .* inner.bias .+ b, inner.stride, inner.pad, :hardswish) :
			Pointwise(a .* inner.weight, a .* inner.bias .+ b, :hardswish)
		LearnableRep(inner, scale, shift)
	end
	stem = Dense(conv("/backbone/conv1/conv/Conv"))
	specs = NamedTuple{(:name, :kernel, :in, :out, :stride, :se), Tuple{String, Int, Int, Int, NTuple{2, Int}, Bool}}[]
	blocks = LCNetV3Block[]
	for stage in 2:6
		k = -1
		while haskey(nodes, "/backbone/blocks$(stage)/blocks$(stage).$(k + 1)/dw_conv/reparam_conv/Conv")
			k += 1
			n = "blocks$(stage)/blocks$(stage).$(k)"
			dw = node("/backbone/$(n)/dw_conv/reparam_conv/Conv")
			depthwise = rep("$(n)/dw_conv", true)
			se = if haskey(nodes, "/backbone/$(n)/se/conv1/Conv")
				w1, b1 = get_tensor(node("/backbone/$(n)/se/conv1/Conv").inputs[2]), get_tensor(node("/backbone/$(n)/se/conv1/Conv").inputs[3])
				w2, b2 = get_tensor(node("/backbone/$(n)/se/conv2/Conv").inputs[2]), get_tensor(node("/backbone/$(n)/se/conv2/Conv").inputs[3])
				SqueezeExcitation(permutedims(reshape(w1, size(w1, 3), size(w1, 4))), vec(b1),
					permutedims(reshape(w2, size(w2, 3), size(w2, 4))), vec(b2))
			else
				nothing
			end
			pointwise = rep("$(n)/pw_conv", false)
			push!(blocks, LCNetV3Block(depthwise, se, pointwise))
			push!(specs, (name = "$(stage - 2).$(k)", kernel = dw.ints["kernel_shape"][1], in = size(depthwise.conv.weight, 1),
				out = size(pointwise.conv.weight, 1), stride = (dw.ints["strides"][1], dw.ints["strides"][2]), se = se !== nothing))
		end
	end
	isempty(blocks) && error("$(path) has no layers of PP-LCNetV3: it is not a PP-OCRv5 mobile recognition model exported with PaddleOCR's names.")
	# the neck: its convolutions, the fourth 3 by 3 in PaddleOCR, read on one row with padding above and below, and so
	# its middle row alone
	e = "/encoder/encoder"
	conv4 = conv("$(e)/conv4/conv/Conv"; activation = :silu)
	kh = size(conv4.weight, 2)
	conv4 = Dense(ConvNorm(conv4.weight[:, (kh + 1) ÷ 2:(kh + 1) ÷ 2, :, :], conv4.stride, (conv4.pad[1], conv4.pad[2], 0, 0), conv4.groups, conv4.norm, :silu))
	linear(name) = (n = node(name); get_tensor(n.inputs[2]))
	bias(name) = vec(get_tensor(name))
	depth = count(k -> haskey(nodes, "$(e)/svtr_block.$(k)/norm1/LayerNormalization"), 0:15)
	svtr = map(0:depth - 1) do k
		s, t = "$(e)/svtr_block.$(k)", "encoder.encoder.svtr_block.$(k)"
		SVTRBlock(LayerNorm(bias("$(t).norm1.weight"), bias("$(t).norm1.bias"), 1.0f-5),
			linear("$(s)/mixer/qkv/MatMul"), bias("$(t).mixer.qkv.bias"), linear("$(s)/mixer/proj/MatMul"), bias("$(t).mixer.proj.bias"), 8,
			LayerNorm(bias("$(t).norm2.weight"), bias("$(t).norm2.bias"), 1.0f-5),
			linear("$(s)/mlp/fc1/MatMul"), bias("$(t).mlp.fc1.bias"), linear("$(s)/mlp/fc2/MatMul"), bias("$(t).mlp.fc2.bias"))
	end
	neck = SVTREncoder(Dense(conv("$(e)/conv1/conv/Conv"; activation = :silu)), Pointwise(conv("$(e)/conv2/conv/Conv"; activation = :silu)), svtr,
		LayerNorm(bias("encoder.encoder.norm.weight"), bias("encoder.encoder.norm.bias"), 1.0f-6),
		Pointwise(conv("$(e)/conv3/conv/Conv"; activation = :silu)), conv4,
		Pointwise(conv("$(e)/conv1x1/conv/Conv"; activation = :silu)))
	head_weight, head_bias = linear("/head/fc/MatMul"), bias("head.fc.bias")
	labels = paddle_inference_labels(folder)
	outputs, dims = size(head_weight)
	length(labels) == outputs || error("$(path) has $(outputs) outputs, and $(length(labels)) characters with the blank and the space.")
	features = size(last(blocks).pointwise.conv.weight, 1)
	mlp = size(first(svtr).fc1_weight, 1)
	config = PPOCRV5Config(size(stem.weight, 1), specs, Dict{String, Any}(), features, dims, depth, 8, mlp, conv4.kernel[2], outputs)
	PPOCRV5Recogniser(ppocrv5_name(folder), config, LCNetV3Backbone(stem, identity.(blocks)), neck, head_weight, head_bias, labels, 48,
		Dict{String, Any}(), read, PPOCRWorkspace[], ReentrantLock(), bytes2hex(open(SHA.sha256, path)))
end
