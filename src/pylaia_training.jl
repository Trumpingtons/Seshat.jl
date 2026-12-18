# Ported in part from PyLaia 1.1.2 (laia/models/htr/laia_crnn.py, laia/losses/ctc_loss.py, laia/common/arguments.py,
# laia/common/loader.py), Copyright 2017 Joan Puigcerver, MIT License: see NOTICE.md.
# Ported in part from PyTorch 2.14, Copyright Facebook, Inc. and the PyTorch contributors, BSD 3-Clause License: see NOTICE.md.
# Fine-tuning a PyLaia model: its network in training (`network_layers`, the convolution blocks with their batch
# normalisations kept apart, and the dropouts of PyLaia's training), the forward and backward passes of its
# convolution blocks and of its sequencer, written by hand, and PyLaia's defaults of training. A convolution block runs
# folded, its batch normalisation in the weights of its convolution, as in recognition; its backward pass gives the
# gradient of the folded convolution, carried back by the chain rule to the weights of the convolution and of the batch
# normalisation, as Seshat's training of PP-OCRv6 does. The batch normalisations keep the running means and variances of
# the model's training (PyLaia's training updates them from each batch); their weights and biases are trained.

network_layers(model::PyLaiaRecogniser) = model.network

function with_layers(model::PyLaiaRecogniser, layers, labels)
	settings = copy(model.settings)
	settings["num_output_labels"] = length(labels)
	PyLaiaRecogniser(collect(Any, layers), collect(String, labels), model.height, settings, model.name, model.kept)
end

"""A line of a page as a PyLaia model is trained on it: as it reads it, the box of its outline ([`line_cut`](@ref))."""
training_cut(model::PyLaiaRecogniser, image::Array{UInt8, 3}, line::TextLine) = line_cut(model, image, line)

# PyLaia's defaults of training (pylaia-htr-train-ctc): RMSprop at a learning rate of 0.0005 (PyTorch's, alpha 0.99,
# epsilon 1e-8, no momentum), batches of 8 lines, the CTC loss of a batch the mean of its lines', training stopped when
# the character error rate of the validation lines has not improved for 20 epochs, and no clipping of the gradient
default_batch_size(model::PyLaiaRecogniser) = 8
default_optimiser(model::PyLaiaRecogniser) = Optimisers.RMSProp(5e-4, 0.99, 1e-8)
default_lag(model::PyLaiaRecogniser) = 20
loss_reduction(model::PyLaiaRecogniser) = :line_mean
gradient_limit(model::PyLaiaRecogniser) = nothing

# A convolution block runs folded, the folding computed once for the lines of a batch
prepare_layer(layer::PyLaiaConvolution) = folded(layer)

layer_forward(layer::PyLaiaConvolution, x::Array{Float32, 4}, len::Int, seed, k::Int) =
	layer_forward(layer, x, len, seed, k, folded(layer))

function layer_forward(layer::PyLaiaConvolution, x::Array{Float32, 4}, len::Int, seed, k::Int, conv::Convolution)
	y, len, (_, _, dims) = layer_forward(conv, x, len, seed, k)
	y, len, (x, y, dims, conv)
end

training_layer(layer::PyLaiaConvolution, x::Array{Float32, 4}, len::Int, seed, k::Int) =
	training_layer(folded(layer), x, len, seed, k)

# The gradient of the folded convolution: of its weight in `grad.weight`, and of its bias in `grad.norm.bias` (with a
# batch normalisation) for `finish_gradient!` to carry back to the weights once for the batch, or in `grad.bias`
function layer_backward!(grad::PyLaiaConvolution, layer::PyLaiaConvolution, saved, dy::Array{Float32, 4}, first_layer::Bool)
	x, y, dims, conv = saved
	dz = activation_gradient!(layer.activation, y, dy)
	db = vec(sum(dz; dims = (1, 2, 4)))
	layer.norm === nothing ? (grad.bias .+= db) : (grad.norm.bias .+= db)
	same_size(conv) && return blocked_convolution_backward!(grad.weight, conv.weight, conv.pad, x, dz, first_layer)
	grad.weight .+= NNlib.∇conv_filter(x, dz, dims)
	first_layer ? nothing : NNlib.∇conv_data(dz, conv.weight, dims)
end

# a dropout after a convolution block can write over its output, of which its backward pass reads only the sign
sign_kept(layer::PyLaiaConvolution) = layer.activation !== :tanh

function finish_gradient!(g::PyLaiaConvolution, layer::PyLaiaConvolution)
	layer.norm === nothing || unfold!(g.weight, g.norm, layer.weight, layer.norm)
	g
end

layer_forward(layer::ColumnFeatures, x::Array{Float32, 4}, len::Int, seed, k::Int) = layer(x), len, x

# The gradient of the columns' features carried back to the rows they come from: as they are without pooling; spread
# evenly over the rows of each average; to the first row of the greatest value of each maximum, as PyTorch's adaptive
# max pooling keeps it
function layer_backward!(grad::ColumnFeatures, layer::ColumnFeatures, x, dy::Array{Float32, 4}, first_layer::Bool)
	width, height, channels, batch = size(x)
	g = reshape(dy, width, layer.rows, channels, batch)
	layer.pooling === :none && return copy(g)
	dx = zeros(Float32, size(x))
	for r in 1:layer.rows
		rows = pooled_rows(r, height, layer.rows)
		if layer.pooling === :avg
			dx[:, rows, :, :] .+= view(g, :, r:r, :, :) ./ Float32(length(rows))
		else
			@inbounds for b in 1:batch, c in 1:channels, i in 1:width
				best = first(rows)
				for j in rows
					x[i, j, c, b] > x[i, best, c, b] && (best = j)
				end
				dx[i, best, c, b] += g[i, r, c, b]
			end
		end
	end
	dx
end

"""
The rows and biases of `k` labels added to `output`, the output layer of a PyLaia model: each row the mean of the rows of
the model's characters (its labels but the blank) plus a row drawn as Kraken draws one, and each bias the mean of their
biases. A PyLaia model's output layer gives each label it does not see a logit far below 0 (Himanis's are about −42 on
average), so that a label drawn as Kraken draws it, whose logit starts near 0, would be read at every column; from the
mean row it starts as unlikely as the model's other characters, and training raises it where its character is.
"""
function new_labels(model::PyLaiaRecogniser, output::Linear, rng, k::Int)
	characters = findall(!isempty, labels(model))
	isempty(characters) && return invoke(new_labels, Tuple{AbstractRecogniser, Linear, Any, Int}, model, output, rng, k)
	mean_row = sum(output.weight[characters, :]; dims = 1) ./ length(characters)
	mean_bias = sum(output.bias[characters]) / length(characters)
	mean_row .+ new_label_rows(model, rng, k, size(output.weight, 2)), fill(Float32(mean_bias), k)
end

# The name of PyLaia's output layer, as its file names it ([`output_layer_name`](@ref))
output_layer_name(::PyLaiaRecogniser) = "linear"
