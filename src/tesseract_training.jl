# Fine-tuning the models of tessdata_best as Tesseract 5's lstmtraining fine-tunes them (--continue_from a model): its
# training steps (LSTMTrainer::TrainOnLine), the network's forward pass in training, keeping what its backward pass
# needs, the backward pass of each kind of layer, Tesseract's CTC targets (training/common/ctc.cpp) and its update of
# the weights (WeightMatrix::Update: Adam, the momentum, a learning rate for each layer), in Tesseract's arithmetic,
# float where it computes in float and double where it computes in double, so that the steps are Tesseract's.

const TESS_ADAM_CORRECTION = 200000 # kAdamCorrectionIterations
const TESS_ADAM_EPSILON = 1f-8 # kAdamEpsilon
const TESS_ERROR_CLIP = 1f0 # kErrClip

"""
The training state of a matrix of weights (WeightMatrix): the deltas of the last backward pass (`dw`), the updates
with their momentum, Adam's sums of squares, all of the shape of the weights (inputs + 1, outputs), and the weights
transposed (outputs, inputs + 1), through which the errors go back (VectorDotMatrix).
"""
struct TessWeightState
	dw::Matrix{Float32}
	updates::Matrix{Float32}
	squares::Matrix{Float32}
	transposed::Matrix{Float32}
end

TessWeightState(w::TessWeights) = TessWeightState(zeros(Float32, size(w.weights)),
	w.updates === nothing ? zeros(Float32, size(w.weights)) : copy(w.updates),
	w.squares === nothing ? zeros(Float32, size(w.weights)) : copy(w.squares), permutedims(w.weights))

"""
A model of Tesseract in training (LSTMTrainer): its `model`, whose weights the steps change; the training state of
each of its matrices of weights; the learning rate, momentum and Adam's beta of the training, the model's; and the
counters of the samples read, of the training steps, of those with errors and of the last perfect one.
"""
mutable struct TessTrainer
	model::TessModel
	states::IdDict{Matrix{Float32}, TessWeightState}
	learning_rate::Float32
	momentum::Float32
	adam_beta::Float32
	sample_iteration::Int
	training_iteration::Int
	learning_iteration::Int
	last_perfect::Int
	ids::Dict{String, Int}
end

function tess_weight_states!(states::IdDict, layer::TessLayer)
	if layer isa TessPlumbing
		foreach(l -> tess_weight_states!(states, l), layer.layers)
	elseif layer isa TessReversed
		tess_weight_states!(states, layer.layer)
	elseif layer isa TessFullyConnected
		states[layer.weights.weights] = TessWeightState(layer.weights)
	elseif layer isa TessLSTM
		layer.softmax === nothing || error("Seshat does not train an LSTM with a softmax of its own ($(tess_kind(layer))), which the models of tessdata_best do not have.")
		foreach(g -> states[g.weights] = TessWeightState(g), layer.gates)
	end
	states
end

"""
	TessTrainer(model::TessModel)

A trainer of a copy of `model`, as lstmtraining starts from a model given with --continue_from: the iterations at 0
(InitIterations), every layer's training enabled with no updates yet (TS_ENABLED), the model's learning rate,
momentum and Adam's beta.
"""
function TessTrainer(model::TessModel)
	model = deepcopy(model)
	states = tess_weight_states!(IdDict{Matrix{Float32}, TessWeightState}(), model.network)
	TessTrainer(model, states, model.learning_rate, model.momentum, model.adam_beta, 0, 0, 0, 0, tess_ids(model.characters))
end

"""Tesseract's random numbers as LSTMRecognizer::SetRandomSeed seeds them for a sample: by its number, one drawn."""
function tess_random(iteration::Integer)
	random = TessRandom(reinterpret(UInt64, Int64(iteration) * Int64(0x10000001)))
	tess_int(random)
	random
end

# ---------------------------------------------------------------------------------------------------------------------
# The forward pass in training: the outputs of tess_forward, and on `tape` what each layer's backward pass needs
# ---------------------------------------------------------------------------------------------------------------------

function tess_train_forward(layer::TessLayer, input::Array{Float32, 3}, random::TessRandom, tape::IdDict{Any, Any},
		exact::Bool = true)
	if layer isa TessPlumbing
		if tess_kind(layer) == "Series"
			x = input
			for sub in layer.layers
				x = tess_train_forward(sub, x, random, tape, exact)
			end
			return x
		end
		return cat([tess_train_forward(sub, input, random, tape, exact) for sub in layer.layers]...; dims = 1)
	elseif layer isa TessReversed
		kind = tess_kind(layer)
		kind == "RTLReversed" && return reverse(tess_train_forward(layer.layer, reverse(input; dims = 2), random, tape, exact); dims = 2)
		kind == "TTBReversed" && return reverse(tess_train_forward(layer.layer, reverse(input; dims = 3), random, tape, exact); dims = 3)
		return permutedims(tess_train_forward(layer.layer, permutedims(input, (1, 3, 2)), random, tape, exact), (1, 3, 2))
	elseif layer isa TessFullyConnected
		exact || return tess_fast_forward_fc(layer, input, tape)
		output = tess_forward(layer, input, random)
		ni, no = size(input, 1), size(output, 1)
		steps = size(input, 2) * size(input, 3)
		# the inputs of each step, transposed (source_t_), and the outputs, for the derivative of the activation
		tape[layer] = (source = permutedims(reshape(input, ni, steps)), acts = reshape(output, no, steps))
		return output
	elseif layer isa TessLSTM
		return exact ? tess_train_forward_lstm(layer, input, tape) : tess_fast_forward_lstm(layer, input, tape)
	elseif layer isa TessReconfig && tess_kind(layer) == "Maxpool"
		return tess_train_forward_maxpool(layer, input, tape)
	elseif layer isa TessReconfig || layer isa TessConvolve
		tape[layer] = size(input)
		return tess_forward(layer, input, random)
	end
	tess_forward(layer, input, random)
end

# Maxpool, keeping for each output the step of the input it took (Maxpool::Forward's maxes_)
function tess_train_forward_maxpool(layer::TessReconfig, input::Array{Float32, 3}, tape::IdDict{Any, Any})
	ni, width, height = size(input)
	xs, ys = Int(layer.x_scale), Int(layer.y_scale)
	ow, oh = width ÷ xs, height ÷ ys
	output = Array{Float32}(undef, ni, ow, oh)
	maxes = Array{Int}(undef, ni, ow, oh)
	for y in 1:oh, x in 1:ow
		sx, sy = (x - 1) * xs + 1, (y - 1) * ys + 1
		for i in 1:ni
			output[i, x, y] = input[i, sx, sy]
			maxes[i, x, y] = (sy - 1) * width + sx
		end
		for dx in 0:xs - 1, dy in 0:ys - 1
			(sx + dx <= width && sy + dy <= height) || continue
			for i in 1:ni
				if output[i, x, y] < input[i, sx + dx, sy + dy]
					output[i, x, y] = input[i, sx + dx, sy + dy]
					maxes[i, x, y] = (sy + dy - 1) * width + sx + dx
				end
			end
		end
	end
	tape[layer] = (size = size(input), maxes = maxes)
	output
end

# The LSTM's forward pass (as tess_forward), keeping the input of each step (source_), the values of its gates
# (node_values_) and its state (state_), step by step in Tesseract's order: along the width, then the height
function tess_train_forward_lstm(layer::TessLSTM, input::Array{Float32, 3}, tape::IdDict{Any, Any})
	ni, width, height = size(input)
	ci, gi, gf, go = (g.weights for g in layer.gates)
	ns = size(ci, 2)
	na = Int(layer.na)
	no = Int(layer.header.no)
	summary = tess_kind(layer) == "SummLSTM"
	steps = width * height
	output = summary ? Array{Float32}(undef, no, 1, height) : Array{Float32}(undef, no, width, height)
	sources = Matrix{Float32}(undef, na, steps)
	nodes = [Matrix{Float32}(undef, ns, steps) for _ in 1:4]
	states = Matrix{Float32}(undef, ns, steps)
	state, out = zeros(Float32, ns), zeros(Float32, ns)
	lines = [zeros(Float32, ns) for _ in 1:4]
	for y in 1:height
		for x in 1:width
			t = (y - 1) * width + x
			source = view(sources, :, t)
			@views source[1:ni] .= input[:, x, y]
			@views source[ni + 1:end] .= out
			tess_matrix_vector!(lines[1], ci, source)
			lines[1] .= tess_tanh.(lines[1])
			tess_matrix_vector!(lines[2], gi, source)
			lines[2] .= tess_logistic.(lines[2])
			tess_matrix_vector!(lines[3], gf, source)
			lines[3] .= tess_logistic.(lines[3])
			tess_matrix_vector!(lines[4], go, source)
			lines[4] .= tess_logistic.(lines[4])
			@inbounds for i in 1:ns
				state[i] *= lines[3][i]
			end
			@inbounds for i in 1:ns
				state[i] += lines[1][i] * lines[2][i]
			end
			state .= clamp.(state, -100f0, 100f0)
			for g in 1:4
				@views nodes[g][:, t] .= lines[g]
			end
			@inbounds for i in 1:ns
				out[i] = tess_tanh(state[i]) * lines[4][i]
			end
			@views states[:, t] .= state
			if summary
				x == width && (@views output[:, 1, y] .= out)
			else
				@views output[:, x, y] .= out
			end
		end
		state .= 0f0
		out .= 0f0
	end
	tape[layer] = (size = size(input), sources = sources, nodes = nodes, states = states)
	output
end

# ---------------------------------------------------------------------------------------------------------------------
# The backward pass: each layer's Backward, from the deltas of its output (features, width, height) to those of its
# input, or `nothing` where Tesseract's returns false (no layer before it needs them), the deltas of its weights kept
# ---------------------------------------------------------------------------------------------------------------------

tess_backprops(layer::TessLayer) = layer.header.backprop == 1

"""
The sums over the steps of the products of `errors` (steps, outputs) and `source` (steps, inputs), into `dw`
(inputs + 1, outputs), the sums of the errors last: WeightMatrix::SumOuterTransposed.
"""
function tess_sum_outer!(dw::Matrix{Float32}, errors::Matrix{Float32}, source::Matrix{Float32})
	steps = size(errors, 1)
	ni = size(source, 2)
	@inbounds for o in axes(errors, 2)
		for j in 1:ni
			dw[j, o] = tess_dot(errors, o, view(source, :, j), steps)
		end
		total = 0f0
		for k in 1:steps
			total += errors[k, o]
		end
		dw[ni + 1, o] = total
	end
	dw
end

"""The errors `u` of the outputs carried back to the inputs, through the transposed weights: VectorDotMatrix."""
function tess_vector_dot_matrix!(v::AbstractVector{Float32}, state::TessWeightState, u::AbstractVector{Float32})
	no = size(state.transposed, 1)
	@inbounds for i in eachindex(v)
		v[i] = tess_dot(state.transposed, i, u, no)
	end
	v
end

function tess_train_backward(trainer::TessTrainer, layer::TessLayer, deltas::Array{Float32, 3}, tape::IdDict{Any, Any},
		exact::Bool = true)
	if layer isa TessInput
		return nothing
	elseif layer isa TessPlumbing
		if tess_kind(layer) == "Series"
			d = deltas
			for sub in Iterators.reverse(layer.layers)
				d = tess_train_backward(trainer, sub, d, tape, exact)
				d === nothing && return nothing
			end
			return tess_backprops(layer) ? d : nothing
		end
		return tess_train_backward_parallel(trainer, layer, deltas, tape, exact)
	elseif layer isa TessReversed
		kind = tess_kind(layer)
		if kind == "RTLReversed"
			d = tess_train_backward(trainer, layer.layer, reverse(deltas; dims = 2), tape, exact)
			return d === nothing ? nothing : reverse(d; dims = 2)
		elseif kind == "TTBReversed"
			d = tess_train_backward(trainer, layer.layer, reverse(deltas; dims = 3), tape, exact)
			return d === nothing ? nothing : reverse(d; dims = 3)
		end
		d = tess_train_backward(trainer, layer.layer, permutedims(deltas, (1, 3, 2)), tape, exact)
		return d === nothing ? nothing : permutedims(d, (1, 3, 2))
	elseif layer isa TessFullyConnected
		return (exact ? tess_train_backward_fc : tess_fast_backward_fc)(trainer, layer, deltas, tape)
	elseif layer isa TessLSTM
		return (exact ? tess_train_backward_lstm : tess_fast_backward_lstm)(trainer, layer, deltas, tape)
	elseif layer isa TessReconfig && tess_kind(layer) == "Maxpool"
		recorded = tape[layer]
		back = zeros(Float32, recorded.size)
		ni = recorded.size[1]
		flat = reshape(back, ni, :)
		for y in axes(deltas, 3), x in axes(deltas, 2), i in 1:ni
			flat[i, recorded.maxes[i, x, y]] = deltas[i, x, y]
		end
		return back
	elseif layer isa TessReconfig
		ni, width, height = tape[layer]
		xs, ys = Int(layer.x_scale), Int(layer.y_scale)
		back = zeros(Float32, ni, width, height)
		for oy in axes(deltas, 3), ox in axes(deltas, 2), dx in 0:xs - 1, dy in 0:ys - 1
			sx, sy = (ox - 1) * xs + 1 + dx, (oy - 1) * ys + 1 + dy
			(sx <= width && sy <= height) || continue
			block = (dx * ys + dy) * ni
			@views back[:, sx, sy] .= deltas[block + 1:block + ni, ox, oy]
		end
		return tess_backprops(layer) ? back : nothing
	elseif layer isa TessConvolve
		ni, width, height = tape[layer]
		hx, hy = Int(layer.half_x), Int(layer.half_y)
		ys = 2hy + 1
		sums = zeros(Float32, ni, width, height)
		for y in 1:height, x in 1:width
			offset = 0
			for dx in -hx:hx
				if 1 <= x + dx <= width
					for dy in -hy:hy
						1 <= y + dy <= height || continue
						block = offset + (dy + hy) * ni
						for i in 1:ni
							sums[i, x + dx, y + dy] += deltas[block + i, x, y]
						end
					end
				end
				offset += ys * ni
			end
		end
		return sums
	end
	error("Seshat does not train Tesseract's layers of kind $(tess_kind(layer)).")
end

# Parallel (not two-dimensional): each layer given its own features of the deltas, the deltas of their inputs added
# and divided by their number
function tess_train_backward_parallel(trainer::TessTrainer, layer::TessPlumbing, deltas::Array{Float32, 3}, tape::IdDict{Any, Any},
		exact::Bool = true)
	tess_kind(layer) == "Par2dLSTM" && error("Seshat does not train two-dimensional LSTMs.")
	sum = nothing
	offset = 0
	for (i, sub) in enumerate(layer.layers)
		n = Int(sub.header.no)
		d = tess_train_backward(trainer, sub, deltas[offset + 1:offset + n, :, :], tape, exact)
		offset += n
		d === nothing && continue
		if sum === nothing
			sum = copy(d)
		elseif size(d) == size(sum)
			sum .+= d
		end
	end
	(tess_backprops(layer) && sum !== nothing) || return nothing
	factor = 1f0 / Float32(length(layer.layers))
	sum .*= factor
	sum
end

tess_prime(kind::String, y::Float32) = kind == "Tanh" ? 1f0 - y * y : kind == "Logistic" ? y * (1f0 - y) :
	kind == "LinLogistic" ? (0 < y < 1 ? 1f0 : 0f0) : kind == "LinTanh" ? (-1 < y < 1 ? 1f0 : 0f0) :
	kind == "Relu" ? (0 < y ? 1f0 : 0f0) : error("Tesseract's layer of kind $(kind) has no derivative.")

function tess_train_backward_fc(trainer::TessTrainer, layer::TessFullyConnected, deltas::Array{Float32, 3}, tape::IdDict{Any, Any})
	recorded = tape[layer]
	kind = tess_kind(layer)
	state = trainer.states[layer.weights.weights]
	no, width, height = size(deltas)
	steps = width * height
	ni = size(recorded.source, 2)
	flat = reshape(deltas, no, steps)
	errors = Matrix{Float32}(undef, steps, no)
	backprop = tess_backprops(layer)
	back = backprop ? Array{Float32}(undef, ni, width, height) : nothing
	errors_t = zeros(Float32, no)
	for t in 1:steps
		if kind in ("Softmax", "SoftmaxNoCTC", "Linear")
			@views errors_t .= flat[:, t]
		else
			for i in 1:no
				errors_t[i] = tess_prime(kind, recorded.acts[i, t]) * flat[i, t]
			end
		end
		backprop && tess_vector_dot_matrix!(view(reshape(back, ni, steps), :, t), state, errors_t)
		@views errors[t, :] .= errors_t
	end
	tess_sum_outer!(state.dw, errors, recorded.source)
	back
end

function tess_train_backward_lstm(trainer::TessTrainer, layer::TessLSTM, deltas::Array{Float32, 3}, tape::IdDict{Any, Any})
	recorded = tape[layer]
	ni, width, height = recorded.size
	ci, gi, gf, go = recorded.nodes
	states = recorded.states
	ns = size(ci, 1)
	na = Int(layer.na)
	steps = width * height
	summary = tess_kind(layer) == "SummLSTM"
	gate_states = [trainer.states[g.weights] for g in layer.gates]
	back = Array{Float32}(undef, ni, width, height)
	flat_back = reshape(back, ni, steps)
	output_error = zeros(Float32, ns)
	state_error = zeros(Float32, ns)
	source_error = zeros(Float32, na)
	gate_errors = [zeros(Float32, ns) for _ in 1:4]
	source_temps = [zeros(Float32, na) for _ in 1:4]
	gate_errors_t = [Matrix{Float32}(undef, steps, ns) for _ in 1:4]
	state_clip = 4f0
	for t in steps:-1:1
		x = (t - 1) % width + 1
		y = (t - 1) ÷ width + 1
		at_last_x = x == width
		if at_last_x
			source_error .= 0f0
			state_error .= 0f0
		end
		if summary
			if at_last_x
				@views output_error .= deltas[:, 1, y]
			else
				output_error .= 0f0
			end
		else
			@views output_error .= deltas[:, x, y]
		end
		if !at_last_x
			@inbounds for i in 1:ns
				output_error[i] += source_error[ni + i]
			end
			@inbounds for i in 1:ns
				state_error[i] *= gf[i, t + 1]
			end
		end
		@inbounds for i in 1:ns
			u = tess_tanh(states[i, t])
			state_error[i] += (1f0 - u * u) * go[i, t] * output_error[i]
		end
		state_error .= clamp.(state_error, -state_clip, state_clip)
		# CI
		@inbounds for i in 1:ns
			gate_errors[1][i] = (1f0 - ci[i, t] * ci[i, t]) * gi[i, t] * state_error[i]
		end
		gate_errors[1] .= clamp.(gate_errors[1], -TESS_ERROR_CLIP, TESS_ERROR_CLIP)
		tess_vector_dot_matrix!(source_temps[1], gate_states[1], gate_errors[1])
		# GI
		@inbounds for i in 1:ns
			gate_errors[2][i] = (gi[i, t] * (1f0 - gi[i, t])) * ci[i, t] * state_error[i]
		end
		gate_errors[2] .= clamp.(gate_errors[2], -TESS_ERROR_CLIP, TESS_ERROR_CLIP)
		tess_vector_dot_matrix!(source_temps[2], gate_states[2], gate_errors[2])
		# GF1, against the state of the step before (in Tesseract's order, the last of the row before at a row's start)
		if t > 1
			@inbounds for i in 1:ns
				gate_errors[3][i] = (gf[i, t] * (1f0 - gf[i, t])) * states[i, t - 1] * state_error[i]
			end
			gate_errors[3] .= clamp.(gate_errors[3], -TESS_ERROR_CLIP, TESS_ERROR_CLIP)
			tess_vector_dot_matrix!(source_temps[3], gate_states[3], gate_errors[3])
		else
			gate_errors[3] .= 0f0
			source_temps[3] .= 0f0
		end
		# GO
		@inbounds for i in 1:ns
			gate_errors[4][i] = tess_tanh(states[i, t]) * (go[i, t] * (1f0 - go[i, t])) * output_error[i]
		end
		gate_errors[4] .= clamp.(gate_errors[4], -TESS_ERROR_CLIP, TESS_ERROR_CLIP)
		tess_vector_dot_matrix!(source_temps[4], gate_states[4], gate_errors[4])
		for g in 1:4
			@views gate_errors_t[g][t, :] .= gate_errors[g]
		end
		@inbounds for i in 1:na
			source_error[i] = source_temps[1][i] + source_temps[2][i] + source_temps[3][i] + source_temps[4][i] + 0f0
		end
		@views flat_back[:, t] .= source_error[1:ni]
	end
	sources_t = permutedims(recorded.sources)
	for g in 1:4
		tess_sum_outer!(gate_states[g].dw, gate_errors_t[g], sources_t)
	end
	tess_backprops(layer) ? back : nothing
end

# ---------------------------------------------------------------------------------------------------------------------
# The fast forward and backward passes (exact = false): the forward pass of recognition's (tess_fast_lstm,
# tess_fast_fc), keeping what the backward pass needs, and the backward pass taken as Seshat's other models take it,
# through the matrix library of the session: the rows of a layer a step at a time together, those of each of Julia's
# threads, and the deltas of the weights over every step one product; so that the weights differ from Tesseract's in
# the last digits of single precision
# ---------------------------------------------------------------------------------------------------------------------

function tess_fast_forward_fc(layer::TessFullyConnected, input::Array{Float32, 3}, tape::IdDict{Any, Any})
	ni, width, height = size(input)
	output = tess_fast_fc(layer, input)
	tape[layer] = (source = reshape(input, ni, width * height), acts = output)
	reshape(output, size(output, 1), width, height)
end

function tess_fast_forward_lstm(layer::TessLSTM, input::Array{Float32, 3}, tape::IdDict{Any, Any})
	output, nodes, sources, states, weights = tess_fast_lstm(layer, input; keep = true)
	tape[layer] = (size = size(input), sources = sources, nodes = nodes, states = states, weights = weights)
	output
end

function tess_fast_backward_fc(trainer::TessTrainer, layer::TessFullyConnected, deltas::Array{Float32, 3}, tape::IdDict{Any, Any})
	recorded = tape[layer]
	kind = tess_kind(layer)
	state = trainer.states[layer.weights.weights]
	w = layer.weights.weights
	no, width, height = size(deltas)
	ni = size(recorded.source, 1)
	errors = copy(reshape(deltas, no, width * height))
	if !(kind in ("Softmax", "SoftmaxNoCTC", "Linear"))
		errors .*= tess_prime.(kind, recorded.acts)
	end
	LinearAlgebra.mul!(view(state.dw, 1:ni, :), recorded.source, transpose(errors))
	state.dw[ni + 1, :] .= vec(sum(errors; dims = 2))
	tess_backprops(layer) || return nothing
	reshape(view(w, 1:ni, :) * errors, ni, width, height)
end

function tess_fast_backward_lstm(trainer::TessTrainer, layer::TessLSTM, deltas::Array{Float32, 3}, tape::IdDict{Any, Any})
	recorded = tape[layer]
	ni, width, height = recorded.size
	nodes, states, weights = recorded.nodes, recorded.states, recorded.weights
	ns = size(states, 1)
	na = Int(layer.na)
	summary = tess_kind(layer) == "SummLSTM"
	recurrent = weights[ni + 1:na, :]
	errors = Matrix{Float32}(undef, 4ns, width * height)
	parts = collect(Iterators.partition(1:height, cld(height, Threads.nthreads())))
	Threads.@threads for part in parts
		tess_fast_rows_backward!(errors, nodes, states, deltas, recurrent, part, width, ns, summary)
	end
	# the deltas of the weights of each gate, over every step, one product, and of its biases
	for (g, gate) in enumerate(layer.gates)
		dw = trainer.states[gate.weights].dw
		rows = view(errors, (g - 1) * ns + 1:g * ns, :)
		LinearAlgebra.mul!(view(dw, 1:na, :), recorded.sources, transpose(rows))
		dw[na + 1, :] .= vec(sum(rows; dims = 2))
	end
	tess_backprops(layer) || return nothing
	reshape(view(weights, 1:ni, :) * errors, ni, width, height)
end

"""
The rows `part` of an LSTM's backward pass (exact = false), from the last step to the first, a step at a time
together: the errors of the gates of each step into `errors` (4 × states, steps), clipped as Tesseract clips them, and
the errors carried to the outputs of the step before through the recurrent weights `recurrent` (states, 4 × states),
one product.
"""
function tess_fast_rows_backward!(errors::Matrix{Float32}, nodes::Matrix{Float32}, states::Matrix{Float32},
		deltas::Array{Float32, 3}, recurrent::Matrix{Float32}, part::UnitRange{Int}, width::Int, ns::Int, summary::Bool)
	m = length(part)
	carried, state_error = zeros(Float32, ns, m), zeros(Float32, ns, m)
	block = Matrix{Float32}(undef, 4ns, m)
	clip = TESS_ERROR_CLIP
	for x in width:-1:1
		at_last_x = x == width
		@inbounds for (j, y) in enumerate(part)
			t = (y - 1) * width + x
			for i in 1:ns
				ci, gi, gf, go = nodes[i, t], nodes[ns + i, t], nodes[2ns + i, t], nodes[3ns + i, t]
				oe = summary ? (at_last_x ? deltas[i, 1, y] : 0f0) : deltas[i, x, y]
				se = 0f0
				if !at_last_x
					oe += carried[i, j]
					se = state_error[i, j] * nodes[2ns + i, t + 1]
				end
				u = tess_tanh(states[i, t])
				se = clamp(se + (1f0 - u * u) * go * oe, -4f0, 4f0)
				state_error[i, j] = se
				# GF against the state of the step before (in Tesseract's order, the last of the row before at a row's start)
				e1 = clamp((1f0 - ci * ci) * gi * se, -clip, clip)
				e2 = clamp(gi * (1f0 - gi) * ci * se, -clip, clip)
				e3 = t > 1 ? clamp(gf * (1f0 - gf) * states[i, t - 1] * se, -clip, clip) : 0f0
				e4 = clamp(u * go * (1f0 - go) * oe, -clip, clip)
				block[i, j], block[ns + i, j], block[2ns + i, j], block[3ns + i, j] = e1, e2, e3, e4
				errors[i, t], errors[ns + i, t], errors[2ns + i, t], errors[3ns + i, t] = e1, e2, e3, e4
			end
		end
		x > 1 && LinearAlgebra.mul!(carried, recurrent, block)
	end
	nothing
end

# ---------------------------------------------------------------------------------------------------------------------
# The update of the weights: WeightMatrix::Update, with the learning rate of each layer (Plumbing::Update)
# ---------------------------------------------------------------------------------------------------------------------

tess_pow(x::Float64, n::Integer) = ccall(:pow, Float64, (Float64, Float64), x, Float64(n))

function tess_update_weights!(weights::TessWeights, state::TessWeightState, learning_rate::Float32, momentum::Float32,
		beta::Float32, samples::Int, exact::Bool = true)
	w = weights.weights
	tess_step!(w, state.dw, state.updates, state.squares, weights.mode & TESS_ADAM_MODE != 0, learning_rate, momentum, beta, samples)
	# the transposed weights only the exact backward pass reads
	exact && permutedims!(state.transposed, w, (2, 1))
	nothing
end

"""
WeightMatrix::Update of the array `w` by its deltas `dw` (the direction of descent), with its `updates` and Adam's
sums of `squares`: Adam (`adam`) with Tesseract's corrections of the learning rate in its first steps, or a step with
momentum. `dw` is scaled in place.
"""
function tess_step!(w::AbstractArray{Float32}, dw::AbstractArray{Float32}, updates::AbstractArray{Float32},
		squares::AbstractArray{Float32}, adam::Bool, learning_rate::Float32, momentum::Float32, beta::Float32, samples::Int)
	if adam && momentum > 0 && 0 < samples < TESS_ADAM_CORRECTION
		learning_rate = Float32(Float64(learning_rate) * sqrt(1.0 - tess_pow(Float64(beta), samples)))
		learning_rate = Float32(Float64(learning_rate) / (1.0 - tess_pow(Float64(momentum), samples)))
	end
	if adam && samples > 0 && momentum > 0
		decay = 1f0 - beta
		@inbounds for i in eachindex(squares)
			squares[i] = squares[i] * beta + decay * dw[i] * dw[i]
		end
		factor = learning_rate * (1f0 - momentum)
		dw .*= factor
		updates .*= momentum
		updates .+= dw
		epsilon = learning_rate * TESS_ADAM_EPSILON
		@inbounds for i in eachindex(w)
			w[i] += updates[i] / (sqrt(squares[i]) + epsilon)
		end
	else
		dw .*= learning_rate
		updates .+= dw
		momentum > 0 && (w .+= updates)
		momentum >= 0 && (updates .*= momentum)
	end
	w
end

"""
The step of the matrix of weights `g`, by its deltas of the backward pass: Tesseract's ([`tess_update_weights!`](@ref));
with LoRA (`lora`, [`tess_lora`](@ref)), of the A and B of its adapter, by their deltas from its own, then merged into
its weights, its bias kept; a matrix without an adapter is kept, but the output layer trained in full (`lora.full`).
"""
function tess_step_weights!(trainer::TessTrainer, g::TessWeights, learning_rate::Float32, samples::Int, exact::Bool, lora)
	state = trainer.states[g.weights]
	(lora === nothing || g.weights === lora.full) &&
		return tess_update_weights!(g, state, learning_rate, trainer.momentum, trainer.adam_beta, samples, exact)
	k = get(lora.places, g.weights, 0)
	k == 0 && return nothing
	a = lora.adapters.adapters[k]
	uA, sA, uB, sB = lora.moments[k]
	fill!(a.dA, 0.0f0)
	fill!(a.dB, 0.0f0)
	lora_project!(a, view(state.dw, 1:size(state.dw, 1) - 1, :))
	adam = g.mode & TESS_ADAM_MODE != 0
	tess_step!(a.A, a.dA, uA, sA, adam, learning_rate, trainer.momentum, trainer.adam_beta, samples)
	tess_step!(a.B, a.dB, uB, sB, adam, learning_rate, trainer.momentum, trainer.adam_beta, samples)
	lora_merge!(a)
	copyto!(view(g.weights, 1:size(g.weights, 1) - 1, :), a.weight)
	exact && permutedims!(state.transposed, g.weights, (2, 1))
	nothing
end

"""The gates of an LSTM of Tesseract, in the order of its weights."""
const TESS_GATES = ("CI", "GI", "GF1", "GO", "GFS")

"""
The matrices of weights of the network `layer`, in order, each with its name: a fully connected layer's, its name in
the network (its specification, as `Ct3,3,16` or `Output`), an LSTM's gates, the LSTM's name and the gate's (`Lfx96.GI`);
a name given twice numbered from its second (`Lfx96.GI_2`).
"""
function tess_named_weights(layer::TessLayer)
	out = Tuple{String, TessWeights}[]
	function walk(l)
		if l isa TessPlumbing
			foreach(walk, l.layers)
		elseif l isa TessReversed
			walk(l.layer)
		elseif l isa TessFullyConnected
			push!(out, (l.header.name, l.weights))
		elseif l isa TessLSTM
			foreach(((gate, w),) -> push!(out, ("$(l.header.name).$(gate)", w)), zip(TESS_GATES, l.gates))
		end
	end
	walk(layer)
	seen = Dict{String, Int}()
	map(out) do (name, w)
		seen[name] = get(seen, name, 0) + 1
		(seen[name] == 1 ? name : "$(name)_$(seen[name])", w)
	end
end

"""
Low-rank adapters of the network of `trainer` ([`lora`](@ref)): beside each matrix of weights `targets` chooses of
[`tess_named_weights`](@ref), but the output layer, the last, and those an adapter would be no smaller than, its weights
without its bias, the last row, as a matrix (inputs, outputs). Gives the adapters; the place of each matrix's adapter,
by its weights (`places`); the updates and Adam's sums of squares of each adapter's A and B (`moments`); and the output
layer's weights, trained in full when `relabelled`, else `nothing` (`full`).
"""
function tess_lora(trainer::TessTrainer; rank::Int, alpha::Real, rslora::Bool, targets, relabelled::Bool, rng)
	named = tess_named_weights(trainer.model.network)
	output = last(named)[2]
	worth(w) = (m = size(w.weights, 1) - 1; n = size(w.weights, 2); rank * (m + n) < m * n)
	chosen = [(n, w) for (n, w) in named[1:end - 1] if lora_target(n, targets) && worth(w)]
	isempty(chosen) && throw(ArgumentError("No layer of the model is one of the layers of LoRA, $(repr(targets))."))
	matrices = [w.weights[1:end - 1, :] for (_, w) in chosen]
	adapters = lora([(n, M, 1:size(M, 2), true) for ((n, _), M) in zip(chosen, matrices)], [copy(M) for M in matrices];
		rank, alpha, rslora, targets, rng)
	places = IdDict{Matrix{Float32}, Int}(w.weights => k for (k, (_, w)) in enumerate(chosen))
	moments = [(zero(a.A), zero(a.A), zero(a.B), zero(a.B)) for a in adapters.adapters]
	(adapters = adapters, places = places, moments = moments, full = relabelled ? output.weights : nothing)
end

"""
    load_adapter(model::TesseractRecogniser, folder) -> TesseractRecogniser

The Tesseract model `model`, of one language, with the LoRA adapter in `folder` that [`fine_tune`](@ref) trained on
it with `lora` and [`save_adapter`](@ref) saved, merged into a copy of its weights, the bias of each matrix kept, its
layers named as [`tess_named_weights`](@ref) names them. A layer the model does not have is an error. Of a training that
added characters, whose output layer was trained in full, the model `fine_tune` returned is the one to keep.
"""
function load_adapter(model::TesseractRecogniser, folder::AbstractString)
	length(model.models) == 1 || throw(ArgumentError("load_adapter takes a model of one language, not of $(join(model.languages, '+'))."))
	config, tensors = read_adapter(folder)
	names = Set(lora_layer_names(tensors))
	m = deepcopy(only(model.models))
	named = [(n, w) for (n, w) in tess_named_weights(m.network) if n in names]
	unknown = setdiff(names, first.(named))
	isempty(unknown) || throw(ArgumentError("$(folder)'s adapter adapts layers the model does not have: $(join(sort!(collect(unknown)), ", "))."))
	matrices = [w.weights[1:end - 1, :] for (_, w) in named]
	adapters = lora([(n, M, 1:size(M, 2), true) for ((n, _), M) in zip(named, matrices)], [copy(M) for M in matrices];
		rank = Int(config["r"]), alpha = config["lora_alpha"], rslora = get(config, "use_rslora", false), targets = n -> n in names)
	read_adapter!(adapters, tensors)
	foreach(((_, w), M) -> copyto!(view(w.weights, 1:size(w.weights, 1) - 1, :), M), named, matrices)
	tess_with_model(model, m)
end

function tess_update!(trainer::TessTrainer, layer::TessLayer, learning_rate::Float32, samples::Int, exact::Bool = true,
		lora = nothing)
	if layer isa TessPlumbing || layer isa TessReversed
		subs = layer isa TessPlumbing ? layer.layers : [layer.layer]
		for (i, sub) in enumerate(subs)
			if layer.header.flags & TESS_LAYER_SPECIFIC_LR != 0
				if i <= length(layer.learning_rates)
					learning_rate = layer.learning_rates[i]
				else
					push!(layer.learning_rates, learning_rate)
				end
			end
			tess_update!(trainer, sub, learning_rate, samples, exact, lora)
		end
	elseif layer isa TessFullyConnected
		tess_step_weights!(trainer, layer.weights, learning_rate, samples, exact, lora)
	elseif layer isa TessLSTM
		for g in layer.gates
			tess_step_weights!(trainer, g, learning_rate, samples, exact, lora)
		end
	end
	nothing
end

# ---------------------------------------------------------------------------------------------------------------------
# Tesseract's CTC (training/common/ctc.cpp): the targets of the outputs (classes, steps) for the labels of a text
# ---------------------------------------------------------------------------------------------------------------------

const TESS_MIN_PROB = 1f-12 # kMinProb_
const TESS_MAX_EXP = 80.0 # kMaxExpArg_
const TESS_MIN_TIME_PROB = 1e-8 # kMinTotalTimeProb_
const TESS_MIN_FINAL_PROB = 1e-6 # kMinTotalFinalProb_
const TESS_FLT_MAX = Float64(floatmax(Float32))

# tess_logf, C's logf, is defined in tesseract_beam.jl
tess_expf(x::Float32) = ccall(:expf, Float32, (Float32,), x)

"""CTC::NormalizeProbs: each step's probabilities divided by their sum, none below 1e-12, in place."""
function tess_normalize_probs!(probs::AbstractMatrix{Float32})
	@inbounds for t in axes(probs, 2)
		total = 0.0
		for c in axes(probs, 1)
			total += probs[c, t]
		end
		total < TESS_MIN_FINAL_PROB && (total = TESS_MIN_FINAL_PROB)
		increment = 0.0
		for c in axes(probs, 1)
			prob = probs[c, t] / total
			prob < TESS_MIN_PROB && (increment += TESS_MIN_PROB - prob)
		end
		total += increment
		for c in axes(probs, 1)
			prob = Float32(probs[c, t] / total)
			probs[c, t] = max(prob, TESS_MIN_PROB)
		end
	end
	probs
end

tess_needed_null(labels::Vector{Int}, null::Int, i::Int) =
	labels[i] == null && i > 1 && i < length(labels) && labels[i + 1] == labels[i - 1]

function tess_log_sum_exp(x::Float64, y::Float64)
	x >= y ? x + log1p(exp(y - x)) : y + log1p(exp(x - y))
end

tess_clipped_exp(x::Float64) = x < -TESS_MAX_EXP ? exp(-TESS_MAX_EXP) : x > TESS_MAX_EXP ? exp(TESS_MAX_EXP) : exp(x)

"""
	tess_ctc_targets(labels, null, outputs) -> Matrix{Float32} or nothing

The targets of `outputs` (classes, steps; their probabilities normalised) for `labels` (from 0, a null before and
after each code), as CTC::ComputeCTCTargets computes them: the outputs blended with simple targets that spread each
label evenly over the steps, by how many labels the outputs already get right, then the probability of each label at
each step by the forward and backward passes, each class taking the most probable of its labels. `nothing` when the
line has too few steps for its labels.
"""
function tess_ctc_targets(labels::Vector{Int}, null::Int, outputs::AbstractMatrix{Float32})
	classes, steps = size(outputs)
	n = length(labels)
	# ComputeLabelLimits
	min_labels, max_labels = zeros(Int, steps), zeros(Int, steps)
	min_u = n - 1
	labels[min_u + 1] == null && (min_u -= 1)
	for t in steps - 1:-1:0
		min_labels[t + 1] = min_u
		if min_u > 0
			min_u -= 1
			if labels[min_u + 1] == null && min_u > 0 && labels[min_u + 2] != labels[min_u]
				min_u -= 1
			end
		end
	end
	max_u = labels[1] == null ? 1 : 0
	for t in 0:steps - 1
		max_labels[t + 1] = max_u
		max_labels[t + 1] < min_labels[t + 1] && return nothing
		if max_u + 1 < n
			max_u += 1
			if labels[max_u + 1] == null && max_u + 1 < n && labels[max_u + 2] != labels[max_u]
				max_u += 1
			end
		end
	end
	# ComputeWidthsAndMeans
	plus, star = 0, 0
	for i in 1:n
		(labels[i] != null || tess_needed_null(labels, null, i)) ? (plus += 1) : (star += 1)
	end
	plus_size, star_size = 1f0, 0f0
	floating = Float32(plus + star)
	if floating <= steps
		plus_size = star_size = Float32(steps) / floating
	elseif star > 0
		star_size = Float32(steps - plus) / Float32(star)
	end
	half_widths, means = Float32[], Int[]
	mean_pos = 0f0
	for i in 1:n
		half = (labels[i] != null || tess_needed_null(labels, null, i)) ? plus_size / 2f0 : star_size / 2f0
		mean_pos += half
		push!(means, unsafe_trunc(Int, mean_pos))
		mean_pos += half
		push!(half_widths, half)
	end
	# ComputeSimpleTargets
	simple = zeros(Float32, classes, steps)
	for l in 1:n
		label = labels[l]
		left, right = half_widths[l], half_widths[l]
		mean = means[l]
		if label == null
			if !tess_needed_null(labels, null, l)
				((l > 1 && mean == means[l - 1]) || (l < n && mean == means[l + 1])) && continue
			end
			l > 1 && (left = Float32(mean - means[l - 1]))
			l < n && (right = Float32(means[l + 1] - mean))
		end
		0 <= mean < steps && (simple[label + 1, mean + 1] = 1f0)
		offset = 1
		while offset < left && mean >= offset
			prob = 1f0 - offset / left
			mean - offset < steps && prob > simple[label + 1, mean - offset + 1] && (simple[label + 1, mean - offset + 1] = prob)
			offset += 1
		end
		offset = 1
		while offset < right && mean + offset < steps
			prob = 1f0 - offset / right
			mean + offset >= 0 && prob > simple[label + 1, mean + offset + 1] && (simple[label + 1, mean + offset + 1] = prob)
			offset += 1
		end
	end
	# CalculateBiasFraction: how many of the labels the outputs' best path gets right
	best(t) = (b = 1; for c in 2:classes; outputs[c, t] > outputs[b, t] && (b = c); end; b - 1)
	output_labels = Int[]
	t = 1
	while t <= steps
		label = best(t)
		while t + 1 <= steps && best(t + 1) == label
			t += 1
		end
		label != null && push!(output_labels, label)
		t += 1
	end
	truth_counts, output_counts = zeros(Int, classes), zeros(Int, classes)
	foreach(l -> truth_counts[l + 1] += 1, labels)
	foreach(l -> output_counts[l + 1] += 1, output_labels)
	true_pos, false_pos, total_labels = 0, 0, 0
	for c in 0:classes - 1
		c == null && continue
		truth, ocr = truth_counts[c + 1], output_counts[c + 1]
		if truth > 0
			total_labels += truth
			if ocr > truth
				true_pos += truth
				false_pos += ocr - truth
			else
				true_pos += ocr
			end
		end
	end
	bias = total_labels == 0 ? 0f0 : tess_expf(Float32(max(true_pos - false_pos, 1)) * tess_logf(TESS_MIN_PROB) / Float32(total_labels))
	probs = copy(outputs)
	@inbounds for i in eachindex(probs)
		probs[i] += simple[i] * bias
	end
	tess_normalize_probs!(probs)
	# Forward
	alphas = fill(-TESS_FLT_MAX, steps, n)
	alphas[1, 1] = Float64(tess_logf(probs[labels[1] + 1, 1]))
	labels[1] == null && (alphas[1, 2] = Float64(tess_logf(probs[labels[2] + 1, 1])))
	for t in 2:steps, u in min_labels[t]:max_labels[t]
		s = alphas[t - 1, u + 1]
		u > 0 && (s = tess_log_sum_exp(s, alphas[t - 1, u]))
		if u >= 2 && labels[u] == null && labels[u + 1] != labels[u - 1]
			s = tess_log_sum_exp(s, alphas[t - 1, u - 1])
		end
		s += log(Float64(probs[labels[u + 1] + 1, t]))
		alphas[t, u + 1] = s
	end
	# Backward
	betas = fill(-TESS_FLT_MAX, steps, n)
	betas[steps, n] = 0.0
	labels[n] == null && (betas[steps, n - 1] = 0.0)
	for t in steps - 1:-1:1, u in min_labels[t]:max_labels[t]
		s = betas[t + 1, u + 1] + Float64(tess_logf(probs[labels[u + 1] + 1, t + 1]))
		if u + 1 < n
			s = tess_log_sum_exp(s, betas[t + 1, u + 2] + log(Float64(probs[labels[u + 2] + 1, t + 1])))
		end
		if u + 2 < n && labels[u + 2] == null && labels[u + 1] != labels[u + 3]
			s = tess_log_sum_exp(s, betas[t + 1, u + 3] + log(Float64(probs[labels[u + 3] + 1, t + 1])))
		end
		betas[t, u + 1] = s
	end
	alphas .+= betas
	# NormalizeSequence
	largest = maximum(alphas)
	for u in 1:n
		total = 0.0
		for t in 1:steps
			p = alphas[t, u]
			p = p > -TESS_FLT_MAX ? tess_clipped_exp(p - largest) : 0.0
			total += p
			alphas[t, u] = p
		end
		total < TESS_MIN_TIME_PROB && (total = TESS_MIN_TIME_PROB)
		for t in 1:steps
			alphas[t, u] /= total
		end
	end
	# LabelsToClasses
	targets = zeros(Float32, classes, steps)
	class_probs = zeros(Float64, classes)
	for t in 1:steps
		class_probs .= 0.0
		for u in 1:n
			p = alphas[t, u]
			p > class_probs[labels[u] + 1] && (class_probs[labels[u] + 1] = p)
		end
		for c in 1:classes
			targets[c, t] = Float32(class_probs[c])
		end
	end
	tess_normalize_probs!(targets)
end

# ---------------------------------------------------------------------------------------------------------------------
# A training step: LSTMTrainer::TrainOnLine
# ---------------------------------------------------------------------------------------------------------------------

"""
The labels of `text` for the network (LSTMTrainer::EncodeString): a null before and after each label of the code of
each character, the text cleaned and written in the model's characters; `nothing` when they cannot write it.
"""
function tess_labels(trainer::TessTrainer, text::AbstractString)
	ids = tess_encode(trainer.ids, tess_cleanup(text))
	ids === nothing && return nothing
	null = Int(trainer.model.null_char)
	labels = [null]
	for id in ids
		code = trainer.model.recoder.codes[id + 1]
		isempty(code) && return nothing
		for c in code
			push!(labels, c, null)
		end
	end
	labels
end

"""
	tess_train_line!(trainer, grey, text) -> NamedTuple

One training step on a line of grey (width, height) and its `text`, as LSTMTrainer::TrainOnLine takes it: the text
encoded, the line read by the network in training (seeded by the sample's number, inverted if the network reads it
better so), the CTC targets, the deltas, the backward pass and the update of the weights (skipped for a line read
perfectly right after another), and the counters moved on. Gives the `status` (`:trained`, `:perfect`, or
`:unencodable` and `:untrainable` for a line not trained on), the `delta_error` (the share of steps with an output off
by 0.5 or more), the normalised `outputs` and the `deltas`.
"""
function tess_train_line!(trainer::TessTrainer, grey::AbstractMatrix{UInt8}, text::AbstractString; exact::Bool = true, lora = nothing)
	model = trainer.model
	labels = tess_labels(trainer, text)
	null = Int(model.null_char)
	skip(status) = (trainer.sample_iteration += 1; (status = status, delta_error = NaN, outputs = nothing, deltas = nothing))
	(labels === nothing || all(l -> l == 0 || l == null, labels)) && return skip(:unencodable)
	prepared = tess_prepare(model, grey)
	prepared === nothing && return skip(:untrainable)
	pix = first(prepared)
	size(pix, 1) > 128 * size(pix, 2) && return skip(:untrainable)
	input = tess_input(pix)
	tape = IdDict{Any, Any}()
	output = tess_train_forward(model.network, input, tess_random(trainer.sample_iteration), tape, exact)
	outputs = dropdims(output; dims = 3)
	mean = tess_output_mean(model, outputs)
	if mean < 0.5f0
		inverse_tape = IdDict{Any, Any}()
		inverse = dropdims(tess_train_forward(model.network, tess_input(0xff .- pix), tess_random(trainer.sample_iteration),
			inverse_tape, exact); dims = 3)
		if tess_output_mean(model, inverse) > mean
			outputs, tape = inverse, inverse_tape
		end
	end
	tess_normalize_probs!(outputs)
	targets = tess_ctc_targets(labels, null, outputs)
	targets === nothing && return skip(:untrainable)
	deltas = targets .- outputs
	delta_error = count(d -> 0.5 <= abs(d), deltas) / size(deltas, 2)
	trainer.sample_iteration += 1
	trained = delta_error != 0 || trainer.training_iteration > trainer.last_perfect
	if trained
		tess_train_backward(trainer, model.network, reshape(deltas, size(deltas)..., 1), tape, exact)
		tess_update!(trainer, model.network, trainer.learning_rate, trainer.training_iteration + 1, exact, lora)
	end
	if delta_error > 0
		trainer.learning_iteration += 1
	else
		trainer.last_perfect = trainer.training_iteration
	end
	trainer.training_iteration += 1
	(status = trained ? :trained : :perfect, delta_error = delta_error, outputs = outputs, deltas = deltas)
end

# ---------------------------------------------------------------------------------------------------------------------
# Saving: the network and the recognition model written as Tesseract writes them (Network::Serialize,
# LSTMRecognizer::Serialize), in the .traineddata file of the model (TessdataManager::SaveFile)
# ---------------------------------------------------------------------------------------------------------------------

tess_write(io::IO, x::Union{Int8, UInt8, Int32, UInt32, Int64, Float32, Float64}) = write(io, htol(x))
tess_write(io::IO, text::AbstractString) = (write(io, htol(UInt32(sizeof(text)))); write(io, text))

"""A matrix of weights (inputs + 1, outputs) as a GENERIC_2D_ARRAY of doubles, row by row, its empty value 0."""
function tess_write_matrix(io::IO, matrix::Matrix{Float32})
	tess_write(io, UInt32(size(matrix, 2)))
	tess_write(io, UInt32(size(matrix, 1)))
	tess_write(io, 0.0)
	for value in matrix
		tess_write(io, Float64(value))
	end
end

"""
The weights of a layer as WeightMatrix::Serialize writes them for a model that reads, not one in training: the mode
(doubles, and Adam when they were trained with it) and the weights, without the updates and Adam's sums.
"""
function tess_write(io::IO, weights::TessWeights)
	tess_write(io, (weights.mode & TESS_ADAM_MODE) | TESS_DOUBLE)
	tess_write_matrix(io, weights.weights)
end

"""
A layer as Network::Serialize writes it, its training state that of a layer whose training is set aside while the
model is saved (TS_TEMP_DISABLE, 2), as LSTMTrainer::SaveRecognitionDump saves a model in training, then its own data.
"""
function tess_write(io::IO, layer::TessLayer)
	header = layer.header
	tess_write(io, Int8(0))
	tess_write(io, header.kind)
	tess_write(io, Int8(2))
	tess_write(io, header.backprop)
	tess_write(io, header.flags)
	tess_write(io, header.ni)
	tess_write(io, header.no)
	tess_write(io, header.weights)
	tess_write(io, header.name)
	if layer isa TessInput
		foreach(value -> tess_write(io, value), layer.shape)
	elseif layer isa TessConvolve
		tess_write(io, layer.half_x)
		tess_write(io, layer.half_y)
	elseif layer isa TessReconfig
		tess_write(io, layer.x_scale)
		tess_write(io, layer.y_scale)
	elseif layer isa TessPlumbing || layer isa TessReversed
		children = layer isa TessPlumbing ? layer.layers : [layer.layer]
		tess_write(io, UInt32(length(children)))
		foreach(child -> tess_write(io, child), children)
		if header.flags & TESS_LAYER_SPECIFIC_LR != 0
			tess_write(io, UInt32(length(layer.learning_rates)))
			foreach(rate -> tess_write(io, rate), layer.learning_rates)
		end
	elseif layer isa TessLSTM
		tess_write(io, layer.na)
		foreach(gate -> tess_write(io, gate), layer.gates)
		layer.softmax === nothing || tess_write(io, layer.softmax)
	elseif layer isa TessFullyConnected
		tess_write(io, layer.weights)
	end
	nothing
end

"""
The LSTM part of a .traineddata file (part 17) for `model`, as LSTMRecognizer::Serialize writes it when the file holds
its characters and recoder apart: its network, its VGSL specification, its training flags and iterations, the label of
its blank, Adam's beta, its learning rate and its momentum.
"""
function tess_model_bytes(model::TessModel)
	io = IOBuffer()
	tess_write(io, model.network)
	tess_write(io, model.spec)
	tess_write(io, model.training_flags)
	tess_write(io, model.training_iteration)
	tess_write(io, model.sample_iteration)
	tess_write(io, model.null_char)
	tess_write(io, model.adam_beta)
	tess_write(io, model.learning_rate)
	tess_write(io, model.momentum)
	take!(io)
end

"""
	save_model(path, model::TesseractRecogniser)

Saves `model`, a model of one language, as a `.traineddata` file, as Tesseract's lstmtraining saves a model it has
trained (LSTMTrainer::SaveTraineddata): its network, in place of the LSTM part of the file it was read from, and the
other parts of that file, its characters, recoder, lexicon and version, as they were. Tesseract reads it, as
[`load_tesseract`](@ref) does. The weights are kept as Tesseract keeps them while it runs, in single precision, and
written in double precision, as Tesseract writes them, so that a model of tessdata_best saved as it is differs from its
file in the digits single precision drops. A model of [`fine_tune`](@ref) keeps the counters of its training, its
steps and the lines it read, counted from 0 as `lstmtraining` counts them from a model it continues.
"""
function save_model(path::AbstractString, model::TesseractRecogniser)
	length(model.models) == 1 || throw(ArgumentError("save_model saves a model of one language, not of $(join(model.languages, '+'))."))
	m = only(model.models)
	parts = copy(m.parts)
	parts[17] = tess_model_bytes(m)
	mkpath(dirname(abspath(path)))
	write(path, tesseract_file(parts))
	path
end

# ---------------------------------------------------------------------------------------------------------------------
# Fine-tuning: lstmtraining --continue_from a model of tessdata_best, on the lines of pages, epoch by epoch
# ---------------------------------------------------------------------------------------------------------------------

training_cut(model::TesseractRecogniser, image::Array{UInt8, 3}, line::TextLine) = line_cut(model, image, line)

"""The model of `trainer` as it stands: its network, the weights trained so far, with the counters of its training."""
tess_snapshot(trainer::TessTrainer, network::TessLayer = trainer.model.network) = (m = trainer.model;
	TessModel(network, m.spec, m.training_flags, Int32(trainer.training_iteration), Int32(trainer.sample_iteration),
		m.null_char, trainer.adam_beta, trainer.learning_rate, trainer.momentum, m.characters, m.recoder, m.parts))

"""A model of Tesseract with the one model `m`, of the language, file and lexicon of `model`."""
tess_with_model(model::TesseractRecogniser, m::TessModel) = TesseractRecogniser(model.languages, model.files, [m],
	m.characters === only(model.models).characters ? model.lexicons : Union{Nothing, TessDict}[tess_dict(m)])

"""
The character and word accuracies of `model` on `lines` (grey lines and their texts), read by Tesseract's beam search
without a lexicon, as lstmtraining's evaluation reads them, on Julia's threads: 1 less the edit distance of each text
read from the line's text, summed, over the characters of the texts, and the same of their words.
"""
function tess_accuracy(model::TesseractRecogniser, lines::Vector{TrainingLine})
	texts = Vector{String}(undef, length(lines))
	Threads.@threads :dynamic for i in eachindex(lines)
		texts[i] = transcription(tess_characters(model, tess_read_line(model, 1, line_pixels(lines[i]), nothing)))
	end
	1 - sum(edit_distance(read, line.text) for (read, line) in zip(texts, lines)) / sum(length(line.text) for line in lines),
		1 - sum(edit_distance(split(read), split(line.text)) for (read, line) in zip(texts, lines)) /
			sum(length(split(line.text)) for line in lines)
end

"""
	fine_tune(model::TesseractRecogniser, pages; validation = String[], epochs = nothing, lag = 10, min_epochs = 0,
		partition = 0.9, learning_rate = nothing, momentum = nothing, adam_beta = nothing, normalisation = :NFC,
		resize = :fail, exact = false, rng = Random.default_rng(), verbose = true, on_epoch = nothing) -> (model, report)

Trains a model of tessdata_best further on the transcribed lines of `pages`, as Tesseract's `lstmtraining
--continue_from` the model trains it, in Julia, step for step: each line read by the network in training, the CTC
targets of its text, the backward pass and the update of the weights by Adam with the model's momentum and the learning
rate of each of its layers, as Tesseract's own steps change them.
`model` is a model of one language, as `load_tesseract("lat")`; `pages` and `validation` are as [`fine_tune`](@ref)
takes them (ALTO or PAGE files, the pairs of [`draw_lines`](@ref), or `TrainingLine`s of grey lines), each line cut out
as Tesseract cuts it for reading (`line_cut`), its text in the Unicode form `normalisation` (NFC, the form of the
characters of tessdata_best) and cleaned as Tesseract cleans it.

- The lines are trained on one at a time, as Tesseract trains, in an order drawn once with `rng`, as tesstrain's
  Makefile shuffles its list of lines, and in that order in every epoch, as `lstmtraining` cycles through them; each
  line is a training step of Tesseract's count. A line read perfectly right after another is not trained on, as
  `lstmtraining` skips it; a line Tesseract cannot train on (its text not written in the model's characters, or too
  long for its width) is left out, and counted.
- `learning_rate`, `momentum` and `adam_beta`: those of the model, 0.001, 0.5 and 0.999 for the models of tessdata_best,
  unless given (`lstmtraining`'s `--learning_rate`, `--momentum` and `--adam_beta`); each layer keeps its own share of
  the learning rate.
- After each epoch, the validation lines (with no `validation`, a share `1 - partition` of the lines, drawn with `rng`)
  are read by Tesseract's beam search without a lexicon, and the model of the best epoch, by the character accuracy, is
  kept; training stops when it has not improved for `lag` epochs, after at least `min_epochs`, or after `epochs` epochs.
- `resize = :fail`: a character of the training texts the model has no label for is an error; `:union` adds each, in
  the order the characters first appear in the training lines, as tesstrain adds the characters of its texts: the
  model's unicharset with them after its own characters, each character's properties set as `combine_lang_model` sets
  them (from Unicode, as ICU gives them), the recoder computed again, and an output for each new code, whose weights
  are the mean of those of the old outputs, the outputs of the model's codes kept (`lstmtraining --old_traineddata`).
  A model of Chinese or Korean characters, which Tesseract codes by their radicals or their jamo, has none added. The
  metrics of each character that `combine_lang_model` takes from Tesseract's langdata, which only Tesseract's older
  engine uses, are not set. Its lexicon is kept: none of its words has the new characters.
- `exact = false`: each step's sums taken as Seshat's other models take them, through the matrix library of the
  session (Accelerate on macOS, oneMKL on Intel and AMD processors, else OpenBLAS), the rows of a layer on Julia's threads, so that
  the weights differ from Tesseract's in the last digits of single precision; `exact = true` sums them in Tesseract's
  own order, in its arithmetic, so that each step gives Tesseract's weights to the bit, and slower.
- `on_epoch` and `verbose` are those of [`fine_tune`](@ref).
- `device = :auto`: the device the model is trained on, as [`fine_tune`](@ref) of a recognition model takes it.
- `lora = nothing`: a rank, to train low-rank adapters in place of the weights, with `lora_alpha`, `lora_rslora` and
  `lora_targets`, as [`fine_tune`](@ref) of a recognition model trains them: beside each matrix of weights
  ([`tess_named_weights`](@ref): the LSTMs' gates, as `Lfx96.GI`, and the fully connected layers), its bias, its last
  row, kept, but the output layer, which is trained in full when characters are added, and those an adapter would be
  no smaller than (the convolution of tessdata_best's first layer). Each step's deltas of a matrix give those of its
  adapter's A and B, which Tesseract's Adam steps, with the learning rate of the matrix's layer; `report.lora` holds
  the adapters of the best epoch.

`report` gives the epochs (each with its `loss`, the mean over the steps of Tesseract's delta error, the share of
the outputs of a line off by a half or more; its character and word accuracies; seconds; and its learning rate), the
best of them, the number of training and validation lines, the lines left out and the characters added. The model returned keeps the file of
its base model until [`save_model`](@ref) saves it as a `.traineddata` file.
"""
function fine_tune(model::TesseractRecogniser, pages::AbstractVector; validation::AbstractVector = String[],
		epochs::Union{Nothing, Int} = nothing, lag::Int = 10, min_epochs::Int = 0, partition::Real = 0.9,
		learning_rate::Union{Nothing, Real} = nothing, momentum::Union{Nothing, Real} = nothing,
		adam_beta::Union{Nothing, Real} = nothing, normalisation = :NFC, normalization = normalisation,
		resize::Symbol = :fail, exact::Bool = false, rng = Random.default_rng(), verbose::Bool = true, on_epoch = nothing,
		lora::Union{Nothing, Int} = nothing, lora_alpha::Real = 8, lora_rslora::Bool = false, lora_targets = :all_linear,
		device = :auto)
	check_device(model, device, :training)
	resize in (:fail, :union) || throw(ArgumentError("resize is :fail or :union for a model of Tesseract, not $(repr(resize))."))
	length(model.models) == 1 || throw(ArgumentError("fine_tune trains a model of one language, not of $(join(model.languages, '+'))."))
	form = normalization === nothing ? nothing : Symbol(normalization)
	train, skipped = training_set(model, pages, form; reorder = false)
	if isempty(validation)
		order = Random.randperm(rng, length(train))
		kept = trunc(Int, length(train) * partition)
		train, valid = train[order[1:kept]], train[order[kept + 1:end]]
	else
		valid, left = training_set(model, validation, form; reorder = false)
		skipped += left
	end
	isempty(train) && throw(ArgumentError("No lines to train on."))
	isempty(valid) && throw(ArgumentError("No lines to validate on."))
	# the characters the model cannot write, each once, in the order they first appear, as Tesseract finds a text it
	# cannot encode and as unicharset_extractor gathers the characters of the texts
	base = only(model.models)
	ids = tess_ids(base.characters)
	absent = unique(string(c) for line in train for c in tess_cleanup(line.text) if tess_encode(ids, string(c)) === nothing)
	resize === :fail && !isempty(absent) && throw(ArgumentError("The training texts have characters the model has no " *
		"label for: " * join(sort(absent), " ") * ". Use resize = :union to add them."))
	isempty(absent) || (base = first(tess_add_characters(base, absent)))
	trainer = TessTrainer(base)
	isempty(absent) || tess_remapped!(trainer)
	learning_rate === nothing || (trainer.learning_rate = Float32(learning_rate))
	momentum === nothing || (trainer.momentum = Float32(momentum))
	adam_beta === nothing || (trainer.adam_beta = Float32(adam_beta))
	# LoRA: adapters beside the matrices chosen, trained in their place, and the output layer in full when characters are added
	adapters = lora === nothing ? nothing : tess_lora(trainer; rank = lora, alpha = lora_alpha, rslora = lora_rslora,
		targets = lora_targets, relabelled = !isempty(absent), rng)
	best_adapters = adapters === nothing ? nothing : lora_state(adapters.adapters)
	order = Random.randperm(rng, length(train))
	history = NamedTuple{(:epoch, :loss, :accuracy, :word_accuracy, :seconds, :learning_rate, :gtc_loss),
		Tuple{Int, Float64, Float64, Float64, Float64, Union{Nothing, Float64}, Union{Nothing, Float64}}}[]
	best, best_model, best_score = 0, tess_snapshot(trainer, deepcopy(trainer.model.network)), -Inf
	score_to_beat, waiting, stopping = -Inf, 0, false
	verbose && println("Training on ", length(train), " lines, validating on ", length(valid), " lines.")
	untrainable = 0
	epoch = 0
	while epochs === nothing || epoch < epochs
		epoch += 1
		started = time()
		total, steps = 0.0, 0
		for i in order
			result = tess_train_line!(trainer, line_pixels(train[i]), train[i].text; exact = exact, lora = adapters)
			if result.status in (:trained, :perfect)
				total += result.delta_error
				steps += 1
			elseif epoch == 1
				untrainable += 1
			end
		end
		steps == 0 && throw(ArgumentError("Tesseract cannot train on any of the training lines."))
		current = tess_with_model(model, tess_snapshot(trainer))
		score, words = tess_accuracy(current, valid)
		push!(history, (epoch = epoch, loss = total / steps, accuracy = score, word_accuracy = words,
			seconds = time() - started, learning_rate = Float64(trainer.learning_rate), gtc_loss = nothing))
		verbose && println("Epoch ", epoch, ": mean delta error ", round(total / steps; digits = 4), ", accuracy ",
			round(score; digits = 4), ", ", round(time() - started; digits = 1), " s")
		verbose && flush(stdout)
		improved = score > best_score
		improved && ((best, best_model, best_score) = (epoch, tess_snapshot(trainer, deepcopy(trainer.model.network)), score))
		improved && adapters !== nothing && (best_adapters = lora_state(adapters.adapters))
		on_epoch === nothing || on_epoch(training_report(history, best, train, valid, skipped + untrainable, absent, String[],
			adapters === nothing ? nothing : adapters.adapters), improved ? tess_with_model(model, best_model) : nothing)
		epochs === nothing || continue
		if score >= 1
			stopping = true
		elseif score > score_to_beat
			score_to_beat, waiting = score, 0
		else
			waiting += 1
			stopping |= waiting >= lag
		end
		stopping && epoch >= min_epochs && break
	end
	# the adapters of the best epoch, which its network holds merged
	adapters === nothing || lora_restore!(adapters.adapters, best_adapters)
	tess_with_model(model, best_model), training_report(history, best, train, valid, skipped + untrainable, absent, String[],
		adapters === nothing ? nothing : adapters.adapters)
end

# ---------------------------------------------------------------------------------------------------------------------
# Adding characters, as tesstrain adds the characters of its texts to a model it fine-tunes: merge_unicharsets (the
# model's characters, then the new ones), combine_lang_model's properties of every character (SetupBasicProperties)
# and its recoder (UnicharCompress::ComputeEncoding), then lstmtraining --continue_from the model with
# --old_traineddata: the old outputs mapped to the new codes (LSTMTrainer::MapRecoder), the blank's label set again
# (SetNullChar) and the output layer given a row for each new code (RemapOutputs)
# ---------------------------------------------------------------------------------------------------------------------

# Tesseract's ligatures of its own, in the Private Use Area, whose properties are those of the letters they join
const TESS_CUSTOM_LIGATURES = Dict("" => "ct", "" => "ſh", "" => "ſi", "" => "ſl", "" => "ſſ")
# ICU's UCharDirection, the number of each bidirectional class
const TESS_DIRECTIONS = Dict(:L => 0, :R => 1, :EN => 2, :ES => 3, :ET => 4, :AN => 5, :CS => 6, :B => 7, :S => 8,
	:WS => 9, :ON => 10, :LRE => 11, :LRO => 12, :AL => 13, :RLE => 14, :RLO => 15, :PDF => 16, :NSM => 17, :BN => 18,
	:FSI => 19, :LRI => 20, :RLI => 21, :PDI => 22)
const TESS_HYPHENS = ('-', '‐', '‑', '‒', '–', '—', '―', '⁻', '₋', '−',
	'﹘', '﹣', '－')
const TESS_SINGLE_QUOTES = ('\'', '`', '‘', '’', '‛', '′', '「', '＇')
const TESS_DOUBLE_QUOTES = ('"', '“', '”', '‟', '″', '〝', '〞', '＂')

"""A character as Tesseract's OCR normalisation writes it (OCRNormalize): a hyphen, a single or a double quote."""
tess_ocr_normalize(c::Char) = c in TESS_HYPHENS ? '-' : c in TESS_SINGLE_QUOTES ? '\'' : c in TESS_DOUBLE_QUOTES ? '"' : c

"""
The normalised form of a character of the unicharset (NormalizeUTF8String with NFC and the OCR normalisation): in NFC,
without zero-width spaces, directional marks and replacement characters, each hyphen, quote and double quote as one.
"""
tess_normed(text::AbstractString) = String([tess_ocr_normalize(c) for c in Base.Unicode.normalize(text, :NFC)
	if !(c in ('​', '‎', '‏', '�'))])

"""
The properties of each character of a unicharset, as SetupBasicProperties sets them with ICU: alphabetic, lower and
upper case, digit and punctuation (its bits), true when any of its code points is; the script of its first code point;
its other case and its mirror, as ids of `texts` (itself when the unicharset has none); the bidirectional class of its
first code point; and its normalised form.
"""
function tess_basic_properties(texts::Vector{String})
	ids = Dict(text => i - 1 for (i, text) in Iterators.reverse(collect(enumerate(texts))))
	map(enumerate(texts)) do (k, text)
		id = k - 1
		text = get(TESS_CUSTOM_LIGATURES, text, text)
		codes = collect(text)
		categories = [Base.Unicode.category_abbrev(c) for c in codes]
		alpha, lower = any(startswith("L"), categories), any(==("Ll"), categories)
		upper, digit, punct = any(==("Lu"), categories), any(==("Nd"), categories), any(startswith("P"), categories)
		properties = UInt32(alpha) | UInt32(lower) << 1 | UInt32(upper) << 2 | UInt32(digit) << 3 | UInt32(punct) << 4
		other_case = id
		if lower || upper
			other = String([lower ? uppercase(c) : lowercase(c) for c in codes])
			other_case = get(ids, other, id)
		end
		mirror = get(ids, String([Char(get(Bidi.MIRRORED, UInt32(c), UInt32(c))) for c in codes]), id)
		normed = id == 0 ? text : tess_normed(text)
		(properties = properties, script = unicode_script(first(codes)), other_case = other_case,
			direction = TESS_DIRECTIONS[Bidi.bidi_class(UInt32(first(codes)))], mirror = mirror,
			normed = isempty(normed) ? text : normed)
	end
end

"""The comment of a line of the unicharset (UNICHARSET::debug_str): the character, its code points in hex, and a, A or x, 0 and p for its properties."""
function tess_debug_str(text::AbstractString, properties::UInt32)
	result = text * " [" * join(string(UInt32(c); base = 16) * " " for c in text) * "]"
	if properties & 0x1 != 0
		result *= properties & 0x2 != 0 ? "a" : properties & 0x4 != 0 ? "A" : "x"
	end
	properties & 0x8 != 0 && (result *= "0")
	properties & 0x10 != 0 && (result *= "p")
	result
end

"""
The unicharset of `characters` with the characters `added` after them, as merge_unicharsets and combine_lang_model
write it: each character's properties set again (`tess_basic_properties`); the line of a character of the model kept
as it was when they have not changed, its metrics kept; a new character with open ranges and no metrics, as a
unicharset made from texts has them. Tesseract 5.1 writes the properties in decimal, but reads them in hexadecimal, as
the models of tessdata_best write them: they are written in hexadecimal. The metrics that combine_lang_model takes from
Tesseract's langdata, which only its older engine uses, are left out.
"""
function tess_merged_unicharset(characters::Vector{TessCharacter}, added::Vector{String})
	texts = vcat([c.text for c in characters], added)
	properties = tess_basic_properties(texts)
	lines = String[]
	for (k, (text, p)) in enumerate(zip(texts, properties))
		old = k <= length(characters) ? characters[k] : nothing
		if old !== nothing && (k <= 3 || (old.properties, old.script, old.other_case, old.direction, old.mirror, old.normed) ==
				(p.properties, p.script, p.other_case, p.direction, p.mirror, p.normed))
			push!(lines, old.line)
			continue
		end
		hex = string(p.properties; base = 16)
		if text == " "
			push!(lines, "NULL $(hex) $(p.script) $(p.other_case)")
			continue
		end
		fields = old === nothing ? String[] : split(old.line)
		metrics = length(fields) >= 3 && occursin(',', fields[3]) ? fields[3] : "0,255,0,255,0,0,0,0,0,0"
		push!(lines, "$(text) $(hex) $(metrics) $(p.script) $(p.other_case) $(p.direction) $(p.mirror) $(p.normed)\t# " *
			tess_debug_str(text, p.properties))
	end
	string(length(lines), "\n", join(lines .* "\n"))
end

"""Whether a unicharset has Tesseract's special codes, the space, Joined and |Broken|0|1, as its first three characters."""
tess_special_codes(characters::Vector{TessCharacter}) = length(characters) >= 3 && characters[3].text == "|Broken|0|1"

"""
The code of each character of `characters` (UnicharCompress::ComputeEncoding, without Tesseract's table of the radicals
and strokes of Chinese characters): the space 0, the blank and the special codes one code, and every other character a
code for each of its code points, numbered in order of first use; the blank's code moved to the end
(DefragmentCodeValues). A character of Han or Hangul, which Tesseract codes by its radicals or its jamo, is an error.
"""
function tess_compute_encoding(characters::Vector{TessCharacter})
	special = tess_special_codes(characters)
	null_id = special ? 2 : length(characters)
	direct = Dict{String, Int}(" " => 0, "<nul>" => 1)
	encoder = Vector{Vector{Int}}()
	for u in 0:length(characters)
		u == length(characters) && u != null_id && break
		if u == 0
			push!(encoder, [0])
		elseif u == null_id || (special && u < 3)
			push!(encoder, [1])
		else
			cleaned = tess_cleanup(characters[u + 1].text)
			length(cleaned) == 1 && unicode_script(only(cleaned)) in ("Han", "Hangul") &&
				throw(ArgumentError("Seshat adds characters to a model without Chinese or Korean characters, which Tesseract codes by their parts."))
			code = Int[]
			for c in cleaned
				push!(code, get!(direct, string(c), length(direct)))
			end
			push!(encoder, code)
		end
	end
	# DefragmentCodeValues(1): the codes used, renumbered without gaps, the blank's code (1) moved to the end
	range = maximum(maximum, encoder) + 1
	used = falses(range)
	foreach(code -> used[code .+ 1] .= true, encoder)
	offsets = zeros(Int, range)
	offset = 0
	for i in 0:range - 1
		if !used[i + 1] || i == 1
			offset -= 1
		else
			offsets[i + 1] = offset
		end
	end
	offsets[2] = range + offsets[end] - 1
	[[c + offsets[c + 1] for c in code] for code in encoder]
end

"""The recoder as UnicharCompress::Serialize writes it (part 22): the number of codes, and each code's normalisation flag, length and labels."""
function tess_recoder_bytes(codes::Vector{Vector{Int}}, normalised::Vector{Int8})
	io = IOBuffer()
	tess_write(io, UInt32(length(codes)))
	for (code, flag) in zip(codes, normalised)
		tess_write(io, flag)
		tess_write(io, Int32(length(code)))
		foreach(c -> tess_write(io, Int32(c)), code)
	end
	take!(io)
end

"""
The label of the old output each new output takes its weights from (LSTMTrainer::MapRecoder), -1 for none: for each new
code, the first character whose new code holds it, at a place where the character's old code has a label.
"""
function tess_map_recoder(new_texts::Vector{String}, new_codes::Vector{Vector{Int}}, old_ids::Dict{String, Int},
		old_count::Int, old_codes::Vector{Vector{Int}})
	range = maximum(maximum, new_codes) + 1
	map(0:range - 1) do c
		for uid in 0:length(new_texts)
			uid + 1 > length(new_codes) && continue
			index = findfirst(==(c), new_codes[uid + 1])
			index === nothing && continue
			old_uid = uid < length(new_texts) ? get(old_ids, new_texts[uid + 1], -1) : old_count - 1
			old_uid == -1 && continue
			old_uid + 1 <= length(old_codes) && index <= length(old_codes[old_uid + 1]) && return old_codes[old_uid + 1][index]
		end
		-1
	end
end

"""
`layer` with its softmax of `old_no` outputs given one for each label of `code_map` (RemapOutputs): the weights of the
old output `code_map[k]` for the new output `k`, or, for -1, the mean of the weights of all the old outputs, each
input's mean summed in single precision; and the number of weights of each layer counted again, as Tesseract counts
them. Gives the layer and its number of weights.
"""
function tess_remap_outputs(layer::TessLayer, old_no::Int, code_map::Vector{Int})
	h = layer.header
	header(no, weights) = TessHeader(h.kind, h.training, h.backprop, h.flags, h.ni, Int32(no), Int32(weights), h.name)
	if layer isa TessPlumbing || layer isa TessReversed
		children = layer isa TessPlumbing ? layer.layers : [layer.layer]
		remapped = [tess_remap_outputs(child, old_no, code_map) for child in children]
		weights = sum(last, remapped; init = 0)
		no = h.kind == "Series" ? first(last(remapped)).header.no : h.no
		layer isa TessReversed && return TessReversed(header(no, weights), first(only(remapped)), layer.learning_rates), weights
		return TessPlumbing(header(no, weights), TessLayer[first(r) for r in remapped], layer.learning_rates), weights
	elseif layer isa TessFullyConnected
		(h.kind == "Softmax" && h.no == old_no) || return layer, Int(h.weights)
		old = layer.weights.weights
		inputs = size(old, 1)
		means = zeros(Float32, inputs)
		for c in 1:size(old, 2), i in 1:inputs
			means[i] += old[i, c]
		end
		means ./= Float32(size(old, 2))
		new = hcat([source >= 0 ? old[:, source + 1] : means for source in code_map]...)
		weights = TessWeights(new, layer.weights.mode, nothing, nothing)
		return TessFullyConnected(header(length(code_map), length(new)), weights), length(new)
	elseif layer isa TessLSTM
		return layer, Int(h.weights)
	end
	layer, 0
end

"""
`model` with the characters `added`, as tesstrain adds them before it fine-tunes a model: its unicharset with them after
its own (`tess_merged_unicharset`), its recoder computed again (`tess_compute_encoding`), its blank's label, and its
output layer with a row for each new code (`tess_remap_outputs`), the rows of its old codes kept; its other parts, its
lexicon among them, as they were. The new characters are those of no word of its lexicon.
"""
function tess_add_characters(model::TessModel, added::Vector{String})
	text = tess_merged_unicharset(model.characters, added)
	characters = tess_unicharset(text)
	codes = tess_compute_encoding(characters)
	normalised = fill(Int8(1), length(codes))
	recoder = tess_recoder(codes, normalised)
	old_ids = Dict(c.text => i - 1 for (i, c) in Iterators.reverse(collect(enumerate(model.characters))))
	code_map = tess_map_recoder([c.text for c in characters], codes, old_ids, length(model.characters), model.recoder.codes)
	null_char = codes[(tess_special_codes(characters) ? 2 : length(characters)) + 1][1]
	network, _ = tess_remap_outputs(model.network, model.recoder.code_range, code_map)
	parts = copy(model.parts)
	parts[21] = Vector{UInt8}(text)
	parts[22] = tess_recoder_bytes(codes, normalised)
	TessModel(network, model.spec, model.training_flags, model.training_iteration, model.sample_iteration,
		Int32(null_char), model.adam_beta, model.learning_rate, model.momentum, characters, recoder, parts), code_map
end

"""
The trainer of a model whose output layer has just been given new outputs, as Tesseract leaves it: WeightMatrix::
RemapOutputs takes the transposed copy of the weights through which the errors go back (InitBackward) while the
weights are still the zeros they were resized to, before it copies the rows in, so that on the first step no error goes
back below the output layer; its first update takes the copy again.
"""
function tess_remapped!(trainer::TessTrainer)
	output = tess_softmax(trainer.model.network)
	output === nothing || fill!(trainer.states[output.weights.weights].transposed, 0f0)
	trainer
end

"""The layer of a network that gives its outputs, a softmax, or `nothing`."""
function tess_softmax(layer::TessLayer)
	layer isa TessFullyConnected && return layer.header.kind == "Softmax" ? layer : nothing
	children = layer isa TessPlumbing ? layer.layers : layer isa TessReversed ? [layer.layer] : TessLayer[]
	for child in Iterators.reverse(children)
		found = tess_softmax(child)
		found === nothing || return found
	end
	nothing
end
