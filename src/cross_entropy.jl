# The loss of a model that writes tokens, one after another: the cross-entropy of each token it is to write, as
# PyTorch's cross_entropy computes it (with its label_smoothing and its ignore_index, by which transformers leaves
# out of the loss the tokens of a prompt or an image), and its gradient with respect to the logits.

"""
	token_cross_entropy!(logits, targets; scale = 1, smoothing = 0) -> loss

The cross-entropy of the tokens `targets` given the `logits` (one row for each token of the vocabulary, one column for
each place): at each place `t`, the logarithm of the sum of the exponentials of its logits less the logit of the token
`targets[t]` (its row, from 1); a target of 0 leaves its place out of the loss, as PyTorch's `ignore_index`. With
`smoothing` ε, the token to write is given 1 - ε of the weight and every token of the vocabulary ε divided by their
number, as PyTorch's `label_smoothing`. Gives the loss summed over the places.

`logits` are overwritten by the gradient of that sum with respect to them times `scale` (the inverse of the number of
places of a batch, say, for the gradient of its mean): at each place, the softmax of its logits less the weights of
the tokens (1 - ε at the token to write, ε divided by their number at each), times `scale`; 0 at a place left out.
The sums are taken in `Float64`.
"""
function token_cross_entropy!(logits::AbstractMatrix{Float32}, targets::AbstractVector{<:Integer}; scale::Real = 1,
		smoothing::Real = 0)
	size(logits, 2) == length(targets) || throw(DimensionMismatch("$(size(logits, 2)) places for $(length(targets)) targets."))
	0 <= smoothing < 1 || throw(ArgumentError("The smoothing is between 0 and 1, not $(smoothing)."))
	vocabulary = size(logits, 1)
	all(t -> 0 <= t <= vocabulary, targets) || throw(ArgumentError("A target is not a token of the $(vocabulary) of the logits."))
	s, ε = Float32(scale), Float32(smoothing)
	share = ε / Float32(vocabulary)
	loss = 0.0
	@inbounds for t in axes(logits, 2)
		column = view(logits, :, t)
		y = targets[t]
		if y == 0
			fill!(column, 0.0f0)
			continue
		end
		m = maximum(column)
		total = 0.0
		for v in column
			total += exp(Float64(v - m))
		end
		logsum = Float64(m) + log(total)
		place = (1 - Float64(ε)) * (logsum - Float64(column[y]))
		if ε > 0
			sum_logits = 0.0
			for v in column
				sum_logits += Float64(v)
			end
			place += Float64(share) * (vocabulary * logsum - sum_logits)
		end
		loss += place
		for j in eachindex(column)
			column[j] = (Float32(exp(Float64(column[j]) - logsum)) - share) * s
		end
		column[y] -= (1.0f0 - ε) * s
	end
	loss
end
