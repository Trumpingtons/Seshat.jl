# Ported in part from PaddleDetection (github.com/PaddlePaddle/PaddleDetection at 65e6435: ppdet/modeling/transformers/
# matchers.py, ppdet/modeling/losses/detr_loss.py, ppdet/modeling/transformers/utils.py), Copyright the PaddlePaddle
# Authors, Apache License 2.0: see NOTICE.md.
# The loss of PP-DocLayoutV4 in fine-tuning and its gradient with respect to the model's outputs, as PaddlePaddle's
# technical report of PaddleOCR-VL-1.8 (section 2.2.4) gives it: the predicted regions of each output (the encoder's
# proposals and each decoder layer) matched one to one to the page's regions by the Hungarian method, with the costs of
# kind, quadrilateral and overlap weighed 2, 5 and 2; then the varifocal loss of the kinds (weight 1), the L1 loss of the
# ten numbers of each quadrilateral (5), the loss of their overlap measured between Gaussians (2), and, on each decoder
# layer, the losses of the reading order (10) and of the direct successors (3). The matching, the varifocal loss and
# the loss of the reading order are PaddleDetection's for PP-DocLayoutV3; the L1 loss and the overlap follow the
# report, the overlap that of Llerena et al. (2021), and the loss of the direct successors is the multi-label
# cross-entropy of each row of the global pointer's scores (Su et al., 2022), over the matched regions.

"""The weights of the costs of matching a predicted region to a region of the page: its kind, quadrilateral and overlap."""
const LAYOUT_MATCH_WEIGHTS = (class = 2.0, coord = 5.0, geo = 2.0)

"""The weights of the losses: kinds, quadrilaterals (L1), overlap, reading order and direct successors."""
const LAYOUT_LOSS_WEIGHTS = (class = 1.0, coord = 5.0, geo = 2.0, relative = 10.0, successor = 3.0)

# The regularisation of the Gaussians' covariances (in fractions of the page, squared) and of the square root of their
# Hellinger distance, so that a flat quadrilateral and two equal ones keep a finite gradient
const GAUSSIAN_EPS = 1.0e-9

"""
The Gaussian of a quadrilateral `b` (its centre and the offsets of its corners plus 0.5, as PP-DocLayoutV4 predicts it):
its mean, the centre, and the covariance of its corners about it, a quarter of the sum of their outer products, as the
report's equation 1 gives it (`a`, `b`, `c`: the variances along x and y and the covariance).
"""
function quad_gaussian(b::AbstractVector)
	a = bb = c = 0.0
	for k in 1:4
		ox, oy = Float64(b[2k + 1]) - 0.5, Float64(b[2k + 2]) - 0.5
		a += ox * ox
		bb += oy * oy
		c += ox * oy
	end
	(Float64(b[1]), Float64(b[2]), a / 4 + GAUSSIAN_EPS, bb / 4 + GAUSSIAN_EPS, c / 4)
end

"""
The overlap of the quadrilaterals `p` and `t` measured between their Gaussians (Llerena et al., 2021), as the report
gives it: 1 minus the Hellinger distance, the square root of 1 minus the exponential of minus their Bhattacharyya
distance; and its gradient with respect to the ten numbers of `p`.
"""
function gaussian_overlap(p::AbstractVector, t::AbstractVector)
	x1, y1, a1, b1, c1 = quad_gaussian(p)
	x2, y2, a2, b2, c2 = quad_gaussian(t)
	dx, dy = x1 - x2, y1 - y2
	# the mean of the two covariances, its determinant and inverse
	ma, mb, mc = (a1 + a2) / 2, (b1 + b2) / 2, (c1 + c2) / 2
	det_m = ma * mb - mc * mc
	det1, det2 = a1 * b1 - c1 * c1, a2 * b2 - c2 * c2
	ia, ib, ic = mb / det_m, ma / det_m, -mc / det_m
	# Minv * delta
	ux, uy = ia * dx + ic * dy, ic * dx + ib * dy
	bhattacharyya = (dx * ux + dy * uy) / 8 + 0.5 * log(det_m) - 0.25 * log(det1) - 0.25 * log(det2)
	bhattacharyya = max(bhattacharyya, 0.0)
	e = exp(-bhattacharyya)
	hellinger = sqrt(1 - e + GAUSSIAN_EPS)
	overlap = 1 - hellinger
	# d overlap / d bhattacharyya
	g = -e / (2hellinger)
	grad = zeros(10)
	# the means
	grad[1], grad[2] = g * ux / 4, g * uy / 4
	# d B / d M = -Minv delta delta' Minv / 8 + Minv / 2; d B / d Sigma1 = (d B / d M) / 2 - inv(Sigma1) / 4
	gm11, gm22, gm12 = -ux * ux / 8 + ia / 2, -uy * uy / 8 + ib / 2, -ux * uy / 8 + ic / 2
	s11, s22, s12 = b1 / det1, a1 / det1, -c1 / det1
	ga = g * (gm11 / 2 - s11 / 4)
	gb = g * (gm22 / 2 - s22 / 4)
	# the covariance appears twice in the symmetric matrix
	gc = g * 2 * (gm12 / 2 - s12 / 4)
	for k in 1:4
		ox, oy = Float64(p[2k + 1]) - 0.5, Float64(p[2k + 2]) - 0.5
		grad[2k + 1] = ga * ox / 2 + gc * oy / 4
		grad[2k + 2] = gb * oy / 2 + gc * ox / 4
	end
	overlap, grad
end

"""
The cost of matching each predicted region of an output (`logits`, kinds × queries, and `boxes`, 10 × queries) to each
region of `page` (queries × regions), as PaddleDetection's `HungarianMatcher` computes it with the focal cost of the
kind (`alpha` 0.25, `gamma` 2) and the L1 cost of the quadrilateral, the overlap between Gaussians in place of the
generalised intersection over union, each weighed by `LAYOUT_MATCH_WEIGHTS`.
"""
function layout_match_cost(logits::AbstractMatrix{Float32}, boxes::AbstractMatrix{Float32}, page::LayoutPage;
		alpha::Float64 = 0.25, gamma::Float64 = 2.0)
	queries, n = size(boxes, 2), length(page.class)
	cost = Matrix{Float64}(undef, queries, n)
	Threads.@threads for q in 1:queries
		for j in 1:n
			p = Float64(NNlib.sigmoid(logits[page.class[j] + 1, q]))
			negative = (1 - alpha) * p^gamma * -log(1 - p + 1e-8)
			positive = alpha * (1 - p)^gamma * -log(p + 1e-8)
			l1 = sum(abs(Float64(boxes[k, q]) - Float64(page.quad[k, j])) for k in 1:10)
			overlap, _ = gaussian_overlap(view(boxes, :, q), view(page.quad, :, j))
			cost[q, j] = LAYOUT_MATCH_WEIGHTS.class * (positive - negative) + LAYOUT_MATCH_WEIGHTS.coord * l1 -
				LAYOUT_MATCH_WEIGHTS.geo * overlap
		end
	end
	cost
end

"""
The predicted regions of an output matched to the regions of `page`, each to one, at the least total cost (SciPy's
`linear_sum_assignment`, as PaddleDetection calls it): the pairs (query, region), by query.
"""
function layout_matches(logits::AbstractMatrix{Float32}, boxes::AbstractMatrix{Float32}, page::LayoutPage)
	isempty(page.class) && return NTuple{2, Int}[]
	sort(assignment(layout_match_cost(logits, boxes, page)))
end

"""
The losses of the kinds, quadrilaterals and overlap of an output (`logits`, `boxes`) on `page` given its `matches`, each
divided by `regions` (those of the batch), and their gradients with respect to `logits` and `boxes`, added to `dlogits`
and `dboxes`: the varifocal loss of PaddleDetection (`alpha` 0.75, `gamma` 2), its target the overlap of each matched
quadrilateral, taken as fixed; the L1 loss of the ten numbers of the matched quadrilaterals; and 1 minus their overlap.
"""
function layout_detection_loss!(dlogits::Matrix{Float32}, dboxes::Matrix{Float32}, logits::AbstractMatrix{Float32},
		boxes::AbstractMatrix{Float32}, page::LayoutPage, matches::Vector{NTuple{2, Int}}, regions::Float64;
		alpha::Float64 = 0.75, gamma::Float64 = 2.0)
	kinds, queries = size(logits)
	score = zeros(kinds, queries)
	label = falses(kinds, queries)
	coord = geo = 0.0
	w = LAYOUT_LOSS_WEIGHTS
	for (q, j) in matches
		overlap, grad = gaussian_overlap(view(boxes, :, q), view(page.quad, :, j))
		c = page.class[j] + 1
		label[c, q] = true
		score[c, q] = overlap
		geo += 1 - overlap
		for k in 1:10
			d = Float64(boxes[k, q]) - Float64(page.quad[k, j])
			coord += abs(d)
			dboxes[k, q] += Float32((w.coord * sign(d) - w.geo * grad[k]) / regions)
		end
	end
	class = varifocal_loss!(dlogits, logits, score, label, regions, w.class; alpha, gamma)
	(class = class, coord = w.coord * coord / regions, geo = w.geo * geo / regions)
end

"""
PaddleDetection's varifocal loss (`varifocal_loss_with_logits`) of the logits `logits` (kinds × queries) against the
targets `score` where `label` holds and 0 elsewhere: the binary cross-entropy of each logit, weighed by its target
where `label` holds and by `alpha` times its sigmoid to the power `gamma` elsewhere, summed and divided by `regions`,
times `weight`; its gradient, the weights' own included, as PaddlePaddle differentiates them, added to `dlogits`.
"""
function varifocal_loss!(dlogits::AbstractMatrix{Float32}, logits::AbstractMatrix{Float32}, score::AbstractMatrix{Float64},
		label::AbstractMatrix{Bool}, regions::Float64, weight::Float64 = 1.0; alpha::Float64 = 0.75, gamma::Float64 = 2.0)
	loss = 0.0
	for q in axes(logits, 2), c in axes(logits, 1)
		x = Float64(logits[c, q])
		s = 1 / (1 + exp(-x))
		t = label[c, q] ? score[c, q] : 0.0
		w = label[c, q] ? t : alpha * s^gamma
		bce = max(x, 0) - x * t + log1p(exp(-abs(x)))
		loss += w * bce
		dw = label[c, q] ? 0.0 : alpha * gamma * s^gamma * (1 - s)
		dlogits[c, q] += Float32(weight * (w * (s - t) + bce * dw) / regions)
	end
	weight * loss / regions
end

"""
The pairs of matched regions whose reading order PaddleDetection's `RelativeReadingOrderLoss` scores on `page`: for the
matched regions in the order of their queries, each pair (k, l) with k before l in that order and both in the reading
order, with its target (whether k is read before l), weighed twice when the two are near in the reading order (within
the larger of 5 and three tenths of the matched regions), the weights divided by their mean.
"""
function relative_order_pairs(page::LayoutPage, matches::Vector{NTuple{2, Int}}; k_local::Int = 5, k_local_ratio::Float64 = 0.3,
		w_gt::Float64 = 2.0)
	n = length(matches)
	pairs = NamedTuple{(:i, :j, :target, :weight), Tuple{Int, Int, Bool, Float64}}[]
	n <= 1 && return pairs
	order = [page.order[j] for (_, j) in matches]
	window = min(max(k_local, trunc(Int, n * k_local_ratio)), n - 1)
	for k in 1:n, l in k + 1:n
		(order[k] >= 0 && order[l] >= 0) || continue
		distance = abs(order[k] - order[l])
		push!(pairs, (i = matches[k][1], j = matches[l][1], target = order[k] < order[l],
			weight = 0 < distance <= window ? w_gt : 1.0))
	end
	isempty(pairs) && return pairs
	mean = sum(p.weight for p in pairs) / length(pairs)
	[(i = p.i, j = p.j, target = p.target, weight = p.weight / (mean + 1e-6)) for p in pairs]
end

"""
The loss of the reading order of a page's matched regions on the relative order logits `relative` (queries ×
queries), PaddleDetection's generalised cross-entropy (`q` 0.7) of each pair of `pairs` (`relative_order_pairs`), its
target smoothed by 0.01; the sum over the page's pairs of the loss times the pair's weight, its gradient added to
`drelative`, each divided by `total` (the pairs of the batch).
"""
function relative_order_loss!(drelative::Matrix{Float32}, relative::AbstractMatrix{Float32}, pairs, total::Float64;
		smoothing::Float64 = 0.01, q::Float64 = 0.7)
	loss = 0.0
	for pair in pairs
		z = Float64(relative[pair.i, pair.j])
		t = (pair.target ? 1.0 : 0.0) * (1 - smoothing) + 0.5 * smoothing
		p = 1 / (1 + exp(-z))
		py = p * t + (1 - p) * (1 - t)
		c = clamp(py, 1e-6, 1.0)
		loss += pair.weight * (1 - c^q) / q
		dc = 1e-6 <= py <= 1.0 ? -c^(q - 1) : 0.0
		drelative[pair.i, pair.j] += Float32(LAYOUT_LOSS_WEIGHTS.relative * pair.weight * dc * (2t - 1) * p * (1 - p) / total)
	end
	LAYOUT_LOSS_WEIGHTS.relative * loss / total
end

"""
The matched regions of `page` in the reading order whose direct successors the loss scores: their queries and places.
"""
function successor_rows(page::LayoutPage, matches::Vector{NTuple{2, Int}})
	[(query = q, order = page.order[j]) for (q, j) in matches if page.order[j] >= 0]
end

"""
The loss of the direct successors of a page's matched regions `rows` (`successor_rows`) on the successor logits
`successor` (queries × queries): for each region, the multi-label cross-entropy of its row over the other matched
regions, the next in the reading order positive and the others negative, `log(1 + sum(exp(s) over the negatives)) +
log(1 + sum(exp(-s) over the positives))`; the sum over the rows, its gradient added to `dsuccessor`, each divided by
`total` (the rows of the batch).
"""
function successor_loss!(dsuccessor::Matrix{Float32}, successor::AbstractMatrix{Float32}, rows, total::Float64)
	loss = 0.0
	for r in rows
		negatives = [s.query for s in rows if s.query != r.query && s.order != r.order + 1]
		positives = [s.query for s in rows if s.order == r.order + 1]
		loss += successor_part!(dsuccessor, successor, r.query, negatives, 1.0, total)
		loss += successor_part!(dsuccessor, successor, r.query, positives, -1.0, total)
	end
	LAYOUT_LOSS_WEIGHTS.successor * loss / total
end

"""
One half of the successor loss of the row `i` of `successor`: `log(1 + sum(exp(sign * s)))` over its logits `s` in the
columns `columns`, 0 when there are none; its gradient, times the loss's weight and divided by `total`, added to
`dsuccessor`.
"""
function successor_part!(dsuccessor::Matrix{Float32}, successor::AbstractMatrix{Float32}, i::Int, columns::Vector{Int},
		sign::Float64, total::Float64)
	isempty(columns) && return 0.0
	top = 0.0
	for j in columns
		top = max(top, sign * Float64(successor[i, j]))
	end
	sum_exp = exp(-top)
	for j in columns
		sum_exp += exp(sign * Float64(successor[i, j]) - top)
	end
	for j in columns
		dsuccessor[i, j] += Float32(LAYOUT_LOSS_WEIGHTS.successor * sign * exp(sign * Float64(successor[i, j]) - top) / sum_exp / total)
	end
	top + log(sum_exp)
end

"""
The loss of PP-DocLayoutV4's outputs `outputs` (one for each page of `pages`, as [`layout_decoder_forward`](@ref)
gives them) and its gradient with respect to them: the encoder's proposals and each decoder layer matched to the
regions of the page on their own, the losses of the kinds, quadrilaterals and overlap of each divided by the regions
of the batch, the losses of the reading order and of the direct successors by the pairs and rows of the batch: of the
last decoder layer (`order_layers = :last`, the default, as PaddleDetection trains PP-DocLayoutV3; the order heads of
PP-DocLayoutV4's earlier layers come untrained in its weights) or of each (`:all`). Gives the losses, summed over the
outputs and layers, their total and the matches of the last layer; and the gradients, in the form of the outputs.
"""
function layout_loss(outputs::AbstractVector, pages::AbstractVector{LayoutPage}; order_layers::Symbol = :last)
	order_layers in (:last, :all) || throw(ArgumentError("order_layers is :last or :all, not $(repr(order_layers))."))
	regions = max(1.0, Float64(sum(length(p.class) for p in pages)))
	layers = length(outputs[1].logits)
	grads = [(enc_logits = zero(o.enc_logits), enc_boxes = zero(o.enc_boxes), logits = zero.(o.logits), boxes = zero.(o.boxes),
		successor = zero.(o.successor), relative = zero.(o.relative)) for o in outputs]
	# each output matched on its own
	enc_matches = [layout_matches(o.enc_logits, o.enc_boxes, p) for (o, p) in zip(outputs, pages)]
	matches = [[layout_matches(o.logits[l], o.boxes[l], p) for l in 1:layers] for (o, p) in zip(outputs, pages)]
	class = coord = geo = relative = successor = 0.0
	for (b, (o, p)) in enumerate(zip(outputs, pages))
		parts = layout_detection_loss!(grads[b].enc_logits, grads[b].enc_boxes, o.enc_logits, o.enc_boxes, p, enc_matches[b], regions)
		class += parts.class; coord += parts.coord; geo += parts.geo
		for l in 1:layers
			parts = layout_detection_loss!(grads[b].logits[l], grads[b].boxes[l], o.logits[l], o.boxes[l], p, matches[b][l], regions)
			class += parts.class; coord += parts.coord; geo += parts.geo
		end
	end
	for l in (order_layers == :all ? (1:layers) : (layers:layers))
		pairs = [relative_order_pairs(p, matches[b][l]) for (b, p) in enumerate(pages)]
		total_pairs = sum(length, pairs) + 1e-12
		rows = [successor_rows(p, matches[b][l]) for (b, p) in enumerate(pages)]
		total_rows = max(1.0, Float64(sum(length, rows)))
		for b in eachindex(pages)
			relative += relative_order_loss!(grads[b].relative[l], outputs[b].relative[l], pairs[b], total_pairs)
			successor += successor_loss!(grads[b].successor[l], outputs[b].successor[l], rows[b], total_rows)
		end
	end
	losses = (class = class, coord = coord, geo = geo, relative = relative, successor = successor,
		total = class + coord + geo + relative + successor)
	losses, grads, [m[end] for m in matches]
end
