# The regions of a page from the outputs of PP-DocLayoutV4, as PaddleX takes them (PaddleX 3.8,
# inference/models/object_detection/processors.py, inference/models/layout_analysis/processors.py and utils.py, and the
# page correction of inference/pipelines/components/common/page_rectify.py; Apache 2.0), with numpy 2.3's argsort and
# pairwise sum as PaddleX calls them (BSD 3-Clause), see NOTICE.md: the best queries and kinds, the reading order
# PP-DocLayoutV4 predicts, then PaddleX's settings, each as PaddleX names it.

"""
The kinds of region PaddleX leaves out of the reading order (`SKIP_ORDER_LABELS`): titles and notes of figures,
images, charts, tables, headers, footers, footnotes and text set aside. Their regions keep their place in the list,
with no number of their own.
"""
const DOCLAYOUT_SKIP_ORDER = ["figure_title", "vision_footnote", "image", "chart", "table", "header", "header_image",
	"footer", "footer_image", "footnote", "aside_text"]

"""
	LayoutRegion

A region of a page as PP-DocLayoutV4 finds it and PaddleX gives it:

- `label`: its kind, by the model's labels (`"text"`, `"paragraph_title"`, `"table"`...);
- `class`: the number of that kind in the model's labels, from 0;
- `score`: the model's confidence in it, from 0 to 1;
- `box`: its box (left, top, right, bottom) in whole pixels of the page, cut to the page;
- `quad`: its four corners, as the model predicts them, in pixels of the page. `quad` is `nothing` when the regions
  are taken as boxes (`layout_shape_mode = "rect"`);
- `order`: its place in the reading order, from 1. `order` is `nothing` for the kinds outside the reading order
  (`skip_order_labels`).
"""
struct LayoutRegion
	label::String
	class::Int
	score::Float32
	box::NTuple{4, Int}
	quad::Union{Nothing, NTuple{4, NTuple{2, Float32}}}
	order::Union{Nothing, Int}
end

function Base.show(io::IO, r::LayoutRegion)
	print(io, "LayoutRegion(", repr(r.label), ", ", round(r.score; digits = 3), ", ", r.box,
		r.order === nothing ? "" : ", order $(r.order)", ")")
end

"""
The candidates PaddleX takes from the outputs `logits` (kinds × queries) and `boxes` (10 × queries) of
PP-DocLayoutV4 on a page of `width` by `height` pixels, prepared at `side` (`PPDocLayoutV4PostProcess`): the score of
every query and kind, the sigmoid of its logit, and the best of them, as many as there are queries, ties to the lower
query and then kind. Each candidate has its kind (`class`, from 0), score, query (from 1) and quadrilateral (`quad`,
8 × candidates: x and y of each corner). The page's size is taken in single precision, as PaddleX rounds it.
"""
function doclayout_candidates(logits::AbstractMatrix{Float32}, boxes::AbstractMatrix{Float32}, width::Int, height::Int;
		side::Int = 800)
	kinds, queries = size(logits)
	page_width = floor(Float32(side) / Float32(side / width) + 0.5f0)
	page_height = floor(Float32(side) / Float32(side / height) + 0.5f0)
	scores = vec(NNlib.sigmoid.(logits))
	best = sortperm(scores; rev = true)[1:queries]
	class = [(i - 1) % kinds for i in best]
	query = [(i - 1) ÷ kinds + 1 for i in best]
	quads = Matrix{Float32}(undef, 8, queries)
	for (n, q) in enumerate(query)
		cx, cy = boxes[1, q] * page_width, boxes[2, q] * page_height
		for k in 1:4
			quads[2k - 1, n] = cx + (boxes[2k + 1, q] - 0.5f0) * page_width
			quads[2k, n] = cy + (boxes[2k + 2, q] - 0.5f0) * page_height
		end
	end
	(class = class, score = scores[best], query = query, quad = quads)
end

"""
The permutation (from 1) that puts `v` in ascending order as numpy's `argsort` does by default, its introsort, which
does not keep the order of equal values: quicksort with the median of three, insertion sort below 17 values, and
heapsort past a depth of twice the base-2 logarithm of their number. PaddleX sorts its regions by score and by their
place in the reading order with it, and a query kept as two kinds has one place for both.
"""
function numpy_argsort(v::AbstractVector)
	n = length(v)
	t = collect(1:n)
	n <= 1 && return t
	less(a, b) = v[a] < v[b]
	swap!(i, j) = begin t[i], t[j] = t[j], t[i] end
	pl, pr = 1, n
	stack, depths = Int[], Int[]
	depth = 2 * (8 * sizeof(n) - leading_zeros(n) - 1)
	while true
		if depth < 0
			numpy_heapsort!(t, pl, pr, v)
		else
			while pr - pl > 15
				pm = pl + ((pr - pl) >> 1)
				less(t[pm], t[pl]) && swap!(pm, pl)
				less(t[pr], t[pm]) && swap!(pr, pm)
				less(t[pm], t[pl]) && swap!(pm, pl)
				pivot = v[t[pm]]
				pi, pj = pl, pr - 1
				swap!(pm, pj)
				while true
					pi += 1
					while v[t[pi]] < pivot
						pi += 1
					end
					pj -= 1
					while pivot < v[t[pj]]
						pj -= 1
					end
					pi >= pj && break
					swap!(pi, pj)
				end
				swap!(pi, pr - 1)
				# the larger part waits on the stack
				if pi - pl < pr - pi
					push!(stack, pi + 1, pr)
					pr = pi - 1
				else
					push!(stack, pl, pi - 1)
					pl = pi + 1
				end
				depth -= 1
				push!(depths, depth)
			end
			for pi in pl + 1:pr
				vi = t[pi]
				pj = pi
				while pj > pl && v[vi] < v[t[pj - 1]]
					t[pj] = t[pj - 1]
					pj -= 1
				end
				t[pj] = vi
			end
		end
		isempty(stack) && break
		pr, pl = pop!(stack), pop!(stack)
		depth = pop!(depths)
	end
	t
end

"""numpy's heapsort of the indices `t[pl:pr]` by their values in `v`, where its introsort goes too deep."""
function numpy_heapsort!(t::Vector{Int}, pl::Int, pr::Int, v::AbstractVector)
	n = pr - pl + 1
	a(i) = t[pl + i - 1]
	set!(i, x) = (t[pl + i - 1] = x)
	sift!(top, i, n) = begin
		j = 2i
		while j <= n
			j < n && v[a(j)] < v[a(j + 1)] && (j += 1)
			v[top] < v[a(j)] || break
			set!(i, a(j))
			i, j = j, 2j
		end
		set!(i, top)
	end
	for l in n >> 1:-1:1
		sift!(a(l), l, n)
	end
	while n > 1
		top = a(n)
		set!(n, a(1))
		n -= 1
		sift!(top, 1, n)
	end
	t
end

# --- The reading order --------------------------------------------------------------------------------------------

"""
The sum of `x` as numpy's `add.reduce` gives it in the precision of its values: the first value, plus the pairwise sum
of the rest (eight running sums up to 128 values, halves above).
"""
function numpy_sum(x::AbstractVector{T}) where {T <: AbstractFloat}
	isempty(x) && return zero(T)
	length(x) == 1 && return x[1]
	x[1] + numpy_pairwise(view(x, 2:length(x)))
end

function numpy_pairwise(a::AbstractVector{T}) where {T <: AbstractFloat}
	n = length(a)
	if n < 8
		s = -zero(T)
		for v in a
			s += v
		end
		return s
	elseif n <= 128
		r = a[1:8]
		i = 9
		while i <= n - n % 8
			for k in 1:8
				r[k] += a[i + k - 1]
			end
			i += 8
		end
		s = ((r[1] + r[2]) + (r[3] + r[4])) + ((r[5] + r[6]) + (r[7] + r[8]))
		while i <= n
			s += a[i]
			i += 1
		end
		return s
	end
	half = n ÷ 2
	half -= half % 8
	numpy_pairwise(view(a, 1:half)) + numpy_pairwise(view(a, half + 1:n))
end

"""
The first cycle a depth-first search finds among the `edges` (pairs, in their order) of a graph of `n` nodes, from the
lowest node, each node's edges in their order; `nothing` when there is none.
"""
function first_cycle(n::Int, edges::Vector{NTuple{2, Int}})
	graph = [Int[] for _ in 1:n]
	for (i, j) in edges
		push!(graph[i], j)
	end
	visited, stack = falses(n), falses(n)
	function visit(v, path)
		visited[v] = stack[v] = true
		push!(path, v)
		for w in graph[v]
			if !visited[w]
				cycle = visit(w, path)
				cycle === nothing || return cycle
			elseif stack[w]
				return path[findfirst(==(w), path):end]
			end
		end
		pop!(path)
		stack[v] = false
		nothing
	end
	for v in 1:n
		visited[v] && continue
		cycle = visit(v, Int[])
		cycle === nothing || return cycle
	end
	nothing
end

"""
The edges of `successor` that PP-DocLayoutV4's reading order keeps (PaddleX's `_get_order_single_image` and
`compute_reading_order`): each query `j` that comes directly after `i` by a positive logit, the weakest edge of each
cycle dropped until there are none. Then the queries are grouped by the edges that join them; each group is put in
order from those with no edge into them, the next being the one ahead of the others by `relative`; and the groups
are put in order by their mean place in `relative`. Gives the place of each of `queries` (from 0); a query given more
than once has one place.
"""
function doclayout_reading_order(queries::AbstractVector{Int}, relative::AbstractMatrix{Float32}, successor::AbstractMatrix{Float32})
	length(queries) <= 1 && return zeros(Int, length(queries))
	unique_queries = sort(unique(queries))
	n = length(unique_queries)
	roor = successor[unique_queries, unique_queries]
	rel = relative[unique_queries, unique_queries]
	# the edges, by row and then column, as numpy's `nonzero` lists them, with their logits
	edges = NTuple{2, Int}[]
	confidence = Dict{NTuple{2, Int}, Float32}()
	for i in 1:n, j in 1:n
		i != j && roor[i, j] > 0 || continue
		push!(edges, (i, j))
		confidence[(i, j)] = roor[i, j]
	end
	while (cycle = first_cycle(n, edges)) !== nothing
		weakest, least = nothing, 1.0e8
		for (k, i) in enumerate(cycle)
			e = (i, cycle[mod1(k + 1, length(cycle))])
			haskey(confidence, e) && confidence[e] < least || continue
			weakest, least = e, confidence[e]
		end
		weakest === nothing && break
		deleteat!(edges, findfirst(==(weakest), edges))
		delete!(confidence, weakest)
	end
	# the groups, by union and find, each in the order of its first node
	parent = collect(1:n)
	function root(x)
		while parent[x] != x
			parent[x] = parent[parent[x]]
			x = parent[x]
		end
		x
	end
	for (i, j) in edges
		a, b = root(i), root(j)
		a != b && (parent[a] = b)
	end
	roots = Int[]
	members = Dict{Int, Vector{Int}}()
	for i in 1:n
		r = root(i)
		haskey(members, r) || (push!(roots, r); members[r] = Int[])
		push!(members[r], i)
	end
	groups = [members[r] for r in roots]
	# the sigmoid of the relative logits, the diagonal 0, and each query's votes, the sum of its column
	scores = [i == j ? 0.0f0 : sigmoid_stable(rel[i, j]) for i in 1:n, j in 1:n]
	votes = [foldl(+, view(scores, :, j); init = 0.0f0) for j in 1:n]
	sequences = map(groups) do group
		length(group) == 1 && return group
		inside = Set(group)
		local_index = Dict(old => new for (new, old) in enumerate(group))
		local_edges = [(local_index[u], local_index[v]) for (u, v) in edges if u in inside && v in inside]
		group[kahn_borda(length(group), local_edges, scores[group, group])]
	end
	means = [Float32(Float64(numpy_sum(votes[g])) / length(g)) for g in groups]
	place = zeros(Int, n)
	rank = 0
	for g in sortperm(means)
		for node in sequences[g]
			place[node] = rank
			rank += 1
		end
	end
	index = Dict(q => k for (k, q) in enumerate(unique_queries))
	[place[index[q]] for q in queries]
end

"""The sigmoid of `x` as PaddleX computes it, without overflow: from `exp(-|x|)` on either side of 0."""
sigmoid_stable(x::Float32) = (t = exp(-abs(x)); x >= 0 ? 1.0f0 / (1.0f0 + t) : t / (1.0f0 + t))

"""
The nodes (from 1) of a graph of `n` nodes with the `edges` of no cycle in topological order, by Kahn's algorithm as
PaddleX takes it (`_topological_sort`): of the nodes with no edge left into them, the one with the most votes over the
others (`scores[c, o]`, summed in their order), ties to the lowest node.
"""
function kahn_borda(n::Int, edges::Vector{NTuple{2, Int}}, scores::AbstractMatrix{Float32})
	degree = zeros(Int, n)
	graph = [Int[] for _ in 1:n]
	for (i, j) in edges
		push!(graph[i], j)
		degree[j] += 1
	end
	candidates = [i for i in 1:n if degree[i] == 0]
	result = Int[]
	while !isempty(candidates)
		if length(candidates) == 1
			best = candidates[1]
		else
			best, best_score = 0, -1.0f0
			for c in candidates
				score = 0.0f0
				for o in candidates
					o != c && (score += scores[c, o])
				end
				if score > best_score || (score == best_score && (best == 0 || c < best))
					best, best_score = c, score
				end
			end
		end
		deleteat!(candidates, findfirst(==(best), candidates))
		push!(result, best)
		for next in graph[best]
			degree[next] -= 1
			degree[next] == 0 && push!(candidates, next)
		end
	end
	result
end

# --- Overlaps of quadrilaterals and boxes --------------------------------------------------------------------------

"""
The quadrilateral `q` (x and y of its four corners) as a polygon of GEOS, made valid when it is not, by a buffer of
0, as Shapely's `make_valid` of PaddleX does; with its area and its extent (least and greatest x and y).
"""
function quad_geometry(q)
	points = [Float64(q[k]) for k in 1:8]
	ring = [[points[2k - 1], points[2k]] for k in (1, 2, 3, 4, 1)]
	polygon = LibGEOS.Polygon([ring])
	LibGEOS.isValid(polygon) || (polygon = LibGEOS.buffer(polygon, 0))
	xs, ys = points[1:2:8], points[2:2:8]
	(polygon = polygon, area = LibGEOS.area(polygon), extent = (minimum(xs), minimum(ys), maximum(xs), maximum(ys)))
end

"""The area two quadrilaterals of `quad_geometry` share: 0 when their extents do not overlap."""
function quad_intersection(a, b)
	p, q = a.extent, b.extent
	(p[3] <= q[1] || q[3] <= p[1] || p[4] <= q[2] || q[4] <= p[2]) && return 0.0
	LibGEOS.area(LibGEOS.intersection(a.polygon, b.polygon))
end

"""The shoelace area of the quadrilateral `q` (x and y of its corners), in the precision of its values."""
function shoelace_area(q::AbstractVector{T}) where {T <: AbstractFloat}
	area = zero(T)
	for i in 1:4
		j = mod1(i + 1, 4)
		area += q[2i - 1] * q[2j] - q[2j - 1] * q[2i]
	end
	abs(area) / T(2)
end

"""
PaddleX's non-maximum suppression (`nms` of boxes, or `nms_quad` of quadrilaterals): from the best score down, a
candidate is dropped when its overlap (intersection over union) with one kept is `same` or more, for one of the same
kind, or `different` or more, for one of another. `overlap(i, j)` gives the overlap of candidates `i` and `j`.
"""
function layout_suppression(classes::Vector{Int}, scores::Vector{Float32}, overlap::Function; same = 0.6, different = 0.98)
	# numpy's argsort of the scores, reversed
	indices = reverse(numpy_argsort(scores))
	selected = Int[]
	while !isempty(indices)
		current = popfirst!(indices)
		push!(selected, current)
		filter!(i -> overlap(current, i) < (classes[current] == classes[i] ? same : different), indices)
	end
	selected
end

"""The intersection over union of two boxes (left, top, right, bottom) of whole pixels, each counting its last pixel, as PaddleX's `iou`."""
function box_iou(a, b)
	inter = max(0.0f0, min(a[3], b[3]) - max(a[1], b[1]) + 1.0f0) * max(0.0f0, min(a[4], b[4]) - max(a[2], b[2]) + 1.0f0)
	area_a = (a[3] - a[1] + 1.0f0) * (a[4] - a[2] + 1.0f0)
	area_b = (b[3] - b[1] + 1.0f0) * (b[4] - b[2] + 1.0f0)
	inter / (area_a + area_b - inter)
end

"""Whether the box `a` lies within the box `b`, 0.9 of its area or more (PaddleX's `is_contained`)."""
function box_contained(a, b)
	area = (a[3] - a[1]) * (a[4] - a[2])
	inter = max(0.0f0, min(a[3], b[3]) - max(a[1], b[1])) * max(0.0f0, min(a[4], b[4]) - max(a[2], b[2]))
	(area > 0 ? inter / area : 0.0f0) >= 0.9f0
end

"""
For each candidate, whether it holds another and whether another holds it (PaddleX's `check_containment` and
`check_containment_quad`), `contained(i, j)` saying whether `j` holds `i`: every pair, or for a kind `category`
(from 0), with `mode` `"large"`, only the pairs whose holder is of that kind, with `"small"`, only those whose held
region is.
"""
function layout_containment(classes::Vector{Int}, contained::Function, category::Union{Nothing, Int}, mode::String)
	n = length(classes)
	holds, held = falses(n), falses(n)
	for i in 1:n, j in 1:n
		i == j && continue
		if category !== nothing
			(mode == "large" && classes[j] == category) || (mode == "small" && classes[i] == category) || continue
		end
		if contained(i, j)
			held[i] = true
			holds[j] = true
		end
	end
	holds, held
end

# --- PaddleX's post-processing ------------------------------------------------------------------------------------

"""
The settings of PaddleOCR-VL-1.8's layout analysis (its pipeline's configuration, `PaddleOCR-VL-1.8.yaml`): a
threshold of 0.3, non-maximum suppression, boxes kept as they are (`layout_unclip_ratio` 1), and a region held in one
of the same kind dropped for charts, displayed formulas, the document's title, formulas in the text and paragraph
titles (`"large"`), the others kept (`"union"`). Pass them to `load_doclayout` as `load_doclayout(folder;
PADDLEOCR_VL_LAYOUT...)`.
"""
const PADDLEOCR_VL_LAYOUT = (threshold = 0.3, layout_nms = true, layout_unclip_ratio = (1.0, 1.0),
	layout_merge_bboxes_mode = Dict(k => k in (3, 5, 6, 15, 17) ? "large" : "union" for k in 0:24))

"""
The regions of a page of `width` by `height` pixels from the outputs of PP-DocLayoutV4 (`doclayout_outputs`: the
`logits` and quadrilaterals `boxes` of its queries and the order logits `successor` and `relative`), with the model's
`labels`, as PaddleX's `LayoutAnalysisProcess` takes them, in reading order. The settings, each as PaddleX names it:

- `threshold`: the least score, above which a region is kept: one for every kind, or a `Dict` of a threshold for each
  kind (by its number, from 0), 0.5 for those it does not name;
- `layout_nms`: non-maximum suppression of the regions that overlap, by the intersection over union of their
  quadrilaterals (of their boxes when `layout_shape_mode` is `"rect"`), 0.6 for regions of the same kind, 0.98 else;
- `layout_unclip_ratio`: each box widened and heightened about its centre by these factors (width, height), or a
  `Dict` of them for each kind;
- `layout_merge_bboxes_mode`: for regions within others (0.9 of their area or more), `"large"` keeps the larger,
  `"small"` the smaller, `"union"` both; one mode for every kind, or a `Dict` of a mode for each kind;
- `layout_shape_mode`: `"rect"` takes the regions as boxes, with no quadrilateral; `"quad"`, `"poly"` and `"auto"`
  keep the quadrilaterals PP-DocLayoutV4 predicts;
- `filter_overlap_boxes`: drops the regions of references, those narrower or lower than 6 pixels, formulas in the
  text that overlap another by more than half, and, of regions that overlap by more than 0.7 of the smaller, the
  smaller, unless one is an image, chart or seal and the other is not a table;
- `skip_order_labels`: the kinds of region without a place in the reading order;
- `layout_split_formula`: each displayed formula of several rows split into a region for each row, as PaddleX splits
  it: its rows taken from the formulas the model found within it, or else found by the gaps in its ink (straightened
  first when they curve), and each formula number placed after its row; it needs the page, `image` (bands, width,
  height). Without `filter_overlap_boxes`, a formula the filter would drop is left whole, and so is one a row of which
  it would drop; the regions a split formula overshadowed, which the filter would drop, are dropped. Off by default,
  as in PaddleOCR-VL-1.8.

An image that covers nearly the whole page (0.82 of a page wider than high, else 0.93) is dropped, unless every
region is one.
"""
function doclayout_regions(logits::AbstractMatrix{Float32}, boxes::AbstractMatrix{Float32}, successor::AbstractMatrix{Float32},
		relative::AbstractMatrix{Float32}, labels::Vector{String}, width::Int, height::Int;
		threshold::Union{Real, AbstractDict} = 0.5, layout_nms::Bool = false,
		layout_unclip_ratio::Union{Nothing, Real, Tuple{Real, Real}, AbstractVector{<:Real}, AbstractDict} = nothing,
		layout_merge_bboxes_mode::Union{Nothing, AbstractString, AbstractDict} = nothing,
		layout_shape_mode::AbstractString = "auto", filter_overlap_boxes::Bool = true,
		skip_order_labels::AbstractVector{<:AbstractString} = DOCLAYOUT_SKIP_ORDER, layout_split_formula::Bool = false,
		image::Union{Nothing, AbstractArray{UInt8, 3}} = nothing, side::Int = 800)
	layout_split_formula && image === nothing &&
		throw(ArgumentError("layout_split_formula = true needs the page, image = ..., which the formulas are split on."))
	layout_shape_mode in ("rect", "quad", "poly", "auto") ||
		throw(ArgumentError("layout_shape_mode is \"rect\", \"quad\", \"poly\" or \"auto\", not \"$(layout_shape_mode)\"."))
	quads = layout_shape_mode != "rect"
	c = doclayout_candidates(logits, boxes, width, height; side)
	# the box of each quadrilateral, rounded to whole pixels (to even at halves), as numpy rounds
	rects = [(round(minimum(c.quad[1:2:8, n])), round(minimum(c.quad[2:2:8, n])),
		round(maximum(c.quad[1:2:8, n])), round(maximum(c.quad[2:2:8, n]))) for n in axes(c.quad, 2)]
	# the threshold
	keep = if threshold isa AbstractDict
		thresholds = Dict(Int(k) => Float32(v) for (k, v) in threshold)
		reduce(vcat, [findall(n -> c.class[n] == k && c.score[n] > get(thresholds, k, 0.5f0), eachindex(c.class))
			for k in sort(unique(c.class))]; init = Int[])
	else
		findall(>(Float32(threshold)), c.score)
	end
	isempty(keep) && return LayoutRegion[]
	order = doclayout_reading_order(c.query[keep], relative, successor)
	geometry = Dict{Int, Any}()
	shape(n) = get!(() -> quad_geometry(view(c.quad, :, n)), geometry, n)
	# non-maximum suppression
	if layout_nms
		overlap = if quads
			(i, j) -> begin
				a, b = shape(keep[i]), shape(keep[j])
				inter = quad_intersection(a, b)
				union = a.area + b.area - inter
				union > 0 ? inter / union : 0.0
			end
		else
			(i, j) -> box_iou(rects[keep[i]], rects[keep[j]])
		end
		selected = layout_suppression(c.class[keep], c.score[keep], overlap)
		keep, order = keep[selected], order[selected]
	end
	# an image over nearly the whole page
	if length(keep) > 1 && "image" in labels
		picture = findfirst(==("image"), labels) - 1
		limit = Float32((width > height ? 0.82 : 0.93) * width * height)
		large = map(keep) do n
			c.class[n] == picture || return false
			area = if quads
				shoelace_area(c.quad[:, n])
			else
				x1, y1, x2, y2 = rects[n]
				x1, x2 = clamp(x1, 0.0f0, Float32(width)), clamp(x2, 0.0f0, Float32(width))
				y1, y2 = clamp(y1, 0.0f0, Float32(height)), clamp(y2, 0.0f0, Float32(height))
				(x2 - x1) * (y2 - y1)
			end
			area > limit
		end
		all(large) || ((keep, order) = (keep[.!large], order[.!large]))
	end
	# the box of candidate `n` widened, cut to the page and truncated to whole pixels (`nothing` when it is empty)
	ratio(n) = layout_unclip_ratio isa AbstractDict ? get(layout_unclip_ratio, c.class[n], nothing) :
		layout_unclip_ratio isa Real ? (layout_unclip_ratio, layout_unclip_ratio) : layout_unclip_ratio
	function widened(n)
		x1, y1, x2, y2 = rects[n]
		r = layout_unclip_ratio === nothing ? nothing : ratio(n)
		if r !== nothing
			w, h = x2 - x1, y2 - y1
			nw, nh = w * Float32(r[1]), h * Float32(r[2])
			cx, cy = x1 + w / 2, y1 + h / 2
			x1, y1, x2, y2 = cx - nw / 2, cy - nh / 2, cx + nw / 2, cy + nh / 2
		end
		left, top = unsafe_trunc(Int, max(0.0f0, x1)), unsafe_trunc(Int, max(0.0f0, y1))
		right, bottom = unsafe_trunc(Int, min(Float32(width), x2)), unsafe_trunc(Int, min(Float32(height), y2))
		right <= left || bottom <= top ? nothing : (left, top, right, bottom)
	end
	corners(n) = quads ? Tuple((c.quad[2k - 1, n], c.quad[2k, n]) for k in 1:4) : nothing
	# the displayed formulas as they stand before the containment drops any, for the splitting of formulas
	candidates = LayoutRegion[]
	if layout_split_formula && "display_formula" in labels
		formula = findfirst(==("display_formula"), labels) - 1
		for n in keep
			c.class[n] == formula || continue
			box = widened(n)
			box === nothing || push!(candidates, LayoutRegion(labels[formula + 1], formula, c.score[n], box, corners(n), nothing))
		end
	end
	# regions within others
	if layout_merge_bboxes_mode !== nothing && !isempty(layout_merge_bboxes_mode)
		modes = layout_merge_bboxes_mode isa AbstractString ? Dict{Union{Nothing, Int}, String}(nothing => layout_merge_bboxes_mode) :
			Dict{Union{Nothing, Int}, String}(Int(k) => String(v) for (k, v) in layout_merge_bboxes_mode)
		classes = c.class[keep]
		contained = quads ?
			(i, j) -> (a = shape(keep[i]); a.area > 0 && quad_intersection(a, shape(keep[j])) / a.area >= 0.9) :
			(i, j) -> box_contained(rects[keep[i]], rects[keep[j]])
		mask = trues(length(keep))
		for (category, mode) in modes
			mode in ("union", "large", "small") ||
				throw(ArgumentError("layout_merge_bboxes_mode is \"union\", \"large\" or \"small\", not \"$(mode)\"."))
			mode == "union" && continue
			holds, held = layout_containment(classes, contained, category, mode)
			mask .&= mode == "large" ? .!held : (.!holds .| held)
		end
		keep, order = keep[mask], order[mask]
	end
	isempty(keep) && return LayoutRegion[]
	# in reading order
	sorted = numpy_argsort(order)
	keep = keep[sorted]
	# the boxes widened
	regions = LayoutRegion[]
	for n in keep
		box = widened(n)
		box === nothing && continue
		push!(regions, LayoutRegion(labels[c.class[n] + 1], c.class[n], c.score[n], box, corners(n), length(regions) + 1))
	end
	filter_overlap_boxes && (regions = filter_layout_regions(regions))
	# displayed formulas split into their rows
	if layout_split_formula
		regions = filter_overlap_boxes ? first.(split_formulas(image, regions, candidates)) :
			split_formulas_guarded(image, regions, candidates)
	end
	# the places in the reading order
	place = 0
	map(regions) do r
		r.label in skip_order_labels && return LayoutRegion(r.label, r.class, r.score, r.box, r.quad, nothing)
		place += 1
		LayoutRegion(r.label, r.class, r.score, r.box, r.quad, place)
	end
end

"""
PaddleX's `filter_boxes`: the regions of references dropped, those narrower or lower than 6 pixels, a formula in the
text that overlaps another by more than half of the smaller, and of two regions that overlap by more than 0.7 of the
smaller, the smaller, unless one is an image, a table, a seal or a chart and the other is not a table, or both are of
those kinds. The overlaps are of their quadrilaterals when they have them, else of their boxes.
"""
filter_layout_regions(regions::Vector{LayoutRegion}) = regions[layout_overlap_kept(regions)]

"""Which of `regions` PaddleX's `filter_boxes` keeps (`filter_layout_regions`)."""
function layout_overlap_kept(regions::Vector{LayoutRegion})
	places = findall(r -> r.label != "reference", regions)
	boxes = regions[places]
	n = length(boxes)
	quads = n > 0 && all(r -> r.quad !== nothing, boxes)
	if quads
		points = [Float64[v for corner in r.quad for v in corner] for r in boxes]
		shapes = [quad_geometry(p) for p in points]
		areas = [shoelace_area(p) for p in points]
		overlap = (i, j) -> (small = min(shapes[i].area, shapes[j].area); small <= 0 ? 0.0 : quad_intersection(shapes[i], shapes[j]) / small)
	else
		areas = [abs(Float64(r.box[3] - r.box[1]) * Float64(r.box[4] - r.box[2])) for r in boxes]
		overlap = (i, j) -> begin
			a, b = boxes[i].box, boxes[j].box
			inter = max(0.0, Float64(min(a[3], b[3]) - max(a[1], b[1]))) * max(0.0, Float64(min(a[4], b[4]) - max(a[2], b[2])))
			small = min(areas[i], areas[j])
			small > 0 ? inter / small : 0.0
		end
	end
	dropped = falses(n)
	visual = Set(["image", "table", "seal", "chart"])
	for i in 1:n
		x1, y1, x2, y2 = boxes[i].box
		(x2 - x1 < 6 || y2 - y1 < 6) && (dropped[i] = true)
		for j in i + 1:n
			(dropped[i] || dropped[j]) && continue
			ratio = overlap(i, j)
			if boxes[i].label == "inline_formula" || boxes[j].label == "inline_formula"
				if ratio > 0.5
					boxes[i].label == "inline_formula" && (dropped[i] = true)
					boxes[j].label == "inline_formula" && (dropped[j] = true)
					continue
				end
			end
			ratio > 0.7 || continue
			kinds = Set([boxes[i].label, boxes[j].label])
			if !isempty(intersect(kinds, visual)) && length(kinds) > 1
				(!("table" in kinds) || issubset(kinds, visual)) && continue
			end
			areas[i] >= areas[j] ? (dropped[j] = true) : (dropped[i] = true)
		end
	end
	kept = falses(length(regions))
	kept[places[.!dropped]] .= true
	kept
end

# --- The model ------------------------------------------------------------------------------------------------------

"""
	DocLayoutSegmenter

PaddlePaddle's PP-DocLayoutV4, the layout model of PaddleOCR-VL-1.8, as [`load_doclayout`](@ref) loads it: its
network (`network`), the kinds of region it finds (`labels`), PaddleX's settings it takes them with (`settings`, the
keywords of `load_doclayout`), the tensors it was read from (`tensors`), the file (`path`) and its checksum
(`sha256`), the metadata of the file (`metadata`, with, for a model fine-tuned by Seshat, where it comes from, as
`seshat`), and the tensors that serve only in training as fine-tuning left them, in place of the file's
(`training_tensors`: the heads of kinds and order of the decoder layers before the last, and the kinds of the
denoising queries).
"""
struct DocLayoutSegmenter <: AbstractSegmenter
	network::DocLayoutNetwork
	labels::Vector{String}
	settings::NamedTuple
	tensors::Vector{NamedTuple{(:name, :shape, :dtype, :count), Tuple{String, Vector{Int}, String, Int}}}
	path::String
	sha256::String
	metadata::Dict{String, String}
	training_tensors::Dict{String, Tensor}
end

Base.show(io::IO, model::DocLayoutSegmenter) =
	print(io, "DocLayoutSegmenter(", basename(dirname(model.path)), ", ", length(model.labels), " kinds of region)")

"""Whether `folder` holds PP-DocLayoutV4 as PaddlePaddle publishes it: its weights and its configuration."""
is_doclayout_folder(folder::AbstractString) = isfile(joinpath(folder, "model.safetensors")) &&
	isfile(joinpath(folder, "config.json")) && get(JSON.parsefile(joinpath(folder, "config.json")), "model_type", "") == "pp_doclayout_v4"

"""
	load_doclayout(folder; threshold = 0.5, layout_nms = false, layout_unclip_ratio = nothing,
		layout_merge_bboxes_mode = nothing, layout_shape_mode = "auto", filter_overlap_boxes = true,
		skip_order_labels = DOCLAYOUT_SKIP_ORDER) -> DocLayoutSegmenter

PaddlePaddle's PP-DocLayoutV4 in `folder`, as its safetensors repository holds it (as `model_path(:pp_doclayoutv4)`
gives it): its weights, `model.safetensors`, with the names of the Transformers port, its configuration,
`config.json`, and, when it is there, `preprocessor_config.json`, whose size Seshat checks. It finds the regions of a
page with [`analyse_layout`](@ref) and [`segment`](@ref) as PaddleOCR's layout detection finds them, with PaddleX's
settings, each as PaddleX names it (see `doclayout_regions`); by default PaddleX's own. `PADDLEOCR_VL_LAYOUT` holds
those of PaddleOCR-VL-1.8: `load_doclayout(folder; PADDLEOCR_VL_LAYOUT...)`.
"""
function load_doclayout(folder::AbstractString; threshold::Union{Real, AbstractDict} = 0.5, layout_nms::Bool = false,
		layout_unclip_ratio = nothing, layout_merge_bboxes_mode = nothing, layout_shape_mode::AbstractString = "auto",
		filter_overlap_boxes::Bool = true, skip_order_labels::AbstractVector{<:AbstractString} = DOCLAYOUT_SKIP_ORDER)
	is_doclayout_folder(folder) ||
		throw(ArgumentError("$(folder) does not hold model.safetensors and the config.json of PP-DocLayoutV4, as PaddlePaddle publishes it."))
	path = joinpath(folder, "model.safetensors")
	preprocessor = joinpath(folder, "preprocessor_config.json")
	if isfile(preprocessor)
		p = JSON.parsefile(preprocessor)
		size = get(p, "size", Dict("height" => 800, "width" => 800))
		(size["height"], size["width"]) == (800, 800) && all(==(0), get(p, "image_mean", [0])) && all(==(1), get(p, "image_std", [1])) ||
			error("$(preprocessor) prepares pages otherwise than at 800 by 800 pixels, from 0 to 1, as Seshat prepares them for PP-DocLayoutV4.")
	end
	layout_shape_mode in ("rect", "quad", "poly", "auto") ||
		throw(ArgumentError("layout_shape_mode is \"rect\", \"quad\", \"poly\" or \"auto\", not \"$(layout_shape_mode)\"."))
	bytes = read(path)
	metadata, tensors = read_safetensors(bytes, path)
	config = JSON.parsefile(joinpath(folder, "config.json"))
	network, listed = doclayout_network(tensors, config, path)
	labels = [String(config["id2label"][string(i)]) for i in 0:length(config["id2label"]) - 1]
	settings = (threshold = threshold, layout_nms = layout_nms, layout_unclip_ratio = layout_unclip_ratio,
		layout_merge_bboxes_mode = layout_merge_bboxes_mode, layout_shape_mode = String(layout_shape_mode),
		filter_overlap_boxes = filter_overlap_boxes, skip_order_labels = String.(skip_order_labels))
	DocLayoutSegmenter(network, labels, settings, listed, path, bytes2hex(SHA.sha256(bytes)), metadata, Dict{String, Tensor}())
end

segmentation_input(model::DocLayoutSegmenter, image::Array{UInt8, 3}) = (input = doclayout_input(image),)

network_output(model::DocLayoutSegmenter, prepared::NamedTuple; kwargs...) = doclayout_outputs(model.network, prepared.input)

"""
	analyse_layout(model::DocLayoutSegmenter, image; settings...) -> (; regions, geometry)

The regions of the page `image` (bands, width, height, as `read_image` reads it) that PP-DocLayoutV4 finds, as
PaddleOCR's layout detection finds them: a [`LayoutRegion`](@ref) for each, in reading order, those of the kinds
outside it among them, with no place; and the page's geometry as the model predicts it (`geometry`: `roll`, the
page's turn in degrees, from -180 to 180, a quarter turn and the tilt within it; `confidence`, the probability of that
quarter turn; `shear`, in degrees; `kx` and `ky`, its perspective along x and y), which [`page_correction`](@ref)
reads. The settings are those of `model`, each changed by a keyword of the same name (see `doclayout_regions`:
`layout_split_formula = true` splits the displayed formulas into their rows).
"""
function analyse_layout(model::DocLayoutSegmenter, image::Array{UInt8, 3}; settings...)
	output = network_output(model, segmentation_input(model, image))
	regions = doclayout_regions(output.logits, output.boxes, output.successor, output.relative, model.labels,
		size(image, 2), size(image, 3); image, merge(model.settings, values(settings))...)
	(regions = regions, geometry = output.geometry)
end

"""
The regions of the page `image` from the outputs `output` of PP-DocLayoutV4 (`network_output`), as
[`analyse_layout`](@ref) finds them, in reading order, each with its kind and its quadrilateral (its box when there
is none, `layout_shape_mode = "rect"`), in whole pixels of the page and cut to it. PP-DocLayoutV4 finds regions, not
lines, so there are none; the text direction does not change the regions.
"""
function segment_output(model::DocLayoutSegmenter, output::NamedTuple, prepared::NamedTuple, image::Array{UInt8, 3};
		path::AbstractString = "", text_direction::AbstractString = "horizontal-lr")
	width, height = size(image, 2), size(image, 3)
	found = doclayout_regions(output.logits, output.boxes, output.successor, output.relative, model.labels, width, height;
		model.settings...)
	regions = [Region("region_$(i)", r.label, region_outline(r, width, height)) for (i, r) in enumerate(found)]
	Segmentation(path, width, height, TextLine[], String[], regions, Vector{Int}[])
end

# --- The page's correction ------------------------------------------------------------------------------------------

"""
	page_homography(geometry, width, height; min_roll = 0.3, min_shear = 0.3, min_tilt = 0.005, max_tilt = 1.5)
		-> Union{Matrix{Float64}, Nothing}

The homography that straightens a page of `width` by `height` pixels by the geometry PP-DocLayoutV4 predicts for it
(`analyse_layout`), as PaddleX's `build_page_homography` makes it, from the page's pixels to those of the page
straightened, up to a shift and a scale: its perspective (`kx`, `ky`, weakened where it would fold the page), then its
roll, then its shear, each left out below its least value, the perspective also above `max_tilt`, all about the
centre of the square of 800 pixels the model saw the page as. `nothing` when there is nothing to straighten.
"""
function page_homography(geometry::NamedTuple, width::Int, height::Int; min_roll::Real = 0.3, min_shear::Real = 0.3,
		min_tilt::Real = 0.005, max_tilt::Real = 1.5)
	roll, shear, kx, ky = Float64(geometry.roll), Float64(geometry.shear), Float64(geometry.kx), Float64(geometry.ky)
	side = Float64(max(width, height))
	m = Matrix{Float64}(LinearAlgebra.I, 3, 3)
	if min_tilt <= max(abs(kx), abs(ky)) <= max_tilt
		half = 0.5 * (abs(kx) + abs(ky))
		if 1.0 - half < 0.15 && half > 1e-12
			s = (1.0 - 0.15) / half
			kx, ky = kx * s, ky * s
		end
		m = [1.0 0.0 0.0; 0.0 1.0 0.0; kx / side ky / side 1.0]
	end
	if abs(roll) >= min_roll
		c, s = cos(deg2rad(roll)), sin(deg2rad(roll))
		m = [c -s 0.0; s c 0.0; 0.0 0.0 1.0] * m
	end
	if abs(shear) >= min_shear
		m = [1.0 tan(deg2rad(shear)) 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0] * m
	end
	# numpy's allclose to the identity
	all(abs(m[i, j] - (i == j)) <= 1e-8 + 1e-5 * (i == j) for i in 1:3, j in 1:3) && return nothing
	# a turn by an odd number of quarters swaps the width and the height of the page straightened
	out_width, out_height = isodd(mod(round(Int, roll / 90), 2)) ? (height, width) : (width, height)
	squash_in = [side / width 0.0 0.0; 0.0 side / height 0.0; 0.0 0.0 1.0]
	squash_out = [side / out_width 0.0 0.0; 0.0 side / out_height 0.0; 0.0 0.0 1.0]
	centre = [1.0 0.0 -side / 2; 0.0 1.0 -side / 2; 0.0 0.0 1.0]
	(((inv(squash_out) * inv(centre)) * m) * centre) * squash_in
end

"""
	page_correction(geometry, width, height; conf_thresh = 0.9, min_roll = 2.0, min_shear = 2.0, min_keystone = 2.0)
		-> Union{NamedTuple, Nothing}

How PaddleX would straighten a page of `width` by `height` pixels by the geometry PP-DocLayoutV4 predicts for it
(`analyse_layout`), as its `plan_page_correction` decides for PaddleOCR-VL's `use_layout_deform`: nothing when the
model is less sure of the page's quarter turn than `conf_thresh`; the full homography (`page_homography`, every
value as predicted) when the tilt within the quarter turn, the shear or the perspective (the angle by which it turns
the page's edges) reaches its least value, in degrees; else a turn by quarters alone, `quarter_turns` (1 to 3, each
a quarter turn to the left, as numpy's `rot90`) to straighten it; else nothing. Gives `(homography, quarter_turns)`,
one of them set, or `nothing`.
"""
function page_correction(geometry::NamedTuple, width::Int, height::Int; conf_thresh::Real = 0.9, min_roll::Real = 2.0,
		min_shear::Real = 2.0, min_keystone::Real = 2.0)
	roll, confidence, shear, kx, ky = (Float64(getfield(geometry, k)) for k in (:roll, :confidence, :shear, :kx, :ky))
	all(isfinite, (roll, confidence, shear, kx, ky)) || return nothing
	confidence < conf_thresh && return nothing
	turns = round(Int, roll / 90)
	quarter, residual = mod(turns, 4), roll - 90.0 * turns
	keystone = rad2deg(max(atan(abs(kx) * height / (2.0 * width)), atan(abs(ky) * width / (2.0 * height))))
	if abs(residual) >= min_roll || abs(shear) >= min_shear || keystone >= min_keystone
		homography = page_homography(geometry, width, height; min_roll = 0.0, min_shear = 0.0, min_tilt = 0.0)
		homography === nothing || return (homography = homography, quarter_turns = 0)
	end
	quarter != 0 && return (homography = nothing, quarter_turns = mod(-quarter, 4))
	nothing
end

# --- What Seshat tells of PP-DocLayoutV4: its parts, tensors, settings and checks, as of the other segmentation models
# (summary.jl, checks.jl)

"""The configuration of PP-DocLayoutV4 `model`, the `config.json` of its folder."""
doclayout_config(model::DocLayoutSegmenter) = JSON.parsefile(joinpath(dirname(model.path), "config.json"))

weight_tensors(model::DocLayoutSegmenter) = copy(model.tensors)

"""
The parts of the network of PP-DocLayoutV4 `model`, in order, each with what it is, its weights and its output (its
channels and how many times smaller than the square of 800 pixels it is), for `write_model_summary` and the checks:
the stem and the four stages of HGNetV2, the hybrid encoder (its projections, its attention on the coarsest scale, its
paths down and up the scales), the selection of the queries, the six layers of the decoder, the heads of kinds, order
and geometry, the tensors that serve only in training, and PaddleX's post-processing.
"""
function doclayout_layers(model::DocLayoutSegmenter)
	config = doclayout_config(model)
	count(prefixes...) = sum(t -> t.count, (t for t in model.tensors if any(p -> startswith(t.name, p), prefixes)); init = 0)
	output(divisor, channels) = Dict{String, Any}("height" => 800 ÷ divisor, "channels" => channels, "width_divisor" => divisor)
	backbone = config["backbone_config"]
	d = Int(config["hidden_size"])
	layer(kind, name, weights, out; more...) = Dict{String, Any}("kind" => kind, "name" => name, "weights" => weights, "output" => out, (String(k) => v for (k, v) in more)...)
	layers = Dict{String, Any}[]
	push!(layers, layer("stem", "stem", count("model.backbone.model.embedder."), output(4, Int(backbone["stem_channels"][3]))))
	divisor = 4
	for s in eachindex(backbone["stage_out_channels"])
		Bool(backbone["stage_downsample"][s]) && (divisor *= Int(backbone["stage_downsample_strides"][s]))
		push!(layers, layer("hgnet stage", "stage$(s)", count("model.backbone.model.encoder.stages.$(s - 1)."),
			output(divisor, Int(backbone["stage_out_channels"][s])); blocks = Int(backbone["stage_num_blocks"][s]),
			layers = Int(backbone["stage_numb_of_layers"][s]), kernel = Int(backbone["stage_kernel_size"][s]),
			light = Bool(backbone["stage_light_block"][s])))
	end
	push!(layers, layer("projection", "encoder_input", count("model.encoder_input_proj."), output(8, d); scales = 3))
	push!(layers, layer("aifi", "aifi", count("model.encoder.encoder."), output(32, d); heads = Int(config["encoder_attention_heads"]),
		ffn = Int(config["encoder_ffn_dim"])))
	push!(layers, layer("fpn", "fpn", count("model.encoder.lateral_convs.", "model.encoder.fpn_blocks."), output(8, d)))
	push!(layers, layer("pan", "pan", count("model.encoder.downsample_convs.", "model.encoder.pan_blocks."), output(8, d)))
	push!(layers, layer("query selection", "queries", count("model.decoder_input_proj.", "model.enc_output.", "model.enc_score_head.",
		"model.enc_bbox_head.", "model.decoder.query_pos_head."), Dict{String, Any}("queries" => Int(config["num_queries"]), "channels" => d)))
	for l in 1:Int(config["decoder_layers"])
		push!(layers, layer("decoder layer", "decoder$(l)", count("model.decoder.layers.$(l - 1).", "model.decoder.bbox_embed.$(l - 1)."),
			Dict{String, Any}("queries" => Int(config["num_queries"]), "channels" => d); heads = Int(config["decoder_attention_heads"]),
			points = Int(config["decoder_n_points"])))
	end
	last = Int(config["decoder_layers"]) - 1
	push!(layers, layer("class head", "classes", count("model.decoder.class_embed.$(last)."), Dict{String, Any}("classes" => length(model.labels))))
	push!(layers, layer("order head", "successor", count("model.decoder_roor_order_head.$(last).", "model.decoder_roor_global_pointer."),
		Dict{String, Any}("pairs" => Int(config["num_queries"]))))
	push!(layers, layer("order head", "relative", count("model.decoder_order_head.$(last).", "model.decoder_global_pointer.", "model.s2r_fusion."),
		Dict{String, Any}("pairs" => Int(config["num_queries"]))))
	push!(layers, layer("geometry head", "geometry", count("model.deform_head."), Dict{String, Any}("values" => 5)))
	training = sum(t -> t.count, (t for t in model.tensors if occursin("denoising", t.name) ||
		any(h -> occursin(Regex("^model\\.$(h)\\.(\\d+)\\."), t.name) && parse(Int, match(Regex("^model\\.$(h)\\.(\\d+)\\."), t.name)[1]) != last,
			("decoder\\.class_embed", "decoder_order_head", "decoder_roor_order_head"))); init = 0)
	push!(layers, layer("training only", "training", training, nothing))
	push!(layers, layer("post-processing", "post-processing", 0, nothing; settings = Dict{String, Any}(String(k) => v for (k, v) in pairs(model.settings))))
	layers
end

# The settings of PP-DocLayoutV4 worth reading: how a page is scaled, and how PaddleX takes its regions
metadata_entries(model::DocLayoutSegmenter) = Pair{String, Any}["model_type" => "PP-DocLayoutV4",
	"scaling" => "the page scaled to 800 by 800 pixels by OpenCV's bicubic resize, in colour, from 0 to 1",
	"queries" => model.network.queries,
	(String(k == :threshold ? :layout_threshold : k) => v for (k, v) in pairs(model.settings))...]

model_vgsl(model::DocLayoutSegmenter) = nothing
model_architecture(model::DocLayoutSegmenter) = "PP-DocLayoutV4"
record_metadata(model::DocLayoutSegmenter) =
	haskey(model.metadata, "seshat") ? Dict{String, Any}("seshat" => model.metadata["seshat"]) : Dict{String, Any}()
segmenter_topline(model::DocLayoutSegmenter) = nothing
segmenter_kinds(model::DocLayoutSegmenter) = join(sort(model.labels), ", ")

function model_summary(model::DocLayoutSegmenter, name::AbstractString)
	Dict("name" => name, "model_type" => "segmentation", "vgsl" => nothing, "architecture" => model_architecture(model),
		"input" => Dict("height" => 800, "channels" => 3, "side" => 800), "layers" => doclayout_layers(model),
		"weights" => sum(t -> t.count, model.tensors; init = 0),
		"classes" => [Dict("group" => "regions", "name" => label, "channel" => i - 1) for (i, label) in enumerate(model.labels)],
		"topline" => nothing, "bounding_regions" => String[], "lines" => nothing, "regions" => "quadrilaterals",
		"metadata" => metadata_summary(model), "tensors" => tensors_summary(model))
end

"""
	write_model_summary(path, model::DocLayoutSegmenter; name = "", code = "", checks = nothing, source = nothing) -> path

Write to `path` a JSON description of PP-DocLayoutV4 `model`, as of a segmentation model in Kraken's format:
`architecture`, `PP-DocLayoutV4`, in place of a VGSL specification, the parts of its network in `layers`, its input,
a page scaled to 800 by 800 pixels, its 25 kinds of region in the group `regions`, `regions`, `"quadrilaterals"`, as it
finds each region as a quadrilateral, and no `lines`; its settings; and its tensors, with the names of the
Transformers port.
"""
function write_model_summary(path::AbstractString, model::DocLayoutSegmenter; name::AbstractString = "", code::AbstractString = "", checks = nothing,
		source::Union{Nothing, AbstractString} = nothing)
	summary = model_summary(model, name)
	summary["record"] = model_record(model; name, code, source, weights = summary["weights"])
	checks === nothing || (summary["checks"] = checks_summary(checks))
	write(path, JSON.json(summary))
	path
end

"""
	check_model(model::DocLayoutSegmenter; source = nothing) -> NamedTuple

The checks of PP-DocLayoutV4 `model`, as [`check_model`](@ref) gives them for a model of Kraken's format: with
`source`, the folder or safetensors file it was loaded from, its tensors, by name, against those its network read,
each at the shape its configuration (`config.json`) implies, those that serve only in training among them, a tensor
of the file not read or one read and not in the file failing; and its kinds of region, those of its configuration,
against the outputs of its head of kinds.
"""
function check_model(model::DocLayoutSegmenter; source::Union{AbstractString, Nothing} = nothing)
	rows = source === nothing ? Any[] : Any[tensor_check_rows(model.tensors, source)...]
	outputs = length(model.network.classes.bias)
	(architecture = rows, architecture_matches = all(row -> row.matches, rows), outputs = outputs, normalisation = nothing,
		coverage = nothing, metadata = metadata_entries(model), source = source === nothing ? nothing : String(source),
		same_file = false, expected_layers = doclayout_layers(model), expected_input = (height = 800, channels = 3),
		network = "the network of PP-DocLayoutV4", unit = "tensor", task = "segmentation",
		output_kind = "scores of its head of kinds", classes = length(model.labels), classes_match = length(model.labels) == outputs)
end

function check_model(model::DocLayoutSegmenter, vgsl::AbstractString; source::Union{AbstractString, Nothing} = nothing,
		architecture::Union{AbstractString, Nothing} = nothing)
	isempty(strip(vgsl)) || throw(ArgumentError("PP-DocLayoutV4 has no VGSL specification to check its weights against."))
	check_model(model; source)
end

"""
The architecture of PP-DocLayoutV4 in `folder`, as [`model_specification`](@ref) gives it, read from its
configuration without its weights: a segmentation model of the architecture `"PP-DocLayoutV4"`, with no VGSL
specification, a page scaled to a square of 800 pixels (its `height` and `side`) in colour, its kinds of region in the
group `"regions"`, each with the number of its score in the head of kinds, and PaddleX's default settings
[`load_doclayout`](@ref) takes them with.
"""
function doclayout_specification(folder::AbstractString)
	config = JSON.parsefile(joinpath(folder, "config.json"))
	labels = [String(config["id2label"][string(i)]) for i in 0:length(config["id2label"]) - 1]
	(task = "segmentation", architecture = "PP-DocLayoutV4", vgsl = "", height = 800, channels = 3, layers = vgsl_layer.(SubString{String}[]),
		alphabet = String[], normalisation = nothing, classes = Dict("regions" => sort(labels)),
		class_mapping = Dict("regions" => Dict(label => i - 1 for (i, label) in enumerate(labels))), topline = nothing,
		bounding_regions = String[], widths = Int[], side = 800, queries = Int(config["num_queries"]), threshold = 0.5,
		skip_order_labels = DOCLAYOUT_SKIP_ORDER)
end
