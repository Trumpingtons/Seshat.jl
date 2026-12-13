# Ported in part from pycocotools (github.com/cocodataset/cocoapi at 8c9bcc3: PythonAPI/pycocotools/cocoeval.py and
# common/maskApi.c), Copyright Piotr Dollar and Tsung-Yi Lin, BSD 2-Clause License: see NOTICE.md.
# How well PP-DocLayoutV4 finds the regions of pages whose regions are known: the mean average precision of its boxes,
# as PaddleDetection measures its layout models with pycocotools' COCOeval (the boxes of the 300 best pairs of query and
# kind, at overlaps of 0.50 to 0.95), and the order of the regions it finds against their reading order.

"""
`n` values from `start` to `stop` as numpy's `linspace` computes them, to the last bit: each `k * step + start`, `step`
the difference over `n - 1`, and the last `stop` itself.
"""
numpy_linspace(start::Float64, stop::Float64, n::Int) = [k == n - 1 ? stop : k * ((stop - start) / (n - 1)) + start for k in 0:n - 1]

"""The overlaps (intersection over union) of COCOeval's mean average precision, 0.50 to 0.95."""
const COCO_IOU_THRESHOLDS = numpy_linspace(0.5, 0.95, 10)

"""The recalls at which COCOeval takes the precision, 0 to 1 by 0.01."""
const COCO_RECALL_THRESHOLDS = numpy_linspace(0.0, 1.0, 101)

"""The overlap (intersection over union) of the boxes `a` and `b`, each `(x, y, width, height)`, as pycocotools' `bbIou`."""
function box_iou(a::NTuple{4, Float64}, b::NTuple{4, Float64})
	w = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
	w <= 0 && return 0.0
	h = min(a[2] + a[4], b[2] + b[4]) - max(a[2], b[2])
	h <= 0 && return 0.0
	shared = w * h
	shared / (a[3] * a[4] + b[3] * b[4] - shared)
end

"""
	coco_map(detections, truths, kinds; max_detections = 100) -> NamedTuple

The mean average precision of the boxes `detections` against the boxes `truths`, as pycocotools' COCOeval measures it
with its defaults for boxes: `detections` and `truths` hold, for each page, its boxes found, each `(kind, score, box)`,
and its boxes known, each `(kind, box)`, a box `(x, y, width, height)` and a kind among the `kinds` kinds, from 0. On
each page and for each kind, the boxes found sorted by score, at most `max_detections` of them, each matched to the box
known of the same kind it overlaps most among those not yet matched, if by at least the threshold, at each of the ten
thresholds from 0.50 to 0.95; for each kind and threshold, the precision at each recall from 0 to 1 by 0.01 (the
highest at that recall or above) over all the pages. Gives `map`, the mean of these precisions over the thresholds,
recalls and kinds that have a box known; `map50`, at the threshold 0.50 alone; and `kinds`, the mean for each kind, or
`nothing` for a kind no page has.
"""
function coco_map(detections::AbstractVector, truths::AbstractVector, kinds::Int; max_detections::Int = 100)
	length(detections) == length(truths) || throw(ArgumentError("detections and truths are of the same pages."))
	T, R = length(COCO_IOU_THRESHOLDS), length(COCO_RECALL_THRESHOLDS)
	precision = fill(-1.0, T, R, kinds)
	for k in 0:kinds - 1
		scores = Float64[]
		matched = BitMatrix[]
		known = 0
		for (found, truth) in zip(detections, truths)
			gt = [Float64.(b) for (c, b) in truth if c == k]
			dt = [(Float64(s), Float64.(b)) for (c, s, b) in found if c == k]
			isempty(gt) && isempty(dt) && continue
			# the highest scores first, equal scores in the order given, as numpy's mergesort keeps them
			dt = dt[sortperm(first.(dt); rev = true)][1:min(end, max_detections)]
			known += length(gt)
			m = falses(T, length(dt))
			for (t, threshold) in enumerate(COCO_IOU_THRESHOLDS)
				taken = falses(length(gt))
				for (d, (_, box)) in enumerate(dt)
					best, chosen = min(threshold, 1 - 1e-10), 0
					for (g, truth_box) in enumerate(gt)
						taken[g] && continue
						iou = box_iou(box, truth_box)
						iou < best && continue
						best, chosen = iou, g
					end
					chosen == 0 && continue
					taken[chosen] = true
					m[t, d] = true
				end
			end
			append!(scores, first.(dt))
			push!(matched, m)
		end
		known == 0 && continue
		n = length(scores)
		# the matches of all the pages, threshold by threshold, in the order of the scores
		all_matches = reduce(hcat, matched; init = falses(T, 0))[:, sortperm(scores; rev = true)]
		for t in 1:T
			tp = cumsum(all_matches[t, :])
			fp = cumsum(.!all_matches[t, :])
			recall = tp ./ known
			prec = tp ./ (tp .+ fp .+ eps(1.0))
			for i in n:-1:2
				prec[i] > prec[i - 1] && (prec[i - 1] = prec[i])
			end
			q = zeros(R)
			for (r, threshold) in enumerate(COCO_RECALL_THRESHOLDS)
				i = searchsortedfirst(recall, threshold)
				i > n && break
				q[r] = prec[i]
			end
			precision[t, :, k + 1] = q
		end
	end
	mean_of(p) = (kept = filter(>(-1), vec(p)); isempty(kept) ? nothing : sum(kept) / length(kept))
	(map = mean_of(precision), map50 = mean_of(precision[1, :, :]),
		kinds = [mean_of(precision[:, :, k]) for k in 1:kinds])
end

"""
The boxes PP-DocLayoutV4 finds on a page of `width` by `height` pixels from its outputs `logits` and `boxes`, as
PaddleDetection scores them: the best pairs of query and kind, as many as there are queries
([`doclayout_candidates`](@ref)), each `(kind, score, box)`, the box around its quadrilateral, `(x, y, width, height)`.
"""
function layout_detections(logits::AbstractMatrix{Float32}, boxes::AbstractMatrix{Float32}, width::Int, height::Int)
	c = doclayout_candidates(logits, boxes, width, height)
	map(eachindex(c.class)) do n
		xs, ys = c.quad[1:2:8, n], c.quad[2:2:8, n]
		x, y = Float64(minimum(xs)), Float64(minimum(ys))
		(c.class[n], c.score[n], (x, y, Float64(maximum(xs)) - x, Float64(maximum(ys)) - y))
	end
end

"""The corners of the quadrilateral of the `j`th region of `page`, in pixels, from the top left clockwise."""
function layout_page_corners(page::LayoutPage, j::Int)
	q = page.quad[:, j]
	[((Float64(q[1]) + Float64(q[2k + 1]) - 0.5) * page.width, (Float64(q[2]) + Float64(q[2k + 2]) - 0.5) * page.height) for k in 1:4]
end

"""The boxes of the regions of `page`, each `(kind, box)`, the box around its quadrilateral, `(x, y, width, height)`."""
function layout_truths(page::LayoutPage)
	map(eachindex(page.class)) do j
		corners = layout_page_corners(page, j)
		x, y = minimum(first, corners), minimum(last, corners)
		(page.class[j], (x, y, maximum(first, corners) - x, maximum(last, corners) - y))
	end
end

"""
	layout_map(model, pages) -> NamedTuple

The mean average precision of the layout analysis model `model` (PP-DocLayoutV4) on the pages `pages`
([`LayoutPage`](@ref)s, as [`layout_pages`](@ref) reads them), as PaddleDetection measures it ([`coco_map`](@ref)):
`map`, at overlaps of 0.50 to 0.95; `map50`, at 0.50; and `kinds`, for each of the pages' kinds, by name.
"""
function layout_map(model::DocLayoutSegmenter, pages::AbstractVector{LayoutPage}, labels::Vector{String} = model.labels)
	detections = map(pages) do page
		output = doclayout_outputs(model.network, doclayout_input(read_image(page.image)))
		layout_detections(output.logits, output.boxes, page.width, page.height)
	end
	layout_map_of(detections, pages, labels)
end

"""The mean average precision of `detections`, the boxes found on each of the pages `pages`, of the kinds `labels`."""
function layout_map_of(detections, pages::AbstractVector{LayoutPage}, labels::Vector{String})
	m = coco_map(detections, layout_truths.(pages), length(labels))
	(map = m.map, map50 = m.map50, kinds = Dict(labels[k] => m.kinds[k] for k in eachindex(labels) if m.kinds[k] !== nothing))
end

"""The outline of the corners `corners` (x and y in pixels) as a valid polygon, or `nothing` when it has no area."""
function corners_polygon(corners)
	ring = [[Float64(x), Float64(y)] for (x, y) in corners]
	push!(ring, ring[1])
	length(unique(ring)) < 3 && return nothing
	polygon = LibGEOS.Polygon([ring])
	LibGEOS.isValid(polygon) || (polygon = LibGEOS.buffer(polygon, 0))
	LibGEOS.area(polygon) > 0 ? polygon : nothing
end

"""The outline of the region `region`: its quadrilateral, or its box when it has none."""
function region_polygon(region::LayoutRegion)
	region.quad !== nothing && return corners_polygon(region.quad)
	x1, y1, x2, y2 = region.box
	corners_polygon([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])
end

"""
	reading_order_distance(found::AbstractVector{<:AbstractVector{LayoutRegion}}, truth::AbstractVector{LayoutPage};
		threshold = 0.5, left_out = ()) -> NamedTuple

The order of the regions found on each page, `found` (for each page of `truth`, the regions [`analyse_layout`](@ref)
finds, in their reading order), against the reading order of its regions, `truth` ([`LayoutPage`](@ref)s, as
[`layout_pages`](@ref) reads them), as the lines' (OmniDocBench's Reading Order Edit): each region in the reading order
matched with a region found in the reading order by their outlines (intersection over union at least `threshold`, the
best pairs first); the numbers of the regions in their reading order, and those of the regions matched in the order
found; and the edit distance between the two lists, divided by the length of the longer, from 0 (the same order, every
region found) to 1. A region not matched counts as an edit; the regions outside the reading order, on either side, are
left out, and so are the regions of `truth` of the kinds `left_out` (their classes, from 0), which the model leaves out
of its reading order, as PaddleX leaves out those of its `skip_order_labels`. Gives `pages`, for each page its `name`
and `distance`, and `distance`, the mean of the pages'.
"""
function reading_order_distance(found::AbstractVector{<:AbstractVector{LayoutRegion}}, truth::AbstractVector{LayoutPage};
		threshold::Real = 0.5, left_out = ())
	length(found) == length(truth) || throw(ArgumentError("found holds the regions of each page of truth."))
	pages = NamedTuple{(:name, :distance), Tuple{String, Float64}}[]
	for (regions, page) in zip(found, truth)
		in_order = sort(filter(j -> page.order[j] >= 0 && !(page.class[j] in left_out), eachindex(page.order)); by = j -> page.order[j])
		truth_polygons = filter(!isnothing, [corners_polygon(layout_page_corners(page, j)) for j in in_order])
		isempty(truth_polygons) && continue
		ordered = sort(filter(r -> r.order !== nothing, regions); by = r -> r.order)
		found_polygons = filter(!isnothing, region_polygon.(ordered))
		push!(pages, (name = basename(page.image), distance = order_edit_distance(truth_polygons, found_polygons, threshold)))
	end
	(pages = pages, distance = isempty(pages) ? nothing : sum(p -> p.distance, pages) / length(pages))
end
