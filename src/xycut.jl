# Ported from NDLkotenOCR-Lite (github.com/ndl-lab/ndlkotenocr-lite at 0f80dce: src/reading_order/xy_cut/block_xy_cut.py,
# src/reading_order/xy_cut/eval.py and src/reading_order/order/reorder.py), Copyright 2023 the National Diet Library,
# CC BY 4.0, changed in being written in Julia: see NOTICE.md.
#
# The reading order of the lines of a page as the National Diet Library's OCR finds it: the lines' boxes drawn on a
# coarse grid, the grid cut recursively across its widest empty or emptiest band (an XY-cut), each line given to the
# block it overlaps most, the lines of each block ordered from the right in columns when most of them are vertical,
# else from the top in rows, and the blocks of a cut across the page taken from the right when their lines are
# vertical; then a line dropped that overlaps the one before it by more than 90% of the smaller.

"""A block of the XY-cut of a page: its box (`x0`, `y0`, `x1`, `y1`, on the grid), the blocks it was cut into, the lines given to it, and how many of them, and of them vertical, it and its blocks hold."""
mutable struct XYBlock
	x0::Int
	y0::Int
	x1::Int
	y1::Int
	children::Vector{XYBlock}
	lines::Vector{Int}
	count::Int
	vertical::Int
end

XYBlock(x0, y0, x1, y1) = XYBlock(x0, y0, x1, y1, XYBlock[], Int[], 0, 0)

xy_box(b::XYBlock) = (b.x0, b.y0, b.x1, b.y1)

"""NumPy's floor division of two `Float64`s (`npy_divmod`), which can differ from `floor(a / b)` by one."""
function numpy_floordiv(a::Float64, b::Float64)
	mod = rem(a, b)
	div = (a - mod) / b
	if mod != 0 && ((b < 0) != (mod < 0))
		div -= 1.0
	end
	div == 0 && return copysign(0.0, a / b)
	f = floor(div)
	div - f > 0.5 ? f + 1.0 : f
end

"""
The boxes `boxes` (rows (x0, y0, x1, y1)) on a grid of `grid` cells along the shorter side of the box around them all,
as `normalize_bboxes` draws them: each box at least as wide and high as nothing, moved to the grid's corner and scaled
down by NumPy's floor division, none below 0.
"""
function xy_grid(boxes::Matrix{Int}, grid::Float64)
	b = copy(boxes)
	b[:, 3] .= max.(b[:, 1], b[:, 3])
	b[:, 4] .= max.(b[:, 2], b[:, 4])
	x_min, y_min = minimum(b[:, 1]), minimum(b[:, 2])
	w_page, h_page = maximum(b[:, 3]) - x_min, maximum(b[:, 4]) - y_min
	w_page, h_page = max(w_page, 1), max(h_page, 1)
	x_grid = w_page < h_page ? grid : grid * (w_page / h_page)
	y_grid = h_page < w_page ? grid : grid * (h_page / w_page)
	scale(v, low, g, span) = trunc(Int, numpy_floordiv(Float64(v - low) * g, Float64(span)))
	for i in axes(b, 1)
		b[i, 1] = scale(b[i, 1], x_min, x_grid, w_page)
		b[i, 2] = scale(b[i, 2], y_min, y_grid, h_page)
		b[i, 3] = scale(b[i, 3], x_min, x_grid, w_page)
		b[i, 4] = scale(b[i, 4], y_min, y_grid, h_page)
	end
	max.(b, 0)
end

"""
The longest run of the smallest value of `hist`, its start and end (from 0, the end after it), and how empty it is,
less the smallest value over the largest (`calc_min_span`); for a histogram of one value, that value.
"""
function min_span(hist::Vector{Int})
	length(hist) == 1 && return 0, 1, Float64(hist[1])
	low, high = extrema(hist)
	starts, ends = Int[], Int[]
	previous = false
	for (i, v) in enumerate(hist)
		now = v == low
		now && !previous && push!(starts, i - 1)
		!now && previous && push!(ends, i - 1)
		previous = now
	end
	previous && push!(ends, length(hist))
	k = argmax(ends .- starts)
	starts[k], ends[k], high > 0 ? -low / high : 0.0
end

"""The block of `table` (rows y, columns x, 1 where a line is) `block`, cut across its longest empty or emptiest band, and each of its parts again (`block_xy_cut`)."""
function xy_cut!(table::Matrix{Int}, block::XYBlock)
	x0, y0, x1, y1 = xy_box(block)
	part = view(table, y0 + 1:y1, x0 + 1:x1)
	x_beg, x_end, x_val = min_span(vec(sum(part; dims = 1)))
	y_beg, y_end, y_val = min_span(vec(sum(part; dims = 2)))
	x_beg += x0; x_end += x0; y_beg += y0; y_end += y0
	(x0, x1, y0, y1) == (x_beg, x_end, y_beg, y_end) && return
	across = y_val < x_val ? true : x_val < y_val ? false : !((x_end - x_beg) < (y_end - y_beg))
	function split(a0, b0, a1, b1)
		(a0 < a1 && b0 < b1) || return
		(a0, b0, a1, b1) == xy_box(block) && return
		child = XYBlock(a0, b0, a1, b1)
		push!(block.children, child)
		xy_cut!(table, child)
	end
	if across
		split(x0, y0, x_beg, y1); split(x_beg, y0, x_end, y1); split(x_end, y0, x1, y1)
	else
		split(x0, y0, x1, y_beg); split(x0, y_beg, x1, y_end); split(x0, y_end, x1, y1)
	end
end

"""The blocks of the XY-cut that were not cut, in the order of a depth-first walk."""
function xy_leaves!(leaves::Vector{XYBlock}, block::XYBlock)
	isempty(block.children) && push!(leaves, block)
	foreach(c -> xy_leaves!(leaves, c), block.children)
	leaves
end

"""
How much the box `box` and the block `leaf` overlap, as `calc_iou` of NDLkotenOCR-Lite computes it, with a union of its
own (each area from one box's far corner to the other's near one), `NaN` for 0 over 0.
"""
function xy_overlap(box, leaf)
	ix0, iy0, ix1, iy1 = max(box[1], leaf[1]), max(box[2], leaf[2]), min(box[3], leaf[3]), min(box[4], leaf[4])
	inter = max(0, ix1 - ix0 + 1) * max(0, iy1 - iy0 + 1)
	box_area = (box[3] - leaf[1] + 1) * (box[4] - leaf[2] + 1)
	leaf_area = (leaf[3] - box[1] + 1) * (leaf[4] - box[2] + 1)
	Float64(inter) / Float64(box_area + leaf_area - inter)
end

"""The lines of `block` and its blocks put in order (`sort_nodes`), and how many lines, and vertical lines, they hold."""
function xy_sort!(block::XYBlock, boxes::Matrix{Int})
	if !isempty(block.lines)
		w = boxes[block.lines, 3] .- boxes[block.lines, 1]
		h = boxes[block.lines, 4] .- boxes[block.lines, 2]
		block.count = length(block.lines)
		block.vertical = count(w .< h)
		if block.count > 1
			x0, y0 = boxes[block.lines, 1], boxes[block.lines, 2]
			vertical = block.count < 2block.vertical
			order = sortperm(collect(eachindex(block.lines)); by = i -> vertical ? (-x0[i], y0[i]) : (y0[i], x0[i]), alg = Base.Sort.DEFAULT_STABLE)
			block.lines = block.lines[order]
		end
	else
		for child in block.children
			n, v = xy_sort!(child, boxes)
			block.count += n
			block.vertical += v
		end
		across = all(c -> (c.y0, c.y1) == (block.y0, block.y1), block.children)
		across && block.count < 2block.vertical && reverse!(block.children)
	end
	block.count, block.vertical
end

"""The rank of each line in the reading order of the XY-cut (`get_ranking`), from 0."""
function xy_ranks!(ranks::Vector{Int}, block::XYBlock, rank::Int = 0)
	for i in block.lines
		ranks[i] = rank
		rank += 1
	end
	for child in block.children
		rank = xy_ranks!(ranks, child, rank)
	end
	rank
end

"""
	xy_cut_order(boxes) -> Vector{Int}

The rank of each of the lines `boxes` (rows (x0, y0, x1, y1), in pixels) in the reading order of NDLkotenOCR-Lite's
XY-cut (`solve`), from 0: the boxes on a grid of 100 √n cells along its shorter side, the grid cut recursively, each line
given to the block it overlaps most, and the lines and blocks ordered.
"""
function xy_cut_order(boxes::Matrix{Int})
	n = size(boxes, 1)
	n == 0 && return Int[]
	grid = xy_grid(boxes, 100 * sqrt(n))
	table = zeros(Int, maximum(grid[:, 4]) + 1, maximum(grid[:, 3]) + 1)
	for i in 1:n
		table[grid[i, 2] + 1:grid[i, 4], grid[i, 1] + 1:grid[i, 3]] .= 1
	end
	root = XYBlock(0, 0, size(table, 2), size(table, 1))
	xy_cut!(table, root)
	leaves = xy_leaves!(XYBlock[], root)
	for i in 1:n
		overlaps = [xy_overlap(view(grid, i, :), xy_box(leaf)) for leaf in leaves]
		valid = findall(!isnan, overlaps)
		j = isempty(valid) ? 1 : valid[argmax(overlaps[valid])]
		push!(leaves[j].lines, i)
	end
	xy_sort!(root, grid)
	ranks = fill(-1, n)
	xy_ranks!(ranks, root)
	ranks
end

"""
	ndl_reading_order(boxes, scores) -> Vector{Int}

The lines `boxes` (rows (x0, y0, x1, y1), in pixels, as integers), with their `scores`, in NDLkotenOCR-Lite's reading
order: by their ranks in the XY-cut (`xy_cut_order`), then each line that overlaps the line kept before it by more than
90% of the smaller's area dropped, the one of the lower score, rounded to three decimals as NDLkotenOCR-Lite writes it,
or the later of two of the same (`remove_dup`); the indices of the lines kept, in order.
"""
function ndl_reading_order(boxes::Matrix{Int}, scores::AbstractVector{<:Real})
	ranks = xy_cut_order(boxes)
	order = sortperm(ranks; alg = Base.Sort.DEFAULT_STABLE)
	conf = [parse(Float64, @sprintf("%.3f", Float64(s))) for s in scores]
	kept = Int[]
	for i in order
		if !isempty(kept)
			a, b = view(boxes, kept[end], :), view(boxes, i, :)
			area_a, area_b = Float64((a[3] - a[1]) * (a[4] - a[2])), Float64((b[3] - b[1]) * (b[4] - b[2]))
			inter = Float64(max(0, min(a[3], b[3]) - max(a[1], b[1])) * max(0, min(a[4], b[4]) - max(a[2], b[2])))
			if inter / min(area_a, area_b) > 0.9
				conf[kept[end]] >= conf[i] && continue
				kept[end] = i
				continue
			end
		end
		push!(kept, i)
	end
	kept
end
