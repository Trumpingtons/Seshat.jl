# Ported from PaddleX 3.8 (paddlex/inference/models/layout_analysis/formula_split.py and processors.py), Copyright
# PaddlePaddle Authors, Apache License 2.0, and from NumPy 2.3 (numpy/lib/_function_base_impl.py: percentile, median,
# interp and linspace), Copyright NumPy Developers, BSD 3-Clause License: see NOTICE.md.
#
# PaddleX's splitting of displayed formulas (`layout_split_formula`), off by default: a region PP-DocLayoutV4 marks as
# a displayed formula is cut out of the page, straightened, and split into its rows of ink where they stand apart. It
# finds rows of ink, not the bounds of equations: a gap shared by a tall delimiter or crossed by a fraction is not cut,
# and a region whose ink is ambiguous or dense is left whole. When the rows lean or curve, as on the page of a bound
# book, they are straightened before their gaps are sought, if that opens the gaps. Where the model has also found the
# rows themselves as displayed formulas, which the containment of PaddleX's post-processing drops, those regions are
# taken, with their own scores, if the image bears them out; and a formula number beside a row that is split off
# follows that row in the reading order.

# --- numpy ----------------------------------------------------------------------------------------------------------

"""The `q`th percentile of `values`, as numpy's `percentile` finds it (linear): between the two values around it, from the nearer end."""
function numpy_percentile(values::AbstractVector{<:Real}, q::Real)
	s = sort(Float64.(values))
	n = length(s)
	quantile = q / 100
	index = n * quantile + (1 + quantile * (1 - 1 - 1)) - 1
	previous = clamp(floor(Int, index), 0, n - 1)
	next = min(previous + 1, n - 1)
	t = index - previous
	a, b = s[previous + 1], s[next + 1]
	t >= 0.5 ? b - (b - a) * (1 - t) : a + (b - a) * t
end

"""The median of `values`, as numpy's `median` finds it: the middle value, or the mean of the middle two."""
function numpy_median(values::AbstractVector{<:Real})
	s = sort(Float64.(values))
	n = length(s)
	isodd(n) ? s[n ÷ 2 + 1] : (s[n ÷ 2] + s[n ÷ 2 + 1]) / 2
end

"""The mean of `x` as numpy's `mean` gives it along a vector, in the precision of its values (`numpy_sum`)."""
numpy_mean(x::AbstractVector{T}) where {T <: AbstractFloat} = numpy_sum(x) / T(length(x))

"""`count` values from `start` to `stop`, as numpy's `linspace` spaces them: each step times its number, plus `start`, the last `stop`."""
function numpy_linspace(start::Float64, stop::Float64, count::Int)
	step = (stop - start) / (count - 1)
	values = [i * step + start for i in 0:count - 1]
	values[end] = stop
	values
end

"""
The values `values` (at 0, 1, 2...) read at `x`, as numpy's `interp` reads them: by the line between the two around
it, the end values beyond the ends.
"""
function numpy_interp(x::Float64, values::AbstractVector)
	n = length(values)
	x <= 0 && return Float64(values[1])
	x >= n - 1 && return Float64(values[n])
	j = floor(Int, x)
	j == x && return Float64(values[j + 1])
	slope = (Float64(values[j + 2]) - Float64(values[j + 1])) / 1.0
	slope * (x - j) + Float64(values[j + 1])
end

"""
The slope and intercept of the straight line fitted to `y` at `x` by least squares, as numpy's `polyfit` fits it of
degree 1, here found exactly and rounded, where numpy's singular value decomposition may differ in the last digit.
"""
function line_fit(x::AbstractVector{Float64}, y::AbstractVector{Float64})
	X, Y = big.(x), big.(y)
	n = length(X)
	mx, my = sum(X) / n, sum(Y) / n
	slope = sum((X .- mx) .* (Y .- my)) / sum((X .- mx) .^ 2)
	(Float64(slope), Float64(my - slope * mx))
end

# --- The ink of a formula -------------------------------------------------------------------------------------------

"""
PaddleX's `_formula_ink`: the ink of the grey crop `grey` (rows by columns), its paper's light first taken out (the
crop over its closing by a square of an eighth of its side, at least 15), then Otsu's threshold.
"""
function formula_ink(grey::Matrix{UInt8})
	k = max(15, (minimum(size(grey)) ÷ 8) | 1)
	background = opencv_close(grey, trues(k, k))
	otsu_ink(carotene_divide(grey, max.(background, 0x01), 255.0f0))
end

"""
PaddleX's `_estimate_char_height`: the height of a character, from the pieces of ink (`stats`) that look like
characters, not thin strokes or dots: the median of those not much shorter than their 75th percentile; `nothing` when
fewer than 4 look like characters.
"""
function formula_char_height(stats::AbstractMatrix{Int})
	widths, heights, areas = stats[:, 3], stats[:, 4], stats[:, 5]
	chars = (heights .>= 3) .& (widths .<= 3 .* heights) .& (areas .>= 4)
	ch_h, ch_w = heights[chars], widths[chars]
	main = (ch_h .>= 5) .& .!((ch_w .>= 2 .* ch_h) .& (ch_h .<= 6))
	main_h = ch_h[main]
	length(main_h) < 4 && return nothing
	p75 = numpy_percentile(main_h, 75)
	body = main_h[main_h .>= 0.4 * p75]
	length(body) >= 4 ? numpy_median(body) : numpy_median(main_h)
end

"""
PaddleX's `_analyze_ink`: the ink of the grey crop `grey`, its pieces and the height of a character; `nothing` for a
crop too small or too even, too dark, or with too few pieces.
"""
function formula_analysis(grey::Matrix{UInt8})
	(minimum(size(grey)) < 8 || maximum(grey) - minimum(grey) < 20) && return nothing
	ink = formula_ink(grey)
	count(!=(0x00), ink) > 0.45 * length(ink) && return nothing
	pieces = connected_components(ink)
	size(pieces.stats, 1) < 4 && return nothing
	char_height = formula_char_height(pieces.stats)
	char_height === nothing && return nothing
	(ink = ink, labels = pieces.labels, stats = pieces.stats, char_height = char_height)
end

"""The ink of each row of `ink`: its count, and its first and last columns (from 0)."""
function row_ink(ink::AbstractMatrix)
	height, width = size(ink)
	counts, first, last = zeros(Int, height), fill(width, height), fill(-1, height)
	@inbounds for x in 1:width, y in 1:height
		ink[y, x] == 0 && continue
		counts[y] += 1
		first[y] = min(first[y], x - 1)
		last[y] = max(last[y], x - 1)
	end
	(counts = counts, first = first, last = last)
end

"""PaddleX's `_slice_ink_summary`: the extent and count of the ink of rows `a` to `b` (from 0, `b` left out); `nothing` when they have none."""
function slice_ink(rows, a::Int, b::Int)
	inked = [y for y in a:min(b, length(rows.counts)) - 1 if rows.counts[y + 1] > 0]
	isempty(inked) && return nothing
	(ymin = inked[1], ymax = inked[end] + 1, xmin = minimum(rows.first[y + 1] for y in inked),
		xmax = maximum(rows.last[y + 1] for y in inked) + 1, count = sum(rows.counts[y + 1] for y in inked))
end

"""PaddleX's `_is_satellite`: whether the ink `s` is too low, too slight, or short and narrow, to be a row of its own (a limit, an accent, a number)."""
function is_satellite(s, char_height::Float64)
	row_h, row_w = s.ymax - s.ymin, s.xmax - s.xmin
	(row_h < 0.72 * char_height || s.count < 0.85 * char_height^2) && return true
	row_h < 1.15 * char_height && row_w < 1.8 * char_height
end

"""
PaddleX's `_protected_fraction_intervals`: the spans of rows around each fraction bar, a short flat piece of ink, or
one an opening along the rows finds, with ink of characters close above and below it, in which no cut is made.
"""
function fraction_intervals(ink::AbstractMatrix{UInt8}, labels::AbstractMatrix{Int32}, stats::AbstractMatrix{Int},
		char_height::Float64)
	height, width = size(ink)
	widths, heights = stats[:, 3], stats[:, 4]
	max_bar_h = max(3, 0.35 * char_height)
	min_bar_w = max(4, round(Int, 0.8 * char_height))
	bar(w, h) = w >= 0.8 * char_height && h <= max_bar_h && w >= 2h
	bars = [Tuple(stats[k, :]) for k in axes(stats, 1) if bar(stats[k, 3], stats[k, 4])]
	opened = opencv_open(ink, trues(1, min_bar_w))
	opened_stats = connected_components(opened).stats
	append!(bars, [Tuple(opened_stats[k, :]) for k in axes(opened_stats, 1) if bar(opened_stats[k, 3], opened_stats[k, 4])])
	isempty(bars) && return NTuple{2, Float64}[]
	tall = heights .>= max(4, 0.5 * char_height)
	any_opened = any(!=(0x00), opened)
	fraction_ink = [labels[y, x] > 0 && tall[labels[y, x]] && !(any_opened && opened[y, x] != 0) for y in 1:height, x in 1:width]
	protected = NTuple{2, Float64}[]
	reach = max(2, round(Int, 1.5 * char_height))
	for (x, y, w, h, _) in bars
		above_start = max(0, y - reach)
		above = view(fraction_ink, above_start + 1:y, x + 1:x + w)
		below = view(fraction_ink, y + h + 1:min(height, y + h + reach), x + 1:x + w)
		min_ink = (w >= 2.0 * char_height ? 0.07 : 0.15) * char_height^2
		min(count(above), count(below)) >= min_ink || continue
		ay = [r - 1 for r in axes(above, 1) if any(view(above, r, :))]
		by = [r - 1 for r in axes(below, 1) if any(view(below, r, :))]
		(isempty(ay) || isempty(by)) && continue
		dist_above = Float64(y - (above_start + ay[end] + 1))
		dist_below = Float64(by[1])
		dist_above == 0 && dist_below == 0 && continue
		min(dist_above, dist_below) > 0.75 * char_height && continue
		top = dist_above > 0 ? min(y - 0.75 * char_height, above_start + Float64(ay[end]) - 1.0) : Float64(y)
		bottom = dist_below > 0 ? max(y + h + 0.75 * char_height, y + h + Float64(by[1]) + 1.0) : Float64(y + h)
		push!(protected, (top, bottom))
	end
	protected
end

"""
PaddleX's `_find_row_boundaries`: the rows of ink of `ink`, by the gaps between them at least `min_gap_ratio` of a
character high, none within a fraction, a small row (a satellite) joined to its nearer neighbour: their boundaries
(from 0), their rectangles (left, top, right, bottom) with a margin, and the narrowest gap; `nothing` when there are
not two rows.
"""
function row_boundaries(ink::AbstractMatrix{UInt8}, labels::AbstractMatrix{Int32}, stats::AbstractMatrix{Int},
		char_height::Float64, min_gap_ratio::Float64 = 0.6)
	height, width = size(ink)
	noise_area = max(1, trunc(Int, char_height * char_height * 0.04))
	occupied = falses(height)
	for k in axes(stats, 1)
		stats[k, 5] > noise_area && (occupied[stats[k, 2] + 1:stats[k, 2] + stats[k, 4]] .= true)
	end
	min_gap = max(3.0, min_gap_ratio * char_height)
	cuts = Tuple{Int, Int}[]
	y = 0
	while y < height
		if occupied[y + 1]
			y += 1
			continue
		end
		a = y
		while y < height && !occupied[y + 1]
			y += 1
		end
		b = y
		a > 0 && b < height && b - a >= min_gap && push!(cuts, ((a + b) ÷ 2, b - a))
	end
	isempty(cuts) && return nothing
	protected = fraction_intervals(ink, labels, stats, char_height)
	kept = [(c, gap) for (c, gap) in cuts if !any(a < c < b for (a, b) in protected)]
	isempty(kept) && return nothing
	boundaries = [0; first.(kept); height]
	gaps = last.(kept)
	rows = row_ink(ink)
	while length(boundaries) > 2
		regions = [slice_ink(rows, boundaries[k], boundaries[k + 1]) for k in 1:length(boundaries) - 1]
		any(isnothing, regions) && return nothing
		invalid = findfirst(r -> is_satellite(r, char_height), regions)
		invalid === nothing && break
		i = invalid - 1
		remove = if i == 0
			1
		elseif i == length(regions) - 1
			i
		else
			r, up, down = regions[i + 1], regions[i], regions[i + 2]
			gap_up, gap_down = r.ymin - up.ymax, down.ymin - r.ymax
			ov_up = max(0, min(r.xmax, up.xmax) - max(r.xmin, up.xmin))
			ov_down = max(0, min(r.xmax, down.xmax) - max(r.xmin, down.xmin))
			if ov_up > 0 && ov_down == 0 && gap_up <= 2.5 * max(gap_down, 1) + char_height
				i
			elseif ov_down > 0 && ov_up == 0 && gap_down <= 2.5 * max(gap_up, 1) + char_height
				i + 1
			else
				gap_up <= gap_down ? i : i + 1
			end
		end
		deleteat!(boundaries, remove + 1)
		deleteat!(gaps, remove)
	end
	length(boundaries) < 3 && return nothing
	pad = max(1, round(Int, char_height * 0.12))
	rects = NTuple{4, Int}[]
	for k in 1:length(boundaries) - 1
		a, b = boundaries[k], boundaries[k + 1]
		s = slice_ink(rows, a, b)
		(s === nothing || is_satellite(s, char_height)) && return nothing
		push!(rects, (max(0, s.xmin - pad), max(a, s.ymin - pad), min(width, s.xmax + pad), min(b, s.ymax + pad)))
	end
	(boundaries = boundaries, rects = rects, gap = minimum(gaps))
end

"""
PaddleX's `_estimate_baseline_delta`: how far the rows of `ink` rise or fall along it, column by column, a cubic in
the column fitted to the middles of ribbons of ink (each row closed by an ellipse along it) followed across the crop,
by a regularised least squares weighted twice against outliers; `nothing` when the crop is too small, has too few
ribbons, leans too steeply, or barely curves.
"""
function baseline_delta(ink::AbstractMatrix{UInt8}, char_height::Float64)
	height, width = size(ink)
	(width < max(24, trunc(Int, 3 * char_height)) || height < max(16, trunc(Int, 1.5 * char_height))) && return nothing
	columns = [x - 1 for x in 1:width if any(!=(0x00), view(ink, :, x))]
	length(columns) < max(20, trunc(Int, 2.5 * char_height)) && return nothing
	x0, x1 = columns[1], columns[end]
	span = Float64(max(x1 - x0, 1))
	kw, kh = max(5, round(Int, 1.6 * char_height)), max(3, round(Int, 0.28 * char_height))
	ribbon = opencv_close(ink, opencv_ellipse(kw, kh))
	step = max(1, trunc(Int, span) ÷ 64)
	xs = collect(x0 + step ÷ 2:step:x1)
	length(xs) < 6 && return nothing
	ux = [(2.0 * (x - x0) - span) / span for x in xs]
	max_gap_bins = max(2, round(Int, 2.2 * char_height / step))
	min_run, max_run = max(3.0, 0.35 * char_height), 1.85 * char_height
	chains = Vector{Vector{Tuple{Int, Float64}}}()
	active = Tuple{Int, Int, Float64}[]
	for (b, x) in enumerate(xs)
		middles = Float64[]
		y = 0
		while y < height
			if ribbon[y + 1, x + 1] == 0
				y += 1
				continue
			end
			start = y
			while y < height && ribbon[y + 1, x + 1] != 0
				y += 1
			end
			min_run <= y - start <= max_run && push!(middles, 0.5 * (start + y - 1.0))
		end
		next_active = Tuple{Int, Int, Float64}[]
		used = Set{Int}()
		for yc in middles
			best, best_score = 0, Inf
			for (chain, last_b, last_yc) in active
				db = b - last_b
				(chain in used || db > max_gap_bins) && continue
				dx = db * step
				dy = abs(yc - last_yc)
				if dy <= 0.35 * char_height + 0.45 * dx
					score = dy + 0.2 * dx
					score < best_score && ((best, best_score) = (chain, score))
				end
			end
			if best != 0
				push!(chains[best], (b, yc))
				push!(used, best)
				push!(next_active, (best, b, yc))
			else
				push!(chains, [(b, yc)])
				push!(next_active, (length(chains), b, yc))
			end
		end
		for (chain, last_b, last_yc) in active
			!(chain in used) && b - last_b < max_gap_bins && push!(next_active, (chain, last_b, last_yc))
		end
		active = next_active
	end
	blocks, targets = Matrix{Float64}[], Vector{Float64}[]
	for points in chains
		length(points) < 5 && continue
		bins = first.(points)
		xs[bins[end]] - xs[bins[1]] < 2.0 * char_height && continue
		yc = last.(points)
		u = ux[bins]
		basis = hcat(u, u .* u, u .^ 3.0)
		for j in 1:3
			s = basis[1, j]
			for i in 2:size(basis, 1)
				s += basis[i, j]
			end
			basis[:, j] .-= s / size(basis, 1)
		end
		push!(blocks, basis)
		push!(targets, yc .- numpy_mean(yc))
	end
	isempty(blocks) && return nothing
	X, Y = reduce(vcat, blocks), reduce(vcat, targets)
	regularise = [0.2 0.0 0.0; 0.0 2.0 0.0; 0.0 0.0 6.0]
	coef = (transpose(X) * X + regularise) \ (transpose(X) * Y)
	resid = abs.(Y .- X * coef)
	scale = max(1.5, 1.4826 * numpy_median(resid))
	weights = [r <= 2.0 * scale ? 1.0 : (2.0 * scale / max(r, 1e-6))^2 for r in resid]
	weighted = X .* weights
	coef = (transpose(weighted) * X + regularise) \ (transpose(weighted) * Y)
	delta = map(0:width - 1) do x
		u = clamp((2.0 * (x - x0) - span) / span, -1.0, 1.0)
		Float32((coef[1] * u + coef[2] * (u * u)) + coef[3] * u^3.0)
	end
	inked = view(delta, x0 + 1:x1 + 1)
	delta .-= numpy_mean(collect(inked))
	width > 1 && maximum(abs.(diff(inked))) > 0.75 && return nothing
	maximum(inked) - minimum(inked) < max(4.0, 0.35 * char_height) && return nothing
	delta
end

"""PaddleX's `_unwarp_ink_by_delta`: each column of `ink` moved up or down by its `delta`, rounded, into a taller crop."""
function unwarp_ink(ink::AbstractMatrix{UInt8}, delta::Vector{Float32})
	height, width = size(ink)
	shifts = round.(Int, delta)
	pad_top, pad_bottom = max(0, maximum(shifts)), max(0, -minimum(shifts))
	unwarped = zeros(UInt8, height + pad_top + pad_bottom, width)
	for x in 1:width, y in 1:height
		ink[y, x] == 0 && continue
		unwarped[y + pad_top - shifts[x], x] = 0xff
	end
	(ink = unwarped, shifts = shifts, pad_top = pad_top)
end

"""PaddleX's `_rows_have_horizontal_overlap`: whether each row of `rects` overlaps the next along the crop."""
rows_overlap(rects) = all(min(a[3], b[3]) > max(a[1], b[1]) for (a, b) in zip(rects, rects[2:end]))

"""
PaddleX's `_build_unwarped_row_geometries`: for each row between the `boundaries` of the straightened ink, its
quadrilateral in the crop, leaning with the straight line fitted to its `delta`, and, where it curves away from that
line, a polygon that follows it, with the top and bottom of its ink.
"""
function unwarped_rows(ink::AbstractMatrix{UInt8}, char_height::Float64, boundaries::Vector{Int}, delta::Vector{Float32},
		shifts::Vector{Int}, pad_top::Int)
	height, width = size(ink)
	pad = max(1, round(Int, char_height * 0.12))
	places = [(y - 1, x - 1) for y in 1:height for x in 1:width if ink[y, x] != 0]
	isempty(places) && return nothing
	flat = [y + pad_top - shifts[x + 1] for (y, x) in places]
	rows = []
	for k in 1:length(boundaries) - 1
		a, b = boundaries[k], boundaries[k + 1]
		inside = [a <= f < b for f in flat]
		any(inside) || return nothing
		ys, xs = first.(places[inside]), last.(places[inside])
		left, right = max(0, minimum(xs) - pad), min(width, maximum(xs) + 1 + pad)
		right <= left && return nothing
		span_x = Float64.(left:right - 1)
		span_d = Float64.(delta[left + 1:right])
		slope, intercept = length(span_x) >= 2 ? line_fit(span_x, span_d) : (0.0, span_d[1])
		resid = Float64.(ys) .- (slope .* Float64.(xs) .+ intercept)
		r_min, r_max = minimum(resid) - pad, maximum(resid) + 1.0 + pad
		xl, xr = Float64(left), Float64(max(left, right - 1))
		quad = [(Float32(xl), Float32(slope * xl + intercept + r_min)), (Float32(xr), Float32(slope * xr + intercept + r_min)),
			(Float32(xr), Float32(slope * xr + intercept + r_max)), (Float32(xl), Float32(slope * xl + intercept + r_max))]
		sagitta = maximum(abs.(span_d .- (slope .* span_x .+ intercept)))
		poly = nothing
		if sagitta >= 2.5 && right - left >= 12
			curve = Float64.(ys) .- Float64.(delta[xs .+ 1])
			c_min, c_max = minimum(curve) - pad, maximum(curve) + 1.0 + pad
			count = min(8, max(4, (right - left) ÷ max(12, trunc(Int, char_height)) + 1))
			sx = numpy_linspace(xl, xr, count)
			sd = [numpy_interp(x, delta) for x in sx]
			poly = [[(Float32(sx[i]), Float32(sd[i] + c_min)) for i in 1:count];
				[(Float32(sx[i]), Float32(sd[i] + c_max)) for i in count:-1:1]]
		end
		push!(rows, (quad = quad, poly = poly, top = Float64(minimum(ys)), bottom = Float64(maximum(ys)) + 1.0))
	end
	rows
end

"""
PaddleX's `_line_rectangles`: the rows of the grey crop `grey`, by `row_boundaries`, as rectangles (`rects`); with
`unwarp`, the rows of its straightened ink where they come out more, or as many with wider gaps, as quadrilaterals
and polygons (`curved`, `unwarped_rows`), the curve kept in `cache` for the next call; `nothing` when there are not
two rows.
"""
function line_rectangles(analysis; min_gap_ratio::Float64 = 0.6, unwarp::Bool = false, cache::Union{Nothing, Dict} = nothing)
	analysis === nothing && return nothing
	ink, labels, stats, char_height = analysis
	flat = row_boundaries(ink, labels, stats, char_height, min_gap_ratio)
	unwarp || return flat === nothing ? nothing : flat.rects
	if cache !== nothing && haskey(cache, :delta)
		delta, parts = cache[:delta], cache[:unwarped]
	else
		delta = baseline_delta(ink, char_height)
		parts = nothing
		if delta !== nothing
			u = unwarp_ink(ink, delta)
			pieces = connected_components(u.ink)
			parts = merge(u, (labels = pieces.labels, stats = pieces.stats))
		end
		if cache !== nothing
			cache[:delta] = delta
			cache[:unwarped] = parts
		end
	end
	delta === nothing && return flat === nothing ? nothing : (rects = flat.rects, curved = nothing)
	curved = size(parts.stats, 1) >= 4 ? row_boundaries(parts.ink, parts.labels, parts.stats, char_height, min_gap_ratio) : nothing
	use_curved = false
	if curved !== nothing && rows_overlap(curved.rects)
		if flat === nothing || length(curved.boundaries) > length(flat.boundaries)
			use_curved = true
		elseif length(curved.boundaries) == length(flat.boundaries) && curved.gap >= flat.gap + max(3.0, 0.25 * char_height)
			use_curved = true
		end
	end
	if use_curved
		rows = unwarped_rows(ink, char_height, curved.boundaries, delta, parts.shifts, parts.pad_top)
		rows !== nothing && return (rects = nothing, curved = rows)
	end
	flat === nothing ? nothing : (rects = flat.rects, curved = nothing)
end

"""The corners of `r`, its quadrilateral, or its box when it has none, in single precision."""
region_corners(r::LayoutRegion) = r.quad !== nothing ? collect(r.quad) :
	[(Float32(r.box[1]), Float32(r.box[2])), (Float32(r.box[3]), Float32(r.box[2])), (Float32(r.box[3]), Float32(r.box[4])),
		(Float32(r.box[1]), Float32(r.box[4]))]

"""
PaddleX's `_candidate_lines`: the rows of the formula `parent` as the model found them among the `candidates` (two to
sixteen displayed formulas within its crop, each surer than it, wide and low enough), if the rows of its ink
(`line_rectangles`, with narrower gaps, or straightened) match them one for one, each covering its row's ink and all
together the crop's; the rows, with the parent's order, and their spans down the crop, or `nothing`.
"""
function candidate_lines(grey::Matrix{UInt8}, transform::Matrix{Float64}, parent::LayoutRegion,
		candidates::Vector{LayoutRegion}, analysis, cache::Dict)
	isempty(candidates) && return nothing
	height, width = size(grey)
	selected = Tuple{Float32, LayoutRegion, Vector{NTuple{2, Float32}}}[]
	for candidate in candidates
		candidate.label == "display_formula" || continue
		candidate.score < max(0.5, parent.score + 0.05) && continue
		quad = region_corners(candidate)
		all(p -> isfinite(p[1]) && isfinite(p[2]), quad) || continue
		contour_convex(quad) || continue
		local_quad = opencv_perspective(quad, transform)
		lo = (minimum(first.(local_quad)), minimum(last.(local_quad)))
		hi = (maximum(first.(local_quad)), maximum(last.(local_quad)))
		(lo[1] < -3 || lo[2] < -3 || hi[1] > width + 3 || hi[2] > height + 3) && continue
		(hi[2] - lo[2] > Float32(0.65 * height) || hi[1] - lo[1] < Float32(0.25 * width)) && continue
		push!(selected, (numpy_mean(last.(local_quad)), candidate, local_quad))
	end
	2 <= length(selected) <= 16 || return nothing
	sort!(selected; by = first)
	analysis === nothing && return nothing
	ink = analysis.ink .!= 0
	rows = line_rectangles(analysis; min_gap_ratio = 0.25)
	row_masks = nothing
	if rows === nothing || length(rows) != length(selected)
		split = line_rectangles(analysis; min_gap_ratio = 0.25, unwarp = true, cache)
		(split === nothing || split.curved === nothing || length(split.curved) != length(selected)) && return nothing
		rows = NTuple{4, Int}[]
		row_masks = BitMatrix[]
		for row in split.curved
			poly = row.poly !== nothing ? row.poly : row.quad
			mask = zeros(UInt8, height, width)
			fill_poly!(mask, [(round(Int, p[1]), round(Int, p[2])) for p in poly], 0x01)
			push!(row_masks, ink .& (mask .!= 0))
			push!(rows, (max(0, floor(Int, minimum(first.(poly)))), max(0, floor(Int, row.top)),
				min(width, ceil(Int, maximum(first.(poly))) + 1), min(height, ceil(Int, row.bottom))))
		end
	end
	covered = falses(height, width)
	children = LayoutRegion[]
	spans = NTuple{2, Float64}[]
	for (k, ((left, top, right, bottom), (middle, candidate, local_quad))) in enumerate(zip(rows, selected))
		top <= middle < bottom || return nothing
		region = zeros(UInt8, height, width)
		fill_poly!(region, [(round(Int, p[1]), round(Int, p[2])) for p in local_quad], 0x01)
		region_bits = region .!= 0
		area = count(region_bits)
		(area == 0 || count(covered .& region_bits) > 0.15 * area) && return nothing
		if row_masks !== nothing
			row_ink = row_masks[k]
			covered_ink = row_ink .& region_bits
		else
			row_ink = ink[top + 1:bottom, left + 1:right]
			covered_ink = row_ink .& region_bits[top + 1:bottom, left + 1:right]
		end
		count(covered_ink) < 0.98 * count(row_ink) && return nothing
		covered .|= region_bits
		push!(children, LayoutRegion(candidate.label, candidate.class, candidate.score, candidate.box, candidate.quad, parent.order))
		push!(spans, (Float64(minimum(last.(local_quad))), Float64(maximum(last.(local_quad)))))
	end
	count(ink .& covered) < 0.98 * count(ink) && return nothing
	(children = children, spans = spans)
end

"""
PaddleX's `_local_to_page`: the points `points` of a crop taken back to the page by `inverse`, cut to the page of
`width` by `height`, and their box in whole pixels (`nothing` when it has no width or height).
"""
function local_to_page(points::Vector{NTuple{2, Float32}}, inverse::Matrix{Float64}, width::Int, height::Int)
	page = [(clamp(x, 0.0f0, Float32(width)), clamp(y, 0.0f0, Float32(height))) for (x, y) in opencv_perspective(points, inverse)]
	box = (floor(Int, minimum(first.(page))), floor(Int, minimum(last.(page))), ceil(Int, maximum(first.(page))),
		ceil(Int, maximum(last.(page))))
	(page, box[3] <= box[1] || box[4] <= box[2] ? nothing : box)
end

"""
PaddleX's `_extract_region_quad`: the quadrilateral a displayed formula `r` is cut out by, its corners as the model
predicts them, or its box; `nothing` when it is not convex or smaller than 64 square pixels.
"""
function formula_quad(r::LayoutRegion)
	if r.quad !== nothing
		quad = collect(r.quad)
		all(p -> isfinite(p[1]) && isfinite(p[2]), quad) || return nothing
		(contour_convex(quad) && contour_area(quad) >= 64) || return nothing
		return quad
	end
	rect = region_corners(r)
	contour_area(rect) < 64 ? nothing : rect
end

"""PaddleX's `_box_center`: the middle of `r`, the mean of its corners, or of its box when it has none, in single precision."""
function region_middle(r::LayoutRegion)
	r.quad === nothing && return (Float32((r.box[1] + r.box[3]) * 0.5), Float32((r.box[2] + r.box[4]) * 0.5))
	q = r.quad
	(Float32(((q[1][1] + q[2][1]) + q[3][1]) + q[4][1]) / 4.0f0, Float32(((q[1][2] + q[2][2]) + q[3][2]) + q[4][2]) / 4.0f0)
end

"""
PaddleX's `_interleave_formula_numbers`: the regions of `entries` (each with its place in `regions`), each formula
split (`records`) replaced by its rows, and each formula number beside one of its rows (within its band, near it
along the page, no other region between them, no nearer formula left whole on its band) put after that row.
"""
function interleave_formula_numbers(entries::Vector{Int}, records::Dict{Int, Any}, regions::Vector{LayoutRegion})
	numbers = [k for k in entries if regions[k].label == "formula_number"]
	assignments = Dict{Int, Tuple{Int, Int}}()
	for k in numbers
		number = regions[k]
		middle = region_middle(number)
		fx1, fy1, fx2, fy2 = number.box
		best_match = nothing
		best_key = (Inf, Inf)
		for parent in sort(collect(keys(records)))
			record = records[parent]
			lx, ly = Float64.(opencv_perspective([middle], record.transform)[1])
			width, height = record.width, record.height
			avg_h = max(1.0, numpy_mean([b - a for (a, b) in record.spans]))
			(ly < -0.45 * avg_h || ly > height + 0.45 * avg_h) && continue
			horizontal = 0 <= lx <= width ? 0.0 : min(abs(lx), abs(lx - width))
			horizontal > max(width * 1.5, 400.0) && continue
			px1, py1, px2, py2 = regions[parent].box
			gap_x1, gap_x2 = px2 <= fx1 ? (px2, fx1) : fx2 <= px1 ? (fx2, px1) : (0, 0)
			blocked = false
			if gap_x2 > gap_x1 + 2
				for (o, other) in enumerate(regions)
					(o == parent || o == k || other.label == "formula_number") && continue
					ox1, oy1, ox2, oy2 = other.box
					if ox1 < gap_x2 && ox2 > gap_x1 && ox1 >= min(px1, fx1) && ox2 <= max(px2, fx2) && min(oy2, fy2) > max(oy1, fy1)
						blocked = true
						break
					end
				end
			end
			blocked && continue
			own_gap = max(0, px1 - fx2, fx1 - px2)
			rival = any(enumerate(regions)) do (o, other)
				(haskey(records, o) || o == k || other.label != "display_formula") && return false
				ox1, oy1, ox2, oy2 = other.box
				min(oy2, fy2) > max(oy1, fy1) && max(0, ox1 - fx2, fx1 - ox2) < own_gap
			end
			rival && continue
			best_row, best_row_dy = 0, Inf
			for (row, (top, bottom)) in enumerate(record.spans)
				mid = 0.5 * (top + bottom)
				h = max(1.0, bottom - top)
				if top - 0.45 * h <= ly <= bottom + 0.45 * h
					dy = abs(ly - mid)
					dy < best_row_dy && ((best_row, best_row_dy) = (row, dy))
				end
			end
			if best_row != 0
				key = (horizontal, best_row_dy / avg_h)
				key < best_key && ((best_key, best_match) = (key, (parent, best_row)))
			end
		end
		best_match !== nothing && (assignments[k] = best_match)
	end
	attached = Dict{Tuple{Int, Int}, Vector{Int}}()
	for k in numbers
		haskey(assignments, k) && push!(get!(attached, assignments[k], Int[]), k)
	end
	result = Tuple{LayoutRegion, Int}[]
	for k in entries
		haskey(assignments, k) && continue
		if haskey(records, k)
			for (row, child) in enumerate(records[k].children)
				push!(result, (child, 0))
				for n in get(attached, (k, row), Int[])
					push!(result, (regions[n], n))
				end
			end
		else
			push!(result, (regions[k], k))
		end
	end
	result
end

"""
PaddleX's `split_formula_boxes`: the regions `regions`, in reading order, each displayed formula that can be split
into its rows replaced by them, those of `keep_whole` (their places) left whole, on the page `image` (bands, width,
height). Each formula is cut out by its quadrilateral (`formula_quad`), straightened to a rectangle as long and as
high as its longer sides (OpenCV's `warpPerspective`, bilinear, the page beyond it white), and split by the rows the
model found among the `candidates` (`candidate_lines`), or else by the rows of its ink (`line_rectangles`), taken back
to the page; a row keeps its formula's score. Gives each region with its place in `regions`, 0 for a row.
"""
function split_formulas(image::AbstractArray{UInt8, 3}, regions::Vector{LayoutRegion}, candidates::Vector{LayoutRegion};
		keep_whole::Set{Int} = Set{Int}())
	_, page_w, page_h = size(image)
	present = Set((r.label, r.quad === nothing ? r.box : r.quad) for r in regions)
	candidates = [c for c in candidates if !((c.label, c.quad === nothing ? c.box : c.quad) in present)]
	entries = Int[]
	records = Dict{Int, Any}()
	for (k, region) in enumerate(regions)
		push!(entries, k)
		(region.label != "display_formula" || k in keep_whole) && continue
		quad = formula_quad(region)
		quad === nothing && continue
		side(p, q) = sqrt((p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2]))
		width = round(Int, max(side(quad[2], quad[1]), side(quad[3], quad[4])))
		height = round(Int, max(side(quad[4], quad[1]), side(quad[3], quad[2])))
		(min(width, height) < 8 || width * height > 4 * page_h * page_w) && continue
		target = [(0.0f0, 0.0f0), (Float32(width - 1), 0.0f0), (Float32(width - 1), Float32(height - 1)), (0.0f0, Float32(height - 1))]
		transform = perspective_transform(quad, target)
		grey = opencv_grey(warp_linear(image, transform, width, height))
		analysis = formula_analysis(grey)
		analysis === nothing && continue
		cache = Dict{Symbol, Any}()
		detected = candidate_lines(grey, transform, region, candidates, analysis, cache)
		if detected !== nothing
			records[k] = (children = detected.children, transform = transform, width = width, height = height, spans = detected.spans)
			continue
		end
		split = line_rectangles(analysis; unwarp = true, cache)
		split === nothing && continue
		inverse = perspective_transform(target, quad)
		children = LayoutRegion[]
		spans = NTuple{2, Float64}[]
		pieces = split.rects !== nothing ?
			[([(Float32(l), Float32(t)), (Float32(r - 1), Float32(t)), (Float32(r - 1), Float32(b - 1)), (Float32(l), Float32(b - 1))],
				(Float64(t), Float64(b))) for (l, t, r, b) in split.rects] :
			[(row.quad, (row.top, row.bottom)) for row in split.curved]
		for (points, span) in pieces
			page, box = local_to_page(points, inverse, page_w, page_h)
			if box === nothing
				empty!(children)
				break
			end
			push!(children, LayoutRegion(region.label, region.class, region.score, box,
				region.quad === nothing ? nothing : Tuple(page), region.order))
			push!(spans, span)
		end
		length(children) < 2 && continue
		records[k] = (children = children, transform = transform, width = width, height = height, spans = spans)
	end
	isempty(records) && return [(regions[k], k) for k in entries]
	any(k -> regions[k].label == "formula_number", entries) && return interleave_formula_numbers(entries, records, regions)
	result = Tuple{LayoutRegion, Int}[]
	for k in entries
		haskey(records, k) ? append!(result, [(child, 0) for child in records[k].children]) : push!(result, (regions[k], k))
	end
	result
end

"""
PaddleX's `_split_formula_boxes_with_overlap_guard`, for regions whose overlaps are not yet filtered (with
`filter_overlap_boxes = false`): a formula the filter would drop is left whole; the regions a split formula's rows
would leave standing, which the formula overshadowed, are dropped; and a formula one of whose rows the filter would
then drop is left whole, until none is.
"""
function split_formulas_guarded(image::AbstractArray{UInt8, 3}, regions::Vector{LayoutRegion}, candidates::Vector{LayoutRegion})
	any(r -> r.label == "display_formula", regions) || return regions
	kept = layout_overlap_kept(regions)
	overlap(a, b) = if a.quad !== nothing && b.quad !== nothing &&
			shoelace_area(Float64[v for c in a.quad for v in c]) > 0 && shoelace_area(Float64[v for c in b.quad for v in c]) > 0
		p, q = quad_geometry(Float64[v for c in a.quad for v in c]), quad_geometry(Float64[v for c in b.quad for v in c])
		LibGEOS.area(LibGEOS.intersection(p.polygon, q.polygon)) / min(p.area, q.area)
	else
		x1, y1, x2, y2 = Float64.(a.box)
		u1, v1, u2, v2 = Float64.(b.box)
		inter = max(0.0, min(x2, u2) - max(x1, u1)) * max(0.0, min(y2, v2) - max(y1, v1))
		small = min(abs((x2 - x1) * (y2 - y1)), abs((u2 - u1) * (v2 - v1)))
		small == 0 ? 0.0 : inter / small
	end
	keep_whole = Set(k for (k, r) in enumerate(regions) if r.label == "display_formula" && !kept[k])
	preserved = ("reference", "image", "chart", "seal")
	while true
		result = split_formulas(image, regions, candidates; keep_whole)
		sources = Set(last.(result))
		split = [k for (k, r) in enumerate(regions) if r.label == "display_formula" && !(k in sources)]
		isempty(split) && return first.(result)
		shadowed = Set{Int}()
		for (k, r) in enumerate(regions)
			(kept[k] || r.label in preserved) && continue
			threshold = r.label == "inline_formula" ? 0.5 : 0.7
			any(p -> overlap(r, regions[p]) > threshold, split) && push!(shadowed, k)
		end
		result = [(r, k) for (r, k) in result if !(k in shadowed)]
		survivors = layout_overlap_kept(first.(result))
		lost = Set{Int}()
		for ((r, k), survives) in zip(result, survivors)
			(k != 0 || survives) && continue
			push!(lost, split[argmax([overlap(r, regions[p]) for p in split])])
		end
		setdiff!(lost, keep_whole)
		isempty(lost) && return first.(result)
		union!(keep_whole, lost)
	end
end
