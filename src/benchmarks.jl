# Measures of ATR benchmarks, computed as the benchmarks compute them: the baseline precision, recall and F-value of
# cBAD (the evaluation scheme of READ-BAD, Grüning et al., 2018, in Transkribus's TranskribusBaseLineEvaluationScheme),
# the text and reading order edit distances of OmniDocBench (Ouyang et al., 2025), and the mean of the word and character
# error rates by which READ 2016 (Sánchez et al., 2016) ranks.

# --- cBAD: baselines -------------------------------------------------------------------------------------------------

"""The bounds of `points` as java.awt.Polygon gives them: the least x and y, and the width and height to the largest."""
function java_bounds(points::AbstractVector{NTuple{2, Int}})
	xs, ys = first.(points), last.(points)
	(x = minimum(xs), y = minimum(ys), width = maximum(xs) - minimum(xs), height = maximum(ys) - minimum(ys))
end

"""The width and height of the intersection of two bounds, as java.awt.Rectangle gives them: negative when apart."""
function java_intersection(a, b)
	(width = min(a.x + a.width, b.x + b.width) - max(a.x, b.x), height = min(a.y + a.height, b.y + b.height) - max(a.y, b.y))
end

"""Java's Math.round of a double, then cast to an int: the nearest integer, halves up."""
java_round(x::Float64) = floor(Int, x + 0.5)

"""
The baseline `points` with a point at each pixel between two of its points, as the scheme's `blowUp` makes it: the
points of a step of less than a pixel left out, a step drawn along its longer side.
"""
function blow_up(points::AbstractVector{NTuple{2, Int}})
	result = NTuple{2, Int}[]
	for i in 2:length(points)
		(x1, y1), (x2, y2) = points[i-1], points[i]
		dx, dy = abs(x2 - x1), abs(y2 - y1)
		if max(dx, dy) < 1
			i == length(points) && push!(result, (x2, y2))
			continue
		end
		push!(result, (x1, y1))
		if dx >= dy
			for j in 1:dx-1
				x = x1 < x2 ? x1 + j : x1 - j
				push!(result, (x, java_round(y1 + (x - x1) * (y2 - y1) / (x2 - x1))))
			end
		else
			for j in 1:dy-1
				y = y1 < y2 ? y1 + j : y1 - j
				push!(result, (java_round(x1 + (y - y1) * (x2 - x1) / (y2 - y1)), y))
			end
		end
		i == length(points) && push!(result, (x2, y2))
	end
	result
end

"""The points of a blown-up baseline kept about `distance` pixels apart, at least 20 of them, as the scheme's `thinOut`."""
function thin_out(points::AbstractVector{NTuple{2, Int}}, distance::Integer)
	length(points) <= 20 && return points
	steps = length(points) - 1
	wanted = max(20, steps ÷ distance + 1)
	step = steps / (wanted - 1)
	[[points[trunc(Int, i * step) + 1] for i in 0:wanted-2]; points[end]]
end

"""
A baseline as the scheme compares it (`normDesDist`): its points a pixel apart, then about `distance` apart. A baseline
of one point, which the scheme leaves without points, is kept as that point.
"""
function normalised_baseline(points::AbstractVector{NTuple{2, Int}}, distance::Integer)
	length(points) == 1 && return collect(points)
	thin_out(blow_up(points), distance)
end

"""The slope of the line fitted to `xs` and `ys` by least squares, as the scheme's `LinRegression.calcLine`: infinite when it is near upright."""
function regression_slope(xs::Vector{Int}, ys::Vector{Int})
	min_x, max_x = min(10000.0, minimum(xs)), max(0.0, maximum(xs))
	max_x - min_x < 2 && return Inf
	# the normal equations, summed in the order of the scheme's loops
	a00 = a01 = a10 = a11 = r0 = r1 = 0.0
	for (x, y) in zip(xs, ys)
		a00 += 1.0
		a01 += x
		a10 += x
		a11 += Float64(x) * x
		r0 += y
		r1 += Float64(y) * x
	end
	determinant = a00 * a11 - a01 * a10
	determinant < 1e-9 && return Inf
	factor = 1.0 / determinant
	r0 * (-factor * a10) + r1 * (factor * a00)
end

"""The direction of a baseline from its first point to its last, in radians from 0 to 2π, as the scheme's `calcRegLineStats`."""
function baseline_angle(points::AbstractVector{NTuple{2, Int}})
	length(points) <= 1 && return 0.0
	xs, ys = first.(points), last.(points)
	slope = if length(points) > 2
		max(0, maximum(xs)) == minimum(xs) ? Inf : regression_slope(collect(xs), -collect(ys))
	else
		xs[1] == xs[2] ? Inf : (-ys[2] + ys[1]) / (xs[2] - xs[1])
	end
	angle = isinf(slope) ? π / 2 : atan(slope)
	(-π / 2 < angle <= -π / 4) && ys[1] > ys[end] && (angle += π)
	(-π / 4 < angle <= π / 4) && xs[1] > xs[end] && (angle += π)
	(π / 4 < angle <= π / 2) && ys[1] < ys[end] && (angle += π)
	angle < 0 ? angle + 2π : angle
end

"""How far `a` is from `c` along the direction (`dx`, `dy`), y pointing up, as the scheme's `getInDist`."""
along(a, c, dx, dy) = (a[1] - c[1]) * dx + dy * (-a[2] + c[2])

"""How far `a` is from `c` across the direction (`dx`, `dy`), as the scheme's `getOffDist`."""
across(a, c, dx, dy) = (a[1] - c[1]) * dy - (-a[2] + c[2]) * dx

"""How far the point `a` is from the bounds `b`, along x and y added, as the scheme's `getDistFast`."""
function distance_to_bounds(a, b)
	d = 0.0
	a[1] < b.x && (d += b.x - a[1])
	a[1] > b.x + b.width && (d += a[1] - b.x - b.width)
	a[2] < b.y && (d += b.y - a[2])
	a[2] > b.y + b.height && (d += a[2] - b.y - b.height)
	d
end

"""
The tolerance of each baseline of the authoritative transcription, as the scheme's `calcTols` gives it: the least
distance across it to a neighbouring baseline, at most `largest`, a missing one (none nearer than `largest`) taken as
their mean, each at most the mean, times `share`.
"""
function baseline_tolerances(baselines, spacing::Integer; largest::Real = 250, share::Real = 0.25)
	tolerances = zeros(length(baselines))
	bounds = java_bounds.(baselines)
	for (k, a) in enumerate(baselines)
		angle = baseline_angle(a)
		dx, dy = cos(angle), sin(angle)
		nearest = Float64(largest)
		a1, a2 = a[1], a[end]
		for p in a, (m, c) in enumerate(baselines)
			m == k && continue
			distance_to_bounds(p, bounds[m]) > nearest && continue
			ends = (along(a1, c[1], dx, dy), along(a1, c[end], dx, dy), along(a2, c[1], dx, dy), along(a2, c[end], dx, dy))
			(all(<(0), ends) || all(>(0), ends)) && continue
			for q in c
				abs(along(p, q, dx, dy)) <= 2spacing && (nearest = min(nearest, abs(across(p, q, dx, dy))))
			end
		end
		nearest < largest && (tolerances[k] = nearest)
	end
	known = filter(!iszero, tolerances)
	mean = isempty(known) ? Float64(largest) : sum(known) / length(known)
	[min(t == 0 ? mean : t, mean) * share for t in tolerances]
end

"""The credit of a point at `distance` from a baseline of tolerance `tolerance`: 1 within it, falling to 0 at three times it."""
point_credit(distance, tolerance) = (distance <= tolerance ? 1.0 : 0.0) +
	(tolerance < distance < 3tolerance ? (3tolerance - distance) / (2tolerance) : 0.0)

"""The share of the points of `points` near the baseline `reference`, within `tolerance`, as the scheme's `cntRelHits`."""
function points_near(points, reference, tolerance)
	inside = java_intersection(java_bounds(points), java_bounds(reference))
	min(inside.width, inside.height) < -3tolerance && return 0.0
	credit = 0.0
	for (xa, ya) in points
		nearest = Inf
		for (xc, yc) in reference
			nearest = min(abs(xa - xc) + abs(ya - yc), nearest)
			nearest <= tolerance && break
		end
		credit += point_credit(nearest, tolerance)
	end
	credit / length(points)
end

"""The share of the points of the baseline `points` near any of `references`, within `tolerance`, as the scheme's `cntRelHitsList`."""
function points_near_any(points, references, tolerance)
	own = java_bounds(points)
	credit = 0.0
	for (xa, ya) in points
		nearest = Inf
		for reference in references
			inside = java_intersection(own, java_bounds(reference))
			min(inside.width, inside.height) < -3tolerance && continue
			matched = false
			for (xc, yc) in reference
				nearest = min(abs(xa - xc) + abs(ya - yc), nearest)
				if nearest <= tolerance
					matched = true
					break
				end
			end
			matched && break
		end
		credit += point_credit(nearest, tolerance)
	end
	credit / length(points)
end

"""The baseline precision and recall of one page, as the scheme's `calcMetricForPageBaseLinePolys` and `BaseLineMetricResult` give them."""
function page_baseline_scores(found, truth; spacing::Integer = 5)
	isempty(truth) && return (precision = isempty(found) ? 1.0 : 0.0, recall = 1.0)
	isempty(found) && return (precision = 1.0, recall = 0.0)
	truth = [normalised_baseline(b, spacing) for b in truth]
	found = [normalised_baseline(b, spacing) for b in found]
	tolerances = baseline_tolerances(truth, spacing)
	recall = [points_near_any(t, found, tolerances[i]) for (i, t) in enumerate(truth)]
	# each line found aligned with one line of the authoritative transcription, the best pairs first
	credit = [points_near(found[i], truth[j], tolerances[j]) for i in eachindex(found), j in eachindex(truth)]
	precision = zeros(length(found))
	while true
		best, at = 0.0, nothing
		for i in axes(credit, 1), j in axes(credit, 2)
			credit[i, j] > best && ((best, at) = (credit[i, j], (i, j)))
		end
		at === nothing && break
		precision[at[1]] = best
		credit[at[1], :] .= 0
		credit[:, at[2]] .= 0
	end
	(precision = sum(precision) / length(precision), recall = sum(recall) / length(recall))
end

"""The harmonic mean of a precision and a recall, 0 when both are, as the scheme's `fmeas`."""
f_value(precision, recall) = precision == 0 && recall == 0 ? 0.0 : 2recall * precision / (recall + precision)

"""
	baseline_scores(found, truth; spacing = 5) -> NamedTuple

The baselines found on each page, `found` (the `Segmentation`s of [`segment`](@ref), or `Page`s), scored against those of
its authoritative transcription, `truth` (`Page`s read from ALTO or PAGE files), the pages matched by the names of their
images, as cBAD scores them, by the evaluation scheme of READ-BAD (Grüning et al., 2018) in Transkribus's
TranskribusBaseLineEvaluationScheme, with its tolerances computed from each page. The baselines are redrawn with points
about `spacing` pixels apart. Each baseline of the authoritative transcription has a tolerance: a quarter of the least
distance across it to the next baseline, at most the mean of the page. A point counts 1 within the tolerance of a
baseline, less and less to three times it, measured along x and y added. The recall of a baseline of the authoritative
transcription is the share of its points near a baseline found; the precision of a baseline found is the share of its
points near the baseline of the authoritative transcription it is aligned with, the best pairs aligned first, each
once, and 0 when it is aligned with none. A page's precision and recall are the means over its baselines; those of all
the pages are the means over the pages, and the F-value is their harmonic mean.

Gives `pages`, for each page its `name`, `precision`, `recall` and `f`; `precision`, `recall` and `f` of all the
pages; and `left_out`, the names of the pages of the authoritative transcription without a page found.
"""
function baseline_scores(found, truth; spacing::Integer = 5)
	found_by_name = Dict(page_stem(page.image) => page for page in found)
	pages = NamedTuple{(:name, :precision, :recall, :f), Tuple{String, Float64, Float64, Float64}}[]
	left_out = String[]
	for page in truth
		other = get(found_by_name, page_stem(page.image), nothing)
		if other === nothing
			push!(left_out, basename(page.image))
			continue
		end
		truth_baselines = [line.baseline for line in page.lines if !isempty(line.baseline)]
		found_baselines = [line.baseline for line in other.lines if !isempty(line.baseline)]
		s = page_baseline_scores(found_baselines, truth_baselines; spacing)
		push!(pages, (name = basename(page.image), precision = s.precision, recall = s.recall, f = f_value(s.precision, s.recall)))
	end
	precision = isempty(pages) ? nothing : sum(p -> p.precision, pages) / length(pages)
	recall = isempty(pages) ? nothing : sum(p -> p.recall, pages) / length(pages)
	(pages = pages, precision = precision, recall = recall, f = precision === nothing ? nothing : f_value(precision, recall), left_out = left_out)
end

"""
	show_baseline_scores([io], scores)

Prints the scores of [`baseline_scores`](@ref): a row for each page and one for all the pages, with the baseline
precision, recall and F-value, then the pages left out.
"""
function show_baseline_scores(io::IO, scores)
	isempty(scores.pages) && return println(io, "No page compared: the authoritative transcription needs ALTO or PAGE files, which give the baselines.")
	percent(x) = string(round(100x; digits = 1), "%")
	println(io, rpad("Page", 26), lpad("Precision", 11), lpad("Recall", 9), lpad("F-value", 9))
	for s in scores.pages
		println(io, rpad(s.name, 26), lpad(percent(s.precision), 11), lpad(percent(s.recall), 9), lpad(percent(s.f), 9))
	end
	println(io, rpad("All pages", 26), lpad(percent(scores.precision), 11), lpad(percent(scores.recall), 9), lpad(percent(scores.f), 9))
	isempty(scores.left_out) || println(io, "Left out (no lines found): ", join(scores.left_out, ", "))
end
show_baseline_scores(scores) = show_baseline_scores(stdout, scores)

# --- OmniDocBench: the text and the reading order --------------------------------------------------------------------

"""
The characters of `text` that OmniDocBench's `clean_string` keeps: those of Python's `\\w`, letters, digits and other
numbers, and the underscore; spaces, punctuation and marks written apart from their letter are left out.
"""
omnidoc_characters(text::AbstractString) = [c for c in text if isletter(c) || isnumeric(c) || c == '_']

"""
	text_edit_distance(compared; form = :NFC) -> NamedTuple

The normalised edit distance of the text read on each page against its authoritative transcription, as OmniDocBench
computes its Text Edit (Ouyang et al., 2025): the characters to insert, delete or replace to turn one into the other,
divided by the number of characters of the longer, from 0 (the same) to 1, on the letters, digits and underscores of each
text alone, as OmniDocBench's `clean_string` keeps them, so that spaces, punctuation and line breaks do not count.
OmniDocBench scores the blocks it matches on a page; a page of a manuscript, with no blocks, is scored as one. Both
texts are first put in Unicode's normalisation form `form`, NFC by default, so that a letter and its accent written
apart or together are the same. `compared` is a vector of `(name, read, truth)`, as [`compare_pages`](@ref) gives.

Gives `pages`, for each page its `name`, `distance`, `edits` and `length` (of the longer text), and `distance`, the
mean of the pages', as OmniDocBench gives the score of all the pages.
"""
function text_edit_distance(compared; form::Symbol = :NFC)
	pages = NamedTuple{(:name, :distance, :edits, :length), Tuple{String, Float64, Int, Int}}[]
	for (name, read, truth) in compared
		a = omnidoc_characters(Base.Unicode.normalize(join(read isa AbstractString ? [read] : read, '\n'), form))
		b = omnidoc_characters(Base.Unicode.normalize(join(truth isa AbstractString ? [truth] : truth, '\n'), form))
		longer = max(length(a), length(b))
		longer == 0 && continue
		edits = edit_distance(a, b)
		push!(pages, (name = String(name), distance = edits / longer, edits = edits, length = longer))
	end
	(pages = pages, distance = isempty(pages) ? nothing : sum(p -> p.distance, pages) / length(pages))
end

"""
	reading_order_distance(found, truth; threshold = 0.5) -> NamedTuple

The order of the lines found on each page, `found` (the `Segmentation`s of [`segment`](@ref), or `Page`s), against the
order of the lines of its authoritative transcription, `truth` (`Page`s read from ALTO or PAGE files), as OmniDocBench
computes its Reading Order Edit (Ouyang et al., 2025) on blocks: each line found matched with a line of the
authoritative transcription by their outlines, as [`line_scores`](@ref) matches them (intersection over union at least
`threshold`, the best pairs first); the numbers of the lines of the authoritative transcription in their order, and those
of the lines matched in the order found; and the edit distance between the two lists, divided by the length of the
longer, from 0 (the same order, every line found) to 1. A line of the authoritative transcription not matched counts as
an edit. Gives `pages`, for each page its `name` and `distance`, and `distance`, the mean of the pages'; and `left_out`,
the pages of the authoritative transcription without outlines or without a page found.
"""
function reading_order_distance(found, truth; threshold::Real = 0.5)
	found_by_name = Dict(page_stem(page.image) => page for page in found)
	pages = NamedTuple{(:name, :distance), Tuple{String, Float64}}[]
	left_out = String[]
	for page in truth
		other = get(found_by_name, page_stem(page.image), nothing)
		truth_polygons = filter(!isnothing, line_polygon.(page.lines))
		if other === nothing || isempty(truth_polygons)
			push!(left_out, basename(page.image))
			continue
		end
		found_polygons = filter(!isnothing, line_polygon.(other.lines))
		push!(pages, (name = basename(page.image), distance = order_edit_distance(truth_polygons, found_polygons, threshold)))
	end
	(pages = pages, distance = isempty(pages) ? nothing : sum(p -> p.distance, pages) / length(pages), left_out = left_out)
end

"""
The edit distance between the order of the outlines `truth` (the numbers 1, 2...) and that of the outlines `found` they
match ([`matched_lines`](@ref), at an intersection over union of at least `threshold`), each outline found by the number
of the outline it matches, those that match none left out; divided by the length of the longer of the two lists.
"""
function order_edit_distance(truth, found, threshold::Real)
	matches = matched_lines(truth, found, threshold)
	order_truth = collect(1:length(truth))
	order_found = [matches[j] for j in eachindex(found) if matches[j] !== nothing]
	edit_distance(order_truth, order_found) / max(length(order_truth), length(order_found))
end

"""To each of the outlines `found`, the number of the outline of `truth` it matches, or `nothing`: intersection over union at least `threshold`, the best pairs first, each once."""
function matched_lines(truth, found, threshold)
	t, f = length(truth), length(found)
	iou = zeros(t, f)
	for i in 1:t, j in 1:f
		LibGEOS.intersects(truth[i], found[j]) || continue
		shared = LibGEOS.area(LibGEOS.intersection(truth[i], found[j]))
		iou[i, j] = shared / (LibGEOS.area(truth[i]) + LibGEOS.area(found[j]) - shared)
	end
	matches = Vector{Union{Nothing, Int}}(nothing, f)
	taken = falses(t)
	for index in sortperm(vec(iou); rev = true)
		i, j = Tuple(CartesianIndices(iou)[index])
		iou[i, j] < threshold && break
		(taken[i] || matches[j] !== nothing) && continue
		taken[i] = true
		matches[j] = i
	end
	matches
end

# --- READ 2016: the mean of the word and character error rates -------------------------------------------------------

"""
	error_rate_mean(read, truth; form = :NFD)

The mean of the word and character error rates of the text `read` against the authoritative transcription `truth`, each
weighed half, by which READ 2016 ranks (Sánchez et al., 2016); the rates as [`error_rates`](@ref) gives them, or
`nothing` when the authoritative transcription is empty.
"""
function error_rate_mean(read, truth; form::Symbol = :NFD)
	rates = error_rates(read, truth; form)
	rates.cer === nothing ? nothing : (rates.wer + rates.cer) / 2
end
