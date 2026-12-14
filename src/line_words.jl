# Beyond Kraken: the words of a line cut apart, each read on its own, for a model trained on images of single
# words, as Gujarati OCR. A line written with spaces between its words is cut at its widest gaps: the ink inside the
# line's outline is found by Otsu's threshold, the gaps between the columns that hold ink are measured, and those
# wider than the gap between words separate words. Not ported from Kraken: Seshat's own.

"""
	reads_words(model) -> Bool

Whether `model` was trained on images of single words, so that [`recognise`](@ref) cuts each line into its words
([`line_words`](@ref)) and reads each word on its own by default: Gujarati OCR; no other published model.
"""
reads_words(model::AbstractRecogniser) = false

"""
	word_gap(gaps, height) -> Float64

The width beyond which a gap between the inked columns of a line separates two words, given the widths of its `gaps`
and the `height` of its ink. Where the gaps fall into two kinds, the narrow ones between the letters of a word and the
wide ones between words, the threshold that best separates them, as Otsu's method separates the two classes of a
histogram, by the variance between them of the logarithms of the widths (each plus one), so that widths are compared
by their ratios and one very wide gap does not make the other gaps between words look narrow: when the wide gaps are
on average at least twice as wide as the narrow ones, and the narrowest of them at least a fifth of the height of the
ink. Otherwise, as on a line whose letters are joined
within each word, as by the headline of Bengali or Devanagari, or a line of one word, three tenths of that height.
"""
function word_gap(gaps::AbstractVector{<:Real}, height::Real)
	fixed = 0.3 * height
	length(gaps) < 2 && return fixed
	sorted = sort(Float64.(gaps))
	logs = log1p.(max.(sorted, 0.0))
	best, split = -1.0, 0
	for k in 1:length(sorted) - 1
		narrow, wide = view(logs, 1:k), view(logs, k + 1:length(logs))
		sorted[k] == sorted[k + 1] && continue
		between = k * (length(sorted) - k) * (sum(wide) / length(wide) - sum(narrow) / length(narrow))^2
		between > best && ((best, split) = (between, k))
	end
	split == 0 && return fixed
	narrow, wide = view(sorted, 1:split), view(sorted, split + 1:length(sorted))
	mean_narrow, mean_wide = sum(narrow) / length(narrow), sum(wide) / length(wide)
	mean_wide >= 2 * max(mean_narrow, 1.0) && first(wide) >= 0.2 * height ? (sorted[split] + first(wide)) / 2 : fixed
end

"""
	line_words(image, line; padding = 0.15, right_to_left = false) -> Vector{TextLine}

The words of the line `line` of `image` (bands, width, height), a horizontal line with spaces between its words, each
as a line of its own, in the order of reading: the ink inside the line's outline, the pixels no lighter than Otsu's
threshold of the grey of the line (`otsu_threshold`); its marks ([`ink_marks`](@ref)); the columns that hold the ink of
marks larger than a quarter of the height of the ink; the gaps between them, those wider than [`word_gap`](@ref)
separating words; and each smaller mark, a dot, a comma or a speck, joined to the word it is within the padding of,
else left out. Each word is the box
of its columns, widened by `padding` times the height of the line's ink on each side, by at most half the gap to its
neighbour, and of the rows of the line's outline over them, with the part of the line's baseline over it; its id is
the line's with `_w` and its number (`l3_w1`, `l3_w2`). Words go from left to right, or from right to left with
`right_to_left`. A line without an outline or ink, or of one word, is returned as it is.
"""
function line_words(image::Array{UInt8, 3}, line::TextLine; padding::Real = 0.15, right_to_left::Bool = false)
	line.boundary === nothing && return [line]
	x0, x1, y0, y1 = outline_box(image, line)
	width, height = x1 - x0, y1 - y0
	(width <= 0 || height <= 0) && return [line]
	inside = polygon_mask([(x - x0, y - y0) for (x, y) in line.boundary], width, height)
	grey = Matrix{UInt8}(undef, width, height)
	for y in 1:height, x in 1:width
		grey[x, y] = round(UInt8, sum(Int(image[b, x0 + x, y0 + y]) for b in axes(image, 1)) / size(image, 1))
	end
	values = grey[inside]
	(isempty(values) || minimum(values) == maximum(values)) && return [line]
	threshold = otsu_threshold(reshape(values, :, 1))
	ink = inside .& (grey .<= threshold)
	# the height of the ink: the rows from the 5th to the 95th percentile of its pixels
	rows = sort!([y for y in 1:height for x in 1:width if ink[x, y]])
	ink_height = rows[clamp(ceil(Int, 0.95 * length(rows)), 1, length(rows))] - rows[clamp(ceil(Int, 0.05 * length(rows)), 1, length(rows))] + 1
	# the marks of ink, the small ones (dots, commas, specks) apart from the others
	marks = ink_marks(ink)
	small(m) = max(length(m.columns), length(m.rows)) <= 0.25 * ink_height
	columns = falses(width)
	for m in marks
		small(m) || (columns[m.columns] .= true)
	end
	# the runs of columns that hold the ink of the other marks
	runs = UnitRange{Int}[]
	x = 1
	while x <= width
		if columns[x]
			start = x
			while x <= width && columns[x]
				x += 1
			end
			push!(runs, start:x - 1)
		else
			x += 1
		end
	end
	isempty(runs) && return [line]
	gaps = [first(runs[k + 1]) - last(runs[k]) - 1 for k in 1:length(runs) - 1]
	gap = word_gap(gaps, ink_height)
	# the words: the runs between the gaps wider than the gap between words
	words = [first(runs[1]):last(runs[1])]
	for k in 1:length(runs) - 1
		gaps[k] > gap ? push!(words, runs[k + 1]) : (words[end] = first(words[end]):last(runs[k + 1]))
	end
	length(words) == 1 && return [line]
	widen = round(Int, padding * ink_height)
	# a small mark in a gap joins the word it is within `widen` of, as a full stop or a comma does; one further from both,
	# a speck between two words, is left out
	for m in marks
		(!small(m) || any(word -> !isdisjoint(word, m.columns), words)) && continue
		distance(word) = max(first(m.columns) - last(word), first(word) - last(m.columns))
		k = argmin(distance.(words))
		distance(words[k]) <= widen && (words[k] = min(first(words[k]), first(m.columns)):max(last(words[k]), last(m.columns)))
	end
	pieces = TextLine[]
	for (k, word) in enumerate(words)
		left = k == 1 ? widen : min(widen, (first(word) - last(words[k - 1]) - 1) ÷ 2)
		right = k == length(words) ? widen : min(widen, (first(words[k + 1]) - last(word) - 1) ÷ 2)
		# 0-based columns of the page, the last one past the word, as outline_box gives them
		a, b = max(x0 + first(word) - 1 - left, x0), min(x0 + last(word) + right, x1)
		covered = [y for y in 1:height if any(view(inside, a - x0 + 1:b - x0, y))]
		top, bottom = y0 + first(covered) - 1, y0 + last(covered)
		boundary = [(a, top), (b, top), (b, bottom), (a, bottom)]
		push!(pieces, TextLine("$(line.id)_w$(k)", clip_baseline(line.baseline, a, b), boundary, ""))
	end
	right_to_left ? reverse!(pieces) : pieces
end

"""
	ink_marks(ink) -> Vector{@NamedTuple{columns::UnitRange{Int}, rows::UnitRange{Int}, pixels::Int}}

The marks of `ink` (columns, rows), a `BitMatrix` of the pixels of ink: its sets of pixels joined by their sides or
corners, each with the columns and rows it spans and its number of pixels.
"""
function ink_marks(ink::AbstractMatrix{Bool})
	width, height = size(ink)
	seen = falses(width, height)
	marks = @NamedTuple{columns::UnitRange{Int}, rows::UnitRange{Int}, pixels::Int}[]
	stack = Tuple{Int, Int}[]
	for y in 1:height, x in 1:width
		(ink[x, y] && !seen[x, y]) || continue
		seen[x, y] = true
		push!(stack, (x, y))
		left, right, top, bottom, pixels = x, x, y, y, 0
		while !isempty(stack)
			(a, b) = pop!(stack)
			pixels += 1
			left, right, top, bottom = min(left, a), max(right, a), min(top, b), max(bottom, b)
			for dy in -1:1, dx in -1:1
				c, d = a + dx, b + dy
				(1 <= c <= width && 1 <= d <= height && ink[c, d] && !seen[c, d]) || continue
				seen[c, d] = true
				push!(stack, (c, d))
			end
		end
		push!(marks, (columns = left:right, rows = top:bottom, pixels = pixels))
	end
	marks
end

# The part of the polyline `baseline` between the columns `a` and `b`, its ends where it crosses them
function clip_baseline(baseline::Vector{NTuple{2, Int}}, a::Int, b::Int)
	isempty(baseline) && return baseline
	points = sort(baseline; by = first)
	at(x) = begin
		x <= first(points[1]) && return points[1][2]
		x >= first(points[end]) && return points[end][2]
		k = findlast(p -> first(p) <= x, points)
		(xa, ya), (xb, yb) = points[k], points[k + 1]
		xb == xa ? ya : round(Int, ya + (yb - ya) * (x - xa) / (xb - xa))
	end
	[(a, at(a)); [p for p in points if a < first(p) < b]; (b, at(b))]
end

"""
	join_words(predictions, image, lines, pieces) -> Vector{Prediction}

The prediction of each of `lines` of `image` from those of its words (`pieces[i]`, the words of `lines[i]` from
[`line_words`](@ref), read in that order in `predictions`): their texts joined by spaces, a word read as nothing left
out; their characters, colours and positions, each position along the line from the start of the line's box, a space
between two words where the gap between them is; the steps of the network along the line not known (0).
"""
function join_words(predictions::AbstractVector{Prediction}, image::Array{UInt8, 3}, lines::AbstractVector{TextLine},
		pieces::AbstractVector{<:AbstractVector{TextLine}})
	joined = Prediction[]
	k = 0
	for (line, words) in zip(lines, pieces)
		read = predictions[k + 1:k + length(words)]
		k += length(words)
		length(words) == 1 && words[1] === line && (push!(joined, read[1]); continue)
		start = line.boundary === nothing ? 0 : first(outline_box(image, line))
		characters, colours, positions = Character[], Symbol[], NTuple{2, Int}[]
		known = all(p -> length(p.positions) == length(p.characters), read)
		previous_end = nothing
		for (word, prediction) in zip(words, read)
			isempty(prediction.characters) && continue
			offset = first(outline_box(image, word)) - start
			if !isempty(characters)
				push!(characters, Character(" ", 0, 0, 1.0f0))
				push!(colours, :none)
				known && push!(positions, (previous_end, offset))
			end
			append!(characters, prediction.characters)
			append!(colours, prediction.colours)
			known && append!(positions, [(a + offset, b + offset) for (a, b) in prediction.positions])
			previous_end = known && !isempty(prediction.positions) ? last(prediction.positions[end]) + offset : offset
		end
		decoding = isempty(read) ? "" : read[1].decoding
		push!(joined, Prediction(line.id, transcription(characters), characters, colours, known ? positions : NTuple{2, Int}[], 0, decoding))
	end
	joined
end
