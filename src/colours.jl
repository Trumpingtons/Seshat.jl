# Beyond Kraken: the colour of the ink of each word read. A model Kraken runs reads a line in grey and returns its text alone; the
# words a scribe wrote in red (rubrication: running titles, the start of a section, the authorities cited and where to
# find them) come out as the others, and so do the words struck through with a red line (corrections). Seshat
# measures, on the line image in colour that Kraken cuts out, the ink under each word read, and tells red ink from
# black, and black ink struck through in red. Not ported from Kraken: Seshat's own.

"""
	INK_LIGHTNESS

How much darker than the paper of its line a pixel must be to count as ink: its lightness at most this share of the
paper's (0.8). The paper is the median colour of the line image, whose pixels are mostly paper.
"""
const INK_LIGHTNESS = 0.8

"""
	RED_INK

How a pixel of ink counts as red: its red at least `paper` (0.55) of the paper's red, as the red of black or brown ink
is not, and its green and blue at most `green` (0.65) and `blue` (0.75) of its own red, as those of paper and of brown
ink are not.
"""
const RED_INK = (paper = 0.55, green = 0.65, blue = 0.75)

"""
	STRUCK_INK

How black ink struck through with a red line, a correction, is told: its red is at least `share` (0.03) of its ink but
less than half; the red crosses at least `columns` (0.5) of the columns that hold its black ink; and most of the red
(the rows from its 10th to its 90th percentile) lies in a band at most `height` (0.3) of the height of the black ink
(the same percentiles), its middle within that height.
"""
const STRUCK_INK = (share = 0.03, columns = 0.5, height = 0.3)

"""The lightness of a pixel of red `r`, green `g` and blue `b` (0 to 255), as Pillow's conversion to grey weighs them."""
lightness(r, g, b) = (299r + 587g + 114b) / 1000

"""
	paper_colour(cut) -> NTuple{3, Float64}

The colour of the paper of the line image `cut` (3, width, height): the median of each band over its pixels that are
not black, as `cut_line` makes the pixels outside the line's outline; each median taken from the counts of the band's
256 values, without sorting the pixels.
"""
function paper_colour(cut::Array{UInt8, 3})
	counts = zeros(Int, 256, 3)
	n = 0
	@inbounds for y in axes(cut, 3), x in axes(cut, 2)
		r, g, b = cut[1, x, y], cut[2, x, y], cut[3, x, y]
		r | g | b == 0x00 && continue
		counts[Int(r) + 1, 1] += 1
		counts[Int(g) + 1, 2] += 1
		counts[Int(b) + 1, 3] += 1
		n += 1
	end
	n == 0 && return (255.0, 255.0, 255.0)
	(band_median(counts, 1, n), band_median(counts, 2, n), band_median(counts, 3, n))
end

"""The median of the `n` values of band `band` that `counts` counts, value by value from 0 to 255."""
function band_median(counts::Matrix{Int}, band::Int, n::Int)
	function kth(k)
		seen = 0
		for v in 1:256
			seen += counts[v, band]
			seen >= k && return v - 1
		end
		255
	end
	isodd(n) ? Float64(kth((n + 1) ÷ 2)) : (kth(n ÷ 2) + kth(n ÷ 2 + 1)) / 2
end

"""
	ink_colour(cut, columns, paper; red_share = 0.5, minimum_ink = 20) -> Symbol

The colour of the ink in `columns` of the line image `cut` (3, width, height), whose paper is of colour `paper`:
`:red` when at least `red_share` of its pixels of ink are red (`RED_INK`); `:struck` when it is black ink struck
through with a red line (`STRUCK_INK`); `:black` otherwise; and `:none` when it has fewer than `minimum_ink` pixels of
ink, too few to tell.
"""
function ink_colour(cut::Array{UInt8, 3}, columns::AbstractUnitRange{Int}, paper::NTuple{3, Float64};
		red_share::Real = 0.5, minimum_ink::Integer = 20)
	dark = INK_LIGHTNESS * lightness(paper...)
	red_rows, black_rows = Int[], Int[]
	red_columns, black_columns = Set{Int}(), Set{Int}()
	for y in axes(cut, 3), x in columns
		r, g, b = Int(cut[1, x, y]), Int(cut[2, x, y]), Int(cut[3, x, y])
		r | g | b == 0 && continue
		if r >= RED_INK.paper * paper[1] && g <= RED_INK.green * r && b <= RED_INK.blue * r
			push!(red_rows, y)
			push!(red_columns, x)
		elseif lightness(r, g, b) <= dark
			push!(black_rows, y)
			push!(black_columns, x)
		end
	end
	ink = length(red_rows) + length(black_rows)
	ink < minimum_ink && return :none
	length(red_rows) >= red_share * ink && return :red
	struck(red_rows, black_rows, red_columns, black_columns, ink) ? :struck : :black
end

"""The rows from the 10th to the 90th percentile of `rows`."""
function middle_rows(rows::Vector{Int})
	sorted = sort(rows)
	at(p) = sorted[clamp(round(Int, p * (length(sorted) - 1)) + 1, 1, length(sorted))]
	at(0.1), at(0.9)
end

"""Whether black ink, with `red_rows` and `black_rows` the rows of its pixels of each ink, is struck through in red (`STRUCK_INK`)."""
function struck(red_rows::Vector{Int}, black_rows::Vector{Int}, red_columns::Set{Int}, black_columns::Set{Int}, ink::Int)
	(isempty(black_rows) || length(red_rows) < STRUCK_INK.share * ink) && return false
	length(intersect(red_columns, black_columns)) >= STRUCK_INK.columns * length(black_columns) || return false
	red_top, red_bottom = middle_rows(red_rows)
	black_top, black_bottom = middle_rows(black_rows)
	middle = (red_top + red_bottom) / 2
	red_bottom - red_top + 1 <= STRUCK_INK.height * (black_bottom - black_top + 1) && black_top <= middle <= black_bottom
end

"""
	cut_columns(model::AbstractRecogniser, cut, steps, first, last) -> UnitRange{Int}

The columns of the line image `cut` (bands, width, height) under the steps `first` to `last` (which may fall between
two steps) of the network's output, of `steps` in all. By default the steps are spread evenly over the width of `cut`.
"""
function cut_columns(model::AbstractRecogniser, cut::Array{UInt8, 3}, steps::Integer, first::Real, last::Real)
	width = size(cut, 2)
	clamp(floor(Int, (first - 1) * width / steps) + 1, 1, width):clamp(ceil(Int, last * width / steps), 1, width)
end

# Kraken's line image is the cut line scaled to the model's height and padded with 16 columns on each side, and the
# network's steps are spread evenly over that image (see `line_image`)
function cut_columns(model::LineRecogniser, cut::Array{UInt8, 3}, steps::Integer, first::Real, last::Real)
	width, height = size(cut, 2), size(cut, 3)
	scaled = trunc(Int, width * model.height / height)
	padded = scaled + 32
	column(step) = (step * padded / steps - 16) * width / scaled
	clamp(floor(Int, column(first - 1)) + 1, 1, width):clamp(ceil(Int, column(last)), 1, width)
end

"""
	word_colours(model, cut, steps, characters; red_share = 0.5) -> Vector{Symbol}

The colour of the ink of each of `characters`, read from the line image `cut` (3, width, height) by `model` in `steps`
steps, `:red`, `:black` or `:struck` (`ink_colour`): each word, a run of characters that are not spaces, measured as one (`ink_colour`) on the columns from halfway
after the character read before it to halfway before the one read after it, and its colour given to each of its
characters; a space is `:none`.
"""
function word_colours(model::AbstractRecogniser, cut::Array{UInt8, 3}, steps::Integer, characters::Vector{Character};
		red_share::Real = 0.5)
	colours = fill(:none, length(characters))
	paper = paper_colour(cut)
	word = Int[]
	function measure()
		isempty(word) && return
		lo, hi = minimum(characters[k].first for k in word), maximum(characters[k].last for k in word)
		others = setdiff(eachindex(characters), word)
		before = [characters[k].last for k in others if characters[k].last < lo]
		after = [characters[k].first for k in others if characters[k].first > hi]
		left = isempty(before) ? 1 : (maximum(before) + lo) / 2
		right = isempty(after) ? steps : (hi + minimum(after)) / 2
		colour = ink_colour(cut, cut_columns(model, cut, steps, left, right), paper; red_share)
		colours[word] .= colour
		empty!(word)
	end
	for (k, character) in enumerate(characters)
		if all(isspace, character.text)
			measure()
		else
			push!(word, k)
		end
	end
	measure()
	colours
end

"""
	ink_colours(model, page, predictions; red_share = 0.5) -> Vector{Prediction}

The `predictions` that `model` read on the lines of `page` (`recognise` with `colours = false`), each with the colour
of the ink of its words, measured on the page image in colour as `recognise` measures it by default (`word_colours`):
each line is cut out of the image again, as for reading it, and its words measured on the columns where the network
read their characters, without reading the line again. A word is red when at least `red_share` of its ink is red. A
line not read, or a page in grey, keeps `:none`. The lines are measured on Julia's threads.
"""
function ink_colours(model::AbstractRecogniser, page::Page, predictions::AbstractVector{Prediction}; red_share::Real = 0.5)
	length(predictions) == length(page.lines) || throw(ArgumentError("$(length(predictions)) predictions for $(length(page.lines)) lines"))
	0 < red_share <= 1 || throw(ArgumentError("red_share is above 0 and at most 1, not $red_share."))
	image = read_image(page.image)
	coloured = Vector{Prediction}(undef, length(predictions))
	Threads.@threads :dynamic for i in eachindex(predictions)
		p, line = predictions[i], page.lines[i]
		inks = fill(:none, length(p.characters))
		if p.steps > 0 && size(image, 1) == 3 && line.boundary !== nothing
			cut = try
				cut_line(image, line.baseline, line.boundary)
			catch error
				error isa ArgumentError || rethrow()
				nothing
			end
			cut === nothing || (inks = word_colours(model, cut, p.steps, p.characters; red_share))
		end
		coloured[i] = Prediction(p.id, p.text, p.characters, inks, p.positions, p.steps, p.decoding)
	end
	coloured
end
