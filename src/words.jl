# Ported in part from Kraken 7.2 (kraken/lib/segmentation.py, kraken/containers.py, kraken/serialization.py and its
# ALTO and PAGE templates), Copyright Benjamin Kiessling, Apache License 2.0: see NOTICE.md.
# The words of the text read, written into an ALTO or PAGE file as Kraken writes them after recognition: each word and
# each run of spaces with its outline, cut out of its line's outline at the columns where its characters were read,
# and each character with its own. Beyond Kraken, each word carries the colour of its ink: red, or struck through in
# red, as ALTO and PAGE can say and Kraken never writes.

"""
The column of the line image `cut` (bands, width, height) at the step `step` (from 1) of the network's output, of
`steps` in all, as a distance along the baseline: by default the steps spread evenly over the width of `cut`.
"""
step_position(model::AbstractRecogniser, cut::Array{UInt8, 3}, steps::Integer, step::Integer) =
	clamp(round(Int, (step - 1) * size(cut, 2) / steps), 0, size(cut, 2) - 1)

step_position(model::LineRecogniser, cut::Array{UInt8, 3}, steps::Integer, step::Integer) =
	padded_step_position(model.height, cut, steps, step)

# Kraken's `_scale_val`: the step scaled to the network's input, the line scaled to `model_height` and padded with 16
# columns on each side, less that padding, scaled to the line image
function padded_step_position(model_height::Integer, cut::Array{UInt8, 3}, steps::Integer, step::Integer)
	width, height = size(cut, 2), size(cut, 3)
	padded = trunc(Int, width * model_height / height) + 32
	net_scale, in_scale = padded / steps, width / (padded - 32)
	round(Int, min(max(((step - 1) * net_scale - 16) * in_scale, 0), width - 1))
end

"""Whether `point` is strictly inside `polygon`, by ray casting, a point on its boundary outside: Kraken's `_point_in_polygon`."""
function point_in_polygon(point, polygon)
	x, y = Float64(point[1]), Float64(point[2])
	n = length(polygon)
	inside = false
	j = n
	for i in 1:n
		xi, yi = Float64(polygon[i][1]), Float64(polygon[i][2])
		xj, yj = Float64(polygon[j][1]), Float64(polygon[j][2])
		if min(yi, yj) <= y <= max(yi, yj) && min(xi, xj) <= x <= max(xi, xj) && abs((xj - xi) * (y - yi) - (yj - yi) * (x - xi)) < 1e-10
			return false
		end
		if (yi > y) != (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi
			inside = !inside
		end
		j = i
	end
	inside
end

"""The nearest point where the ray from `origin` along `direction` meets an edge of `polygon`, or `nothing`: Kraken's `_ray_boundary_intersection`."""
function ray_boundary_intersection(origin::Vector{Float64}, direction::Vector{Float64}, polygon)
	best_t, best = Inf, nothing
	n = length(polygon)
	for i in 1:n
		p1 = Float64[polygon[i][1], polygon[i][2]]
		p2 = Float64[polygon[mod1(i + 1, n)][1], polygon[mod1(i + 1, n)][2]]
		edge = p2 - p1
		denom = direction[1] * edge[2] - direction[2] * edge[1]
		abs(denom) < eps(Float64) && continue
		diff = p1 - origin
		t = (diff[1] * edge[2] - diff[2] * edge[1]) / denom
		u = (diff[1] * direction[2] - diff[2] * direction[1]) / denom
		if t >= 0 && 0 <= u <= 1 && t < best_t
			best_t, best = t, origin + t * direction
		end
	end
	best
end

"""
The point where the ray from `point` along `direction`, turned by `sign` (1 or -1), first meets an edge of `polygon`,
in the order of its edges, as Kraken's `_test_intersect` finds it, or `nothing` when it meets none.
"""
function ray_crossing(point::NTuple{2, Float64}, direction::NTuple{2, Float64}, sign::Float64, polygon)
	n = length(polygon)
	# NumPy's `(uv * dir * (1, -1))[::-1]` with dir = (1, -1), then (-1, 1)
	w = (direction[2] * sign, direction[1] * sign)
	@inbounds for i in 1:n
		previous = polygon[i == 1 ? n : i - 1]
		u = (point[1] - Float64(previous[1]), point[2] - Float64(previous[2]))
		v = (Float64(polygon[i][1] - previous[1]), Float64(polygon[i][2] - previous[2]))
		z = v[1] * w[1] + v[2] * w[2]
		t1 = (v[1] * u[2] - v[2] * u[1]) / (z + eps(Float64))
		t2 = (u[1] * w[1] + u[2] * w[2]) / (z + eps(Float64))
		# the first edge in order, not the nearest, as NumPy's `np.where(t1 >= 0)[0].min()` takes it; the point along
		# `uv * dir`, dir = (1, -1), then (-1, 1)
		0.0 <= t2 <= 1.0 && t1 >= 0 && return (point[1] + t1 * (direction[1] * (sign * 1.0)), point[2] + t1 * (direction[2] * (sign * -1.0)))
	end
	nothing
end

"""
The two points where the rays from `point` along `direction` and against it first meet the edges of `polygon`, in the
order of its edges, as Kraken's `_test_intersect` finds them (four numbers), or `nothing` when a ray meets none.
"""
function test_intersect(point::NTuple{2, Float64}, direction::NTuple{2, Float64}, polygon)
	a = ray_crossing(point, direction, 1.0, polygon)
	a === nothing && return nothing
	b = ray_crossing(point, direction, -1.0, polygon)
	b === nothing && return nothing
	(a[1], a[2], b[1], b[2])
end

"""
The baseline of a line, its ends extended to its outline `boundary` where they lie inside it, with the distance along
it of each of its points: what Kraken's `precompute_polygon_sections` computes once for the cuts of a line.
"""
function extended_baseline(baseline, boundary)
	bl = [Int[p[1], p[2]] for p in baseline]
	for (tip, next) in ((1, 2), (length(bl), length(bl) - 1))
		point_in_polygon(bl[tip], boundary) || continue
		hit = ray_boundary_intersection(Float64.(bl[tip]), Float64.(bl[tip] - bl[next]), boundary)
		# Kraken's fallback, Shapely's nearest point of the outline, is the point itself, inside it
		hit === nothing || (bl[tip] = trunc.(Int, hit))
	end
	dists = cumsum([0.0; [hypot(bl[i + 1][1] - bl[i][1], bl[i + 1][2] - bl[i][2]) for i in 1:length(bl) - 1]])
	bl, dists
end

"""
The outline of the part of a line between the distances `d1` and `d2` along its baseline: the points where the
perpendiculars to the baseline there meet the line's outline `boundary`, as Kraken's `BaselineOCRRecord` cuts a
character or a run of them; `bl` and `dists` from `extended_baseline`.
"""
function polygon_section(bl, dists, boundary, d1::Real, d2::Real)
	length_ = dists[end]
	clamped(d) = min(length_ - eps(Float64), d == 0 ? eps(Float64) : Float64(d))
	function crossing(d)
		k = searchsortedfirst(dists, d)
		start = (Float64(bl[k - 1][1]), Float64(bl[k - 1][2]))
		stop = (Float64(bl[k][1]), Float64(bl[k][2]))
		direction = (stop[1] - start[1], stop[2] - start[2])
		len = hypot(direction[1], direction[2])
		unit = len < eps(Float64) ? direction : (direction[1] / len, direction[2] / len)
		at = (start[1] + (d - dists[k - 1]) * unit[1], start[2] + (d - dists[k - 1]) * unit[2])
		points = test_intersect(at, (unit[2], unit[1]), boundary)
		points === nothing ? (nothing, at) : (round.(points), at)
	end
	(p1, at1), (p2, at2) = crossing(clamped(d1)), crossing(clamped(d2))
	if p1 === nothing || p2 === nothing
		# Kraken's `compute_polygon_section` falls back to the two points on the baseline
		return [(trunc(Int, at1[1]), trunc(Int, at1[2])), (trunc(Int, at2[1]), trunc(Int, at2[2]))]
	end
	a, b = Int.(p1), Int.(p2)
	[(a[1], a[2]), (a[3], a[4]), (b[3], b[4]), (b[1], b[2])]
end

"""The box (x0, y0, x1, y1) of all the points of `polygons`: Kraken's `max_bbox`."""
function max_bbox(polygons)
	xs = [p[1] for polygon in polygons for p in polygon]
	ys = [p[2] for polygon in polygons for p in polygon]
	(minimum(xs), minimum(ys), maximum(xs), maximum(ys))
end

"""A segment of a line read: a word, or a run of spaces, with its characters' indices."""
struct Segment
	text::String
	characters::UnitRange{Int}
	space::Bool
end

"""The segments of `characters`: the runs of spaces and the runs of other characters, as Kraken splits a line with `(\\s+)`."""
function segments(characters::Vector{Character})
	out = Segment[]
	for (k, c) in enumerate(characters)
		space = all(isspace, c.text)
		if !isempty(out) && out[end].space == space
			out[end] = Segment(out[end].text * c.text, first(out[end].characters):k, space)
		else
			push!(out, Segment(c.text, k:k, space))
		end
	end
	out
end

"""Kraken's rounding of a confidence to 4 digits, as Jinja's `round(4)` prints it."""
confidence_text(x::Real) = string(round(Float64(x); digits = 4))

"""The ID of ALTO's text style of red ink, which a word in red names."""
const RED_STYLE = "red_ink"

"""
	write_texts(source, destination, predictions::Vector{Prediction}; image = nothing) -> destination

Write the ALTO or PAGE file `source` to `destination` with the text read on each of its lines that `predictions` has
(by line id), as Kraken writes the text read: word by word, each word and each run of spaces with its outline, cut
out of the line's outline where its characters were read, and each character with its own outline and confidence.
Beyond Kraken, a word in red ink (`:red`) is red, and one struck through in red (`:struck`) is struck through: in ALTO,
a `String` naming the `TextStyle` `red_ink` (`FONTCOLOR="FF0000"`) in `STYLEREFS`, or with `STYLE="strikethrough"`;
in PAGE, a `Word` with a `TextStyle` of `textColour="red"` or `strikethrough="true"`. Everything else of the file is
kept; the predictions are those of the lines of `source`, read by [`recognise`](@ref), which gives each character its
position along the baseline as Kraken does; a line without them, or without an outline, gets its text in one `String`
(ALTO) or its `TextEquiv` alone (PAGE). With `image`, the file names that image instead. `outlines`, the outlines of
the words of the lines of `source` ([`line_outlines`](@ref)), saves cutting them again when they are at hand.
"""
function write_texts(source::AbstractString, destination::AbstractString, predictions::Vector{Prediction};
		image::Union{Nothing, AbstractString} = nothing, outlines::Union{Nothing, AbstractDict} = nothing)
	outlines = outlines === nothing ? line_outlines(read_page(source).lines, predictions) : outlines
	predicted = Dict(p.id => p for p in predictions)
	doc = EzXML.readxml(source)
	root = EzXML.root(doc)
	alto = EzXML.nodename(root) == "alto"
	counters = [0, 0]  # Kraken's numbering of the segments and characters of a page, from 0
	red = false
	for node in EzXML.findall(".//*[local-name()='TextLine']", root, NO_NAMESPACES)
		id = attribute(node, alto ? "ID" : "id")
		(id === nothing || !haskey(predicted, id) || !haskey(outlines, id)) && continue
		prediction = predicted[id]
		red |= any(==(:red), prediction.colours)
		alto ? write_alto_words!(node, prediction, outlines[id], counters) : write_page_words!(node, prediction, outlines[id], counters)
	end
	alto && red && add_red_style!(root)
	if image !== nothing
		if alto
			file = first_descendant(root, "fileName")
			file === nothing && throw(ArgumentError("No image file name in the ALTO file."))
			EzXML.setnodecontent!(file, image)
		else
			first_descendant(root, "Page")["imageFilename"] = image
		end
	end
	write(destination, doc)
	destination
end

"""
The outlines of a line read, as Kraken cuts them out of the line's outline: `cuts`, the outline of each character;
`segments`, its words and runs of spaces ([`segments`](@ref)); and `segment_cuts`, the outline of each segment.
"""
struct WordOutlines
	cuts::Vector{Vector{NTuple{2, Int}}}
	segments::Vector{Segment}
	segment_cuts::Vector{Vector{NTuple{2, Int}}}
end

"""
The outlines of the characters and segments of `prediction` on its line, or `nothing` for a line read with no
character, without the positions of its characters, or without an outline.
"""
function word_outlines(line::TextLine, prediction::Prediction)
	(isempty(prediction.characters) || line.boundary === nothing ||
		length(prediction.positions) != length(prediction.characters)) && return nothing
	bl, dists = extended_baseline(line.baseline, line.boundary)
	cuts = [polygon_section(bl, dists, line.boundary, p...) for p in prediction.positions]
	parts = segments(prediction.characters)
	segment_cuts = map(parts) do s
		ends = (d for k in s.characters for d in prediction.positions[k])
		polygon_section(bl, dists, line.boundary, minimum(ends), maximum(ends))
	end
	WordOutlines(cuts, parts, segment_cuts)
end

"""
The outlines of each line of `lines` that `predictions` read, under its id ([`word_outlines`](@ref)): computed once for
a page, for the ALTO, PAGE and hOCR files written of it.
"""
function line_outlines(lines, predictions)
	predicted = Dict(p.id => p for p in predictions)
	Dict{String, Union{Nothing, WordOutlines}}(line.id => word_outlines(line, predicted[line.id]) for line in lines if haskey(predicted, line.id))
end

"""The colour of a segment's ink, that of its characters: `:red`, `:struck` or neither."""
segment_colour(prediction::Prediction, s::Segment) =
	s.space || isempty(prediction.colours) ? :none : prediction.colours[first(s.characters)]

"""The ALTO `TextLine` `node` with the words of `prediction`, as Kraken's ALTO template writes them."""
function write_alto_words!(node, prediction::Prediction, outlines::Union{Nothing, WordOutlines}, counters::Vector{Int})
	for c in [c for c in EzXML.eachelement(node) if EzXML.nodename(c) in ("String", "SP", "HYP")]
		EzXML.unlink!(c)
	end
	if outlines === nothing
		EzXML.addelement!(node, "String")["CONTENT"] = prediction.text
		return
	end
	cuts = outlines.cuts
	for (n, s) in enumerate(outlines.segments)
		x0, y0, x1, y1 = max_bbox(cuts[s.characters])
		box(e) = (e["HPOS"] = string(x0); e["VPOS"] = string(y0); e["WIDTH"] = string(x1 - x0); e["HEIGHT"] = string(y1 - y0))
		# ALTO forbids a space before the first String, so Kraken writes a leading run of spaces as a String
		if s.space && n > 1
			sp = EzXML.addelement!(node, "SP")
			sp["ID"] = "segment_$(counters[1])"
			box(sp)
		else
			word = EzXML.addelement!(node, "String")
			word["ID"] = "segment_$(counters[1])"
			word["CONTENT"] = s.text
			box(word)
			word["WC"] = confidence_text(sum(Float64(prediction.characters[k].confidence) for k in s.characters) / length(s.characters))
			colour = segment_colour(prediction, s)
			colour === :red && (word["STYLEREFS"] = RED_STYLE)
			colour === :struck && (word["STYLE"] = "strikethrough")
			EzXML.addelement!(EzXML.addelement!(word, "Shape"), "Polygon")["POINTS"] = join((v for p in outlines.segment_cuts[n] for v in p), ' ')
			for k in s.characters
				c = prediction.characters[k]
				gx0, gy0, gx1, gy1 = max_bbox([cuts[k]])
				glyph = EzXML.addelement!(word, "Glyph")
				glyph["ID"] = "char_$(counters[2] + k - first(s.characters))"
				glyph["CONTENT"] = c.text
				glyph["HPOS"], glyph["VPOS"], glyph["WIDTH"], glyph["HEIGHT"] = string(gx0), string(gy0), string(gx1 - gx0), string(gy1 - gy0)
				glyph["GC"] = confidence_text(c.confidence)
				EzXML.addelement!(EzXML.addelement!(glyph, "Shape"), "Polygon")["POINTS"] = join((v for p in cuts[k] for v in p), ' ')
			end
		end
		counters[1] += 1
		counters[2] += length(s.characters)
	end
end

"""The PAGE `TextLine` `node` with the words of `prediction`, as Kraken's PAGE template writes them."""
function write_page_words!(node, prediction::Prediction, outlines::Union{Nothing, WordOutlines}, counters::Vector{Int})
	for c in [c for c in EzXML.eachelement(node) if EzXML.nodename(c) in ("Word", "TextEquiv")]
		EzXML.unlink!(c)
	end
	# the words and the line's text go after its outline and baseline, before its style, user data and labels
	anchor = nothing
	for c in EzXML.eachelement(node)
		EzXML.nodename(c) in ("AlternativeImage", "Coords", "Baseline") && (anchor = c)
	end
	function place(name)
		element = EzXML.ElementNode(name)
		if anchor === nothing
			head = EzXML.hasnode(node) ? EzXML.firstnode(node) : nothing
			head === nothing ? EzXML.link!(node, element) : EzXML.linkprev!(head, element)
		else
			EzXML.linknext!(anchor, element)
		end
		anchor = element
		element
	end
	function fill_equiv!(equiv, text, conf)
		conf === nothing || (equiv["conf"] = conf)
		EzXML.addelement!(equiv, "Unicode", text)
	end
	text_equiv!(parent, text, conf) = fill_equiv!(EzXML.addelement!(parent, "TextEquiv"), text, conf)
	if outlines === nothing
		isempty(prediction.text) || fill_equiv!(place("TextEquiv"), prediction.text, nothing)
		return
	end
	cuts = outlines.cuts
	for (n, s) in enumerate(outlines.segments)
		word = place("Word")
		word["id"] = "segment_$(counters[1])"
		EzXML.addelement!(word, "Coords")["points"] = join(("$(p[1]),$(p[2])" for p in outlines.segment_cuts[n]), ' ')
		for k in s.characters
			c = prediction.characters[k]
			glyph = EzXML.addelement!(word, "Glyph")
			glyph["id"] = "char_$(counters[2] + k - first(s.characters))"
			EzXML.addelement!(glyph, "Coords")["points"] = join(("$(p[1]),$(p[2])" for p in cuts[k]), ' ')
			text_equiv!(glyph, c.text, confidence_text(c.confidence))
		end
		text_equiv!(word, s.text, confidence_text(sum(Float64(prediction.characters[k].confidence) for k in s.characters) / length(s.characters)))
		colour = segment_colour(prediction, s)
		colour === :red && (EzXML.addelement!(word, "TextStyle")["textColour"] = "red")
		colour === :struck && (EzXML.addelement!(word, "TextStyle")["strikethrough"] = "true")
		counters[1] += 1
		counters[2] += length(s.characters)
	end
	mean = sum(Float64(c.confidence) for c in prediction.characters) / length(prediction.characters)
	fill_equiv!(place("TextEquiv"), prediction.text, confidence_text(mean))
end

"""The ALTO document `root` with the `TextStyle` of red ink in its `Styles`, made after its `Description` if missing."""
function add_red_style!(root)
	styles = first_child(root, "Styles")
	if styles === nothing
		styles = EzXML.ElementNode("Styles")
		description = first_child(root, "Description")
		if description === nothing
			EzXML.linkprev!(EzXML.firstelement(root), styles)
		else
			EzXML.linknext!(description, styles)
		end
	end
	any(c -> EzXML.nodename(c) == "TextStyle" && attribute(c, "ID") == RED_STYLE, EzXML.eachelement(styles)) && return
	style = EzXML.addelement!(styles, "TextStyle")
	style["ID"] = RED_STYLE
	style["FONTCOLOR"] = "FF0000"
end
