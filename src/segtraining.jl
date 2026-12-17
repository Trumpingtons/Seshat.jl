# Ported from Kraken 7.2 (kraken/lib/dataset/segmentation.py, kraken/train/blla.py, kraken/train/losses.py,
# kraken/lib/segmentation_metrics.py, kraken/lib/xml/alto.py, kraken/lib/xml/page.py), Copyright Benjamin Kiessling,
# Apache License 2.0: see NOTICE.md.
# Ported in part from scikit-image 0.26 (skimage.draw.polygon), Copyright the scikit-image team, BSD 3-Clause License;
# from Shapely 2.1 (shapely.ops.split), Copyright Sean C. Gillies and the Shapely contributors, BSD 3-Clause License;
# and from torchmetrics 1.9 (multilabel accuracy and Jaccard index), Copyright the Lightning team, Apache License 2.0:
# see NOTICE.md.
# Training a segmentation model in Kraken's format, such as BLLA, as Kraken 7.2's `ketos segtrain` trains it: the
# layout of each page (its baselines and regions, each of a kind), drawn as Kraken draws its targets, one map for each
# class of the model's output, the loss of the network's output against them (binary cross-entropy and soft Dice), its
# gradient, by the backward pass of each layer, the steps of the training and Kraken's validation metrics.

"""
	PageLayout

The layout of a page as a segmentation model learns it, read from an ALTO or PAGE file by [`read_layout`](@ref): the
path of its `image`; its `lines`, each with its baseline and its kind (`"default"` when the file gives none); and its
`regions`, each with its kind and outline, in the order of the file.
"""
struct PageLayout
	image::String
	lines::Vector{NamedTuple{(:baseline, :kind), Tuple{Vector{NTuple{2, Int}}, String}}}
	regions::Vector{Region}
end

Base.show(io::IO, layout::PageLayout) =
	print(io, "PageLayout(", repr(basename(layout.image)), ", ", length(layout.lines), " lines, ", length(layout.regions), " regions)")

# The kind of each ALTO region element without one, as Kraken names it (kraken/lib/xml/common.py)
const ALTO_REGION_KINDS = Dict("TextBlock" => "text", "Illustration" => "illustration", "GraphicalElement" => "graphic",
	"ComposedBlock" => "composed")

# and of each PAGE region element
const PAGE_REGION_KINDS = Dict("TextRegion" => "text", "ImageRegion" => "image", "LineDrawingRegion" => "line drawing",
	"GraphicRegion" => "graphic", "TableRegion" => "table", "ChartRegion" => "chart", "MapRegion" => "map",
	"SeparatorRegion" => "separator", "MathsRegion" => "maths", "ChemRegion" => "chem", "MusicRegion" => "music",
	"AdvertRegion" => "advert", "NoiseRegion" => "noise", "UnknownRegion" => "unknown", "CustomRegion" => "custom")

"""The name of an element without its namespace."""
local_name(node) = last(split(EzXML.nodename(node), ':'))

"""
The tags an ALTO element refers to (`TAGREFS`), as Kraken's `parse_alto_tagrefs` gathers them: the labels of each type
of tag, a tag with a label and no type being of type `"type"`.
"""
function alto_tags(tags::Dict{String, Tuple{String, String}}, refs)
	found = Dict{String, Vector{String}}()
	refs === nothing && return found
	for ref in split(refs)
		kind, label = get(tags, ref, ("", ""))
		isempty(kind) && isempty(label) && continue
		push!(get!(found, isempty(kind) ? "type" : kind, String[]), label)
	end
	found
end

"""The value of `key` in the first entry of `name` of a PAGE `custom` attribute, as Kraken's `parse_page_custom` reads it."""
function page_custom(custom, name::AbstractString, key::AbstractString)
	custom === nothing && return nothing
	for chunk in split(custom, '}')
		isempty(strip(chunk)) && continue
		occursin('{', chunk) || continue
		tag, values = split(chunk, '{'; limit = 2)
		strip(tag) == name || continue
		for value in split(values, ';')
			parts = split(strip(value), ':')
			strip(parts[1]) == key && length(parts) > 1 && return strip(join(parts[2:end], ':'))
		end
		return nothing
	end
	nothing
end

"""
	read_layout(path) -> PageLayout

The layout of the page of the ALTO or PAGE file `path`, as Kraken 7.2 reads it to train a segmentation model: each line
with a baseline, with its kind, and each region with an outline (an ALTO region without a polygon by its rectangle),
with its kind. In ALTO, a kind is the label of a tag the element refers to (`TAGREFS`), a region's own `TYPE` first,
and an unnamed region is named after its element (`text` for a `TextBlock`); in PAGE, a region's `type`, or the `type`
of the `structure` of its `custom` attribute, and a line's `structure` type, an unnamed region named after its element
(`text` for a `TextRegion`). A line of no kind is `"default"`.
"""
function read_layout(path::AbstractString)
	root = EzXML.root(EzXML.readxml(path))
	name = EzXML.nodename(root)
	name == "alto" && return alto_layout(root, dirname(path))
	name == "PcGts" && return page_layout(root, dirname(path))
	throw(ArgumentError("$(path) is neither an ALTO nor a PAGE file (its root element is $(name))."))
end

function alto_layout(root, folder)
	page = read_alto(root, folder)
	tags = Dict{String, Tuple{String, String}}()
	for list in children_named(root, "Tags"), tag in children_named(list, "StructureTag", "LayoutTag", "OtherTag")
		tags[something(attribute(tag, "ID"), "")] = (something(attribute(tag, "TYPE"), ""), something(attribute(tag, "LABEL"), ""))
	end
	lines = NamedTuple{(:baseline, :kind), Tuple{Vector{NTuple{2, Int}}, String}}[]
	regions = Region[]
	for layout in children_named(root, "Layout"), p in children_named(layout, "Page"), space in children_named(p, "PrintSpace")
		for region in children_named(space, ALTO_REGIONS...)
			shape = first_child(region, "Shape")
			polygon = shape === nothing ? nothing : first_child(shape, "Polygon")
			boundary = polygon === nothing ? nothing : points_or_nothing(alto_points, attribute(polygon, "POINTS"))
			if boundary === nothing
				box = [attribute(region, k) for k in ("HPOS", "VPOS", "WIDTH", "HEIGHT")]
				if all(v -> v !== nothing && tryparse(Float64, v) !== nothing, box)
					x, y, w, h = (trunc(Int, parse(Float64, v)) for v in box)
					boundary = [(x, y), (x, y + h), (x + w, y + h), (x + w, y)]
				end
			end
			found = alto_tags(tags, attribute(region, "TAGREFS"))
			kinds = haskey(found, "region") ? found["region"] : get(found, "type", nothing)
			kind = something(attribute(region, "TYPE"), kinds === nothing ? nothing : first(kinds),
				ALTO_REGION_KINDS[local_name(region)])
			boundary === nothing || push!(regions, Region(something(attribute(region, "ID"), ""), kind, boundary))
			for line in children_named(region, "TextLine")
				baseline = points_or_nothing(alto_points, attribute(line, "BASELINE"))
				baseline === nothing && continue
				kinds = get(alto_tags(tags, attribute(line, "TAGREFS")), "type", ["default"])
				push!(lines, (baseline = baseline, kind = first(kinds)))
			end
		end
	end
	PageLayout(page.image, lines, regions)
end

function page_layout(root, folder)
	page = read_page_xml(root, folder)
	node = first_descendant(root, "Page")
	lines = NamedTuple{(:baseline, :kind), Tuple{Vector{NTuple{2, Int}}, String}}[]
	regions = Region[]
	for region in children_named(node, PAGE_REGIONS...)
		coords = first_child(region, "Coords")
		boundary = coords === nothing ? nothing : points_or_nothing(page_points, attribute(coords, "points"))
		kind = something(attribute(region, "type"), page_custom(attribute(region, "custom"), "structure", "type"),
			PAGE_REGION_KINDS[local_name(region)])
		isempty(kind) && (kind = PAGE_REGION_KINDS[local_name(region)])
		boundary === nothing || push!(regions, Region(something(attribute(region, "id"), ""), kind, boundary))
		for line in children_named(region, "TextLine")
			base = first_child(line, "Baseline")
			baseline = base === nothing ? nothing : points_or_nothing(page_points, attribute(base, "points"))
			baseline === nothing && continue
			kind = page_custom(attribute(line, "custom"), "structure", "type")
			push!(lines, (baseline = baseline, kind = kind === nothing || isempty(kind) ? "default" : String(kind)))
		end
	end
	PageLayout(page.image, lines, regions)
end

"""
Whether the point (`x`, `y`) is inside the polygon of vertices `xs`, `ys` or on its outline, as scikit-image's
`point_in_polygon` decides it, by O'Rourke's rule: a vertex is on the outline; else the edges crossing the ray to the
right of the point and those crossing the ray to its left are counted, and the point is on an edge when the two counts
differ in parity, inside when the first is odd.
"""
function inside_polygon(xs::Vector{Float64}, ys::Vector{Float64}, x::Float64, y::Float64)
	right = left = 0
	x1, y1 = xs[end] - x, ys[end] - y
	@inbounds for i in eachindex(xs)
		x0, y0 = xs[i] - x, ys[i] - y
		-1e-12 < x0 < 1e-12 && -1e-12 < y0 < 1e-12 && return true
		if (y0 > 0) != (y1 > 0) && (x0 * y1 - x1 * y0) / (y1 - y0) > 0
			right += 1
		end
		if (y0 < 0) != (y1 < 0) && (x0 * y1 - x1 * y0) / (y1 - y0) < 0
			left += 1
		end
		x1, y1 = x0, y0
	end
	isodd(right) != isodd(left) || isodd(right)
end

"""
The pixels (column, row, from 1) inside the polygon of `points` (x, y), on a map of `width` × `height`, as
scikit-image's `skimage.draw.polygon` finds them: each pixel of the polygon's bounding box, clipped to the map, whose
centre is inside it.
"""
function polygon_pixels(points::AbstractVector, width::Int, height::Int)
	xs = Float64[p[1] for p in points]
	ys = Float64[p[2] for p in points]
	pixels = NTuple{2, Int}[]
	isempty(xs) && return pixels
	top, bottom = trunc(Int, max(0.0, minimum(ys))), min(height - 1, ceil(Int, maximum(ys)))
	left, right = trunc(Int, max(0.0, minimum(xs))), min(width - 1, ceil(Int, maximum(xs)))
	for r in top:bottom, c in left:right
		inside_polygon(xs, ys, Float64(c), Float64(r)) && push!(pixels, (c + 1, r + 1))
	end
	pixels
end

"""The exterior ring of the polygon `g` (a buffer), its points truncated to integers as NumPy's `astype(int)` does."""
function ring_points(g)
	ring = LibGEOS.boundary(g)
	ring isa LibGEOS.LinearRing || ring isa LibGEOS.LineString ||
		throw(ArgumentError("A baseline's buffer has holes, which Kraken cannot draw."))
	[(trunc(Int, p[1]), trunc(Int, p[2])) for p in LibGEOS.GeoInterface.coordinates(ring)]
end

"""
The piece of `line` before the point at `distance` along it (from its end when negative), or after it with `last`, as
Shapely's `split` of the line by that point buffered by 0.001 gives them: the line less the ring of the buffer.
"""
function split_piece(line, distance::Float64; last::Bool = false)
	ring = LibGEOS.boundary(LibGEOS.buffer(LibGEOS.interpolate(line, distance), 0.001, 16))
	# GEOS nodes the line where it crosses the ring, without cutting it there, as Shapely's split does: cut it
	noded = LibGEOS.difference(line, ring)
	crossings = LibGEOS.GeoInterface.coordinates(LibGEOS.intersection(line, ring))
	crossings = crossings isa AbstractVector{<:Real} ? [crossings] : crossings
	at_crossing(p) = any(q -> abs(p[1] - q[1]) < 1e-9 && abs(p[2] - q[2]) < 1e-9, crossings)
	parts = noded isa LibGEOS.MultiLineString ? [LibGEOS.getGeometry(noded, k) for k in 1:LibGEOS.numGeometries(noded)] : [noded]
	pieces = Vector{Vector{Float64}}[]
	for part in parts
		piece = Vector{Float64}[]
		for p in LibGEOS.GeoInterface.coordinates(part)
			push!(piece, p)
			if length(piece) > 1 && at_crossing(p)
				push!(pieces, piece)
				piece = [p]
			end
		end
		length(piece) > 1 && push!(pieces, piece)
	end
	LibGEOS.LineString(last ? pieces[end] : pieces[1])
end

"""
	segmentation_target(layout, width, height, image_width; classes, line_width = 8) -> Array{Float32, 3}

The maps a segmentation model learns to give on the page of `layout`, `image_width` pixels wide, scaled to `width` ×
`height`, as Kraken 7.2's
`BaselineSet` draws them: one map (width, height) for each of its outputs, a pixel 1 or 0. `classes` gives the output of
each kind of line (`"baselines"`) and region (`"regions"`), and those of the starts and ends of the lines (`"aux"`); a
kind it does not name is left out. Each baseline, scaled, is drawn `line_width` pixels wide with flat ends; the first
5 pixels of the line (or half of it, when shorter), drawn `2 line_width` wide with square ends, mark its start, and its
last 5 its end, less the pixels of the baseline; each region is filled. The lines are drawn kind by kind, in the order
each kind first appears, and the regions likewise.
"""
function segmentation_target(layout::PageLayout, width::Int, height::Int, image_width::Int;
		classes::Dict{String, Dict{String, Int}}, line_width::Int = 8)
	outputs = maximum(v for d in values(classes) for v in values(d)) + 1
	target = zeros(Float32, width, height, outputs)
	scale = width / image_width
	start, stop = classes["aux"]["_start_separator"] + 1, classes["aux"]["_end_separator"] + 1
	for kind in unique(line.kind for line in layout.lines)
		haskey(classes["baselines"], kind) || continue
		c = classes["baselines"][kind] + 1
		for line in layout.lines
			line.kind == kind || continue
			points = [[p[1] * scale, p[2] * scale] for p in adjacent_unique(line.baseline)]
			length(points) < 2 && continue
			shape = LibGEOS.LineString(points)
			offset = min(5.0, LibGEOS.geomLength(shape) / 2)
			flat = LibGEOS.bufferWithStyle(shape, line_width / 2; quadsegs = 16, endCapStyle = LibGEOS.GEOSBUF_CAP_FLAT)
			own = polygon_pixels(ring_points(flat), width, height)
			for (i, j) in own
				target[i, j, c] = 1
			end
			for (mark, piece) in ((start, split_piece(shape, offset)), (stop, split_piece(shape, -offset; last = true)))
				square = LibGEOS.bufferWithStyle(piece, Float64(line_width); quadsegs = 16, endCapStyle = LibGEOS.GEOSBUF_CAP_SQUARE)
				for (i, j) in polygon_pixels(ring_points(square), width, height)
					target[i, j, mark] = 1
				end
				for (i, j) in own
					target[i, j, mark] = 0
				end
			end
		end
	end
	for kind in unique(region.kind for region in layout.regions)
		haskey(classes["regions"], kind) || continue
		c = classes["regions"][kind] + 1
		for region in layout.regions
			region.kind == kind || continue
			# Kraken's scale_regions: the outline scaled and truncated to unsigned integers
			points = [(trunc(Int, p[1] * scale), trunc(Int, p[2] * scale)) for p in region.boundary]
			for (i, j) in polygon_pixels(points, width, height)
				target[i, j, c] = 1
			end
		end
	end
	target
end

"""
The loss of Kraken 7.2's training of a segmentation model on the network's `output` (width, height, class, 1) against
`target` (width, height, class), and its gradient with respect to `output`: the output upsampled to the target's size
by PyTorch's nearest interpolation, the mean binary cross-entropy of its sigmoids, plus `dice_weight` times the soft
Dice loss (1 less the mean over the classes of (2 Σ p t + 1) / (Σ p + Σ t + 1)). The sums are in double precision.
Gives the loss, its binary cross-entropy and its Dice loss, and the gradient.
"""
function segmentation_loss(output::Array{Float32, 4}, target::Array{Float32, 3}; dice_weight::Real = 0.5)
	w, h, classes = size(output, 1), size(output, 2), size(output, 3)
	width, height = size(target, 1), size(target, 2)
	columns = [nearest(i, w, width) + 1 for i in 0:width - 1]
	rows = [nearest(j, h, height) + 1 for j in 0:height - 1]
	n = width * height * classes
	bce = zeros(Float64, classes)
	overlap = zeros(Float64, classes)
	predicted = zeros(Float64, classes)
	truth = zeros(Float64, classes)
	Threads.@threads for c in 1:classes
		@inbounds for j in 1:height, i in 1:width
			z = Float64(output[columns[i], rows[j], c, 1])
			t = Float64(target[i, j, c])
			p = 1 / (1 + exp(-z))
			bce[c] += max(z, 0.0) - z * t + log1p(exp(-abs(z)))
			overlap[c] += p * t
			predicted[c] += p
			truth[c] += t
		end
	end
	cross = sum(bce) / n
	dice = 1 - sum((2overlap[c] + 1) / (predicted[c] + truth[c] + 1) for c in 1:classes) / classes
	gradient = zeros(Float32, size(output))
	Threads.@threads for c in 1:classes
		cardinality = predicted[c] + truth[c] + 1
		@inbounds for j in 1:height, i in 1:width
			z = Float64(output[columns[i], rows[j], c, 1])
			t = Float64(target[i, j, c])
			p = 1 / (1 + exp(-z))
			# d(1 - mean dice)/dp, then through the sigmoid
			ddice = -(2t * cardinality - (2overlap[c] + 1)) / (cardinality^2 * classes)
			gradient[columns[i], rows[j], c, 1] += Float32((p - t) / n + dice_weight * ddice * p * (1 - p))
		end
	end
	cross + dice_weight * dice, cross, dice, gradient
end

"""
The loss of the segmentation network `layers` on the page `x` (as [`segmentation_input`](@ref) prepares it) against
`target`, as [`segmentation_loss`](@ref) gives it, and its gradient with respect to `layers`, in the form of `layers`,
by the backward pass of each layer: one pass forward and one back over the whole page.
"""
function segmentation_gradient(layers::Tuple, x::Array{Float32, 4}, target::Array{Float32, 3}; dice_weight::Real = 0.5)
	saved = Vector{Any}(undef, length(layers))
	y = x
	len = size(x, 1)
	for (k, layer) in enumerate(layers)
		y, len, saved[k] = layer_forward(layer, y, len, nothing, k)
	end
	loss, cross, dice, dy = segmentation_loss(y, target; dice_weight)
	grads = Enzyme.make_zero(layers)
	for k in length(saved):-1:1
		dy = layer_backward!(grads[k], layers[k], saved[k], dy, k == 1)
	end
	foreach(finish_gradient!, grads, layers)
	(loss = loss, cross_entropy = cross, dice = dice), grads
end

"""
The class mapping of a segmentation model fine-tuned on pages with the kinds of lines `line_kinds` and of regions
`region_kinds` (in their order of first appearance), from the model's own `net`, as Kraken 7.2's `_fit_class_mapping`
fits it, `resize` being `:fail`, `:union` or `:new` (ketos's `--resize`): the class mapping, the number of outputs of the
network's output layer (`nothing` when it is unchanged) and the outputs removed (from 0).
"""
function fit_class_mapping(net::Dict{String, Dict{String, Int}}, line_kinds::Vector{String}, region_kinds::Vector{String},
		resize::Symbol)
	kinds = Dict("baselines" => line_kinds, "regions" => region_kinds)
	sections = ("baselines", "regions")
	if resize === :fail && any(Set(kinds[s]) != Set(keys(net[s])) for s in sections)
		differ(s) = join(sort(collect(symdiff(Set(kinds[s]), Set(keys(net[s]))))), ", ")
		throw(ArgumentError("The kinds of the pages and the classes of the model differ (lines: $(differ("baselines")); " *
			"regions: $(differ("regions"))). Merge the kinds of the pages into the model's classes with `merge`, or use " *
			"resize = :union or :new."))
	end
	outputs = maximum(v for d in values(net) for v in values(d)) + 1
	keep = resize === :new ? sort(unique(vcat(collect(values(net["aux"])),
		[net[s][name] for s in sections for name in kinds[s] if haskey(net[s], name)]))) : collect(0:outputs - 1)
	remap = Dict(old => new - 1 for (new, old) in enumerate(keep))
	removed = [k for k in 0:outputs - 1 if !haskey(remap, k)]
	next = length(remap)
	mapping = Dict{String, Dict{String, Int}}("aux" => copy(net["aux"]))
	for s in sections
		mapping[s] = Dict{String, Int}()
		for name in kinds[s]
			if haskey(net[s], name)
				mapping[s][name] = remap[net[s][name]]
			else
				mapping[s][name] = next
				next += 1
			end
		end
		resize === :union && foreach(((name, k),) -> get!(mapping[s], name, remap[k]), net[s])
	end
	mapping, next != outputs || !isempty(removed) ? next : nothing, removed
end

"""
The network `layers` with an output layer (a convolution) of `outputs` outputs: those of `removed` (from 0) taken away,
and new ones added after the others, their weights drawn by Glorot's uniform and their biases 0, as Kraken's
`ActConv2D.resize` draws them.
"""
function resize_output_layer(layers::Vector{Any}, outputs::Int, removed::Vector{Int}, rng)
	output = layers[end]
	output isa Convolution || throw(ArgumentError("The last layer of the segmentation model is not a convolution."))
	kw, kh, inputs, old = size(output.weight)
	kept = [k for k in 1:old if !(k - 1 in removed)]
	added = outputs - length(kept)
	bound = sqrt(6 / (inputs * kw * kh + added * kw * kh))
	rows = Float32.((2 .* rand(rng, Float32, kw, kh, inputs, added) .- 1) .* bound)
	resized = copy(layers)
	resized[end] = Convolution(cat(output.weight[:, :, :, kept], rows; dims = 4), vcat(output.bias[kept], zeros(Float32, added)),
		output.pad, output.stride, output.activation)
	resized
end

"""The VGSL specification `vgsl` with an output layer of `outputs` maps, as Kraken's `resize_output` rewrites it."""
output_maps(vgsl::AbstractString, outputs::Int) =
	replace(vgsl, r"O(\{\w+\})?2l(a)?\d+" => s -> replace(s, r"\d+$" => string(outputs)))

"""
A page of a segmentation model's training: its file, the network's input, the maps it learns ([`segmentation_target`](@ref)),
and its baselines at the scale of the input with the output of their kind (from 0), as Kraken's validation measures them.
"""
struct SegmentationPage
	path::String
	input::Array{Float32, 4}
	target::BitArray{3}
	baselines::Vector{Tuple{Int, Vector{NTuple{2, Float64}}}}
end

"""The pages of `layouts` (from the files `paths`) prepared for `model` with the class mapping `classes`."""
function segmentation_pages(model::BaselineSegmenter, paths::Vector{String}, layouts::Vector{PageLayout},
		classes::Dict{String, Dict{String, Int}}, line_width::Int)
	map(zip(paths, layouts)) do (path, layout)
		image = read_image(layout.image)
		x = segmentation_input(model, image).input
		t = segmentation_target(layout, size(x, 1), size(x, 2), size(image, 2); classes, line_width)
		scale = size(x, 1) / size(image, 2)
		lines = [(classes["baselines"][l.kind], [(p[1] * scale, p[2] * scale) for p in adjacent_unique(l.baseline)])
			for l in layout.lines if haskey(classes["baselines"], l.kind)]
		SegmentationPage(path, x, t .> 0, lines)
	end
end

"""
A polyline (points (x, y)) resampled at about `spacing` pixels, as Kraken's `interpolate_polyline`: its length divided
into equal steps, as many as rounding its length over `spacing` gives (at least 2 points).
"""
function interpolate_polyline(points::Vector{NTuple{2, Float64}}, spacing::Float64 = 5.0)
	length(points) < 2 && return points
	cumulative = [0.0; cumsum([hypot(b[1] - a[1], b[2] - a[2]) for (a, b) in zip(points[1:end - 1], points[2:end])])]
	total = cumulative[end]
	total < 1e-6 && return points[1:1]
	n = max(2, round(Int, total / spacing))
	map(range(0, total; length = n)) do d
		k = clamp(searchsortedfirst(cumulative, d), 2, length(cumulative))
		span = cumulative[k] - cumulative[k - 1]
		t = span > 1e-8 ? (d - cumulative[k - 1]) / span : 0.0
		(points[k - 1][1] + t * (points[k][1] - points[k - 1][1]), points[k - 1][2] + t * (points[k][2] - points[k - 1][2]))
	end
end

"""
The mean score of the points of polyline `a` against polyline `b`, as Kraken's `baseline_score`: a point within
`tolerance` pixels of a point of `b` scores 1, one more than 3 `tolerance` away 0, and in between in proportion.
"""
function polyline_score(a::Vector{NTuple{2, Float64}}, b::Vector{NTuple{2, Float64}}, tolerance::Float64)
	sum(a) do p
		d = minimum(q -> hypot(p[1] - q[1], p[2] - q[2]), b)
		d <= tolerance ? 1.0 : d < 3tolerance ? (3tolerance - d) / 2tolerance : 0.0
	end / length(a)
end

"""
The least total cost of assigning the rows of `cost` to its columns, each to one, as SciPy's `linear_sum_assignment`
finds it (the Hungarian method, by potentials): the pairs (row, column).
"""
function assignment(cost::Matrix{Float64})
	size(cost, 1) > size(cost, 2) && return [(i, j) for (j, i) in assignment(permutedims(cost))]
	n, m = size(cost)
	# index 1 of u, v, p and way stands for the 0 of the textbook method
	u, v = zeros(n + 1), zeros(m + 1)
	p, way = zeros(Int, m + 1), zeros(Int, m + 1)
	for i in 1:n
		p[1] = i
		j0 = 1
		least = fill(Inf, m + 1)
		used = falses(m + 1)
		while true
			used[j0] = true
			i0, delta, j1 = p[j0], Inf, 0
			for j in 2:m + 1
				used[j] && continue
				current = cost[i0, j - 1] - u[i0 + 1] - v[j]
				current < least[j] && (least[j] = current; way[j] = j0)
				least[j] < delta && (delta = least[j]; j1 = j)
			end
			for j in 1:m + 1
				if used[j]
					u[p[j] + 1] += delta
					v[j] -= delta
				else
					least[j] -= delta
				end
			end
			j0 = j1
			p[j0] == 0 && break
		end
		while j0 != 1
			j1 = way[j0]
			p[j0] = p[j1]
			j0 = j1
		end
	end
	[(p[j], j - 1) for j in 2:m + 1 if p[j] != 0]
end

"""
The baseline detection metrics of a page, as Kraken's `compute_detection_metrics`: each baseline found matched to at
most one of the page by the best assignment of their scores (the mean of their [`polyline_score`](@ref)s both ways), the
precision the sum of the scores of the pairs over the baselines found, the recall over those of the page, and F1.
"""
function detection_metrics(found::Vector{Vector{NTuple{2, Float64}}}, truth::Vector{Vector{NTuple{2, Float64}}}, tolerance::Float64)
	isempty(found) && isempty(truth) && return (precision = 1.0, recall = 1.0, f1 = 1.0)
	(isempty(found) || isempty(truth)) && return (precision = 0.0, recall = 0.0, f1 = 0.0)
	scores = [(polyline_score(a, b, tolerance) + polyline_score(b, a, tolerance)) / 2 for a in found, b in truth]
	matched = sum(scores[i, j] for (i, j) in assignment(1 .- scores))
	precision, recall = matched / length(found), matched / length(truth)
	(precision = precision, recall = recall, f1 = precision + recall > 0 ? 2precision * recall / (precision + recall) : 0.0)
end

"""
The validation metrics of the segmentation `model` on `pages`, as Kraken 7.2 computes them after each epoch, at the
resolution of the network's output, the maps of the pages scaled down to it by nearest interpolation: over the maps of
the starts and ends of the lines and of the regions, a pixel found when its probability is above 0.5, the accuracy of
all their pixels, the mean of their accuracies, the mean of their intersections over unions (mean IU, the metric that
chooses the best epoch) and that mean weighted by their pixels; and, over the baselines found by `vectorize_lines` on
the maps of the kinds of line, against those of the page, the precision, recall and F1 of [`detection_metrics`](@ref),
averaged over the pages.
"""
function segmentation_metrics(model::BaselineSegmenter, pages::Vector{SegmentationPage}; tolerance::Float64 = 10.0)
	mapping = model.class_mapping
	channels = sort(unique(vcat(collect(values(mapping["aux"])), collect(values(mapping["regions"]))))) .+ 1
	kinds = sort(unique(collect(values(mapping["baselines"]))))
	start, stop = mapping["aux"]["_start_separator"] + 1, mapping["aux"]["_end_separator"] + 1
	tp, fp, tn, fn = (zeros(Int, length(channels)) for _ in 1:4)
	detections = NamedTuple{(:precision, :recall, :f1), NTuple{3, Float64}}[]
	for page in pages
		output = network_output(model, page.input)
		w, h = size(output, 1), size(output, 2)
		width, height = size(page.target, 1), size(page.target, 2)
		columns = [nearest(i, width, w) + 1 for i in 0:w - 1]
		rows = [nearest(j, height, h) + 1 for j in 0:h - 1]
		probabilities = NNlib.sigmoid.(output)
		for (k, c) in enumerate(channels), j in 1:h, i in 1:w
			found = probabilities[i, j, c] > 0.5f0
			truth = page.target[columns[i], rows[j], c]
			found && truth ? (tp[k] += 1) : found ? (fp[k] += 1) : truth ? (fn[k] += 1) : (tn[k] += 1)
		end
		isempty(kinds) && continue
		sx, sy = w / width, h / height
		found = [interpolate_polyline([Float64.(p) for p in line])
			for k in kinds for line in vectorize_lines(probabilities[:, :, start], probabilities[:, :, stop], probabilities[:, :, k + 1])]
		truth = [interpolate_polyline([(p[1] * sx, p[2] * sy) for p in line]) for (k, line) in page.baselines if k in kinds]
		push!(detections, detection_metrics(found, truth, tolerance))
	end
	safe(a, b) = b == 0 ? 0.0 : a / b
	n = tp .+ fp .+ tn .+ fn
	iu = safe.(tp, tp .+ fp .+ fn)
	support = tp .+ fn
	mean_of(f) = isempty(detections) ? 0.0 : sum(f, detections) / length(detections)
	(accuracy = safe(sum(tp .+ tn), sum(n)), mean_accuracy = sum(safe.(tp .+ tn, n)) / length(channels),
		mean_iu = sum(iu) / length(iu), freq_iu = safe(sum(support .* iu), sum(support)),
		precision = mean_of(d -> d.precision), recall = mean_of(d -> d.recall), f1 = mean_of(d -> d.f1))
end

"""
	fine_tune(model::BaselineSegmenter, pages; validation = String[], kwargs...) -> (model, report)

The segmentation model `model` (such as BLLA, read by [`load_segmenter`](@ref)) trained further on the pages of `pages`
(paths of ALTO or PAGE files with baselines and regions, each beside its image, or naming it), as Kraken 7.2's
`ketos segtrain -i` trains a model it loads, with its defaults: each page in turn, in an order drawn anew each epoch, the
network's output on it against the maps Kraken draws of its baselines, their starts and ends and its regions
([`segmentation_target`](@ref)), the loss the mean binary cross-entropy plus `dice_weight = 0.5` times the soft Dice
loss ([`segmentation_loss`](@ref)), its gradient clipped to a norm of 1. The pages of `validation` measure the model
after each epoch ([`segmentation_metrics`](@ref)); without them, a random tenth of `pages` does (`partition`, the share
kept for training). The model given is not changed: the model returned is that of the epoch of the best mean IU, with
Kraken's metadata of a trained model (the validation metrics of its epochs up to that one, and its class mapping), and
[`save_model`](@ref) writes it as a safetensors file that Kraken reads.

Keywords, Kraken's defaults first:

- `optimiser = Optimisers.AdamW(2e-4, (0.9, 0.999), 1e-5)`: AdamW with PyTorch's rule, a learning rate of 0.0002 and a
  weight decay of 0.00001, or any rule of Optimisers.jl; `learning_rate = nothing`, the rule's own, or a number in its
  place (ketos's `--lrate`).
- `warmup = 0`: the steps over which the learning rate rises to `learning_rate`, as Kraken raises it.
- `schedule = :constant`, or `:cosine`: the learning rate falls along a cosine from `learning_rate` to `cosine_minimum
  = 2e-5` over `cosine_epochs = 50` epochs, stepped at the end of each epoch once the warmup is over.
- `epochs = 50`: the most epochs trained, Kraken's fixed number; `lag = nothing`: with a number, training stops before
  that once the mean IU has not improved for `lag` epochs, after at least `min_epochs = 0`, or reaches 1 (Kraken's
  `--quit early` with its `--lag`). With `epochs = nothing`, training stops only so, after `lag = 10` epochs without a
  better mean IU by default.
- `merge = Dict()`: the kinds of lines and regions of the pages put in another class, `kind => class`, such as
  `"DefaultLine" => "default"` and `"MainZone" => "text"` for BLLA's classes; a kind put in `nothing` is left out. A
  kind of line and one of region take the same name only when they are merged so.
- `resize = :fail`: the kinds of the pages, once merged, are the model's classes, or it is an error; `:union` adds an
  output for each kind the model has none for, keeping its other outputs; `:new` keeps only those of the kinds of the
  pages, removing the others, and adds the others (ketos's `--resize`). An output added starts with Glorot's uniform
  weights and a bias of 0.
- `line_width = 8`: the width of the baselines drawn, in pixels of the scaled page.
- `tolerance = 10.0`: the distance, in pixels of the network's output, within which a point of a baseline found is on
  a baseline of the page (Kraken's `bl_tol`).
- `rng = Random.default_rng()`: the order of the pages, the validation pages drawn and the outputs added.
- `verbose = true`: a line for each epoch; `on_epoch = nothing`: called after each epoch as `on_epoch(report, best)`,
  `best` the model of the epoch when it is the best so far, else `nothing`, as [`training_progress`](@ref) keeps them.
- `device = :auto`: the device the model is trained on, as [`load_segmenter`](@ref) takes it.
- `lora = nothing`: a rank, to train low-rank adapters in place of the weights, with `lora_alpha`, `lora_rslora` and
  `lora_targets`, as [`fine_tune`](@ref) of a recognition model trains them: beside the convolutions and the LSTMs'
  weights, named as Kraken names them (`nn.C_0.co`, `nn.L_10.layer.weight_ih_l0`), but the output layer, which is
  trained in full when the classes change; `report.lora` holds the adapters of the best epoch.
- `label = "fine-tuned"` and `languages = ""`: where the model comes from, kept in its metadata (`seshat`), its label
  that of `model` followed by `:` and `label`. `base_label`, the label of `model`: by default from its metadata, as
  [`model_record`](@ref) reads it; a published model read from a Core ML file, which says none, is known by the checksum
  of its file, which `model_record(model; source = file)["label"]` gives.

The pages are not distorted (Kraken's `--augment` is off by default, and Seshat does not distort pages). `report` gives
the epochs (each with its mean loss per page, the pixel accuracy, mean accuracy, mean IU and frequency-weighted IU, the
baseline precision, recall and F1, its seconds and learning rate), the best of them, the training and validation pages,
and the class mapping, with the classes added and removed.
"""
function fine_tune(model::BaselineSegmenter, pages::AbstractVector{<:AbstractString}; validation::AbstractVector{<:AbstractString} = String[],
		optimiser::Optimisers.AbstractRule = Optimisers.AdamW(2e-4, (0.9, 0.999), 1e-5), learning_rate::Union{Nothing, Real} = nothing,
		warmup::Int = 0, schedule::Symbol = :constant, cosine_epochs::Int = 50, cosine_minimum::Real = 2e-5,
		epochs::Union{Nothing, Int} = 50, lag::Union{Nothing, Int} = nothing, min_epochs::Int = 0, partition::Real = 0.9,
		merge::AbstractDict = Dict{String, Any}(), resize::Symbol = :fail, line_width::Int = 8, dice_weight::Real = 0.5,
		tolerance::Real = 10.0, rng = Random.default_rng(), verbose::Bool = true, on_epoch = nothing,
		label::AbstractString = "fine-tuned", languages::AbstractString = "", base_label::AbstractString = "",
		lora::Union{Nothing, Int} = nothing, lora_alpha::Real = 8, lora_rslora::Bool = false, lora_targets = :all_linear,
		device = :auto)
	check_device(model, device, :training)
	resize in (:fail, :union, :new) || throw(ArgumentError("resize is :fail, :union or :new, not $(repr(resize))."))
	epochs === nothing && lag === nothing && (lag = 10)
	(epochs === nothing || epochs >= 1) && (lag === nothing || lag >= 1) ||
		throw(ArgumentError("epochs and lag are 1 or more, or nothing."))
	schedule in (:constant, :cosine) || throw(ArgumentError("schedule is :constant or :cosine, not $(repr(schedule))."))
	warmup >= 0 && cosine_epochs >= 1 || throw(ArgumentError("warmup is 0 or more steps, and cosine_epochs 1 or more epochs."))
	base = learning_rate === nothing ? rule_learning_rate(optimiser) : Float64(learning_rate)
	base === nothing && (warmup > 0 || schedule !== :constant) &&
		throw(ArgumentError("$(typeof(optimiser)) has no learning rate to warm up or schedule."))
	learning_rate === nothing || (optimiser = Optimisers.adjust(optimiser, base))
	train = String.(collect(pages))
	valid = String.(collect(validation))
	if isempty(valid)
		order = Random.randperm(rng, length(train))
		kept = trunc(Int, length(train) * partition)
		train, valid = train[order[1:kept]], train[order[kept + 1:end]]
	end
	isempty(train) && throw(ArgumentError("No pages to train on."))
	isempty(valid) && throw(ArgumentError("No pages to validate on."))
	# the kinds of the pages, merged into the classes asked for, a kind put in `nothing` left out
	renamed(kind) = haskey(merge, kind) ? merge[kind] : kind
	function merged(layout::PageLayout)
		lines = [(baseline = l.baseline, kind = String(renamed(l.kind))) for l in layout.lines if renamed(l.kind) !== nothing]
		regions = [Region(r.id, String(renamed(r.kind)), r.boundary) for r in layout.regions if renamed(r.kind) !== nothing]
		PageLayout(layout.image, lines, regions)
	end
	train_layouts = [merged(read_layout(p)) for p in train]
	valid_layouts = [merged(read_layout(p)) for p in valid]
	all_layouts = vcat(train_layouts, valid_layouts)
	line_kinds = unique(String[l.kind for layout in all_layouts for l in layout.lines])
	region_kinds = unique(String[r.kind for layout in all_layouts for r in layout.regions])
	classes, outputs, removed = fit_class_mapping(model.class_mapping, line_kinds, region_kinds, resize)
	layers = copy(model.layers)
	outputs === nothing || (layers = resize_output_layer(layers, outputs, removed, rng))
	vgsl = outputs === nothing ? model.vgsl : output_maps(model.vgsl, outputs)
	added = [name for s in ("baselines", "regions") for name in keys(classes[s]) if !haskey(model.class_mapping[s], name)]
	dropped = [name for s in ("baselines", "regions") for (name, k) in model.class_mapping[s] if k in removed]
	tuned = BaselineSegmenter(deepcopy(layers), model.height, model.channels, classes, model.topline, model.bounding_regions,
		vgsl, copy(model.metadata), model.prefix, model.biases)
	plural(n, word) = string(n, " ", word, n == 1 ? "" : "s")
	verbose && println("Preparing ", length(train), " training and ", plural(length(valid), "validation page"), ".")
	train_pages = segmentation_pages(tuned, train, train_layouts, classes, line_width)
	valid_pages = segmentation_pages(tuned, valid, valid_layouts, classes, line_width)
	network = Tuple(tuned.layers)
	parameters = weights(network)
	# LoRA: adapters beside the weights chosen, trained in their place, and the output layer in full when its classes changed
	adapters, adapted, trained, full, groups = nothing, Int[], parameters, Int[], weight_groups(network)
	if lora !== nothing
		outputs === nothing || (full = collect(length(weights(Base.front(network))) + 1:length(parameters)))
		adapters, adapted, trained, groups = lora_training(tuned, network, parameters, groups, full; rank = lora, alpha = lora_alpha,
			rslora = lora_rslora, targets = lora_targets, rng)
	end
	state = Optimiser(optimiser, trained, groups)
	steps, rate, scheduler_steps = 0, base, 0
	history = NamedTuple{(:epoch, :loss, :accuracy, :mean_accuracy, :mean_iu, :freq_iu, :precision, :recall, :f1, :seconds, :learning_rate),
		Tuple{Int, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Float64, Union{Nothing, Float64}}}[]
	best, best_layers, best_score = 0, deepcopy(tuned.layers), -Inf
	best_adapters = adapters === nothing ? nothing : lora_state(adapters)
	score_to_beat, waiting, stopping = -Inf, 0, false
	verbose && println("Training on ", plural(length(train_pages), "page"), ", validating on ", plural(length(valid_pages), "page"),
		isempty(added) ? "" : ", with $(length(added)) new class$(length(added) == 1 ? "" : "es")",
		isempty(dropped) ? "" : ", without $(length(dropped)) of the model's", ".")
	report() = (epochs = copy(history), best = best, training_pages = train, validation_pages = valid,
		class_mapping = classes, added_classes = added, removed_classes = dropped, lora = adapters)
	epoch = 0
	while epochs === nothing || epoch < epochs
		epoch += 1
		started = time()
		total = 0.0
		used = rate
		for k in Random.randperm(rng, length(train_pages))
			page = train_pages[k]
			losses, gradient = segmentation_gradient(network, page.input, Float32.(page.target); dice_weight)
			total += losses.loss
			gradients = [g for (g, _) in weights(gradient)]
			adapters === nothing || (gradients = lora_step_gradients(adapters, adapted, gradients, full))
			used = rate
			clip!(gradients, trained, 1.0)
			step!(state, trained, gradients; rule = rate == base ? optimiser : Optimisers.adjust(optimiser, rate))
			adapters === nothing || lora_merge!(adapters)
			warmup > 0 && steps < warmup && (rate = min(1.0, (steps + 1) / warmup) * base)
			steps += 1
		end
		if schedule === :cosine && steps >= warmup
			scheduler_steps += 1
			rate = cosine_rate(base, Float64(cosine_minimum), cosine_epochs, scheduler_steps)
		end
		m = segmentation_metrics(tuned, valid_pages; tolerance = Float64(tolerance))
		push!(history, (epoch = epoch, loss = total / length(train_pages), accuracy = m.accuracy, mean_accuracy = m.mean_accuracy,
			mean_iu = m.mean_iu, freq_iu = m.freq_iu, precision = m.precision, recall = m.recall, f1 = m.f1,
			seconds = time() - started, learning_rate = used))
		verbose && println("Epoch ", epoch, ": mean loss ", round(total / length(train_pages); digits = 4), ", mean IU ",
			round(m.mean_iu; digits = 4), ", baseline F1 ", round(m.f1; digits = 4), ", ", round(time() - started; digits = 1), " s")
		verbose && flush(stdout)
		improved = m.mean_iu > best_score
		improved && ((best, best_layers, best_score) = (epoch, deepcopy(tuned.layers), m.mean_iu))
		improved && adapters !== nothing && (best_adapters = lora_state(adapters))
		on_epoch === nothing || on_epoch(report(),
			improved ? lora_record(trained_segmenter(model, tuned, best_layers, history[1:best], train, label, languages, base_label), adapters) : nothing)
		lag === nothing && continue
		if m.mean_iu >= 1
			stopping = true
		elseif m.mean_iu > score_to_beat
			score_to_beat, waiting = m.mean_iu, 0
		else
			waiting += 1
			stopping |= waiting >= lag
		end
		stopping && epoch >= min_epochs && break
	end
	adapters === nothing || lora_restore!(adapters, best_adapters)
	lora_record(trained_segmenter(model, tuned, best_layers, history[1:best], train, label, languages, base_label), adapters), report()
end

"""
The segmentation model `tuned` with the layers `layers` of its best epoch and Kraken's metadata of a model it has
trained: the validation metrics of `epochs` (counted from 0), its class mapping and VGSL specification, and where it
comes from (`model`, or `base_label`, its label, the folders of `pages`, `label`, `languages`), as `seshat`.
"""
function trained_segmenter(model::BaselineSegmenter, tuned::BaselineSegmenter, layers, epochs, pages, label, languages,
		base_label::AbstractString = "")
	metadata = copy(tuned.metadata)
	metadata["metrics"] = Any[Any[e.epoch - 1, Dict{String, Any}("val_accuracy" => e.accuracy, "val_mean_acc" => e.mean_accuracy,
		"val_mean_iu" => e.mean_iu, "val_freq_iu" => e.freq_iu, "val_metric" => e.mean_iu, "val_bl_precision" => e.precision,
		"val_bl_recall" => e.recall, "val_bl_f1" => e.f1)] for e in epochs]
	metadata["class_mapping"] = tuned.class_mapping
	metadata["vgsl"] = tuned.vgsl
	metadata["model_type"] = ["segmentation"]
	base = model_origin(model.metadata, "")
	isempty(base_label) && (base_label = isempty(base.label) ? "unknown" : base.label)
	metadata["seshat"] = Dict{String, Any}("label" => string(base_label, ":", label), "base_model" => base_label,
		"training_data" => join(unique(dirname.(abspath.(pages))), "; "), "languages" => languages, "references" => base.references)
	BaselineSegmenter(deepcopy(layers), tuned.height, tuned.channels, tuned.class_mapping, tuned.topline, tuned.bounding_regions,
		tuned.vgsl, metadata, tuned.prefix, tuned.biases)
end

"""
	save_model(path, model::BaselineSegmenter)

Writes the segmentation model `model` to `path` as a safetensors file, as Kraken 7.2 saves a segmentation model, which
Kraken and [`load_segmenter`](@ref) read: its tensors in PyTorch's layout, named as Kraken names them, under the prefix
it was read with (a new one for a model read from a Core ML file), with Kraken's metadata (`kraken_meta`), its class
mapping and VGSL specification as they now are. The biases of an LSTM read from a Core ML file, which keeps their sum,
are written as Kraken loads them, the recurrent bias the sum and the input bias 0. A `path` ending with `.onnx` is written
as an ONNX model, which ONNX Runtime and the other runtimes of ONNX run and only Seshat reads back, not Kraken
([`save_onnx`](@ref)).
"""
function save_model(path::AbstractString, model::BaselineSegmenter)
	extension = lowercase(splitext(path)[2])
	extension == ".onnx" && return save_onnx(path, model)
	extension == ".safetensors" ||
		throw(ArgumentError("save_model writes a segmentation model as .safetensors or .onnx, not $(repr(basename(path)))."))
	prefix = isempty(model.prefix) ? string(UUIDs.uuid4()) : model.prefix
	blocks = vgsl_blocks(model.vgsl, path)
	biases = isempty(model.biases) ? coreml_biases(blocks, model.layers) : model.biases
	metadata = Dict{String, Any}(model.metadata)
	metadata["model_type"] = ["segmentation"]
	metadata["_tasks"] = ["segmentation"]
	metadata["_model"] = "TorchVGSLModel"
	haskey(metadata, "_kraken_min_version") || (metadata["_kraken_min_version"] = "5.0.0")
	metadata["class_mapping"] = model.class_mapping
	metadata["vgsl"] = model.vgsl
	write_safetensors(path, Dict("kraken_meta" => JSON.json(Dict(prefix => metadata))), layer_tensors(blocks, model.layers, biases, prefix))
	path
end
