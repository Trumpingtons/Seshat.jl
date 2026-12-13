# The pages PP-DocLayoutV4 is fine-tuned on: the regions of each page, read from an ALTO or PAGE file, each with its
# kind and outline, and their reading order, turned into what the model predicts for each region (PaddlePaddle's
# technical report of PaddleOCR-VL-1.8, section 2.2.1): a quadrilateral, its centre and the offsets of its four corners
# from it, and a kind among the model's. The reading order is that of a PAGE file's ReadingOrder, else that of the
# regions in the file.

"""
	LayoutPage

A page to fine-tune PP-DocLayoutV4 on, read by [`layout_pages`](@ref): the path of its `image` and its `width` and
`height` in pixels; for each region, its `kind` as the file names it, its `class` among the model's kinds (from 0),
its quadrilateral (`quad`, the columns of a matrix of 10 rows: its centre, x and y, and the offsets of its corners from
it, plus 0.5, from the top left clockwise, as fractions of the page, as the model predicts them) and its place in the
reading order (`order`, from 0, -1 for a region outside it).
"""
struct LayoutPage
	image::String
	width::Int
	height::Int
	kinds::Vector{String}
	class::Vector{Int}
	quad::Matrix{Float32}
	order::Vector{Int}
end

Base.show(io::IO, page::LayoutPage) =
	print(io, "LayoutPage(", repr(basename(page.image)), ", ", length(page.class), " regions, ", count(>=(0), page.order), " in reading order)")

"""
The ids of the regions of a PAGE file in its reading order (`ReadingOrder`): an ordered group's regions and groups by
their `index`, an unordered group's in the order of the file, a group within a group in its place; `nothing` when the
file has none.
"""
function page_reading_order(root)
	node = first_descendant(root, "ReadingOrder")
	node === nothing && return nothing
	ids = String[]
	function walk(group)
		children = children_named(group, "RegionRefIndexed", "OrderedGroupIndexed", "UnorderedGroupIndexed", "RegionRef",
			"OrderedGroup", "UnorderedGroup")
		indexed = [something(tryparse(Int, something(attribute(c, "index"), "")), typemax(Int)) for c in children]
		for c in (endswith(EzXML.nodename(group), "UnorderedGroup") || endswith(EzXML.nodename(group), "UnorderedGroupIndexed") ?
				children : children[sortperm(indexed)])
			name = local_name(c)
			if name in ("RegionRefIndexed", "RegionRef")
				ref = attribute(c, "regionRef")
				ref === nothing || push!(ids, ref)
			else
				ref = attribute(c, "regionRef")
				ref === nothing || push!(ids, ref)
				walk(c)
			end
		end
	end
	for group in children_named(node, "OrderedGroup", "UnorderedGroup")
		walk(group)
	end
	ids
end

"""
The four corners of a region of outline `boundary` (pixels of the page), from the top left clockwise (on the page, its
y downwards), as PP-DocLayoutV4 predicts them: an outline of four points kept as it is, any other replaced by the
rectangle of least area around it (as OpenCV's `minAreaRect`); the corners ordered by their angle from the centre,
from the one nearest the top left.
"""
function layout_corners(boundary::AbstractVector{<:NTuple{2, Real}})
	points = unique([(Float32(x), Float32(y)) for (x, y) in boundary])
	corners = length(points) == 4 ? points : box_points(min_area_rect(points))
	cx, cy = sum(first, corners) / 4, sum(last, corners) / 4
	angles = [atan(Float64(y - cy), Float64(x - cx)) for (x, y) in corners]
	# the top left at -135 degrees, then clockwise on the page: -45, 45, 135
	turned = [mod(a + 3pi / 4 + pi / 4, 2pi) for a in angles]
	corners[sortperm(turned)]
end

"""
What PP-DocLayoutV4 predicts for a region of corners `corners` (pixels, from the top left clockwise) on a page of
`width` by `height` pixels: its centre, the mean of the corners, and the offsets of the corners from it plus 0.5, each
a fraction of the page's width or height.
"""
function layout_target(corners::AbstractVector{<:NTuple{2, Real}}, width::Int, height::Int)
	xs = [Float64(c[1]) / width for c in corners]
	ys = [Float64(c[2]) / height for c in corners]
	cx, cy = sum(xs) / 4, sum(ys) / 4
	target = Vector{Float32}(undef, 10)
	target[1], target[2] = cx, cy
	for k in 1:4
		target[2k + 1] = xs[k] - cx + 0.5
		target[2k + 2] = ys[k] - cy + 0.5
	end
	target
end

"""
The kinds of the model `labels` with the further kinds of the regions of `layouts` that `kinds` does not map to one of
them: with `new_kinds = :fail` (the default), none, a kind of no class being an error; with `:add`, each such kind in
the order it first appears, after the model's.
"""
function layout_labels(labels::Vector{String}, layouts, kinds::AbstractDict, new_kinds::Symbol)
	new_kinds in (:fail, :add) || throw(ArgumentError("new_kinds is :fail or :add, not $(repr(new_kinds))."))
	all_labels = copy(labels)
	for layout in layouts, region in layout.regions
		kind = String(get(kinds, region.kind, region.kind))
		kind in all_labels && continue
		new_kinds == :fail && throw(ArgumentError("The kind $(repr(region.kind)) of a region of $(layout.image) is not one of " *
			"the model's ($(join(labels, ", "))): map it to one with kinds = Dict($(repr(region.kind)) => ...), or add it " *
			"with new_kinds = :add."))
		push!(all_labels, kind)
	end
	all_labels
end

"""
	layout_pages(model, paths; kinds = Dict(), new_kinds = :fail) -> (pages, labels)

The pages of the ALTO or PAGE files `paths` to fine-tune the layout analysis model `model` (PP-DocLayoutV4, as
`load_segmenter(:pp_doclayoutv4)` loads it) on, each a [`LayoutPage`](@ref), and the kinds of region the model will
find, its own and the new ones. Each region with an outline is read with its kind, as [`read_layout`](@ref) reads it,
and given the model's kind `kinds[kind]`, or its own when the model has a kind of that name; with `new_kinds = :add`,
a kind the model does not have becomes a new kind, else it is an error. The reading order is that of a PAGE file's
`ReadingOrder`, a region it leaves out being outside the order (-1); else that of the regions in the file.
"""
function layout_pages(model::DocLayoutSegmenter, paths::AbstractVector{<:AbstractString}; kinds::AbstractDict = Dict{String, String}(),
		new_kinds::Symbol = :fail)
	layouts = [read_layout(path) for path in paths]
	labels = layout_labels(model.labels, layouts, kinds, new_kinds)
	index = Dict(label => i - 1 for (i, label) in enumerate(labels))
	pages = map(zip(paths, layouts)) do (path, layout)
		isfile(layout.image) || throw(ArgumentError("The image $(layout.image) of $(path) is not there."))
		image = read_image(layout.image)
		width, height = size(image, 2), size(image, 3)
		root = EzXML.root(EzXML.readxml(path))
		ordered = EzXML.nodename(root) == "PcGts" ? page_reading_order(root) : nothing
		regions = [r for r in layout.regions if length(unique(r.boundary)) >= 3]
		order = if ordered === nothing
			collect(0:length(regions) - 1)
		else
			place = Dict(id => i for (i, id) in enumerate(ordered))
			ranked = sortperm([get(place, r.id, typemax(Int)) for r in regions])
			o = fill(-1, length(regions))
			n = 0
			for i in ranked
				haskey(place, regions[i].id) || continue
				o[i] = n
				n += 1
			end
			o
		end
		quads = Matrix{Float32}(undef, 10, length(regions))
		for (j, r) in enumerate(regions)
			quads[:, j] = layout_target(layout_corners(r.boundary), width, height)
		end
		LayoutPage(layout.image, width, height, [r.kind for r in regions],
			[index[String(get(kinds, r.kind, r.kind))] for r in regions], quads, order)
	end
	pages, labels
end

"""
	parse_kinds(text) -> Dict{String, String}

The kinds of region of `text`, each `kind = model's kind`, one to a line or separated by commas or semicolons, as a
`Dict` for the `kinds` of [`layout_pages`](@ref) and [`fine_tune`](@ref); spaces around each name left out, and an
empty text none.

```julia
parse_kinds("MainZone = text, NumberingZone = number")
```
"""
function parse_kinds(text::AbstractString)
	kinds = Dict{String, String}()
	for part in split(text, r"[\n,;]")
		isempty(strip(part)) && continue
		pair = split(part, '=')
		length(pair) == 2 && !isempty(strip(pair[1])) && !isempty(strip(pair[2])) ||
			throw(ArgumentError("$(repr(strip(part))) is not a kind and the model's kind it is trained as, as MainZone = text."))
		kinds[String(strip(pair[1]))] = String(strip(pair[2]))
	end
	kinds
end

"""
	show_region_kinds(model, layouts; kinds = Dict(), new_kinds = :fail)

Prints the kinds of region of `layouts` ([`read_layout`](@ref)), each with how many the pages have and the kind of
`model` (PP-DocLayoutV4) it is trained as: its own when the model has it, that of `kinds`, a new kind with
`new_kinds = :add`, or, with `new_kinds = :fail`, none, which the training would stop on.
"""
function show_region_kinds(model::DocLayoutSegmenter, layouts; kinds::AbstractDict = Dict{String, String}(), new_kinds::Symbol = :fail)
	found = String[r.kind for layout in layouts for r in layout.regions]
	isempty(found) && return println("The pages have no regions.")
	missing_kinds = String[]
	for kind in unique(found)
		target = String(get(kinds, kind, kind))
		what = target in model.labels ? (target == kind ? "the model's own" : "as $(target)") :
			new_kinds == :add ? "a new kind, $(target)" : (push!(missing_kinds, kind); "not one of the model's")
		println(kind, " (", count(==(kind), found), "): ", what)
	end
	isempty(missing_kinds) || println("The training stops on ", join(missing_kinds, ", "),
		": put each in one of the model's kinds, or add new kinds.")
	nothing
end
