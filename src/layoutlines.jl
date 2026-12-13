# The lines of a page and the regions PP-DocLayoutV4 finds on it (analyse_layout): the lines put in the reading order
# of the regions, or found region by region.

"""
The kinds of region of PP-DocLayoutV4 that [`segment_regions`](@ref) finds lines in by default: all but pictures
(images, charts, seals, and the images of headers and footers) and formulas within the text, whose lines are those
of the text around them.
"""
const LAYOUT_TEXT_KINDS = ["abstract", "algorithm", "aside_text", "content", "display_formula", "doc_title",
	"figure_title", "footer", "footnote", "formula_number", "header", "number", "paragraph_title", "reference",
	"reference_content", "table", "text", "vertical_text", "vision_footnote"]

"""The outline of the region `r` on a page of `width` by `height` pixels: its corners in whole pixels, cut to the page, or its box."""
function region_outline(r::LayoutRegion, width::Int, height::Int)
	x1, y1, x2, y2 = r.box
	r.quad === nothing && return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
	[(clamp(round(Int, x), 0, width), clamp(round(Int, y), 0, height)) for (x, y) in r.quad]
end

"""Whether the point (`x`, `y`) lies within the polygon `corners`, by the crossings of a ray to its right."""
function within_polygon(x::Float64, y::Float64, corners)
	inside = false
	n = length(corners)
	for i in 1:n
		(x1, y1), (x2, y2) = corners[i], corners[mod1(i + 1, n)]
		if (y1 > y) != (y2 > y) && x < x1 + (y - y1) * (x2 - x1) / (y2 - y1)
			inside = !inside
		end
	end
	inside
end

"""The points of the baseline `baseline`, a pixel apart along each of its segments, which a line's share of a region is measured by."""
function baseline_points(baseline::Vector{NTuple{2, Int}})
	length(baseline) == 1 && return [Float64.(baseline[1])]
	points = NTuple{2, Float64}[]
	for i in 1:length(baseline) - 1
		(x1, y1), (x2, y2) = baseline[i], baseline[i + 1]
		steps = max(1, ceil(Int, hypot(x2 - x1, y2 - y1)))
		for k in 0:steps - (i < length(baseline) - 1 ? 1 : 0)
			t = k / steps
			push!(points, (x1 + t * (x2 - x1), y1 + t * (y2 - y1)))
		end
	end
	points
end

"""
The region of `outlines` that holds the line `line`: the one that holds the largest share of its baseline, the first
in order of those that hold as much, or 0 when none holds any of it.
"""
function line_region(line::TextLine, outlines::Vector{Vector{NTuple{2, Int}}})
	isempty(line.baseline) && return 0
	points = baseline_points(line.baseline)
	shares = [count(p -> within_polygon(p[1], p[2], o), points) for o in outlines]
	best = isempty(shares) ? 0 : maximum(shares)
	best == 0 ? 0 : findfirst(==(best), shares)
end

"""
The lines `lines` (with their kinds `kinds`, and for each the index of its region in `regions`, 0 for none) of a page
of `width` by `height` pixels, as a [`Segmentation`](@ref) whose regions are `regions`: the lines of each region in
the order of the regions, each region's in the order they come in, then those of no region, renamed `line_1`,
`line_2`... in that order.
"""
function layout_segmentation(path::AbstractString, width::Int, height::Int, lines::Vector{TextLine}, kinds::Vector{String},
		owners::Vector{Int}, regions::AbstractVector{LayoutRegion})
	order = sortperm(owners; by = k -> k == 0 ? typemax(Int) : k, alg = Base.Sort.DEFAULT_STABLE)
	renamed = [TextLine("line_$(i)", lines[k].baseline, lines[k].boundary, lines[k].text) for (i, k) in enumerate(order)]
	outlines = [Region("region_$(j)", r.label, region_outline(r, width, height)) for (j, r) in enumerate(regions)]
	Segmentation(path, width, height, renamed, kinds[order], outlines, [owners[k] == 0 ? Int[] : [owners[k]] for k in order])
end

"""
	order_lines(segmentation, regions) -> Segmentation

The lines of `segmentation` (from [`segment`](@ref), with any segmentation model) put in the reading order of the
`regions` PP-DocLayoutV4 found on the same page ([`analyse_layout`](@ref)), whose order is that of the vector: each
line given to the region that holds the largest share of its baseline, the lines of each region in the order the
segmentation gave them, and the lines no region holds after all the others. The result's regions are `regions`, each
with its kind, and each line is named again, `line_1`, `line_2`... in the new order.
"""
function order_lines(segmentation::Segmentation, regions::AbstractVector{LayoutRegion})
	outlines = [region_outline(r, segmentation.width, segmentation.height) for r in regions]
	owners = [line_region(line, outlines) for line in segmentation.lines]
	layout_segmentation(segmentation.image, segmentation.width, segmentation.height, segmentation.lines,
		segmentation.kinds, owners, regions)
end

"""
	segment_regions(model, image, regions; kinds = LAYOUT_TEXT_KINDS, path = "", text_direction = "horizontal-lr",
		kwargs...) -> Segmentation

The lines of the page `image` (bands, width, height) found region by region: for each of the `regions` PP-DocLayoutV4
found on it ([`analyse_layout`](@ref)) whose kind is one of `kinds`, the page whitened all but that region (its box,
whitened beyond its corners, as [`region_crops`](@ref) cuts it), and its lines found by the segmentation model `model`
([`segment`](@ref), with `text_direction` and `kwargs`). The page keeps its size, so that a model that scales the page
to a size of its own, as BLLA scales it to 1,200 pixels high, sees each region at the scale of the page; the model
runs once for each region. The lines of each region come in the order `model` gives them, the regions in theirs; a
line is given to the region it was found in. The result's regions are `regions`, each with its kind, and its lines are
named `line_1`, `line_2`... in that order.
"""
function segment_regions(model::AbstractSegmenter, image::Array{UInt8, 3}, regions::AbstractVector{LayoutRegion};
		kinds::AbstractVector{<:AbstractString} = LAYOUT_TEXT_KINDS, path::AbstractString = "",
		text_direction::AbstractString = "horizontal-lr", kwargs...)
	_, width, height = size(image)
	lines, line_kinds, owners = TextLine[], String[], Int[]
	chosen = [j for (j, r) in enumerate(regions) if r.label in kinds]
	page = similar(image)
	for (j, crop) in zip(chosen, region_crops(image, regions[chosen]))
		left, top, right, bottom = regions[j].box
		# a region of less than 2 pixels either way has no line to find
		(right - left < 2 || bottom - top < 2) && continue
		fill!(page, 0xff)
		page[:, left + 1:right, top + 1:bottom] = crop.image
		found = segment(model, page; text_direction, kwargs...)
		append!(lines, found.lines)
		append!(line_kinds, found.kinds)
		append!(owners, fill(j, length(found.lines)))
	end
	layout_segmentation(path, width, height, lines, line_kinds, owners, regions)
end

"""
	analyse_pages(model, files, images = files; reuse = false, folder = ".regions", settings...) -> Vector{Vector{LayoutRegion}}

The regions PP-DocLayoutV4 `model` finds on each page, in reading order ([`analyse_layout`](@ref), with `settings`,
as `layout_split_formula = true`): on `images`, the page images it reads (each of `files` turned over, say). Prints
the number of regions of each page and the time it took. With `reuse = true`, a page whose regions are already in
`folder` beside it, as [`write_regions`](@ref) wrote them for the same image, has them read from there
([`saved_regions`](@ref)) and is not analysed again; the others are analysed.
"""
function analyse_pages(model::DocLayoutSegmenter, files, images = files; reuse::Bool = false, folder::AbstractString = ".regions",
		settings...)
	map(files, images) do file, image
		started = time()
		saved = reuse ? saved_regions(file, image; folder, labels = model.labels, skip_order_labels = model.settings.skip_order_labels) : nothing
		if saved !== nothing
			println(basename(file), ": ", length(saved), length(saved) == 1 ? " region" : " regions", " read from ", saved_regions_file(file, folder))
			return saved
		end
		regions = analyse_layout(model, read_image(image); settings...).regions
		n = length(regions)
		println(basename(file), ": ", n, n == 1 ? " region" : " regions", " found in ", page_time(time() - started))
		regions
	end
end

"""The file of the regions of the page `file` in `folder` beside it, as [`write_regions`](@ref) names it, in ALTO or PAGE XML, or `nothing`."""
function saved_regions_file(file, folder::AbstractString)
	stem = joinpath(dirname(file), folder, splitext(basename(file))[1])
	for format in ("alto", "page")
		isfile("$(stem).$(format).xml") && return "$(stem).$(format).xml"
	end
	nothing
end

"""
	saved_regions(file, image = file; folder = ".regions", labels = String[], skip_order_labels = DOCLAYOUT_SKIP_ORDER)
		-> Union{Vector{LayoutRegion}, Nothing}

The regions of the page `file` as [`write_regions`](@ref) wrote them in `folder` beside it, by Transcribe a Document's
or Parse a Document's Layout Phase, read back, or `nothing` when there are none or they were found on another image
than `image`. Each region keeps its kind and its outline in whole pixels, its corners its quadrilateral and the box
around them its box; its class is its kind's place in `labels`, from 0 (-1 for a kind not there); its score, which the
file does not keep, is 1; and its place in the reading order is its place among the regions of the file, in their
order, the kinds of `skip_order_labels` left out, which have none.
"""
function saved_regions(file, image = file; folder::AbstractString = ".regions", labels::AbstractVector{<:AbstractString} = String[],
		skip_order_labels::AbstractVector{<:AbstractString} = DOCLAYOUT_SKIP_ORDER)
	path = saved_regions_file(file, folder)
	path === nothing && return nothing
	layout = read_layout(path)
	normpath(abspath(layout.image)) == normpath(abspath(image)) || return nothing
	place = 0
	map(layout.regions) do region
		xs, ys = first.(region.boundary), last.(region.boundary)
		box = (minimum(xs), minimum(ys), maximum(xs), maximum(ys))
		quad = length(region.boundary) == 4 ? Tuple((Float32(x), Float32(y)) for (x, y) in region.boundary) : nothing
		class = something(findfirst(==(region.kind), labels), 0) - 1
		order = region.kind in skip_order_labels ? nothing : (place += 1)
		LayoutRegion(region.kind, class, 1.0f0, box, quad, order)
	end
end

"""
	write_regions(files, regions, images = files; folder = ".regions", format = :alto) -> Vector{String}

Writes the regions PP-DocLayoutV4 found on each page of `files` ([`analyse_pages`](@ref)), in reading order, each with
its kind and outline and with no line, in ALTO (`format = :alto`) or PAGE XML (`:page`), as `f228v.alto.xml` in the
folder `folder` beside each page (`""`, beside it), naming its image in `images`. Gives the files written, and prints
each with its number of regions.
"""
function write_regions(files, regions, images = files; folder::AbstractString = ".regions", format = :alto)
	format = Symbol(format)
	format in (:alto, :page) || throw(ArgumentError("format is :alto or :page, not $(repr(format))."))
	map(files, regions, images) do file, found, image
		place = joinpath(dirname(file), folder)
		mkpath(place)
		regions_file = joinpath(place, splitext(basename(file))[1] * ".$(format).xml")
		_, width, height = size(read_image(image))
		s = layout_segmentation(image_reference(image, place), width, height, TextLine[], String[], Int[], found)
		format == :alto ? write_alto(regions_file, s) : write_page_xml(regions_file, s)
		println("Written: ", regions_file, ", ", length(found), length(found) == 1 ? " region" : " regions")
		regions_file
	end
end
