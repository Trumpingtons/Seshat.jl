# Ported from PaddleX 3.8 (paddlex/inference/pipelines/components/common/crop_image_regions.py: CropByBoxes,
# rectify_shape_crop and _rot90_matrix), Copyright PaddlePaddle Authors, Apache License 2.0: see NOTICE.md.
#
# The regions PP-DocLayoutV4 finds cut out of their page, as PaddleOCR-VL cuts them for its vision-language model: each
# region's box, the page beyond its quadrilateral whitened, and, when the page is to be corrected, either turned by
# quarter turns, or straightened by the page's homography (page_correction): the region's shape taken through it, its
# box in the corrected page cut out at the size that keeps the region's pixels as many as on the page.

"""PaddleX's `_region_shape`: the corners a region `r` is cut out by, its quadrilateral, or its box with `layout_shape_mode = "rect"` or without one."""
function crop_shape(r::LayoutRegion, layout_shape_mode::AbstractString)
	layout_shape_mode != "rect" && r.quad !== nothing && return [(Float64(x), Float64(y)) for (x, y) in r.quad]
	x1, y1, x2, y2 = Float64.(r.box)
	[(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
end

"""
PaddleX's `rectify_shape_crop`: the shape `points` of the page `image` (bands, width, height) taken through the page
homography `homography` and cut out of the corrected page, scaled so that it covers as many pixels as on the page (at
most 4 times larger along a side than its box on the page), the corrected page drawn by OpenCV's `warpPerspective`
(bilinear, white beyond the page) and whitened beyond the shape; with the matrix from the page to the crop, or `nothing`
when the crop is less than 2 pixels wide or high.
"""
function rectify_crop(image::AbstractArray{UInt8, 3}, points::Vector{NTuple{2, Float64}}, homography::AbstractMatrix{Float64};
		min_size::Int = 2, max_scale::Float64 = 4.0)
	warped = opencv_perspective(points, homography)
	area_src = contour_area(points)
	area_dst = contour_area(warped)
	scale = area_src > 0 && area_dst > 0 ? sqrt(area_src / area_dst) : 1.0
	extent(p) = (maximum(first.(p)) - minimum(first.(p)), maximum(last.(p)) - minimum(last.(p)))
	in_sides = sort([max(v, 1.0) for v in extent(points)])
	out_sides = sort([v * scale for v in extent(warped)])
	grow = max(out_sides[1] / in_sides[1], out_sides[2] / in_sides[2])
	grow > max_scale && (scale *= max_scale / grow)
	warped = [(x * scale, y * scale) for (x, y) in warped]
	left, top = minimum(first.(warped)), minimum(last.(warped))
	width = round(Int, maximum(first.(warped)) - left)
	height = round(Int, maximum(last.(warped)) - top)
	(width < min_size || height < min_size) && return nothing
	matrix = [scale 0.0 -left; 0.0 scale -top; 0.0 0.0 1.0] * homography
	crop = warp_linear(image, matrix, width, height)
	mask = zeros(UInt8, height, width)
	fill_poly!(mask, [(round(Int, x), round(Int, y)) for (x, y) in opencv_perspective(points, matrix)], 0x01)
	whiten!(crop, mask)
	(image = crop, matrix = matrix)
end

"""Whitens the pixels of `crop` (bands, width, height) outside `mask` (rows by columns)."""
function whiten!(crop::AbstractArray{UInt8, 3}, mask::AbstractMatrix{UInt8})
	@inbounds for y in axes(mask, 1), x in axes(mask, 2)
		mask[y, x] == 0 && (crop[:, x, y] .= 0xff)
	end
	crop
end

"""
PaddleX's `_rot90_matrix`: the matrix from the pixels of a crop of `width` by `height` to those of the crop turned `k`
quarter turns to the left (`np.rot90`).
"""
function rot90_matrix(k::Int, width::Int, height::Int)
	m = [1.0 0.0 0.0; 0.0 1.0 0.0; 0.0 0.0 1.0]
	for step in 0:mod(k, 4) - 1
		side = iseven(step) ? width : height
		m = [0.0 1.0 0.0; -1.0 0.0 side - 1.0; 0.0 0.0 1.0] * m
	end
	m
end

"""The crop `crop` (bands, width, height) turned `k` quarter turns to the left, as numpy's `rot90` turns an image."""
function turn_crop(crop::AbstractArray{UInt8, 3}, k::Int)
	_, width, height = size(crop)
	k = mod(k, 4)
	k == 0 && return copy(crop)
	k == 2 && return crop[:, end:-1:1, end:-1:1]
	out = similar(crop, size(crop, 1), height, width)
	@inbounds for y in 1:width, x in 1:height
		out[:, x, y] = k == 1 ? crop[:, width + 1 - y, x] : crop[:, y, height + 1 - x]
	end
	out
end

"""
	region_crops(image, regions; correction = nothing, layout_shape_mode = "auto") -> Vector

The `regions` of the page `image` (bands, width, height), as [`analyse_layout`](@ref) finds them, cut out of it as
PaddleOCR-VL cuts them for its vision-language model (PaddleX's `CropByBoxes`), each as a named tuple of its crop
(`image`, bands, width and height), its region (`region`) and the matrix from the page's pixels to the crop's
(`matrix`, `nothing` for a crop cut straight out of the page):

- without `correction`, each region's box, the page beyond its quadrilateral whitened (unless `layout_shape_mode =
  "rect"`);
- with `correction`, a plan of [`page_correction`](@ref): its `quarter_turns`, each crop turned by that many quarter
  turns to the left; or its `homography`, each region straightened by it, its quadrilateral (its box with
  `layout_shape_mode = "rect"`) taken through it and cut out of the corrected page at the size that keeps its pixels
  as many as on the page, the corrected page beyond it white. A region too small to straighten is cut straight out.
"""
function region_crops(image::AbstractArray{UInt8, 3}, regions::AbstractVector{LayoutRegion}; correction = nothing,
		layout_shape_mode::AbstractString = "auto")
	homography = correction === nothing ? nothing : correction.homography
	turns = correction === nothing ? 0 : correction.quarter_turns
	map(regions) do r
		if homography !== nothing
			straightened = rectify_crop(image, crop_shape(r, layout_shape_mode), homography)
			straightened === nothing || return (image = straightened.image, region = r, matrix = straightened.matrix)
		end
		left, top, right, bottom = r.box
		crop = image[:, left + 1:right, top + 1:bottom]
		if layout_shape_mode != "rect" && r.quad !== nothing
			mask = zeros(UInt8, bottom - top, right - left)
			fill_poly!(mask, [(trunc(Int, x) - left, trunc(Int, y) - top) for (x, y) in r.quad], 0x01)
			whiten!(crop, mask)
		end
		matrix = nothing
		if mod(turns, 4) != 0 && homography === nothing
			matrix = rot90_matrix(turns, right - left, bottom - top) * [1.0 0.0 -left; 0.0 1.0 -top; 0.0 0.0 1.0]
			crop = turn_crop(crop, turns)
		end
		(image = crop, region = r, matrix = matrix)
	end
end
