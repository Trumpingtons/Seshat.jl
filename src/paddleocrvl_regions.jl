# Ported from PaddleX 3.8.0 (paddlex/inference/pipelines/paddleocr_vl/pipeline.py and utils.py, and
# layout_parsing/utils.py), Copyright 2025 PaddlePaddle Authors, Apache License 2.0, changed in being written in Julia:
# see NOTICE.md.
#
# PaddleOCR-VL's pipeline reads a page region by region: PP-DocLayoutV4 finds the regions, in reading order; regions of
# text one under another, aligned on one side, are joined into one image and read together (`merge_blocks`); each is
# read with the prompt of its kind, a table's answer kept in OTSL's tokens and written as HTML, a formula's region first
# cut to its ink (`crop_margin`); images, charts and seals are not read; and an answer that ends repeating itself is cut.

"""The kinds of region PaddleOCR-VL-1.8's pipeline does not read: images, charts and seals (PaddleX's defaults)."""
const PADDLEOCRVL_UNREAD = ["image", "header_image", "footer_image", "chart", "seal"]

"""
	paddleocrvl_task(label) -> Union{String, Nothing}

The prompt with which PaddleOCR-VL's pipeline reads a region of the kind `label`: `"Table Recognition:"` for a table,
`"Formula Recognition:"` for a formula (but a formula's number), `"OCR:"` for the others; `nothing` for those it does
not read (`PADDLEOCRVL_UNREAD`).
"""
function paddleocrvl_task(label::AbstractString)
	label in PADDLEOCRVL_UNREAD && return nothing
	label == "table" && return "Table Recognition:"
	occursin("formula", label) && label != "formula_number" && return "Formula Recognition:"
	"OCR:"
end

# The part of the boxes `a` and `b` (left, top, right, bottom) that overlaps along x (`horizontal`) or y, over their
# span together, as PaddleX's `calculate_projection_overlap_ratio` (mode "union")
function projection_overlap(a, b, horizontal::Bool)
	s, e = horizontal ? (1, 3) : (2, 4)
	overlap = min(a[e], b[e]) - max(a[s], b[s])
	overlap <= 0 && return 0.0
	overlap / (max(a[e], b[e]) - min(a[s], b[s]))
end

# Whether the boxes `a` and `b` overlap by an area greater than 0, as PaddleX's `calculate_overlap_ratio(...) > 0`
boxes_overlap(a, b) = max(0, min(a[3], b[3]) - max(a[1], b[1])) * max(0, min(a[4], b[4]) - max(a[2], b[2])) > 0

"""
The images `images` (bands, width, height) one under another on a white page as wide as the widest, as PaddleX's
`merge_images` places them: each step `align`ed (`"center"`, `"right"` or `"left"`) between the images so far and the
next, the narrower moved to the middle (rounded down) or to the right.
"""
function merge_images(images::AbstractVector{<:AbstractArray{UInt8, 3}}, aligns::AbstractVector{<:AbstractString})
	length(images) == 1 && return copy(only(images))
	offsets = zeros(Int, length(images))
	width = size(images[1], 2)
	for i in 2:length(images)
		w = size(images[i], 2)
		step = max(width, w)
		align = aligns[i - 1]
		x1, x2 = align == "center" ? ((step - width) ÷ 2, (step - w) ÷ 2) : align == "right" ? (step - width, step - w) : (0, 0)
		offsets[1:i - 1] .+= x1
		offsets[i] = x2
		width = step
	end
	bands = maximum(size(image, 1) for image in images)
	canvas = fill(0xff, bands, width, sum(size(image, 3) for image in images))
	y = 0
	for (image, x) in zip(images, offsets)
		for b in 1:bands
			canvas[b, x + 1:x + size(image, 2), y + 1:y + size(image, 3)] = view(image, min(b, size(image, 1)), :, :)
		end
		y += size(image, 3)
	end
	canvas
end

"""
	merge_blocks(blocks; non_merge = [PADDLEOCRVL_UNREAD; "table"]) -> Vector

The regions `blocks` (each a named tuple of `image`, `region` and `matrix`, as `region_crops` gives them, in reading
order) with those of text that go together joined, as PaddleX's `merge_blocks` joins them: a region of text after
another of text, side by side and near, or one under the other, near, aligned on one side alone, with a region not
joined (a table, an image) in the box around both; the images of a group one under another (`merge_images`), unless
the group is three times higher than wide, the first region of the group taking the joined image and the others none
(`nothing`), with `group` the place of its first region; the regions not joined between a group's first and last
after the group.
"""
function merge_blocks(blocks::AbstractVector; non_merge::AbstractVector{<:AbstractString} = [PADDLEOCRVL_UNREAD; "table"])
	box(i) = blocks[i].region.box
	label(i) = blocks[i].region.label
	aligned(a, b) = abs(a - b) <= 5
	alignment(b, p) = aligned(b[1], p[1]) ? "left" : aligned(b[3], p[3]) ? "right" : "center"
	function crossed(i, p)
		b, q = box(i), box(p)
		outer = (min(q[1], b[1]), min(q[2], b[2]), max(q[3], b[3]), max(q[4], b[4]))
		any(k -> k != i && k != p && label(k) in non_merge && boxes_overlap(outer, box(k)), eachindex(blocks))
	end
	to_merge = [i for i in eachindex(blocks) if !(label(i) in non_merge)]
	groups = Tuple{Vector{Int}, Vector{String}}[]
	indices, aligns = Int[], String[]
	for (k, i) in enumerate(to_merge)
		if isempty(indices)
			indices, aligns = [i], String[]
			continue
		end
		p = to_merge[k - 1]
		b, q = box(i), box(p)
		overlap = projection_overlap(b, q, true)
		text = label(i) == "text" && label(p) == "text"
		cross = overlap == 0 && text && b[1] > q[3] && b[2] < q[4] && b[1] - q[3] < max(q[3] - q[1], b[3] - b[1]) * 0.3
		updown = overlap > 0 && text && b[4] >= q[2] && abs(b[2] - q[4]) < max(q[4] - q[2], b[4] - b[2]) * 0.5 &&
			xor(aligned(b[1], q[1]), aligned(b[3], q[3])) && crossed(i, p)
		if cross || updown
			push!(indices, i)
			push!(aligns, cross ? "center" : alignment(b, q))
		else
			push!(groups, (indices, aligns))
			indices, aligns = [i], String[]
		end
	end
	isempty(indices) || push!(groups, (indices, aligns))
	result = NamedTuple[]
	used = Set{Int}()
	i = 1
	while i <= length(blocks)
		found = false
		for (group, aligns) in groups
			first(group) == i && all(k -> !(k in used), group) || continue
			found = true
			images = [blocks[k].image for k in group]
			w, h = maximum(size(image, 2) for image in images), sum(size(image, 3) for image in images)
			if (w == 0 ? Inf : h / w) >= 3
				for k in group
					push!(result, (; blocks[k]..., group = nothing))
					push!(used, k)
				end
			else
				joined = merge_images(images, aligns)
				for (j, k) in enumerate(group)
					push!(result, (; blocks[k]..., image = j == 1 ? joined : nothing, group = first(group)))
					push!(used, k)
				end
			end
			for k in minimum(group) + 1:maximum(group) - 1
				if label(k) in non_merge
					push!(result, (; blocks[k]..., group = nothing))
					push!(used, k)
				end
			end
			i = maximum(group) + 1
			break
		end
		found && continue
		if label(i) in non_merge && !(i in used)
			push!(result, (; blocks[i]..., group = nothing))
			push!(used, i)
		end
		i += 1
	end
	result
end

"""
	crop_margin(image) -> image

The image `image` (bands, width, height) of a formula cut to the box around its ink, as PaddleX's `crop_margin` cuts
it: its grey (OpenCV's) stretched from its least to its greatest value to 0 to 255, the pixels of 200 or less ink;
the image as it is when it is of one grey or has no ink.
"""
function crop_margin(image::AbstractArray{UInt8, 3})
	grey = opencv_grey(image)
	low, high = Int(minimum(grey)), Int(maximum(grey))
	low == high && return image
	lut = zeros(UInt8, 256)
	for v in low:high
		lut[v + 1] = trunc(UInt8, (v - low) / (high - low) * 255)
	end
	ink = findall(v -> lut[v + 1] <= 200, grey)
	isempty(ink) && return image
	rows, columns = extrema(first.(Tuple.(ink))), extrema(last.(Tuple.(ink)))
	image[:, columns[1]:columns[2], rows[1]:rows[2]]
end

# The shortest text that, repeated, makes `s` whole, or nothing
function shortest_repeating(s::Vector{Char})
	n = length(s)
	for i in 1:n ÷ 2
		n % i == 0 || continue
		all(k -> s[k] == s[mod1(k, i)], 1:n) && return s[1:i]
	end
	nothing
end

# The text before a unit of at least `min_len` characters repeated `min_repeats` times or more at the end of `s`, the
# unit and how many times, the longest unit first, or nothing
function repeating_suffix(s::Vector{Char}; min_len::Int = 8, min_repeats::Int = 5)
	n = length(s)
	for i in n ÷ min_repeats:-1:min_len
		unit = s[n - i + 1:n]
		all(r -> s[n - r * i + 1:n - (r - 1) * i] == unit, 1:min_repeats) || continue
		count = 0
		while (count + 1) * i <= n && s[n - (count + 1) * i + 1:n - count * i] == unit
			count += 1
		end
		return s[1:n - count * i], unit, count
	end
	nothing
end

"""
	truncate_repetitive_content(content; line_threshold = 10, char_threshold = 10, min_len = 10, min_count = 3000) -> String

The answer `content` cut where it repeats itself, as PaddleX's `truncate_repetitive_content` cuts it, for an answer
of `min_count` characters or more: one line ending in a phrase repeated five times or more, the repeats more than half
of it, cut before them; one line that is a text repeated `char_threshold` times or more, that text; lines of which
one, repeated `line_threshold` times or more, is four in five, that line.
"""
function truncate_repetitive_content(content::AbstractString; line_threshold::Int = 10, char_threshold::Int = 10,
		min_len::Int = 10, min_count::Int = 3000)
	length(content) < min_count && return String(content)
	stripped = strip(content)
	isempty(stripped) && return String(content)
	characters = collect(stripped)
	if !occursin('\n', stripped) && length(characters) > 100
		found = repeating_suffix(characters)
		if found !== nothing
			prefix, unit, count = found
			length(unit) * count > length(characters) * 0.5 && return String(prefix)
		end
	end
	if !occursin('\n', stripped) && length(characters) > min_len
		unit = shortest_repeating(characters)
		unit !== nothing && length(characters) ÷ length(unit) >= char_threshold && return String(unit)
	end
	lines = [strip(line) for line in split(content, '\n') if !isempty(strip(line))]
	isempty(lines) && return String(content)
	length(lines) < line_threshold && return String(content)
	counts = Dict{String, Int}()
	order = String[]
	for line in lines
		haskey(counts, line) || push!(order, line)
		counts[line] = get(counts, line, 0) + 1
	end
	# the most common line, the first seen among those as common, as Python's Counter.most_common
	common = order[argmax([counts[line] for line in order])]
	counts[common] >= line_threshold && counts[common] / length(lines) >= 0.8 && return common
	String(content)
end

const OTSL_TAGS = ("<nl>", "<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>")
const OTSL_TAG = r"<nl>|<fcel>|<ecel>|<lcel>|<ucel>|<xcel>"

# OTSL's text cut into its tags and the texts between them, as Python's `re.split` with a group, empty texts kept
function otsl_split(s::AbstractString)
	parts = String[]
	at = 1
	for m in eachmatch(OTSL_TAG, s)
		push!(parts, s[at:prevind(s, m.offset)], m.match)
		at = m.offset + ncodeunits(m.match)
	end
	push!(parts, s[at:end])
	parts
end

# Each row of OTSL padded or cut to the width that differs least from the rows' (at least that of the last full cell
# of any row), as PaddleX's `otsl_pad_to_sqr_v2`
function otsl_pad(otsl::AbstractString)
	s = strip(otsl)
	occursin("<nl>", s) || return s * "<nl>"
	rows = Vector{Vector{String}}()
	least = Int[]
	for line in split(s, "<nl>")
		isempty(line) && continue
		cells = String[]
		for m in eachmatch(r"(?:<fcel>|<ecel>|<nl>|<lcel>|<ucel>|<xcel>).*?(?=(?:<fcel>|<ecel>|<nl>|<lcel>|<ucel>|<xcel>)|$)"s, line)
			push!(cells, m.match)
		end
		isempty(cells) && continue
		push!(rows, cells)
		push!(least, something(findlast(c -> startswith(c, "<fcel>"), cells), 0))
	end
	isempty(rows) && return "<nl>"
	from = maximum(least)
	to = max(from, maximum(length, rows))
	best, width = Inf, to
	for w in from:to
		cost = sum(abs(length(r) - w) for r in rows)
		if cost < best
			best, width = cost, w
		end
	end
	join([join(length(r) > width ? r[1:width] : [r; fill("<ecel>", width - length(r))]) for r in rows], "<nl>") * "<nl>"
end

"""
	otsl_to_html(otsl) -> String

The table PaddleOCR-VL writes in OTSL's tokens (`<fcel>` a cell with text, `<ecel>` an empty one, `<lcel>` and
`<ucel>` the cell to the left or above going on, `<xcel>` both, `<nl>` a new row) as an HTML table, as PaddleX's
`convert_otsl_to_html` writes it: its rows made as wide as each other, each cell's spans counted, its text escaped;
`""` for a table of no cell.
"""
function otsl_to_html(otsl::AbstractString)
	padded = otsl_pad(otsl)
	tokens = [m.match for m in eachmatch(OTSL_TAG, padded)]
	texts = [p for p in otsl_split(padded) if !isempty(strip(p))]
	rows = Vector{Vector{String}}()
	current = String[]
	for t in tokens
		if t == "<nl>"
			isempty(current) || push!(rows, current)
			current = String[]
		else
			push!(current, t)
		end
	end
	isempty(current) || push!(rows, current)
	if !isempty(rows)
		columns = maximum(length, rows)
		for r in rows
			append!(r, fill("<ecel>", columns - length(r)))
		end
		renewed = String[]
		k = 1
		for r in rows
			for t in r
				push!(renewed, t)
				if k <= length(texts) && texts[k] == t
					k += 1
					if k <= length(texts) && !(texts[k] in OTSL_TAGS)
						push!(renewed, texts[k])
						k += 1
					end
				end
			end
			push!(renewed, "<nl>")
			k <= length(texts) && texts[k] == "<nl>" && (k += 1)
		end
		texts = renewed
	end
	function count_right(c, r, which)
		span = 0
		while rows[r][c] in which
			c += 1
			span += 1
			c > length(rows[r]) && return span
		end
		span
	end
	function count_down(c, r, which)
		span = 0
		while rows[r][c] in which
			r += 1
			span += 1
			r > length(rows) && return span
		end
		span
	end
	cells = NamedTuple{(:text, :row, :column, :rows, :columns), Tuple{String, Int, Int, Int, Int}}[]
	r, c = 1, 1
	for (i, text) in enumerate(texts)
		if text == "<fcel>" || text == "<ecel>"
			row_span = column_span = 1
			right = 1
			cell_text = ""
			if text != "<ecel>"
				cell_text = texts[i + 1]
				right = 2
			end
			next_right = i + right <= length(texts) ? texts[i + right] : ""
			next_bottom = r + 1 <= length(rows) && c <= length(rows[r + 1]) ? rows[r + 1][c] : ""
			next_right in ("<lcel>", "<xcel>") && (column_span += count_right(c + 1, r, ("<lcel>", "<xcel>")))
			next_bottom in ("<ucel>", "<xcel>") && (row_span += count_down(c, r + 1, ("<ucel>", "<xcel>")))
			push!(cells, (text = String(strip(cell_text)), row = r, column = c, rows = row_span, columns = column_span))
		end
		text in ("<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>") && (c += 1)
		if text == "<nl>"
			r += 1
			c = 1
		end
	end
	isempty(cells) && return ""
	nrows, ncolumns = length(rows), isempty(rows) ? 0 : maximum(length, rows)
	grid = Matrix{Any}(nothing, nrows, ncolumns)
	for cell in cells
		for i in min(cell.row, nrows + 1):min(cell.row + cell.rows - 1, nrows), j in min(cell.column, ncolumns + 1):min(cell.column + cell.columns - 1, ncolumns)
			grid[i, j] = cell
		end
	end
	out = IOBuffer()
	write(out, "<table>")
	for i in 1:nrows
		write(out, "<tr>")
		for j in 1:ncolumns
			cell = grid[i, j]
			cell === nothing && (cell = (text = "", row = i, column = j, rows = 1, columns = 1))
			(cell.row != i || cell.column != j) && continue
			write(out, "<td")
			cell.rows > 1 && write(out, " rowspan=\"$(cell.rows)\"")
			cell.columns > 1 && write(out, " colspan=\"$(cell.columns)\"")
			write(out, ">", html_escape(strip(cell.text)), "</td>")
		end
		write(out, "</tr>")
	end
	write(out, "</table>")
	String(take!(out))
end

# Python's `html.escape` with `quote = True`
html_escape(s::AbstractString) = replace(s, "&" => "&amp;", "<" => "&lt;", ">" => "&gt;", "\"" => "&quot;", "'" => "&#x27;")

"""
The answer `text` of PaddleOCR-VL for a region of the kind `label` as PaddleX's pipeline keeps it: cut where it
repeats itself (from 5,000 characters for a table, 50 for the others); its LaTeX delimiters `\\(`, `\\)`, `\\[`, `\\]`
written as `\$` and `\$\$` (the `\$` it wrote dropped first, and all of them for a formula's number); a table's OTSL
written as HTML.
"""
function paddleocrvl_answer(text::AbstractString, label::AbstractString)
	s = truncate_repetitive_content(text; min_count = label == "table" ? 5000 : 50)
	if (occursin("\\(", s) && occursin("\\)", s)) || (occursin("\\[", s) && occursin("\\]", s))
		s = replace(s, "\$" => "")
		s = replace(s, "\\(" => " \$ ")
		s = replace(s, "\\)" => " \$")
		s = replace(s, "\\[\\[" => "\\[")
		s = replace(s, "\\]\\]" => "\\]")
		s = replace(s, "\\[" => " \$\$ ")
		s = replace(s, "\\]" => " \$\$ ")
		label == "formula_number" && (s = replace(s, "\$" => ""))
	end
	if label == "table"
		html = otsl_to_html(s)
		isempty(html) || (s = html)
	end
	s
end

"""
	read_regions(model::PaddleOCRVLRecogniser, image, regions; correction = nothing, layout_shape_mode = "auto",
		merge = true) -> Vector

The regions `regions` of the page `image` (from PP-DocLayoutV4, `analyse_layout`, in reading order) read by
PaddleOCR-VL as PaddleOCR-VL-1.8's pipeline reads them: cut out (`region_crops`, with the page's `correction`),
those of text that go together joined (`merge_blocks`, unless `merge = false`), each read with the prompt of its
kind (`paddleocrvl_task`), a formula's region cut to its ink first (`crop_margin`), a table's tokens kept; each
answer as PaddleX keeps it (`paddleocrvl_answer`). For each region, in order: its `region`, its `group` (the first
region of the ones joined with it, or `nothing`), and its `text` (`""` for a region not read, or read with the
region it is joined to).
"""
function read_regions(model::PaddleOCRVLRecogniser, image::AbstractArray{UInt8, 3}, regions::AbstractVector{LayoutRegion};
		correction = nothing, layout_shape_mode::AbstractString = "auto", merge::Bool = true)
	blocks = region_crops(image, regions; correction, layout_shape_mode)
	blocks = merge ? merge_blocks(blocks) : [(; b..., group = nothing) for b in blocks]
	map(blocks) do b
		label = b.region.label
		task = paddleocrvl_task(label)
		(task === nothing || b.image === nothing) && return (region = b.region, group = b.group, text = "")
		crop = b.image
		if task == "Formula Recognition:"
			cut = crop_margin(crop)
			size(cut, 2) > 2 && size(cut, 3) > 2 && (crop = cut)
		end
		(size(crop, 2) == 0 || size(crop, 3) == 0) && return (region = b.region, group = b.group, text = "")
		tokens, _ = paddleocrvl_read(model, crop; task)
		text = decode(model.tokenizer, tokens; special = label == "table")
		(region = b.region, group = b.group, text = paddleocrvl_answer(text, label))
	end
end

# The kinds of region PaddleOCR-VL-1.8's pipeline leaves out of its Markdown (`markdown_ignore_labels`)
const PADDLEOCRVL_MARKDOWN_IGNORE = ["number", "footnote", "header", "header_image", "footer", "footer_image", "aside_text"]

# A title's numbering, as PaddleX's `compile_title_pattern` finds it
const TITLE_NUMBERING = Regex("^\\s*(?<numbering>(?:[1-9][0-9]*(?:\\.[1-9][0-9]*)*[\\.、]?|[\\(（](?:[1-9][0-9]*|[" *
	"一二三四五六七八九十百千万亿零壹贰叁肆伍陆柒捌玖拾]+)[\\)）]|[一二三四五六七八九十百千万亿零壹贰叁肆伍陆柒捌玖拾]+[、\\.]?|" *
	"(?:I|II|III|IV|V|VI|VII|VIII|IX|X)(?:\\.|\\s)))(?<space>\\s*)(?<rest>.*)\$")

collapse_newlines(s::AbstractString) = replace(replace(s, "-\n" => ""), "\n" => " ")
centred_html(s::AbstractString; collapse::Bool = true) = "<div style=\"text-align: center;\">" * (collapse ? collapse_newlines(s) : s) * "</div>\n"

# A title with as many `#` as its numbering has levels, as PaddleX's `format_title`
function markdown_title(content::AbstractString)
	title = String(content)
	m = match(TITLE_NUMBERING, title)
	m === nothing || (title = strip(m[:numbering]) * " " * lstrip(m[:rest]))
	title = rstrip(title, '.')
	level = occursin('.', title) ? count(==('.'), title) + 1 : 1
	collapse_newlines("#" * "#"^level * " " * title)
end

# The first part of `content` (split at `splitter`) that is not blank written by `format` when it is one of `templates`
function markdown_first_line(content::AbstractString, templates, format, splitter::AbstractString)
	parts = split(content, splitter)
	for (i, part) in enumerate(parts)
		isempty(strip(part)) && continue
		lowercase(part) in templates && (parts[i] = format(part))
		break
	end
	join(parts, splitter)
end

"""
	paddleocrvl_markdown(blocks, width) -> String

The Markdown of a page of `width` pixels from its regions as `read_regions` reads them, as PaddleX writes PaddleOCR-VL's
(`MarkdownConverter`, `pretty`): each region by its kind, titles with `#`, text with its lines kept apart, tables as
centred HTML, formulas as written, images, charts and seals as centred `<img>` tags of the files PaddleX would save
them to; the kinds of `PADDLEOCRVL_MARKDOWN_IGNORE` left out; the regions apart by a blank line.
"""
function paddleocrvl_markdown(blocks::AbstractVector, width::Integer)
	normal(s) = replace(replace(s, "\n\n" => "\n"), "\n" => "\n\n")
	# a title with a level from `restructure_pages` with one `#` more than its level, as PaddleX's `format_para_title`
	paragraph_title(b) = (level = hasproperty(b, :level) ? b.level : nothing;
		level === nothing ? markdown_title(b.text) : collapse_newlines("#" ^ (level + 1) * " " * b.text))
	function image(b)
		x0, y0, x1, y1 = b.region.box
		path = "imgs/img_in_$(b.region.label)_box_$(x0)_$(y0)_$(x1)_$(y1).jpg"
		centred_html("<img src=\"$(collapse_newlines(path))\" alt=\"Image\" width=\"$(trunc(Int, (x1 - x0) / width * 100))%\" />")
	end
	table(b) = "\n" * replace(b.text, "<table>" => "<table border=1 style='margin: auto; word-wrap: break-word;'>",
		"<th>" => "<th style='text-align: center; word-wrap: break-word;'>", "<td>" => "<td style='text-align: center; word-wrap: break-word;'>")
	handlers = Dict{String, Function}(
		"paragraph_title" => paragraph_title, "abstract_title" => b -> markdown_title(b.text),
		"reference_title" => b -> markdown_title(b.text), "content_title" => b -> markdown_title(b.text),
		"doc_title" => b -> collapse_newlines("# " * b.text), "table_title" => b -> centred_html(b.text),
		"figure_title" => b -> centred_html(b.text), "chart_title" => b -> centred_html(b.text),
		"vision_footnote" => b -> normal(b.text), "text" => b -> normal(b.text), "ocr" => b -> normal(b.text),
		"vertical_text" => b -> normal(b.text), "reference_content" => b -> normal(b.text),
		"abstract" => b -> markdown_first_line(b.text, ("摘要", "abstract"), l -> "## $(l)\n", " "),
		"content" => b -> replace(replace(b.text, "-\n" => "  \n"), "\n" => "  \n"),
		"image" => image, "chart" => image, "seal" => image, "header_image" => image, "footer_image" => image,
		"formula" => b -> b.text, "display_formula" => b -> b.text, "inline_formula" => b -> b.text, "table" => table,
		"reference" => b -> markdown_first_line(b.text, ("参考文献", "references"), l -> "## $(l)", "\n"),
		"algorithm" => b -> strip(b.text, '\n'), "spotting" => b -> b.text, "number" => b -> b.text, "footnote" => b -> b.text,
		"header" => b -> b.text, "footer" => b -> b.text, "aside_text" => b -> b.text)
	for label in PADDLEOCRVL_MARKDOWN_IGNORE
		delete!(handlers, label)
	end
	markdown = ""
	for b in blocks
		handler = get(handlers, b.region.label, nothing)
		handler === nothing && continue
		text = String(handler(b))
		markdown = isempty(markdown) ? text : markdown * "\n\n" * text
	end
	markdown
end

"""
	read_page_regions(model::PaddleOCRVLRecogniser, page; layout = nothing, merge = true) -> (; regions, markdown, width)

The page `page` (a path, or an image of bands, width and height, as `read_image` reads it) read as PaddleOCR-VL-1.8's
pipeline in PaddleX 3.8 reads it: its regions found by PP-DocLayoutV4 with the pipeline's settings
(`PADDLEOCR_VL_LAYOUT`), `layout` the [`DocLayoutSegmenter`](@ref) to find them with, loaded with `load_segmenter(:pp_doclayoutv4)`
when `nothing`; each read by `model` as [`read_regions`](@ref) reads it, those of text that go together joined unless
`merge = false`; and the page written as Markdown, as [`paddleocrvl_markdown`](@ref) writes it. `regions` holds, for
each region in reading order, its `region`, its `group` and its `text`; `width` is the page's width in pixels. The page is not straightened, as the
pipeline does not by default.
"""
function read_page_regions(model::PaddleOCRVLRecogniser, page::Union{AbstractString, AbstractArray{UInt8, 3}};
		layout::Union{Nothing, DocLayoutSegmenter} = nothing, merge::Bool = true)
	image = page isa AbstractString ? read_image(page) : Array{UInt8, 3}(page)
	layout === nothing && (layout = load_segmenter(:pp_doclayoutv4))
	found = analyse_layout(layout, image; PADDLEOCR_VL_LAYOUT...)
	regions = read_regions(model, image, found.regions; layout_shape_mode = layout.settings.layout_shape_mode, merge)
	(regions = regions, markdown = paddleocrvl_markdown(regions, size(image, 2)), width = size(image, 2))
end

"""
	read_pages_regions(model::PaddleOCRVLRecogniser, files, regions, images = files; layout_shape_mode = "auto",
		merge = true) -> Vector

Each page of `files` read by PaddleOCR-VL region by region, as [`read_page_regions`](@ref) reads a page, from the
regions PP-DocLayoutV4 found on it (`regions`, as [`analyse_pages`](@ref) gives them, with PaddleOCR-VL-1.8's
settings, `PADDLEOCR_VL_LAYOUT`): on its image in `images` (each of `files` turned over, say, a path or an image of bands, width and height), each region read as
[`read_regions`](@ref) reads it, with `layout_shape_mode` and `merge`, and the page written as Markdown
([`paddleocrvl_markdown`](@ref)). For each page, its `regions` (each with its `region`, `group` and `text`), its `markdown`
and its `width` in pixels; [`restructure_pages`](@ref) puts the pages together. Prints, for each page, the number of its regions read and the time it took.
"""
function read_pages_regions(model::PaddleOCRVLRecogniser, files, regions, images = files;
		layout_shape_mode::AbstractString = "auto", merge::Bool = true)
	length(regions) == length(files) || throw(ArgumentError("$(length(regions)) lists of regions for $(length(files)) pages"))
	try
		map(files, regions, images) do file, found, image
			started = time()
			page = image isa AbstractString ? read_image(image) : image
			read = read_regions(model, page, found; layout_shape_mode, merge)
			n = count(r -> !isempty(r.text), read)
			println(basename(file), ": ", n, n == 1 ? " region" : " regions", " read in ", page_time(time() - started))
			(regions = read, markdown = paddleocrvl_markdown(read, size(page, 2)), width = size(page, 2))
		end
	finally
		free_buffers!(model)
	end
end

"""The formats of a document read region by region that [`write_parsed_document`](@ref) writes."""
const PARSED_FORMATS = (:md, :txt, :tables)

"""
	write_parsed_document(folder, name, files, pages, images = files; formats = PARSED_FORMATS,
		layout_shape_mode = "auto") -> Vector{String}

Writes in `folder` the pages of `files` as [`read_pages_regions`](@ref) read them (`pages`), on their images
`images` (paths, or images of bands, width and height), in the formats of `formats`:

- `:md`, Markdown: each page as PaddleX writes it ([`paddleocrvl_markdown`](@ref)), as `f001/f001.md`, in a folder
  named after its image, with the crops of its images, charts and seals, as [`region_crops`](@ref) cuts them, in its
  folder `imgs`, under the names its Markdown gives them; and all the pages together as `name.md`, one after another,
  apart by a blank line, the crops named from there;
- `:txt`, plain text: as `name.txt`, the text of every region read but the tables, in reading order, the regions
  apart by a blank line, each page under the name of its image in brackets;
- `:tables`, each table as an HTML page of its own, `f001/f001.table1.html` and so on.

Gives the files written, and prints them.
"""
function write_parsed_document(folder::AbstractString, name::AbstractString, files, pages, images = files;
		formats = PARSED_FORMATS, layout_shape_mode::AbstractString = "auto")
	length(pages) == length(files) || throw(ArgumentError("$(length(pages)) pages read for $(length(files)) files"))
	unknown = setdiff(Symbol.(formats), PARSED_FORMATS)
	isempty(unknown) || throw(ArgumentError("The formats are $(join(repr.(PARSED_FORMATS), ", ")), not $(join(repr.(unknown), ", "))."))
	formats = Symbol.(formats)
	folder = abspath(expanduser(folder))
	mkpath(folder)
	written = String[]
	stems = [splitext(basename(file))[1] for file in files]
	if :md in formats || :tables in formats
		for (stem, page, image) in zip(stems, pages, images)
			place = joinpath(folder, stem)
			mkpath(place)
			if :md in formats
				page_file = joinpath(place, stem * ".md")
				write(page_file, page.markdown)
				push!(written, page_file)
				figures = [r.region for r in page.regions if r.region.label in PADDLEOCRVL_UNREAD]
				if !isempty(figures)
					mkpath(joinpath(place, "imgs"))
					for crop in region_crops(image isa AbstractString ? read_image(image) : image, figures; layout_shape_mode)
						crop.image === nothing && continue
						x0, y0, x1, y1 = crop.region.box
						path = joinpath(place, "imgs", "img_in_$(crop.region.label)_box_$(x0)_$(y0)_$(x1)_$(y1).jpg")
						bands, width, height = size(crop.image)
						byte(v) = reinterpret(FixedPointNumbers.N0f8, v)
						pixels = [bands == 1 ? ColorTypes.RGB(byte(crop.image[1, x, y]), byte(crop.image[1, x, y]), byte(crop.image[1, x, y])) :
							ColorTypes.RGB(byte(crop.image[1, x, y]), byte(crop.image[2, x, y]), byte(crop.image[3, x, y])) for y in 1:height, x in 1:width]
						FileIO.save(path, pixels)
						push!(written, path)
					end
				end
			end
			if :tables in formats
				tables = [r.text for r in page.regions if r.region.label == "table" && !isempty(r.text)]
				for (i, table) in enumerate(tables)
					path = joinpath(place, "$(stem).table$(i).html")
					write(path, "<!DOCTYPE html>\n<html>\n<head><meta charset=\"utf-8\"><title>$(stem), table $(i)</title></head>\n<body>\n", table, "\n</body>\n</html>\n")
					push!(written, path)
				end
			end
		end
	end
	if :md in formats
		path = joinpath(folder, name * ".md")
		write(path, join([replace(page.markdown, "src=\"imgs/" => "src=\"$(stem)/imgs/") for (stem, page) in zip(stems, pages)], "\n\n"))
		push!(written, path)
	end
	if :txt in formats
		path = joinpath(folder, name * ".txt")
		open(path, "w") do io
			for (file, page) in zip(files, pages)
				println(io, "[", basename(file), "]")
				texts = [r.text for r in page.regions if r.region.label != "table" && !isempty(strip(r.text))]
				println(io, join(texts, "\n\n"))
				println(io)
			end
		end
		push!(written, path)
	end
	foreach(path -> println("Written: ", path), written)
	written
end
