# The pages of a document read region by region put together as PaddleX 3.8's PaddleOCR-VL pipeline puts them
# together (`restructure_pages`, without its model `use_doc_postprocess`): a table that runs on to the next page joined
# into one (layout_parsing/merge_table.py, from MinerU), and the titles of paragraphs given levels from their numbering,
# their words and the height of their lines (layout_parsing/title_level.py).

# ---------------------------------------------------------------------------------------------------------------------
# Tables in HTML, as BeautifulSoup's html.parser reads the tables `otsl_to_html` writes

const HTML_TABLE_ROW = r"<tr\b[^>]*>.*?</tr>"s
const HTML_TABLE_CELL = r"<(?<tag>td|th)\b(?<attributes>[^>]*)>(?<text>.*?)</(?:td|th)>"s
const HTML_TAG = r"<[^>]*>"

# The entities `html_escape` writes, and numeric ones, as characters
html_unescape(s::AbstractString) = replace(s, r"&(?:#[xX](?<hex>[0-9a-fA-F]+)|#(?<decimal>[0-9]+)|(?<name>amp|lt|gt|quot|apos|nbsp));" => function (entity)
	m = match(r"&(?:#[xX](?<hex>[0-9a-fA-F]+)|#(?<decimal>[0-9]+)|(?<name>[a-z]+));", entity)
	m[:hex] !== nothing && return string(Char(parse(UInt32, m[:hex]; base = 16)))
	m[:decimal] !== nothing && return string(Char(parse(UInt32, m[:decimal])))
	Dict("amp" => "&", "lt" => "<", "gt" => ">", "quot" => "\"", "apos" => "'", "nbsp" => "\u00a0")[m[:name]]
end)

# A table written again as BeautifulSoup writes it (`str(soup)`): the text between tags with its entities read and
# only &, < and > written as entities again
html_rewritten(html::AbstractString) = replace(html, r"(?<=^|>)[^<]+" => text ->
	replace(html_unescape(text), "&" => "&amp;", "<" => "&lt;", ">" => "&gt;"))

table_rows(html::AbstractString) = collect(eachmatch(HTML_TABLE_ROW, html))
row_cells(row::RegexMatch) = collect(eachmatch(HTML_TABLE_CELL, row.match))
cell_span(cell::RegexMatch, name::AbstractString) =
	(m = match(Regex("\\b$(name)\\s*=\\s*[\"']?(\\d+)"), cell[:attributes]); m === nothing ? 1 : parse(Int, m[1]))
cell_text(cell::RegexMatch) = html_unescape(replace(cell[:text], HTML_TAG => ""))

# PaddleX's `full_to_half`: the full-width forms of ASCII as ASCII
full_to_half(s::AbstractString) = map(c -> '\uff01' <= c <= '\uff5e' ? Char(UInt32(c) - 0xfee0) : c, s)

# The columns of a table, its cells laid out with their spans (`calculate_table_total_columns`)
function table_columns(html::AbstractString)
	occupied = Dict{Int, Set{Int}}()
	columns = 0
	for (r, row) in enumerate(table_rows(html))
		c = 0
		taken = get!(occupied, r, Set{Int}())
		for cell in row_cells(row)
			while c in taken
				c += 1
			end
			colspan, rowspan = cell_span(cell, "colspan"), cell_span(cell, "rowspan")
			for i in r:r + rowspan - 1, j in c:c + colspan - 1
				push!(get!(occupied, i, Set{Int}()), j)
			end
			c += colspan
			columns = max(columns, c)
		end
	end
	columns
end

# The rows at the head of two tables that are the same, their texts without spaces and their spans
# (`detect_table_headers`, at most `most` rows)
function header_rows(earlier::AbstractString, later::AbstractString; most::Integer = 5)
	rows1, rows2 = table_rows(earlier), table_rows(later)
	same = 0
	for i in 1:min(length(rows1), length(rows2), most)
		cells1, cells2 = row_cells(rows1[i]), row_cells(rows2[i])
		length(cells1) == length(cells2) || break
		key(c) = (filter(!isspace, full_to_half(cell_text(c))), cell_span(c, "colspan"))
		all(key(c1) == key(c2) for (c1, c2) in zip(cells1, cells2)) || break
		same += 1
	end
	same
end

# The last row of the first table and the first row of the second after the rows they share have as many columns,
# their spans counted or not (`check_rows_match`)
function rows_match(earlier::AbstractString, later::AbstractString)
	rows1, rows2 = table_rows(earlier), table_rows(later)
	(isempty(rows1) || isempty(rows2)) && return false
	headers = header_rows(earlier, later)
	length(rows2) > headers || return false
	last_row, first_row = row_cells(rows1[end]), row_cells(rows2[headers + 1])
	sum(c -> cell_span(c, "colspan"), last_row; init = 0) == sum(c -> cell_span(c, "colspan"), first_row; init = 0) ||
		length(last_row) == length(first_row)
end

# The rows of the second table after the rows the two share put at the end of the first (`perform_table_merge`)
function joined_table(earlier::AbstractString, later::AbstractString)
	headers = header_rows(earlier, later)
	rows1, rows2 = table_rows(earlier), table_rows(later)
	moved = join(r.match for r in rows2[headers + 1:end])
	# the end of the element the last row is in
	after = rows1[end].offset + ncodeunits(rows1[end].match)
	closing = findnext("</", earlier, after)
	place = closing === nothing ? ncodeunits(earlier) + 1 : first(closing)
	html_rewritten(earlier[1:prevind(earlier, place)] * moved * earlier[place:end])
end

# What may follow a table at the end of its page, and come before it at the head of the next (`can_merge_tables`;
# PaddleX's `is_skippable` also looks for words such as "continued" in attributes its blocks do not have, so only
# the kinds count)
const TABLE_FOLLOWERS = ("footer", "vision_footnote", "number", "footnote", "footer_image", "seal")
const TABLE_LEADERS = ("header", "header_image", "number", "seal")

# Whether the table `i` of page `prev` and the table `j` of page `curr` are one table (`can_merge_tables`)
function tables_join(prev, i::Integer, prev_texts, curr, j::Integer, curr_texts)
	x0, _, x1, _ = prev[i].region.box
	x2, _, x3, _ = curr[j].region.box
	w_prev, w_curr = x1 - x0, x3 - x2
	(w_prev == 0 || w_curr == 0) && return false
	abs(w_curr - w_prev) / min(w_curr, w_prev) >= 0.1 && return false
	all(b.region.label in TABLE_FOLLOWERS for b in prev[i + 1:end]) || return false
	all(b.region.label in TABLE_LEADERS for b in curr[1:j - 1]) || return false
	(isempty(prev_texts[i]) || isempty(curr_texts[j])) && return false
	table_columns(prev_texts[i]) == table_columns(curr_texts[j]) || rows_match(prev_texts[i], curr_texts[j])
end

# Joins, from the last page to the first, the first table of each page to the last table of the page before when they
# are one table (`merge_tables_across_pages`): its rows moved into that table, its own text left empty. Gives, for each
# region, the page and the place of the table it went into, or `nothing`.
function join_tables!(texts::Vector{Vector{String}}, pages)
	into = [Union{Nothing, Tuple{Int, Int}}[nothing for _ in page.regions] for page in pages]
	for p in length(pages):-1:2
		curr, prev = pages[p].regions, pages[p - 1].regions
		j = findfirst(b -> b.region.label == "table", curr)
		i = findlast(b -> b.region.label == "table", prev)
		(i === nothing || j === nothing) && continue
		tables_join(prev, i, texts[p - 1], curr, j, texts[p]) || continue
		texts[p - 1][i] = joined_table(texts[p - 1][i], texts[p][j])
		texts[p][j] = ""
		into[p][j] = (p - 1, i)
	end
	# a table joined into one that was itself joined goes into the table that one went into
	for p in eachindex(into), k in eachindex(into[p])
		target = into[p][k]
		target === nothing && continue
		further = into[target[1]][target[2]]
		further === nothing || (into[p][k] = further)
	end
	into
end

# ---------------------------------------------------------------------------------------------------------------------
# numpy's legacy RandomState (MT19937), as sklearn's `check_random_state(42)` makes it

mutable struct NumpyRandomState
	state::Vector{UInt32}
	position::Int
end

function NumpyRandomState(seed::Integer)
	state = Vector{UInt32}(undef, 624)
	state[1] = UInt32(seed & 0xffffffff)
	for i in 2:624
		state[i] = UInt32(1812433253) * (state[i - 1] ⊻ (state[i - 1] >> 30)) + UInt32(i - 1)
	end
	NumpyRandomState(state, 625)
end

function next_uint32!(r::NumpyRandomState)
	mt = r.state
	if r.position > 624
		twist(a, b) = ((a & 0x80000000) | (b & 0x7fffffff))
		for k in 1:624
			y = twist(mt[k], mt[k % 624 + 1])
			mt[k] = mt[(k + 396) % 624 + 1] ⊻ (y >> 1) ⊻ (isodd(y) ? 0x9908b0df : 0x00000000)
		end
		r.position = 1
	end
	y = mt[r.position]
	r.position += 1
	y ⊻= y >> 11
	y ⊻= (y << 7) & 0x9d2c5680
	y ⊻= (y << 15) & 0xefc60000
	y ⊻ (y >> 18)
end

# `random_sample`: a double in [0, 1) from two draws
function next_double!(r::NumpyRandomState)
	a, b = next_uint32!(r) >> 5, next_uint32!(r) >> 6
	(Float64(a) * 67108864.0 + Float64(b)) / 9007199254740992.0
end

# ---------------------------------------------------------------------------------------------------------------------
# sklearn's KMeans (1.10) on numbers, with k-means++ started from `random_state = 42` once (`n_init = "auto"`) and
# Lloyd's iterations: the centres of the clusters

const KMEANS_CHUNK = 256

function kmeans_centres(values::AbstractVector{<:Real}, k::Integer; seed::Integer = 42, max_iter::Integer = 300, tol::Real = 1e-4)
	n = length(values)
	mean = sum(Float64, values) / n
	x = Float64.(values) .- mean
	tolerance = sum(abs2, x .- sum(x) / n) / n * tol
	random = NumpyRandomState(seed)
	# k-means++ (`_kmeans_plusplus`): the first centre drawn with equal chances (`choice(n, p)`)
	cdf = cumsum(fill(1 / n, n))
	cdf ./= cdf[end]
	u = next_double!(random)
	first_centre = searchsortedlast(cdf, u) + 1
	centres = [first_centre]
	closest = [abs2(xi - x[first_centre]) for xi in x]
	chunks = cld(n, KMEANS_CHUNK)
	# each chunk summed in order, as sklearn sums it
	chunk_potentials(d) = [foldl(+, view(d, (c - 1) * KMEANS_CHUNK + 1:min(c * KMEANS_CHUNK, n)); init = 0.0) for c in 1:chunks]
	potentials = chunk_potentials(closest)
	trials = 2 + floor(Int, log(k))
	for _ in 2:k
		# candidates drawn with chances in proportion to their squared distance to the nearest centre
		# (`_kmeans_plusplus_sample_candidates`): a chunk, then a sample in it
		running = cumsum(potentials)
		draws = [next_double!(random) * running[end] for _ in 1:trials]
		candidates = map(draws) do draw
			c = searchsortedfirst(running, draw)
			c = min(c, chunks)
			c > 1 && (draw -= running[c - 1])
			start, stop = (c - 1) * KMEANS_CHUNK + 1, min(c * KMEANS_CHUNK, n)
			chosen, total = start, 0.0
			for s in start:stop
				closest[s] > 0 || continue
				chosen = s
				total += closest[s]
				total >= draw && break
			end
			chosen
		end
		distances = [min.(closest, abs2.(x .- x[c])) for c in candidates]
		chunk_sums = [chunk_potentials(d) for d in distances]
		best = argmin([foldl(+, s; init = 0.0) for s in chunk_sums])
		push!(centres, candidates[best])
		closest, potentials = distances[best], chunk_sums[best]
	end
	centre = x[centres]
	# Lloyd's iterations (`_kmeans_single_lloyd`)
	labels = fill(0, n)
	for _ in 1:max_iter
		old_labels = copy(labels)
		for i in 1:n
			best, label = Inf, 0
			for j in 1:k
				d = centre[j] * centre[j] + -2.0 * x[i] * centre[j]
				d < best && ((best, label) = (d, j))
			end
			labels[i] = label
		end
		sums, weights = zeros(k), zeros(k)
		for i in 1:n
			sums[labels[i]] += x[i]
			weights[labels[i]] += 1
		end
		# an empty cluster moved to the sample farthest from its centre (`_relocate_empty_clusters_dense`)
		empty = findall(==(0), weights)
		if !isempty(empty)
			far = [abs2(x[i] - centre[labels[i]]) for i in 1:n]
			if maximum(far) > 0
				for (e, i) in zip(empty, sortperm(far; rev = true))
					sums[labels[i]] -= x[i]
					weights[labels[i]] -= 1
					sums[e], weights[e] = x[i], 1
				end
			end
		end
		updated = [weights[j] > 0 ? sums[j] * (1.0 / weights[j]) : sums[j] for j in 1:k]
		shift = sum(abs2, updated .- centre)
		centre = updated
		labels == old_labels && break
		shift <= tolerance && break
	end
	centre .+ mean
end

# ---------------------------------------------------------------------------------------------------------------------
# Levels of the titles of paragraphs (title_level.py)

const TITLE_SYMBOLS = (
	roman = r"^\s*([IVX]+)(?:[\.．\)\s]|$)"i,
	letter = r"^\s*([A-Z])(?:[\.．\)\s])"i,
	numbers = r"^\s*(\d+(?:\.\d+)*)(?![）)])(?:[\.]?\s*|(?=[A-Z]))",
	bracketed = r"^\s*(?:[\(（])?(\d+(?:\.\d+)*)[\)）]",
	chinese = r"^\s*(?:第|[（\(])?([一二三四五六七八九十]{1,2})(?:[章节篇卷部条题讲课回）\)]|(?![a-zA-Z\u4e00-\u9fa5]))"i)

# The kind of numbering of a title and the level it gives (`get_symbol_and_level`), or `(nothing, -1)`
function title_symbol(content::AbstractString)
	text = strip(content)
	occursin(TITLE_SYMBOLS.bracketed, text) && return (:bracketed, 4)
	occursin(TITLE_SYMBOLS.roman, text) && return (:roman, 1)
	occursin(TITLE_SYMBOLS.chinese, text) && return (:chinese, 1)
	occursin(TITLE_SYMBOLS.letter, text) && return (:letter, 2)
	m = match(TITLE_SYMBOLS.numbers, text)
	m === nothing || return (:numbers, count(==('.'), m[1]) + 1)
	(nothing, -1)
end

# Titles that are always of the first level (`SPECIAL_KEYWORDS`), in capitals and without spaces
const TITLE_KEYWORDS = Set(["ABSTRACT", "SUMMARY", "RESUME", "绪论", "引言", "CONTENTS", "REFERENCES", "REFERENCE", "参考文献",
	"APPENDIX", "APPENDICES", "附录", "ACKNOWLEDGMENTS", "INTRODUCTION", "BACKGROUNDANDRELATEDWORK", "BACKGROUND",
	"RELATEDWORK", "THEORETICALMODELS", "DATA", "METHOD", "METHODS", "METHODOLOGY", "TOPICANALYSIS", "RESULT", "RESULTS",
	"DISCUSSION", "CONCLUSIONS", "CONCLUSION", "LIMITATIONS", "研究背景", "相关工作", "研究方法", "实验结果", "讨论", "结论",
	"致谢", "目录"])

title_keyword(content::AbstractString) = replace(rstrip(c -> c in ('：', ':', ' '), strip(uppercase(content))), " " => "")

# The height of a title's lines: its box's height, or its width when it is taller than wide, over its lines
# (`get_title_height`)
function title_height(box, content::AbstractString)
	x0, y0, x1, y1 = box
	h, w = y1 - y0, x1 - x0
	lines = count(==('\n'), strip(content)) + 1
	trunc(Int, (w / h >= 1 ? h : w) / lines)
end

# The level of each height of `heights`, the heights in up to four clusters, the tallest the first
# (`cluster_global_heights`)
function height_levels(heights::AbstractVector{<:Integer})
	distinct = sort(unique(heights))
	centres = kmeans_centres(heights, min(4, length(distinct)))
	rank = invperm(sortperm(-centres))
	Dict(h => rank[argmin(abs.(h .- centres))] for h in distinct)
end

# The level of each title of `titles` (each a `(box, content)`), from the first (`compute_levels_for_entries`)
function title_levels(titles)
	isempty(titles) && return Int[]
	heights = [title_height(box, content) for (box, content) in titles]
	cluster = height_levels(heights)
	symbols = [title_symbol(content) for (_, content) in titles]
	# the kinds of numbering in the order they first come (`compute_global_symbol_seq`)
	order = Dict{Symbol, Int}()
	for (symbol, level) in symbols
		level > 0 && !haskey(order, symbol) && (order[symbol] = length(order) + 1)
	end
	first_numbers = 0
	map(enumerate(titles)) do (k, (_, content))
		symbol, level = symbols[k]
		if level > 0
			relative = order[symbol]
			if symbol == :numbers
				first_numbers == 0 ? (first_numbers = level) : (relative += level - first_numbers)
			end
			votes = [level, relative, cluster[heights[k]]]
			# the level two of the three agree on, or the order of its kind of numbering
			agreed = [v for v in votes if count(==(v), votes) > 1]
			isempty(agreed) ? relative : first(agreed)
		elseif title_keyword(content) in TITLE_KEYWORDS
			1
		else
			cluster[heights[k]]
		end
	end
end

# ---------------------------------------------------------------------------------------------------------------------

"""
	restructure_pages(pages; merge_tables = true, relevel_titles = true) -> Vector

The pages of a document as [`read_pages_regions`](@ref) read them put together as PaddleX 3.8's PaddleOCR-VL pipeline
puts them together (`restructure_pages`):

- `merge_tables`: a table that runs on to the next page joined into one. The first table of a page goes into the
  last table of the page before when the two are as wide, within a tenth; nothing but footers, footnotes, page
  numbers and seals follows that table on its page and nothing but headers, page numbers and seals comes before the
  first; and the two have as many columns, or the last row of the one and the first of the other do. Its rows,
  but for those at its head that repeat the head of the table before, are moved into that table, and its text left
  empty;
- `relevel_titles`: each title of a paragraph given a level, 1 the highest, from its numbering (as 1.2, II, A or
  (3)), its words (as Introduction or References, always 1) and the height of its lines, the heights of all the
  titles of the document in up to four clusters, as sklearn's KMeans finds them, the tallest the first.

For each page, its `regions`, each with its `region`, `group` and `text` as before, its `level` (a title's level,
or `nothing`) and `joined` (for a table moved into another, the page and the place of that table, or `nothing`);
its `markdown`, written again by [`paddleocrvl_markdown`](@ref), a title with a level with one `#` more than its
level; and its `width`.
"""
function restructure_pages(pages::AbstractVector; merge_tables::Bool = true, relevel_titles::Bool = true)
	all(page -> hasproperty(page, :width), pages) ||
		throw(ArgumentError("each page needs its width, as read_pages_regions and read_page_regions give it"))
	texts = [String[String(r.text) for r in page.regions] for page in pages]
	joined = merge_tables ? join_tables!(texts, pages) :
		[Union{Nothing, Tuple{Int, Int}}[nothing for _ in page.regions] for page in pages]
	levels = [Union{Nothing, Int}[nothing for _ in page.regions] for page in pages]
	if relevel_titles
		places = [(p, k) for (p, page) in enumerate(pages) for (k, r) in enumerate(page.regions) if r.region.label == "paragraph_title"]
		for ((p, k), level) in zip(places, title_levels([(pages[p].regions[k].region.box, texts[p][k]) for (p, k) in places]))
			levels[p][k] = level
		end
	end
	map(enumerate(pages)) do (p, page)
		regions = [(region = r.region, group = r.group, text = texts[p][k], level = levels[p][k], joined = joined[p][k])
			for (k, r) in enumerate(page.regions)]
		(regions = regions, markdown = paddleocrvl_markdown(regions, page.width), width = page.width)
	end
end
