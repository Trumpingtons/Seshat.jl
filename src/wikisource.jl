# Wikisource as a source of authoritative transcriptions: the pages of a book on a Wikisource, each a scan and its text
# proofread by Wikisource's editors (the ProofreadPage extension), fetched at a pinned revision, their wikitext made the
# text the page prints, and that text cut into the lines a segmenter finds on the scan by align_text, for fine_tune.

const WIKISOURCE_AGENT = "Seshat.jl (https://github.com/Trumpingtons/Seshat.jl)"

"""
	ProofreadPage

A page of a book on a Wikisource, as its ProofreadPage extension keeps it: a page of a scanned file and the text of the
page in wikitext, proofread by the wiki's editors.

- `host`: the wiki, as `"en.wikisource.org"`.
- `title`: the page's title, as `"Page:Frankenstein, or the Modern Prometheus (Revised Edition, 1831).djvu/30"`.
- `revision`: the revision of its text.
- `level`: how far its text is proofread, at that revision: 0 without text, 1 not proofread, 2 problematic,
  3 proofread, 4 validated (proofread twice).
- `wikitext`: its text at that revision, with its header and footer.
- `file`: the scanned file, as `"Frankenstein,_or_the_Modern_Prometheus_(Revised_Edition,_1831).djvu"`, and `number`, the
  page of it, 1 for a file of one image.
- `sha1`: the SHA-1 of the file, which changes when a new version of the scan is uploaded.
- `scan`: the address of the page's image, `width` pixels wide: of the widths Wikimedia serves (960, 1,280, 1,920 and
  3,840 pixels, among smaller ones), the widest not wider than the file, 960 at least.
"""
struct ProofreadPage
	host::String
	title::String
	revision::Int
	level::Int
	wikitext::String
	file::String
	number::Int
	sha1::String
	scan::String
	width::Int
end

"""Percent-encoding of a value of a query string."""
url_escape(s) = join(c in 'A':'Z' || c in 'a':'z' || c in '0':'9' || c in "-_.~" ? string(c) :
	join("%" * uppercase(string(b; base = 16, pad = 2)) for b in codeunits(string(c))) for c in string(s))

"""
The answer of the API of the wiki `host` to a query, its continuations followed: its pages, merged by id, and the items
of each of its lists.
"""
function wiki_query(host::AbstractString, query::Vector{Pair{String, String}})
	pages = Dict{Int, Dict{String, Any}}()
	order = Int[]
	lists = Dict{String, Vector{Any}}()
	continuation = Pair{String, String}[]
	while true
		parameters = vcat(["action" => "query", "format" => "json", "formatversion" => "2"], query, continuation)
		url = "https://$host/w/api.php?" * join(["$k=$(url_escape(v))" for (k, v) in parameters], "&")
		answer = JSON.parse(String(take!(Downloads.download(url, IOBuffer(); headers = ["User-Agent" => WIKISOURCE_AGENT]))))
		haskey(answer, "error") && error("The API of $host: ", answer["error"]["info"])
		for (name, value) in get(answer, "query", Dict())
			name == "pages" || !(value isa AbstractVector) || append!(get!(lists, name, Any[]), value)
		end
		for page in get(get(answer, "query", Dict()), "pages", [])
			id = get(page, "pageid", -length(order) - 1)
			if haskey(pages, id)
				merge_page!(pages[id], page)
			else
				pages[id] = page
				push!(order, id)
			end
		end
		haskey(answer, "continue") || break
		# the continuation of imageinfo alone, to the file's older versions, which are not wanted
		all(k -> k in ("continue", "iistart"), keys(answer["continue"])) && break
		continuation = [String(k) => string(v) for (k, v) in answer["continue"]]
	end
	[pages[id] for id in order], lists
end

"""A page of a continued answer merged into the same page of an earlier one: its lists appended, its other values added."""
function merge_page!(page, more)
	for (k, v) in more
		if v isa AbstractVector && get(page, k, nothing) isa AbstractVector
			append!(page[k], v)
		else
			page[k] = v
		end
	end
	page
end

"""The level of proofreading the wikitext of a page records in its header, 0 when it records none."""
function proofread_level(wikitext::AbstractString)
	m = match(r"<pagequality\s+level\s*=\s*\"?(\d)", wikitext)
	m === nothing ? 0 : parse(Int, m[1])
end

"""The page of its file a page's image shows, from the address of the image: 1 for a file of one image."""
function scan_number(url::AbstractString)
	m = match(r"/page(\d+)-\d+px-", url)
	m === nothing ? 1 : parse(Int, m[1])
end

"""The widths of the images Wikimedia serves of a file, in pixels (https://w.wiki/GHai): it refuses others."""
const SCAN_WIDTHS = (20, 40, 60, 120, 250, 330, 500, 960, 1280, 1920, 3840)

"""The widest of `SCAN_WIDTHS` not wider than `width`, 960 at least."""
scan_width(width::Integer) = max(960, maximum(w for w in SCAN_WIDTHS if w <= max(width, 20)))

"""The address of a page's image `width` pixels wide, from the address of its thumbnail."""
function scan_address(thumbnail::AbstractString, width::Integer)
	url = split(thumbnail, '?')[1]
	url = startswith(url, "//") ? "https:" * url : url
	replace(url, r"/(?:page\d+-)?\d+px-" => m -> replace(m, r"\d+px-$" => "$(width)px-"); count = 1)
end

"""The SHA-1 and width of each of the files `files` of the wiki `host` (or of Wikimedia Commons, which it reads)."""
function scan_files(host::AbstractString, files)
	found = Dict{String, Tuple{String, Int}}()
	for group in Iterators.partition(unique(files), 50)
		pages, _ = wiki_query(host, ["prop" => "imageinfo", "iiprop" => "sha1|size",
			"titles" => join(["File:" * f for f in group], '|')])
		for page in pages
			info = get(page, "imageinfo", [])
			isempty(info) && continue
			found[replace(split(page["title"], ':'; limit = 2)[2], ' ' => '_')] = (info[1]["sha1"], info[1]["width"])
		end
	end
	found
end

"""The proofread pages of the API's answer `pages`, each with its revision, scan and file."""
function proofread_pages_of(host::AbstractString, pages)
	pages = [p for p in pages if haskey(p, "revisions") && haskey(p, "imagesforpage")]
	files = scan_files(host, [p["imagesforpage"]["filename"] for p in pages])
	map(pages) do p
		revision = p["revisions"][1]
		wikitext = revision["slots"]["main"]["content"]
		image = p["imagesforpage"]
		file = image["filename"]
		sha1, width = get(files, file, ("", image["size"]))
		width = scan_width(width)
		ProofreadPage(host, p["title"], revision["revid"], proofread_level(wikitext), wikitext, file,
			scan_number(image["thumbnail"]), sha1, scan_address(image["thumbnail"], width), width)
	end
end

const PAGE_PROPERTIES = ["prop" => "imageforpage|revisions", "rvprop" => "ids|content", "rvslots" => "main",
	"prppifpprop" => "filename|size"]

"""
	proofread_page(host, title; revision = nothing) -> ProofreadPage

The page `title` of the Wikisource `host` (`"en.wikisource.org"`, `"de.wikisource.org"`, `"bn.wikisource.org"`, ...) at
its latest revision, or at `revision`, the number of one of its revisions, as the `ProofreadPage` that
[`proofread_pages`](@ref) records gives it: the same text then, whatever the page's editors change later.

```julia
page = proofread_page("en.wikisource.org", "Page:Frankenstein, or the Modern Prometheus (Revised Edition, 1831).djvu/30")
proofread_text(page)
```
"""
function proofread_page(host::AbstractString, title::AbstractString; revision::Union{Nothing, Integer} = nothing)
	query = revision === nothing ? ["titles" => String(title)] : ["revids" => string(revision)]
	pages, _ = wiki_query(host, vcat(PAGE_PROPERTIES, query))
	found = proofread_pages_of(host, pages)
	isempty(found) && error("$host has no page $title", revision === nothing ? "" : " at revision $revision", " with a scan.")
	page = only(found)
	page.title == replace(title, '_' => ' ') || revision === nothing ||
		error("Revision $revision of $host is of the page $(page.title), not $title.")
	page
end

"""
	proofread_pages(host, index; levels = 3:4) -> Vector{ProofreadPage}

The pages of the book `index` of the Wikisource `host` (its index page, as `"Index:Frankenstein, or the Modern
Prometheus (Revised Edition, 1831).djvu"`), in the book's order, at their latest revisions, those whose proofreading
is one of `levels`: 3, proofread, and 4, validated, by default; 0 is a page without text, 1 one not proofread, 2 one
whose editors found a problem.
"""
function proofread_pages(host::AbstractString, index::AbstractString; levels = 3:4)
	_, lists = wiki_query(host, ["list" => "proofreadpagesinindex", "prppiititle" => String(index), "prppiiprop" => "ids|title"])
	listed = get(lists, "proofreadpagesinindex", [])
	ids = Int[p["pageid"] for p in listed]
	isempty(ids) && error("$host has no pages in $index.")
	pages = ProofreadPage[]
	for group in Iterators.partition(ids, 50)
		found, _ = wiki_query(host, vcat(PAGE_PROPERTIES, ["pageids" => join(group, '|')]))
		append!(pages, proofread_pages_of(host, found))
	end
	filter!(p -> p.level in levels, pages)
	# in the book's order, which the answer for the pages does not keep
	position = Dict(p["title"] => k for (k, p) in enumerate(listed))
	sort!(pages; by = p -> get(position, p.title, typemax(Int)))
end

# --- The text a page prints -------------------------------------------------------------------------------------------

"""Templates that print no text on the page, a space at most: spaces, rules, page breaks."""
const SILENT_TEMPLATES = Set(["gap", "nop", "dhr", "rule", "hr", "custom rule", "clear", "pb", "page break", "nopt"])

"""Templates whose first argument is no text: a language, a size, a colour."""
const SETTING_TEMPLATES = Set(["lang", "fs", "font-size", "font size", "fsize", "color", "colour", "font"])

"""
The first part of a word broken across two pages, which the page prints with a hyphen (`{{hws|ex|example}}`), and its
second part, on the next page (`{{hwe|ample|example}}`), in English, French and other Wikisources.
"""
const WORD_START_TEMPLATES = Set(["hws", "hyphenated word start", "tiret", "césure début"])
const WORD_END_TEMPLATES = Set(["hwe", "hyphenated word end", "tiret2", "césure fin"])

"""Namespaces of images and categories, whose links print nothing on the page."""
const SILENT_LINKS = r"\[\[\s*(?:File|Image|Media|Category|Fichier|Catégorie|Datei|Bild|Kategorie|Archivo|Imagen|Categoría|Ficheiro|Imagem|Categoria|Immagine|Plik|Kategoria|Bestand|Categorie|Файл|Изображение|Категория|Fil|Kategori)\s*:[^\[\]]*\]\]"i

"""A template's text: its unnamed arguments, but sizes (`2em`, `90%`), in order and joined with spaces."""
function template_text(inner::AbstractString)
	parts = split(inner, '|')
	name = lowercase(strip(replace(parts[1], '_' => ' ')))
	arguments = [strip(a) for a in parts[2:end] if !occursin('=', a)]
	name in SILENT_TEMPLATES && return " "
	if name in WORD_START_TEMPLATES
		return isempty(arguments) ? "" : arguments[1] * "-"
	elseif name in WORD_END_TEMPLATES
		return isempty(arguments) ? "" : arguments[1]
	end
	name in SETTING_TEMPLATES && !isempty(arguments) && (arguments = arguments[2:end])
	join(filter(a -> !occursin(r"^\d+(?:\.\d+)?\s*(?:%|em|ex|px|pt|rem)$", a), arguments), " ")
end

"""The characters of HTML entities: named ones of a wikitext's usual few, and numbered ones."""
function html_characters(text::AbstractString)
	named = Dict("nbsp" => " ", "amp" => "&", "lt" => "<", "gt" => ">", "quot" => "\"", "apos" => "'", "mdash" => "—",
		"ndash" => "–", "hellip" => "…", "thinsp" => " ", "ensp" => " ", "emsp" => " ", "shy" => "", "zwj" => "\u200d",
		"zwnj" => "\u200c", "lsquo" => "‘", "rsquo" => "’", "ldquo" => "“", "rdquo" => "”", "laquo" => "«", "raquo" => "»")
	replace(text, r"&(#x[0-9a-fA-F]+|#[0-9]+|[a-zA-Z]+);" => function (m)
		code = m[2:end - 1]
		startswith(code, "#x") ? string(Char(parse(Int, code[3:end]; base = 16))) :
			startswith(code, '#') ? string(Char(parse(Int, code[2:end]))) : get(named, code, m)
	end)
end

"""
	proofread_text(wikitext; footnotes = true) -> String
	proofread_text(page::ProofreadPage; footnotes = true)

The text a page of a Wikisource prints, from its wikitext: its header and footer (`<noinclude>`), which hold the
running head and the page number, left out; each template replaced by its text (its unnamed arguments), but those that
print nothing (`{{gap}}`, `{{dhr}}`) and the first argument of those that set a language or a size; the first part of
a word broken across two pages (`{{hws|ex|example}}`) with its hyphen; links by the text they show, links to images
and categories left out; tables by their cells; tags, bold and italic marks and headings' signs removed; HTML
entities by their characters; runs of white space made one space.

A footnote (`<ref>...</ref>`), which the wikitext keeps where it is called, is moved to the end of the text, where
the page prints it, with `footnotes = true`, and left out otherwise. Its mark in the text, which the wiki numbers, is
not in the text: the line that prints it differs from it by that mark, which [`align_wikisource`](@ref) allows.

Wikisource writes a word broken at the end of a line whole: [`align_text`](@ref)'s `hyphens_rejoined = true` gives the
line its hyphen back.
"""
function proofread_text(wikitext::AbstractString; footnotes::Bool = true)
	text = replace(wikitext, r"<noinclude>.*?</noinclude>"s => " ", r"<!--.*?-->"s => " ", "\ufeff" => "")
	notes = String[]
	text = replace(text, r"<ref(?:\s[^>/]*)?/>"i => "", r"<ref(?:\s[^>]*)?>(.*?)</ref>"si => m -> begin
		push!(notes, match(r"<ref(?:\s[^>]*)?>(.*?)</ref>"si, m)[1])
		""
	end)
	footnotes && !isempty(notes) && (text *= "\n" * join(notes, "\n"))
	text = replace(text, r"<references\s*/>"i => " ")
	# templates and links, the innermost first
	while true
		before = text
		text = replace(text, r"\{\{([^{}]*)\}\}" => m -> template_text(m[3:end - 2]))
		text = replace(text, SILENT_LINKS => "")
		text = replace(text, r"\[\[(?:[^|\[\]]*\|)?([^\[\]]*)\]\]" => s"\1")
		text == before && break
	end
	# external links by their text, tables by their cells
	text = replace(text, r"\[(?:https?:)?//[^\s\]]+\s*([^\]]*)\]" => s"\1")
	text = replace(text, r"^\{\|.*$"m => " ", r"^\|\}.*$"m => " ", r"^\|[-+].*$"m => " ",
		r"^[|!]\s*(?:[\w-]+\s*=\s*\"[^\"\n]*\"\s*)+\|(?!\|)"m => " ", r"^[|!]"m => " ")
	text = replace(text, r"\|\||!!" => " ")
	text = replace(text, r"<[^>]*>" => " ", r"'{2,}" => "", r"^=+|=+$"m => "", r"__[A-Z]+__" => "")
	text = html_characters(text)
	String(strip(replace(text, r"\s+" => " ")))
end

proofread_text(page::ProofreadPage; kwargs...) = proofread_text(page.wikitext; kwargs...)

# --- Pages for fine_tune ----------------------------------------------------------------------------------------------

"""The name of a page's files: its scanned file's name, letters and digits alone, and its page of it, as `Frankenstein_or_the_Modern_Prometheus_Revised_Edition_1831-p0030`."""
function scan_name(page::ProofreadPage)
	stem = replace(splitext(page.file)[1], r"[^\p{L}\p{N}]+" => "_")
	strip(stem, '_') * "-p" * lpad(page.number, 4, '0')
end

"""
	download_scan(page::ProofreadPage, path; width = page.width) -> path

The image of `page`'s scan, `width` pixels wide, written to `path`: one of the widths Wikimedia serves (960, 1,280,
1,920 or 3,840 pixels, among smaller ones), by default the widest not wider than the scanned file.
"""
function download_scan(page::ProofreadPage, path::AbstractString; width::Integer = page.width)
	partial = path * ".part"
	width in SCAN_WIDTHS || throw(ArgumentError("Wikimedia serves images $(join(SCAN_WIDTHS, ", ")) pixels wide, not $width."))
	Downloads.download(scan_address(page.scan, width), partial; headers = ["User-Agent" => WIKISOURCE_AGENT])
	mv(partial, path; force = true)
end

"""
	align_wikisource(segmenter, model, pages, folder; footnotes = true, hyphens_rejoined = true, max_cer = 0.15,
	                 text_direction = "horizontal-lr", kwargs...) -> Vector{String}

Pages of a Wikisource ready for [`fine_tune`](@ref): for each of `pages` ([`proofread_pages`](@ref), [`proofread_page`](@ref)),
its scan downloaded into `folder`, its lines found by `segmenter` and written in an ALTO file beside it, and its text
([`proofread_text`](@ref)) cut into those lines by [`align_text`](@ref) with `model`'s readings, each line kept getting
its part of the text as its authoritative transcription. A line the text does not have (a running head, a page number,
a signature), or whose part of it differs from the model's reading by more than `max_cer` of its characters, gets
none, which `fine_tune` skips. `hyphens_rejoined` gives a line ending in a broken word the hyphen the model reads there,
which Wikisource leaves out, and the other keywords are [`align_text`](@ref)'s.

A scan already in `folder` is not downloaded again. `folder` gets `wikisource.toml`, which records for each page its
wiki, title, revision, level of proofreading, scanned file with its SHA-1, image, ALTO file, the numbers of lines
found and kept, and of those left out, how many for each reason ([`AlignedLine`](@ref)'s `status`): [`proofread_page`](@ref) with its title and revision gives the same text again. Gives the ALTO files of
the pages with at least one line kept.

```julia
pages = proofread_pages("en.wikisource.org", "Index:Frankenstein, or the Modern Prometheus (Revised Edition, 1831).djvu")
files = align_wikisource(load_segmenter(:default_segmentation), load_model(model_path(:catmus_print_large)), pages[1:20], "frankenstein")
model, report = fine_tune(load_model(model_path(:catmus_print_large)), files)
```
"""
function align_wikisource(segmenter, model::AbstractRecogniser, pages::AbstractVector{ProofreadPage}, folder::AbstractString;
		footnotes::Bool = true, hyphens_rejoined::Bool = true, max_cer::Real = 0.15, text_direction::AbstractString = "horizontal-lr",
		kwargs...)
	mkpath(folder)
	records = Dict{String, Any}[]
	files = String[]
	for page in pages
		name = scan_name(page)
		extension = lowercase(splitext(split(page.scan, '?')[1])[2])
		image = joinpath(folder, name * (extension in (".png", ".jpg", ".jpeg", ".tif", ".tiff") ? extension : ".jpg"))
		isfile(image) || download_scan(page, image)
		alto = only(write_lines([image], segment_pages(segmenter, [image]; text_direction)))
		lines = align_text(model, read_page(alto), proofread_text(page; footnotes); hyphens_rejoined, max_cer, kwargs...)
		write_texts(alto, alto, lines)
		kept = count(l -> l.status == :kept, lines)
		println(page.title, ": ", kept, " of ", length(lines), length(lines) == 1 ? " line" : " lines", " kept")
		kept > 0 && push!(files, alto)
		left_out = Dict{String, Any}(string(s) => count(l -> l.status == s, lines) for s in unique(l.status for l in lines) if s != :kept)
		push!(records, Dict{String, Any}("host" => page.host, "title" => page.title, "revision" => page.revision,
			"level" => page.level, "file" => page.file, "page" => page.number, "sha1" => page.sha1, "image" => basename(image),
			"alto" => basename(alto), "lines" => length(lines), "kept" => kept, "left_out" => left_out))
	end
	open(joinpath(folder, "wikisource.toml"), "w") do io
		println(io, "# Pages of Wikisource aligned by Seshat's align_wikisource: proofread_page(host, title; revision) reads each again.")
		TOML.print(io, Dict("pages" => records); sorted = true)
	end
	files
end
