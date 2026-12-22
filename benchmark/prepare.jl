# Builds the data folder of Seshat's benchmark once: each set of pages downloaded from its pinned source and written as
# set.json, its images beside it, and every model of the cases downloaded, so that run.jl
# measures with no download. Run from Seshat's folder:
#
#     julia --project=benchmark benchmark/prepare.jl          # every case
#     julia --project=benchmark benchmark/prepare.jl sweep    # the pages and models of the cases named, or of a kind
#
# The folder is SESHAT_BENCHMARK_DATA (by default data/seshat-benchmark in the Pollis Cabinet); copied whole, it runs
# on another computer, on Google Colab or in a GitHub workflow.

include("sources.jl")
using Poppler_jll

function fetch(url::AbstractString, path::AbstractString)
	isfile(path) && return path
	mkpath(dirname(path))
	Downloads.download(url, path; headers = ["User-Agent" => USER_AGENT])
end

"""A file of Seshat's release benchmark-1, downloaded into the data folder's sources once and checked by its SHA-256."""
function release_file(name::AbstractString, checksum::AbstractString)
	path = fetch(RELEASE * name, joinpath(data_folder(), "sources", name))
	bytes2hex(open(sha256, path)) == checksum || error("$path is not the file of release benchmark-1 (SHA-256): delete it and prepare again.")
	path
end

function write_set(name::AbstractString, source::AbstractString, pages)
	open(joinpath(data_folder(), name, "set.json"), "w") do io
		JSON.print(io, Dict("source" => source, "pages" => pages), 1)
	end
	println(rpad(name, 10), length(pages), " page(s)", any(p -> haskey(p, "lines"), pages) ?
		", $(sum(p -> length(get(p, "lines", [])), pages)) lines" : "")
end

wiki_api(host, query) = JSON.parse(String(take!(Downloads.download("https://$host/w/api.php?" * join(["$k=$(HTTP_escape(v))" for (k, v) in query], "&"),
	IOBuffer(); headers = ["User-Agent" => USER_AGENT]))))

HTTP_escape(s) = join(c in ('A':'Z') || c in ('a':'z') || c in ('0':'9') || c in "-_.~" ? string(c) :
	join("%" * uppercase(string(b; base = 16, pad = 2)) for b in codeunits(string(c))) for c in string(s))

"""A page of Wikisource: its scan 1,920 pixels wide, checked against its SHA-1, and its text at its revision."""
function prepare_wikisource(name::AbstractString)
	w = WIKISOURCE[name]
	folder = joinpath(data_folder(), name)
	info = wiki_api(w.host, ["action" => "query", "prop" => "imageinfo", "iiprop" => "url|sha1", "titles" => "File:" * w.file,
		"iiurlparam" => "page$(w.page)-1920px", "format" => "json"])
	image = only(values(info["query"]["pages"]))["imageinfo"][1]
	image["sha1"] == w.sha1 || error("The scan of $(w.file) has changed: SHA-1 $(image["sha1"]), not $(w.sha1).")
	url = replace(split(image["thumburl"], '?')[1], r"/page\d+-\d+px-" => "/page$(w.page)-1920px-")
	fetch(url, joinpath(folder, "page.jpg"))
	wikitext = String(take!(Downloads.download("https://$(w.host)/w/index.php?oldid=$(w.revision)&action=raw", IOBuffer();
		headers = ["User-Agent" => USER_AGENT])))
	write(joinpath(folder, "page.wiki"), wikitext)
	write_set(name, "$(w.host), $(w.title), revision $(w.revision)", [Dict("image" => "page.jpg", "text" => wikisource_text(wikitext))])
end

"""The Leipzig folios and the two pages of `:seshat_pages`, by Seshat's own example documents."""
function prepare_examples()
	folder = joinpath(data_folder(), "leipzig")
	example_document(:leipzig_ms758, folder)
	write_set("leipzig", "Leipzig, Universitätsbibliothek, Ms 758, folios 228r to 231r, of which 230r and 230v are read (CREMMA Medieval LAT, CC BY 4.0)",
		[Dict("image" => "$(page).jpg", "alto" => joinpath("ground_truth", "$(page).xml")) for page in LEIPZIG_READ])
	layout = joinpath(data_folder(), "layout")
	example_document(:seshat_pages, layout)
	write_set("layout", "A page typeset with LaTeX, with a table (Seshat.jl, MIT)", [Dict("image" => "doclayout_page.jpg")])
end

function prepare_russian()
	folder = joinpath(data_folder(), "russian")
	fetch(RUSSIAN_ALTO, joinpath(folder, "page.xml"))
	fetch(RUSSIAN_IMAGE, joinpath(folder, "page.jpeg"))
	page = read_page(joinpath(folder, "page.xml"))
	write_set("russian", "mary-lev/llm-ocr ground_truth/$RUSSIAN_PAGE.xml, its image from mary-lev/historical-ocr-analysis",
		[Dict("image" => "page.jpeg", "lines" => json_line.(page.lines))])
end

function prepare_arabic()
	folder = joinpath(data_folder(), "arabic")
	pages, k = Dict{String, Any}[], -1
	while length(pages) < ARABIC_LINES
		k += 1
		k < 1000 || error("Fewer than $ARABIC_LINES lines in $ARABIC_FOLDER.")
		stem = "a_" * lpad(k, 6, '0')
		try
			fetch(ARABIC_FOLDER * stem * ".gt.txt", joinpath(folder, stem * ".gt.txt"))
		catch e
			# a number the folder skips
			e isa Downloads.RequestError && e.response.status == 404 && continue
			rethrow()
		end
		fetch(ARABIC_FOLDER * stem * ".png", joinpath(folder, stem * ".png"))
		push!(pages, Dict("image" => stem * ".png", "text" => strip(read(joinpath(folder, stem * ".gt.txt"), String))))
	end
	write_set("arabic", "OpenITI/OCR_GS_Data, Ibn al-Faqih, Kitab al-Buldan, the first $ARABIC_LINES lines, a_000000 to a_$(lpad(k, 6, '0')) (CC BY-NC-SA 4.0)", pages)
end

"""The body lines of page 1370 of the Greek Government Gazette: the page at 300 dpi, each line cut from its box in the PDF."""
function prepare_greek()
	folder = joinpath(data_folder(), "greek")
	pdf = release_file(GAZETTE_FILE, GAZETTE_SHA256)
	mkpath(folder)
	run(`$(pdftoppm()) -f $GAZETTE_PAGE -l $GAZETTE_PAGE -r 300 -gray -png -singlefile $pdf $(joinpath(folder, "page"))`)
	html = joinpath(folder, "page.html")
	run(`$(pdftotext()) -f $GAZETTE_PAGE -l $GAZETTE_PAGE -bbox-layout $pdf $html`)
	scale = 300 / 72
	lines = TextLine[]
	for m in eachmatch(r"<line xMin=\"([\d.]+)\" yMin=\"([\d.]+)\" xMax=\"([\d.]+)\" yMax=\"([\d.]+)\">(.*?)</line>"s, read(html, String))
		x0, y0, x1, y1 = parse.(Float64, m.captures[1:4])
		# the body of the page: not its running head above 80 points nor its foot below 800
		(y0 < 80 || y1 > 800) && continue
		words = [Seshat.EzXML.nodecontent(Seshat.EzXML.parsexml(w.match).root) for w in eachmatch(r"<word[^>]*>.*?</word>"s, m.captures[5])]
		X0, Y0, X1, Y1 = round(Int, x0 * scale) - 4, round(Int, y0 * scale) - 4, round(Int, x1 * scale) + 4, round(Int, y1 * scale) + 4
		push!(lines, TextLine("l$(length(lines) + 1)", [(X0, Y1 - 8), (X1, Y1 - 8)], [(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)], join(words, " ")))
	end
	write_set("greek", "Government Gazette of the Hellenic Republic, A 84, 13 April 2020, page 1370",
		[Dict("image" => "page.png", "lines" => json_line.(lines))])
end

"""A page of the NDL's dataset: its image and its lines, each box a line written from top to bottom (or across when wider)."""
function prepare_japanese()
	folder = joinpath(data_folder(), "japanese")
	xml = release_file(NDL_BOXES...)
	mkpath(folder)
	cp(release_file(NDL_IMAGE...), joinpath(folder, "page.jpg"); force = true)
	root = Seshat.EzXML.readxml(xml).root
	lines = TextLine[]
	for object in Seshat.EzXML.findall("//object", root)
		box = Seshat.EzXML.findfirst("bndbox", object)
		x0, y0, x1, y1 = (round(Int, parse(Float64, Seshat.EzXML.nodecontent(Seshat.EzXML.findfirst(k, box)))) for k in ("xmin", "ymin", "xmax", "ymax"))
		text = Seshat.EzXML.nodecontent(Seshat.EzXML.findfirst("attributes/attribute/value", object))
		baseline = y1 - y0 > x1 - x0 ? [(div(x0 + x1, 2), y0), (div(x0 + x1, 2), y1)] : [(x0, y1), (x1, y1)]
		push!(lines, TextLine("l$(length(lines) + 1)", baseline, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], text))
	end
	write_set("japanese", "National Diet Library, OCR dataset of public-domain books, tosho_1900_bunkei 1079343_R0000058", [Dict("image" => "page.jpg", "lines" => json_line.(lines))])
end

"""Every model of `cases`, downloaded now, so that no case measures a download."""
function prepare_models(cases)
	for c in cases, name in (c.recognition, c.segmentation)
		name === nothing && continue
		println("model ", name, ": ", model_path(name))
	end
end

chosen = isempty(ARGS) ? CASES : [c for c in CASES if c.name in ARGS || c.kind in ARGS]
isempty(chosen) && error("No case matches $(join(ARGS, ", ")): the cases are $(join([c.name for c in CASES], ", ")).")
sets = unique(c.set for c in chosen)
# each step, with the sets it writes
steps = Tuple{Vector{String}, Function}[(["leipzig", "layout"], prepare_examples), (["russian"], prepare_russian),
	(["arabic"], prepare_arabic), (["greek"], prepare_greek), (["japanese"], prepare_japanese)]
for name in ("chinese", "hindi", "bangla")
	push!(steps, ([name], () -> prepare_wikisource(name)))
end
mkpath(data_folder())
for step in [[step for (written, step) in steps if any(in(sets), written)]; () -> prepare_models(chosen)]
	try
		step()
	catch e
		@error "Not prepared" step exception = (e, catch_backtrace())
	end
end
