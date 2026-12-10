# The lines of a document read by vision-language models: a sample of the lines of its authoritative transcription cut out of their
# pages as images, in a folder with the instructions every model receives; read there by a model run on this computer
# behind an OpenAI-compatible API, or by a coding agent, which writes its readings in the same form.

# The names of the languages, scripts and materials a document's description gives as codes: its language as an ISO 639
# code, its script and material as the Transcription panel of Pollis writes them
const DOCUMENT_LANGUAGES = Dict("grc" => "Ancient Greek", "ar" => "Arabic", "ca" => "Catalan", "cs" => "Czech",
	"nl" => "Dutch", "en" => "English", "fr" => "French", "de" => "German", "he" => "Hebrew", "it" => "Italian",
	"la" => "Latin", "dum" => "Middle Dutch", "enm" => "Middle English", "frm" => "Middle French",
	"gmh" => "Middle High German", "oc" => "Occitan", "ang" => "Old English", "fro" => "Old French", "pl" => "Polish",
	"pt" => "Portuguese", "es" => "Spanish", "syc" => "Syriac")
const DOCUMENT_SCRIPTS = Dict("arabic" => "Arabic Naskh", "beneventan" => "Beneventan", "blackletter" => "Blackletter type",
	"carolingian" => "Carolingian minuscule", "cursiva" => "Cursiva", "hebrew" => "Hebrew square", "humanistic" => "Humanistic",
	"hybrida" => "Hybrida", "insular" => "Insular", "italic" => "Italic type", "praegothica" => "Praegothica",
	"roman" => "Roman type", "semitextualis" => "Semitextualis", "textualis" => "Textualis", "uncial" => "Uncial")
const DOCUMENT_MATERIALS = Dict("parchment" => "parchment", "paper" => "paper", "papyrus" => "papyrus", "palmleaf" => "palm leaf")
const TRANSCRIPTION_RULES = Dict(
	:graphematic => "Transcribe it as written: write the letters and signs as they stand, keep each abbreviation with its sign as written, and neither expand nor correct anything.",
	:semidiplomatic => "Transcribe it semi-diplomatically: expand each abbreviation in full, and keep the spelling and the punctuation as written.",
	:normalised => "Transcribe it in normalised form: expand each abbreviation, and write the spelling and the punctuation in their modern form.",
	:unknown => "Transcribe it.")

"""
	line_instructions(description; transcription = :graphematic) -> String

The instructions every vision-language model receives with each line image of a document, written from its
`description` (a dictionary, as [`write_description`](@ref) writes it): its language (an ISO 639 code), script, period
and material, each left out when it is not known; and from the kind of `transcription` the model is to write, as the
benchmark it is measured against does: `:graphematic` (abbreviations as written), `:semidiplomatic` (abbreviations
expanded, spelling kept), `:normalised` (spelling modernised) or `:unknown`. Asks for the text of the line alone, in
plain text.
"""
function line_instructions(description::AbstractDict; transcription = :graphematic)
	transcription = Symbol(transcription)
	haskey(TRANSCRIPTION_RULES, transcription) ||
		throw(ArgumentError("transcription is :graphematic, :semidiplomatic, :normalised or :unknown, not $(repr(transcription))."))
	known(table, key) = get(table, string(get(description, key, "")), nothing)
	period = strip(string(get(description, "period", "")))
	facts = filter(!isnothing, [
		(name = known(DOCUMENT_LANGUAGES, "language")) === nothing ? nothing : "language " * name,
		(name = known(DOCUMENT_SCRIPTS, "script")) === nothing ? nothing : "script " * name,
		isempty(period) ? nothing : "period " * period,
		(name = known(DOCUMENT_MATERIALS, "material")) === nothing ? nothing : "material " * name])
	lines = ["This image is one line of writing, cut out of a page of a document." *
		(isempty(facts) ? "" : " What is known of the document: " * join(facts, "; ") * "."),
		TRANSCRIPTION_RULES[transcription],
		"Answer with the text of the line only, in plain text, without LaTeX or other markup."]
	join(lines, "\n")
end

"""
	write_line_images(folder, pages; instructions, count = 20, seed = 1, margin = 8) -> Vector

Cuts `count` lines out of `pages` (`Page`s read from ALTO or PAGE files with [`read_page`](@ref), whose lines have an
outline) into images, `line-01.png`, `line-02.png`, ..., in `folder`, for vision-language models to read: each the
rectangle around the line's outline, `margin` pixels wider on every side, in the colours of the page. The lines are
the first `count` of an order drawn at random with `seed`, among the lines with an outline and a text, so that a larger
`count` keeps the lines of a smaller one; they are written in the order of the pages.

Writes beside them `lines.json`, the page (the name of its image without extension) and the line (from 1, in the
order of the page) of each image, without its text; `instructions.txt`, the `instructions` every model receives; and
`TASK.md`, the instructions and the list of the images, for a coding agent. Gives the lines written, each a
NamedTuple `(file, page, line)`. With no pages, writes nothing, removes the `lines.json` of an earlier call, says so and
gives no line.
"""
function write_line_images(folder::AbstractString, pages::AbstractVector{Page}; instructions::AbstractString,
		count::Integer = 20, seed::Integer = 1, margin::Integer = 8)
	isempty(strip(instructions)) && throw(ArgumentError("Give the instructions every model receives."))
	if isempty(pages)
		rm(joinpath(folder, "lines.json"); force = true)
		println("Left out: no page of the authoritative transcription gives its lines, which need ALTO or PAGE files.")
		return NamedTuple{(:file, :page, :line), Tuple{String, String, Int}}[]
	end
	candidates = [(p, l) for (p, page) in enumerate(pages) for (l, line) in enumerate(page.lines)
		if line.boundary !== nothing && length(line.boundary) >= 3 && !isempty(strip(line.text)) && isfile(page.image)]
	isempty(candidates) && throw(ArgumentError("The pages have no line with an outline and a text."))
	order = Random.randperm(Random.Xoshiro(seed), length(candidates))
	chosen = sort(candidates[order[1:min(count, length(candidates))]])
	mkpath(folder)
	# Images left by a larger count before
	for name in readdir(folder)
		occursin(r"^line-\d+\.png$", name) && rm(joinpath(folder, name))
	end
	digits = max(2, ndigits(length(chosen)))
	written = NamedTuple{(:file, :page, :line), Tuple{String, String, Int}}[]
	images = Dict{String, Any}()
	for (index, (p, l)) in enumerate(chosen)
		page, line = pages[p], pages[p].lines[l]
		image = get!(() -> FileIO.load(page.image), images, page.image)
		rows, columns = size(image)
		# The outline's points are pixels counted from 0
		xs, ys = first.(line.boundary), last.(line.boundary)
		left, right = clamp(minimum(xs) + 1 - margin, 1, columns), clamp(maximum(xs) + 1 + margin, 1, columns)
		top, bottom = clamp(minimum(ys) + 1 - margin, 1, rows), clamp(maximum(ys) + 1 + margin, 1, rows)
		file = "line-" * lpad(index, digits, '0') * ".png"
		FileIO.save(joinpath(folder, file), image[top:bottom, left:right])
		push!(written, (file = file, page = splitext(basename(page.image))[1], line = l))
	end
	write(joinpath(folder, "lines.json"), JSON.json(Dict("lines" => [Dict("file" => w.file, "page" => w.page, "line" => w.line) for w in written])))
	write(joinpath(folder, "instructions.txt"), strip(instructions) * "\n")
	open(joinpath(folder, "TASK.md"), "w") do io
		println(io, "# Transcribe ", length(written), length(written) == 1 ? " Line" : " Lines", "\n")
		println(io, "## Instructions\n")
		println(io, strip(instructions), "\n")
		println(io, "## The Line Images\n")
		println(io, "Each image is one line of writing. Write the text of each, as the instructions ask, in `readings.json`, in this order:\n")
		foreach(w -> println(io, "- `", w.file, "`"), written)
		println(io, "\n## What to Write\n")
		println(io, "`readings.json`, with an entry for every image, in the order above:\n")
		println(io, "```json\n{\n  \"readings\": [\n    { \"file\": \"", written[1].file, "\", \"text\": \"the text of the line\" }\n  ]\n}\n```")
	end
	return written
end

"""
	vision_read(url, folder; file = "readings.local.json", max_tokens = 512) -> Dict

Reads the line images [`write_line_images`](@ref) wrote in `folder` with the vision-language model served at `url`,
the address of an OpenAI-compatible API (`http://127.0.0.1:8080/v1`), such as the llama-server of
`Pollis.llama_server(model; images = true)`: one request for each image, with the text of `instructions.txt` and the
image, and nothing else, at temperature 0. Each answer's line breaks become spaces, and its ends are trimmed.

Writes the readings to `file` in `folder`, in the form a coding agent writes `readings.json`, again after each line,
so that the lines read are kept when a request fails; gives them as [`line_readings`](@ref) does.
"""
function vision_read(url::AbstractString, folder::AbstractString; file::AbstractString = "readings.local.json", max_tokens::Integer = 512)
	line_image_count(folder)  # an error when there are none
	instructions = strip(read(joinpath(folder, "instructions.txt"), String))
	lines = JSON.parsefile(joinpath(folder, "lines.json"))["lines"]
	readings = Dict{String, String}[]
	# A model answers only when its whole reply is written, which on a laptop can take more than the 20 seconds without
	# a byte after which Downloads gives up: that limit is switched off
	downloader = Downloads.Downloader()
	downloader.easy_hook = (easy, info) -> Downloads.Curl.setopt(easy, Downloads.Curl.CURLOPT_LOW_SPEED_TIME, 0)
	for (index, entry) in enumerate(lines)
		image = Base64.base64encode(read(joinpath(folder, entry["file"])))
		body = JSON.json(Dict(
			"messages" => [Dict("role" => "user", "content" => [
				Dict("type" => "text", "text" => instructions),
				Dict("type" => "image_url", "image_url" => Dict("url" => "data:image/png;base64," * image))])],
			"temperature" => 0, "max_tokens" => max_tokens))
		output = IOBuffer()
		response = Downloads.request(rstrip(url, '/') * "/chat/completions"; method = "POST", input = IOBuffer(body), output,
			headers = ["Content-Type" => "application/json"], throw = false, downloader)
		answer = String(take!(output))
		(response isa Downloads.Response && response.status == 200) ||
			error("The model did not read ", entry["file"], ": ", response isa Downloads.Response ? string(response.status, " ", answer) : string(response))
		text = JSON.parse(answer)["choices"][1]["message"]["content"]
		push!(readings, Dict("file" => entry["file"], "text" => strip(replace(something(text, ""), r"\s*\n\s*" => " "))))
		write(joinpath(folder, file), JSON.json(Dict("readings" => readings)))  # the lines read so far
		print("\rRead ", index, " of ", length(lines), " lines")
	end
	println()
	return line_readings(folder, file)
end

"""
	line_readings(folder, file = "readings.json") -> Dict{Tuple{String, Int}, String}

The readings of the line images of `folder` in `file`, written by a coding agent (`readings.json`) or by
[`vision_read`](@ref), each under its page (the name of its image without extension) and line (from 1), as
`lines.json` gives them. An image the file has no entry for is read as `""`, and counts as a line not read.
"""
function line_readings(folder::AbstractString, file::AbstractString = "readings.json")
	path = joinpath(folder, file)
	isfile(path) || error("There is no ", file, " in ", folder, " yet.")
	lines = JSON.parsefile(joinpath(folder, "lines.json"))["lines"]
	texts = Dict(String(entry["file"]) => String(something(entry["text"], "")) for entry in JSON.parsefile(path)["readings"])
	return Dict((String(entry["page"]), Int(entry["line"])) => get(texts, entry["file"], "") for entry in lines)
end

"""
	line_image_count(folder) -> Int

The number of line images [`write_line_images`](@ref) wrote in `folder`, from its `lines.json`; an error when there are
none, as a vision-language model then has nothing to read.
"""
function line_image_count(folder::AbstractString)
	path = joinpath(folder, "lines.json")
	count = isfile(path) ? length(JSON.parsefile(path)["lines"]) : 0
	count == 0 && error("There are no line images in ", folder, ": write_line_images writes them from an authoritative transcription in ALTO or PAGE files.")
	count
end

"""
	show_line_images(lines, folder)

Prints how many line images [`write_line_images`](@ref) wrote in `folder`, from how many pages, and the instructions
every model receives with them, from `instructions.txt`.
"""
function show_line_images(lines, folder::AbstractString)
	println(length(lines), " line images from ", length(unique(line.page for line in lines)), " pages, in ", folder)
	instructions = joinpath(folder, "instructions.txt")
	isfile(instructions) && !isempty(lines) && println("Instructions to the model:\n", strip(read(instructions, String)))
end

"""
	show_line_readings(readings, lines, truth; count = 5)

Prints the first `count` line images of `lines` (as [`write_line_images`](@ref) gives them), each with its reading in
`readings` and its text in `truth`, both under `(page, line)`.
"""
function show_line_readings(readings::AbstractDict, lines, truth::AbstractDict; count::Integer = 5)
	for (file, page, line) in first(lines, count)
		println(file, "\n  read:      ", get(readings, (page, line), ""), "\n  truth:     ", get(truth, (page, line), ""))
	end
end
