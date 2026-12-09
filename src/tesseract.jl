# Tesseract's models and its layout analysis behind Seshat's interface: a model of tessdata_best, Tesseract's most
# accurate models, one for each language and one for each script, reads lines as a recognition model does
# (TesseractRecogniser), and Tesseract's layout analysis, which finds the lines by rules, not by a network, finds them as
# a segmentation model does (TesseractSegmenter). What can be read without Tesseract is here: the models, downloaded
# once, and what their files say. Running them needs Tesseract itself, Tesseract_jll, which the extension
# SeshatTesseractExt calls: Seshat loads it the first time a model of Tesseract runs, when it is installed.

# tessdata_best at the commit its files are downloaded from, so that a model is the same wherever it is downloaded
const TESSDATA_BEST = "https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/e12c65a915945e4c28e237a9b52bc4a8f39a0cec"

"""
	TesseractRecogniser

A model of Tesseract that reads lines: the `languages` of its models, each a model of tessdata_best named as Tesseract
names it (`"lat"`, `"deu_latf"`, `"script/Latin"`), read together when there are several, as `lat+eng`; the folder of
their `.traineddata` files, `datapath`; and `page_segmentation`, Tesseract's page segmentation mode for a line, 7 (a
single line of text) by default. Made by [`load_tesseract`](@ref); run by `recognise`.
"""
struct TesseractRecogniser <: AbstractRecogniser
	languages::Vector{String}
	datapath::String
	page_segmentation::Int
end

function Base.show(io::IO, model::TesseractRecogniser)
	print(io, "TesseractRecogniser(", repr(join(model.languages, '+')), ")")
end

"""
	TesseractSegmenter()

Tesseract's layout analysis, which finds the blocks and lines of a page by rules with parameters, from the tab-stops the
page was set with, not by a network: run by `segment`. Each line has its baseline, as Tesseract finds it, and the box
around it as its boundary; each block of text is a region. Finding lines without a network, it is a yardstick of speed
for the segmentation models more than one of accuracy.
"""
struct TesseractSegmenter <: AbstractSegmenter end

Base.show(io::IO, ::TesseractSegmenter) = print(io, "TesseractSegmenter()")

"""
The folder of Tesseract's models: `tesseract` in the folder the environment variable `SESHAT_MODELS` names, as Pollis
names `models/atr` of its Pollis Cabinet, else in Seshat's scratch space; made when it is not there.
"""
function tesseract_folder()
	folder = strip(get(ENV, "SESHAT_MODELS", ""))
	mkpath(joinpath(isempty(folder) ? Scratch.@get_scratch!("models") : String(folder), "tesseract"))
end

"""Whether `language` is the name of a model of tessdata_best, as `lat`, `deu_latf` or `script/Latin`."""
tesseract_name(language::AbstractString) = occursin(r"^(script/)?[A-Za-z][A-Za-z_]*$", language)

"""
	tesseract_path(language) -> String

The path of the model of tessdata_best for `language` (`"lat"`, `"script/Latin"`), in the folder of Tesseract's models,
downloaded the first time it is asked for.
"""
function tesseract_path(language::AbstractString)
	tesseract_name(language) || throw(ArgumentError("$(repr(language)) is not the name of a model of tessdata_best, such as \"lat\", \"deu_latf\" or \"script/Latin\"."))
	path = joinpath(tesseract_folder(), language * ".traineddata")
	isfile(path) && return path
	mkpath(dirname(path))
	partial = path * ".part"
	try
		Downloads.download("$(TESSDATA_BEST)/$(language).traineddata", partial)
	catch error
		rm(partial; force = true)
		error isa Downloads.RequestError && error.response.status == 404 &&
			throw(ArgumentError("tessdata_best has no model named $(repr(language)): its names are those of https://github.com/tesseract-ocr/tessdata_best."))
		rethrow()
	end
	mv(partial, path; force = true)
	path
end

"""
	load_tesseract(languages = "eng"; page_segmentation = 7) -> TesseractRecogniser
	load_tesseract(path::AbstractString) -> TesseractRecogniser

A model of Tesseract that reads lines: the models of tessdata_best for `languages`, one name or several joined by `+`
(`"lat"`, `"lat+ita"`, `"script/Latin"`), downloaded the first time; or the model of a `.traineddata` file at `path`.
`page_segmentation` is Tesseract's page segmentation mode for each line: 7, a single line of text, or 13, a raw line.
"""
function load_tesseract(languages::AbstractString = "eng"; page_segmentation::Integer = 7)
	page_segmentation in (7, 13) || throw(ArgumentError("page_segmentation is 7 (a single line) or 13 (a raw line), not $(page_segmentation)."))
	if endswith(lowercase(languages), ".traineddata")
		isfile(languages) || throw(ArgumentError("There is no file $(languages)."))
		folder, name = dirname(abspath(languages)), splitext(basename(languages))[1]
		# A model of a script lies in the folder script of the models
		basename(folder) == "script" && return TesseractRecogniser(["script/" * name], dirname(folder), page_segmentation)
		return TesseractRecogniser([name], folder, page_segmentation)
	end
	names = String.(strip.(split(languages, '+')))
	any(isempty, names) && throw(ArgumentError("Name a model of tessdata_best, such as \"lat\", or several joined by +."))
	foreach(tesseract_path, names)
	TesseractRecogniser(names, tesseract_folder(), page_segmentation)
end

"""The path of each model of `model`."""
tesseract_files(model::TesseractRecogniser) = [joinpath(model.datapath, language * ".traineddata") for language in model.languages]

"""
The parts of a `.traineddata` file, by their number in Tesseract's table of contents (17, the LSTM network; 19, its
lexicon; 21, its characters; 23, its version): the offset and length of each part the file holds.
"""
function tesseract_parts(path::AbstractString)
	open(path) do io
		total = filesize(io)
		count = Int(ltoh(read(io, Int32)))
		0 < count <= 64 || error("$(path) is not a model of Tesseract (.traineddata).")
		offsets = [Int(ltoh(read(io, Int64))) for _ in 1:count]
		parts = Dict{Int, UnitRange{Int}}()
		for (i, offset) in enumerate(offsets)
			offset < 0 && continue
			next = findfirst(>=(0), offsets[i + 1:end])
			stop = next === nothing ? total : offsets[i + next]
			parts[i - 1] = offset:stop - 1
		end
		parts
	end
end

function tesseract_part(path::AbstractString, range::UnitRange{Int})
	open(path) do io
		seek(io, first(range))
		read(io, length(range))
	end
end

"""
	tesseract_specification(model::TesseractRecogniser) -> Vector of NamedTuple

What the file of each model of `model` says of it, without Tesseract: its `language`, `file` and `bytes`; its
`version`, the string Tesseract writes in it, as `4.00.00alpha:lat:synth20170629`, and its `vgsl`, the VGSL
specification of its network when the version gives it, else `nothing`; whether it holds an LSTM network (`lstm`) and
a `lexicon`, the list of the words its reading prefers; and its `characters`, those its network writes.
"""
function tesseract_specification(model::TesseractRecogniser)
	map(zip(model.languages, tesseract_files(model))) do (language, file)
		parts = tesseract_parts(file)
		version = haskey(parts, 23) ? String(tesseract_part(file, parts[23])) : ""
		vgsl = match(r"(?<spec>\[[^\]]*\])\s*$", version)
		characters = String[]
		if haskey(parts, 21)
			lines = split(String(tesseract_part(file, parts[21])), '\n')
			for line in lines[2:end]
				text = first(split(line, ' '; limit = 2))
				# NULL is the space; Joined and |Broken|0|1 are Tesseract's marks, not characters
				(isempty(text) || text in ("NULL", "Joined", "|Broken|0|1")) || push!(characters, text)
			end
		end
		(language = language, file = file, bytes = filesize(file), version = version,
			vgsl = vgsl === nothing ? nothing : String(vgsl[:spec]), lstm = haskey(parts, 17), lexicon = haskey(parts, 19),
			characters = characters)
	end
end

"""Whether Tesseract_jll is loaded, which runs Tesseract's models and its layout analysis."""
tesseract_loaded() = Base.get_extension(@__MODULE__, :SeshatTesseractExt) !== nothing

const TESSERACT_JLL = Base.PkgId(Base.UUID("efd95c89-babc-5260-8753-618084eaf9d7"), "Tesseract_jll")

# Tesseract_jll, loaded the first time it is needed when the active environment has it, with the extension
# SeshatTesseractExt: it is not a dependency of Seshat, as its builds need older versions of libraries (Libtiff_jll,
# Giflib_jll) than many environments have
function require_tesseract()
	tesseract_loaded() && return
	Base.locate_package(TESSERACT_JLL) === nothing &&
		error("Tesseract runs with Tesseract_jll, which this environment does not have: add it with `import Pkg; Pkg.add(\"Tesseract_jll\")`.")
	Base.require(TESSERACT_JLL)
	tesseract_loaded() || error("Tesseract_jll is loaded, but not Seshat's extension that runs it.")
end

# Run by the extension SeshatTesseractExt, through the C API of libtesseract; called through invokelatest, as the
# extension may have been loaded by require_tesseract during the call
function tesseract_recognise end
function tesseract_segment end

"""
	recognise(model::TesseractRecogniser, image, lines) -> Vector{Prediction}

The text Tesseract reads on each of `lines` of `image`: each line cut out as the box around its boundary or, for a line
without one, around its baseline with a margin of a third of its length, at most 40 pixels, above it and a third of
that below, as it lies on the page, not straightened, with a margin of white around it (a quarter of the line's
thickness, at least 10 pixels), and read alone; its characters in the order Tesseract gives
them, each with its confidence and, for `first` and `last`, the columns of the box it lies in. A model of vertical
text (`jpn_vert`, `chi_tra_vert`...) reads a line whose baseline runs down the page as a single block of vertical text
(page segmentation mode 5), its characters' `first` and `last` the rows of the box. A space parts Tesseract's words but
two characters of Chinese or Japanese, written without spaces. A line whose box is empty gives an empty prediction.
"""
function recognise(model::TesseractRecogniser, image::Array{UInt8, 3}, lines::AbstractVector{TextLine}; kwargs...)
	require_tesseract()
	Base.invokelatest(tesseract_recognise, model, image, lines)
end

"""
	segment(model::TesseractSegmenter, image; path = "") -> Segmentation

The lines and blocks of text Tesseract's layout analysis finds on the page `image`, in its reading order: each line
with its baseline and its box as its boundary, of the kind `"default"`, and each block of text a region of its kind
(`"text"`, `"heading"`, `"caption"`...).
"""
function segment(model::TesseractSegmenter, image::Array{UInt8, 3}; path::AbstractString = "", kwargs...)
	require_tesseract()
	Base.invokelatest(tesseract_segment, model, image; path)
end
