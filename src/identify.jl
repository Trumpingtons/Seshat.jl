# Which writing system a page is written in: a few of its lines, found by PP-OCRv6's detection model, which finds lines
# of any script, read by each model of a script of tessdata_best, the scripts ranked by how sure each model is of the
# characters of its own script it read; and, for the Arabic script, the language its letters point to.

"""
	ScriptReading

What a model of a script of tessdata_best read on the lines of a page, as [`identify_script`](@ref) ranks it: `script`,
the name of the writing system (`"Latin"`, `"Han (Simplified)"`); `code`, its code of ISO 15924 (`"Latn"`, `"Hans"`,
`"Latf"` for the Fraktur variant of Latin); `model`, the name of its model of tessdata_best
(`"script/Latin"`), which [`load_tesseract`](@ref) loads; `characters`, how many characters it read, those of no one
script left out (spaces, digits, punctuation, accents apart: Unicode's Common and Inherited); `share`, the fraction of
them of its own script ([`script_scripts`](@ref)); `confidence`, their mean confidence, Tesseract's 100 + 5 × its
certainty, as a fraction, each character of another script counted as 0, as each model of tessdata_best also reads
Latin letters, 0 when it read none; and `text`, the lines as it read them, one to a line.
"""
struct ScriptReading
	script::String
	code::String
	model::String
	confidence::Float64
	share::Float64
	characters::Int
	text::String
end

"""
	ScriptIdentification

The writing system of a page, as [`identify_script`](@ref) finds it: `readings`, one for each model of a script of
tessdata_best, the surest first; `lines`, the lines they read; for the Arabic script, `language`, the model of
tessdata_best of the language its letters point to (`"ara"`, `"fas"`, `"urd"`, `"pus"`, `"snd"` or `"uig"`), with
`letters`, those of them read that Arabic lacks; else `nothing` and none.
"""
struct ScriptIdentification
	readings::Vector{ScriptReading}
	lines::Vector{TextLine}
	language::Union{Nothing, String}
	letters::Vector{Char}
end

function Base.show(io::IO, ::MIME"text/plain", result::ScriptIdentification)
	println(io, "Script of $(length(result.lines)) lines, the surest first:")
	for (i, r) in enumerate(result.readings[1:min(end, 5)])
		println(io, @sprintf("  %d. %-36s %s  %5.1f%%  (%3.0f%% of %d characters of its script)", i, r.script, r.code, 100 * r.confidence, 100 * r.share, r.characters))
	end
	if result.language !== nothing
		print(io, "Language of the Arabic script: $(result.language)",
			isempty(result.letters) ? ", none of the letters Arabic lacks read" : ", by the letters $(join(result.letters, ' '))")
	end
end

"""
The names of the models of the scripts of tessdata_best that `identify_script` reads with, as `"script/Latin"`, from
Seshat's Artifacts.toml: all but those of Cherokee and Canadian Aboriginal Syllabics.
"""
tesseract_scripts() = sort!([replace(chopprefix(name, "tesseract-"), "-" => "/")
	for name in keys(Pkg.Artifacts.load_artifacts_toml(ARTIFACTS_TOML))
	if startswith(name, "tesseract-script-") && name ∉ ("tesseract-script-Cherokee", "tesseract-script-Canadian_Aboriginal")])

"""
The name of the writing system of the model of a script of tessdata_best: `"Latin"` for `"script/Latin"`, and for
`"script/Fraktur"` (a typeface of the Latin script) and `"script/Vietnamese"` (a language written in it), which
tessdata_best keeps among its scripts; `"Han and Kana"` for `"script/Japanese"`; `"Han (Traditional), vertical"`
for `"script/HanT_vert"`.
"""
function script_name(model::AbstractString)
	name = chopprefix(model, "script/")
	vertical = endswith(name, "_vert")
	name = chopsuffix(name, "_vert")
	name = get(SCRIPT_MODEL_NAMES, name, replace(name, "_" => " "))
	vertical ? name * ", vertical" : name
end

"""
The scripts of Unicode (`unicode_script`) the model of a script of tessdata_best writes in: `["Han", "Hiragana",
"Katakana"]` for `"script/Japanese"`, `["Latin"]` for `"script/Fraktur"`; for the others, that of its name.
"""
function script_scripts(model::AbstractString)
	name = chopsuffix(chopprefix(model, "script/"), "_vert")
	name in ("Fraktur", "Vietnamese") ? ["Latin"] : name in ("HanS", "HanT") ? ["Han"] :
		name == "Japanese" ? ["Han", "Hiragana", "Katakana"] : [String(name)]
end

const SCRIPT_MODEL_NAMES = Dict("Fraktur" => "Latin", "Vietnamese" => "Latin",
	"HanS" => "Han (Simplified)", "HanT" => "Han (Traditional)", "Japanese" => "Han and Kana")

# The code of ISO 15924 (Codes for the representation of names of scripts, its registry kept by the Unicode Consortium,
# https://www.unicode.org/iso15924/) of the script of each model of a script of tessdata_best, its vertical model's alike:
# Latf, Latin's Fraktur variant, for Fraktur, and Latn for Vietnamese, a language written in Latin; Jpan, Han with
# Hiragana and Katakana, for Japanese
const SCRIPT_CODES = Dict("Arabic" => "Arab", "Armenian" => "Armn", "Bengali" => "Beng",
	"Cyrillic" => "Cyrl", "Devanagari" => "Deva", "Ethiopic" => "Ethi", "Fraktur" => "Latf",
	"Georgian" => "Geor", "Greek" => "Grek", "Gujarati" => "Gujr", "Gurmukhi" => "Guru", "HanS" => "Hans", "HanT" => "Hant",
	"Hangul" => "Hang", "Hebrew" => "Hebr", "Japanese" => "Jpan", "Kannada" => "Knda", "Khmer" => "Khmr", "Lao" => "Laoo",
	"Latin" => "Latn", "Malayalam" => "Mlym", "Myanmar" => "Mymr", "Oriya" => "Orya", "Sinhala" => "Sinh", "Syriac" => "Syrc",
	"Tamil" => "Taml", "Telugu" => "Telu", "Thaana" => "Thaa", "Thai" => "Thai", "Tibetan" => "Tibt", "Vietnamese" => "Latn")

"""The code of ISO 15924 of the script of the model of a script of tessdata_best: `"Latn"` for `"script/Latin"`."""
script_code(model::AbstractString) = SCRIPT_CODES[chopsuffix(chopprefix(model, "script/"), "_vert")]

# The letters of the Arabic script of each model of a language of tessdata_best written in it that its model of Arabic
# (ara) lacks: the letters (Unicode's general category Lo) of the characters of each model (its unicharset). Persian's
# are among those of the others.
const ARABIC_SCRIPT_LETTERS = [
	"fas" => Set("پچژکگی"),
	"urd" => Set("ػؾؿٴٹپچڈڑژکگںھہۂۃیےۓە"),
	"pus" => Set("ټپځڅچډړږژښکګگڼھۀیۍېے"),
	"uig" => Set("ػپچڕژکڭگڵھۅۆۇۈۉۋیێېە"),
	"snd" => Set("ؼؽؾؿٳٴٹٺٻټٽپٿڀځڂڃڄڅچڇڈډڊڌڍڎڏڑڙڦکڪگڱڳڻھہۇی"),
]

"""
The language of a text in the Arabic script, by its letters: the model of tessdata_best of the language whose letters
that Arabic lacks (`ARABIC_SCRIPT_LETTERS`) are read most often, of those with fewest such letters when several are read
as often (Persian before Urdu, whose letters include Persian's), Arabic (`"ara"`) when none is read; and the letters
read that Arabic lacks.
"""
function arabic_script_language(text::AbstractString)
	found = sort!(unique(c for c in text if any(c in letters for (_, letters) in ARABIC_SCRIPT_LETTERS)))
	isempty(found) && return "ara", found
	counts = [(count(in(letters), text), -length(letters), language) for (language, letters) in ARABIC_SCRIPT_LETTERS]
	last(maximum(counts)), found
end

"""Whether `line` runs down the page: its baseline falls further than it runs across."""
vertical_line(line::TextLine) = (((x1, y1), (x2, y2)) = (first(line.baseline), last(line.baseline)); abs(y2 - y1) > abs(x2 - x1))

"""
The script of the character `text`, that of its first code point of one script, `nothing` for one of none (a space, a
digit, a mark of punctuation or an accent: Unicode's Common and Inherited).
"""
function character_script(text::AbstractString)
	k = findfirst(c -> unicode_script(c) ∉ ("Common", "Inherited"), text)
	k === nothing ? nothing : unicode_script(text[k])
end

"""The length of the baseline of `line`, in pixels."""
baseline_length(line::TextLine) = sum(hypot(b[1] - a[1], b[2] - a[2]) for (a, b) in zip(line.baseline, line.baseline[2:end]); init = 0.0)

"""
	identify_script(image; lines = nothing, count = 8, scripts = nothing, segmenter = nothing) -> ScriptIdentification

The writing system of the page `image` (bytes, as [`read_image`](@ref) reads them, or the path of an image): `count`
of its lines found by PP-OCRv6's detection model (`load_segmenter(model_path(:pp_ocrv6_medium_det))`, or `segmenter`),
which finds lines whatever their script, among those at least as long as half of them, spread over the page in its
order, or `lines`, read by each model of a script of tessdata_best (`scripts`, the names of the models, as
`["script/Latin", "script/Greek"]`; by default, all those of horizontal lines, or of vertical lines, as most of the
lines run), without a lexicon, and the scripts ranked by the mean confidence of the characters each model read, as
Tesseract measures a model's confidence in a line, each character of another script than the model's counted as 0
([`ScriptReading`](@ref)). For the Arabic script, the language the letters read by its model point to
([`ScriptIdentification`](@ref)). The models of the scripts not yet installed are
downloaded the first time, about 440 MB in all. It names the writing system, not the style of the hand or type (Naskh
or Nastaliq, Textualis or Cursiva, roman or Fraktur), nor its language, but for the Arabic script.
"""
function identify_script(image::Array{UInt8, 3}; lines::Union{Nothing, AbstractVector{TextLine}} = nothing, count::Integer = 8,
		scripts::Union{Nothing, AbstractVector{<:AbstractString}} = nothing, segmenter::Union{Nothing, AbstractSegmenter} = nothing)
	count >= 1 || throw(ArgumentError("count is at least 1, not $count."))
	if lines === nothing
		found = segment(segmenter === nothing ? load_segmenter(model_path(:pp_ocrv6_medium_det)) : segmenter, image).lines
		lengths = baseline_length.(found)
		long = isempty(found) ? found : found[lengths .>= sort(lengths)[(length(lengths) + 1) ÷ 2]]
		lines = long[unique(round.(Int, range(1, length(long); length = min(count, length(long)))))]
	end
	isempty(lines) && throw(ArgumentError("No lines were found on the page to read its script from."))
	lines = collect(TextLine, lines)
	if scripts === nothing
		vertical = 2 * Base.count(vertical_line, lines) > length(lines)
		scripts = filter(name -> endswith(name, "_vert") == vertical, tesseract_scripts())
	end
	readings = map(scripts) do name
		predictions = recognise(load_tesseract(name), image, lines; lexicon = nothing, colours = false)
		own = script_scripts(name)
		# Each character of one script, with its confidence and whether that script is the model's
		kept = [(Float64(c.confidence), character_script(c.text) in own) for p in predictions for c in p.characters
			if character_script(c.text) !== nothing]
		total = length(kept)
		ScriptReading(script_name(name), script_code(name), name, total == 0 ? 0.0 : sum(mine ? confidence : 0.0 for (confidence, mine) in kept) / total,
			total == 0 ? 0.0 : Base.count(last, kept) / total, total, join((p.text for p in predictions), '\n'))
	end
	sort!(readings; by = r -> r.confidence, rev = true)
	language, letters = first(readings).model == "script/Arabic" ? arabic_script_language(first(readings).text) : (nothing, Char[])
	ScriptIdentification(readings, lines, language, letters)
end

identify_script(path::AbstractString; kwargs...) = identify_script(read_image(path); kwargs...)
