# The pages of Seshat's benchmark, each pinned to a commit, a revision or a checksum, so that what is measured never
# changes, and the cases run on them: shared by prepare.jl, which builds the data folder once, and run.jl, which measures.

using Seshat, JSON, SHA, Downloads, Dates, Statistics

const USER_AGENT = "Pollis-docs/0.1 (https://pollis.org)"

"""The folder of the prepared pages: `SESHAT_BENCHMARK_DATA`, or `data/seshat-benchmark` in the Pollis Cabinet."""
data_folder() = get(ENV, "SESHAT_BENCHMARK_DATA", joinpath(homedir(), "Documents", "PollisCabinet", "data", "seshat-benchmark"))

"""The folder of the results: `SESHAT_BENCHMARK_RESULTS`, or `reports/seshat-benchmark` in the Pollis Cabinet."""
results_folder() = get(ENV, "SESHAT_BENCHMARK_RESULTS", joinpath(homedir(), "Documents", "PollisCabinet", "reports", "seshat-benchmark"))

# --- Sources ----------------------------------------------------------------------------------------------------------

"""A page of Wikisource: its wiki, its title, the revision of its text and the page of its scan, with the scan's SHA-1."""
struct WikisourcePage
	host::String
	title::String
	revision::Int
	file::String
	page::Int
	sha1::String
end

const WIKISOURCE = Dict(
	# the State Council Gazette (国务院公报) of 1990, issue 7, page 5, Simplified characters in rows, validated
	"chinese" => WikisourcePage("zh.wikisource.org", "Page:State Council Gazette - 1990 - Issue 07.pdf/5", 2461492,
		"State Council Gazette - 1990 - Issue 07.pdf", 5, "081b246554efaedb4b1084f51dd04c48e9342adb"),
	# Anupam Mishra, Aaj Bhi Khare Hain Talaab, page 20, Hindi in Devanagari, validated
	"hindi" => WikisourcePage("hi.wikisource.org", "पृष्ठ:Aaj Bhi Khare Hain Talaab (Hindi).pdf/२०", 643470,
		"Aaj Bhi Khare Hain Talaab (Hindi).pdf", 20, "b3e719830c944eba7dc0ad1ef3af191abe96330e"),
	# Bibhutibhushan Bandyopadhyay, চাঁদের পাহাড় (Chander Pahar), page 41, Bangla, validated
	"bangla" => WikisourcePage("bn.wikisource.org", "পাতা:চাঁদের পাহাড়.djvu/৪১", 1863535,
		"চাঁদের পাহাড়.djvu", 41, "39320ba7d07796b0f63f489e377df1168954a0ac"),
)

# Maria Levchenko's transcription of a page of an 18th-century Russian book (mary-lev/llm-ocr, MIT), its image in
# mary-lev/historical-ocr-analysis (no licence stated: downloaded for the measurement only)
const RUSSIAN_PAGE = "024d35035e81"
const RUSSIAN_ALTO = "https://raw.githubusercontent.com/mary-lev/llm-ocr/0ea9942129465a42ad727f5bb2c4ee2bf7b050d8/ground_truth/$RUSSIAN_PAGE.xml"
const RUSSIAN_IMAGE = "https://raw.githubusercontent.com/mary-lev/historical-ocr-analysis/299e613cce1d57358e71b0c9d0319a5170058350/public/data/images/$RUSSIAN_PAGE.jpeg"

# The first 50 lines (by their numbers, which have gaps) of Ibn al-Faqih's Kitab al-Buldan in the Open Islamicate Texts Initiative's transcriptions
# (OpenITI/OCR_GS_Data, CC BY-NC-SA 4.0), each an image cut from its page
const ARABIC_FOLDER = "https://raw.githubusercontent.com/OpenITI/OCR_GS_Data/946b966ddc35e82bd2a8ec39cc552d1c4f202b7e/ara/book_IbnFaqihHamadhani.Buldan/7_final/"
const ARABIC_LINES = 50

# Two pages whose publishers a script cannot fetch from, kept unchanged on Seshat's GitHub release benchmark-1
const RELEASE = "https://github.com/Trumpingtons/Seshat.jl/releases/download/benchmark-1/"

# The Government Gazette of the Hellenic Republic, issue A 84 of 13 April 2020 (et.gr), page 1370 (the PDF's page 2):
# its body lines cut from their boxes in the PDF, whose text is their authoritative transcription
const GAZETTE_FILE = "fek_a_84_2020.pdf"
const GAZETTE_SHA256 = "13974fd823034d65f5669c115a062f796f7016b6f8e43c16a8584f4a495afe93"
const GAZETTE_PAGE = 2

# A page of the 1900s of the National Diet Library's OCR dataset of public-domain books (lab.ndl.go.jp), tosho_1900_bunkei
# 1079343_R0000058: its image, and its lines as boxes with their text, from the dataset's PascalVOC form
const NDL_IMAGE = "ndl_1079343_R0000058.jpg" => "17a875e56dbf72bb5e8f65b2cdcfee1432f20b86908832ba66bd579d1774df7f"
const NDL_BOXES = "ndl_1079343_R0000058.xml" => "c7fbd7738a1932038540e422e6bb78634ed975afce58cd857198ae495b405006"

# --- Text of a Wikisource page ----------------------------------------------------------------------------------------

"""
The text of a Wikisource page from its wikitext: the header and footer (`<noinclude>`) left out, each template replaced
by its unnamed arguments, links by their text, tags and bold or italic marks removed, runs of whitespace made one space.
"""
function wikisource_text(wikitext::AbstractString)
	text = replace(wikitext, r"<noinclude>.*?</noinclude>"s => " ", r"<!--.*?-->"s => " ", "\ufeff" => "")
	template = r"\{\{([^{}]*)\}\}"
	while occursin(template, text)
		text = replace(text, template => m -> join(filter(a -> !occursin('=', a), split(chop(m; head = 2, tail = 2), '|')[2:end]), " "))
	end
	text = replace(text, r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]" => s"\1", r"<[^>]*>" => " ", r"'{2,}" => "",
		r"^=+|=+$"m => "", "&nbsp;" => " ", r"__[A-Z]+__" => "")
	strip(replace(text, r"\s+" => " "))
end

"""Letters and digits alone, in NFKC: how the Chinese and Japanese pages are scored, as their transcriptions punctuate otherwise."""
letters_digits(text::AbstractString) = filter(c -> isletter(c) || isdigit(c) || isnumeric(c), Base.Unicode.normalize(text, :NFKC))

# --- Prepared sets ----------------------------------------------------------------------------------------------------

"""Lines as `set.json` keeps them: each a `TextLine` with its id, baseline, boundary and text."""
json_line(line::TextLine) = Dict("id" => line.id, "baseline" => [[x, y] for (x, y) in line.baseline],
	"boundary" => line.boundary === nothing ? nothing : [[x, y] for (x, y) in line.boundary], "text" => line.text)

text_line(d) = TextLine(d["id"], [(Int(p[1]), Int(p[2])) for p in d["baseline"]],
	d["boundary"] === nothing ? nothing : [(Int(p[1]), Int(p[2])) for p in d["boundary"]], d["text"])

"""
The prepared set `name`: its `source` and its `pages`, each an `image` (a path) with given `lines`, a page `text`, or
an `alto` file whose lines' texts are its authoritative transcription.
"""
function read_set(name::AbstractString)
	folder = joinpath(data_folder(), name)
	file = joinpath(folder, "set.json")
	isfile(file) || error("The set $name is not prepared: run benchmark/prepare.jl first.")
	set = JSON.parsefile(file)
	pages = [(image = joinpath(folder, p["image"]), lines = haskey(p, "lines") ? text_line.(p["lines"]) : nothing,
		text = get(p, "text", nothing), alto = haskey(p, "alto") ? joinpath(folder, p["alto"]) : nothing) for p in set["pages"]]
	(source = set["source"], pages = pages)
end

"""A line covering the whole of a line image, its baseline at three quarters of its height."""
function whole_line(image::Array{UInt8, 3}, id::AbstractString)
	_, w, h = size(image)
	y = round(Int, 0.75 * (h - 1))
	TextLine(id, [(0, y), (w - 1, y)], [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)], "")
end

# --- Cases ------------------------------------------------------------------------------------------------------------

"""
A case of the benchmark: its `name`, `kind` (`"transcription"`, `"layout"` or `"training"`), the `set` of pages it reads,
the models it loads, how many times its work is repeated warm after the first (0 for training), and, for a case of the
kind `"sweep"`, a training case run with `lines_at_once` lines differentiated at the same time (`fine_tune`'s keyword).
"""
struct Case
	name::String
	kind::String
	set::String
	recognition::Union{Symbol, Nothing}
	segmentation::Union{Symbol, Nothing}
	form::Symbol
	repeats::Int
	lines_at_once::Union{Int, Nothing}
end

Case(name, kind, set, recognition, segmentation, form, repeats) = Case(name, kind, set, recognition, segmentation, form, repeats, nothing)

const CASES = [
	Case("leipzig-catmus", "transcription", "leipzig", :catmus_medieval, :default_segmentation, :NFD, 3),
	Case("greek-gazette-ppocrv5", "transcription", "greek", :ppocrv5_greek, nothing, :NFC, 3),
	Case("russian-trocr", "transcription", "russian", :ru_trocr_1700s, nothing, :NFC, 3),
	Case("chinese-ppocrv6", "transcription", "chinese", :pp_ocrv6_medium_rec, :pp_ocrv6_medium_det, :NFKC, 3),
	Case("japanese-ndlocr", "transcription", "japanese", :ndlocr_lite, nothing, :NFKC, 3),
	Case("hindi-ppocrv5", "transcription", "hindi", :ppocrv5_devanagari, :default_segmentation, :NFC, 3),
	Case("bangla-paddleocrvl", "transcription", "bangla", :paddleocr_vl_bangla, :default_segmentation, :NFC, 1),
	Case("arabic-openiti", "transcription", "arabic", :openiti_arabic, nothing, :NFD, 3),
	Case("layout-doclayoutv4", "layout", "layout", nothing, :pp_doclayoutv4, :NFC, 3),
	Case("train-catmus", "training", "leipzig", :catmus_medieval, nothing, :NFD, 0),
	Case("train-ppocrv6", "training", "leipzig", :ppocr_medium, nothing, :NFD, 0),
	Case("train-pylaia", "training", "leipzig", :himanis, nothing, :NFD, 0),
	# the training cases at 1, 2, 4 and 8 lines differentiated at the same time, run only when asked for (run.jl sweep)
	Case("sweep-catmus-1", "sweep", "leipzig", :catmus_medieval, nothing, :NFD, 0, 1),
	Case("sweep-catmus-2", "sweep", "leipzig", :catmus_medieval, nothing, :NFD, 0, 2),
	Case("sweep-catmus-4", "sweep", "leipzig", :catmus_medieval, nothing, :NFD, 0, 4),
	Case("sweep-catmus-8", "sweep", "leipzig", :catmus_medieval, nothing, :NFD, 0, 8),
	Case("sweep-ppocrv6-1", "sweep", "leipzig", :ppocr_medium, nothing, :NFD, 0, 1),
	Case("sweep-ppocrv6-2", "sweep", "leipzig", :ppocr_medium, nothing, :NFD, 0, 2),
	Case("sweep-ppocrv6-4", "sweep", "leipzig", :ppocr_medium, nothing, :NFD, 0, 4),
	Case("sweep-ppocrv6-8", "sweep", "leipzig", :ppocr_medium, nothing, :NFD, 0, 8),
	Case("sweep-pylaia-1", "sweep", "leipzig", :himanis, nothing, :NFD, 0, 1),
	Case("sweep-pylaia-2", "sweep", "leipzig", :himanis, nothing, :NFD, 0, 2),
	Case("sweep-pylaia-4", "sweep", "leipzig", :himanis, nothing, :NFD, 0, 4),
	Case("sweep-pylaia-8", "sweep", "leipzig", :himanis, nothing, :NFD, 0, 8),
]

case(name::AbstractString) = something(findfirst(c -> c.name == name, CASES), 0) |>
	i -> i == 0 ? error("No case $name: the cases are $(join([c.name for c in CASES], ", ")).") : CASES[i]

# the Leipzig folios: 230r validates, 230v and 231r are held out and read, the four others train
const LEIPZIG_SETS = (validation = ["UBL_Ms758_230r"], held_out = ["UBL_Ms758_230v", "UBL_Ms758_231r"])
# the folios read by the transcription case: both fully transcribed (231r has 2 of its 40 lines transcribed)
const LEIPZIG_READ = ["UBL_Ms758_230r", "UBL_Ms758_230v"]
const TRAINING_EPOCHS = 3
