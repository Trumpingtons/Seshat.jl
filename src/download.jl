# The published models Seshat reads by name, downloaded once into a folder of their own (model_folder) and checked
# against their SHA-256 checksums.

"""
A published model: where it is downloaded from, its file name and its SHA-256 checksum; and where it comes from, which
its file does not say: its label, the languages and the collection of transcribed lines it was trained on, and the keys
of the works that describe it, in the Pollis library of references; and the folder of its own it is downloaded into,
named after it, in the folder `SESHAT_MODELS` names.
"""
struct PublishedModel
	url::String
	file::String
	sha256::String
	label::String
	languages::String
	training_data::String
	references::Vector{String}
	folder::String
end

const MODELS = Dict(
	# CATMuS Medieval 1.6.2 (Zenodo 10.5281/zenodo.21488839, CC BY 4.0), whose file keeps the name of 1.6.0's weights;
	# its languages are those of its description (Old and Middle French, Latin, Spanish and other languages of Spain,
	# Italian), the Spanish ones those of the manuscripts of its dataset HTRomance's middle-ages-in-spain (Castilian,
	# Catalan and Navarrese); Occitan and Middle Dutch, in its README's list, are left out, as the ICDAR 2026
	# competition tests it on Occitan as a language it never learnt
	:catmus_medieval => PublishedModel(
		"https://zenodo.org/api/records/21488839/files/catmus-medieval-1.6.0.mlmodel/content",
		"catmus-medieval-1.6.0.mlmodel",
		"227d10f15a936c2492105b7796a6152647c742f248af117856f417008eadbc9c",
		"catmus-medieval-1.6.2", "Latin, Old French, Middle French, Italian, Castilian, Catalan, Navarrese",
		"CATMuS Medieval", ["CPVCC...2024a"], "catmus-medieval-1.6.2"),
	# The default segmentation model, as Kraken 7.2 ships it, the file blla.mlmodel (Apache 2.0)
	:default_segmentation => PublishedModel(
		"https://raw.githubusercontent.com/mittagessen/kraken/7.2/kraken/blla.mlmodel",
		"blla.mlmodel",
		"a3ccc7309fe8df62d1cbd372706edc73db6a2a32806e3758522ed8528a734073",
		"default-segmentation", "", "", ["Kie2020a"], "kiessling-2020"),
	# PP-OCRv6 [Medium] (Zenodo 10.5281/zenodo.21788410, Apache 2.0), the recognition model Kraken runs by default from Kraken 7.3,
	# the medium of its three sizes: a network Seshat has no port of, which only Kraken runs (kraken_pages and
	# kraken_readings with model = :ppocr_medium); its languages are the 44 of the table of its training data
	:ppocr_medium => PublishedModel(
		"https://zenodo.org/api/records/21788410/files/medium.safetensors/content",
		"medium.safetensors",
		"15313b51ace64cbfa81f8f6ef25ad64f04e5a6fb7f7823e67b107527bc081ac9",
		"pp-ocrv6-medium", "Ancient Greek, Arabic, Catalan, Church Slavonic, Classical Armenian, Corsican, Czech, Danish, Dutch, English, Finnish, French, Georgian, German, German (shorthand), Geʽez, Hebrew, Hungarian, Irish, Italian, Latin, Latvian, Lithuanian, Malayalam, Middle Dutch, Middle French, Norwegian, Occitan, Ottoman Turkish, Persian, Picard, Polish, Portuguese, Romanian, Russian, Serbian (Cyrillic), Slovak, Slovenian, Spanish, Swedish, Syriac, Ukrainian, Urdu, Yiddish",
		"160 published and 55 private datasets, and synthetic lines", ["Kie2026a"], "pp-ocrv6-medium"),
)

# The published models only Kraken runs, which load_model refuses, by the name Seshat prints for them
const KRAKEN_ONLY_MODELS = Dict(:ppocr_medium => "PP-OCRv6 [Medium]")

# Earlier names of the published models, which still load them
const MODEL_ALIASES = Dict(:blla => :default_segmentation, :kraken_default => :default_segmentation)

"""
	model_folder(model::PublishedModel) -> String

The folder Seshat downloads the published `model` into: a folder of its own, named after it, in the one the environment
variable `SESHAT_MODELS` names, as Pollis names `models/atr` of its Pollis Cabinet, made when it is not there; else
Seshat's scratch space.
"""
function model_folder(model::PublishedModel)
	folder = strip(get(ENV, "SESHAT_MODELS", ""))
	isempty(folder) && return Scratch.@get_scratch!("models")
	mkpath(joinpath(String(folder), model.folder))
end

"""
	model_path(name::Symbol) -> String

The path of the published model `name` (`:catmus_medieval`, `:default_segmentation`, also loaded by its earlier names
`:blla` and `:kraken_default`, or `:ppocr_medium`, which only Kraken runs) in its folder (`model_folder`), downloaded the first time it is asked for and
checked against its SHA-256 checksum. A model downloaded before into Seshat's scratch space, when `SESHAT_MODELS` names
another folder, is moved there rather than downloaded again.
"""
function model_path(name::Symbol)
	name = get(MODEL_ALIASES, name, name)
	haskey(MODELS, name) || throw(ArgumentError("Seshat has no model named $(name); it has $(join(sort!(collect(keys(MODELS))), ", "))."))
	model = MODELS[name]
	path = joinpath(model_folder(model), model.file)
	isfile(path) && return path
	earlier = joinpath(Scratch.@get_scratch!("models"), model.file)
	if isfile(earlier) && bytes2hex(open(SHA.sha256, earlier)) == model.sha256
		mv(earlier, path)
		return path
	end
	partial = path * ".part"
	Downloads.download(model.url, partial)
	sum = bytes2hex(open(SHA.sha256, partial))
	if sum != model.sha256
		rm(partial; force = true)
		error("The download of $(model.file) has the SHA-256 checksum $(sum), not $(model.sha256).")
	end
	mv(partial, path; force = true)
	path
end

"""
	load_model(name::Symbol) -> LineRecogniser

The published model `name` (`:catmus_medieval`), downloaded the first time.
"""
function load_model(name::Symbol)
	haskey(KRAKEN_ONLY_MODELS, name) && throw(ArgumentError("Seshat has no port of $(KRAKEN_ONLY_MODELS[name]): Kraken runs it, " *
		"with kraken_pages or kraken_readings and model = :$(name)."))
	load_model(model_path(name))
end

"""
	load_segmenter(name::Symbol) -> BaselineSegmenter

The published segmentation model `name` (`:default_segmentation`, the default segmentation model), downloaded the first
time.
"""
load_segmenter(name::Symbol) = load_segmenter(model_path(name))
