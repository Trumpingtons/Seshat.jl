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
	# the medium of its three sizes, run in Julia by Seshat's port (ppocr.jl) and by Kraken (kraken_pages and kraken_readings
	# with model = :ppocr_medium); its languages are the 44 of the table of its training data
	:ppocr_medium => PublishedModel(
		"https://zenodo.org/api/records/21788410/files/medium.safetensors/content",
		"medium.safetensors",
		"15313b51ace64cbfa81f8f6ef25ad64f04e5a6fb7f7823e67b107527bc081ac9",
		"pp-ocrv6-medium", "Ancient Greek, Arabic, Catalan, Church Slavonic, Classical Armenian, Corsican, Czech, Danish, Dutch, English, Finnish, French, Georgian, German, German (shorthand), Geʽez, Hebrew, Hungarian, Irish, Italian, Latin, Latvian, Lithuanian, Malayalam, Middle Dutch, Middle French, Norwegian, Occitan, Ottoman Turkish, Persian, Picard, Polish, Portuguese, Romanian, Russian, Serbian (Cyrillic), Slovak, Slovenian, Spanish, Swedish, Syriac, Ukrainian, Urdu, Yiddish",
		"160 published and 55 private datasets, and synthetic lines", ["Kie2026a"], "pp-ocrv6-medium"),
	# CATMuS-Print [Large] (Zenodo 10.5281/zenodo.10592716, CC BY 4.0), a model of printed books of the 16th to the 21st
	# century, the largest of its three sizes; its record names its languages, not the collection it was trained on
	:catmus_print_large => PublishedModel(
		"https://zenodo.org/api/records/10592716/files/catmus-print-fondue-large.mlmodel/content",
		"catmus-print-fondue-large.mlmodel",
		"1ed39e732b26ccdd0f14b9abd3edc66c4b04a02e3d827d7f9e96a7fe7b585b64",
		"catmus-print-large", "French, Spanish, German, English, Corsican, Catalan, Latin, Italian",
		"", ["GCR2023a"], "catmus-print-large"),
	# NDLOCR-Lite 2 (github.com/ndl-lab/ndlocr-lite, the National Diet Library, CC BY 4.0), its three PARSeq networks
	# of Japanese, of 30, 50 and 100 characters at most, and its characters, the file NDLmoji.yaml at the commit 339d8e4,
	# all in one folder; load_model(:ndlocr_lite) loads them together (parseq.jl)
	:ndlocr_lite_30 => PublishedModel(
		"https://lab.ndl.go.jp/dataset/ndlocr-lite/onnx/v2/parseq-ndl-24x256-30-tiny-499epoch-261124.onnx",
		"parseq-ndl-24x256-30-tiny-499epoch-261124.onnx",
		"063ec5b3201bce79d56c3ad73b5726cf76ec6a82f42e11a89466ae683755296c",
		"ndlocr-lite-30", "Japanese", "", String[], "ndlocr-lite"),
	:ndlocr_lite_50 => PublishedModel(
		"https://lab.ndl.go.jp/dataset/ndlocr-lite/onnx/v2/parseq-ndl-24x384-50-tiny-278epoch-261124.onnx",
		"parseq-ndl-24x384-50-tiny-278epoch-261124.onnx",
		"d3dd9e7733aeff5c9f50687c7da6e8d01915a0bf07cfbefe1d9ac58241c61471",
		"ndlocr-lite-50", "Japanese", "", String[], "ndlocr-lite"),
	:ndlocr_lite_100 => PublishedModel(
		"https://lab.ndl.go.jp/dataset/ndlocr-lite/onnx/v2/parseq-ndl-24x768-100-tiny-153epoch-261124.onnx",
		"parseq-ndl-24x768-100-tiny-153epoch-261124.onnx",
		"06462b0dbd5b0b8508545c8c3d485cf20dbf4ffa652fe145e69c9e7457080602",
		"ndlocr-lite-100", "Japanese", "", String[], "ndlocr-lite"),
	:ndlocr_lite_characters => PublishedModel(
		"https://raw.githubusercontent.com/ndl-lab/ndlocr-lite/339d8e458774f8f63b833135df16ccae500eb04a/src/config/NDLmoji.yaml",
		"NDLmoji.yaml",
		"f6ad5a2de444b495155866af811cf1a98309dcae3225db802767ea531a2dc529",
		"ndlocr-lite-characters", "", "", String[], "ndlocr-lite"),
	# NDLkotenOCR-Lite (github.com/ndl-lab/ndlkotenocr-lite, the National Diet Library, CC BY 4.0), at the commit
	# 0f80dce: its RTMDet network, which finds the lines of a page of classical Japanese, in a folder of its own
	# (load_segmenter loads it, rtmdet.jl); and its PARSeq network, of 100 characters at most, with its characters,
	# in another (load_model(:ndlkotenocr_lite) loads them together, parseq.jl)
	:ndlkotenocr_lite_layout => PublishedModel(
		"https://raw.githubusercontent.com/ndl-lab/ndlkotenocr-lite/0f80dcef7a605032ec1c784689c69969013a43ae/src/model/rtmdet-s-1280x1280.onnx",
		"rtmdet-s-1280x1280.onnx",
		"f46267754d406431f6e035f9e20b8552af8ff1ab5ca13bcac8f4b1abbd02090c",
		"ndlkotenocr-lite-layout", "Japanese", "", ["LZHZW...2022a"], "ndlkotenocr-lite-layout"),
	:ndlkotenocr_lite_recognition => PublishedModel(
		"https://raw.githubusercontent.com/ndl-lab/ndlkotenocr-lite/0f80dcef7a605032ec1c784689c69969013a43ae/src/model/parseq-ndl-32x384-tiny-10.onnx",
		"parseq-ndl-32x384-tiny-10.onnx",
		"fd75b2c435d053fab9f9e563393ee5b6654a41434b2358b50fb63498a2c85b79",
		"ndlkotenocr-lite", "Japanese", "", ["BA2022a"], "ndlkotenocr-lite"),
	:ndlkotenocr_lite_characters => PublishedModel(
		"https://raw.githubusercontent.com/ndl-lab/ndlkotenocr-lite/0f80dcef7a605032ec1c784689c69969013a43ae/src/config/NDLmoji.yaml",
		"NDLmoji.yaml",
		"775eb37e6b09ad0a97b762d48c916c60e7ce8879a4628ddb190ce037d0a15772",
		"ndlkotenocr-lite-characters", "", "", String[], "ndlkotenocr-lite"),
)

# The published recognition models, by the name Seshat prints for them
const MODEL_NAMES = Dict(:catmus_medieval => "CATMuS Medieval 1.6.2", :ppocr_medium => "PP-OCRv6 [Medium]",
	:catmus_print_large => "CATMuS-Print [Large]")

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
`:blla` and `:kraken_default`, `:ppocr_medium`, `:catmus_print_large`, or a file of NDLOCR-Lite, `:ndlocr_lite_30`,
`:ndlocr_lite_50`, `:ndlocr_lite_100` or `:ndlocr_lite_characters`, or `:ndlocr_lite`, the folder of all four; a file
of NDLkotenOCR-Lite, `:ndlkotenocr_lite_layout`, `:ndlkotenocr_lite_recognition` or `:ndlkotenocr_lite_characters`, or
`:ndlkotenocr_lite`, the folder of the last two) in its folder (`model_folder`), downloaded the first time it is asked for and
checked against its SHA-256 checksum. A model downloaded before into Seshat's scratch space, when `SESHAT_MODELS` names
another folder, is moved there rather than downloaded again.
"""
function model_path(name::Symbol)
	name == :ndlocr_lite && return ndlocr_lite_folder()
	name == :ndlkotenocr_lite && return ndlkotenocr_lite_folder()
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
	load_model(name::Symbol) -> Union{LineRecogniser, PPOCRRecogniser, PARSeqRecogniser}

The published recognition model `name`, `:catmus_medieval` or `:catmus_print_large` (a [`LineRecogniser`](@ref)),
`:ppocr_medium` (a [`PPOCRRecogniser`](@ref)), `:ndlocr_lite` (NDLOCR-Lite's three networks of Japanese, a
[`PARSeqRecogniser`](@ref)) or `:ndlkotenocr_lite` (NDLkotenOCR-Lite's network of classical Japanese, a
`PARSeqRecogniser` that reads as NDLkotenOCR-Lite reads), downloaded the first time.
"""
load_model(name::Symbol) = load_model(model_path(name))

"""
	load_segmenter(name::Symbol) -> Union{BaselineSegmenter, RTMDetSegmenter}

The published segmentation model `name` (`:default_segmentation`, the default segmentation model, or
`:ndlkotenocr_lite_layout`, NDLkotenOCR-Lite's RTMDet, an [`RTMDetSegmenter`](@ref)), downloaded the first time.
"""
load_segmenter(name::Symbol) = load_segmenter(model_path(name))
