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
	# the medium of its three sizes, run in Julia by Seshat's port (ppocr.jl); its languages are the 44 of the table of its
	# training data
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
	# PP-OCRv6_medium_rec (huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_safetensors, PaddlePaddle, Apache 2.0), at the
	# commit 024cad6: PaddlePaddle's recognition model of PP-OCRv6, of the medium size, its weights with the names of the
	# Transformers port and its characters, the character_list of preprocessor_config.json, in one folder;
	# load_model(:pp_ocrv6_medium_rec) loads them together (paddleocr.jl); its languages are those of the table of its
	# accuracy in its model card
	:pp_ocrv6_medium_rec_weights => PublishedModel(
		"https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_safetensors/resolve/024cad6a831de75c2c3c26e711ba8c4a82ccd24b/model.safetensors",
		"model.safetensors",
		"5f43c16f2a684b1d2284662178bdb604febd3d6bfdb5ca73828d08d0f7c0c3e9",
		"pp-ocrv6-medium-rec", "Chinese, English, Japanese", "", ["ZWLZD...2026a"], "pp-ocrv6-medium-rec"),
	:pp_ocrv6_medium_rec_characters => PublishedModel(
		"https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_safetensors/resolve/024cad6a831de75c2c3c26e711ba8c4a82ccd24b/preprocessor_config.json",
		"preprocessor_config.json",
		"2b24fa36f548893f26a931cf44f1a1a6b2b14ed7e2f8f8e28e6848801a8278db",
		"pp-ocrv6-medium-rec-characters", "", "", String[], "pp-ocrv6-medium-rec"),
	# PP-OCRv6_medium_det (huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_safetensors, PaddlePaddle, Apache 2.0), at the
	# commit 4236c2b: PaddlePaddle's detection model of PP-OCRv6, which finds the lines of a page, its weights with the
	# names of the Transformers port and its configuration, in one folder; load_segmenter(:pp_ocrv6_medium_det) loads
	# them together (paddledet.jl)
	:pp_ocrv6_medium_det_weights => PublishedModel(
		"https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_safetensors/resolve/4236c2b61741a259c091fd879dcc4edc339e916c/model.safetensors",
		"model.safetensors",
		"bd393266c02e1a680b1b34c301d5d0d81e6290440b7f8ab0f5d5032276b17eb1",
		"pp-ocrv6-medium-det", "", "", ["ZWLZD...2026a", "LWYCB2020a"], "pp-ocrv6-medium-det"),
	:pp_ocrv6_medium_det_config => PublishedModel(
		"https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_safetensors/resolve/4236c2b61741a259c091fd879dcc4edc339e916c/config.json",
		"config.json",
		"3ea7e760f64255c152ba139e2f5f798303f7189b87c923cf498e2b2e830cadd3",
		"pp-ocrv6-medium-det-config", "", "", String[], "pp-ocrv6-medium-det"),
	# PP-DocLayoutV4 (huggingface.co/PaddlePaddle/PP-DocLayoutV4_safetensors, PaddlePaddle, Apache 2.0), at the commit
	# 129c3f7: the layout model of PaddleOCR-VL-1.8 (Cui et al., 2026), an RT-DETR (Zhao et al., 2024) with deformable
	# attention (Zhu et al., 2021), which finds the regions of a page, their kinds and reading order and the page's
	# geometry: its weights with the names of the Transformers port, its configuration and its preprocessing, in one
	# folder; load_segmenter(:pp_doclayoutv4) loads them together (doclayout.jl, doclayoutpost.jl)
	:pp_doclayoutv4_weights => PublishedModel(
		"https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_safetensors/resolve/129c3f7aa406953441d56d443ac6883733d69f24/model.safetensors",
		"model.safetensors",
		"93a2f6c7a0bdfe5c1d362d8494f042529fe62418967adeaa9126450a48cc38ee",
		"pp-doclayoutv4", "", "", ["CLZWZ...2026a", "ZLXWW...2024a", "ZSLLW...2021a"], "pp-doclayoutv4"),
	:pp_doclayoutv4_config => PublishedModel(
		"https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_safetensors/resolve/129c3f7aa406953441d56d443ac6883733d69f24/config.json",
		"config.json",
		"e127db48760be55219b4873cd0e01e2284f4a6539193967b50dbf81014cf0aae",
		"pp-doclayoutv4-config", "", "", String[], "pp-doclayoutv4"),
	:pp_doclayoutv4_preprocessor => PublishedModel(
		"https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_safetensors/resolve/129c3f7aa406953441d56d443ac6883733d69f24/preprocessor_config.json",
		"preprocessor_config.json",
		"48755e11ce7ce77d0a9438cc85d1f2350ec3d37d2fbacff82f38e0150d747f29",
		"pp-doclayoutv4-preprocessor", "", "", String[], "pp-doclayoutv4"),
	# TRIDIS v2 (huggingface.co/magistermilitum/tridis_v2_HTR_historical_manuscripts, Sergio Torres Aguilar, MIT), at the
	# commit a9893de: a TrOCR model of medieval manuscripts (Torres Aguilar, 2024), fine-tuned from Microsoft's
	# trocr-large-handwritten (Li et al., 2023), its weights, its configuration and its tokenizer in one folder;
	# load_model(:tridis_v2) loads them together (trocr.jl); its languages are those of its corpora, as Torres Aguilar
	# (2025) names them, Spanish as its model card says, which does not say which languages of Spain, its training data the corpora its README lists
	# NDLkotenOCR's recognition model of classical Japanese (github.com/ndl-lab/ndlkotenocr_cli, the National Diet
	# Library, CC BY 4.0), the archive its Dockerfile downloads (model-ver2.zip, of 18 December 2023), of which
	# model_path(:ndlkotenocr) unpacks the network and its tokenizer (trocr.jl)
	:ndlkotenocr_archive => PublishedModel(
		"https://lab.ndl.go.jp/dataset/ndlkotensekiocr/trocr/model-ver2.zip",
		"model-ver2.zip", "7c6fc7bec32f64236ce38f026e36ab8fb741715761142085d4f9e277f339d489",
		"ndlkotenocr", "Japanese", "", ["LLCCL...2023a"], "ndlkotenocr"),
	:tridis_v2_weights => PublishedModel(
		"https://huggingface.co/magistermilitum/tridis_v2_HTR_historical_manuscripts/resolve/a9893de9921ceb5db1845d06ac0a9c704d6f9bb2/model.safetensors",
		"model.safetensors",
		"196c0a4bc191f97255ae6e167aff40d9597d20588fa41f6dbc2ef224687013f1",
		"tridis-v2", "Latin, Old French, Middle High German, Spanish",
		"Alcar-HOME, e-NDP, Himanis, Königsfelden Abbey, CODEA and Monumenta Luxemburgensia, and 400,000 synthetic lines",
		["Tor2024a", "Tor2025a", "LLCCL...2023a"], "tridis-v2"),
	:tridis_v2_config => PublishedModel(
		"https://huggingface.co/magistermilitum/tridis_v2_HTR_historical_manuscripts/resolve/a9893de9921ceb5db1845d06ac0a9c704d6f9bb2/config.json",
		"config.json",
		"870acc728c046e5707ea52d92ebe5b21d85715fdd9aee137e95db54cf7088af3",
		"tridis-v2-config", "", "", String[], "tridis-v2"),
	:tridis_v2_tokenizer => PublishedModel(
		"https://huggingface.co/magistermilitum/tridis_v2_HTR_historical_manuscripts/resolve/a9893de9921ceb5db1845d06ac0a9c704d6f9bb2/tokenizer.json",
		"tokenizer.json",
		"fc50654fa00fc7804256a505b26e110ac2fd7204ac3e72abaecb25d11ab67800",
		"tridis-v2-tokenizer", "", "", String[], "tridis-v2"),
)

# The published recognition models, by the name Seshat prints for them
const MODEL_NAMES = Dict(:catmus_medieval => "CATMuS Medieval 1.6.2", :ppocr_medium => "PP-OCRv6 [Medium]",
	:catmus_print_large => "CATMuS-Print [Large]", :pp_ocrv6_medium_rec => "PP-OCRv6_medium_rec", :tridis_v2 => "TRIDIS v2",
	:ndlkotenocr => "NDLkotenOCR")

# Earlier names of the published models, which still load them
const MODEL_ALIASES = Dict(:blla => :default_segmentation, :kraken_default => :default_segmentation)

"""
	model_folder(model::PublishedModel) -> String

The folder Seshat downloads the published `model` into: a folder of its own, named after it, in the one the environment
variable `SESHAT_MODELS` names, as Pollis names `models/atr` of its Pollis Cabinet, else in the folder `models` of
Seshat's scratch space; made when it is not there.
"""
function model_folder(model::PublishedModel)
	folder = strip(get(ENV, "SESHAT_MODELS", ""))
	# a folder of its own in either: models of several files have files of the same name (model.safetensors, NDLmoji.yaml)
	root = isempty(folder) ? Scratch.@get_scratch!("models") : String(folder)
	mkpath(joinpath(root, model.folder))
end

"""
	model_path(name::Symbol) -> String

The path of the published model `name` (`:catmus_medieval`, `:default_segmentation`, also loaded by its earlier names
`:blla` and `:kraken_default`, `:ppocr_medium`, `:catmus_print_large`, or a file of NDLOCR-Lite, `:ndlocr_lite_30`,
`:ndlocr_lite_50`, `:ndlocr_lite_100` or `:ndlocr_lite_characters`, or `:ndlocr_lite`, the folder of all four; a file
of NDLkotenOCR-Lite, `:ndlkotenocr_lite_layout`, `:ndlkotenocr_lite_recognition` or `:ndlkotenocr_lite_characters`, or
`:ndlkotenocr_lite`, the folder of the last two; a file of PaddlePaddle's PP-OCRv6_medium_rec,
`:pp_ocrv6_medium_rec_weights` or `:pp_ocrv6_medium_rec_characters`, or `:pp_ocrv6_medium_rec`, the folder of both;
a file of PP-OCRv6_medium_det, `:pp_ocrv6_medium_det_weights` or `:pp_ocrv6_medium_det_config`, or
`:pp_ocrv6_medium_det`, the folder of both; a file of PP-DocLayoutV4, `:pp_doclayoutv4_weights`,
`:pp_doclayoutv4_config` or `:pp_doclayoutv4_preprocessor`, or `:pp_doclayoutv4`, the folder of the three; a file of
TRIDIS v2, `:tridis_v2_weights`, `:tridis_v2_config` or `:tridis_v2_tokenizer`, or `:tridis_v2`, the folder of the three;
NDLkotenOCR's archive, `:ndlkotenocr_archive`, or `:ndlkotenocr`, the folder `model-ver2` of its network and tokenizer,
unpacked from it by 7-Zip (`p7zip_jll`, which comes with Julia), the archive then removed)
in its folder (`model_folder`), downloaded the first time it is asked for and
checked against its SHA-256 checksum. A model found in the folder `models` of Seshat's scratch space itself, not in a
folder of its own, is moved into its folder, when its checksum is the model's, rather than downloaded again.
"""
function model_path(name::Symbol)
	name == :ndlocr_lite && return ndlocr_lite_folder()
	name == :ndlkotenocr_lite && return ndlkotenocr_lite_folder()
	name == :pp_doclayoutv4 && return dirname(first([model_path(n) for n in (:pp_doclayoutv4_weights, :pp_doclayoutv4_config, :pp_doclayoutv4_preprocessor)]))
	name == :pp_ocrv6_medium_det && return dirname(first([model_path(n) for n in (:pp_ocrv6_medium_det_weights, :pp_ocrv6_medium_det_config)]))
	name == :pp_ocrv6_medium_rec && return dirname(first([model_path(n) for n in (:pp_ocrv6_medium_rec_weights, :pp_ocrv6_medium_rec_characters)]))
	name == :tridis_v2 && return dirname(first([model_path(n) for n in (:tridis_v2_weights, :tridis_v2_config, :tridis_v2_tokenizer)]))
	name == :ndlkotenocr && return ndlkotenocr_folder()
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

# The files of NDLkotenOCR's archive its recognition model reads: its network and its tokenizer, not the training
# state of its decoder's pretraining nor the preprocessor's tokenizer of Microsoft's TrOCR, which it does not use
const NDLKOTENOCR_FILES = ["model-ver2/kotenseki-trocr-honkoku-ver2/config.json", "model-ver2/kotenseki-trocr-honkoku-ver2/generation_config.json",
	"model-ver2/kotenseki-trocr-honkoku-ver2/pytorch_model.bin", "model-ver2/decoder-roberta-v3/tokenizer.json"]

"""
The folder `model-ver2` of NDLkotenOCR's recognition model, unpacked the first time from its archive (downloaded by
`model_path(:ndlkotenocr_archive)`) by 7-Zip: only the files it reads (`NDLKOTENOCR_FILES`), the archive then removed.
"""
function ndlkotenocr_folder()
	root = model_folder(MODELS[:ndlkotenocr_archive])
	folder = joinpath(root, "model-ver2")
	all(f -> isfile(joinpath(root, f)), NDLKOTENOCR_FILES) && return folder
	archive = model_path(:ndlkotenocr_archive)
	Base.run(pipeline(`$(p7zip_jll.p7zip()) x $(archive) -o$(root) -y $(NDLKOTENOCR_FILES)`; stdout = devnull))
	all(f -> isfile(joinpath(root, f)), NDLKOTENOCR_FILES) || error("7-Zip did not unpack NDLkotenOCR's model from $(archive).")
	rm(archive; force = true)
	folder
end

"""
	load_model(name::Symbol) -> Union{LineRecogniser, PPOCRRecogniser, PARSeqRecogniser, TrOCRRecogniser}

The published recognition model `name`, `:catmus_medieval` or `:catmus_print_large` (a [`LineRecogniser`](@ref)),
`:ppocr_medium` (a [`PPOCRRecogniser`](@ref)), `:pp_ocrv6_medium_rec` (PaddlePaddle's PP-OCRv6_medium_rec, a
`PPOCRRecogniser` that reads as PaddleOCR reads), `:ndlocr_lite` (NDLOCR-Lite's three networks of Japanese, a
[`PARSeqRecogniser`](@ref)) or `:ndlkotenocr_lite` (NDLkotenOCR-Lite's network of classical Japanese, a
`PARSeqRecogniser` that reads as NDLkotenOCR-Lite reads) or `:tridis_v2` (TRIDIS v2, a TrOCR model of medieval
manuscripts, a [`TrOCRRecogniser`](@ref)) or `:ndlkotenocr` (NDLkotenOCR's model of classical Japanese, a
`TrOCRRecogniser` that reads as NDLkotenOCR reads, [`load_ndlkotenocr`](@ref)), downloaded the first time.
"""
load_model(name::Symbol) = load_model(model_path(name))

"""
	load_segmenter(name::Symbol) -> Union{BaselineSegmenter, RTMDetSegmenter, PaddleDetSegmenter, DocLayoutSegmenter}

The published segmentation model `name` (`:default_segmentation`, the default segmentation model, or
`:ndlkotenocr_lite_layout`, NDLkotenOCR-Lite's RTMDet, an [`RTMDetSegmenter`](@ref); or `:pp_ocrv6_medium_det`,
PaddlePaddle's PP-OCRv6_medium_det, a [`PaddleDetSegmenter`](@ref); or `:pp_doclayoutv4`, PaddlePaddle's
PP-DocLayoutV4, which finds regions, not lines, a [`DocLayoutSegmenter`](@ref)), downloaded the first time.
"""
load_segmenter(name::Symbol) = load_segmenter(model_path(name))
