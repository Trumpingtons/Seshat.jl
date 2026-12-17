# The published models Seshat reads by name. Each is an artifact of Seshat's Artifacts.toml, Julia's way of giving a
# package files it does not hold itself: an archive, on the release models-1 of Seshat's GitHub repository, of the
# model's files as they were published, unchanged, with a NOTICE.md of where they come from and of their licence, and
# that licence's text when it asks for it to go with them. Julia installs each once, in the artifacts folder of its depot
# (~/.julia/artifacts), shared by every version of Seshat: the models of a few hundred megabytes with Seshat itself, so
# that they are read without the internet; TRIDIS v2, TrOCR Medieval Base, Gujarati OCR, ru-trocr-1700s, cyrillic-htr-model,
# cyrillic-large-handwritten, NDLkotenOCR, Himanis, NewsEye
# Austrian, CASIA-HWDB2, PaddleOCR-VL-1.8 and the models of tessdata_best but Latin and English the first time they are
# used, or by download_models. The seven largest, TRIDIS v2, PaddleOCR-VL-1.8, TrOCR Medieval Base, Gujarati OCR,
# ru-trocr-1700s, cyrillic-htr-model and cyrillic-large-handwritten,
# have no archive: their
# files are downloaded from where they were published, at the commit MODELS names, checked against their checksums,
# and packed on the computer into the folder of their artifact, of the tree hash its entry in Artifacts.toml gives.
# BiblIA_01, Generic Old Cyrillic, BiblIAlong02, PaddleOCR-VL-1.6-Bangla, crnn-ctc-church-slavonic, CLLG Polytonic Greek Model, Greek Minuscule 9th-12th Century (NFC) and PP-OCRv5 Greek are not artifacts: each is downloaded from where it was published, the first time it is
# used, into Seshat's folder of models (models_folder), and checked against its checksum. Every download from where a
# model was published first prints the model's licence (licence_notice).

"""
A published model: where it was published, its file name and its SHA-256 checksum; and where it comes from, which
its file does not say: its label, the languages and the collection of transcribed lines it was trained on, and the keys
of the works that describe it, in the Pollis library of references; and the artifact it is in, of Seshat's
`Artifacts.toml`, with the other files of the same model.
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
	# BiblIA_01 (Zenodo 10.5281/zenodo.5468286, CC BY-SA 4.0), Daniel Stökl Ben Ezra's general model of medieval Hebrew
	# manuscripts in square script, in Ashkenazi and Sephardi hands and hands written in Italy, trained on the BiblIA
	# dataset (Zenodo 10.5281/zenodo.5167263), whose texts are in Hebrew and Aramaic; no archive, downloaded from its record
	:biblia => PublishedModel(
		"https://zenodo.org/api/records/5468286/files/BiblIA_01.mlmodel/content",
		"BiblIA_01.mlmodel",
		"bb48c481d8c46b41465920482e253dc990163405c584d24700cfb0d9b4ca9147",
		"biblia-01", "Hebrew, Aramaic", "BiblIA", ["SBJLK...2021a"], "biblia"),
	# Generic Old Cyrillic (Zenodo 10.5281/zenodo.7755483, CC BY 2.0 by its record, CC BY-SA 2.0 by its metadata), Achim
	# Rabus, Walker Riggs Thompson and Daniel Stökl Ben Ezra's model of Old Cyrillic in uncial and semi-uncial hands of the
	# 11th to the 16th century, trained on parts of the Great Reading Menology, the Codex Suprasliensis and an 11th-century
	# manuscript of the Catecheses of Cyril of Jerusalem; no archive, downloaded from its record
	:generic_old_cyrillic => PublishedModel(
		"https://zenodo.org/api/records/7755483/files/Cyr02full_best.mlmodel/content",
		"Cyr02full_best.mlmodel",
		"b7f5093da27b559dde74556badc31e5ac9888c4e0075e4700e6f450f2bead690",
		"generic-old-cyrillic", "Old Church Slavonic, Russian Church Slavonic",
		"Great Reading Menology, Codex Suprasliensis, Catecheses of Cyril of Jerusalem", String[], "generic-old-cyrillic"),
	# CLLG Polytonic Greek Model (Recognition) (Zenodo 10.5281/zenodo.23999544, CC BY 4.0), Antonia Karamolegkou, Nicolas
	# Angleraud, Benoît Sagot, Maïna Laurent, David A. Smith, Simon Gabay and Thibault Clérice's model of printed polytonic
	# Greek, with the Latin of translations and apparatus, a network of PP-OCRv6 [Medium] trained on lines of 3,351 books
	# aligned with digital editions; no archive, downloaded from its record
	:cllg_polytonic_greek => PublishedModel(
		"https://zenodo.org/api/records/23999544/files/CLLG%20-%203.safetensors/content",
		"CLLG - 3.safetensors",
		"b845365d5aa26c52359f5a3f68f80d4d69c2c1e4e34f8780a861d6fac6f8514d",
		"cllg-polytonic-greek", "Ancient Greek, Latin", "lines of 3,351 printed books of Greek aligned with digital editions",
		String[], "cllg-polytonic-greek"),
	# Greek Handwritten Text Recognition Model (9th-12th century minuscule), NFC-normalized (Zenodo
	# 10.5281/zenodo.15838142, CC BY-SA 4.0), Annette von Stockhausen's model of Greek minuscule hands of the 9th to the
	# 12th century, which its record calls a preview, built from a dataset of the Patristic Text Archive not yet
	# published; no archive, downloaded from its record
	:greek_minuscule => PublishedModel(
		"https://zenodo.org/api/records/15838142/files/greek_minuscule_s9-12_NFC.mlmodel/content",
		"greek_minuscule_s9-12_NFC.mlmodel",
		"8bd7dbf64350fde6e87aef628e491bdcaa7a4403aafba7b713c40612bf982aef",
		"greek-minuscule", "Ancient Greek", "GreekHTR of the Patristic Text Archive", String[], "greek-minuscule"),
	# OpenITI Printed Arabic (Zenodo 10.5281/zenodo.7050296, CC0 1.0), Benjamin Kiessling's base model of printed Arabic,
	# trained on the Arabic lines of OpenITI's arabic_print_data, about 23,000 in many typefaces, with 600 drawn in Tahoma,
	# fine-tuned from his model of printed Arabic-script text
	:openiti_arabic => PublishedModel(
		"https://zenodo.org/api/records/7050296/files/arabic_best.mlmodel/content",
		"arabic_best.mlmodel",
		"673064a58bde5bb0d5dbbe72c9e4c14cfba97065e8145ea982d64576fe7f89e1",
		"openiti-printed-arabic", "Arabic", "OpenITI arabic_print_data", ["Kie2022a"], "openiti-arabic"),
	# BiblIAlong02, Daniel Stökl Ben Ezra's segmentation model of medieval Hebrew manuscripts, which finds toplines and
	# takes binarised pages, as the repository of Sofer Mahir publishes it (models/, CC BY-NC-SA 4.0 by its README),
	# at its commit 0a16ec6
	:biblialong02 => PublishedModel(
		"https://raw.githubusercontent.com/dstoekl/sofer_mahir/0a16ec61ef40fda900ee6f4e7eba9213808ee393/models/BiblIAlong02_se3_2_tl.mlmodel",
		"BiblIAlong02_se3_2_tl.mlmodel",
		"b8d5cd0da405ab86a202352015da7a306abde6f007deadb9a94f21cd10d86a99",
		"biblialong02", "", "", String[], "biblialong02"),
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
	# devanagari_PP-OCRv5_mobile_rec (huggingface.co/PaddlePaddle/devanagari_PP-OCRv5_mobile_rec_safetensors, PaddlePaddle,
	# Apache 2.0), at the commit 4b1f198, and th_PP-OCRv5_mobile_rec (th_PP-OCRv5_mobile_rec_safetensors), at the commit
	# 4cc4c99, te_PP-OCRv5_mobile_rec, at the commit 1949a6f, ta_PP-OCRv5_mobile_rec, at the commit d1a8d42,
	# korean_PP-OCRv5_mobile_rec, at the commit 6ef525a, and el_PP-OCRv5_mobile_rec, at the commit 0d7a6ed: PaddlePaddle's
	# mobile recognition models of PP-OCRv5 of Devanagari, Thai, Telugu, Tamil, Korean and Greek, each its weights with the
	# names of the Transformers port, its configuration, its characters and PaddleOCR's settings for it (inference.yml,
	# which names it), in one folder; load_model(:ppocrv5_devanagari), load_model(:ppocrv5_thai),
	# load_model(:ppocrv5_telugu), load_model(:ppocrv5_tamil), load_model(:ppocrv5_korean) and load_model(:ppocrv5_greek)
	# load them (ppocrv5.jl), the Greek one not an artifact, downloaded from its repository into Seshat's folder of
	# models; their languages are those PaddleOCR's documentation of its models of text recognition names
	(Symbol("ppocrv5_$(short)_$(part)") => PublishedModel(
		"https://huggingface.co/PaddlePaddle/$(script)_PP-OCRv5_mobile_rec_safetensors/resolve/$(commit)/$(file)", file, sha256,
		part == "weights" ? "ppocrv5-$(short)" : "ppocrv5-$(short)-$(part)", part == "weights" ? languages : "", "", part == "weights" ? ["CSLGZ...2025a"] : String[], "ppocrv5-$(short)")
		for (script, short, commit, languages, files) in (
			("devanagari", "devanagari", "4b1f19893a36d00408b1151460aa1e45afec8903", "Hindi, Sanskrit", (
				("weights", "model.safetensors", "7c27e77aa17d5027d7b2705fda120a63573e01f46139eaa94d04abb0158468f7"),
				("characters", "preprocessor_config.json", "21afdbbf7babfc1033b985b139cfcb43625392d9fe569a1a5ed8b6118c20bf8b"),
				("config", "config.json", "c512021fa79373c2b37df36691644fb8e635b41ae1fe1aab0c1beb9bce146983"),
				("inference", "inference.yml", "abf60c2dd517efd08b024863d5391851886e395c79bc110c35503167cd274fda"))),
			("th", "thai", "4cc4c996b8690bd623683e8d2be06eaf5919584b", "Thai, English", (
				("weights", "model.safetensors", "aead64f31f8772532573ee2452d59050cc6b4902b5d18ba99a2679f3afbf8a23"),
				("characters", "preprocessor_config.json", "661f968f5d6e1128af11040a8d1d8799cac95ec3bb3c03b5779517fbea1c0231"),
				("config", "config.json", "09f418d0a4578706aeeec88e26af006f7caf3ec4c336f98ce68deaee24bea41f"),
				("inference", "inference.yml", "059b9a450e099b7bdd9b4da320a3cf7b38412cb0dd76d60dd32fa44449a22d92"))),
			("te", "telugu", "1949a6f874f1d73559900d0f531847eb7a7b947a", "Telugu", (
				("weights", "model.safetensors", "8981a7984ba6f62f83c19e244cf4123318d777c3d13256d1c20f5b9618f7aa6f"),
				("characters", "preprocessor_config.json", "57c7332a47e36f499013b5d4e6b8a66bfda769f5a6d5c1863789b8a387601303"),
				("config", "config.json", "d3972cc67ae894e280d39e771239d179bb971c4e9861852387821bd2cf2c4f06"),
				("inference", "inference.yml", "d4e85390f3450835add36520b036898e73da5b529ae882db1090a1bbb016dd69"))),
			("ta", "tamil", "d1a8d42f3938fc52e2c88b7ca1b8cb62856820d1", "Tamil", (
				("weights", "model.safetensors", "f4bf5157774957d9cb62686fa56164993d817bcfe2309c2e5587ff79aea6dfb4"),
				("characters", "preprocessor_config.json", "042baad2fa6d537d0e2261be1dce9d1b5141d9c00977cdecbf4a7a706698a1cd"),
				("config", "config.json", "9529c4aa7f67172ffda2328cba42d5c713e10a1af62b11ee975d8a6cd8a2a900"),
				("inference", "inference.yml", "89fdc03776d67b00f08e26dd3acc8e8e1f1c957c0d9cffdf5c9fd0e44fae084c"))),
			("korean", "korean", "6ef525a357645ce46495c7ed1fef622c4e009e7a", "Korean, English", (
				("weights", "model.safetensors", "d636a01a66c6efd9f344865fd43111f8d12098131e4d416c6c7488e1022fb162"),
				("characters", "preprocessor_config.json", "b2ec2b91bcdbe548bee7aae5952921a36377caececf74705280df82dbb637d3d"),
				("config", "config.json", "96481635294a6f65675f454e45367e43e375a559949f7dfddbe5d72cbd343404"),
				("inference", "inference.yml", "75c8335db92fe9dfaa7495417a83ebaa33cc3746326ba3540eb06905a8f58053"))),
			("el", "greek", "0d7a6ed5020d57efffb993b7979328481bb04c3b", "Greek", (
				("weights", "model.safetensors", "4b2d76d32d7b4e7acdd1c9c08bac156a9c2afb4ce9e7c6000c424cca7f116807"),
				("characters", "preprocessor_config.json", "ec36342d540e5130d8b02e07fb420ed7d72059ad0d6657669215df7bce7016b3"),
				("config", "config.json", "b3bc991f5f3df59b7ade54ee6e4bfb9790095b953c099d00335e026f413516ce"),
				("inference", "inference.yml", "268b173b389ced3503396d2bd7f5b189c3213b7b88d67054f2bc95af028c757b"))))
		for (part, file, sha256) in files)...,
	# PP-OCRv5_server_rec (huggingface.co/PaddlePaddle/PP-OCRv5_server_rec_safetensors, PaddlePaddle, Apache 2.0), at the
	# commit 542979d: PaddlePaddle's server recognition model of PP-OCRv5, a backbone of PP-HGNetV2, its weights with the
	# names of the Transformers port, its configuration, its characters and PaddleOCR's settings for it, in one folder;
	# load_model(:pp_ocrv5_server_rec) loads them (ppocrv5.jl); its languages are those PaddleOCR's documentation of its
	# models of text recognition names
	(Symbol("pp_ocrv5_server_rec_$(part)") => PublishedModel(
		"https://huggingface.co/PaddlePaddle/PP-OCRv5_server_rec_safetensors/resolve/542979d7cc3791732bb12af35313a6840952d79f/$(file)",
		file, sha256, part == "weights" ? "pp-ocrv5-server-rec" : "pp-ocrv5-server-rec-$(part)",
		part == "weights" ? "Chinese, English, Japanese" : "", "", part == "weights" ? ["CSLGZ...2025a"] : String[], "pp-ocrv5-server-rec")
		for (part, file, sha256) in (
			("weights", "model.safetensors", "da94c5dd42c88b00c44081942b157bee8eda9ccd0481dbd0af3824f6c241aa91"),
			("characters", "preprocessor_config.json", "2f9968f3f38a6fa0b94fd7342dcdbf3a8a53c20bb9e4ab23820a2170480381bf"),
			("config", "config.json", "6e37472f191320b7da226b924ec282e5c5dbf4ac06f0f5ddf6d466ead60665c4"),
			("inference", "inference.yml", "2c719dba044c4e2228aef8ff92f5f575394d75d24c16de096a33b7cfd902f66d")))...,
	# KoHandOCR (huggingface.co/gaebalja626/KoHandOCR, Apache 2.0), at the commit 246760d: PP-OCRv5_server_rec fine-tuned
	# by gaebalja626 on 1,992,366 lines, Korean handwriting most of them, with PP-OCRv5's Korean characters, in
	# PaddlePaddle's own format: its program (inference.json), its weights (inference.pdiparams) and PaddleOCR's settings
	# for it with its characters (inference.yml), the files of its folder rec, in one folder; load_model(:kohandocr) loads
	# them (paddle_inference.jl); its languages and training lines are those of its model card
	(Symbol("kohandocr_$(part)") => PublishedModel(
		"https://huggingface.co/gaebalja626/KoHandOCR/resolve/246760d4dda0bb98457a76741f3bef8677b5ca19/rec/$(file)",
		file, sha256, part == "weights" ? "kohandocr" : "kohandocr-$(part)", part == "weights" ? "Korean, English" : "",
		part == "weights" ? "AI Hub's Korean handwriting, administrative documents, handwritten formulas and signs; IAM, GNHK; generated and synthetic lines" : "",
		part == "weights" ? ["CSLGZ...2025a"] : String[], "kohandocr")
		for (part, file, sha256) in (
			("weights", "inference.pdiparams", "50eae963fc8d4c1b8818214ef892f06f35f81f00b60e65ae8d1852e1c255d6e5"),
			("program", "inference.json", "25364b509236b61dc13369e416f1098cbfb74420e7da04006aa0b7228bedd3b3"),
			("inference", "inference.yml", "7a08b0a846c0dc442cb2e8948cda43cfbbbcea85f0bc8f1a7607b616bb03753b")))...,
	# korean-handwriting-rec (huggingface.co/Rebeccaaaaaaaa/korean-handwriting-rec, Apache 2.0), at the commit 5daa70e:
	# korean_PP-OCRv5_mobile_rec fine-tuned by VerifiedIdiot on Korean handwritten words, printed words of government
	# forms and handwritten amounts, dates and signs, with PP-OCRv5's Korean characters and two more (₩, 〃), as an ONNX
	# file exported from PyTorch (inference.onnx) and its settings for PaddleOCR with its characters
	# (model/ppocrv5_korean_dict.yml, saved as inference.yml), in one folder; load_model(:korean_handwriting_rec) loads
	# them (ppocrv5_onnx.jl); its language and training data are those of its model card
	(Symbol("korean_handwriting_rec_$(part)") => PublishedModel(
		"https://huggingface.co/Rebeccaaaaaaaa/korean-handwriting-rec/resolve/5daa70e3889a5bc4a6294ca47c584d387d00b654/$(path)",
		file, sha256, part == "weights" ? "korean-handwriting-rec" : "korean-handwriting-rec-$(part)", part == "weights" ? "Korean" : "",
		part == "weights" ? "AI Hub's Korean handwritten words, printed words of government forms and students' handwriting; generated lines of handwritten digits and signs" : "",
		part == "weights" ? ["CSLGZ...2025a"] : String[], "korean-handwriting-rec")
		for (part, path, file, sha256) in (
			("weights", "inference.onnx", "inference.onnx", "30b50029ba534c22ee34b4a250f7cd79b6a74ff1439e6487835520710fbb314b"),
			("inference", "model/ppocrv5_korean_dict.yml", "inference.yml", "65a89ddc425eecb0e5495e6533edbb5531ba52112db80f423624f3a7c9076bee")))...,
	# PP-OCRv6 Medium Cyrillic (huggingface.co/metrika-labs/PP-OCRv6_medium_rec_cyrillic, Metrika Labs, Apache 2.0), at
	# the commit ce58153: PP-OCRv6_medium_rec trained by Metrika Labs on 27 million lines of printed and handwritten
	# Cyrillic, from scans of documents and synthetic images, its handwriting Russian alone, in PaddlePaddle's own format:
	# its program (inference.json), its weights (inference.pdiparams) and PaddleOCR's settings for it with its characters
	# (inference.yml), in one folder; load_model(:ppocrv6_cyrillic) loads them (paddle_inference.jl), its lines prepared on
	# the canvas of its model card (PADDLEOCR_CANVASES); its languages and training data are those of its model card. Its
	# safetensors repository (PP-OCRv6_medium_rec_cyrillic_safetensors, at the commit 960bcce) is not read: some of its
	# tensors hold values no trained network has (weights of 82 million, variances of 6e-45), and its output is NaN
	(Symbol("ppocrv6_cyrillic_$(part)") => PublishedModel(
		"https://huggingface.co/metrika-labs/PP-OCRv6_medium_rec_cyrillic/resolve/ce581531e7a8222ee505f7b77379ce4cfb1ddcb2/$(file)",
		file, sha256, part == "weights" ? "ppocrv6-cyrillic" : "ppocrv6-cyrillic-$(part)",
		part == "weights" ? "Russian, Kazakh, Belarusian, Uzbek, Tajik, Ukrainian, Bulgarian, Serbian, Macedonian, Tatar, Kyrgyz, Mongolian, Bashkir, Ossetian, Chuvash, Chechen, Yakut, Avar" : "",
		part == "weights" ? "27 million lines of printed and handwritten text, from scans of documents and synthetic images; handwriting in Russian only" : "",
		part == "weights" ? ["ZWLZD...2026a"] : String[], "ppocrv6-cyrillic")
		for (part, file, sha256) in (
			("weights", "inference.pdiparams", "b10372a208371b2555144e5c0d7e46334b505c4a7306e3a5e3d1be7f2330c33a"),
			("program", "inference.json", "ac1568f64402bf4bf9f29b02583314d854ec9a4d70ba55200b9234a451c4fa0d"),
			("inference", "inference.yml", "e12f6431b18adab6688549491b4adb99692c8a06b3943955fbed3d4564620628")))...,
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
	# Library, CC BY 4.0), the archive its Dockerfile downloads (model-ver2.zip, of 18 December 2023), of which its
	# artifact holds the network and its tokenizer (NDLKOTENOCR_FILES), which load_model(:ndlkotenocr) reads (trocr.jl)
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
	# TrOCR Medieval Base (huggingface.co/medieval-data/trocr-medieval-base, Medieval Data, MIT), at the commit
	# 2b54c9e of 8 July 2024: a TrOCR model of medieval manuscripts, fine-tuned from Microsoft's trocr-base-handwritten
	# (Li et al., 2023) on CATMuS Medieval, its weights, its configuration and its tokenizer in one folder;
	# load_model(:trocr_medieval_base) loads them together (trocr.jl); its languages those of its model card
	:trocr_medieval_base_weights => PublishedModel(
		"https://huggingface.co/medieval-data/trocr-medieval-base/resolve/2b54c9eba9966d12e7cfe9ac7f033648897d0561/model.safetensors",
		"model.safetensors",
		"ef783a34b2952c18d421ae17688cb70a652b2bb91ac8e5d5d51efff1a7111609",
		"trocr-medieval-base", "Latin, French, Spanish", "CATMuS Medieval", ["LLCCL...2023a", "CPVCC...2024a"], "trocr-medieval-base"),
	:trocr_medieval_base_config => PublishedModel(
		"https://huggingface.co/medieval-data/trocr-medieval-base/resolve/2b54c9eba9966d12e7cfe9ac7f033648897d0561/config.json",
		"config.json",
		"02243e7796e73180172513a4d7ddd061478cb7ee4c82cab2f6f7742d1be52875",
		"trocr-medieval-base-config", "", "", String[], "trocr-medieval-base"),
	:trocr_medieval_base_tokenizer => PublishedModel(
		"https://huggingface.co/medieval-data/trocr-medieval-base/resolve/2b54c9eba9966d12e7cfe9ac7f033648897d0561/tokenizer.json",
		"tokenizer.json",
		"2d31fc02480b93ce1566136435aea2aa2d27c580c49a3341c46d00aea73b7920",
		"trocr-medieval-base-tokenizer", "", "", String[], "trocr-medieval-base"),
	# XLM-RoBERTa (base) (huggingface.co/FacebookAI/xlm-roberta-base, Facebook AI, MIT, the licence of fairseq, where it
	# was published), at the commit e73636d: its tokenizer, 250,002 pieces of a SentencePiece Unigram vocabulary of 100
	# languages, which a new TrOCR model may have (`new_model`'s `tokens = :xlm_roberta`)
	:xlm_roberta_tokenizer => PublishedModel(
		"https://huggingface.co/FacebookAI/xlm-roberta-base/resolve/e73636d4f797dec63c3081bb6ed5c7b0bb3f2089/tokenizer.json",
		"tokenizer.json",
		"a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c",
		"xlm-roberta-base-tokenizer", "", "", String[], "xlm-roberta-base"),
	# Gujarati OCR (huggingface.co/umangchaudhari/gujarati-ocr, GIL AI Department, Apache 2.0), at the commit f9723dd of
	# 16 March 2026: a TrOCR model of printed Gujarati, a ViT encoder of 12 layers and a TrOCR decoder of 12, trained on
	# scanned printed Gujarati documents, its weights, its configuration and its tokenizer in one folder;
	# load_model(:gujarati_ocr) reads with the greedy search of its model card (trocr.jl)
	:gujarati_ocr_weights => PublishedModel(
		"https://huggingface.co/umangchaudhari/gujarati-ocr/resolve/f9723dd904a4104d692476ae4204290f624942c9/model.safetensors",
		"model.safetensors",
		"150bfb00cd8ed9be08e4d475f5597748c53a04007f8f1259c7f1a88916c8c85a",
		"gujarati-ocr", "Gujarati", "", String[], "gujarati-ocr"),
	:gujarati_ocr_config => PublishedModel(
		"https://huggingface.co/umangchaudhari/gujarati-ocr/resolve/f9723dd904a4104d692476ae4204290f624942c9/config.json",
		"config.json",
		"c23a191bc7177864db5bb319abfa18868a862cd3d4ac697fed2c78b01a01c43a",
		"gujarati-ocr-config", "", "", String[], "gujarati-ocr"),
	:gujarati_ocr_tokenizer => PublishedModel(
		"https://huggingface.co/umangchaudhari/gujarati-ocr/resolve/f9723dd904a4104d692476ae4204290f624942c9/tokenizer.json",
		"tokenizer.json",
		"2bb1a22cfbe25b8e5a232b7fc4d7fc5073923b45724a5f813b00811bb6620f66",
		"gujarati-ocr-tokenizer", "", "", String[], "gujarati-ocr"),
	# ru-trocr-1700s (huggingface.co/taiga75/ru-trocr-1700s, Maria Levchenko, MIT), at the commit 375e207 of 31 December
	# 2024: a TrOCR model of Russian printed in the civil type of the 18th century, with its letters ѣ, і, ѳ and ѵ,
	# fine-tuned from raxtemur's trocr-base-ru on 18th-century books of the National Library of Russia, its weights, its
	# configuration and its tokenizer in one folder; load_model(:ru_trocr_1700s) reads with the beam search of its
	# generation configuration (trocr.jl)
	:ru_trocr_1700s_weights => PublishedModel(
		"https://huggingface.co/taiga75/ru-trocr-1700s/resolve/375e207a6fecc871b47dbe62c73f4fb7fe6bd85e/model.safetensors",
		"model.safetensors",
		"52176226bbe849befe48a03f5111332fd6d12de50186084c02796d7dbe1bd0bd",
		"ru-trocr-1700s", "Russian", "18th-century Russian books printed in civil type, from the National Library of Russia",
		["LLCCL...2023a"], "ru-trocr-1700s"),
	:ru_trocr_1700s_config => PublishedModel(
		"https://huggingface.co/taiga75/ru-trocr-1700s/resolve/375e207a6fecc871b47dbe62c73f4fb7fe6bd85e/config.json",
		"config.json",
		"ede211f4946edf5e776a5edcdd482b3a5517b8ea08866082cec671c4c258482f",
		"ru-trocr-1700s-config", "", "", String[], "ru-trocr-1700s"),
	:ru_trocr_1700s_tokenizer => PublishedModel(
		"https://huggingface.co/taiga75/ru-trocr-1700s/resolve/375e207a6fecc871b47dbe62c73f4fb7fe6bd85e/tokenizer.json",
		"tokenizer.json",
		"76875c73585f5ec48386c5b75680bfc0ccf3c93c2939d4a25b7018d57c7f5881",
		"ru-trocr-1700s-tokenizer", "", "", String[], "ru-trocr-1700s"),
	# cyrillic-htr-model (huggingface.co/Kansallisarkisto/cyrillic-htr-model, the National Archives of Finland, Apache 2.0),
	# at the commit 0a43f33 of 18 June 2025: a TrOCR model of Russian handwriting of the 17th to the 20th century,
	# fine-tuned from Microsoft's trocr-large-handwritten on 740 pages, with 71 Cyrillic letters and signs added to
	# RoBERTa's tokens, among them ѣ and і; its weights in PyTorch's format, its configuration and its tokenizer (in the
	# folder processor of its repository) in one folder; load_model(:cyrillic_htr) reads with the beam search of its
	# generation configuration (trocr.jl)
	:cyrillic_htr_weights => PublishedModel(
		"https://huggingface.co/Kansallisarkisto/cyrillic-htr-model/resolve/0a43f3356a33f9a88d10a91047bc75f73354cd13/pytorch_model.bin",
		"pytorch_model.bin",
		"72daef5445ae1588d320793dc00b2a14f7f7f4ea1852e75820343629166af58e",
		"cyrillic-htr-model", "Russian", "740 pages of Russian handwriting of the 17th to the 20th century, more than 30,000 lines",
		["LLCCL...2023a"], "cyrillic-htr-model"),
	:cyrillic_htr_config => PublishedModel(
		"https://huggingface.co/Kansallisarkisto/cyrillic-htr-model/resolve/0a43f3356a33f9a88d10a91047bc75f73354cd13/config.json",
		"config.json",
		"b876021bf606f77ad60f1fbe8decf10f83b98be48cef50184f201cada37663a6",
		"cyrillic-htr-model-config", "", "", String[], "cyrillic-htr-model"),
	:cyrillic_htr_tokenizer => PublishedModel(
		"https://huggingface.co/Kansallisarkisto/cyrillic-htr-model/resolve/0a43f3356a33f9a88d10a91047bc75f73354cd13/processor/tokenizer.json",
		"tokenizer.json",
		"c96c6b8e6de7ee6c2f53ab49eb392d7cca8466f7108a50e49ffcee440a30142f",
		"cyrillic-htr-model-tokenizer", "", "", String[], "cyrillic-htr-model"),
	# cyrillic-large-handwritten (huggingface.co/Kansallisarkisto/cyrillic-large-handwritten, the National Archives of
	# Finland, Apache 2.0), at the commit e2f188d: a model of Russian handwriting of a DINOv2 encoder, which reads a line
	# scaled to 182 by 1022 pixels, and a RoBERTa decoder of RoBERTa's tokens, fine-tuned from cyrillic-large-stage1 on
	# 121,956 lines of the National Archives of Estonia, Finland and Latvia; its weights, its configuration, its
	# tokenizer and its image processor in one folder; load_model(:cyrillic_large) reads with the greedy search of its
	# generation configuration (trocr.jl)
	:cyrillic_large_weights => PublishedModel(
		"https://huggingface.co/Kansallisarkisto/cyrillic-large-handwritten/resolve/e2f188dd4269b51fd3b4f0dfaccd0d2e39fd103f/model.safetensors",
		"model.safetensors",
		"b90967859aaad80491df4001209adf9a269ca1744a9134c20f3e0182e453da67",
		"cyrillic-large-handwritten", "Russian", "121,956 lines of handwriting, mostly Russian, of the National Archives of Estonia, Finland and Latvia", ["LLCCL...2023a"], "cyrillic-large-handwritten"),
	:cyrillic_large_config => PublishedModel(
		"https://huggingface.co/Kansallisarkisto/cyrillic-large-handwritten/resolve/e2f188dd4269b51fd3b4f0dfaccd0d2e39fd103f/config.json",
		"config.json",
		"423e2ff29340bf603fe1f6ee8bc5edebf66b199005b7c6c10f1965bc715657cf",
		"cyrillic-large-handwritten-config", "", "", String[], "cyrillic-large-handwritten"),
	:cyrillic_large_tokenizer => PublishedModel(
		"https://huggingface.co/Kansallisarkisto/cyrillic-large-handwritten/resolve/e2f188dd4269b51fd3b4f0dfaccd0d2e39fd103f/tokenizer.json",
		"tokenizer.json",
		"fc772d6bde5b6d1867ddd610537734dfb389cad414f812b712085c5c1f536ea7",
		"cyrillic-large-handwritten-tokenizer", "", "", String[], "cyrillic-large-handwritten"),
	:cyrillic_large_processor => PublishedModel(
		"https://huggingface.co/Kansallisarkisto/cyrillic-large-handwritten/resolve/e2f188dd4269b51fd3b4f0dfaccd0d2e39fd103f/processor_config.json",
		"processor_config.json",
		"2579d97d47976cadb63054fe64671008b6979e8f91f9f985eb9e282c29a2ed0b",
		"cyrillic-large-handwritten-processor", "", "", String[], "cyrillic-large-handwritten"),
	# PaddleOCR-VL-1.8 (huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8, PaddlePaddle, Apache 2.0), at the commit 104b2c0 of
	# 8 December 2026: a vision-language model of documents (Cui et al., 2026), a vision encoder of SigLIP's design and
	# the decoder ERNIE-4.5 0.3B, its weights in bfloat16, its configuration and its tokenizer in one folder;
	# load_model(:paddleocr_vl) loads them together (paddleocrvl.jl); its languages those of its model card
	:paddleocr_vl_weights => PublishedModel(
		"https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8/resolve/104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5/model.safetensors",
		"model.safetensors",
		"f81de9c1db9fa5efcc0e7b330ae139303293706c071bbaeea2b0e8cd21c66b61",
		"paddleocr-vl-1.8", "English, Chinese, multilingual", "", ["CLZWZ...2026a"], "paddleocr-vl-1.8"),
	:paddleocr_vl_config => PublishedModel(
		"https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8/resolve/104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5/config.json",
		"config.json",
		"7dc0128ff592e66934f0894d894fef61a960a9446995801ff98c895b77c0c7f3",
		"paddleocr-vl-1.8-config", "", "", String[], "paddleocr-vl-1.8"),
	:paddleocr_vl_tokenizer => PublishedModel(
		"https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8/resolve/104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5/tokenizer.json",
		"tokenizer.json",
		"c8a215a59183d0d0781adc33bacd3ce6162716f7fd568fb30234a74d69803a7d",
		"paddleocr-vl-1.8-tokenizer", "", "", String[], "paddleocr-vl-1.8"),
	# PaddleOCR-VL-1.6-Bangla (huggingface.co/hasanmdsadadul/PaddleOCR-VL-1.6-Bangla, CC BY-SA 4.0), at the commit
	# 1429249: PaddleOCR-VL-1.6 fine-tuned for printed Bangla and English documents with a LoRA adapter of its decoder,
	# published merged into its weights, as PaddlePaddle publishes PaddleOCR-VL (bfloat16 weights, configuration and
	# tokenizer, those of PaddleOCR-VL-1.8), trained on synthetic documents and the public datasets its model card lists;
	# load_model(:paddleocr_vl_bangla) loads them together (paddleocrvl.jl); no archive, downloaded from its repository
	# into Seshat's folder of models
	:paddleocr_vl_bangla_weights => PublishedModel(
		"https://huggingface.co/hasanmdsadadul/PaddleOCR-VL-1.6-Bangla/resolve/1429249a4aff1455812af052e58701cf2462684c/model.safetensors",
		"model.safetensors",
		"aa001a6c7f8de7be6190c837eaa325993e230ee0a3e9d00a074cbc803e0161ed",
		"paddleocr-vl-1.6-bangla", "Bengali, English",
		"Synthetic documents, bengali-ocr-synthetic, Synthetic Printed Words for Bangla OCR, BN-HTRd, OCR-Bench1000-Bengali, Bangla Wikisource, IIIT Mozhi v0.5",
		String[], "paddleocr-vl-bangla"),
	:paddleocr_vl_bangla_config => PublishedModel(
		"https://huggingface.co/hasanmdsadadul/PaddleOCR-VL-1.6-Bangla/resolve/1429249a4aff1455812af052e58701cf2462684c/config.json",
		"config.json",
		"ce7f4565f8b1db78532ad5d1b9ebe55c2139d49bd4cb04778b580a08a598f171",
		"paddleocr-vl-1.6-bangla-config", "", "", String[], "paddleocr-vl-bangla"),
	:paddleocr_vl_bangla_tokenizer => PublishedModel(
		"https://huggingface.co/hasanmdsadadul/PaddleOCR-VL-1.6-Bangla/resolve/1429249a4aff1455812af052e58701cf2462684c/tokenizer.json",
		"tokenizer.json",
		"c8a215a59183d0d0781adc33bacd3ce6162716f7fd568fb30234a74d69803a7d",
		"paddleocr-vl-1.6-bangla-tokenizer", "", "", String[], "paddleocr-vl-bangla"),
	# crnn-ctc-church-slavonic (huggingface.co/achimrabus/crnn-ctc-church-slavonic, Apache 2.0), at the commit 2b253a8:
	# Achim Rabus's CRNN of Church Slavonic manuscripts, PyLaia's network in his own PyTorch, its weights (best_model.pt),
	# its characters (symbols.txt) and its settings (model_config.json), trained on the lines of Transkribus's model of
	# Church Slavonic handwriting of the QuantiSlav project, from the four sources its model card lists;
	# load_model(:crnn_church_slavonic) loads them together (crnn.jl); no archive, downloaded from its repository into
	# Seshat's folder of models
	:crnn_church_slavonic_weights => PublishedModel(
		"https://huggingface.co/achimrabus/crnn-ctc-church-slavonic/resolve/2b253a83840eba1948e750b246d60991d3a15285/best_model.pt",
		"best_model.pt",
		"929feb8ae61fda9b411c2d5a2d7c00fd8e0ef8f3889a45d4a57d5ea46aeeb091",
		"crnn-ctc-church-slavonic", "Church Slavonic",
		"Codex Suprasliensis, Catecheses of Cyril of Jerusalem, Methodius of Olympus's Symposion, Velikie Minei Četʹi",
		String[], "crnn-church-slavonic"),
	:crnn_church_slavonic_symbols => PublishedModel(
		"https://huggingface.co/achimrabus/crnn-ctc-church-slavonic/resolve/2b253a83840eba1948e750b246d60991d3a15285/symbols.txt",
		"symbols.txt",
		"d054ba8f912e8922a2adf4a0133aa181db036af38803984b7ef3f198d48881f0",
		"crnn-ctc-church-slavonic-symbols", "", "", String[], "crnn-church-slavonic"),
	:crnn_church_slavonic_config => PublishedModel(
		"https://huggingface.co/achimrabus/crnn-ctc-church-slavonic/resolve/2b253a83840eba1948e750b246d60991d3a15285/model_config.json",
		"model_config.json",
		"6462b033e6aa46377940ba752fe5cbfcccf76463447824b0c6382217bd527a41",
		"crnn-ctc-church-slavonic-config", "", "", String[], "crnn-church-slavonic"),
	# Himanis (huggingface.co/Teklia/pylaia-himanis, Teklia, MIT), at the commit 6842cd0 of 10 September 2024: a PyLaia
	# model of medieval manuscripts in French and Latin, trained on Himanis and HOME-Alcar, its network (model,
	# weights.ckpt), its characters (syms.txt) and its language model of characters, six-grams in the ARPA format from
	# the text of Himanis's training lines, with the tokens and lexicon PyLaia's decoder takes it with, in one folder;
	# HOME-Alcar (huggingface.co/Teklia/pylaia-home-alcar, at the commit 6eb4072) publishes the same network, its
	# weights.ckpt of the same SHA-256, with a language model of HOME-Alcar's text, kept in the folder home-alcar.
	# load_model(:himanis) loads the folder (pylaia.jl); its languages those of its model card
	:himanis_model => PublishedModel(
		"https://huggingface.co/Teklia/pylaia-himanis/resolve/6842cd05c0567d221803cd9c043a11ceba76077f/model",
		"model",
		"e440353b46d736f2d6ebcd5fc577bbf2e6eec0931f2c215483eb73e6c94451b0",
		"pylaia-himanis", "French, Latin", "Himanis, HOME-Alcar", ["Pui2017a"], "pylaia-himanis"),
	:himanis_weights => PublishedModel(
		"https://huggingface.co/Teklia/pylaia-himanis/resolve/6842cd05c0567d221803cd9c043a11ceba76077f/weights.ckpt",
		"weights.ckpt",
		"d11c5c5b6b01a8a45ab48f5433e6f86a5266b8c55fc82c68ac05cd3fe2f9c2a7",
		"pylaia-himanis-weights", "", "", String[], "pylaia-himanis"),
	:himanis_characters => PublishedModel(
		"https://huggingface.co/Teklia/pylaia-himanis/resolve/6842cd05c0567d221803cd9c043a11ceba76077f/syms.txt",
		"syms.txt",
		"3c00fdb401470a6c76a5c6aee664f5e16a73ddd9c7437497a0825644126ca5b5",
		"pylaia-himanis-characters", "", "", String[], "pylaia-himanis"),
	:himanis_language_model => PublishedModel(
		"https://huggingface.co/Teklia/pylaia-himanis/resolve/6842cd05c0567d221803cd9c043a11ceba76077f/language_model.arpa.gz",
		"language_model.arpa.gz",
		"1b13e7e6745d8d8288edb133ba606857c0ad7f2f126abed599ffd2cadc2b285a",
		"pylaia-himanis-language-model", "", "", String[], "pylaia-himanis"),
	:himanis_tokens => PublishedModel(
		"https://huggingface.co/Teklia/pylaia-himanis/resolve/6842cd05c0567d221803cd9c043a11ceba76077f/tokens.txt",
		"tokens.txt",
		"efac6cf81a9962363fdcef56c10dcc2c1964952d4c08ee77171a48615f6db68d",
		"pylaia-himanis-tokens", "", "", String[], "pylaia-himanis"),
	:himanis_lexicon => PublishedModel(
		"https://huggingface.co/Teklia/pylaia-himanis/resolve/6842cd05c0567d221803cd9c043a11ceba76077f/lexicon.txt",
		"lexicon.txt",
		"47514aa7b38d89c7aa2fbed87779ce010487f162392e5097994441357dc11e28",
		"pylaia-himanis-lexicon", "", "", String[], "pylaia-himanis"),
	:home_alcar_language_model => PublishedModel(
		"https://huggingface.co/Teklia/pylaia-home-alcar/resolve/6eb4072a2251b5c1dcce6641afe51b8c351fff86/language_model.arpa.gz",
		"home-alcar/language_model.arpa.gz",
		"b025c7b810bf208f4efed66a87cdff5dda9cfd6f1c2a128f69df337ab7ca7db4",
		"pylaia-home-alcar-language-model", "", "", String[], "pylaia-himanis"),
	# NewsEye Austrian (huggingface.co/Teklia/pylaia-newseye-austrian, Teklia, MIT), at the commit 5361aa7 of 10 September
	# 2024: a PyLaia model of Austrian newspapers of the 19th century in Austrian German, printed in Fraktur, trained on the
	# NewsEye / READ OCR training dataset from Austrian Newspapers (Zenodo 10.5281/zenodo.3387369), its network (model,
	# weights.ckpt) and its characters (syms.txt), in one folder; its card gives results with a language model of
	# characters it does not publish. load_model(:newseye_austrian) loads the folder (pylaia.jl)
	:newseye_austrian_model => PublishedModel(
		"https://huggingface.co/Teklia/pylaia-newseye-austrian/resolve/5361aa77db34d23cb23b27194c7c095f01f5ea54/model",
		"model",
		"2b24e8f0cc0cd0a6c4bbc7dadd403c9038ba9514ce4fe84b49da8108a3e26221",
		"pylaia-newseye-austrian", "Austrian German", "NewsEye / READ OCR training dataset from Austrian Newspapers", ["TSGBA...2024a", "MH2019a"], "pylaia-newseye-austrian"),
	:newseye_austrian_weights => PublishedModel(
		"https://huggingface.co/Teklia/pylaia-newseye-austrian/resolve/5361aa77db34d23cb23b27194c7c095f01f5ea54/weights.ckpt",
		"weights.ckpt",
		"263563dfd71bce1b6e42156a8f9b70dc09795f585a28c4d098d17952f4b76225",
		"pylaia-newseye-austrian-weights", "", "", String[], "pylaia-newseye-austrian"),
	:newseye_austrian_characters => PublishedModel(
		"https://huggingface.co/Teklia/pylaia-newseye-austrian/resolve/5361aa77db34d23cb23b27194c7c095f01f5ea54/syms.txt",
		"syms.txt",
		"4be2ed2b22391f004b0f1b2763b5b7f6caa31d8881f598cdd018c9cb23f79ef8",
		"pylaia-newseye-austrian-characters", "", "", String[], "pylaia-newseye-austrian"),
	# NewsEye Austrian's language model of characters, which Teklia gives results with but has not published: six-grams
	# Seshat estimated (CharacterLanguageModel(texts; order = 6)) from the text of the 51,588 training lines of
	# Teklia/NewsEye-Austrian-line, published by Seshat on its release models-1, in NewsEye Austrian's folder
	:newseye_austrian_language_model => PublishedModel(
		"https://github.com/Trumpingtons/Seshat.jl/releases/download/models-1/newseye-austrian-language-model.arpa",
		"language_model.arpa",
		"2980ea712ca6a7db25e0b21493f487e47b4d4365ca3053aedda9f426d3b587b0",
		"pylaia-newseye-austrian-language-model", "", "", String[], "pylaia-newseye-austrian"),
	# CASIA-HWDB2 (huggingface.co/Teklia/pylaia-casia-hwdb2, Teklia, MIT), at the commit 96011bc of 10 September 2024: a
	# PyLaia model of modern Chinese handwriting, trained on CASIA-HWDB2, its network (model, weights.ckpt), its
	# characters (syms.txt) and its language model of characters, six-grams in the ARPA format from the text of its
	# training lines, with the tokens and lexicon PyLaia's decoder takes it with, in one folder. Its network pools the
	# height of a line (avgpool-16) and reads lines of any height, trained on lines of 128 rows, at which
	# load_model(:casia_hwdb2) loads the folder (pylaia.jl)
	:casia_hwdb2_model => PublishedModel(
		"https://huggingface.co/Teklia/pylaia-casia-hwdb2/resolve/96011bc249ad374b1e3877638ffbc934ad6f73aa/model",
		"model",
		"864bc7895acf06172841db8c4b4260191e02c4c8f08405e3761773eeed7c7f47",
		"pylaia-casia-hwdb2", "Chinese", "CASIA-HWDB2", ["TSGBA...2024a", "LYWW2013a"], "pylaia-casia-hwdb2"),
	:casia_hwdb2_weights => PublishedModel(
		"https://huggingface.co/Teklia/pylaia-casia-hwdb2/resolve/96011bc249ad374b1e3877638ffbc934ad6f73aa/weights.ckpt",
		"weights.ckpt",
		"8dd0dc7e9d4a81a8fb46000d04e37b9f24ad7eafa63dda92ee105e5b649b0e03",
		"pylaia-casia-hwdb2-weights", "", "", String[], "pylaia-casia-hwdb2"),
	:casia_hwdb2_characters => PublishedModel(
		"https://huggingface.co/Teklia/pylaia-casia-hwdb2/resolve/96011bc249ad374b1e3877638ffbc934ad6f73aa/syms.txt",
		"syms.txt",
		"ed6a5563b6ab43524c1e0660af06fa040516c092054cf12c585eb8c3c099b010",
		"pylaia-casia-hwdb2-characters", "", "", String[], "pylaia-casia-hwdb2"),
	:casia_hwdb2_language_model => PublishedModel(
		"https://huggingface.co/Teklia/pylaia-casia-hwdb2/resolve/96011bc249ad374b1e3877638ffbc934ad6f73aa/language_model.arpa.gz",
		"language_model.arpa.gz",
		"a9d8f848f20e6b0d40968d0b1dd709074480990f54ba90b7cd84bedb524bd555",
		"pylaia-casia-hwdb2-language-model", "", "", String[], "pylaia-casia-hwdb2"),
	:casia_hwdb2_tokens => PublishedModel(
		"https://huggingface.co/Teklia/pylaia-casia-hwdb2/resolve/96011bc249ad374b1e3877638ffbc934ad6f73aa/tokens.txt",
		"tokens.txt",
		"19326574331939209276cc2d203c38a6f153cb91081a782751a2b5bd00b506da",
		"pylaia-casia-hwdb2-tokens", "", "", String[], "pylaia-casia-hwdb2"),
	:casia_hwdb2_lexicon => PublishedModel(
		"https://huggingface.co/Teklia/pylaia-casia-hwdb2/resolve/96011bc249ad374b1e3877638ffbc934ad6f73aa/lexicon.txt",
		"lexicon.txt",
		"69230cf6db19ecf2da1fdbd4175f993ab4096c5733f3b4b07160c9172b16b34c",
		"pylaia-casia-hwdb2-lexicon", "", "", String[], "pylaia-casia-hwdb2"),
)

# The published recognition models, by the name Seshat prints for them
const MODEL_NAMES = Dict(:catmus_medieval => "CATMuS Medieval 1.6.2", :ppocr_medium => "PP-OCRv6 [Medium]",
	:catmus_print_large => "CATMuS-Print [Large]", :pp_ocrv6_medium_rec => "PP-OCRv6_medium_rec", :tridis_v2 => "TRIDIS v2",
	:ndlkotenocr => "NDLkotenOCR", :trocr_medieval_base => "TrOCR Medieval Base", :himanis => "Himanis",
	:newseye_austrian => "NewsEye Austrian", :casia_hwdb2 => "CASIA-HWDB2", :paddleocr_vl => "PaddleOCR-VL-1.8",
	:paddleocr_vl_bangla => "PaddleOCR-VL-1.6-Bangla", :gujarati_ocr => "Gujarati OCR", :ru_trocr_1700s => "ru-trocr-1700s", :cyrillic_htr => "cyrillic-htr-model", :cyrillic_large => "cyrillic-large-handwritten", :biblia => "BiblIA_01", :generic_old_cyrillic => "Generic Old Cyrillic", :crnn_church_slavonic => "crnn-ctc-church-slavonic",
	:openiti_arabic => "OpenITI Printed Arabic", :ppocrv5_devanagari => "PP-OCRv5 Devanagari",
	:ppocrv5_thai => "PP-OCRv5 Thai", :ppocrv5_telugu => "PP-OCRv5 Telugu", :ppocrv5_tamil => "PP-OCRv5 Tamil",
	:pp_ocrv5_server_rec => "PP-OCRv5_server_rec", :kohandocr => "KoHandOCR", :ppocrv5_korean => "PP-OCRv5 Korean",
	:korean_handwriting_rec => "korean-handwriting-rec", :ppocrv6_cyrillic => "PP-OCRv6 Medium Cyrillic",
	:ppocrv5_greek => "PP-OCRv5 Greek", :cllg_polytonic_greek => "CLLG Polytonic Greek Model",
	:greek_minuscule => "Greek Minuscule 9th-12th Century (NFC)")

# Earlier names of the published models, which still load them
# and the other names of a model: HOME-Alcar, Teklia's same network as Himanis
const MODEL_ALIASES = Dict(:blla => :default_segmentation, :kraken_default => :default_segmentation, :home_alcar => :himanis)

# The files of NDLkotenOCR's archive its recognition model reads, which its artifact holds: its network and its
# tokenizer, not the training state of its decoder's pretraining nor the preprocessor's tokenizer of Microsoft's TrOCR,
# which it does not use
const NDLKOTENOCR_FILES = ["model-ver2/kotenseki-trocr-honkoku-ver2/config.json", "model-ver2/kotenseki-trocr-honkoku-ver2/generation_config.json",
	"model-ver2/kotenseki-trocr-honkoku-ver2/pytorch_model.bin", "model-ver2/decoder-roberta-v3/tokenizer.json"]

# Seshat's artifacts, the archives of its models
const ARTIFACTS_TOML = joinpath(dirname(@__DIR__), "Artifacts.toml")

# The published models of several files, by the names Seshat loads them by, and their artifacts
const MODEL_FOLDERS = Dict(:ndlocr_lite => "ndlocr-lite", :ndlkotenocr_lite => "ndlkotenocr-lite", :pp_doclayoutv4 => "pp-doclayoutv4",
	:pp_ocrv6_medium_det => "pp-ocrv6-medium-det", :pp_ocrv6_medium_rec => "pp-ocrv6-medium-rec", :tridis_v2 => "tridis-v2",
	:ndlkotenocr => "ndlkotenocr", :trocr_medieval_base => "trocr-medieval-base",
	:gujarati_ocr => "gujarati-ocr", :ru_trocr_1700s => "ru-trocr-1700s", :cyrillic_htr => "cyrillic-htr-model", :cyrillic_large => "cyrillic-large-handwritten", :himanis => "pylaia-himanis",
	:newseye_austrian => "pylaia-newseye-austrian", :casia_hwdb2 => "pylaia-casia-hwdb2",
	:paddleocr_vl => "paddleocr-vl-1.8", :paddleocr_vl_bangla => "paddleocr-vl-bangla", :ppocrv5_devanagari => "ppocrv5-devanagari",
	:ppocrv5_thai => "ppocrv5-thai", :ppocrv5_telugu => "ppocrv5-telugu", :ppocrv5_tamil => "ppocrv5-tamil",
	:pp_ocrv5_server_rec => "pp-ocrv5-server-rec", :kohandocr => "kohandocr", :ppocrv5_korean => "ppocrv5-korean",
	:korean_handwriting_rec => "korean-handwriting-rec", :ppocrv6_cyrillic => "ppocrv6-cyrillic",
	:crnn_church_slavonic => "crnn-church-slavonic", :ppocrv5_greek => "ppocrv5-greek")

# The licences of the models: where each is written, and the file of Seshat's LICENSES of its text, for those that ask
# for their text to go with the files (Apache 2.0, MIT); CC BY 4.0, CC BY-SA 4.0 and CC BY-NC-SA 4.0 ask for a link to it
const MODEL_LICENCES = Dict("CC BY 4.0" => ("https://creativecommons.org/licenses/by/4.0/", nothing),
	"CC BY 2.0" => ("https://creativecommons.org/licenses/by/2.0/", nothing),
	"CC BY-SA 4.0" => ("https://creativecommons.org/licenses/by-sa/4.0/", nothing),
	"CC BY-NC-SA 4.0" => ("https://creativecommons.org/licenses/by-nc-sa/4.0/", nothing),
	"CC0 1.0" => ("https://creativecommons.org/publicdomain/zero/1.0/", nothing),
	"Apache 2.0" => ("https://www.apache.org/licenses/LICENSE-2.0", "Apache-2.0.txt"),
	"MIT" => ("https://opensource.org/license/mit", "TRIDIS-MIT.txt"))

# The text of the licence of an artifact whose copyright is another's than that of MODEL_LICENCES' text
const ARTIFACT_LICENCE_TEXTS = Dict("trocr-medieval-base" => "TrOCR-Medieval-MIT.txt", "ru-trocr-1700s" => "ru-trocr-1700s-MIT.txt",
	"xlm-roberta-base" => "XLM-RoBERTa-MIT.txt",
	"pylaia-himanis" => "Teklia-PyLaia-MIT.txt",
	"pylaia-newseye-austrian" => "Teklia-PyLaia-MIT.txt", "pylaia-casia-hwdb2" => "Teklia-PyLaia-MIT.txt")

# The address of the licence of the artifact `name`, and the file of Seshat's LICENSES of its text, or nothing
function artifact_licence(name::AbstractString)
	address, text = MODEL_LICENCES[last(artifact_description(name))]
	address, get(ARTIFACT_LICENCE_TEXTS, name, text)
end

# What each artifact holds, for its NOTICE.md, and its licence, as the comments of MODELS name them
const MODEL_ARTIFACTS = Dict(
	"catmus-medieval-1.6.2" => ("CATMuS Medieval 1.6.2", "CC BY 4.0"),
	"kiessling-2020" => ("Kraken's default segmentation model, blla.mlmodel, as Kraken 7.2 ships it", "Apache 2.0"),
	"pp-ocrv6-medium" => ("PP-OCRv6 [Medium]", "Apache 2.0"),
	"catmus-print-large" => ("CATMuS-Print [Large]", "CC BY 4.0"),
	"biblia" => ("BiblIA_01, Daniel Stökl Ben Ezra's general model of medieval Hebrew manuscripts", "CC BY-SA 4.0"),
	"generic-old-cyrillic" => ("Generic Old Cyrillic, Achim Rabus, Walker Riggs Thompson and Daniel Stökl Ben Ezra's model of Old Cyrillic uncial and semi-uncial hands", "CC BY 2.0"),
	"crnn-church-slavonic" => ("crnn-ctc-church-slavonic, Achim Rabus's CRNN of Church Slavonic manuscripts", "Apache 2.0"),
	"cllg-polytonic-greek" => ("CLLG Polytonic Greek Model, a model of printed polytonic Greek by Antonia Karamolegkou, Thibault Clérice and their co-authors", "CC BY 4.0"),
	"greek-minuscule" => ("Annette von Stockhausen's model of Greek minuscule hands of the 9th to the 12th century, NFC-normalized", "CC BY-SA 4.0"),
	"biblialong02" => ("BiblIAlong02, Daniel Stökl Ben Ezra's segmentation model of medieval Hebrew manuscripts, " *
		"from the repository of Sofer Mahir, for non-commercial use only", "CC BY-NC-SA 4.0"),
	"openiti-arabic" => ("OpenITI Printed Arabic, Benjamin Kiessling's base model of printed Arabic", "CC0 1.0"),
	"ndlocr-lite" => ("NDLOCR-Lite 2, by the National Diet Library: its three PARSeq networks and its characters", "CC BY 4.0"),
	"ndlkotenocr-lite-layout" => ("NDLkotenOCR-Lite's RTMDet network, by the National Diet Library", "CC BY 4.0"),
	"ndlkotenocr-lite" => ("NDLkotenOCR-Lite's PARSeq network and its characters, by the National Diet Library", "CC BY 4.0"),
	"pp-ocrv6-medium-rec" => ("PaddlePaddle's PP-OCRv6_medium_rec", "Apache 2.0"),
	"pp-ocrv6-medium-det" => ("PaddlePaddle's PP-OCRv6_medium_det", "Apache 2.0"),
	"ppocrv5-devanagari" => ("PaddlePaddle's devanagari_PP-OCRv5_mobile_rec", "Apache 2.0"),
	"ppocrv5-thai" => ("PaddlePaddle's th_PP-OCRv5_mobile_rec", "Apache 2.0"),
	"ppocrv5-telugu" => ("PaddlePaddle's te_PP-OCRv5_mobile_rec", "Apache 2.0"),
	"ppocrv5-tamil" => ("PaddlePaddle's ta_PP-OCRv5_mobile_rec", "Apache 2.0"),
	"pp-ocrv5-server-rec" => ("PaddlePaddle's PP-OCRv5_server_rec", "Apache 2.0"),
	"kohandocr" => ("KoHandOCR, PaddlePaddle's PP-OCRv5_server_rec fine-tuned by gaebalja626 for Korean handwriting", "Apache 2.0"),
	"ppocrv5-korean" => ("PaddlePaddle's korean_PP-OCRv5_mobile_rec", "Apache 2.0"),
	"ppocrv5-greek" => ("PaddlePaddle's el_PP-OCRv5_mobile_rec", "Apache 2.0"),
	"korean-handwriting-rec" => ("korean-handwriting-rec, PaddlePaddle's korean_PP-OCRv5_mobile_rec fine-tuned by VerifiedIdiot for Korean handwriting", "Apache 2.0"),
	"ppocrv6-cyrillic" => ("PP-OCRv6 Medium Cyrillic, PaddlePaddle's PP-OCRv6_medium_rec trained by Metrika Labs for Cyrillic", "Apache 2.0"),
	"pp-doclayoutv4" => ("PaddlePaddle's PP-DocLayoutV4", "Apache 2.0"),
	"paddleocr-vl-1.8" => ("PaddlePaddle's PaddleOCR-VL-1.8: its weights, its configuration and its tokenizer", "Apache 2.0"),
	"paddleocr-vl-bangla" => ("PaddleOCR-VL-1.6-Bangla, PaddleOCR-VL-1.6 fine-tuned for printed Bangla and English " *
		"documents: its weights, its configuration and its tokenizer", "CC BY-SA 4.0"),
	"tridis-v2" => ("TRIDIS v2, by Sergio Torres Aguilar", "MIT"),
	"trocr-medieval-base" => ("TrOCR Medieval Base, by Medieval Data", "MIT"),
	"xlm-roberta-base" => ("the tokenizer of XLM-RoBERTa (base), by Facebook AI", "MIT"),
	"gujarati-ocr" => ("Gujarati OCR, a TrOCR model of printed Gujarati by GIL AI Department", "Apache 2.0"),
	"ru-trocr-1700s" => ("ru-trocr-1700s, a TrOCR model of 18th-century Russian civil type by Maria Levchenko", "MIT"),
	"cyrillic-htr-model" => ("cyrillic-htr-model, a TrOCR model of Russian handwriting by the National Archives of Finland (Kansallisarkisto)", "Apache 2.0"),
	"cyrillic-large-handwritten" => ("cyrillic-large-handwritten, a model of Russian handwriting by the National Archives of Finland (Kansallisarkisto), " *
		"of a DINOv2 encoder and a RoBERTa decoder", "Apache 2.0"),
	"pylaia-himanis" => ("Himanis, a PyLaia model by Teklia, with HOME-Alcar's language model of characters", "MIT"),
	"pylaia-newseye-austrian" => ("NewsEye Austrian, a PyLaia model by Teklia, with a language model of characters estimated by Seshat.jl", "MIT"),
	"pylaia-casia-hwdb2" => ("CASIA-HWDB2, a PyLaia model by Teklia, with its language model of characters", "MIT"),
	"ndlkotenocr" => ("NDLkotenOCR's recognition model, by the National Diet Library: four of the files of its archive model-ver2.zip", "CC BY 4.0"))

"""
The files of the artifact `name` and where each was published: its path in the artifact, the address it was
downloaded from and its SHA-256 checksum, when Seshat knows it (`MODELS`); for NDLkotenOCR's, the files of its archive
it reads, from the archive's address; for a model of tessdata_best (`tesseract-lat`, `tesseract-script-Latin`), its
file at the commit Seshat reads.
"""
function artifact_files(name::AbstractString)
	if name == "ndlkotenocr"
		return [(path = f, url = MODELS[:ndlkotenocr_archive].url, sha256 = nothing) for f in NDLKOTENOCR_FILES]
	elseif startswith(name, "tesseract-")
		file = tesseract_file(name)
		return [(path = file, url = "$(TESSDATA_BEST)/$(file)", sha256 = nothing)]
	end
	files = sort!([(path = m.file, url = m.url, sha256 = m.sha256) for m in values(MODELS) if m.folder == name]; by = f -> f.path)
	isempty(files) && throw(ArgumentError("Seshat has no model whose artifact is $(repr(name))."))
	files
end

# The name and the licence of the artifact `name`
artifact_description(name::AbstractString) = startswith(name, "tesseract-") ?
	("The model $(chopsuffix(tesseract_file(name), ".traineddata")) of tessdata_best, Tesseract's most accurate models", "Apache 2.0") :
	MODEL_ARTIFACTS[name]

# What the NOTICE.md of an artifact adds about a file that is not its authors': NewsEye Austrian's language model
const ARTIFACT_NOTES = Dict("pylaia-newseye-austrian" => "`language_model.arpa` is not Teklia's, which Teklia gives " *
	"results with but has not published: six-grams of characters that Seshat.jl estimated by interpolated modified " *
	"Kneser-Ney smoothing (`CharacterLanguageModel(texts; order = 6)`) from the text of the 51,588 training lines of " *
	"Teklia/NewsEye-Austrian-line (https://huggingface.co/datasets/Teklia/NewsEye-Austrian-line, MIT), the lines of the " *
	"NewsEye / READ OCR training dataset from Austrian Newspapers (19th C.) by Guenter Muehlberger and Guenter Hackl " *
	"(https://doi.org/10.5281/zenodo.3387369, CC BY 4.0), under the MIT licence of Seshat.jl.")

"""The text of the NOTICE.md of the artifact `name`: what it holds, where each of its files was published, its licence."""
function artifact_notice(name::AbstractString)
	title, licence = artifact_description(name)
	address, text = artifact_licence(name)
	io = IOBuffer()
	println(io, "# ", title, "\n\nIts files, as they were published, unchanged:\n")
	for f in artifact_files(name)
		println(io, "- `", f.path, "`, ", name == "ndlkotenocr" ? "from the archive " : "from ", f.url)
	end
	haskey(ARTIFACT_NOTES, name) && println(io, "\n", ARTIFACT_NOTES[name])
	println(io, "\nLicence: ", licence, " (", address, ")", text === nothing ? "" : ", whose text is in LICENSE.txt",
		". Its authors are named where it was published.", haskey(LICENCE_NOTES, name) ? " " * LICENCE_NOTES[name] : "",
		name in FOLDER_MODELS ? "\n\nDownloaded by Seshat.jl (https://github.com/Trumpingtons/Seshat.jl)." :
			"\n\nPacked as an artifact of Seshat.jl (https://github.com/Trumpingtons/Seshat.jl).")
	String(take!(io))
end

"""
Fill the folder `dir` of the artifact `name` with its files, copied from `sources` (each file's path in the artifact =>
the file it is copied from), its NOTICE.md and its licence's text, each readable and none executable, so that the
same files make the same artifact wherever they are copied.
"""
function fill_artifact!(dir::AbstractString, name::AbstractString, sources::AbstractDict)
	# each file copied a little at a time, as the system's copy of a whole file fails for one of more than 2 GB on macOS
	function place(source, target)
		mkpath(dirname(target))
		open(target, "w") do io
			open(source) do from
				while !eof(from)
					write(io, read(from, 1 << 24))
				end
			end
		end
		chmod(target, 0o644)
	end
	for f in artifact_files(name)
		place(sources[f.path], joinpath(dir, f.path))
	end
	write(joinpath(dir, "NOTICE.md"), artifact_notice(name))
	chmod(joinpath(dir, "NOTICE.md"), 0o644)
	text = last(artifact_licence(name))
	text === nothing || place(joinpath(dirname(@__DIR__), "LICENSES", text), joinpath(dir, "LICENSE.txt"))
	dir
end

"""
The folders Seshat downloaded its models into before they were artifacts, where a copy is looked for before a model is
downloaded: the one the environment variable `SESHAT_MODELS` names, as Pollis names `models/atr` of its Pollis Cabinet,
and the folder `models` of Seshat's scratch space.
"""
function earlier_model_folders()
	folders = String[]
	named = strip(get(ENV, "SESHAT_MODELS", ""))
	isempty(named) || push!(folders, String(named))
	push!(folders, scratch_models())
	filter(isdir, folders)
end

# The folder `models` of Seshat's scratch space
scratch_models() = joinpath(first(DEPOT_PATH), "scratchspaces", string(Base.PkgId(@__MODULE__).uuid), "models")

# The published models that are not artifacts, by the folder of their files: downloaded from where they were published
# into Seshat's folder of models
const FOLDER_MODELS = ("biblia", "biblialong02", "cllg-polytonic-greek", "crnn-church-slavonic", "generic-old-cyrillic", "greek-minuscule",
	"paddleocr-vl-bangla", "ppocrv5-greek")

"""
	models_folder() -> String

The folder into which Seshat downloads the published models that are not artifacts, BiblIA_01, Generic Old Cyrillic,
BiblIAlong02, PaddleOCR-VL-1.6-Bangla, crnn-ctc-church-slavonic, CLLG Polytonic Greek Model, Greek Minuscule 9th-12th Century (NFC) and PP-OCRv5 Greek, each
in a folder of its own: the one the environment variable `SESHAT_MODELS` names, as Pollis names `models/atr` of its
Pollis Cabinet, or else the folder `models` of Seshat's scratch space.
"""
function models_folder()
	named = strip(get(ENV, "SESHAT_MODELS", ""))
	isempty(named) ? scratch_models() : String(named)
end

# What the licence notice of a model adds: the licence of the BiblIA dataset, which its authors trained their models on
const LICENCE_NOTES = Dict(
	"biblia" => "The BiblIA dataset (https://doi.org/10.5281/zenodo.5167263), on which BiblIA_01 was trained, is " *
		"published under CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/), for non-commercial use only.",
	"biblialong02" => "CC BY-NC-SA 4.0 covers both the BiblIA dataset (https://doi.org/10.5281/zenodo.5167263) and the " *
		"weights of BiblIAlong02: they are for non-commercial use only, and what is made from them, such as a model " *
		"trained further, is to be shared under the same licence.",
	"greek-minuscule" => "Its record calls it a preview, built from a dataset not yet published " *
		"(https://github.com/PatristicTextArchive/GreekHTR). What is made from it, such as a model trained further, is " *
		"to be shared under the same licence.",
	"generic-old-cyrillic" => "Its record gives CC BY 2.0; the metadata published beside it gives CC BY-SA 2.0 " *
		"(https://creativecommons.org/licenses/by-sa/2.0/), by which what is made from it, such as a model trained " *
		"further, is to be shared under the same licence.",
	"paddleocr-vl-bangla" => "It is fine-tuned from PaddleOCR-VL-1.6, under Apache 2.0. What is made from it, such as a " *
		"model trained further, is to be shared under the same licence.")

"""
	licence_notice(name) -> String

The notice Seshat prints before it downloads the model of the artifact or folder `name` from where it was published:
the model, where it comes from and its licence, with what `LICENCE_NOTES` adds; as a warning for a licence that forbids
commercial use.
"""
function licence_notice(name::AbstractString)
	title, licence = artifact_description(name)
	address = first(artifact_licence(name))
	files = artifact_files(name)
	text = "Seshat downloads $(title), from where it was published: $(first(files).url)" *
		(length(files) > 1 ? " and $(length(files) - 1) more files" : "") *
		". Its licence is $(licence) ($(address)); its authors are named where it was published." *
		(haskey(LICENCE_NOTES, name) ? " " * LICENCE_NOTES[name] : "")
	occursin("NC", licence) ? @warn(text) : @info(text)
	text
end

# Whether the file of the published model `model`, one of those that are not artifacts, is in its folder of Seshat's
# folder of models, as it was published
function has_folder_model(model::PublishedModel)
	file = joinpath(models_folder(), model.folder, model.file)
	isfile(file) && bytes2hex(open(SHA.sha256, file)) == model.sha256
end

"""
The file of the published model `model`, one of those that are not artifacts, in its folder of Seshat's folder of
models (`models_folder`); downloaded from where it was published, with its licence printed (`licence_notice`, unless
`notice` is false) and a NOTICE.md beside it, when it is not there, and checked against its SHA-256 checksum.
"""
function folder_model(model::PublishedModel; notice::Bool = true)
	file = joinpath(models_folder(), model.folder, model.file)
	has_folder_model(model) && return file
	notice && licence_notice(model.folder)
	mkpath(dirname(file))
	part = file * ".part"
	Downloads.download(model.url, part)
	sum = bytes2hex(open(SHA.sha256, part))
	if sum != model.sha256
		rm(part)
		error("The file $(model.file), from $(model.url), has the SHA-256 checksum $(sum), not $(model.sha256).")
	end
	mv(part, file; force = true)
	write(joinpath(dirname(file), "NOTICE.md"), artifact_notice(model.folder))
	file
end

"""
The folder `folder` of Seshat's folder of models (`models_folder`) of a published model that is not an artifact, each
of its files downloaded as `folder_model` downloads it, its licence printed once.
"""
function folder_models(folder::AbstractString)
	models = sort!([m for m in values(MODELS) if m.folder == folder]; by = m -> m.file)
	all(has_folder_model, models) || licence_notice(folder)
	foreach(m -> folder_model(m; notice = false), models)
	joinpath(models_folder(), folder)
end

"""
The files of the artifact `name` as Seshat downloaded them before into `folder`: each in the folder named after the
artifact, those of tessdata_best in `tesseract`, or, for a model of one file, in `folder` itself; nothing when one is missing, or its checksum, when Seshat knows it, is
not the model's.
"""
function earlier_copy(name::AbstractString, folder::AbstractString)
	# In a folder named after it, or, as the scratch space kept a model of one file, in `folder` itself
	for base in (joinpath(folder, startswith(name, "tesseract-") ? "tesseract" : name), folder)
		sources = Dict{String, String}()
		for f in artifact_files(name)
			path = joinpath(base, f.path)
			(isfile(path) && (f.sha256 === nothing || bytes2hex(open(SHA.sha256, path)) == f.sha256)) || break
			sources[f.path] = path
		end
		length(sources) == length(artifact_files(name)) && return sources
	end
	nothing
end

"""
Install the artifact `name`, of the tree hash `hash`, from a copy of its files Seshat downloaded before, copied, when
the folder they make is the artifact; whether it did.
"""
function adopt_earlier_copy(name::AbstractString, hash::Base.SHA1)
	for folder in earlier_model_folders()
		sources = earlier_copy(name, folder)
		sources === nothing && continue
		made = Pkg.Artifacts.create_artifact(dir -> fill_artifact!(dir, name, sources))
		made == hash && return true
		Pkg.Artifacts.remove_artifact(made)
	end
	false
end

"""
Install the artifact `name`, of the tree hash `hash`, from the archive `tarball`, when its SHA-256 checksum is `sha256`
and the folder it unpacks into is the artifact, else an error; the artifact's folder.
"""
function install_archive(name::AbstractString, hash::Base.SHA1, tarball::AbstractString, sha256::AbstractString)
	sum = bytes2hex(open(SHA.sha256, tarball))
	sum == sha256 || error("The archive of $(name), $(tarball), has the SHA-256 checksum $(sum), not $(sha256).")
	made = Pkg.Artifacts.create_artifact(dir -> Pkg.PlatformEngines.unpack(tarball, dir))
	if made != hash
		Pkg.Artifacts.remove_artifact(made)
		error("The archive of $(name), $(tarball), does not unpack into the files of its artifact.")
	end
	Pkg.Artifacts.artifact_path(hash)
end

"""
Install the artifact `name`, of the tree hash `hash`, from its files `sources` (each file's path in the artifact => the
file it is copied from), when the folder they make is the artifact, else an error; the artifact's folder.
"""
function install_files(name::AbstractString, hash::Base.SHA1, sources::AbstractDict)
	made = Pkg.Artifacts.create_artifact(dir -> fill_artifact!(dir, name, sources))
	if made != hash
		Pkg.Artifacts.remove_artifact(made)
		error("The files of $(name) do not make the folder of its artifact.")
	end
	Pkg.Artifacts.artifact_path(hash)
end

# Whether the artifact `name` has an archive, or is made from its files as they were published (`download_published`)
has_archive(name::AbstractString) = haskey(Pkg.Artifacts.artifact_meta(name, ARTIFACTS_TOML), "download")

"""
Install the artifact `name`, of the tree hash `hash`, from its files where they were published (`artifact_files`),
each downloaded and checked against its SHA-256 checksum, then packed with its NOTICE.md and licence, its licence
printed first (`licence_notice`).
"""
function download_published(name::AbstractString, hash::Base.SHA1)
	licence_notice(name)
	mktempdir() do temp
		sources = Dict{String, String}()
		for f in artifact_files(name)
			file = joinpath(temp, f.path)
			mkpath(dirname(file))
			Downloads.download(f.url, file)
			sum = bytes2hex(open(SHA.sha256, file))
			sum == f.sha256 || error("The file $(f.path) of $(name), from $(f.url), has the SHA-256 checksum $(sum), not $(f.sha256).")
			sources[f.path] = file
		end
		install_files(name, hash, sources)
	end
end

"""
	model_artifact(name) -> String

The folder of Seshat's artifact `name` (`"catmus-medieval-1.6.2"`, `"tridis-v2"`, `"tesseract-lat"`), installed when
it is not: from a copy of its files Seshat downloaded before (`SESHAT_MODELS`, its scratch space), when there is one;
else downloaded from the release models-1 of Seshat's GitHub repository, its archive checked against its SHA-256
checksum and its folder against its tree hash; or, for TRIDIS v2, PaddleOCR-VL-1.8, TrOCR Medieval Base, Gujarati
OCR, ru-trocr-1700s, cyrillic-htr-model and cyrillic-large-handwritten, which have no archive, their files downloaded from where they were published (`download_published`), their licence printed first.
"""
function model_artifact(name::AbstractString)
	hash = Pkg.Artifacts.artifact_hash(name, ARTIFACTS_TOML)
	hash === nothing && throw(ArgumentError("Seshat has no model whose artifact is $(repr(name))."))
	Pkg.Artifacts.artifact_exists(hash) && return Pkg.Artifacts.artifact_path(hash)
	adopt_earlier_copy(name, hash) && return Pkg.Artifacts.artifact_path(hash)
	has_archive(name) || return download_published(name, hash)
	Pkg.Artifacts.ensure_artifact_installed(name, ARTIFACTS_TOML)
end

"""
	model_path(name::Symbol) -> String

The path of the published model `name` in its artifact (`model_artifact`), installed with Seshat or the first time it
is asked for, or, for BiblIA_01, Generic Old Cyrillic, BiblIAlong02, PaddleOCR-VL-1.6-Bangla, crnn-ctc-church-slavonic, CLLG Polytonic Greek Model, Greek Minuscule 9th-12th Century (NFC) and PP-OCRv5 Greek, in
Seshat's folder of models
([`models_folder`](@ref)), downloaded the first time with their licence printed: a file, `:catmus_medieval`, `:biblia`,
`:generic_old_cyrillic`, `:cllg_polytonic_greek`, `:greek_minuscule`,
`:biblialong02`, `:openiti_arabic`, `:default_segmentation` (also by its earlier names `:blla` and
`:kraken_default`), `:ppocr_medium`, `:catmus_print_large`, a file of NDLOCR-Lite (`:ndlocr_lite_30`, `:ndlocr_lite_50`,
`:ndlocr_lite_100`, `:ndlocr_lite_characters`), of NDLkotenOCR-Lite (`:ndlkotenocr_lite_layout`,
`:ndlkotenocr_lite_recognition`, `:ndlkotenocr_lite_characters`), of PaddlePaddle's PP-OCRv6_medium_rec
(`:pp_ocrv6_medium_rec_weights`, `:pp_ocrv6_medium_rec_characters`), PP-OCRv6_medium_det
(`:pp_ocrv6_medium_det_weights`, `:pp_ocrv6_medium_det_config`) or PP-DocLayoutV4 (`:pp_doclayoutv4_weights`,
`:pp_doclayoutv4_config`, `:pp_doclayoutv4_preprocessor`), or of TRIDIS v2 (`:tridis_v2_weights`, `:tridis_v2_config`,
`:tridis_v2_tokenizer`) or TrOCR Medieval Base (`:trocr_medieval_base_weights`, `:trocr_medieval_base_config`,
`:trocr_medieval_base_tokenizer`) or Gujarati OCR (`:gujarati_ocr_weights`, `:gujarati_ocr_config`,
`:gujarati_ocr_tokenizer`) or ru-trocr-1700s (`:ru_trocr_1700s_weights`, `:ru_trocr_1700s_config`,
`:ru_trocr_1700s_tokenizer`) or cyrillic-htr-model (`:cyrillic_htr_weights`, `:cyrillic_htr_config`,
`:cyrillic_htr_tokenizer`) or cyrillic-large-handwritten (`:cyrillic_large_weights`, `:cyrillic_large_config`,
`:cyrillic_large_tokenizer`, `:cyrillic_large_processor`) or Himanis (`:himanis_model`, `:himanis_weights`, `:himanis_characters`,
`:himanis_language_model`, `:himanis_tokens`, `:himanis_lexicon`, `:home_alcar_language_model`), NewsEye Austrian
(`:newseye_austrian_model`, `:newseye_austrian_weights`, `:newseye_austrian_characters`,
`:newseye_austrian_language_model`) or CASIA-HWDB2
(`:casia_hwdb2_model`, `:casia_hwdb2_weights`, `:casia_hwdb2_characters`, `:casia_hwdb2_language_model`,
`:casia_hwdb2_tokens`, `:casia_hwdb2_lexicon`) or PaddleOCR-VL-1.8 (`:paddleocr_vl_weights`, `:paddleocr_vl_config`,
`:paddleocr_vl_tokenizer`) or PaddleOCR-VL-1.6-Bangla (`:paddleocr_vl_bangla_weights`, `:paddleocr_vl_bangla_config`,
`:paddleocr_vl_bangla_tokenizer`) or PaddlePaddle's devanagari_PP-OCRv5_mobile_rec (`:ppocrv5_devanagari_weights`,
`:ppocrv5_devanagari_characters`, `:ppocrv5_devanagari_config`, `:ppocrv5_devanagari_inference`) or
th_PP-OCRv5_mobile_rec, te_PP-OCRv5_mobile_rec, ta_PP-OCRv5_mobile_rec or korean_PP-OCRv5_mobile_rec (the same, from
`:ppocrv5_thai_`, `:ppocrv5_telugu_`, `:ppocrv5_tamil_`, `:ppocrv5_korean_` or `:ppocrv5_greek_`) or PP-OCRv5_server_rec (`:pp_ocrv5_server_rec_weights`,
`:pp_ocrv5_server_rec_characters`, `:pp_ocrv5_server_rec_config`, `:pp_ocrv5_server_rec_inference`) or KoHandOCR
(`:kohandocr_weights`, `:kohandocr_program`, `:kohandocr_inference`) or korean-handwriting-rec
(`:korean_handwriting_rec_weights`, `:korean_handwriting_rec_inference`) or PP-OCRv6 Medium Cyrillic
(`:ppocrv6_cyrillic_weights`, `:ppocrv6_cyrillic_program`, `:ppocrv6_cyrillic_inference`) or crnn-ctc-church-slavonic
(`:crnn_church_slavonic_weights`, `:crnn_church_slavonic_symbols`, `:crnn_church_slavonic_config`); or
the folder of a model of several files, `:ndlocr_lite`,
`:ndlkotenocr_lite`, `:pp_ocrv6_medium_rec`, `:pp_ocrv6_medium_det`, `:pp_doclayoutv4`, `:tridis_v2`,
`:trocr_medieval_base`, `:gujarati_ocr`, `:ru_trocr_1700s`, `:cyrillic_htr`, `:cyrillic_large`, `:himanis` (also `:home_alcar`, the same network), `:newseye_austrian`, `:casia_hwdb2`, each a
PyLaia folder, `:paddleocr_vl`, `:paddleocr_vl_bangla`, `:ppocrv5_devanagari`, `:ppocrv5_thai`, `:ppocrv5_telugu`, `:ppocrv5_tamil`, `:ppocrv5_korean`, `:ppocrv5_greek`, `:pp_ocrv5_server_rec`, `:kohandocr`, `:korean_handwriting_rec`, `:ppocrv6_cyrillic`, `:crnn_church_slavonic`, or `:ndlkotenocr`, the folder `model-ver2` of NDLkotenOCR's network and tokenizer.
"""
function model_path(name::Symbol)
	name = get(MODEL_ALIASES, name, name)
	name == :ndlkotenocr && return joinpath(model_artifact("ndlkotenocr"), "model-ver2")
	haskey(MODEL_FOLDERS, name) && MODEL_FOLDERS[name] in FOLDER_MODELS && return folder_models(MODEL_FOLDERS[name])
	haskey(MODEL_FOLDERS, name) && return model_artifact(MODEL_FOLDERS[name])
	haskey(MODELS, name) || throw(ArgumentError("Seshat has no model named $(name); it has $(join(sort!(collect(keys(MODELS))), ", "))."))
	name == :ndlkotenocr_archive &&
		throw(ArgumentError("Seshat keeps the files of NDLkotenOCR's archive it reads, not the archive: model_path(:ndlkotenocr) is their folder."))
	model = MODELS[name]
	model.folder in FOLDER_MODELS && return folder_model(model)
	joinpath(model_artifact(model.folder), model.file)
end

# The artifact of the model `name`, as load_model names it
function artifact_name(name::Symbol)
	name = get(MODEL_ALIASES, name, name)
	haskey(MODEL_FOLDERS, name) && return MODEL_FOLDERS[name]
	haskey(MODELS, name) && name != :ndlkotenocr_archive && return MODELS[name].folder
	throw(ArgumentError("Seshat has no model named $(name)."))
end

"""
	download_models(; tesseract = String[]) -> Vector{String}

Install the published models not yet installed, so that each is read without the internet afterwards: TRIDIS v2
(2.3 GB), PaddleOCR-VL-1.8 (1.9 GB), TrOCR Medieval Base (1.3 GB), Gujarati OCR (1.3 GB), ru-trocr-1700s (1.3 GB), cyrillic-htr-model (2.2 GB), cyrillic-large-handwritten (2.4 GB), NDLkotenOCR (397 MB), Himanis (76 MB), CASIA-HWDB2
(65 MB), NewsEye Austrian (70 MB), PaddleOCR-VL-1.6-Bangla (1.9 GB), PP-OCRv5 Devanagari, Thai, Telugu and Tamil
(23 MB each), PP-OCRv5 Korean (28 MB), PP-OCRv5_server_rec (85 MB), KoHandOCR (82 MB), korean-handwriting-rec (15 MB), PP-OCRv6 Medium Cyrillic (63 MB), BiblIA_01 (16 MB), Generic Old Cyrillic (16 MB), crnn-ctc-church-slavonic (43 MB), CLLG Polytonic Greek Model (63 MB), Greek Minuscule 9th-12th Century (NFC)
(20 MB), PP-OCRv5 Greek (22 MB) and BiblIAlong02 (5 MB), which are otherwise downloaded the first
time they are used, and any of those installed with Seshat that is missing; and the models of tessdata_best named in
`tesseract` (`["grc", "script/Greek"]`), those of Latin and English coming with Seshat. The folders of their artifacts,
then those of BiblIA_01, Generic Old Cyrillic, BiblIAlong02, PaddleOCR-VL-1.6-Bangla, crnn-ctc-church-slavonic, CLLG Polytonic Greek Model, Greek Minuscule 9th-12th Century (NFC) and PP-OCRv5 Greek in Seshat's folder of models. The licence of each model downloaded from where
it was published is printed before it is downloaded.
"""
function download_models(; tesseract::AbstractVector{<:AbstractString} = String[])
	names = sort!([name for name in keys(TOML.parsefile(ARTIFACTS_TOML)) if !startswith(name, "tesseract-")])
	append!(names, tesseract_artifact.(tesseract))
	vcat([model_artifact(name) for name in names],
		[folder_models(folder) for folder in sort!(collect(FOLDER_MODELS))])
end

"""
	install_model(name, source) -> String

Install the model `name` (as [`load_model`](@ref) names it, `:catmus_medieval`, or the name of its artifact,
`"tesseract-grc"`) from `source`, copied otherwise than by Seshat, as for a computer without the internet: its archive
from the release models-1 of Seshat's GitHub repository, `<artifact>.tar.gz`, checked against its SHA-256 checksum;
for TRIDIS v2, PaddleOCR-VL-1.8, TrOCR Medieval Base, Gujarati OCR, ru-trocr-1700s, cyrillic-htr-model and cyrillic-large-handwritten, which have no archive, a folder of their files as they were
published (`config.json`, `model.safetensors` or, of cyrillic-htr-model, `pytorch_model.bin`, `tokenizer.json`, and
`processor_config.json` of cyrillic-large-handwritten), each checked against its SHA-256 checksum. The
folder made is checked against its tree hash. The folder of the model's artifact; for BiblIA_01, Generic Old Cyrillic,
BiblIAlong02, PaddleOCR-VL-1.6-Bangla, crnn-ctc-church-slavonic, CLLG Polytonic Greek Model, Greek Minuscule 9th-12th Century (NFC) and PP-OCRv5 Greek, which are not artifacts, its file (`BiblIA_01.mlmodel`,
`Cyr02full_best.mlmodel`, `BiblIAlong02_se3_2_tl.mlmodel`, `CLLG - 3.safetensors`,
`greek_minuscule_s9-12_NFC.mlmodel`) or a folder that holds its files (`config.json`,
`model.safetensors` and `tokenizer.json` of PaddleOCR-VL-1.6-Bangla; `best_model.pt`, `symbols.txt` and
`model_config.json` of crnn-ctc-church-slavonic;
`model.safetensors`, `preprocessor_config.json`, `config.json` and `inference.yml` of PP-OCRv5 Greek), each
checked against its SHA-256 checksum and copied into its folder of Seshat's folder of models, which is returned.
"""
function install_model(name::Union{Symbol, AbstractString}, source::AbstractString)
	artifact = name isa Symbol ? artifact_name(name) : String(name)
	artifact in FOLDER_MODELS && return install_folder_model(artifact, source)
	hash = Pkg.Artifacts.artifact_hash(artifact, ARTIFACTS_TOML)
	hash === nothing && throw(ArgumentError("Seshat has no model whose artifact is $(repr(artifact))."))
	Pkg.Artifacts.artifact_exists(hash) && return Pkg.Artifacts.artifact_path(hash)
	has_archive(artifact) &&
		return install_archive(artifact, hash, source, Pkg.Artifacts.artifact_meta(artifact, ARTIFACTS_TOML)["download"][1]["sha256"])
	isdir(source) || throw(ArgumentError("The model $(artifact) is installed from a folder of its files as they were published."))
	sources = earlier_copy(artifact, source)
	sources === nothing && throw(ArgumentError("$(source) does not hold the files of $(artifact) as they were published."))
	install_files(artifact, hash, sources)
end

# install_model for a model that is not an artifact, of the folder `folder`, from its file, for a model of one file, or
# a folder that holds its files
function install_folder_model(folder::AbstractString, source::AbstractString)
	models = [m for m in values(MODELS) if m.folder == folder]
	files = map(models) do model
		file = isdir(source) ? joinpath(source, model.file) : length(models) == 1 ? source : ""
		(isfile(file) && bytes2hex(open(SHA.sha256, file)) == model.sha256) ||
			throw(ArgumentError("$(source) is not, and does not hold, the file $(model.file) as it was published."))
		file
	end
	target = joinpath(models_folder(), folder)
	mkpath(target)
	for (model, file) in zip(models, files)
		abspath(file) == abspath(joinpath(target, model.file)) || cp(file, joinpath(target, model.file); force = true)
	end
	write(joinpath(target, "NOTICE.md"), artifact_notice(folder))
	target
end

"""
	load_model(name::Symbol; device = :auto) -> Union{LineRecogniser, PPOCRRecogniser, PPOCRV5Recogniser, PARSeqRecogniser, TrOCRRecogniser, PyLaiaRecogniser, PaddleOCRVLRecogniser}

The published recognition model `name`, `:catmus_medieval`, `:catmus_print_large`, `:biblia` (BiblIA_01, Daniel
Stökl Ben Ezra's general model of medieval Hebrew manuscripts in square script), `:generic_old_cyrillic` (Generic Old
Cyrillic, Achim Rabus, Walker Riggs Thompson and Daniel Stökl Ben Ezra's model of Old Cyrillic uncial and semi-uncial
hands of the 11th to the 16th century), `:greek_minuscule` (Annette von Stockhausen's model of Greek minuscule
hands of the 9th to the 12th century) or `:openiti_arabic` (OpenITI Printed
Arabic, Benjamin Kiessling's base model of printed Arabic), each a [`LineRecogniser`](@ref),
`:ppocr_medium` or `:cllg_polytonic_greek` (CLLG Polytonic Greek Model, a network of PP-OCRv6 [Medium] of printed
polytonic Greek), each a [`PPOCRRecogniser`](@ref), `:pp_ocrv6_medium_rec` (PaddlePaddle's PP-OCRv6_medium_rec, a
`PPOCRRecogniser` that reads as PaddleOCR reads), `:ppocrv5_devanagari`, `:ppocrv5_thai`,
`:ppocrv5_telugu`, `:ppocrv5_tamil`, `:ppocrv5_korean` or `:ppocrv5_greek` (PP-OCRv5 Devanagari, Thai, Telugu, Tamil, Korean and
Greek, PaddlePaddle's devanagari_PP-OCRv5_mobile_rec, th_PP-OCRv5_mobile_rec, te_PP-OCRv5_mobile_rec,
ta_PP-OCRv5_mobile_rec, korean_PP-OCRv5_mobile_rec and el_PP-OCRv5_mobile_rec, each
a [`PPOCRV5Recogniser`](@ref) that reads as PaddleOCR reads), `:pp_ocrv5_server_rec` (PaddlePaddle's
PP-OCRv5_server_rec, its server recognition model of Chinese, English and Japanese) or `:kohandocr` (KoHandOCR,
PP-OCRv5_server_rec fine-tuned by gaebalja626 for Korean handwriting, read from PaddlePaddle's own format) or
`:korean_handwriting_rec` (korean-handwriting-rec, korean_PP-OCRv5_mobile_rec fine-tuned by VerifiedIdiot for Korean
handwriting, read from an ONNX file), each a
`PPOCRV5Recogniser` too, `:ppocrv6_cyrillic` (PP-OCRv6 Medium Cyrillic, PP-OCRv6_medium_rec trained by Metrika Labs
for printed and handwritten Cyrillic, read from PaddlePaddle's own format, a `PPOCRRecogniser` that prepares its lines as
its model card does), `:ndlocr_lite` (NDLOCR-Lite's three networks of Japanese, a
[`PARSeqRecogniser`](@ref)) or `:ndlkotenocr_lite` (NDLkotenOCR-Lite's network of classical Japanese, a
`PARSeqRecogniser` that reads as NDLkotenOCR-Lite reads) or `:tridis_v2` (TRIDIS v2, a TrOCR model of medieval
manuscripts, a [`TrOCRRecogniser`](@ref)) or `:trocr_medieval_base` (TrOCR Medieval Base, a `TrOCRRecogniser` of medieval
manuscripts too) or `:gujarati_ocr` (Gujarati OCR, a `TrOCRRecogniser` of printed Gujarati, trained on
images of single words, which reads by the greedy search of its model card, 64 tokens at most, and which
`recognise` gives each line's words one by one, [`line_words`](@ref)) or `:ru_trocr_1700s` (ru-trocr-1700s, a
`TrOCRRecogniser` of Russian printed in the civil type of the 18th century, with ѣ, і, ѳ and ѵ, which reads by the beam
search of its generation configuration) or `:cyrillic_htr` (cyrillic-htr-model, the National Archives of Finland's
`TrOCRRecogniser` of Russian handwriting of the 17th to the 20th century, which reads by the beam search of its
generation configuration) or `:cyrillic_large` (cyrillic-large-handwritten, the National Archives of Finland's model of
Russian handwriting, a `TrOCRRecogniser` of a DINOv2 encoder and a RoBERTa decoder, which reads by the greedy search of
its generation configuration) or `:ndlkotenocr` (NDLkotenOCR's model of classical Japanese, a
`TrOCRRecogniser` that reads as NDLkotenOCR reads, [`load_ndlkotenocr`](@ref)) or `:himanis` (Teklia's PyLaia model of
medieval manuscripts in French and Latin, also `:home_alcar`, a [`PyLaiaRecogniser`](@ref)), `:newseye_austrian`
(Teklia's PyLaia model of Austrian newspapers in Austrian German, printed in Fraktur) or `:casia_hwdb2` (Teklia's PyLaia model of
modern Chinese handwriting, which reads lines scaled to 128 rows, the height it was trained at) or `:paddleocr_vl`
(PaddlePaddle's vision-language model PaddleOCR-VL-1.8, a [`PaddleOCRVLRecogniser`](@ref) that reads a line or a region
whole, [`load_paddleocr_vl`](@ref)) or `:paddleocr_vl_bangla` (PaddleOCR-VL-1.6-Bangla, PaddleOCR-VL-1.6 fine-tuned for
printed Bangla and English documents, a `PaddleOCRVLRecogniser` too) or `:crnn_church_slavonic` (crnn-ctc-church-slavonic, Achim
Rabus's CRNN of Church Slavonic manuscripts, a `PyLaiaRecogniser`, [`load_crnn`](@ref)), from its artifact (`model_path`): installed with Seshat, but TRIDIS v2, TrOCR
Medieval Base, Gujarati OCR, ru-trocr-1700s, cyrillic-htr-model, cyrillic-large-handwritten, NDLkotenOCR, Himanis, NewsEye Austrian, CASIA-HWDB2, PaddleOCR-VL-1.8, PaddleOCR-VL-1.6-Bangla,
crnn-ctc-church-slavonic, BiblIA_01, Generic Old Cyrillic, CLLG Polytonic Greek Model, Greek Minuscule 9th-12th Century
(NFC), and the models of PP-OCRv5, KoHandOCR and PP-OCRv6 Medium Cyrillic, downloaded the first time. The language model of
characters published with Himanis is `CharacterLanguageModel(model_path(:himanis_language_model))`, HOME-Alcar's
`CharacterLanguageModel(model_path(:home_alcar_language_model))`, CASIA-HWDB2's
`CharacterLanguageModel(model_path(:casia_hwdb2_language_model))`, and NewsEye Austrian's, which Seshat estimated from the
text of its training lines, `CharacterLanguageModel(model_path(:newseye_austrian_language_model))`.
"""
function load_model(name::Symbol; device = :auto)
	device = seshat_device(device)
	# A PyLaia model by its published name, not by the folder of its artifact
	published = get(MODEL_ALIASES, name, name)
	# CASIA-HWDB2's network pools the height of a line, and reads it at the 128 rows it was trained on
	published in (:himanis, :newseye_austrian, :casia_hwdb2) &&
		return on_device(load_pylaia(model_path(name); name = MODEL_NAMES[published], height = published == :casia_hwdb2 ? 128 : nothing), device)
	# Achim Rabus's CRNN, by its published name
	published === :crnn_church_slavonic && return on_device(load_crnn(model_path(name); name = MODEL_NAMES[published]), device)
	load_model(model_path(name); device)
end

"""
	load_segmenter(name::Symbol; device = :auto) -> Union{BaselineSegmenter, RTMDetSegmenter, PaddleDetSegmenter, DocLayoutSegmenter}

The published segmentation model `name` (`:default_segmentation`, the default segmentation model; `:biblialong02`,
BiblIAlong02, Daniel Stökl Ben Ezra's model of medieval Hebrew manuscripts from the repository of Sofer Mahir, under
CC BY-NC-SA 4.0, for non-commercial use only, which finds toplines and takes binarised pages, binarised by `segment`
with [`nlbin`](@ref), downloaded the first time; or `:ndlkotenocr_lite_layout`, NDLkotenOCR-Lite's RTMDet, an [`RTMDetSegmenter`](@ref); or `:pp_ocrv6_medium_det`,
PaddlePaddle's PP-OCRv6_medium_det, a [`PaddleDetSegmenter`](@ref); or `:pp_doclayoutv4`, PaddlePaddle's
PP-DocLayoutV4, which finds regions, not lines, a [`DocLayoutSegmenter`](@ref)), installed with Seshat but BiblIAlong02, downloaded the first time into Seshat's folder
of models ([`models_folder`](@ref)), its licence printed.
"""
load_segmenter(name::Symbol; device = :auto) = load_segmenter(model_path(name); device)
