# The archives of Seshat's models, for the release models-1 of its GitHub repository, and the Artifacts.toml (and
# ModelParts.toml) that names them: each model's files as they were published, unchanged, with its NOTICE.md and its
# licence's text (Seshat.fill_artifact!), packed as an artifact. Run in Seshat's environment, by hand, when a model is
# added or changed:
#
#     julia --project deps/model_archives.jl <folder of the archives> [<folder of copies of the models>...]
#
# A model's files are taken from a folder of copies, as Seshat downloaded them before (Pollis's models/atr), when
# their checksums are those Seshat knows, else downloaded from where they were published. Each artifact is written to
# Artifacts.toml as soon as its archive is made, so that a run stopped keeps what it did; an artifact already there,
# whose archive is in the folder, is left as it is. The archives are then uploaded to the release models-1, as they
# are named.

using Seshat
import Downloads, Pkg, SHA

const OUT = abspath(ARGS[1])
# Where the archives are published
const MODELS_RELEASE = "https://github.com/Trumpingtons/Seshat.jl/releases/download/models-1"
const COPIES = abspath.(ARGS[2:end])
# A release of GitHub takes files under 2 GiB
const PART = 2_000_000_000
# The models installed with Seshat: all but TRIDIS v2, TrOCR Medieval Base, Gujarati OCR, ru-trocr-1700s, cyrillic-htr-model, cyrillic-large-handwritten, NDLkotenOCR, Himanis,
# NewsEye Austrian, CASIA-HWDB2, the models of PP-OCRv5, KoHandOCR, korean-handwriting-rec, PP-OCRv6 Medium Cyrillic and the
# models of tessdata_best but Latin and English
const EAGER = Set([[name for name in keys(Seshat.MODEL_ARTIFACTS) if name ∉ ("tridis-v2", "trocr-medieval-base", "gujarati-ocr", "ru-trocr-1700s", "cyrillic-htr-model",
	"cyrillic-large-handwritten",
	"ndlkotenocr", "pylaia-himanis", "pylaia-newseye-austrian", "pylaia-casia-hwdb2", "ppocrv5-devanagari", "ppocrv5-thai",
	"ppocrv5-telugu", "ppocrv5-tamil", "ppocrv5-korean", "pp-ocrv5-server-rec", "kohandocr", "korean-handwriting-rec",
	"ppocrv6-cyrillic")]; ["tesseract-lat", "tesseract-eng"]])

sha256(path) = bytes2hex(open(SHA.sha256, path))

"""The models of tessdata_best at the commit Seshat reads, as the names of their artifacts, from GitHub's list of its files."""
function tesseract_artifacts()
	commit = last(split(Seshat.TESSDATA_BEST, '/'))
	tree = Seshat.JSON.parse(String(take!(Downloads.download("https://api.github.com/repos/tesseract-ocr/tessdata_best/git/trees/$(commit)?recursive=1", IOBuffer()))))
	files = [entry["path"] for entry in tree["tree"] if endswith(entry["path"], ".traineddata")]
	sort!(["tesseract-" * replace(chopsuffix(f, ".traineddata"), "/" => "-") for f in files])
end

"""The files of the artifact `name`, from a folder of copies, else downloaded into `temp` and checked where Seshat knows their checksums."""
function sources(name, temp)
	for folder in COPIES
		found = Seshat.earlier_copy(name, folder)
		found === nothing || return found
	end
	if name == "ndlkotenocr"
		archive = Seshat.MODELS[:ndlkotenocr_archive]
		zip = joinpath(temp, archive.file)
		Downloads.download(archive.url, zip)
		sha256(zip) == archive.sha256 || error("The download of $(archive.file) is not the archive Seshat knows.")
		run(pipeline(`$(Pkg.PlatformEngines.exe7z()) x $(zip) -o$(temp) -y $(Seshat.NDLKOTENOCR_FILES)`; stdout = devnull))
		return Dict(f => joinpath(temp, f) for f in Seshat.NDLKOTENOCR_FILES)
	end
	found = Dict{String, String}()
	for f in Seshat.artifact_files(name)
		path = joinpath(temp, f.path)
		mkpath(dirname(path))
		Downloads.download(f.url, path)
		f.sha256 === nothing || sha256(path) == f.sha256 || error("The download of $(f.url) is not the file Seshat knows.")
		found[f.path] = path
	end
	found
end

"""Make the archive of the artifact `name` in OUT and write it to Artifacts.toml, in parts to ModelParts.toml when it is too large."""
function make(name)
	tarball = joinpath(OUT, name * ".tar.gz")
	hash = Pkg.Artifacts.artifact_hash(name, Seshat.ARTIFACTS_TOML)
	if hash !== nothing && (isfile(tarball) || isfile(tarball * ".part1"))
		println(name, ": already made")
		return
	end
	made = mktempdir() do temp
		Pkg.Artifacts.create_artifact(dir -> Seshat.fill_artifact!(dir, name, sources(name, temp)))
	end
	Pkg.Artifacts.archive_artifact(made, tarball)
	sum, size = sha256(tarball), filesize(tarball)
	lazy = name ∉ EAGER
	if size < PART
		Pkg.Artifacts.bind_artifact!(Seshat.ARTIFACTS_TOML, name, made; download_info = [("$(MODELS_RELEASE)/$(name).tar.gz", sum)],
			lazy, force = true)
	else
		parts = Dict{String, Any}[]
		open(tarball) do io
			i = 0
			while !eof(io)
				i += 1
				file = "$(tarball).part$(i)"
				# PART bytes at most, a little at a time
				open(file, "w") do out
					left = PART
					while left > 0 && !eof(io)
						left -= write(out, read(io, min(left, 1 << 24)))
					end
				end
				push!(parts, Dict("url" => "$(MODELS_RELEASE)/$(basename(file))", "sha256" => sha256(file)))
			end
		end
		rm(tarball)
		all_parts = Seshat.model_parts()
		all_parts[name] = Dict("sha256" => sum, "parts" => parts)
		open(io -> Seshat.TOML.print(io, all_parts; sorted = true), Seshat.MODEL_PARTS_TOML, "w")
		Pkg.Artifacts.bind_artifact!(Seshat.ARTIFACTS_TOML, name, made; lazy = true, force = true)
	end
	println(name, ": ", round(size / 1e6; digits = 1), " MB", lazy ? ", lazy" : "", size < PART ? "" : ", in parts")
	flush(stdout)
end

mkpath(OUT)
# BiblIA_01, BiblIAlong02 and PaddleOCR-VL-1.6-Bangla have no archive: Seshat downloads them from where they were published
names = [sort!(filter(name -> name ∉ Seshat.FOLDER_MODELS, collect(keys(Seshat.MODEL_ARTIFACTS)))); tesseract_artifacts()]
for name in names
	make(name)
end
