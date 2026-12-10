# The example documents Seshat downloads by name: page images, with their authoritative transcription when they have one,
# from a collection of transcribed pages at a fixed commit, or from the address of each image, checked by its SHA-1
# checksum, so that what is downloaded never changes.

"""
An example document: the address of the folder its files are downloaded from, the names of its pages (each page an
image `.jpg` and, when it is `transcribed`, its authoritative transcription `.xml`, in ALTO, under the same name), and
where it comes from. An example whose images are not in one folder gives the address of each in `images`, with the
SHA-1 checksum of each in `checksums`, and an empty `url` when it is not `transcribed`.
"""
struct ExampleDocument
	url::String
	pages::Vector{String}
	source::String
	images::Vector{String}
	checksums::Vector{String}
	transcribed::Bool
end

ExampleDocument(url::AbstractString, pages::AbstractVector, source::AbstractString) =
	ExampleDocument(url, pages, source, String[], String[], true)

const EXAMPLES = Dict(
	:leipzig_ms758 => ExampleDocument(
		"https://raw.githubusercontent.com/HTR-United/CREMMA-Medieval-LAT/292525969ad98380b398e6606a9c2a36d51913ae/data/UBL758/",
		["UBL_Ms758_" * folio for folio in ("228r", "228v", "229r", "229v", "230r", "230v", "231r")],
		"Leipzig, Universitätsbibliothek, Ms 758, folios 228r to 231r, from CREMMA Medieval LAT (CC BY 4.0)"),
	# The photograph of Gary Todd on Wikimedia Commons, released under CC0
	:rosetta_stone => ExampleDocument("", ["Rosetta_Stone_Greek_1"],
		"London, British Museum, EA 24, the Rosetta Stone: the middle of the first lines of its Greek text, photographed by Gary Todd (Wikimedia Commons, CC0)",
		["https://upload.wikimedia.org/wikipedia/commons/5/5a/Greek_Script_from_Rosetta_Stone_%2836536697465%29.jpg"],
		["47758846b603be24a397bf4f5d257b708c02a669"], false),
)

"""The file at `address` saved as `file`, unless it is there; with `checksum`, its SHA-1 checksum checked first."""
function download_once(address::AbstractString, file::AbstractString; checksum::AbstractString = "")
	isfile(file) && return file
	partial = file * ".part"
	Downloads.download(address, partial)
	if !isempty(checksum)
		found = open(io -> bytes2hex(SHA.sha1(io)), partial)
		if found != checksum
			rm(partial; force = true)
			error("The file at $(address) is not the one Seshat expects (SHA-1 $(found), not $(checksum)): it has changed since this version of Seshat.")
		end
	end
	mv(partial, file; force = true)
end

"""
	example_document(name::Symbol, folder::AbstractString) -> String
	example_document(folder::AbstractString) -> String

Downloads the example document `name` into `folder`: its page images and, for an example with an authoritative
transcription, in `folder/ground_truth` an ALTO file for each page, each file only when it is missing. Returns `folder`.
With `folder` alone, the example named as the folder is, when there is one; a folder of another name is left as it is.

- `:leipzig_ms758`: folios 228r to 231r of Leipzig, Universitätsbibliothek, Ms 758, a 14th-century Latin manuscript,
  from CREMMA Medieval LAT (CC BY 4.0), with its authoritative transcription.
- `:rosetta_stone`: the middle of the first lines of the Greek text of the Rosetta Stone (196 BCE, London, British
  Museum, EA 24), carved in stone, in a photograph of Gary Todd on Wikimedia Commons (CC0), without a transcription:
  the photograph shows only part of each line.

```julia
folder = example_document(:leipzig_ms758, "leipzig_ms758")
pages = page_files(folder)
truth = transcribed_pages(joinpath(folder, "ground_truth"))
example_document("examples/rosetta_stone")
```
"""
function example_document(name::Symbol, folder::AbstractString)
	haskey(EXAMPLES, name) || throw(ArgumentError("Seshat has no example document named $(name); it has $(join(sort!(collect(keys(EXAMPLES))), ", "))."))
	example = EXAMPLES[name]
	mkpath(folder)
	truth_folder = joinpath(folder, "ground_truth")
	example.transcribed && mkpath(truth_folder)
	for (index, page) in enumerate(example.pages)
		image = joinpath(folder, page * ".jpg")
		if isempty(example.images)
			download_once(example.url * basename(image), image)
		else
			download_once(example.images[index], image; checksum = example.checksums[index])
		end
		example.transcribed && download_once(example.url * page * ".xml", joinpath(truth_folder, page * ".xml"))
	end
	folder
end

function example_document(folder::AbstractString)
	name = Symbol(basename(rstrip(expanduser(folder), ['/', '\\'])))
	haskey(EXAMPLES, name) ? example_document(name, expanduser(folder)) : folder
end

"""
The folder of the authoritative transcription of the example document `name`, downloaded into `folder`: an error for an
example without one, which a model cannot be fine-tuned on.
"""
function example_transcription(name::Symbol, folder::AbstractString)
	haskey(EXAMPLES, name) && !EXAMPLES[name].transcribed &&
		throw(ArgumentError("The example document $(name) has no authoritative transcription, which fine-tuning needs."))
	example_document(name, folder)
	joinpath(folder, "ground_truth")
end
