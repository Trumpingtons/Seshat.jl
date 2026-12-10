# The example documents Seshat downloads by name: page images with their authoritative transcription, from a collection of transcribed
# pages at a fixed commit, so that what is downloaded never changes.

"""
An example document: the address of the folder its files are downloaded from, the names of its pages (each page an
image `.jpg` and its authoritative transcription `.xml`, in ALTO, under the same name), and where it comes from.
"""
struct ExampleDocument
	url::String
	pages::Vector{String}
	source::String
end

const EXAMPLES = Dict(
	:leipzig_ms758 => ExampleDocument(
		"https://raw.githubusercontent.com/HTR-United/CREMMA-Medieval-LAT/292525969ad98380b398e6606a9c2a36d51913ae/data/UBL758/",
		["UBL_Ms758_" * folio for folio in ("228r", "228v", "229r", "229v", "230r", "230v", "231r")],
		"Leipzig, Universitätsbibliothek, Ms 758, folios 228r to 231r, from CREMMA Medieval LAT (CC BY 4.0)"),
)

"""
	example_document(name::Symbol, folder::AbstractString) -> String

Downloads the example document `name` into `folder`: its page images, and in `folder/ground_truth` its authoritative transcription, an
ALTO file for each page, each file only when it is missing. Returns `folder`. The one example is `:leipzig_ms758`, folios
228r to 231r of Leipzig, Universitätsbibliothek, Ms 758, a 14th-century Latin manuscript, from CREMMA Medieval LAT
(CC BY 4.0).

```julia
folder = example_document(:leipzig_ms758, "leipzig_ms758")
pages = page_files(folder)
truth = transcribed_pages(joinpath(folder, "ground_truth"))
```
"""
function example_document(name::Symbol, folder::AbstractString)
	haskey(EXAMPLES, name) || throw(ArgumentError("Seshat has no example document named $(name); it has $(join(sort!(collect(keys(EXAMPLES))), ", "))."))
	example = EXAMPLES[name]
	truth_folder = joinpath(folder, "ground_truth")
	mkpath(truth_folder)
	for page in example.pages, file in (joinpath(folder, page * ".jpg"), joinpath(truth_folder, page * ".xml"))
		isfile(file) && continue
		partial = file * ".part"
		Downloads.download(example.url * basename(file), partial)
		mv(partial, file; force = true)
	end
	folder
end
