# The example documents Seshat downloads by name: page images, with their authoritative transcription when they have one, from a collection of transcribed
# pages at a fixed commit, so that what is downloaded never changes.

"""
An example document: the address of the folder its files are downloaded from, the names of its pages (each page an
image `.jpg` and, when `transcribed`, its authoritative transcription `.xml`, in ALTO, under the same name), and where it
comes from.
"""
struct ExampleDocument
	url::String
	pages::Vector{String}
	source::String
	transcribed::Bool
end
ExampleDocument(url, pages, source) = ExampleDocument(url, pages, source, true)

const EXAMPLES = Dict(
	:leipzig_ms758 => ExampleDocument(
		"https://raw.githubusercontent.com/HTR-United/CREMMA-Medieval-LAT/292525969ad98380b398e6606a9c2a36d51913ae/data/UBL758/",
		["UBL_Ms758_" * folio for folio in ("228r", "228v", "229r", "229v", "230r", "230v", "231r")],
		"Leipzig, Universitätsbibliothek, Ms 758, folios 228r to 231r, from CREMMA Medieval LAT (CC BY 4.0)"),
	:seshat_pages => ExampleDocument(
		"https://raw.githubusercontent.com/Trumpingtons/Seshat.jl/4b374c14b9d6d4f363e7bde58bf92c66d3ebe64a/test/data/",
		["doclayout_page", "formula_bent"],
		"A page of an earlier version of Seshat's vignette, with a table, and a page of formulas typeset with LaTeX for its tests, bent as the page of an open book, from Seshat.jl (MIT)",
		false),
)

# Whether `file` holds its content on this computer: not missing, not empty, and on macOS not a placeholder of iCloud
# Drive, which has a size but no blocks on disk, and which reading would wait on (or read as empty) until iCloud
# downloads it
function on_disk(file::AbstractString)
	status = stat(file)
	isfile(status) && status.size > 0 && !(Sys.isapple() && status.blocks == 0)
end

"""
	example_document(name::Symbol, folder::AbstractString) -> String

Downloads the example document `name` into `folder`: its page images, and in `folder/ground_truth` its authoritative transcription, an
ALTO file for each page, when it has one, each file only when it is missing, empty, or on macOS a placeholder of
iCloud Drive whose content is not on this computer. Returns `folder`. The examples are
`:leipzig_ms758`, folios 228r to 231r of Leipzig, Universitätsbibliothek, Ms 758, a 14th-century Latin manuscript, from
CREMMA Medieval LAT (CC BY 4.0); and `:seshat_pages`, two pages to read region by region ([`read_pages_regions`](@ref)),
a page of an earlier version of Seshat's vignette, with a table of 15 rows, and a page of 12 formulas and their
numbers, bent as the page of an open book, without a transcription.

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
	mkpath(example.transcribed ? truth_folder : folder)
	for page in example.pages, file in (example.transcribed ? (joinpath(folder, page * ".jpg"), joinpath(truth_folder, page * ".xml")) : (joinpath(folder, page * ".jpg"),))
		on_disk(file) && continue
		partial = file * ".part"
		Downloads.download(example.url * basename(file), partial)
		mv(partial, file; force = true)
	end
	folder
end
