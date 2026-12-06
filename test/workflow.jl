# The workflow of Steps 1 to 4 on the example, folios 228r to 231r of Leipzig, Universitätsbibliothek, Ms 758, run when
# SESHAT_WORKFLOW=true, as on GitHub, on each system and matrix library (SESHAT_BLAS=MKL loads oneMKL): the lines found and
# the text read on each, against those of data/workflow.json, which Seshat found and read on an Apple M4 with OpenBLAS
# and Accelerate alike, as Kraken 7.2 finds and reads them; the error rates; then each step again on one page, compiled,
# its time, memory and allocations printed, its allocations within a limit a little above those GitHub's runners count
# (with bounds checked, as Pkg.test checks them), so that a change that allocates again in a loop fails here.

using LinearAlgebra
if get(ENV, "SESHAT_BLAS", "") == "MKL"
	@eval using MKL
end

@testset "the workflow of Steps 1 to 4 on the example" begin
	reference = JSON.parsefile(joinpath(DATA, "workflow.json"))
	println("Matrix library: ", Seshat.matrix_library(), ", ", BLAS.get_config(), "; Julia's threads: ", Threads.nthreads())
	folder = mktempdir()
	result = transcribe(:leipzig_ms758; folder)
	read = Dict(Seshat.page_stem(page.image) => [p.text for p in predictions]
		for (page, predictions) in zip(result.texts.pages, result.texts.predictions))
	@test Dict(stem => length(lines) for (stem, lines) in read) == reference["lines_found"]
	differing = [(stem, k, text, get(reference["texts"][stem], k, nothing))
		for stem in sort!(collect(keys(read))) for (k, text) in enumerate(read[stem]) if text != get(reference["texts"][stem], k, nothing)]
	for (stem, k, text, expected) in differing
		println("  ", stem, ", line ", k, "\n    read:     ", text, "\n    expected: ", expected)
	end
	@test isempty(differing)
	rates = [(r.name, r.count, r.cer, r.wer) for r in result.rates.rates]
	expected = [(r["name"], r["count"], r["cer"], r["wer"]) for r in reference["rates"]]
	@test length(rates) == length(expected) && all(a[1:2] == b[1:2] && isapprox(a[3], b[3]; atol = 1e-9) && isapprox(a[4], b[4]; atol = 1e-9)
		for (a, b) in zip(rates, expected))

	# each step again, on one page, compiled now: its time, memory and allocations
	one = mktempdir()
	mkpath(joinpath(one, "ground_truth"))
	page = "UBL_Ms758_228r"
	cp(joinpath(folder, page * ".jpg"), joinpath(one, page * ".jpg"))
	cp(joinpath(folder, "ground_truth", page * ".xml"), joinpath(one, "ground_truth", page * ".xml"))
	measured = Pair{String, NamedTuple}[]
	function step(f, name)
		s = @timed f()
		push!(measured, name => (time = s.time, mib = s.bytes / 2^20, allocations = Base.gc_alloc_count(s.gcstats)))
		s.value
	end
	doc = step(() -> document(one; benchmark = joinpath(one, "ground_truth")), "Step 1: Document")
	lines = step(() -> segment(doc), "Step 2: Segmentation")
	texts = step(() -> recognise(doc, lines), "Step 3: Recognition")
	step(() -> evaluate(doc, texts), "Step 4: Comparison with the benchmark")
	println("\nOne page, ", page, ", compiled: ", Seshat.matrix_library(), ", ", Threads.nthreads(), Threads.nthreads() == 1 ? " thread" : " threads")
	println(rpad("Step", 40), lpad("Time", 10), lpad("MiB", 10), lpad("Allocations", 14), lpad("Limit", 14))
	for (name, m) in measured
		limit = reference["allocation_limits"][name]
		println(rpad(name, 40), lpad(string(round(m.time; digits = 1), " s"), 10), lpad(round(Int, m.mib), 10),
			lpad(Seshat.grouped(m.allocations), 14), lpad(Seshat.grouped(limit), 14))
		@test m.allocations <= limit
	end
end
