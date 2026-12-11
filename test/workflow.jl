# The workflow of Steps 1 to 5, without the Layout Phase, on the example, folios 228r to 231r of Leipzig,
# Universitätsbibliothek, Ms 758: on its page 228r with SESHAT_WORKFLOW=true, as on GitHub, on each system and matrix library
# (oneMKL, which Seshat loads on Intel and AMD processors, or OpenBLAS with SESHAT_BLAS=OpenBLAS), and on its seven pages with SESHAT_WORKFLOW=all, on the Mac before a release.
#
# Each step is run once, Step 4 with each model, and its time, the part of it Julia spent compiling, the time without it,
# its garbage collection, memory and allocations are printed. The lines found and the text read on each page are checked
# against those of data/workflow.json, which Seshat found and read on an Apple M4 with OpenBLAS and Accelerate alike, as
# Kraken 7.2 finds and reads them, and the lines found read by PP-OCRv6 [Medium] against the texts Kraken 7.2 reads on the
# same lines with one PyTorch thread; on the seven pages, the error rates of each too, which are of the seven pages.
#
# On the seven pages, each step is then run again on page 228r alone, compiled, and its allocations are checked against a
# limit a little above those GitHub's runners count (with bounds checked, as Pkg.test checks them), so that a change that
# allocates again in a loop fails. On the first run, its allocations count Julia's compiling too, so are not checked.

using LinearAlgebra

@testset "the workflow of Steps 1 to 5 on the example" begin
	reference = JSON.parsefile(joinpath(DATA, "workflow.json"))
	all_pages = get(ENV, "SESHAT_WORKFLOW", "") == "all"
	page = "UBL_Ms758_228r"
	println("Matrix library: ", Seshat.matrix_library(), ", ", BLAS.get_config(), "; Julia's threads: ", Threads.nthreads(),
		"; pages: ", all_pages ? "all seven" : page)
	example = Seshat.example_document(:leipzig_ms758, mktempdir())
	# the page alone, with its authoritative transcription
	function page_alone()
		one = mktempdir()
		mkpath(joinpath(one, "ground_truth"))
		cp(joinpath(example, page * ".jpg"), joinpath(one, page * ".jpg"))
		cp(joinpath(example, "ground_truth", page * ".xml"), joinpath(one, "ground_truth", page * ".xml"))
		one
	end

	# each step of the workflow on the pages of `folder`, timed
	measured = Pair{String, NamedTuple}[]
	function step(f, name)
		s = @timed f()
		# Julia 1.11 and later say how much of the time went on compiling
		compiling = hasproperty(s, :compile_time) ? s.compile_time : NaN
		push!(measured, name => (time = s.time, compiling, gc = s.gctime, mib = s.bytes / 2^20, allocations = Base.gc_alloc_count(s.gcstats)))
		s.value
	end
	function steps(folder)
		doc = step(() -> document(folder; benchmark = joinpath(folder, "ground_truth")), "Step 1: Document")
		lines = step(() -> segment(doc), "Step 3: Segmentation")
		texts = step(() -> recognise(doc, lines), "Step 4: Recognition")
		ppocr = step(() -> recognise(doc, lines; model = :ppocr_medium), "Step 4: Recognition, PP-OCRv6 [Medium]")
		rates = step(() -> evaluate(doc, texts), "Step 5: Comparison with the benchmark")
		(; doc, lines, texts, ppocr, rates)
	end
	seconds(t) = isnan(t) ? "-" : string(round(t; digits = 1), " s")
	# the steps measured, printed, their allocations checked against their limits when `limits`
	function report(title, limits)
		println("\n", title, ": ", Seshat.matrix_library(), ", ", Threads.nthreads(), Threads.nthreads() == 1 ? " thread" : " threads")
		println(rpad("Step", 40), lpad("Time", 10), lpad("Compiling", 11), lpad("Without", 10), lpad("GC", 9), lpad("MiB", 8),
			lpad("Allocations", 14), limits ? lpad("Limit", 14) : "")
		for (name, m) in measured
			print(rpad(name, 40), lpad(seconds(m.time), 10), lpad(seconds(m.compiling), 11), lpad(seconds(m.time - m.compiling), 10),
				lpad(seconds(m.gc), 9), lpad(round(Int, m.mib), 8), lpad(Seshat.grouped(m.allocations), 14))
			if limits
				limit = reference["allocation_limits"][name]
				println(lpad(Seshat.grouped(limit), 14))
				@test m.allocations <= limit
			else
				println()
			end
		end
		empty!(measured)
	end

	folder = all_pages ? example : page_alone()
	stems = all_pages ? collect(keys(reference["lines_found"])) : [page]
	result = steps(folder)
	report(all_pages ? "The seven pages, with compiling" : "Page 228r, with compiling", false)

	read = Dict(Seshat.page_stem(page.image) => [p.text for p in predictions]
		for (page, predictions) in zip(result.texts.pages, result.texts.predictions))
	@test Dict(stem => length(lines) for (stem, lines) in read) == Dict(stem => reference["lines_found"][stem] for stem in stems)
	differing = [(stem, k, text, get(reference["texts"][stem], k, nothing))
		for stem in sort!(collect(keys(read))) for (k, text) in enumerate(read[stem]) if text != get(reference["texts"][stem], k, nothing)]
	for (stem, k, text, expected) in differing
		println("  ", stem, ", line ", k, "\n    read:     ", text, "\n    expected: ", expected)
	end
	@test isempty(differing)
	if all_pages
		rates = [(r.name, r.count, r.cer, r.wer) for r in result.rates.rates]
		expected = [(r["name"], r["count"], r["cer"], r["wer"]) for r in reference["rates"]]
		@test length(rates) == length(expected) && all(a[1:2] == b[1:2] && isapprox(a[3], b[3]; atol = 1e-9) && isapprox(a[4], b[4]; atol = 1e-9)
			for (a, b) in zip(rates, expected))
	end

	@testset "the lines found read by PP-OCRv6 [Medium], as Kraken 7.2 reads them" begin
		kraken = reference["ppocr"]
		read = Dict(Seshat.page_stem(page.image) => [p.text for p in predictions]
			for (page, predictions) in zip(result.ppocr.pages, result.ppocr.predictions))
		differing = [(stem, k, text, get(kraken["texts"][stem], k, nothing))
			for stem in sort!(collect(keys(read))) for (k, text) in enumerate(read[stem]) if text != get(kraken["texts"][stem], k, nothing)]
		for (stem, k, text, expected) in differing
			println("  PP-OCRv6, ", stem, ", line ", k, "\n    read:     ", text, "\n    Kraken:   ", expected)
		end
		@test Dict(stem => length(lines) for (stem, lines) in read) == Dict(stem => length(kraken["texts"][stem]) for stem in stems)
		@test isempty(differing)
		if all_pages
			rates = [(r.name, r.count, r.cer, r.wer) for r in evaluate(result.doc, result.ppocr; alone = false).rates]
			expected = [(r["name"], r["count"], r["cer"], r["wer"]) for r in kraken["rates"]]
			@test length(rates) == length(expected) && all(a[1:2] == b[1:2] && isapprox(a[3], b[3]; atol = 1e-9) && isapprox(a[4], b[4]; atol = 1e-9)
				for (a, b) in zip(rates, expected))
		end
	end

	# on the seven pages, each step again on page 228r alone, compiled now, its allocations within their limits
	if all_pages
		steps(page_alone())
		report("Page 228r, compiled", true)
	end
end
