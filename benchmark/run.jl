# Seshat's benchmark: each case in a Julia process of its own, so that its peak memory and its time to the first result
# are its own, each giving one row of results.csv: the error rates, the times (loading, first run with compilation,
# median of the warm runs, by stage), the memory allocated and the share of it in garbage collection, the peak memory,
# and the disk taken by its models, its output and Julia's depot. On a device other than the CPU, also the device's name
# and memory, the most memory in use on it after each stage, and the time and bytes of the arrays moved between the
# computer's memory and the device's. Run from Seshat's folder, after prepare.jl:
#
#     julia --project=benchmark --threads=auto benchmark/run.jl                  # every case but the sweep
#     julia --project=benchmark --threads=auto benchmark/run.jl transcription    # the cases of a kind
#     julia --project=benchmark --threads=auto benchmark/run.jl russian-trocr    # one case
#     julia --project=benchmark --threads=auto benchmark/run.jl sweep            # training at 1, 2, 4 and 8 lines at once
#
# Each case runs with the threads given to this process; a case of the sweep with more lines at once than threads is
# left out. The device is SESHAT_BENCHMARK_DEVICE: cpu, the default, or cuda, rocm, oneapi, metal, opencl or reactant,
# whose package (CUDA.jl, AMDGPU.jl...) is loaded from Julia's default environment, where it is installed:
#
#     SESHAT_BENCHMARK_DEVICE=metal julia --project=benchmark --threads=auto benchmark/run.jl transcription
#
# The results are added to results.csv in SESHAT_BENCHMARK_RESULTS; a results.csv of fewer columns is rewritten with
# those of this version, its rows as they were.

const STARTED = time()
include("sources.jl")
using LinearAlgebra
using DelimitedFiles: readdlm

# --- Device -----------------------------------------------------------------------------------------------------------

const BACKEND = Symbol(lowercase(get(ENV, "SESHAT_BENCHMARK_DEVICE", "cpu")))

# the package of the device, loaded before the device is asked for
if BACKEND !== :cpu
	kind = findfirst(k -> k.device === BACKEND, Seshat.DEVICE_KINDS)
	kind === nothing && error("SESHAT_BENCHMARK_DEVICE is cpu, $(join((k.device for k in Seshat.DEVICE_KINDS), ", ")), not $BACKEND.")
	Core.eval(Main, :(using $(Symbol(Seshat.DEVICE_KINDS[kind].package))))
end
const DEVICE = Seshat.seshat_device(BACKEND)

"""The most memory in use on the device seen so far, in bytes, sampled after each stage (`missing` for the CPU)."""
const DEVICE_MEMORY_SEEN = Ref{Union{Int, Missing}}(missing)
function sample_device_memory()
	used = Seshat.device_memory_used(DEVICE)
	used === missing || (DEVICE_MEMORY_SEEN[] = DEVICE_MEMORY_SEEN[] === missing ? used : max(DEVICE_MEMORY_SEEN[], used))
	nothing
end

# --- Disk -------------------------------------------------------------------------------------------------------------

disk_bytes(path) = isfile(path) ? filesize(path) : isdir(path) ?
	sum((filesize(joinpath(root, f)) for (root, _, files) in walkdir(path) for f in files); init = 0) : 0

megabytes(bytes) = round(bytes / 2^20; digits = 1)

function depot_gigabytes()
	depot = first(DEPOT_PATH)
	round(sum(disk_bytes(joinpath(depot, d)) for d in ("packages", "artifacts", "compiled")) / 2^30; digits = 2)
end

model_bytes(name::Symbol) = try disk_bytes(model_path(name)) catch; 0 end

"""The file of the matrix library the session runs, as libmkl_rt or libopenblas64_."""
blas_library() = join(unique(first(splitext(basename(l.libname))) for l in BLAS.get_config().loaded_libs), ", ")

# --- Results ----------------------------------------------------------------------------------------------------------

# backend: the device's symbol; compilation_s: the first run's time beyond the median warm run's (for training, the first
# epoch's beyond the mean of the others), compilation mostly; device_memory_mb: the most memory in use on the device
# after each stage; transfer_s and transfer_mb: the arrays moved between the computer's memory and the device's
const COLUMNS = ["timestamp", "case", "kind", "set", "recognition", "segmentation", "seshat", "commit", "julia", "threads",
	"cpu", "memory_gb", "backend", "device_name", "device_memory_gb", "pages", "lines", "characters", "cer", "wer", "using_s",
	"load_s", "first_s", "warm_s", "compilation_s", "segmentation_s", "recognition_s", "epoch_s", "allocated_mb", "gc_share",
	"peak_rss_mb", "device_memory_mb", "transfer_s", "transfer_mb", "model_mb", "output_mb", "depot_gb", "notes"]

# the columns of earlier versions renamed in this one, with their values: device ("CPU") is backend ("cpu")
const RENAMED = Dict("device" => "backend" => lowercase)

csv_field(x) = x === nothing || x === missing ? "" : x isa AbstractFloat ? string(round(x; sigdigits = 5)) :
	(s = string(x); occursin(r"[,\"\n]", s) ? "\"" * replace(s, "\"" => "\"\"") * "\"" : s)

"""results.csv rewritten with the columns of this version when its own are others, each row with its values."""
function upgrade_columns(file)
	cells, header = readdlm(file, ',', String; header = true, quotes = true)
	vec(header) == COLUMNS && return
	rows = map(axes(cells, 1)) do i
		row = Dict{String, Any}()
		for (k, name) in enumerate(vec(header))
			new, convert = get(RENAMED, name, name => identity)
			row[new] = convert(cells[i, k])
		end
		row
	end
	open(file, "w") do io
		println(io, join(COLUMNS, ","))
		foreach(row -> println(io, join([csv_field(get(row, c, nothing)) for c in COLUMNS], ",")), rows)
	end
end

function append_row(row::Dict)
	folder = results_folder()
	mkpath(folder)
	file = joinpath(folder, "results.csv")
	new = !isfile(file)
	new || upgrade_columns(file)
	open(file, "a") do io
		new && println(io, join(COLUMNS, ","))
		println(io, join([csv_field(get(row, c, nothing)) for c in COLUMNS], ","))
	end
	file
end

function seshat_commit()
	folder = pkgdir(Seshat)
	try
		commit = readchomp(`git -C $folder rev-parse --short HEAD`)
		isempty(readchomp(`git -C $folder status --porcelain -- src`)) ? commit : commit * "+changes"
	catch
		""
	end
end

# --- Work of a case ---------------------------------------------------------------------------------------------------

"""The authoritative transcription of a page, as lines or as one text."""
truth(page) = page.lines !== nothing ? [l.text for l in page.lines] :
	page.alto !== nothing ? [l.text for l in read_page(page.alto).lines] : [page.text]

"""Every page of `set` read: the lines given, or a whole line image, or the lines found; with the seconds of each stage."""
function transcribe_set(c::Case, recogniser, segmenter, set)
	segmentation_s, recognition_s, lines_read = 0.0, 0.0, 0
	texts = map(set.pages) do page
		image = read_image(page.image)
		lines = if page.lines !== nothing
			page.lines
		elseif c.set == "arabic"
			[whole_line(image, "l")]
		else
			found = nothing
			segmentation_s += @elapsed found = segment(segmenter, image).lines
			found
		end
		read = nothing
		recognition_s += @elapsed read = recognise(recogniser, image, lines; base_direction = c.set == "arabic" ? :R : nothing)
		lines_read += length(read)
		[p.text for p in read]
	end
	(texts = texts, segmentation_s = segmentation_s, recognition_s = recognition_s, lines = lines_read)
end

function scores(c::Case, set, texts)
	read, truths = reduce(vcat, texts), reduce(vcat, truth.(set.pages))
	if c.form == :NFKC
		e = error_rates(letters_digits(join(read)), letters_digits(join(truths)); form = :NFC)
		(cer = e.cer, wer = nothing, characters = e.characters)
	else
		e = error_rates(read, truths; form = c.form)
		(cer = e.cer, wer = e.wer, characters = e.characters)
	end
end

function run_case(c::Case)
	row = Dict{String, Any}("timestamp" => Dates.format(now(), "yyyy-mm-ddTHH:MM:SS"), "case" => c.name, "kind" => c.kind,
		"set" => c.set, "recognition" => something(c.recognition, ""), "segmentation" => something(c.segmentation, ""),
		"seshat" => string(pkgversion(Seshat)), "commit" => seshat_commit(), "julia" => string(VERSION),
		"threads" => Threads.nthreads(), "cpu" => Sys.cpu_info()[1].model, "memory_gb" => round(Sys.total_memory() / 2^30; digits = 1),
		"backend" => string(BACKEND), "device_name" => Seshat.device_name(DEVICE),
		"device_memory_gb" => (m = Seshat.device_memory(DEVICE); m === missing ? nothing : round(m / 2^30; digits = 1)),
		"using_s" => time() - STARTED, "depot_gb" => get(ENV, "SESHAT_BENCHMARK_DEPOT_GB", ""))
	row["model_mb"] = megabytes(sum(model_bytes(m) for m in (c.recognition, c.segmentation) if m !== nothing; init = 0))
	if c.kind in ("training", "sweep")
		output = mktempdir(results_folder(); prefix = c.name * "-")
		first = @timed fine_tune(:leipzig_ms758; model = c.recognition, folder = joinpath(data_folder(), "leipzig"),
			sets = LEIPZIG_SETS, epochs = TRAINING_EPOCHS, output, lines_at_once = something(c.lines_at_once, :auto), device = DEVICE)
		sample_device_memory()
		result = first.value
		rates = result.test.rates
		row["first_s"] = first.time
		row["allocated_mb"] = megabytes(first.bytes)
		row["gc_share"] = first.gctime / first.time
		epochs = [e.seconds for e in result.report.epochs]
		row["epoch_s"] = mean(epochs)
		row["compilation_s"] = length(epochs) > 1 ? epochs[1] - mean(epochs[2:end]) : nothing
		row["lines"] = length(result.lines.training)
		row["cer"], row["wer"] = rates.tuned.cer, rates.tuned.wer
		row["notes"] = "$(TRAINING_EPOCHS) epochs, $(length(result.lines.training)) training lines, $(length(result.lines.held_out)) held out; base CER $(round(100rates.base.cer; digits = 2))%; $(something(c.lines_at_once, "default")) lines at once; $(blas_library())"
		row["output_mb"] = megabytes(disk_bytes(output))
		rm(output; recursive = true)
	else
		set = read_set(c.set)
		row["pages"] = length(set.pages)
		loaded = @timed (recogniser = c.recognition === nothing ? nothing : load_model(c.recognition; device = DEVICE),
			segmenter = c.segmentation === nothing ? nothing : load_segmenter(c.segmentation; device = DEVICE))
		row["load_s"] = loaded.time
		sample_device_memory()
		recogniser, segmenter = loaded.value
		work = c.kind == "layout" ? () -> [analyse_layout(segmenter, read_image(p.image)) for p in set.pages] :
			() -> transcribe_set(c, recogniser, segmenter, set)
		first = @timed work()
		sample_device_memory()
		row["first_s"] = first.time
		warm = [(r = @timed(work()); sample_device_memory(); r) for _ in 1:c.repeats]
		runs = isempty(warm) ? [first] : warm
		row["warm_s"] = isempty(warm) ? nothing : median(r.time for r in warm)
		row["compilation_s"] = isempty(warm) ? nothing : first.time - row["warm_s"]
		row["allocated_mb"] = megabytes(median(r.bytes for r in runs))
		row["gc_share"] = median(r.gctime / r.time for r in runs)
		if c.kind == "layout"
			row["notes"] = "$(sum(length, first.value)) regions"
		else
			stage = isempty(warm) ? first.value : warm[end].value
			row["segmentation_s"] = c.segmentation === nothing ? nothing : stage.segmentation_s
			row["recognition_s"] = stage.recognition_s
			row["lines"] = first.value.lines
			s = scores(c, set, first.value.texts)
			row["cer"], row["wer"], row["characters"] = s.cer, s.wer, s.characters
		end
	end
	row["peak_rss_mb"] = megabytes(Sys.maxrss())
	if BACKEND !== :cpu
		moved = Seshat.transfers()
		row["device_memory_mb"] = DEVICE_MEMORY_SEEN[] === missing ? nothing : megabytes(DEVICE_MEMORY_SEEN[])
		row["transfer_s"], row["transfer_mb"] = moved.seconds, megabytes(moved.bytes)
	end
	file = append_row(row)
	println(c.name, ": CER ", get(row, "cer", nothing) === nothing ? "-" : string(round(100 * row["cer"]; digits = 2), "%"),
		", first ", round(row["first_s"]; digits = 1), " s", haskey(row, "warm_s") && row["warm_s"] !== nothing ?
		", warm $(round(row["warm_s"]; digits = 2)) s" : "", ", peak ", row["peak_rss_mb"], " MB → ", file)
end

# --- Driver -----------------------------------------------------------------------------------------------------------

if length(ARGS) == 2 && ARGS[1] == "--case"
	run_case(case(ARGS[2]))
else
	chosen = isempty(ARGS) ? filter(c -> c.kind != "sweep", CASES) : [c for c in CASES if c.name in ARGS || c.kind in ARGS]
	skipped = filter(c -> something(c.lines_at_once, 0) > Threads.nthreads(), chosen)
	isempty(skipped) || println("Left out, with more lines at once than the $(Threads.nthreads()) threads: ", join((c.name for c in skipped), ", "))
	filter!(c -> something(c.lines_at_once, 0) <= Threads.nthreads(), chosen)
	isempty(chosen) && error("No case matches $(join(ARGS, ", ")): the cases are $(join([c.name for c in CASES], ", ")).")
	depot = depot_gigabytes()
	failed = String[]
	for c in chosen
		command = `$(Base.julia_cmd()) --startup-file=no --project=$(@__DIR__) --threads=$(Threads.nthreads()) $(@__FILE__) --case $(c.name)`
		ok = success(pipeline(addenv(command, "SESHAT_BENCHMARK_DEPOT_GB" => string(depot)); stdout, stderr))
		ok || push!(failed, c.name)
	end
	isempty(failed) || println("Failed: ", join(failed, ", "))
end
