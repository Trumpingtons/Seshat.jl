# Writes results.md beside results.csv: for each case on each device, its latest run, and in brackets the latest run of
# another version or commit of Seshat before it on the same device, so that a change shows in every measure. Run from Seshat's folder, after run.jl:
#
#     julia --project=benchmark benchmark/report.jl
#
# The folder is SESHAT_BENCHMARK_RESULTS (by default reports/seshat-benchmark in the Pollis Cabinet).

using DelimitedFiles, Printf

results = get(ENV, "SESHAT_BENCHMARK_RESULTS", joinpath(homedir(), "Documents", "PollisCabinet", "reports", "seshat-benchmark"))
csv = joinpath(results, "results.csv")
isfile(csv) || error("No results in $results: run run.jl first.")
cells, header = readdlm(csv, ',', String; header = true, quotes = true)
column = Dict(name => k for (k, name) in enumerate(vec(header)))
rows = [Dict(name => cells[i, k] for (name, k) in column) for i in axes(cells, 1)]

value(row, name) = (s = get(row, name, ""); isempty(s) ? nothing : parse(Float64, s))
version(row) = row["seshat"] * (isempty(row["commit"]) ? "" : " " * row["commit"])
# the device of a row: its backend, or the device column of a results.csv of an earlier version ("CPU")
backend(row) = lowercase(get(row, "backend", get(row, "device", "cpu")))

# The measures shown: their column, their title and how each value is written
const MEASURES = [
	("cer", "CER", x -> @sprintf("%.2f%%", 100x)),
	("wer", "WER", x -> @sprintf("%.2f%%", 100x)),
	("first_s", "First Run (s)", x -> @sprintf("%.1f", x)),
	("warm_s", "Warm Run (s)", x -> @sprintf("%.2f", x)),
	("epoch_s", "Epoch (s)", x -> @sprintf("%.1f", x)),
	("peak_rss_mb", "Peak Memory (MB)", x -> @sprintf("%.0f", x)),
	("allocated_mb", "Allocated (MB)", x -> @sprintf("%.0f", x)),
	("gc_share", "GC Time", x -> @sprintf("%.1f%%", 100x)),
	("device_memory_mb", "Device Memory (MB)", x -> @sprintf("%.0f", x)),
	("transfer_s", "Transfers (s)", x -> @sprintf("%.2f", x)),
]

function cell(latest, earlier, name, show)
	x = value(latest, name)
	x === nothing && return "–"
	y = earlier === nothing ? nothing : value(earlier, name)
	y === nothing ? show(x) : "$(show(x)) ($(show(y)))"
end

# The cases in the order sources.jl lists them, then any it no longer lists
listed = [m[1] for m in eachmatch(r"Case\(\"([^\"]+)\"", read(joinpath(@__DIR__, "sources.jl"), String))]
ran = unique(row["case"] for row in rows)
cases = [filter(in(ran), listed); filter(!in(listed), ran)]
# the measures some run has, the device's own shown only once a run on a device has them
shown = filter(m -> any(row -> value(row, m[1]) !== nothing, rows), MEASURES)
open(joinpath(results, "results.md"), "w") do io
	println(io, "# Seshat's Benchmark\n")
	last_row = rows[end]
	println(io, "Measured on ", last_row["cpu"], ", ", last_row["memory_gb"], " GB, ", last_row["threads"], " threads, Julia ", last_row["julia"],
		". In brackets, the latest run of the case with another version or commit of Seshat.\n")
	println(io, "| Case | Device | Seshat | ", join((m[2] for m in shown), " | "), " |")
	println(io, "|", repeat("---|", 3 + length(shown)))
	for case in cases, device in unique(backend(row) for row in rows if row["case"] == case)
		runs = filter(row -> row["case"] == case && backend(row) == device, rows)
		latest = runs[end]
		before = filter(row -> version(row) != version(latest), runs)
		earlier = isempty(before) ? nothing : before[end]
		name = isempty(get(latest, "device_name", "")) ? device : "$device, $(latest["device_name"])"
		println(io, "| ", case, " | ", name, " | ", version(latest), earlier === nothing ? "" : " (" * version(earlier) * ")", " | ",
			join((cell(latest, earlier, m[1], m[3]) for m in shown), " | "), " |")
	end
end
println("Written ", joinpath(results, "results.md"))
