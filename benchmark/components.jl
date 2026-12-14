# The time of PP-OCRv6 [Medium]'s training by its components: one batch of 8 lines of the Leipzig folios differentiated
# at 1 line at a time and at as many as Julia's threads, each with the matrix library's own threads at their default and
# at 1, in this one process, so that the four are measured on the same computer. For each, the fastest of 3 runs, and
# Julia's sampling profile of one run: its samples by component (the functions of the network), each split by where
# it was, in Julia's code, in the matrix library computing, waiting on the library's threads, or in the garbage
# collector, and the C functions the samples end in most. Run from Seshat's folder, after prepare.jl train-ppocrv6:
#
#     julia --project=benchmark --threads=auto benchmark/components.jl
#
# It prints to the standard output.

include("sources.jl")
using LinearAlgebra, Random, Printf
import Profile

const SS = Seshat
model = load_model(:ppocr_medium)
folder = joinpath(data_folder(), "leipzig")
files = filter(f -> endswith(f, ".xml"), readdir(joinpath(folder, "ground_truth"); join = true))
train, _ = SS.training_lines(model, files, :NFD)
train = filter(l -> SS.can_encode(model, l.text), train)
layers = Tuple(SS.network_layers(model))
lines = [SS.network_input(model, l.image) for l in train[1:8]]
xs = SS.padded_lines(lines)
lens = [SS.input_width(x) for x in lines]
targets = [SS.encode(model, l.text) for l in train[1:8]]
seeds = [rand(Xoshiro(k), UInt64) for k in 1:8]
gradient(n) = SS.batch_gradient(layers, xs, lens, targets, seeds; lines_at_once = n)

# --- The samples by component ----------------------------------------------------------------------------------------

# the logical components, by the innermost of these functions of Seshat's a sample is in
const COMPONENTS = [
	"dense!" => "Dense convolutions (stem), forward", "Dense" => "Dense convolutions (stem), forward",
	"dense_backward" => "Dense convolutions (stem), backward", "pointwise!" => "Pointwise convolutions, forward",
	"Pointwise" => "Pointwise convolutions, forward", "pointwise_backward!" => "Pointwise convolutions, backward",
	"depthwise!" => "Depthwise convolutions, forward", "Depthwise" => "Depthwise convolutions, forward",
	"depthwise_backward" => "Depthwise convolutions, backward", "gelu_with_derivative!" => "GELU, forward",
	"svtr_forward" => "SVTR attention blocks, forward", "svtr_backward!" => "SVTR attention blocks, backward",
	"layer_norm_forward" => "Layer norm, forward", "layer_norm_backward!" => "Layer norm, backward",
	"ctc_loss_and_gradient" => "CTC loss and gradient", "make_zero" => "Zeroed gradients", "add!" => "Adding the lines' gradients",
	"body_forward" => "Rest of the forward pass", "body_backward!" => "Rest of the backward pass"]
const COMPONENT = Dict(COMPONENTS)

matches(s, words) = any(w -> occursin(w, s), words)

"""Where a sample's innermost frame is: the matrix library computing or waiting, the garbage collector, or Julia."""
function place(frame)
	s = lowercase(string(frame.func, " ", frame.file))
	matches(s, ("yield", "futex", "pthread_cond", "pthread_mutex", "psynch", "sem_wait", "nanosleep", "usleep", "blas_thread_server", "exec_blas", "wait")) && return "waiting"
	matches(s, ("openblas", "mkl", "accelerate", "veclib", "libblas", "gemm", "gemv", "blas")) && return "matrix library"
	matches(s, ("gc-", "jl_gc", "gc_")) && return "garbage collector"
	"Julia"
end

"""The samples of the last profile, awake ones only, by component and by place, and the C functions they end in most."""
function components()
	data, lidict = Profile.retrieve()
	nmeta = Profile.nmeta
	table = Dict{String, Dict{String, Int}}()
	leaves = Dict{String, Int}()
	idle = 0
	start = 1
	for i in 2:length(data)
		(data[i] == 0 && data[i - 1] == 0) || continue
		sample = data[start:i - 2]
		start = i + 1
		length(sample) <= nmeta && continue
		sleeping = sample[end] == 2
		ips = sample[1:end - nmeta]
		if sleeping
			idle += 1
			continue
		end
		frames = reduce(vcat, (lidict[ip] for ip in ips if haskey(lidict, ip)); init = Base.StackTraces.StackFrame[])
		isempty(frames) && continue
		where = place(first(frames))
		component = "Outside the network"
		for f in frames
			name = string(f.func)
			if occursin("Seshat", string(f.file)) || name == "make_zero"
				c = get(COMPONENT, name, nothing)
				if c !== nothing
					component = c
					break
				end
			end
		end
		# a Julia thread with no line to work on waits for one
		component == "Outside the network" && where == "waiting" && (component = "Julia threads idle")
		row = get!(() -> Dict{String, Int}(), table, component)
		row[where] = get(row, where, 0) + 1
		first(frames).from_c && (key = string(first(frames).func, " (", basename(string(first(frames).file)), ")"); leaves[key] = get(leaves, key, 0) + 1)
	end
	awake = sum(sum(values(r)) for r in values(table); init = 0)
	@printf("%d samples awake, %d asleep\n", awake, idle)
	@printf("%-42s %8s %7s %9s %9s %9s %9s\n", "Component", "samples", "share", "Julia", "library", "waiting", "GC")
	for (component, row) in sort(collect(table); by = r -> -sum(values(last(r))))
		total = sum(values(row))
		part(k) = @sprintf("%.0f%%", 100 * get(row, k, 0) / total)
		@printf("%-42s %8d %6.1f%% %9s %9s %9s %9s\n", component, total, 100total / awake, part("Julia"), part("matrix library"),
			part("waiting"), part("garbage collector"))
	end
	println("The C functions the samples end in most:")
	for (k, v) in first(sort(collect(leaves); by = last, rev = true), 12)
		@printf("%8d %6.1f%%  %s\n", v, 100v / awake, k)
	end
end

library = join(unique(first(splitext(basename(l.libname))) for l in BLAS.get_config().loaded_libs), ", ")
default_threads = BLAS.get_num_threads()
println("Processor: ", Sys.cpu_info()[1].model, "; Julia threads: ", Threads.nthreads(), "; matrix library: ", library,
	", its own threads by default: ", default_threads, "; lines of ", maximum(lens), " columns at most (padded to ",
	size(xs[1], 1), ")")

for blas in (default_threads, 1), n in unique((1, Threads.nthreads()))
	BLAS.set_num_threads(blas)
	gradient(n)
	times = [@elapsed(gradient(n)) for _ in 1:3]
	@printf("\n=== matrix library's threads %d, lines at once %d: fastest of 3 %.2f s (%s)\n", blas, n, minimum(times),
		join((@sprintf("%.2f", t) for t in times), ", "))
	Profile.clear()
	Profile.init(n = 10^7, delay = 0.005)
	Profile.@profile gradient(n)
	components()
end
BLAS.set_num_threads(default_threads)
