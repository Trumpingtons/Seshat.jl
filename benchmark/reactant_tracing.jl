# Which operations Reactant.jl compiles, on which of its backends: one broadcast, one mapreduce, one mul!, one NNlib
# convolution and one KernelAbstractions kernel, each written as Seshat writes its layers, generic in the element type
# and in the arrays, compiled by Reactant for its backend, run, and its result compared with Julia's on the CPU. The
# kernel is compiled twice: as it is, and with Reactant's raising of kernels to XLA's operations (`raise = true`),
# which a TPU needs. Reactant compiles a kernel through CUDA.jl's compiler whatever its backend, so CUDA.jl is loaded
# when it is installed, on a computer without an NVIDIA GPU too. Run in an environment with Reactant, NNlib,
# KernelAbstractions and CUDA:
#
#     julia benchmark/reactant_tracing.jl           # Reactant's default backend: a GPU if it finds one, else the CPU
#     julia benchmark/reactant_tracing.jl cpu       # or gpu, tpu
#
# It prints the backend, Reactant's report of the devices it finds, and a row for each operation: whether it compiles,
# the largest difference from Julia's result relative to its largest value, the time of the compilation, and the first
# line of the error where it does not compile or run.

using Reactant, NNlib, KernelAbstractions, LinearAlgebra, Random, Printf
if Base.find_package("CUDA") !== nothing
	using CUDA
end

const BACKEND = get(ARGS, 1, "")
isempty(BACKEND) || Reactant.set_default_backend(BACKEND)

"""SiLU as a fused broadcast."""
silu(x) = x .* NNlib.sigmoid.(x)

"""The variance of each column, as a layer normalisation sums: a reduction over the first dimension."""
column_variance(x) = mapreduce(abs2, +, x .- sum(x; dims = 1) ./ size(x, 1); dims = 1) ./ size(x, 1)

"""A product into a matrix held beforehand, as Seshat's layers write theirs."""
product!(c, a, b) = (mul!(c, a, b); c)

"""A convolution of a batch of images, 3 by 3, padded by 1."""
convolution(x, w) = NNlib.conv(x, w; pad = 1)

@kernel function scale_add_kernel!(y, @Const(x), a)
	i = @index(Global)
	@inbounds y[i] = a * x[i] + y[i]
end

"""`y .= a .* x .+ y` by a KernelAbstractions kernel, on the backend of `y`'s arrays."""
function scale_add!(y, x, a)
	scale_add_kernel!(get_backend(y))(y, x, a; ndrange = length(y))
	y
end

"""
The row of `name`: `f` compiled by Reactant on `args` moved to its arrays (with `options`), run, and compared with
`f` run by Julia on the CPU.
"""
function row(name, f, args...; options...)
	expected = f(deepcopy.(args)...)
	moved = map(Reactant.to_rarray, args)
	try
		time = @elapsed compiled = Reactant.compile(f, moved; options...)
		result = Array(compiled(moved...))
		difference = maximum(abs, result .- expected) / maximum(abs, expected)
		(name, "yes", @sprintf("%.1e", difference), @sprintf("%.1f s", time), "")
	catch e
		message = first(split(sprint(showerror, e), '\n'))
		(name, "no", "", "", first(message, 160))
	end
end

rng = Xoshiro(1)
T = Float32
x, y = randn(rng, T, 256, 64), randn(rng, T, 256, 64)
a, b, c = randn(rng, T, 128, 256), randn(rng, T, 256, 64), zeros(T, 128, 64)
image, weight = randn(rng, T, 32, 32, 3, 4), randn(rng, T, 3, 3, 3, 8)

println("Reactant ", pkgversion(Reactant), ", Julia ", VERSION)
client = Reactant.XLA.default_backend()
println("backend: ", Reactant.XLA.platform_name(client), "; devices: ", join(Reactant.XLA.device_kind.(Reactant.devices()), ", "),
	"; CUDA.jl ", isdefined(@__MODULE__, :CUDA) ? "loaded" : "not loaded")
rows = [
	row("broadcast (SiLU)", silu, x),
	row("mapreduce (variance of columns)", column_variance, x),
	row("mul! (128x256 by 256x64)", product!, c, a, b),
	row("NNlib.conv (3x3, 3 to 8 channels)", convolution, image, weight),
	row("KernelAbstractions kernel", scale_add!, y, x, T(2)),
	row("KernelAbstractions kernel, raised", scale_add!, y, x, T(2); raise = true),
]
println()
println("| Operation | Compiles | Difference | Compilation | Error |")
println("|---|---|---|---|---|")
for r in rows
	println("| ", join(r, " | "), " |")
end
