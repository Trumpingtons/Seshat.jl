# The kernels whose speed rests on Julia knowing every type in them: tested by JET for calls decided at run time (a
# variable boxed by a closure, a type not inferred), and by AllocCheck for allocations, which the innermost of them must
# never make, whatever they are called on. A change that brings either back fails here, before its time is measured.
# In an environment of their own, as JET follows Julia's versions and Mooncake, in Seshat's tests, an older JET:
#     julia --project=test/performance -e 'using Pkg; Pkg.instantiate(); include("test/performance/runtests.jl")'

using Seshat, Test, Random, JET, AllocCheck

@testset "the kernels: no call decided at run time, no allocation" begin
	weights = reverse(Seshat.gaussian_kernel(5 / sqrt(2), 1, 28))
	symmetric = reverse(Seshat.gaussian_kernel(5 / sqrt(2), 0, 28))
	heat = rand(Xoshiro(1), Float32, 90, 120)
	out = similar(heat)
	buffer, sums = rand(Xoshiro(2), 200 + 56), zeros(200)
	@testset "the Sato filter's correlations, $(name)" for (name, w) in (("antisymmetric kernel", weights), ("symmetric kernel", symmetric))
		symmetry = Val(Seshat.kernel_symmetry(w))
		@test_opt target_modules = (Seshat,) Seshat.correlate_line!(sums, buffer, w, symmetry)
		@test_opt target_modules = (Seshat,) Seshat.correlate_columns!(out, heat, w, symmetry, false, 0.0)
		@test_opt target_modules = (Seshat,) Seshat.correlate_rows!(out, heat, w, symmetry, true, 0.0)
		@test isempty(check_allocs(Seshat.correlate_eight, (Vector{Float64}, Vector{Float64}, Int, typeof(symmetry))))
		@test isempty(check_allocs(Seshat.correlate_one, (Vector{Float64}, Vector{Float64}, Int, typeof(symmetry))))
	end
	@testset "NumPy's sum" begin
		@test_opt target_modules = (Seshat,) Seshat.numpy_sum(rand(Xoshiro(3), 300))
		@test isempty(check_allocs(Seshat.numpy_sum, (Vector{Float64},)))
	end
	@testset "the Sato filter, its matrices made once for all its scales" begin
		@test_opt target_modules = (Seshat,) Seshat.sato(heat)
		Seshat.sato(heat)
		@test (@allocations Seshat.sato(heat)) <= 700
	end
	@testset "the outline traced round a component" begin
		pixels = [(r, c) for r in 3:12 for c in 5:20 if (r - 7)^2 + (c - 12)^2 <= 30]
		@test_opt target_modules = (Seshat,) Seshat.boundary_tracing(pixels)
	end
	@testset "a direction of an LSTM" begin
		direction = Seshat.LSTMDirection(rand(Xoshiro(4), Float32, 128, 64), rand(Xoshiro(5), Float32, 128, 32), rand(Xoshiro(6), Float32, 128))
		@test_opt target_modules = (Seshat,) Seshat.run(direction, rand(Xoshiro(7), Float32, 64, 50))
	end
	@testset "an LSTM layer over many sequences, a step at a time together, $(vertical ? "vertical" : "horizontal")" for vertical in (true, false)
		direction(k) = Seshat.LSTMDirection(rand(Xoshiro(k), Float32, 128, 16), rand(Xoshiro(k + 1), Float32, 128, 32),
			rand(Xoshiro(k + 2), Float32, 128))
		layer = Seshat.BidirectionalLSTM(direction(8), direction(11), vertical)
		@test_opt target_modules = (Seshat,) layer(rand(Xoshiro(14), Float32, 20, 30, 16, 1))
	end
	@testset "the lines of a page through an LSTM layer together, each of its own length" begin
		direction(k) = Seshat.LSTMDirection(rand(Xoshiro(k), Float32, 128, 16), rand(Xoshiro(k + 1), Float32, 128, 32),
			rand(Xoshiro(k + 2), Float32, 128))
		layer = Seshat.BidirectionalLSTM(direction(15), direction(18))
		@test_opt target_modules = (Seshat,) Seshat.lstm_lines(layer, rand(Xoshiro(21), Float32, 40, 5, 16, 1), [40, 31, 25, 38, 12])
	end
	@testset "a convolution of stride 1, its patches a block at a time" begin
		layer = Seshat.Convolution(rand(Xoshiro(22), Float32, 13, 3, 8, 4), rand(Xoshiro(23), Float32, 4), (6, 1), (1, 1), :relu)
		@test_opt target_modules = (Seshat,) layer(rand(Xoshiro(24), Float32, 30, 12, 8, 1))
		@test isempty(check_allocs(Seshat.fill_patch!, (Matrix{Float32}, Matrix{Float32}, Int, Int, Int, Int, Int, Int)))
		@test isempty(check_allocs(Seshat.write_places!, (Array{Float32, 4}, Int, Matrix{Float32}, Int, Int, Int, Vector{Float32}, Symbol)))
	end
	@testset "a convolution and its max pooling in one pass" begin
		layer = Seshat.Convolution(rand(Xoshiro(28), Float32, 13, 3, 8, 4), rand(Xoshiro(29), Float32, 4), (6, 1), (1, 1), :relu)
		@test_opt target_modules = (Seshat,) Seshat.blocked_convolution(layer, rand(Xoshiro(30), Float32, 30, 12, 8, 1); pool = (2, 2))
		@test isempty(check_allocs(Seshat.write_pooled!, (Array{Float32, 4}, Int, Matrix{Float32}, Int, Int, Int, Int, Vector{Float32}, NTuple{2, Int})))
	end
	@testset "a convolution of 1 by 1, the image its own patch" begin
		layer = Seshat.Convolution(rand(Xoshiro(25), Float32, 1, 1, 8, 4), rand(Xoshiro(26), Float32, 4), (0, 0), (1, 1), :sigmoid)
		@test_opt target_modules = (Seshat,) layer(rand(Xoshiro(27), Float32, 30, 12, 8, 1))
	end
	@testset "the depthwise convolution and the GELU of PP-OCRv6" begin
		x, w = rand(Xoshiro(31), Float32, 16, 40, 12), rand(Xoshiro(32), Float32, 16, 3, 3)
		y = similar(x)
		@test_opt target_modules = (Seshat,) Seshat.depthwise!(y, w, x, (1, 1), (1, 1, 1, 1), Val(3), Val(3))
		@test isempty(check_allocs(Seshat.depthwise!, (Array{Float32, 3}, Array{Float32, 3}, Array{Float32, 3}, NTuple{2, Int}, NTuple{4, Int}, Val{3}, Val{3})))
		@test_opt target_modules = (Seshat,) Seshat.bias_activate!(y, rand(Xoshiro(33), Float32, 16), Val(:gelu))
		@test isempty(check_allocs(Seshat.erf32, (Float32,)))
	end
end
