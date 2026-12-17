# The element type of a network's arrays and the type its sums are accumulated in. A network's layers take the element
# type and the types of their arrays as parameters, so that the same code runs on arrays of `Float32` or of a narrower
# type, in the CPU's memory or a device's.

"""
	accumulate_type(T)

The type in which sums and products of values of type `T` are accumulated: `T` itself for `Float32` and `Float64`, and
`Float32` for narrower types, such as bfloat16 and `Float16`, as cuBLAS and PyTorch accumulate them.
"""
accumulate_type(::Type{T}) where {T <: AbstractFloat} = sizeof(T) >= 4 ? T : Float32

"""An array of zeros like `x`, of its element type and kind (in the CPU's memory or a device's), of size `dims`."""
zeros_like(x::AbstractArray, dims::Integer...) = fill!(similar(x, dims...), zero(eltype(x)))

"""
A copy of the array `x` in its accumulation type ([`accumulate_type`](@ref)), as training holds the weights it changes:
of bfloat16 in Float32, exactly, as bfloat16 is Float32 cut to its first 16 bits.
"""
accumulate_copy(x::AbstractArray{T}) where {T} = accumulate_type(T) === T ? copy(x) : accumulate_type(T).(x)
