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

"""
	host_array(x)

Whether `x` is an `Array` in the CPU's memory, or a view, reshaping or transpose of one: the loops written for the CPU
run on such arrays, and the reductions and broadcasts of every device on the others.
"""
host_array(x::Array) = true
host_array(x::AbstractArray) = (p = parent(x)) !== x && host_array(p)

"""
	elementwise!(f, out, a)
	elementwise!(f, out, a, b)

`f` of each value of `a` (and the value of `b` at the same place) written into `out`, which may be `a` or `b`: on
the CPU's arrays ([`host_array`](@ref)), by a loop whose places are independent (`@simd ivdep`), as fast as a loop
written for `f`, where a broadcast takes up to an eighth longer; on a device's, by a broadcast.
"""
function elementwise!(f, out::AbstractArray, a::AbstractArray)
	if host_array(out) && host_array(a)
		@inbounds @simd ivdep for i in eachindex(out, a)
			out[i] = f(a[i])
		end
	else
		out .= f.(a)
	end
	out
end

function elementwise!(f, out::AbstractArray, a::AbstractArray, b::AbstractArray)
	if host_array(out) && host_array(a) && host_array(b)
		@inbounds @simd ivdep for i in eachindex(out, a, b)
			out[i] = f(a[i], b[i])
		end
	else
		out .= f.(a, b)
	end
	out
end

"""
`src` written into `dest`, each value turned into `dest`'s element type: of bfloat16, from its bits ([`widened`](@ref)),
so that the broadcast compiles on every device, OpenCL's among them, whose compilers take no bfloat16 values.
"""
widen!(dest::AbstractArray, src::AbstractArray) = (dest .= src)
widen!(dest::AbstractArray, src::AbstractArray{BFloat16}) = (dest .= widened.(bfloat16_bits(src)))

"""The Float32 of the bfloat16 whose bits are `bits`, exactly: bfloat16 is Float32 cut to its first 16 bits."""
widened(bits::UInt16) = reinterpret(Float32, UInt32(bits) << 16)

"""
The bits of the bfloat16 values of `x`, as `UInt16`, in an array of its kind without copying it; of a view, the view
of its parent's bits.
"""
bfloat16_bits(x::AbstractArray{BFloat16}) = reinterpret(UInt16, x)
bfloat16_bits(x::SubArray{BFloat16}) = view(bfloat16_bits(parent(x)), parentindices(x)...)

"""
	padded_group(items, size, filler)

`items` followed by `filler` up to `size` of them, so that every group of a device's work is of one size and keeps
the shapes of its arrays; `items` as they are when there are `size` or more.
"""
padded_group(items::AbstractVector, size::Int, filler) =
	length(items) >= size ? items : [items; fill(filler, size - length(items))]
