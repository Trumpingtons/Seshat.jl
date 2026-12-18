# The keys and values a decoder's layers have computed of the tokens written so far, shared by every decoder that writes a
# token at a time (TrOCR's, RoBERTa's, PaddleOCR-VL's): grown as the text grows on the CPU, of one shape on a device,
# and reordered between the beams of a beam search.

"""
	KeyValueCache(like, layers, rows, places, beams = 1)

The keys and values a decoder's layers have computed of the tokens written so far, of any decoder: `keys[l]` and
`values[l]` (rows, places, beams) of layer `l`, the first `length` places of each beam written; and an array of their
size (`spare`), into which [`reorder!`](@ref) copies them between beams. Made of zeros of the kind of `like` (the CPU's
arrays or a device's), so that the places not written are zeros where a causal mask hides them
([`hide_later_keys!`](@ref)).
"""
mutable struct KeyValueCache{A <: AbstractArray{<:Any, 3}}
	keys::Vector{A}
	values::Vector{A}
	spare::A
	length::Int
end

function KeyValueCache(like::AbstractArray, layers::Int, rows::Int, places::Int, beams::Int = 1)
	room() = zeros_like(like, rows, places, beams)
	KeyValueCache([room() for _ in 1:layers], [room() for _ in 1:layers], zeros_like(like, rows, 0, beams), 0)
end

"""
The keys and values of layer `l` of a cache of one beam, as matrices (rows, places), the cache's own arrays
reshaped: a decoder of one beam works on them as on matrices.
"""
function one_beam(cache::KeyValueCache, l::Int)
	keys, values = cache.keys[l], cache.values[l]
	size(keys, 3) == 1 || throw(ArgumentError("The cache has $(size(keys, 3)) beams."))
	reshape(keys, size(keys, 1), size(keys, 2)), reshape(values, size(values, 1), size(values, 2))
end

"""
The places of a cache at first, for texts of up to `most` tokens: on the CPU `places` (no more than `most`), more as
the text grows ([`make_room!`](@ref)); on a device all `most`, so that the cache keeps one shape.
"""
cache_room(like::AbstractArray, places::Int, most::Int) = host_array(like) ? min(places, most) : most

"""Room in `cache` for `places` places, twice as many when it has too few, the places written copied."""
function make_room!(cache::KeyValueCache, places::Int)
	rows, room, beams = size(cache.keys[1])
	room >= places && return cache
	longer = max(places, 2room)
	written = 1:cache.length
	for arrays in (cache.keys, cache.values), l in eachindex(arrays)
		grown = zeros_like(arrays[l], rows, longer, beams)
		view(grown, :, written, :) .= view(arrays[l], :, written, :)
		arrays[l] = grown
	end
	cache
end

"""
The cache of each beam taken from the beam `from[b]`, as transformers reorders its cache after each step: the first
`places` places, those written, copied into the spare array, which then takes the place of the array copied, which
becomes the spare; nothing copied when each beam continues itself.
"""
function reorder!(cache::KeyValueCache, from::AbstractVector{Int}, places::Int = cache.length)
	from == eachindex(from) && return cache
	for arrays in (cache.keys, cache.values), l in eachindex(arrays)
		array = arrays[l]
		size(cache.spare) == size(array) || (cache.spare = zeros_like(array, size(array)...))
		spare = cache.spare
		rows, room = size(array, 1), size(array, 2)
		for (b, f) in enumerate(from)
			copyto!(spare, (b - 1) * rows * room + 1, array, (f - 1) * rows * room + 1, rows * places)
		end
		arrays[l], cache.spare = spare, array
	end
	cache
end
