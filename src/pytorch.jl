# PyTorch's files of weights, as `torch.save` writes them (`pytorch_model.bin`, `.pth`): a ZIP archive of the pickle
# `data.pkl`, which holds the dictionary of tensors, and one file of values for each storage (`data/0`, `data/1`, ...),
# stored without compression. Read without Python or PyTorch: the archive's central directory, then the pickle, run
# by a machine of the opcodes `torch.save` writes (protocol 2 and later), whose tensors come from their storages. And
# written as `torch.save` writes them: the pickle of the object, of protocol 2, its tensors as storages of their own.

"""A function or class a pickle names (`GLOBAL`), by its module and name, as `collections` `OrderedDict`."""
struct PickleGlobal
	mod::String
	name::String
end

"""The storage of a pickle of PyTorch: the name of its file (`key`) and the kind of its values (`kind`, as `FloatStorage`)."""
struct PickleStorage
	key::String
	kind::String
end

"""
An object a pickle builds by calling `callable` with `arguments`, kept as it is when Seshat need not build it, and the
`state` the pickle then gives it (`BUILD`: the `__dict__` of a Python object, as a PyTorch module's `_parameters`,
`_buffers` and `_modules`), when it is asked for, or `nothing`.
"""
mutable struct PickleObject
	callable::Any
	arguments::Any
	state::Any
end

PickleObject(callable, arguments) = PickleObject(callable, arguments, nothing)

"""A tensor of 64-bit integers of a pickle of PyTorch (a `LongStorage`): its shape and its values in PyTorch's order."""
struct LongTensor
	shape::Vector{Int}
	values::Vector{Int64}
end

"""
A dictionary of a pickle with its entries in order: Python's `dict`, or with `ordered`, `collections.OrderedDict`, as a
`state_dict` is, written in that order.
"""
struct PickleDict
	entries::Vector{Pair{Any, Any}}
	ordered::Bool
end

"""
The files of the ZIP archive `bytes` that are stored without compression, by name: where in `bytes` each one's data are
(a range), read from the central directory at the archive's end, with the sizes and offsets of ZIP64 where it has them.
"""
function stored_zip_entries(bytes::Vector{UInt8}, source::AbstractString)
	u16(i) = Int(ltoh(reinterpret(UInt16, view(bytes, i:i + 1))[1]))
	u32(i) = Int(ltoh(reinterpret(UInt32, view(bytes, i:i + 3))[1]))
	u64(i) = Int(ltoh(reinterpret(UInt64, view(bytes, i:i + 7))[1]))
	# the end of the central directory, its signature within the last 64 kB and 22 bytes
	last = findlast(i -> u32(i) == 0x06054b50, max(1, length(bytes) - 65557):length(bytes) - 21)
	last === nothing && error("$(source) is not a ZIP archive: it has no end of central directory.")
	eocd = max(1, length(bytes) - 65557) + last - 1
	count, directory = u16(eocd + 10), u32(eocd + 16)
	# ZIP64: its locator just before, which points to its own end of central directory
	if eocd > 20 && u32(eocd - 20) == 0x07064b50
		zip64 = u64(eocd - 20 + 8) + 1
		u32(zip64) == 0x06064b50 || error("$(source) has a ZIP64 locator that points to no ZIP64 end of central directory.")
		count, directory = u64(zip64 + 32), u64(zip64 + 48)
	end
	entries = Dict{String, UnitRange{Int}}()
	i = directory + 1
	for _ in 1:count
		u32(i) == 0x02014b50 || error("$(source) has a broken central directory.")
		method, size, name_length, extra_length, comment_length = u16(i + 10), u32(i + 20), u16(i + 28), u16(i + 30), u16(i + 32)
		offset = u32(i + 42)
		name = String(bytes[i + 46:i + 45 + name_length])
		# the sizes and offset of ZIP64, in its extra field (0x0001), in the order of the fields set to 0xffffffff
		j = i + 46 + name_length
		while j < i + 46 + name_length + extra_length
			id, n = u16(j), u16(j + 2)
			if id == 0x0001
				k = j + 4
				if u32(i + 24) == 0xffffffff
					k += 8
				end
				if size == 0xffffffff
					size = u64(k)
					k += 8
				end
				if offset == 0xffffffff
					offset = u64(k)
				end
			end
			j += 4 + n
		end
		if method == 0
			local_header = offset + 1
			u32(local_header) == 0x04034b50 || error("$(source) has no local header for $(name).")
			start = local_header + 30 + u16(local_header + 26) + u16(local_header + 28)
			entries[name] = start:start + size - 1
		end
		i += 46 + name_length + extra_length + comment_length
	end
	entries
end

"""
The object of the pickle `bytes` (opcodes of protocols 2 to 5), each persistent identifier given to `persistent`, each
call (`REDUCE`, `NEWOBJ`) to `call` with the callable and its arguments: lists, tuples and dictionaries as Julia's,
texts as `String`, `GLOBAL` as [`PickleGlobal`](@ref), `None` as `nothing`. With `stop`, the place in `bytes` just after
the pickle's end, where the next starts, is put in it. With `state`, the state each object is given (`BUILD`) is put in
it when it is a [`PickleObject`](@ref); otherwise it is dropped.
"""
function read_pickle(bytes::AbstractVector{UInt8}, persistent, call, source::AbstractString;
		stop::Union{Nothing, Base.RefValue{Int}} = nothing, state::Bool = false)
	stack = Any[]
	marks = Int[]
	memo = Dict{Int, Any}()
	i = 1
	int(T, n) = (v = ltoh(reinterpret(T, bytes[i:i + n - 1])[1]); i += n; v)
	text(n) = (s = String(bytes[i:i + n - 1]); i += n; s)
	line() = (j = findnext(==(0x0a), bytes, i); s = String(bytes[i:j - 1]); i = j + 1; s)
	popmark() = (m = pop!(marks); items = stack[m + 1:end]; resize!(stack, m); items)
	while i <= length(bytes)
		op = bytes[i]
		i += 1
		if op == 0x80                     # PROTO
			i += 1
		elseif op == 0x95                 # FRAME
			i += 8
		elseif op == UInt8('.')           # STOP
			stop === nothing || (stop[] = i)
			return pop!(stack)
		elseif op == UInt8('}')           # EMPTY_DICT
			push!(stack, Dict{Any, Any}())
		elseif op == UInt8(']')           # EMPTY_LIST
			push!(stack, Any[])
		elseif op == UInt8(')')           # EMPTY_TUPLE
			push!(stack, ())
		elseif op == UInt8('(')           # MARK
			push!(marks, length(stack))
		elseif op == UInt8('t')           # TUPLE
			push!(stack, Tuple(popmark()))
		elseif op in (0x85, 0x86, 0x87)   # TUPLE1, TUPLE2, TUPLE3
			n = Int(op - 0x84)
			items = stack[end - n + 1:end]
			resize!(stack, length(stack) - n)
			push!(stack, Tuple(items))
		elseif op == UInt8('l')           # LIST
			push!(stack, Any[popmark()...])
		elseif op == UInt8('a')           # APPEND
			x = pop!(stack)
			push!(stack[end], x)
		elseif op == UInt8('e')           # APPENDS
			items = popmark()
			append!(stack[end], items)
		elseif op == UInt8('s')           # SETITEM
			v = pop!(stack)
			k = pop!(stack)
			stack[end][k] = v
		elseif op == UInt8('u')           # SETITEMS
			items = popmark()
			for k in 1:2:length(items)
				stack[end][items[k]] = items[k + 1]
			end
		elseif op == UInt8('d')           # DICT
			items = popmark()
			push!(stack, Dict{Any, Any}(items[k] => items[k + 1] for k in 1:2:length(items)))
		elseif op == UInt8('q')           # BINPUT
			memo[Int(bytes[i])] = stack[end]
			i += 1
		elseif op == UInt8('r')           # LONG_BINPUT
			memo[Int(int(UInt32, 4))] = stack[end]
		elseif op == 0x94                 # MEMOIZE
			memo[length(memo)] = stack[end]
		elseif op == UInt8('h')           # BINGET
			push!(stack, memo[Int(bytes[i])])
			i += 1
		elseif op == UInt8('j')           # LONG_BINGET
			push!(stack, memo[Int(int(UInt32, 4))])
		elseif op == UInt8('X')           # BINUNICODE
			push!(stack, text(Int(int(UInt32, 4))))
		elseif op == 0x8c                 # SHORT_BINUNICODE
			n = Int(bytes[i])
			i += 1
			push!(stack, text(n))
		elseif op == 0x8d                 # BINUNICODE8
			push!(stack, text(Int(int(UInt64, 8))))
		elseif op == UInt8('U')           # SHORT_BINSTRING
			n = Int(bytes[i])
			i += 1
			push!(stack, text(n))
		elseif op == UInt8('T')           # BINSTRING
			push!(stack, text(Int(int(UInt32, 4))))
		elseif op == UInt8('B')           # BINBYTES
			n = Int(int(UInt32, 4))
			push!(stack, bytes[i:i + n - 1])
			i += n
		elseif op == UInt8('C')           # SHORT_BINBYTES
			n = Int(bytes[i])
			push!(stack, bytes[i + 1:i + n])
			i += n + 1
		elseif op == UInt8('K')           # BININT1
			push!(stack, Int(bytes[i]))
			i += 1
		elseif op == UInt8('M')           # BININT2
			push!(stack, Int(int(UInt16, 2)))
		elseif op == UInt8('J')           # BININT
			push!(stack, Int(int(Int32, 4)))
		elseif op == 0x8a                 # LONG1
			n = Int(bytes[i])
			i += 1
			v = n == 0 ? Int128(0) : Int128(reinterpret(Int8, bytes[i + n - 1:i + n - 1])[1])
			for k in n - 1:-1:1
				v = (v << 8) | bytes[i + k - 1]
			end
			i += n
			push!(stack, typemin(Int) <= v <= typemax(Int) ? Int(v) : v)
		elseif op == UInt8('G')           # BINFLOAT, big-endian
			push!(stack, ntoh(reinterpret(Float64, bytes[i:i + 7])[1]))
			i += 8
		elseif op == 0x88                 # NEWTRUE
			push!(stack, true)
		elseif op == 0x89                 # NEWFALSE
			push!(stack, false)
		elseif op == UInt8('N')           # NONE
			push!(stack, nothing)
		elseif op == UInt8('c')           # GLOBAL
			m = line()
			push!(stack, PickleGlobal(m, line()))
		elseif op == 0x93                 # STACK_GLOBAL
			name = pop!(stack)
			push!(stack, PickleGlobal(pop!(stack), name))
		elseif op == UInt8('Q')           # BINPERSID
			push!(stack, persistent(pop!(stack)))
		elseif op == UInt8('R') || op == 0x81  # REDUCE, NEWOBJ
			arguments = pop!(stack)
			push!(stack, call(pop!(stack), arguments))
		elseif op == UInt8('b')           # BUILD: the state of an object, kept only when asked for
			given = pop!(stack)
			state && stack[end] isa PickleObject && (stack[end].state = given)
		else
			error("$(source) has the pickle opcode 0x$(string(op; base = 16)) at byte $(i - 1), which Seshat does not read.")
		end
	end
	error("$(source) ends before its pickle stops.")
end

"""
How a pickle of PyTorch's rebuilds its tensors: `_rebuild_tensor_v2` with the values of its storage, whose bytes
`storage_bytes` gives by its key, a tensor of 32-bit floats as a `Tensor` in PyTorch's order, and with `halves` one of
16-bit floats (`HalfStorage`) or of bfloat16 too, each value held exactly by a 32-bit float; one of another type as a
`PickleObject` of its kind, but one of 64-bit integers, as a `LongTensor`, its storage contiguous; a parameter as its
tensor; an `OrderedDict` as a dictionary; any other call kept as it is.
"""
function tensor_call(storage_bytes, path::AbstractString; halves::Bool = false)
	function call(callable, arguments)
		if callable isa PickleGlobal && callable.mod == "torch._utils" && callable.name == "_rebuild_tensor_v2"
			storage, offset, shape, stride = arguments[1], Int(arguments[2]), Int.(collect(arguments[3])), Int.(collect(arguments[4]))
			n = prod(shape; init = 1)
			contiguous = [prod(shape[d + 1:end]; init = 1) for d in eachindex(shape)]
			if storage.kind == "LongStorage" && all(d -> shape[d] == 1 || stride[d] == contiguous[d], eachindex(shape))
				bytes = storage_bytes(storage.key)
				bytes === nothing && error("$(path) has no stored values of its storage $(storage.key).")
				return LongTensor(shape, ltoh.(reinterpret(Int64, bytes))[offset + 1:offset + n])
			end
			(storage.kind == "FloatStorage" || halves && storage.kind in ("HalfStorage", "BFloat16Storage")) ||
				return PickleObject(callable, storage.kind)
			bytes = storage_bytes(storage.key)
			bytes === nothing && error("$(path) has no stored values of its storage $(storage.key).")
			values = storage.kind == "FloatStorage" ? ltoh.(reinterpret(Float32, bytes)) :
				storage.kind == "HalfStorage" ? Float32.(ltoh.(reinterpret(Float16, bytes))) :
				[reinterpret(Float32, UInt32(ltoh(h)) << 16) for h in reinterpret(UInt16, bytes)]
			all(d -> shape[d] == 1 || stride[d] == contiguous[d], eachindex(shape)) && return Tensor(shape, values[offset + 1:offset + n])
			# PyTorch's order, rows first: the values as their strides place them
			out = Vector{Float32}(undef, n)
			index = zeros(Int, length(shape))
			for k in 1:n
				out[k] = values[offset + sum(index .* stride; init = 0) + 1]
				for d in length(shape):-1:1
					index[d] += 1
					index[d] < shape[d] && break
					index[d] = 0
				end
			end
			return Tensor(shape, out)
		elseif callable isa PickleGlobal && callable.mod == "torch._utils" && callable.name == "_rebuild_parameter"
			return arguments[1]
		elseif callable isa PickleGlobal && callable.mod == "collections" && callable.name == "OrderedDict"
			return Dict{Any, Any}()
		end
		PickleObject(callable, arguments)
	end
end

# A persistent identifier of a storage, ("storage", its kind, its key, ...), as the storage it names
persistent_storage(id) = id isa Tuple && length(id) >= 3 && id[1] == "storage" ?
	PickleStorage(string(id[3]), id[2] isa PickleGlobal ? id[2].name : string(id[2])) : id

# The number of bytes of a value of each kind of storage of PyTorch's legacy format
const STORAGE_SIZES = Dict("FloatStorage" => 4, "DoubleStorage" => 8, "HalfStorage" => 2, "BFloat16Storage" => 2,
	"LongStorage" => 8, "IntStorage" => 4, "ShortStorage" => 2, "CharStorage" => 1, "ByteStorage" => 1, "BoolStorage" => 1)

"""
	read_pytorch_object(path; state = false, halves = false) -> Any

The object `torch.save` wrote to `path`, in either of its formats: a ZIP archive (PyTorch 1.6 and later), or the
legacy format of earlier versions, as PyTorch Lightning's checkpoints of PyLaia are written: its magic number, the
version of its protocol and the sizes of the system that wrote it, each a pickle, then the pickle of the object, the
pickle of the keys of its storages, and the values of each storage, its number of values first (8 bytes), in that
order. Read without Python or PyTorch, no code of the file run: its tensors of 32-bit floats as `Tensor`, the objects
of other classes as `PickleObject`. With `state`, each object keeps the state the file gives it, as a whole PyTorch
model saved as an object keeps its modules and their weights (as Ultralytics saves its models); with `halves`, tensors
of 16-bit floats and of bfloat16 are read too, as `Tensor`s of 32-bit floats.
"""
function read_pytorch_object(path::AbstractString; state::Bool = false, halves::Bool = false)
	bytes = read(path)
	length(bytes) >= 2 && bytes[1] == 0x50 && bytes[2] == 0x4b && return zip_pytorch_object(bytes, path; state, halves)
	legacy_pytorch_object(bytes, path; state, halves)
end

function zip_pytorch_object(bytes::Vector{UInt8}, path::AbstractString; state::Bool = false, halves::Bool = false)
	entries = stored_zip_entries(bytes, path)
	pickle = findfirst(k -> endswith(k, "/data.pkl") || k == "data.pkl", collect(keys(entries)))
	pickle === nothing && error("$(path) is not a PyTorch file: it has no data.pkl stored in it.")
	name = collect(keys(entries))[pickle]
	prefix = name[1:end - length("data.pkl")]
	storage_bytes(key) = (range = get(entries, prefix * "data/" * key, nothing); range === nothing ? nothing : view(bytes, range))
	read_pickle(view(bytes, entries[name]), persistent_storage, tensor_call(storage_bytes, path; halves), path; state)
end

# The magic number with which PyTorch's legacy format starts
const LEGACY_MAGIC = 0x1950a86a20f9469cfc6c

function legacy_pytorch_object(bytes::Vector{UInt8}, path::AbstractString; state::Bool = false, halves::Bool = false)
	# the pickle that starts at `start`, and the place just after it
	# a call kept as it is, an OrderedDict made a dictionary, which the pickle then fills
	kept(callable, arguments) = callable isa PickleGlobal && callable.mod == "collections" && callable.name == "OrderedDict" ?
		Dict{Any, Any}() : PickleObject(callable, arguments)
	function pickle_at(start, persistent = identity, call = kept)
		stop = Ref(0)
		object = read_pickle(view(bytes, start:length(bytes)), persistent, call, path; stop)
		object, start + stop[] - 1
	end
	magic, next = try
		pickle_at(1)
	catch
		error("$(path) is not a PyTorch file: it is neither a ZIP archive nor in PyTorch's legacy format.")
	end
	magic == LEGACY_MAGIC || error("$(path) is not a PyTorch file: it does not start with the magic number of PyTorch's legacy format.")
	protocol, next = pickle_at(next)
	protocol == 1001 || error("$(path) is of version $(protocol) of PyTorch's legacy format, which Seshat does not read.")
	system, next = pickle_at(next)
	system isa AbstractDict && get(system, "little_endian", true) === true ||
		error("$(path) was written on a big-endian system, which Seshat does not read.")
	# the object read once for the kinds of its storages, then again with their values
	kinds = Dict{String, String}()
	record(id) = (storage = persistent_storage(id); storage isa PickleStorage && (kinds[storage.key] = storage.kind); storage)
	object_start = next
	_, next = pickle_at(object_start, record)
	object_bytes = object_start:next - 1
	storage_keys, i = pickle_at(next)
	ranges = Dict{String, UnitRange{Int}}()
	for key in string.(storage_keys)
		count = Int(ltoh(reinterpret(Int64, view(bytes, i:i + 7))[1]))
		size = get(STORAGE_SIZES, get(kinds, key, ""), 0)
		size == 0 && error("$(path) has a storage ($(key)) of a kind Seshat does not read.")
		ranges[key] = i + 8:i + 7 + count * size
		i += 8 + count * size
	end
	storage_bytes(key) = (range = get(ranges, key, nothing); range === nothing ? nothing : view(bytes, range))
	read_pickle(view(bytes, object_bytes), persistent_storage, tensor_call(storage_bytes, path; halves), path; state)
end

"""
    read_pytorch(path) -> Dict{String, Tensor}

The tensors of 32-bit floats of the PyTorch file `path`, as `torch.save` writes a dictionary of them (a model's
`state_dict`, as `pytorch_model.bin`), by name, each with its shape and its values in PyTorch's order, as
`read_safetensors` gives them; tensors of other types, as a model's buffers of positions, are left out. Read without
Python or PyTorch, in either of `torch.save`'s formats ([`read_pytorch_object`](@ref)).
"""
function read_pytorch(path::AbstractString)
	object = read_pytorch_object(path)
	object isa AbstractDict || error("$(path) does not hold a dictionary of tensors.")
	Dict{String, Tensor}(String(k) => v for (k, v) in object if v isa Tensor)
end

"""
The pickle of `object`, of protocol 2, as `torch.save` writes it: `nothing`, booleans, integers, floats, texts, tuples,
vectors (lists), dictionaries ([`PickleDict`](@ref), or any `AbstractDict` as a `dict`), classes and functions
([`PickleGlobal`](@ref)), calls ([`PickleObject`](@ref), then the state each has, if any), and tensors (`Tensor`, of
32-bit floats, and [`LongTensor`](@ref)), each a call of `torch._utils._rebuild_tensor_v2` on a storage of its own,
whose key and bytes are pushed to `storages`.
"""
function pickle_bytes(object, storages::Vector{Pair{String, Vector{UInt8}}})
	io = IOBuffer()
	write(io, 0x80, 0x02)
	pickle_value!(io, object, storages)
	write(io, UInt8('.'))
	take!(io)
end

pickle_text!(io::IO, text::AbstractString) =
	(bytes = codeunits(String(text)); write(io, UInt8('X'), htol(UInt32(length(bytes))), bytes))
pickle_global!(io::IO, mod::AbstractString, name::AbstractString) = write(io, UInt8('c'), mod, '\n', name, '\n')
pickle_items!(io::IO, items, storages) = foreach(x -> pickle_value!(io, x, storages), items)

function pickle_value!(io::IO, x, storages)
	if x === nothing
		write(io, UInt8('N'))
	elseif x isa Bool
		write(io, x ? 0x88 : 0x89)
	elseif x isa Integer
		if typemin(Int32) <= x <= typemax(Int32)
			write(io, UInt8('J'), htol(Int32(x)))
		else
			# LONG1: 8 bytes, two's complement
			write(io, 0x8a, 0x08, htol(Int64(x)))
		end
	elseif x isa AbstractFloat
		write(io, UInt8('G'), hton(Float64(x)))
	elseif x isa AbstractString
		pickle_text!(io, x)
	elseif x isa Tuple
		if isempty(x)
			write(io, UInt8(')'))
		else
			write(io, UInt8('('))
			pickle_items!(io, x, storages)
			write(io, UInt8('t'))
		end
	elseif x isa Union{Tensor, LongTensor}
		key = string(length(storages))
		push!(storages, key => collect(reinterpret(UInt8, htol.(x.values))))
		pickle_global!(io, "torch._utils", "_rebuild_tensor_v2")
		write(io, UInt8('('))
		# the persistent identifier of the storage: ("storage", its class, its key, its device, its number of values)
		write(io, UInt8('('))
		pickle_text!(io, "storage")
		pickle_global!(io, "torch", x isa LongTensor ? "LongStorage" : "FloatStorage")
		pickle_items!(io, (key, "cpu", length(x.values)), storages)
		write(io, UInt8('t'), UInt8('Q'))
		strides = Tuple(prod(x.shape[d + 1:end]; init = 1) for d in eachindex(x.shape))
		pickle_items!(io, (0, Tuple(x.shape), strides, false, PickleDict(Pair{Any, Any}[], true)), storages)
		write(io, UInt8('t'), UInt8('R'))
	elseif x isa AbstractVector
		write(io, UInt8(']'))
		isempty(x) && return
		write(io, UInt8('('))
		pickle_items!(io, x, storages)
		write(io, UInt8('e'))
	elseif x isa Union{PickleDict, AbstractDict}
		entries = x isa PickleDict ? x.entries : collect(x)
		if x isa PickleDict && x.ordered
			pickle_global!(io, "collections", "OrderedDict")
			write(io, UInt8(')'), UInt8('R'))
		else
			write(io, UInt8('}'))
		end
		isempty(entries) && return
		write(io, UInt8('('))
		for (k, v) in entries
			pickle_value!(io, k, storages)
			pickle_value!(io, v, storages)
		end
		write(io, UInt8('u'))
	elseif x isa PickleGlobal
		pickle_global!(io, x.mod, x.name)
	elseif x isa PickleObject
		pickle_value!(io, x.callable, storages)
		pickle_value!(io, x.arguments isa Tuple ? x.arguments : (x.arguments,), storages)
		write(io, UInt8('R'))
		if x.state !== nothing
			pickle_value!(io, x.state, storages)
			write(io, UInt8('b'))
		end
	else
		throw(ArgumentError("Seshat does not write a $(typeof(x)) in a pickle."))
	end
end

# The CRC-32 of ZIP (the reflected polynomial 0xedb88320), by a table of the 256 bytes
const CRC32_TABLE = map(0:255) do n
	c = UInt32(n)
	for _ in 1:8
		c = isodd(c) ? 0xedb88320 ⊻ (c >> 1) : c >> 1
	end
	c
end

function zip_crc32(bytes::AbstractVector{UInt8})
	c = 0xffffffff
	@inbounds for b in bytes
		c = CRC32_TABLE[(c ⊻ b) & 0xff + 1] ⊻ (c >> 8)
	end
	c ⊻ 0xffffffff
end

"""
	save_pytorch_object(path, object) -> path

`object` written to `path` as `torch.save` writes it (PyTorch 1.6 and later): a ZIP archive of `archive/data.pkl`, its
pickle ([`pickle_bytes`](@ref)), the values of each of its storages (`archive/data/0`, `archive/data/1`, ...) and
`archive/version`, stored without compression, the data of each file starting at a multiple of 64 bytes, as PyTorch
aligns them. PyTorch and [`read_pytorch_object`](@ref) read it.
"""
function save_pytorch_object(path::AbstractString, object)
	storages = Pair{String, Vector{UInt8}}[]
	pickle = pickle_bytes(object, storages)
	files = vcat(["archive/data.pkl" => pickle], ["archive/data/" * key => bytes for (key, bytes) in storages],
		["archive/version" => Vector{UInt8}("3\n")])
	sum(length ∘ last, files) + 128 * length(files) < typemax(UInt32) ||
		throw(ArgumentError("The object is too large for a ZIP archive without ZIP64, which Seshat does not write."))
	io = IOBuffer()
	headers = Tuple{String, UInt32, UInt32, UInt32}[]
	for (name, bytes) in files
		offset = position(io)
		# the local header (30 bytes), the name, then an extra field ("FB" and its length) padded up to a multiple of 64
		padding = mod(-(offset + 30 + ncodeunits(name) + 4), 64)
		crc = zip_crc32(bytes)
		write(io, htol(0x04034b50), htol(UInt16(20)), htol(UInt16(0)), htol(UInt16(0)), htol(UInt16(0)), htol(UInt16(0x21)),
			htol(crc), htol(UInt32(length(bytes))), htol(UInt32(length(bytes))), htol(UInt16(ncodeunits(name))),
			htol(UInt16(4 + padding)), name, UInt8('F'), UInt8('B'), htol(UInt16(padding)), fill(UInt8('Z'), padding), bytes)
		push!(headers, (name, crc, UInt32(length(bytes)), UInt32(offset)))
	end
	directory = position(io)
	for (name, crc, size, offset) in headers
		write(io, htol(0x02014b50), htol(UInt16(20)), htol(UInt16(20)), htol(UInt16(0)), htol(UInt16(0)), htol(UInt16(0)),
			htol(UInt16(0x21)), htol(crc), htol(size), htol(size), htol(UInt16(ncodeunits(name))), htol(UInt16(0)),
			htol(UInt16(0)), htol(UInt16(0)), htol(UInt16(0)), htol(UInt32(0)), htol(offset), name)
	end
	directory_size = position(io) - directory
	write(io, htol(0x06054b50), htol(UInt16(0)), htol(UInt16(0)), htol(UInt16(length(files))), htol(UInt16(length(files))),
		htol(UInt32(directory_size)), htol(UInt32(directory)), htol(UInt16(0)))
	write(path, take!(io))
	path
end
