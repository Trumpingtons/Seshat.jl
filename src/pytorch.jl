# PyTorch's files of weights, as `torch.save` writes them (`pytorch_model.bin`, `.pth`): a ZIP archive of the pickle
# `data.pkl`, which holds the dictionary of tensors, and one file of values for each storage (`data/0`, `data/1`, ...),
# stored without compression. Read without Python or PyTorch: the archive's central directory, then the pickle, run
# by a machine of the opcodes `torch.save` writes (protocol 2 and later), whose tensors come from their storages.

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

"""An object a pickle builds by calling `callable` with `arguments`, kept as it is when Seshat need not build it."""
struct PickleObject
	callable::Any
	arguments::Any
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
texts as `String`, `GLOBAL` as [`PickleGlobal`](@ref), `None` as `nothing`.
"""
function read_pickle(bytes::AbstractVector{UInt8}, persistent, call, source::AbstractString)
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
			push!(stack, Int(v))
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
		elseif op == UInt8('b')           # BUILD: the state of an object, which Seshat does not need
			pop!(stack)
		else
			error("$(source) has the pickle opcode 0x$(string(op; base = 16)) at byte $(i - 1), which Seshat does not read.")
		end
	end
	error("$(source) ends before its pickle stops.")
end

"""
    read_pytorch(path) -> Dict{String, Tensor}

The tensors of 32-bit floats of the PyTorch file `path`, as `torch.save` writes a dictionary of them (a model's
`state_dict`, as `pytorch_model.bin`), by name, each with its shape and its values in PyTorch's order, as
`read_safetensors` gives them; tensors of other types, as a model's buffers of positions, are left out. Read without
Python or PyTorch.
"""
function read_pytorch(path::AbstractString)
	bytes = read(path)
	entries = stored_zip_entries(bytes, path)
	pickle = findfirst(k -> endswith(k, "/data.pkl") || k == "data.pkl", collect(keys(entries)))
	pickle === nothing && error("$(path) is not a PyTorch file: it has no data.pkl stored in it.")
	name = collect(keys(entries))[pickle]
	prefix = name[1:end - length("data.pkl")]
	persistent(id) = id isa Tuple && length(id) >= 3 && id[1] == "storage" ?
		PickleStorage(string(id[3]), id[2] isa PickleGlobal ? id[2].name : string(id[2])) : id
	function call(callable, arguments)
		if callable isa PickleGlobal && callable.mod == "torch._utils" && callable.name == "_rebuild_tensor_v2"
			storage, offset, shape, stride = arguments[1], Int(arguments[2]), Int.(collect(arguments[3])), Int.(collect(arguments[4]))
			storage.kind == "FloatStorage" || return PickleObject(callable, storage.kind)
			range = get(entries, prefix * "data/" * storage.key, nothing)
			range === nothing && error("$(path) has no stored file of its storage $(storage.key).")
			values = ltoh.(reinterpret(Float32, view(bytes, range)))
			n = prod(shape; init = 1)
			contiguous = [prod(shape[d + 1:end]; init = 1) for d in eachindex(shape)]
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
	object = read_pickle(view(bytes, entries[name]), persistent, call, path)
	object isa AbstractDict || error("$(path) does not hold a dictionary of tensors.")
	Dict{String, Tensor}(String(k) => v for (k, v) in object if v isa Tensor)
end
