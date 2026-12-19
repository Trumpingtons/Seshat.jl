# An XML file checked against an XML Schema (XSD) by libxml2's validator (the libxml2 of XML2_jll, which EzXML reads
# with too), on every system Julia runs on: each place where the file breaks the schema, with its line and libxml2's
# message.

"""
	XMLSchemaError

A place where an XML file breaks its schema, as [`validate_xml`](@ref) reports it: its `line` in the file (0 when
libxml2 gives none), libxml2's `message`, and whether it is only a `warning`.
"""
struct XMLSchemaError
	line::Int
	message::String
	warning::Bool
end

Base.show(io::IO, e::XMLSchemaError) = print(io, "line ", e.line, ": ", e.warning ? "warning: " : "", e.message)

# libxml2's xmlError (include/libxml/xmlerror.h), as its structured error handlers receive it
struct LibXMLError
	domain::Cint
	code::Cint
	message::Cstring
	level::Cint
	file::Cstring
	line::Cint
	str1::Cstring
	str2::Cstring
	str3::Cstring
	int1::Cint
	int2::Cint
	ctxt::Ptr{Cvoid}
	node::Ptr{Cvoid}
end

const XML_ERR_WARNING = 1

"""libxml2's structured error handler: the error added to the list of errors `errors` points to."""
function collect_xml_error(errors::Ptr{Cvoid}, e::Ptr{LibXMLError})
	list = unsafe_pointer_to_objref(errors)::Vector{XMLSchemaError}
	err = unsafe_load(e)
	message = err.message == C_NULL ? "" : strip(unsafe_string(err.message))
	push!(list, XMLSchemaError(err.line, message, err.level == XML_ERR_WARNING))
	nothing
end

const XML_PARSE_NONET = 2048

"""
	validate_xml(path, schema) -> Vector{XMLSchemaError}

The places where the XML file `path` breaks the XML Schema (XSD) `schema`, a local file, as libxml2's validator finds
them, in the order of the file: none when the file is valid. A file that is not well-formed XML gives the parser's
errors instead (it cannot be checked further). A schema that imports or includes others finds them by its
`schemaLocation`s, relative to its own file. Nothing is fetched from the network. It is an error when the schema cannot
be read.
"""
function validate_xml(path::AbstractString, schema::AbstractString)
	isfile(path) || throw(ArgumentError("there is no XML file $(path)"))
	isfile(schema) || throw(ArgumentError("there is no schema $(schema)"))
	errors = XMLSchemaError[]
	handler = @cfunction(collect_xml_error, Cvoid, (Ptr{Cvoid}, Ptr{LibXMLError}))
	result = GC.@preserve errors begin
		context = pointer_from_objref(errors)
		parser = ccall((:xmlSchemaNewParserCtxt, XML2_jll.libxml2), Ptr{Cvoid}, (Cstring,), schema)
		parser == C_NULL && error("libxml2 cannot read the schema $(schema)")
		ccall((:xmlSchemaSetParserStructuredErrors, XML2_jll.libxml2), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), parser, handler, context)
		compiled = ccall((:xmlSchemaParse, XML2_jll.libxml2), Ptr{Cvoid}, (Ptr{Cvoid},), parser)
		ccall((:xmlSchemaFreeParserCtxt, XML2_jll.libxml2), Cvoid, (Ptr{Cvoid},), parser)
		compiled == C_NULL && error("the schema $(schema) cannot be read: " * join((e.message for e in errors), "; "))
		empty!(errors)
		# the file read into a tree, its parser's errors (a file that is not well-formed) collected as the schema's are
		reader = ccall((:xmlNewParserCtxt, XML2_jll.libxml2), Ptr{Cvoid}, ())
		ccall((:xmlCtxtSetErrorHandler, XML2_jll.libxml2), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), reader, handler, context)
		doc = ccall((:xmlCtxtReadFile, XML2_jll.libxml2), Ptr{Cvoid}, (Ptr{Cvoid}, Cstring, Ptr{Cchar}, Cint), reader, path, C_NULL, XML_PARSE_NONET)
		ccall((:xmlFreeParserCtxt, XML2_jll.libxml2), Cvoid, (Ptr{Cvoid},), reader)
		r = Cint(0)
		if doc != C_NULL
			validator = ccall((:xmlSchemaNewValidCtxt, XML2_jll.libxml2), Ptr{Cvoid}, (Ptr{Cvoid},), compiled)
			ccall((:xmlSchemaSetValidStructuredErrors, XML2_jll.libxml2), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), validator, handler, context)
			r = ccall((:xmlSchemaValidateDoc, XML2_jll.libxml2), Cint, (Ptr{Cvoid}, Ptr{Cvoid}), validator, doc)
			ccall((:xmlSchemaFreeValidCtxt, XML2_jll.libxml2), Cvoid, (Ptr{Cvoid},), validator)
			ccall((:xmlFreeDoc, XML2_jll.libxml2), Cvoid, (Ptr{Cvoid},), doc)
		end
		ccall((:xmlSchemaFree, XML2_jll.libxml2), Cvoid, (Ptr{Cvoid},), compiled)
		doc == C_NULL ? Cint(-1) : r
	end
	result < 0 && isempty(errors) && error("libxml2 could not read or validate $(path) against $(schema)")
	errors
end
