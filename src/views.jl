# The views of one reading of a page (Reading, read_outputs): its text decoded from the network's outputs without
# language context, with a lexicon, with a language model of characters, each without the page being read again.

"""The predictions of the lines of `reading`, its outputs decoded greedily (`search` `nothing`) or by the beam search `search`."""
function reading_view(reading::Reading, search::Union{Nothing, LexiconSearch})
	model = reading.model
	decoding = search === nothing ? "greedy" : search.description
	predictions = Vector{Prediction}(undef, length(reading.ids))
	Threads.@threads :dynamic for i in eachindex(reading.ids)
		output = reading.outputs[i]
		if output === nothing
			predictions[i] = Prediction(reading.ids[i], "", Character[], Symbol[], NTuple{2, Int}[], 0, decoding)
			continue
		end
		cut, steps = reading.cuts[i], size(output, 2)
		characters = search === nothing ? decode(model, output) : lexicon_beam_search(search, output)
		reading.reorder && token_separator(model) === nothing && (characters = logical_order(characters, reading.base_direction))
		inks = reading.colours ? word_colours(model, cut, steps, characters; red_share = reading.red_share) : fill(:none, length(characters))
		positions = [(step_position(model, cut, steps, c.first), step_position(model, cut, steps, c.last)) for c in characters]
		predictions[i] = Prediction(reading.ids[i], transcription(model, characters), characters, inks, positions, steps, decoding)
	end
	predictions
end

"""
	recognise(reading::Reading; lexicon = :model, ratio = 2.25, language_model = nothing, language_weight = 1.0,
		insertion_bonus = 0.0) -> Vector{Prediction}

A view of the text of `reading` ([`read_outputs`](@ref)), decoded without reading the page again: without language
context by default, as `recognise` decodes; with `lexicon`, `language_model` or both, as `recognise` decodes with them,
a word outside `lexicon` counted `ratio` times.
"""
recognise(reading::Reading; lexicon = :model, ratio::Real = 2.25, language_model = nothing, language_weight::Real = 1.0,
		insertion_bonus::Real = 0.0) =
	reading_view(reading, lexicon_decoding(reading.model, lexicon; language_model, language_weight, insertion_bonus, ratio))

"""
	apply_lexicon(reading::Reading, lexicon::Lexicon; ratio = 2.25) -> Vector{Prediction}

The view of the text of `reading` ([`read_outputs`](@ref)) with the language context of `lexicon`, a list of words
whose reading is preferred: the outputs of a model trained with CTC decoded by the beam search with it
(`LexiconSearch`), a word outside it counted `ratio` times, as Tesseract counts the certainty of a word outside its
lexicon (2.25). The page is not read again, so that views with different lexicons, or with a language model of
characters ([`apply_language_model`](@ref)), and the view without language context (`recognise(reading)`) are of the
same reading.
"""
apply_lexicon(reading::Reading, lexicon::Lexicon; ratio::Real = 2.25) =
	reading_view(reading, lexicon_decoding(reading.model, lexicon; ratio))

"""
	apply_language_model(reading::Reading, language_model::CharacterLanguageModel; weight = 1.0, bonus = 0.0)
		-> Vector{Prediction}

The view of the text of `reading` ([`read_outputs`](@ref)) with the language context of `language_model`, a language
model of characters: the outputs of a model trained with CTC decoded by the beam search that adds `weight` times the
logarithm of the probability of each character after those before it on the line, and of the end of the line, and
`bonus` for each character read, as PyLaia decodes with a language model of characters. The page is not read again,
so that views with different language models, or with a lexicon ([`apply_lexicon`](@ref)), and the view without
language context (`recognise(reading)`) are of the same reading.
"""
apply_language_model(reading::Reading, language_model::CharacterLanguageModel; weight::Real = 1.0, bonus::Real = 0.0) =
	reading_view(reading, lexicon_decoding(reading.model, nothing; language_model, language_weight = weight, insertion_bonus = bonus))

"""
	read_pages_outputs(model, pages; kwargs...) -> Vector{Reading}

[`read_outputs`](@ref) of each of `pages`, without the colours of the ink, with `kwargs` (`base_direction`...): the
network's outputs of the lines of each page, kept undecoded, so that the views of each with and without language
context ([`apply_lexicon`](@ref), [`apply_language_model`](@ref), `recognise(reading)`) are of one reading. Prints,
for each page, the number of its lines read and the time it took. The buffers the model keeps from page to page are
released at the end.
"""
function read_pages_outputs(model::AbstractRecogniser, pages; kwargs...)
	try
		map(pages) do page
			started = time()
			reading = read_outputs(model, page; colours = false, kwargs...)
			println(basename(page.image), ": ", length(reading.ids), length(reading.ids) == 1 ? " line" : " lines", " read in ", page_time(time() - started))
			reading
		end
	finally
		free_buffers!(model)
	end
end

"""
	view_readings(pages, predictions) -> Dict{String, Vector{String}}

The text of each line read on each of `pages` (`predictions`, a vector of predictions for each page), under the name of
its page (`page_stem` of its image): a view of a reading as [`system_rates`](@ref) measures it against an authoritative
transcription.
"""
view_readings(pages, predictions) = Dict(page_stem(page.image) => [prediction.text for prediction in lines] for (page, lines) in zip(pages, predictions))

"""
	show_view_differences(pages, views; limit = 50)

The lines of `pages` whose views differ, each view a name with the predictions of each page (as
`"Without Language Context" => predictions`): for each such line, its page and number, then the text of each view under
its name, at most `limit` lines; then how many lines differ in all, and between the first view and each other.
"""
function show_view_differences(pages, views::AbstractVector{<:Pair}; limit::Integer = 50)
	length(views) >= 2 || throw(ArgumentError("At least two views are needed to compare."))
	width = maximum(length(first(view)) for view in views)
	shown, differing = 0, 0
	changed = zeros(Int, length(views))
	total = 0
	for (p, page) in enumerate(pages)
		lines = length(last(views[1])[p])
		for i in 1:lines
			texts = [last(view)[p][i].text for view in views]
			total += 1
			for k in 2:length(views)
				texts[k] == texts[1] || (changed[k] += 1)
			end
			allequal(texts) && continue
			differing += 1
			shown < limit || continue
			shown += 1
			println(basename(page.image), ", line ", i, ":")
			for (view, text) in zip(views, texts)
				println("  ", rpad(first(view), width), "  ", text)
			end
		end
	end
	println(differing, " of ", total, total == 1 ? " line differs" : " lines differ", " between the views",
		differing > shown ? " ($(shown) shown)" : "")
	for k in 2:length(views)
		println("  ", first(views[k]), ": ", changed[k], " lines changed from ", first(views[1]))
	end
	nothing
end
