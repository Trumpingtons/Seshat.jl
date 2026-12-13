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
		reading.reorder && (characters = logical_order(characters, reading.base_direction))
		inks = reading.colours ? word_colours(model, cut, steps, characters; red_share = reading.red_share) : fill(:none, length(characters))
		positions = [(step_position(model, cut, steps, c.first), step_position(model, cut, steps, c.last)) for c in characters]
		predictions[i] = Prediction(reading.ids[i], transcription(characters), characters, inks, positions, steps, decoding)
	end
	predictions
end

"""
	recognise(reading::Reading; lexicon = :model, language_model = nothing, language_weight = 1.0, insertion_bonus = 0.0)
		-> Vector{Prediction}

A view of the text of `reading` ([`read_outputs`](@ref)), decoded without reading the page again: without language
context by default, as `recognise` decodes; with `lexicon`, `language_model` or both, as `recognise` decodes with them.
"""
recognise(reading::Reading; lexicon = :model, language_model = nothing, language_weight::Real = 1.0, insertion_bonus::Real = 0.0) =
	reading_view(reading, lexicon_decoding(reading.model, lexicon; language_model, language_weight, insertion_bonus))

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
