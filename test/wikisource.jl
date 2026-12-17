# Pages of Wikisource: the text a page prints from its wikitext, and a transcription that writes a word broken at the
# end of a line whole, as Wikisource does, cut into the lines. No network: the wikitexts are written here.

"""A recognition model that reads its lines as the texts it is given."""
struct ReadingRecogniser <: Seshat.AbstractRecogniser
	texts::Vector{String}
end

Seshat.recognise(model::ReadingRecogniser, image::Array{UInt8, 3}, lines::AbstractVector{TextLine}; kwargs...) =
	[Prediction(l.id, t, Seshat.Character[], Symbol[], NTuple{2, Int}[], 0) for (l, t) in zip(lines, model.texts)]

@testset "pages of Wikisource" begin
	@testset "the text a page prints" begin
		cases = [
			# the header and footer left out, a gap a space
			"<noinclude><pagequality level=\"4\" user=\"X\" />{{rh|12|FRANKENSTEIN|}}</noinclude>He came{{gap|2em}}at last.<noinclude>{{smallrefs}}</noinclude>" =>
				"He came at last.",
			# footnotes moved to the end, where the page prints them
			"The ship<ref>A whaler.</ref> sailed north.<ref name=\"b\">See ''Walton''.</ref>\n<references/>" =>
				"The ship sailed north. A whaler. See Walton.",
			# a word broken across two pages: its first part with its hyphen, its second part
			"It was an {{hws|ex|example}}" => "It was an ex-",
			"{{hwe|ample|example}} of it." => "ample of it.",
			# templates within templates, links by their text, bold and italic marks removed
			"{{c|{{sc|Chapter I.}}}}\n\n{{dropinitial|T}}he '''end''' of [[Author:Mary Shelley|Mrs. Shelley]]'s [[w:Book|book]]." =>
				"Chapter I. The end of Mrs. Shelley's book.",
			# an image with a link in its caption prints no text
			"[[File:Plate 1.jpg|thumb|200px|A [[ship]] in ice]]Text after." => "Text after.",
			# a size and a language are no text; entities by their characters
			"{{fs|90%|small print}} and {{lang|fr|en français}} &mdash; done&nbsp;now &#233;t&#xE9;" =>
				"small print and en français — done now été",
			# a table by its cells, a cell's style left out
			"{|\n|-\n| style=\"text-align:right\" | 12 || Mr. A\n|-\n| 13 || Mrs. B\n|}" => "12 Mr. A 13 Mrs. B",
			"Line one<br />line two<poem>\nverse a\nverse b\n</poem>" => "Line one line two verse a verse b",
			# a number is text, a size is not
			"{{c|1914}}" => "1914",
		]
		@test [proofread_text(w) for (w, _) in cases] == [t for (_, t) in cases]
		@test proofread_text("The ship<ref>A whaler.</ref> sailed.\n<references/>"; footnotes = false) == "The ship sailed."
		@test Seshat.proofread_level("<noinclude><pagequality level=\"3\" user=\"X\" /></noinclude>Text") == 3
		@test Seshat.scan_address("//thumb.wikimedia.org/w/thumb/4/49/A.djvu/page30-1280px-A.djvu.jpg?utm_source=x", 1994) ==
			"https://thumb.wikimedia.org/w/thumb/4/49/A.djvu/page30-1994px-A.djvu.jpg"
		@test Seshat.scan_width.((1994, 1050, 600, 5000)) == (1920, 960, 960, 3840)
	end

	@testset "a word broken at the end of a line, written whole" begin
		image = zeros(UInt8, 1, 1, 1)
		lines = [TextLine("a", [(0, 0), (1, 0)], nothing, ""), TextLine("b", [(0, 1), (1, 1)], nothing, "")]
		summary(aligned) = [(l.id, l.ground_truth, l.status) for l in aligned]
		model = ReadingRecogniser(["It was a bro-", "ken word here"])
		@test [l.status for l in align_text(model, image, lines, "It was a broken word here")] == [:inside_word, :inside_word]
		@test summary(align_text(model, image, lines, "It was a broken word here"; hyphens_rejoined = true)) ==
			[("a", "It was a bro-", :kept), ("b", "ken word here", :kept)]
		# a hyphen the transcription has is not written twice
		model = ReadingRecogniser(["a well-", "known man"])
		@test summary(align_text(model, image, lines, "a well-known man"; hyphens_rejoined = true)) ==
			[("a", "a well-", :kept), ("b", "known man", :kept)]
		# a line break at an em dash between two words is at the edge of a word
		model = ReadingRecogniser(["his fingers,", "—a groan"])
		@test summary(align_text(model, image, lines, "his fingers,—a groan")) ==
			[("a", "his fingers,", :kept), ("b", "—a groan", :kept)]
	end
end
