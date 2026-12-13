# Kraken's binarisation, nlbin, as Seshat ports it, on a drawn page (nlbin_page.png: eight lines of Hebrew in SF Hebrew
# on a shaded background with a stain, drawn by nlbin_reference.py of the Kraken reference) against the page Kraken 7.2's
# nlbin makes of it (nlbin_bin.png): every pixel the same; and a page of two colours, which nlbin leaves as it is.

@testset "nlbin: a drawn page binarised as Kraken 7.2's nlbin binarises it" begin
	case = JSON.parsefile(joinpath(DATA, "biblialong02_kraken.json"))
	binarised = nlbin(read_image(joinpath(DATA, case["page"])))
	@test (binarised == read_image(joinpath(DATA, case["binarised"])), count(==(0x00), binarised)) == (true, case["black"])
end

@testset "nlbin: a page of two colours is left as it is" begin
	page = fill(0xff, 1, 40, 30)
	page[1, 10:20, 12:14] .= 0x00
	@test nlbin(page) == page
end
