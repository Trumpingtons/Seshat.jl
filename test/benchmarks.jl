# The measures of ATR benchmarks, on pages small enough to work their values out by hand from the code of each benchmark:
# cBAD's baseline evaluation scheme (TranskribusBaseLineEvaluationScheme), OmniDocBench's Text Edit and Reading Order Edit,
# and READ 2016's mean of the word and character error rates.

@testset "Measures of ATR benchmarks" begin
	baseline(y; to = 100) = TextLine("", [(0, y), (to, y)], nothing, "")
	# Two baselines 40 pixels apart: each tolerance a quarter of 40, 10. Every baseline from x = 0 to 100 becomes the
	# points at x = 0, 5, ..., 100 (101 points a pixel apart, thinned to 21), so that the distances are those in y.
	truth_one = Page("pages/one.jpg", 200, 200, [baseline(100), baseline(140)])
	# On the first baseline (credit 1); 12 pixels from the second, between 10 and 30 (credit (30 - 12) / 20 = 0.9); and
	# a line 30 pixels from the second, three times its tolerance (credit 0), aligned with none
	found_one = Page("pages/one.jpg", 200, 200, [baseline(100), baseline(152), baseline(170)])
	# a page with a baseline and none found: precision 1, recall 0
	truth_two = Page("pages/two.jpg", 200, 200, [baseline(50)])
	found_two = Page("pages/two.jpg", 200, 200, TextLine[])
	truth_three = Page("pages/three.jpg", 200, 200, [baseline(50)])
	@test Seshat.baseline_tolerances([Seshat.normalised_baseline(l.baseline, 5) for l in truth_one.lines], 5) ≈ [10.0, 10.0]
	scores = baseline_scores([found_one, found_two], [truth_one, truth_two, truth_three])
	precision_one, recall_one = (1 + 0.9 + 0) / 3, (1 + 0.9) / 2
	@test [p.name for p in scores.pages] == ["one.jpg", "two.jpg"]
	@test [p.precision for p in scores.pages] ≈ [precision_one, 1.0]
	@test [p.recall for p in scores.pages] ≈ [recall_one, 0.0]
	@test scores.precision ≈ (precision_one + 1) / 2
	@test scores.recall ≈ recall_one / 2
	@test scores.f ≈ 2 * scores.precision * scores.recall / (scores.precision + scores.recall)
	@test scores.left_out == ["three.jpg"]
	@test occursin("All pages", sprint(show_baseline_scores, scores))

	# Text Edit: "Ab, c." keeps A, b and c; one edit (A for a) in 3 characters. An accent written apart is the same in NFC.
	edits = text_edit_distance([("one.jpg", ["Ab, c."], ["abc"]), ("two.jpg", ["é"], ["é"]), ("three.jpg", [""], [""])])
	@test [(p.name, p.edits, p.length) for p in edits.pages] == [("one.jpg", 1, 3), ("two.jpg", 0, 1)]
	@test edits.distance ≈ (1 / 3 + 0) / 2

	# Reading Order Edit: three lines one under the other, found in the order 2, 1, 3 (two edits in 3), and the first and
	# third alone (one edit, the second missing)
	box(i) = TextLine("l$i", [(0, 20i), (100, 20i)], [(0, 20i - 15), (100, 20i - 15), (100, 20i), (0, 20i)], "")
	truth_lines = Page("pages/one.jpg", 200, 200, [box(1), box(2), box(3)])
	order = reading_order_distance([Page("pages/one.jpg", 200, 200, [box(2), box(1), box(3)]), Page("pages/two.jpg", 200, 200, [box(1), box(3)])],
		[truth_lines, Page("pages/two.jpg", 200, 200, [box(1), box(2), box(3)])])
	@test [(p.name, p.distance) for p in order.pages] == [("one.jpg", 2 / 3), ("two.jpg", 1 / 3)]
	@test order.distance ≈ 1 / 2

	# READ 2016: CER 1 / 3 ("abd" for "abc") and WER 1 (one word, wrong): their mean, 2 / 3
	@test error_rate_mean("abd", "abc") ≈ (1 + 1 / 3) / 2
	@test error_rate_mean("abc", "") === nothing
end
