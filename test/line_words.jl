# The words of a line (line_words): a line drawn of black blocks 20 pixels high, letters 10 wide with gaps of 2
# between them inside a word, 16 or more between words, a full stop of 3 by 3 pixels 2 after the third word and a speck
# of 3 by 3 alone in the gap after it; each word's box is its columns widened by 3 (0.15 of the ink's height) on each
# side, over the rows of the line's outline.

@testset "line_words: the words of a line cut apart" begin
	image = fill(0xff, 3, 300, 40)
	ink!(columns, rows) = (image[:, columns, rows] .= 0x00)
	for columns in (10:19, 22:31, 34:43, 60:69, 72:81, 100:109, 112:121, 124:133, 185:194, 197:206)
		ink!(columns, 10:29)
	end
	ink!(136:138, 27:29)
	ink!(160:162, 18:20)
	line = TextLine("l1", [(0, 30), (300, 30)], [(0, 0), (300, 0), (300, 40), (0, 40)], "")
	words = line_words(image, line)
	# a word's box: from 3 before its first column to 3 after its last, 0-based (the first is column 10, 9 in 0-based)
	box(a, b) = [(a, 0), (b, 0), (b, 40), (a, 40)]
	@test [(w.id, w.boundary, w.baseline) for w in words] == [
		("l1_w1", box(6, 46), [(6, 30), (46, 30)]),
		("l1_w2", box(56, 84), [(56, 30), (84, 30)]),
		("l1_w3", box(96, 141), [(96, 30), (141, 30)]),
		("l1_w4", box(181, 209), [(181, 30), (209, 30)])]
	# from right to left, the same words, the last first
	@test [w.id for w in line_words(image, line; right_to_left = true)] == ["l1_w4", "l1_w3", "l1_w2", "l1_w1"]
	# a line of one word is returned as it is
	one = TextLine("l2", [(0, 30), (50, 30)], [(0, 0), (50, 0), (50, 40), (0, 40)], "")
	@test line_words(image, one) == [one]
end
