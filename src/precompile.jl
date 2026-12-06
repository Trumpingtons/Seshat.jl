# The work that compiles Seshat's code for Steps 2 and 3 when the package is precompiled, not at a session's first page:
# small networks with the layers of BLLA and CATMuS Medieval (convolutions, group normalisations, max poolings, LSTM
# layers along the width and the height, the output layer), their weights drawn at random; maps drawn as BLLA draws
# them, three lines in a region, turned into lines and outlines; and the lines read, together and one by one.

"""Small networks of BLLA's and CATMuS Medieval's layers, a page of maps drawn with three lines, and its image."""
function precompile_models()
	rng = Random.Xoshiro(1)
	w(dims...) = 0.1f0 .* randn(rng, Float32, dims...)
	direction(inputs, hidden) = LSTMDirection(w(4hidden, inputs), w(4hidden, hidden), w(4hidden))
	lstm(inputs, hidden, vertical) = BidirectionalLSTM(direction(inputs, hidden), direction(inputs, hidden), vertical)
	mapping = Dict("aux" => Dict("_start_separator" => 0, "_end_separator" => 1), "baselines" => Dict("default" => 2),
		"regions" => Dict("text" => 3))
	segmenter = BaselineSegmenter(Any[Convolution(w(7, 7, 3, 8), w(8), (3, 3), (2, 2), :relu), GroupNorm(4, ones(Float32, 8), zeros(Float32, 8)),
		Convolution(w(3, 3, 8, 16), w(16), (1, 1), (1, 1), :relu), GroupNorm(4, ones(Float32, 16), zeros(Float32, 16)),
		lstm(16, 4, false), lstm(8, 4, true), Convolution(w(1, 1, 8, 8), w(8), (0, 0), (1, 1), :relu),
		GroupNorm(4, ones(Float32, 8), zeros(Float32, 8)), lstm(8, 4, true), lstm(8, 4, false),
		Convolution(w(1, 1, 8, 4), w(4), (0, 0), (1, 1), :sigmoid)],
		96, 3, mapping, false, String[], "", Dict{String, Any}())
	recogniser = LineRecogniser(Any[Convolution(w(13, 3, 1, 8), w(8), (6, 1), (1, 1), :relu), Dropout(0.1, 2), MaxPool((2, 2), (2, 2)),
		Convolution(w(9, 3, 8, 16), w(16), (4, 1), (1, 1), :relu), Dropout(0.1, 2), MaxPool((2, 2), (2, 2)),
		Reshape(2, 1, -1, 2, 1), lstm(16 * 30, 8, false), Dropout(0.1, 2), lstm(16, 8, false), Linear(w(5, 16), w(5))],
		["", "a", "b", "c", " "], 120, 1, "", Dict{String, Any}(), UInt8[], "", Dict{String, NTuple{2, Vector{Float32}}}())
	# the maps of a page of 480 by 320 pixels at half its scale, (width, height, class): three baselines in a region
	width, height = 240, 160
	maps = zeros(Float32, width, height, 4)
	maps[20:220, 20:140, 4] .= 1
	for y in (50, 90, 130)
		maps[30:210, y - 1:y + 1, 3] .= 1
		maps[28:34, y - 2:y + 2, 1] .= 1
		maps[206:212, y - 2:y + 2, 2] .= 1
	end
	scaled = fill(0xff, width, height)
	page = fill(0xff, 3, 2width, 2height)
	for y in (50, 90, 130)
		scaled[40:200, y - 12:y] .= 0x20
		page[:, 80:400, 2(y - 12):2y] .= 0x20
	end
	(; segmenter, recogniser, maps, scaled, page)
end

PrecompileTools.@setup_workload begin
	models = precompile_models()
	PrecompileTools.@compile_workload begin
		output = network_output(models.segmenter, segmentation_input(models.segmenter, models.page))
		segmentation = segment_maps(models.segmenter, models.maps, models.scaled, size(models.page, 2), size(models.page, 3))
		recognise(models.recogniser, models.page, segmentation.lines)
		recognise(models.recogniser, models.page, segmentation.lines[1:1]; colours = false)
	end
end
