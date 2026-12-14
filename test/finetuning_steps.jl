# The functions of the steps of Pollis's Fine-Tune and Transcription panels, on the pages and models of test/data: the
# pages and their layout, the split of the pages written to pages.json, the kinds of lines and regions, the base line
# detection model, the model of the best epoch saved, and a training in a Julia process of its own, started, refused
# while it runs, stopped, and failed; the transcribed pages, the sets of lines written to lines.json, the base
# recognition model and the test of two recognition models on held-out lines; and the choices of the Transcription
# panel: the licence, the direction of writing and the kind of transcription.

"""What `f` returns, and what it prints."""
function printed(f)
	value = nothing
	text = mktemp() do path, io
		value = redirect_stdout(f, io)
		flush(io)
		read(path, String)
	end
	value, text
end

"""The class mapping a Kraken model keeps in the metadata of its safetensors file, read from the file's header."""
function kraken_classes(file)
	bytes = read(file)
	n = Int(only(reinterpret(UInt64, bytes[1:8])))
	meta = JSON.parse(JSON.parse(String(bytes[9:8 + n]))["__metadata__"]["kraken_meta"])
	only(values(meta))["class_mapping"]
end

"""The arrays of numbers of the layers of `model`, the weights and biases of each layer, in their order."""
layer_arrays(model) = [getfield(layer, f) for layer in model.layers for f in fieldnames(typeof(layer))
	if getfield(layer, f) isa AbstractArray{<:Real}]

@testset "the steps of the Fine-Tune panels" begin
	mktempdir() do folder
		pages = mkpath(joinpath(folder, "pages"))
		names = ["segment.page.xml", "segpage.alto.xml"]
		foreach(name -> cp(joinpath(DATA, name), joinpath(pages, name)), names)

		@testset "layout_pages: the pages, their lines and regions, and the run's folder" begin
			found, text = printed(() -> layout_pages(pages))
			# the lines and regions counted in the files themselves: TextLine elements, and TextRegion (PAGE) and TextBlock (ALTO)
			xml = read.(joinpath.(pages, names), String)
			lines = sum(count(r"<TextLine\b", x) for x in xml)
			regions = count(r"<TextRegion\b", xml[1]) + count(r"<TextBlock\b", xml[2])
			@test (lines, regions) == (16, 5)
			@test found.files == joinpath.(pages, names)
			@test found.folder == joinpath(pages, "layout-fine-tuning") && isdir(found.folder)
			@test length.(getfield.(found.layouts, :lines)) == [13, 3]
			@test text == "2 pages: segment.page, segpage.alto\n$(lines) lines and $(regions) regions\n"
		end

		files = joinpath.(pages, names)
		@testset "choose_pages: names as typed, and the split written to pages.json" begin
			run = joinpath(folder, "split")
			split, text = printed(() -> choose_pages(files; sets = (validation = "segpage.alto", held_out = ""), output = run))
			@test split == (training = files[1:1], validation = files[2:2], held_out = String[])
			@test JSON.parsefile(joinpath(run, "pages.json")) == Dict("seed" => nothing, "pages" => [
				Dict("page" => "segment.page.xml", "set" => "training"), Dict("page" => "segpage.alto.xml", "set" => "validation")])
			@test text == "training:   segment.page\nvalidation: segpage.alto\nheld_out:   none\n"
			# names separated by commas, semicolons or spaces, by file, file name or stem
			@test choose_pages(files; sets = (validation = " segpage.alto.xml ;", training = "segment.page, ")) == split
			@test_throws ArgumentError choose_pages(files; sets = (validation = "UBL_Ms758_230r",))
			# a draw keeps its seed, and draws as the same seed's generator does
			drawn, _ = printed(() -> choose_pages(files; validation = 1, held_out = 0, seed = 3, output = run))
			@test drawn == choose_pages(files; validation = 1, held_out = 0, rng = Xoshiro(3))
			@test JSON.parsefile(joinpath(run, "pages.json"))["seed"] == 3
		end

		@testset "show_kinds: the kinds of lines and regions, and the classes they are trained as" begin
			layouts = [(lines = [(kind = "default",), (kind = "default",), (kind = "HeadingLine",)], regions = [(kind = "text",)]),
				(lines = [(kind = "default",)], regions = NamedTuple{(:kind,), Tuple{String}}[])]
			@test printed(() -> show_kinds(layouts)) ==
				(nothing, "Kinds of line: default (3), HeadingLine (1)\nKinds of region: text (1)\n")
			merge = Dict{String, Any}("default" => "default", "HeadingLine" => "default", "text" => "text", "MarginTextZone" => nothing)
			@test last(printed(() -> show_kinds(layouts; merge))) == "Kinds of line: default (3), HeadingLine (1)\n" *
				"Kinds of region: text (1)\nTrained as the model's classes: HeadingLine as default, MarginTextZone left out\n"
			@test endswith(last(printed(() -> show_kinds(layouts[2:2]; merge = Dict{String, Any}("default" => "default")))),
				"Kinds of region: none\nEach kind trained as it is.\n")
		end

		@testset "load_base_segmenter: a line detection model, and a recognition model refused" begin
			file = joinpath(DATA, "segmentation.safetensors")
			(model, label), text = printed(() -> load_base_segmenter(file; name = "Drawn"))
			classes = kraken_classes(file)
			@test model isa BaselineSegmenter && label == "segmentation"
			@test text == string("Drawn: kinds of line ", join(sort(collect(keys(classes["baselines"]))), ", "),
				"; kinds of region ", join(sort(collect(keys(classes["regions"]))), ", "), "\n")
			@test_throws ArgumentError load_base_segmenter(joinpath(DATA, "groupnorm.mlmodel"))
		end

		@testset "save_best_model: the model of the best epoch saved under a name" begin
			run, models = mkpath(joinpath(folder, "run")), joinpath(folder, "models")
			@test_throws ArgumentError save_best_model(run, models, "tuned")  # no training has kept a model
			best = joinpath(run, "best.safetensors")
			cp(joinpath(DATA, "segmentation.safetensors"), best)
			saved = save_best_model(run, models, "tuned")
			@test saved == joinpath(models, "tuned.safetensors")
			@test model_specification(saved).task == "segmentation"
			@test layer_arrays(load_segmenter(saved)) == layer_arrays(load_segmenter(best))
			@test load_segmenter(saved).class_mapping == load_segmenter(best).class_mapping
			@test_throws ArgumentError save_best_model(run, models, "tuned")  # the name is taken
		end

		@testset "start_training, show_training and stop_training: a training in a process of its own" begin
			run = mkpath(joinpath(folder, "training"))
			write(joinpath(run, "training.log"), "an earlier training\n")
			no_model = joinpath(folder, "no_such_model.safetensors")
			training, text = printed(() -> start_training(run, no_model, ["a"]; validation = ["b"], epochs = 1))
			@test training isa TrainingRun && training.folder == run
			@test text == "Training in a Julia process of its own; what it prints goes to $(joinpath(run, "training.log"))\n"
			@test Seshat.Serialization.deserialize(joinpath(run, "training.jls")) ==
				(base = no_model, data = ["a"], validation = ["b"], keywords = Dict{Symbol, Any}(:epochs => 1))
			@test isfile(joinpath(run, "train.jl"))
			@test_throws ErrorException start_training(run, no_model, ["a"]; validation = ["b"])  # one is running there
			# its base model is no file: the training stops before the end of its first epoch, and no model is kept
			stopped, text = printed(() -> stop_training(training))
			@test (stopped, text) == (true, "Stopped, before the end of its first epoch: no model is kept\n")
			@test !process_running(training.process)
			@test printed(() -> stop_training(run)) == (false, "No training is running.\n")
			# a training that fails says why in progress.json, and its log in training.log
			training, _ = printed(() -> start_training(run, no_model, ["a"]; validation = ["b"]))
			wait(training.process)
			progress = JSON.parsefile(joinpath(run, "progress.json"))
			@test progress["state"] == "failed" && occursin("no_such_model.safetensors", progress["message"])
			_, text = printed(() -> show_training(training; lines = 1000))
			@test !occursin("an earlier training", text) && endswith(text, "The training has ended.\n")
			never = joinpath(folder, "never")
			@test printed(() -> show_training(never)) == (nothing, "No training has started in $(never).\n")
		end

		@testset "line_pages: the transcribed pages, and the run's folder" begin
			found, text = printed(() -> line_pages(joinpath(pages, names[2])))
			@test found == (files = [joinpath(pages, names[2])], folder = joinpath(pages, "fine-tuning"))
			@test isdir(found.folder) && text == "1 transcribed page: segpage.alto\n"
		end

		# page.alto.xml: lines 1 and 2 transcribed ("In principio erat", and "verbum  deus", an empty word between the two),
		# line 3 without a baseline, line 4 empty
		page = joinpath(DATA, "page.alto.xml")
		@testset "draw_lines and choose_lines: the sets written to lines.json" begin
			run = joinpath(folder, "lines")
			drawn, text = printed(() -> draw_lines([page]; validation = 0.5, held_out = 0.0, seed = 3, output = run))
			@test drawn == draw_lines([page]; validation = 0.5, held_out = 0.0, rng = Xoshiro(3))
			@test JSON.parsefile(joinpath(run, "lines.json")) == Dict("seed" => 3, "lines" =>
				[Dict("page" => "page.alto.xml", "line" => line, "set" => string(set)) for set in keys(drawn) for (_, line) in drawn[set]])
			@test text == "2 transcribed lines, drawn at random: 1 to train on, 1 to validate on, 0 held out\nHeld out, by page: page.alto 0\n"
			# pages and lines as typed in a field, separated by commas, semicolons or spaces
			chosen, text = printed(() -> choose_lines([page]; validation = " page.alto:2;", held_out = "", output = run))
			@test chosen == (training = [(page, 1)], validation = [(page, 2)], held_out = Tuple{String, Int}[])
			@test JSON.parsefile(joinpath(run, "lines.json"))["seed"] === nothing
			@test text == "2 transcribed lines, chosen by hand: 1 to train on, 1 to validate on, 0 held out\nHeld out, by page: page.alto 0\n"
			@test_throws ArgumentError choose_lines([page]; validation = "page.alto:1", held_out = "page.alto:2")  # none left to train on
		end

		@testset "load_base_recogniser: a recognition model, and a line detection model refused" begin
			file = joinpath(DATA, "groupnorm.mlmodel")
			model, text = printed(() -> load_base_recogniser(file; name = "Drawn"))
			@test model isa Seshat.AbstractRecogniser && text == "Drawn: a recognition model (VGSL), in groupnorm.mlmodel\n"
			@test_throws ArgumentError load_base_recogniser(joinpath(DATA, "segmentation.safetensors"))
		end

		@testset "compare_recognition_models: two models on the held-out lines" begin
			model = load_model(:catmus_medieval)
			run = joinpath(folder, "test")
			(rates, lines), text = printed(() -> compare_recognition_models(model, model, [(page, 2), (page, 1)]; names = ("A", "B"), output = run))
			@test [(line.page, line.line, line.text) for line in lines] == [("page", 1, "In principio erat"), ("page", 2, "verbum  deus")]
			# one model twice: the same readings, the same rates, and no line read better or worse
			@test [line.base for line in lines] == [line.tuned for line in lines]
			@test [(row.name, row.cer) for row in rates.pages] == [("A", rates.pages[1].cer), ("B", rates.pages[1].cer)]
			@test isfile(joinpath(run, "test.systems.json"))
			@test endswith(text, "0 lines read better.\n0 lines read worse.\n")
			@test_throws ArgumentError compare_recognition_models(model, model, Tuple{String, Int}[])
		end

		@testset "licence_name, writing_direction and transcription_kind: the panel's choices" begin
			@test [licence_name(c) for c in ("ccby", "ccbyncsa", "cc0", "pdm", "copyright", "unknown")] ==
				["CC BY 4.0", "CC BY-NC-SA 4.0", "CC0 1.0", "Public Domain Mark", "In Copyright", "Not Known"]
			@test licence_name("other"; other = "Etalab 2.0") == "Etalab 2.0"
			@test_throws ArgumentError licence_name("gpl")
			@test [Tuple(writing_direction(c)) for c in ("auto", "ltr", "rtl", "ttb", "ttbl", "mirror")] ==
				[("horizontal-lr", nothing), ("horizontal-lr", :L), ("horizontal-rl", :R), ("vertical-rl", nothing),
					("vertical-lr", nothing), ("horizontal-lr", :L)]
			@test_throws ArgumentError writing_direction("boustrophedon")
			@test transcription_kind("semidiplomatic") == "semi-diplomatic: abbreviations expanded, spelling kept"
			@test_throws ArgumentError transcription_kind("diplomatic")
		end
	end
end
