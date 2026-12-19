# PaddleOCR-VL-1.6-Bangla (load_model(:paddleocr_vl_bangla)), downloaded the first time it is used (1.9 GB), against
# transformers 5.8.1 (paddleocrvl_bangla_transformers.toml), on three crops of paddleocrvl_bangla.png, three lines of a
# Bangla book of 1890: its first line, its second and the three whole, read with OCR:; and a LoRA adapter, as PEFT saves
# one, merged into PaddleOCR-VL-1.8. Run with SESHAT_TEST_PADDLEOCRVL=true, after paddleocrvl_model.jl, whose
# PaddleOCR-VL-1.8 the adapter is merged into.

const BANGLA_REFERENCE = Seshat.TOML.parsefile(joinpath(DATA, "paddleocrvl_bangla_transformers.toml"))
const BANGLA = load_model(:paddleocr_vl_bangla)

@testset "PaddleOCR-VL: a LoRA adapter merged into its decoder" begin
	n = PADDLEOCRVL.network
	# an adapter of rank 2, alpha 6, of two projections: the queries of the first layer and the feed-forward output of the fourth
	rank, scale = 2, 3.0f0
	q_inputs, q_outputs = size(n.layers[1].q_weight)
	d_inputs, d_outputs = size(n.layers[4].down_weight)
	value(i) = Float32(sin(0.37 * i) / 50)
	tensors = Dict{String, Seshat.Tensor}(
		"base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight" => Seshat.Tensor([rank, q_inputs], value.(1:rank * q_inputs)),
		"base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_B.weight" => Seshat.Tensor([q_outputs, rank], value.(2:q_outputs * rank + 1)),
		"base_model.model.model.language_model.layers.3.mlp.down_proj.lora_A.weight" => Seshat.Tensor([rank, d_inputs], value.(3:rank * d_inputs + 2)),
		"base_model.model.model.language_model.layers.3.mlp.down_proj.lora_B.weight" => Seshat.Tensor([d_outputs, rank], value.(4:d_outputs * rank + 3)))
	config(extra = "") = """{"peft_type": "LORA", "r": $(rank), "lora_alpha": 6, "bias": "none", "use_dora": false, "use_rslora": false$(extra)}"""
	mktempdir() do folder
		Seshat.write_safetensors(joinpath(folder, "adapter_model.safetensors"), Dict{String, String}(), tensors)
		write(joinpath(folder, "adapter_config.json"), config())
		copied = Seshat.paddleocrvl_adapt(n, folder)
		# W + (alpha / r) Aᵀ Bᵀ, each of A (r, inputs) and B (outputs, r) read row by row, in Float64
		function merged(weight, prefix, inputs, outputs)
			a = permutedims(reshape(Float64.(tensors["$(prefix).lora_A.weight"].values), inputs, rank))
			b = permutedims(reshape(Float64.(tensors["$(prefix).lora_B.weight"].values), rank, outputs))
			Float64.(Float32.(weight)) .+ scale .* permutedims(a) * permutedims(b)
		end
		q = merged(n.layers[1].q_weight, "base_model.model.model.language_model.layers.0.self_attn.q_proj", q_inputs, q_outputs)
		d = merged(n.layers[4].down_weight, "base_model.model.model.language_model.layers.3.mlp.down_proj", d_inputs, d_outputs)
		unchanged = all(copied.layers[k] === n.layers[k] for k in eachindex(n.layers) if k ∉ (1, 4)) &&
			copied.layers[1].k_weight === n.layers[1].k_weight && copied.layers[4].up_weight === n.layers[4].up_weight
		# DoRA is not a plain LoRA
		write(joinpath(folder, "adapter_config.json"), config(", \"use_dora\": true"))
		@test (maximum(abs.(copied.layers[1].q_weight .- q)) < 1.0e-5, maximum(abs.(copied.layers[4].down_weight .- d)) < 1.0e-5, unchanged,
			n.layers[1].q_weight isa Matrix{Seshat.BFloat16}) == (true, true, true, true)
		@test_throws ArgumentError Seshat.paddleocrvl_adapt(n, folder)
	end
end

@testset "PaddleOCR-VL-1.6-Bangla: its weights and record" begin
	folder = model_path(:paddleocr_vl_bangla)
	record = model_record(BANGLA; source = folder)
	@test (model_specification(folder) == model_specification(model_path(:paddleocr_vl)),
		[record[k] for k in ("label", "languages")]) == (true, ["paddleocr-vl-1.6-bangla", "Bengali, English"])
end

@testset "PaddleOCR-VL-1.6-Bangla: $(name), its network and text" for name in ("line", "line2", "paragraph")
	case = BANGLA_REFERENCE["cases"][name]
	n = BANGLA.network
	image = paddleocrvl_case(case)
	x = Seshat.paddleocrvl_input(image)
	rows, columns = size(x, 2) ÷ n.patch, size(x, 1) ÷ n.patch
	projected = Seshat.paddleocrvl_project(n, Seshat.paddleocrvl_encode(n, x), rows, columns)
	prompt = Seshat.paddleocrvl_prompt(BANGLA, size(projected, 2); task = case["task"])
	# each step given transformers' tokens before it
	embedded, positions = Seshat.paddleocrvl_embed(n, prompt, projected, rows ÷ n.merge, columns ÷ n.merge)
	cache = Seshat.PaddleOCRVLCache(n, length(prompt) + length(case["generated"]))
	logits = [copy(Seshat.paddleocrvl_decode!(cache, n, embedded, positions))]
	for token in case["generated"][1:end - 1]
		push!(logits, copy(Seshat.paddleocrvl_decode!(cache, n, Seshat.paddleocrvl_embedding(n, [token]), fill(cache.next, 3, 1))))
	end
	# The image's values within 0.2 of the sum of transformers', at most 25 values one level apart, as Seshat scales by
	# the bicubic filter's weights in Float64 and Pillow by weights of 22 bits; the five greatest outputs of each step,
	# in transformers' order, within 0.005
	close = all(zip(logits, case["steps"])) do (l, step)
		partialsortperm(l, 1:5; rev = true) .- 1 == step["tokens"] && maximum(abs.(l[step["tokens"] .+ 1] .- step["logits"])) <= 5.0e-3
	end
	# and read as recognise reads it
	output = Seshat.network_output(BANGLA, Seshat.network_input(BANGLA, image))
	@test ([size(image, 2), size(image, 3)], [rows, columns], abs(sum(Float64, x) - case["pixel_sum"]) < 0.2, prompt, close,
		join(c.text for c in Seshat.decode(BANGLA, output))) == (case["size"], case["grid"][2:3], true, case["input_ids"], true, case["text"])
end
