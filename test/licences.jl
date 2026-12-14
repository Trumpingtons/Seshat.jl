# The licence Seshat prints before it downloads a model from where it was published: a warning for BiblIAlong02,
# whose licence, CC BY-NC-SA 4.0, covers the BiblIA dataset and its weights; a notice for BiblIA_01, under CC BY-SA 4.0,
# that names the licence of the dataset it was trained on; a notice for PaddleOCR-VL-1.6-Bangla, under CC BY-SA 4.0, that
# names the model it is fine-tuned from; a notice for Generic Old Cyrillic, under CC BY 2.0 by its record, that names the
# CC BY-SA 2.0 of its metadata; a notice for the Greek minuscule model, under CC BY-SA 4.0, that says its record
# calls it a preview; a notice with no more for TRIDIS v2. Nothing is downloaded.

@testset "Licence notices of the models downloaded from where they were published" begin
	nc = @test_logs (:warn,) Seshat.licence_notice("biblialong02")
	sa = @test_logs (:info,) Seshat.licence_notice("biblia")
	bangla = @test_logs (:info,) Seshat.licence_notice("paddleocr-vl-bangla")
	cyrillic = @test_logs (:info,) Seshat.licence_notice("generic-old-cyrillic")
	minuscule = @test_logs (:info,) Seshat.licence_notice("greek-minuscule")
	mit = @test_logs (:info,) Seshat.licence_notice("tridis-v2")
	@test [occursin.(["CC BY-NC-SA 4.0", "BiblIA dataset", "zenodo.5167263", "weights", "non-commercial"], nc);
		occursin.(["CC BY-SA 4.0", "records/5468286", "CC BY-NC-SA 4.0", "zenodo.5167263"], sa);
		occursin.(["CC BY-SA 4.0", "PaddleOCR-VL-1.6", "Apache 2.0", "and 2 more files"], bangla);
		occursin.(["CC BY 2.0", "records/7755483", "CC BY-SA 2.0", "same licence"], cyrillic);
		occursin.(["CC BY-SA 4.0", "records/15838142", "preview", "GreekHTR"], minuscule);
		occursin.(["MIT", "huggingface.co", "and 2 more files"], mit); occursin("BiblIA", mit)] ==
		[trues(24); false]
	@test (Seshat.artifact_name(:biblia), Seshat.artifact_name(:biblialong02), Seshat.artifact_name(:generic_old_cyrillic),
		Seshat.artifact_name(:paddleocr_vl_bangla), Seshat.FOLDER_MODELS) == ("biblia", "biblialong02", "generic-old-cyrillic",
		"paddleocr-vl-bangla", ("biblia", "biblialong02", "cllg-polytonic-greek", "crnn-church-slavonic",
		"generic-old-cyrillic", "greek-minuscule", "paddleocr-vl-bangla", "ppocrv5-greek"))
end
