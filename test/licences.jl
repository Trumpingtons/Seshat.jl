# The licence Seshat prints before it downloads a model from where it was published: a warning for BiblIAlong02,
# whose licence, CC BY-NC-SA 4.0, covers the BiblIA dataset and its weights; a notice for BiblIA_01, under CC BY-SA 4.0,
# that names the licence of the dataset it was trained on; a notice with no more for TRIDIS v2. Nothing is downloaded.

@testset "Licence notices of the models downloaded from where they were published" begin
	nc = @test_logs (:warn,) Seshat.licence_notice("biblialong02")
	sa = @test_logs (:info,) Seshat.licence_notice("biblia")
	mit = @test_logs (:info,) Seshat.licence_notice("tridis-v2")
	@test [occursin.(["CC BY-NC-SA 4.0", "BiblIA dataset", "zenodo.5167263", "weights", "non-commercial"], nc);
		occursin.(["CC BY-SA 4.0", "records/5468286", "CC BY-NC-SA 4.0", "zenodo.5167263"], sa);
		occursin.(["MIT", "huggingface.co", "and 2 more files"], mit); occursin("BiblIA", mit)] ==
		[trues(12); false]
	@test (Seshat.artifact_name(:biblia), Seshat.artifact_name(:biblialong02), Seshat.FOLDER_MODELS) ==
		("biblia", "biblialong02", ("biblia", "biblialong02"))
end
