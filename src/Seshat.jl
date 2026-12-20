"""
	Seshat

Automated text recognition of historical documents in Julia: recognition and segmentation models that Kraken runs,
such as CATMuS Medieval and BLLA, read from the files Kraken saves (Core ML or safetensors) and computed as Kraken
computes them, behind an interface (`AbstractRecogniser`, `AbstractSegmenter`) that other kinds of model can implement.

Loading Seshat makes the matrix library of the system that of the Julia session, for every package of it: on macOS,
Apple's Accelerate, as it is PyTorch's in Kraken, through AppleAccelerate.jl; on Intel and AMD processors under Linux
and Windows, the systems Intel publishes it for, Intel's oneMKL, through MKL.jl. Each package forwards Julia's BLAS and
LAPACK to its library through libblastrampoline, and each is loaded on its systems alone. Elsewhere, as on ARM
processors under Linux and Windows, or with the environment variable `SESHAT_BLAS` set to `OpenBLAS`, OpenBLAS stays.
"""
module Seshat

import ADTypes
import Adapt
using BFloat16s: BFloat16
import ColorTypes
import Dates
import DifferentiationInterface
import Downloads
import Enzyme
import EzXML
import XML2_jll
import FileIO
import FixedPointNumbers
import ImageIO
import JSON
import KernelAbstractions
import LibGEOS
import LinearAlgebra
import MLDataDevices
import Mmap
import NNlib
import Optimisers
import Pkg
import PrecompileTools
import Preferences
using Printf: @sprintf
import Random
import Serialization
import SpecialFunctions
using Statistics: mean, median, std, quantile
import SHA
import TOML
import UUIDs

export AbstractRecogniser, AbstractSegmenter, LineRecogniser, BaselineSegmenter
export Character, load_model, probabilities, decode, transcription, cut_line, prepare_line
export XMLSchemaError, validate_xml
export TextLine, Page, Prediction, read_page, page_files, read_image, recognise, write_predictions, model_path, example_document
export line_words, reads_words
export model_artifact, download_models, install_model
export word_colours, ink_colour, cut_columns, ink_colours
export load_segmenter, Segmentation, Region, segment, write_alto, write_page_xml, nlbin
export AlignedLine, align_text, write_texts, PRINT_EQUIVALENTS
export ProofreadPage, proofread_page, proofread_pages, proofread_text, download_scan, align_wikisource
export new_model, KRAKEN_RECOGNITION_SPEC, KRAKEN_SEGMENTATION_SPEC, TESSERACT_SPEC
export save_adapter, load_adapter
export read_safetensors
export Hardware, hardware, Advice, hardware_advice, MemoryEstimate, training_memory, machine_fits
export TrainingLine, PendingImage, line_image, read_lines, ctc_loss, ctc_gradient, fine_tune, token_separator, with_token_separator, draw_lines, choose_lines, missing_characters, training_progress, save_model, model_save_path, write_model_summary, model_record, model_specification, write_vgsl_summary, check_model, show_checks, weight_tensors, write_rules_summary
export error_rates, transcribed_pages, compare_pages, write_comparison, write_tex, confusions, show_confusions, line_scores, show_line_scores
export page_stem, page_readings, model_readings, by_line, system_rates, show_rates, write_systems
export compared_readings, ground_truth_pages, add_reading!, compare_systems, show_error_rates, show_left_out
export pages_folder, document_path, layout_files, mirror_pages, write_description, transcription_format, segment_pages, write_lines
export licence_name, writing_direction, transcription_kind
export read_pages, recognise_pages, write_transcriptions, show_transcription, write_plain_text, write_transcription, write_hocr
export show_layers, written_vgsl, show_rules, show_tensors, show_record
export PPOCRRecogniser, PPOCRV5Recogniser, free_buffers!, KrakenMuon
export PARSeqRecogniser, PaddleDetSegmenter, load_parseq, load_paddleocr, load_paddledet, show_graph, write_graph_summary
export RTMDetSegmenter, load_rtmdet
export TrOCRRecogniser, load_trocr, load_ndlkotenocr
export PaddleOCRVLRecogniser, load_paddleocr_vl, read_regions, read_page_regions, read_pages_regions, paddleocrvl_markdown, restructure_pages, write_parsed_document, PARSED_FORMATS
export PyLaiaRecogniser, load_pylaia, load_crnn
export DocLayoutSegmenter, LayoutRegion, load_doclayout, analyse_layout, page_correction, page_homography, region_crops, PADDLEOCR_VL_LAYOUT,
	order_lines, segment_regions, analyse_pages, write_regions, saved_regions, LAYOUT_TEXT_KINDS, LayoutPage, parse_kinds, show_region_kinds
export TesseractRecogniser, TesseractSegmenter, load_tesseract, tesseract_path, tesseract_specification, tesseract_vgsl, tesseract_layers
export Lexicon, lexicon_words, LexiconSearch, CharacterLanguageModel, write_arpa, character_log_probability
export Reading, read_outputs, apply_lexicon, apply_language_model
export read_pages_outputs, view_readings, show_view_differences, ctc_trained
export perplexity, mixture_weight, mix_language_models, split_lines, fine_tune_language_model, estimate_language_model
export transcription_lines, save_language_model
export identify_script, ScriptIdentification, ScriptReading
export transcription_text, count_characters, character_kind, character_note, show_alphabet, write_alphabet
export transcription_words, word_frequencies, show_word_frequencies, concordance, show_concordance, uncertain_lines, show_uncertain_lines
export baseline_scores, show_baseline_scores, text_edit_distance, reading_order_distance, error_rate_mean
# the gradient of fine_tune and ctc_gradient (`backend`), from ADTypes: Seshat's own backward pass or an
# automatic differentiation
using ADTypes: NoAutoDiff, AutoEnzyme, AutoMooncake
export NoAutoDiff, AutoEnzyme, AutoMooncake
# the workflow of Steps 1 to 5 of Pollis's Transcribe a Document panel, from a REPL
export Document, document, analyse, evaluate, transcribe, Transcription, FineTuning, fine_tune_layout, choose_pages, model_merge, LayoutFineTuning, fine_tune_doclayout, DocLayoutFineTuning, compare_doclayout_models, layout_map, coco_map, compare_layout_models, read_layout
# the steps of the Fine-Tune panels: the pages and the base model, a training in a process of its own, the test, the best model saved
export layout_pages, load_base_segmenter, show_kinds, best_model_path, save_best_model, TrainingRun, start_training, show_training, stop_training,
	line_pages, load_base_recogniser, compare_recognition_models

include("element_types.jl")
include("interface.jl")
include("protobuf.jl")
include("onnx.jl")
include("network.jl")
include("image_operations.jl")
include("model.jl")
include("safetensors.jl")
include("pytorch.jl")
include("download.jl")
include("examples.jl")
include("pillow.jl")
include("filters.jl")
include("nlbin.jl")
include("segmenter.jl")
include("lines.jl")
include("xml.jl")
include("xml_schema.jl")
include("bidi.jl")
include("unicode_scripts.jl")
include("recognise.jl")
include("colours.jl")
include("alignment.jl")
include("wikisource.jl")
include("words.jl")
include("line_words.jl")
include("baselines.jl")
include("outlines.jl")
include("regions.jl")
include("gradient.jl")
include("backward.jl")
include("augment.jl")
include("lora.jl")
include("training.jl")
include("segtraining.jl")
include("save.jl")
include("summary.jl")
include("architecture.jl")
include("evaluation.jl")
include("systems.jl")
include("document.jl")
include("tex.jl")
include("hocr.jl")
include("alphabet.jl")
include("analysis.jl")
include("benchmarks.jl")
include("checks.jl")
include("leptonica.jl")
include("tesseract_lstm.jl")
include("tesseract_beam.jl")
include("tesseract_dict.jl")
include("lexicon.jl")
include("tesseract.jl")
include("tesseract_summary.jl")
include("tesseract_training.jl")
include("ppocr.jl")
include("cross_entropy.jl")
include("guided.jl")
include("ppocr_training.jl")
include("paddleocr.jl")
include("hgnetv2.jl")
include("ppocrv5.jl")
include("paddle_inference.jl")
include("ppocrv5_onnx.jl")
include("geometry.jl")
include("paddledet.jl")
include("parseq.jl")
include("key_value_cache.jl")
include("encoder_block.jl")
include("vit.jl")
include("trocr.jl")
include("token_training.jl")
include("trocr_training.jl")
include("paddleocrvl_tokens.jl")
include("trocr_tokens.jl")
include("causal_decoder.jl")
include("vision_encoder.jl")
include("paddleocrvl.jl")
include("paddleocrvl_training.jl")
include("pylaia.jl")
include("crnn.jl")
include("pylaia_training.jl")
include("pylaia_onnx.jl")
include("kraken_onnx.jl")
include("ppocr_onnx.jl")
include("pylaia_summary.jl")
include("rtmdet.jl")
include("xycut.jl")
include("character_model.jl")
include("lexicon_search.jl")
include("views.jl")
include("opencv.jl")
include("doclayout.jl")
include("doclayoutpost.jl")
include("formulasplit.jl")
include("doclayoutcrops.jl")
include("paddleocrvl_regions.jl")
include("paddleocrvl_restructure.jl")
include("layoutlines.jl")
include("doclayout_pages.jl")
include("doclayout_loss.jl")
include("doclayout_training.jl")
include("doclayout_eval.jl")
include("doclayout_finetune.jl")
include("identify.jl")
include("devices.jl")
include("tuning.jl")
include("hardware.jl")
include("workflow.jl")
include("finetuning_steps.jl")
include("networks.jl")
include("new_transformers.jl")

# Seshat's names as they were first spelt, with a z, kept so that code written for them still runs; fine_tune takes
# normalization as well as normalisation
const recognize = recognise
const AbstractRecognizer = AbstractRecogniser
const LineRecognizer = LineRecogniser
const TesseractRecognizer = TesseractRecogniser
const default_normalization = default_normalisation
export recognize, AbstractRecognizer, LineRecognizer, TesseractRecognizer

include("precompile.jl")

"""AppleAccelerate.jl and MKL.jl, each of which makes its library the matrix library of the Julia session when it is loaded."""
const ACCELERATE_PACKAGE = Base.PkgId(Base.UUID("13e28ba4-7ad8-5781-acae-3021b1ed3924"), "AppleAccelerate")
const MKL_PACKAGE = Base.PkgId(Base.UUID("33e6dc65-8f57-5167-99aa-e5a354878fb2"), "MKL")

"""
The package that makes the matrix library of this system that of the session: AppleAccelerate.jl on macOS (Accelerate,
from macOS 13.4), MKL.jl on Intel and AMD processors under Linux and Windows (oneMKL, which Intel publishes for those
systems alone); `nothing` elsewhere, where OpenBLAS stays.
"""
function matrix_package()
	Sys.isapple() && return ACCELERATE_PACKAGE
	Sys.ARCH === :x86_64 && (Sys.islinux() || Sys.iswindows()) && return MKL_PACKAGE
	nothing
end

"""
Loads the package of [`matrix_package`](@ref), unless the environment variable `SESHAT_BLAS` is `OpenBLAS`: its library
then becomes the matrix library of the session, for every package of it. When it cannot be loaded, as oneMKL offline
before its first download, OpenBLAS stays, with a warning.
"""
function load_matrix_library()
	package = matrix_package()
	package === nothing && return nothing
	lowercase(strip(get(ENV, "SESHAT_BLAS", ""))) == "openblas" && return nothing
	# not while a package is precompiled: the session that loads it chooses its matrix library
	ccall(:jl_generating_output, Cint, ()) == 1 && return nothing
	try
		Base.require(package)
	catch err
		@warn "$(package.name) could not be loaded: the matrix library of the session stays OpenBLAS." exception = (err, catch_backtrace())
	end
	nothing
end

__init__() = load_matrix_library()

end
