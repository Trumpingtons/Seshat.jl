"""
	Seshat

Automated text recognition of historical documents in Julia: recognition and segmentation models that Kraken runs,
such as CATMuS Medieval and BLLA, read from the files Kraken saves (Core ML or safetensors) and computed as Kraken
computes them, behind an interface (`AbstractRecogniser`, `AbstractSegmenter`) that other kinds of model can implement.
"""
module Seshat

import ADTypes
import Base64
import ColorTypes
import CondaPkg
import Dates
import DifferentiationInterface
import Downloads
import Enzyme
import EzXML
import FileIO
import FixedPointNumbers
import ImageIO
import JSON
import LibGEOS
import LinearAlgebra
import NNlib
import Optimisers
import Random
import Scratch
import SHA
import TOML
import UUIDs

export AbstractRecogniser, AbstractSegmenter, LineRecogniser, BaselineSegmenter
export Character, load_model, probabilities, decode, transcription, cut_line, prepare_line
export TextLine, Page, Prediction, read_page, page_files, read_image, recognise, write_predictions, model_path, example_document
export word_colours, ink_colour, cut_columns, ink_colours
export load_segmenter, Segmentation, Region, segment, write_alto, write_page_xml
export AlignedLine, align_text, write_texts, PRINT_EQUIVALENTS
export ctc_loss, ctc_gradient, fine_tune, save_model, write_model_summary, model_record, model_specification, write_vgsl_summary, check_model, show_checks, weight_tensors, write_rules_summary
export error_rates, transcribed_pages, compare_pages, write_comparison, write_tex, confusions, show_confusions, line_scores, show_line_scores
export write_line_images, vision_read, line_readings
export page_stem, page_readings, model_readings, by_line, system_rates, show_rates, write_systems, kraken_pages, kraken_readings
export compared_readings, ground_truth_pages, add_reading!, compare_systems, show_error_rates, show_left_out
export pages_folder, document_path, layout_files, mirror_pages, write_description, transcription_format, segment_pages, write_lines
export read_pages, recognise_pages, write_transcriptions, show_transcription, write_plain_text
export show_layers, written_vgsl, show_rules, show_tensors, show_record, show_line_images, show_line_readings, line_image_count
export TesseractRecogniser, TesseractSegmenter, load_tesseract, tesseract_path, tesseract_specification
export transcription_text, count_characters, character_kind, character_note, show_alphabet, write_alphabet
# the gradient of fine_tune and ctc_gradient (`backend`), from ADTypes: Seshat's own backward pass or an
# automatic differentiation
using ADTypes: NoAutoDiff, AutoEnzyme, AutoMooncake
export NoAutoDiff, AutoEnzyme, AutoMooncake

include("interface.jl")
include("protobuf.jl")
include("network.jl")
include("model.jl")
include("safetensors.jl")
include("download.jl")
include("examples.jl")
include("pillow.jl")
include("filters.jl")
include("segmenter.jl")
include("lines.jl")
include("xml.jl")
include("bidi.jl")
include("recognise.jl")
include("colours.jl")
include("alignment.jl")
include("words.jl")
include("baselines.jl")
include("outlines.jl")
include("regions.jl")
include("gradient.jl")
include("backward.jl")
include("augment.jl")
include("training.jl")
include("save.jl")
include("summary.jl")
include("architecture.jl")
include("evaluation.jl")
include("systems.jl")
include("document.jl")
include("tex.jl")
include("alphabet.jl")
include("checks.jl")
include("vision.jl")
include("tesseract.jl")
include("tesseract_api.jl")

# Seshat's names as they were first spelt, with a z, kept so that code written for them still runs; fine_tune takes
# normalization as well as normalisation
const recognize = recognise
const AbstractRecognizer = AbstractRecogniser
const LineRecognizer = LineRecogniser
const TesseractRecognizer = TesseractRecogniser
const default_normalization = default_normalisation
export recognize, AbstractRecognizer, LineRecognizer, TesseractRecognizer

end
