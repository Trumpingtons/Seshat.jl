# Third-party code

Seshat.jl is under the MIT licence ([LICENSE](LICENSE)), except for the files below.

## Published models

Seshat redistributes the published models it reads, their files unchanged, each as an archive on the release
[models-1](https://github.com/Trumpingtons/Seshat.jl/releases/tag/models-1) of its repository, which Julia installs as
an artifact ([Artifacts.toml](Artifacts.toml)). Each archive holds a `NOTICE.md` that names where its files were
published, where their authors are named, and their licence, with the licence's text when it asks for it to go with
them ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt), [LICENSES/TRIDIS-MIT.txt](LICENSES/TRIDIS-MIT.txt),
[LICENSES/TrOCR-Medieval-MIT.txt](LICENSES/TrOCR-Medieval-MIT.txt),
[LICENSES/Teklia-PyLaia-MIT.txt](LICENSES/Teklia-PyLaia-MIT.txt)).

| Model | Licence | Published at |
|---|---|---|
| CATMuS Medieval 1.6.2 | CC BY 4.0 | [Zenodo](https://doi.org/10.5281/zenodo.21488839) |
| Kraken's default segmentation model (`blla.mlmodel`) | Apache 2.0 | [Kraken 7.2](https://github.com/mittagessen/kraken/tree/7.2) |
| PP-OCRv6 [Medium] | Apache 2.0 | [Zenodo](https://doi.org/10.5281/zenodo.21788410) |
| CATMuS-Print [Large] | CC BY 4.0 | [Zenodo](https://doi.org/10.5281/zenodo.10592716) |
| NDLOCR-Lite 2 | CC BY 4.0 | [the National Diet Library](https://github.com/ndl-lab/ndlocr-lite) |
| NDLkotenOCR-Lite (RTMDet and PARSeq) | CC BY 4.0 | [the National Diet Library](https://github.com/ndl-lab/ndlkotenocr-lite) |
| PP-OCRv6_medium_rec, PP-OCRv6_medium_det, PP-DocLayoutV4, PP-OCRv5_server_rec, korean_PP-OCRv5_mobile_rec | Apache 2.0 | [PaddlePaddle](https://huggingface.co/PaddlePaddle) |
| KoHandOCR (its folder `rec`) | Apache 2.0 | [gaebalja626](https://huggingface.co/gaebalja626/KoHandOCR) |
| korean-handwriting-rec (`inference.onnx` and `model/ppocrv5_korean_dict.yml`) | Apache 2.0 | [VerifiedIdiot](https://huggingface.co/Rebeccaaaaaaaa/korean-handwriting-rec) |
| PP-OCRv6 Medium Cyrillic (`inference.json`, `inference.pdiparams` and `inference.yml`) | Apache 2.0 | [Metrika Labs](https://huggingface.co/metrika-labs/PP-OCRv6_medium_rec_cyrillic) |
| TRIDIS v2 | MIT | [Sergio Torres Aguilar](https://huggingface.co/magistermilitum/tridis_v2_HTR_historical_manuscripts) |
| TrOCR Medieval Base | MIT | [Medieval Data](https://huggingface.co/medieval-data/trocr-medieval-base) |
| ru-trocr-1700s | MIT | [Maria Levchenko](https://huggingface.co/taiga75/ru-trocr-1700s) |
| cyrillic-htr-model | Apache 2.0 | [National Archives of Finland](https://huggingface.co/Kansallisarkisto/cyrillic-htr-model) |
| cyrillic-large-handwritten | Apache 2.0 | [National Archives of Finland](https://huggingface.co/Kansallisarkisto/cyrillic-large-handwritten) |
| Himanis (PyLaia), with HOME-Alcar's language model of characters | MIT | [Teklia](https://huggingface.co/Teklia/pylaia-himanis) |
| NewsEye Austrian (PyLaia), with a language model of characters estimated by Seshat.jl | MIT | [Teklia](https://huggingface.co/Teklia/pylaia-newseye-austrian) |
| CASIA-HWDB2 (PyLaia), with its language model of characters | MIT | [Teklia](https://huggingface.co/Teklia/pylaia-casia-hwdb2) |
| NDLkotenOCR (four files of `model-ver2.zip`) | CC BY 4.0 | [the National Diet Library](https://github.com/ndl-lab/ndlkotenocr_cli) |
| tessdata_best, each language and script | Apache 2.0 | [Tesseract](https://github.com/tesseract-ocr/tessdata_best/tree/e12c65a915945e4c28e237a9b52bc4a8f39a0cec) |

## Files ported from Kraken 7.2

These files are ports to Julia of the code of [Kraken](https://github.com/mittagessen/kraken) 7.2, changed in being
written in another language. They remain under the Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)),
with Kraken's copyright, Copyright 2015–2026 Benjamin Kiessling. Kraken 7.2 has no NOTICE file.

| File | Ported from |
|---|---|
| `src/augment.jl` | `kraken/lib/dataset/augment.py` |
| `src/baselines.jl` | `kraken/lib/segmentation.py` |
| `src/bidi.jl` | `kraken/lib/bidi/__init__.py` |
| `src/guided.jl` | `kraken/lib/ppocr/nrtr.py`, `kraken/train/ppocr.py` |
| `src/lines.jl` | `kraken/lib/segmentation.py` |
| `src/model.jl` | `kraken/lib/vgsl/layers.py`, `kraken/lib/ctc_decoder.py` |
| `src/network.jl` | `kraken/lib/vgsl/layers.py` |
| `src/outlines.jl` | `kraken/lib/segmentation.py` |
| `src/ppocr.jl` | `kraken/lib/ppocr/backbone.py`, `necks.py`, `heads.py`, `network.py`, `model.py` |
| `src/ppocr_training.jl` | `kraken/train/ppocr.py`, `kraken/lib/ppocr` |
| `src/recognise.jl` | `kraken/rpred.py` |
| `src/regions.jl` | `kraken/lib/segmentation.py`, `kraken/lib/vgsl/spred.py`, `kraken/serialization.py` |
| `src/safetensors.jl` | `kraken/models/loaders.py`, `kraken/models/writers.py`, `kraken/lib/vgsl/model.py` |
| `src/segmenter.jl` | `kraken/lib/vgsl/spred.py` |
| `src/segtraining.jl` | `kraken/train/blla.py`, `kraken/train/losses.py`, `kraken/lib/dataset/segmentation.py`, `kraken/lib/segmentation_metrics.py`, `kraken/lib/xml` |
| `src/words.jl` | `kraken/lib/segmentation.py`, `kraken/containers.py`, `kraken/serialization.py`, `kraken/templates` |
| `src/training.jl` | `kraken/train/vgsl.py`, `kraken/lib/codec.py`, `kraken/lib/dataset/recognition.py` |
| `src/xml.jl` | `kraken/lib/xml` |

## Files ported from PARSeq and NDLOCR-Lite

`src/parseq.jl` is a port to Julia of the network of [PARSeq](https://github.com/baudm/parseq) at commit 1902db0
(`strhub/models/parseq/model.py`, `modules.py`), Copyright 2022 Darwin Bautista, whose encoder is timm's
`VisionTransformer`, Copyright 2019 Ross Wightman, both under the Apache License 2.0
([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)); and of the reading of lines of
[NDLOCR-Lite](https://github.com/ndl-lab/ndlocr-lite) at commit 339d8e4 (`src/parseq.py`, `src/ocr.py`: the line image
prepared, the network chosen by the line's length, the line read in two halves, the spaces around 、 and 。 dropped),
by the National Diet Library, under the Creative Commons Attribution 4.0 International licence
([creativecommons.org/licenses/by/4.0](https://creativecommons.org/licenses/by/4.0/)). Both are changed in being
written in another language; the choice of the first network by the line's length over its height is Seshat's, where
NDLOCR-Lite takes it from its layout model. `src/parseq.jl` also ports the reading of lines of
[NDLkotenOCR-Lite](https://github.com/ndl-lab/ndlkotenocr-lite) at commit 0f80dce (`src/parseq.py`, `src/ocr.py`: the
line cut as its box, turned when taller than wide, scaled and read by its one network), by the National Diet Library,
under the same Creative Commons licence.

NDLOCR-Lite's networks and its list of characters, which `load_model(:ndlocr_lite)` installs, are the National Diet
Library's, under the same Creative Commons licence. The test lines `test/data/parseq_30.png`, `parseq_50.png` and
`parseq_100.png` are cut from pages of the National Diet Library's OCR dataset of books of the 1870s to the 1940s
([github.com/ndl-lab/pdmocrdataset-part1](https://github.com/ndl-lab/pdmocrdataset-part1)), in the public domain.

## Files ported from RTMDet and NDLkotenOCR-Lite

`src/rtmdet.jl` is a port to Julia of the network of [RTMDet](https://github.com/open-mmlab/mmdetection) as
MMDetection 3.3.0 builds it (`mmdet/models/backbones/cspnext.py`, `mmdet/models/necks/cspnext_pafpn.py`,
`mmdet/models/dense_heads/rtmdet_head.py`, `mmdet/models/layers/csp_layer.py`,
`mmdet/models/task_modules/coders/distance_point_bbox_coder.py`), Copyright OpenMMLab, under the Apache License 2.0
([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)); and of the finding of lines of
[NDLkotenOCR-Lite](https://github.com/ndl-lab/ndlkotenocr-lite) at commit 0f80dce (`src/rtmdet.py`: the page padded,
resized and normalised, the boxes kept by score, scaled to the page and made taller), by the National Diet Library,
under the Creative Commons Attribution 4.0 International licence
([creativecommons.org/licenses/by/4.0](https://creativecommons.org/licenses/by/4.0/)). Both are changed in being
written in another language; the outline and the baseline of each line, and the boxes cut to the page, are Seshat's.

`src/xycut.jl` is a port to Julia of the reading order of NDLkotenOCR-Lite at commit 0f80dce
(`src/reading_order/xy_cut/block_xy_cut.py`, `src/reading_order/xy_cut/eval.py`, `src/reading_order/order/reorder.py`),
Copyright 2023 the National Diet Library, under the same Creative Commons licence, changed in being written in another
language.

NDLkotenOCR-Lite's RTMDet and PARSeq networks and its list of characters, which `load_segmenter(:ndlkotenocr_lite_layout)`
and `load_model(:ndlkotenocr_lite)` download, are the National Diet Library's, under the same Creative Commons licence; so is the test page `test/data/ndlkotenocr_page.jpg`, one of
NDLkotenOCR-Lite's examples (`resource/1287221_0002.jpg`).

## Files ported from Tesseract and Leptonica

`src/tesseract_lstm.jl`, `src/tesseract_beam.jl`, `src/tesseract_dict.jl`, `src/tesseract_training.jl`,
`src/lexicon.jl` and `src/tesseract.jl` are ports to Julia of parts of [Tesseract](https://github.com/tesseract-ocr/tesseract)
5.1.0: its LSTM networks and the preparation of their lines (`src/lstm`), its beam search (`recodebeam.cpp`), its
lexicons and their graphs (`src/dict`), its characters and recoder (`unicharset.cpp`, `unicharcompress.cpp`), the
choice of words between models (`linerec.cpp`, `control.cpp`, `stopper.cpp`), its training (`lstmtrainer.cpp`, `ctc.cpp`, and the
backward pass and update of each layer) and its files (`tessdatamanager.cpp`), Copyright Google Inc. and the
Tesseract contributors, under the Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)), changed in
being written in another language. The models of tessdata_best, which `load_tesseract` installs, are Google's, under
the same licence.

`src/leptonica.jl` is a port to Julia of the parts of [Leptonica](http://www.leptonica.org) 1.82.0 that Tesseract calls
to prepare a line (`pixConvertRGBToLuminance`, `pixScale` and the functions it calls), Copyright 2001–2020 Leptonica,
under the BSD 2-Clause licence ([LICENSES/Leptonica-BSD-2-Clause.txt](LICENSES/Leptonica-BSD-2-Clause.txt)), changed
in being written in another language.

## Files ported from PaddleOCR and PaddleX

`src/paddleocr.jl` and `src/paddledet.jl` are ports to Julia of PaddlePaddle's PP-OCRv6 models as the port to
Transformers builds them (`models/pp_ocrv6_medium_det`, `models/pp_lcnet_v4`, and the recognition model's neck and
head), Copyright The HuggingFace Team and PaddlePaddle Authors, and of the steps of
[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 3.8's OCR pipeline as
[PaddleX](https://github.com/PaddlePaddle/PaddleX) 3.8 computes them (`DetResizeForTest`, `NormalizeImage`,
`DBPostProcess`, `SortQuadBoxes`, `CropByPolys`, `OCRReisizeNormImg`), Copyright PaddlePaddle Authors, all under the
Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)), changed in being written in another language.
The models PP-OCRv6_medium_det and PP-OCRv6_medium_rec, which `load_segmenter(:pp_ocrv6_medium_det)` and
`load_model(:pp_ocrv6_medium_rec)` download, are PaddlePaddle's, under the same licence.

`src/ppocrv5.jl` is a port to Julia of PaddlePaddle's mobile recognition models of PP-OCRv5 as PaddleOCR 3.8 builds
them (`ppocr/modeling/backbones/rec_lcnetv3.py`, `ppocr/modeling/necks/rnn.py`) and as the port to Transformers 5.8.1
names their tensors (`models/pp_lcnet_v3`, `models/pp_ocrv5_mobile_rec`), and of its server recognition model as the
port to Transformers 5.8.1 builds it (`models/pp_ocrv5_server_rec`), with `src/hgnetv2.jl`, its backbone and
PP-DocLayoutV4's (`models/hgnet_v2`), Copyright PaddlePaddle Authors and The HuggingFace Team, under the Apache
License 2.0, changed in being written in another language. `src/paddle_inference.jl` reads PaddlePaddle's own format
of a model for inference as PaddlePaddle 3.3 writes it (the `TensorDesc` of `paddle/fluid/framework/framework.proto`),
Copyright PaddlePaddle Authors, under the same licence. The models devanagari_PP-OCRv5_mobile_rec,
th_PP-OCRv5_mobile_rec, te_PP-OCRv5_mobile_rec, ta_PP-OCRv5_mobile_rec, korean_PP-OCRv5_mobile_rec and
PP-OCRv5_server_rec, which `load_model(:ppocrv5_devanagari)`, `load_model(:ppocrv5_thai)`,
`load_model(:ppocrv5_telugu)`, `load_model(:ppocrv5_tamil)`, `load_model(:ppocrv5_korean)` and
`load_model(:pp_ocrv5_server_rec)` download, are PaddlePaddle's, under the same licence; KoHandOCR, which
`load_model(:kohandocr)` downloads, PP-OCRv5_server_rec fine-tuned for Korean handwriting, is gaebalja626's, under the
same licence; korean-handwriting-rec, which `load_model(:korean_handwriting_rec)` downloads, korean_PP-OCRv5_mobile_rec
fine-tuned for Korean handwriting and exported to ONNX, is VerifiedIdiot's, under the same licence. PP-OCRv6 Medium
Cyrillic, which `load_model(:ppocrv6_cyrillic)` downloads, PP-OCRv6_medium_rec trained for Cyrillic, is Metrika
Labs's, under the same licence; its NOTICE reads: "Based on PP-OCRv6 by PaddlePaddle. Cyrillic text recognition
training by Metrika Labs. Contributors: vladlinv". The test page `test/data/ppocrv6_cyrillic.jpg` is cut from page 121
of volume 2 of Vsevolod Krestovsky's 20 месяцев в действующей армии (1877—1878) (1879), in the public domain, from
[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:20_месяцев_в_действующей_армии_%281877—1878%29._Том_2_%28Крестовский_1879%29.djvu).
The test page `test/data/ppocrv5_korean.png` is cut from page 1 of the National
Assembly of Korea's record of its 5th session of 8 June 1948, in its transcription into Hangul, by the National
Assembly of the Republic of Korea, under the [Korea Open Government Licence Type
1](https://www.kogl.or.kr/info/licenseType1.do), from [Wikimedia
Commons](https://commons.wikimedia.org/wiki/File:%EA%B5%AD%ED%9A%8C%ED%9A%8C%EC%9D%98%EB%A1%9D_%EC%A0%9C%ED%97%8C_1%ED%9A%8C_5%EC%B0%A8_%EA%B5%AD%ED%9A%8C%EB%B3%B8%ED%9A%8C%EC%9D%98_(%ED%95%9C%EA%B8%80_%ED%85%8D%EC%8A%A4%ED%8A%B8%ED%99%94).pdf).

`src/doclayout.jl` and `src/doclayoutpost.jl` are ports to Julia of PaddlePaddle's PP-DocLayoutV4 as the port to
Transformers 5.27 builds it (`models/pp_doclayout_v4`, `models/hgnet_v2`), Copyright The HuggingFace Team and
PaddlePaddle Authors, and of the steps of PaddleOCR 3.8's layout detection as PaddleX 3.8 computes them
(`PPDocLayoutV4PostProcess`, `LayoutAnalysisProcess` and its helpers in `layout_analysis/processors.py`, the reading
order of `layout_analysis/utils.py`, `nms` and `check_containment` of `object_detection/processors.py`, and
`build_page_homography` and `plan_page_correction` of `pipelines/components/common/page_rectify.py`), Copyright
PaddlePaddle Authors, all under the Apache License 2.0, changed in being written in another language. The model
PP-DocLayoutV4, which `load_segmenter(:pp_doclayoutv4)` installs, is PaddlePaddle's, under the same licence.
`src/doclayout_loss.jl`, `src/doclayout_training.jl` and `src/doclayout_finetune.jl` are in part ports to Julia of
PaddlePaddle's training of PP-DocLayoutV3 in [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection/tree/65e6435)
(the varifocal loss, `varifocal_loss_with_logits` of `ppdet/modeling/losses/utils.py` and `_get_loss_class` of
`detr_loss.py`; the loss of the reading order, `RelativeReadingOrderLoss` of `detr_loss.py`; the focal cost of
`HungarianMatcher` of `ppdet/modeling/transformers/matchers.py`; the decoder in training, `DocLayoutV3TransformerDecoder`
of `mask_rtdetr_transformer.py`; the moving average of the weights, `ModelEMA` of `ppdet/optimizer/ema.py`; and the linear
warm-up of the learning rate and the clipping of the gradient, `LinearWarmup` and `OptimizerBuilder` of
`ppdet/optimizer/optimizer.py`), Copyright PaddlePaddle Authors, under the Apache License 2.0, changed in being written
in another language.
`src/doclayout_eval.jl` is in part a port to Julia of the mean average precision of boxes of
[pycocotools](https://github.com/cocodataset/cocoapi/tree/8c9bcc3) (`COCOeval` of `PythonAPI/pycocotools/cocoeval.py`,
and `bbIou` of `common/maskApi.c`), by which PaddleDetection measures its layout models, Copyright 2014 Piotr Dollar and
Tsung-Yi Lin, under the BSD 2-Clause License ([LICENSES/cocoapi-BSD-2-Clause.txt](LICENSES/cocoapi-BSD-2-Clause.txt)),
changed in being written in another language.
`src/formulasplit.jl` is a port to Julia of PaddleX 3.8's splitting of displayed formulas
(`layout_analysis/formula_split.py`, and `_split_formula_boxes_with_overlap_guard` of `layout_analysis/processors.py`),
and `src/doclayoutcrops.jl` of its crops of the regions (`CropByBoxes`, `rectify_shape_crop` and `_rot90_matrix` of
`pipelines/components/common/crop_image_regions.py`), Copyright PaddlePaddle Authors, under the Apache License 2.0,
changed in being written in another language.

`src/paddleocrvl.jl` is a port to Julia of PaddlePaddle's PaddleOCR-VL
([huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8):
`modeling_paddleocr_vl.py`, `image_processing_paddleocr_vl.py`, `chat_template.jinja`), Copyright PaddlePaddle Authors,
and of its port to transformers 5.8.1 (`models/paddleocr_vl`), Copyright The PaddlePaddle Team and The HuggingFace
Team; `src/paddleocrvl_tokens.jl` of the BPE model and decoders of Hugging Face's
[tokenizers](https://github.com/huggingface/tokenizers) as they read PaddleOCR-VL's `tokenizer.json`, Copyright The
HuggingFace Team; and `src/paddleocrvl_regions.jl` of PaddleX 3.8's PaddleOCR-VL pipeline (`merge_blocks`,
`merge_images`, `crop_margin`, `truncate_repetitive_content`, `convert_otsl_to_html` and the prompts by kind of region
of `pipelines/paddleocr_vl/pipeline.py` and `utils.py`; `calculate_projection_overlap_ratio` of
`pipelines/layout_parsing/utils.py`; and its Markdown, `MarkdownConverter` and `markdown_format_funcs.py` of
`common/result/converter`), Copyright PaddlePaddle Authors; all under the Apache License 2.0, changed in being written
in another language. The model PaddleOCR-VL-1.8, which `load_model(:paddleocr_vl)` downloads, is PaddlePaddle's, under
the same licence. PaddleOCR-VL-1.6-Bangla, which `load_model(:paddleocr_vl_bangla)` downloads, PaddleOCR-VL-1.6 fine-tuned
with a LoRA adapter whose weights are merged into it, is hasanmdsadadul's
([huggingface.co/hasanmdsadadul/PaddleOCR-VL-1.6-Bangla](https://huggingface.co/hasanmdsadadul/PaddleOCR-VL-1.6-Bangla)),
under the Creative Commons Attribution-ShareAlike 4.0 International licence
([creativecommons.org/licenses/by-sa/4.0](https://creativecommons.org/licenses/by-sa/4.0/)). The test image
`test/data/paddleocrvl_bangla.png` is cut from page 9 of সতীশচন্দ্র চক্রবর্তী's দম্পতি-সুহৃদ্‌ (1890), in the public
domain, from [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:%E0%A6%A6%E0%A6%AE%E0%A7%8D%E0%A6%AA%E0%A6%A4%E0%A6%BF-%E0%A6%B8%E0%A7%81%E0%A6%B9%E0%A7%83%E0%A6%A6%E0%A7%8D%E2%80%8C_-_%E0%A6%B8%E0%A6%A4%E0%A7%80%E0%A6%B6%E0%A6%9A%E0%A6%A8%E0%A7%8D%E0%A6%A6%E0%A7%8D%E0%A6%B0_%E0%A6%9A%E0%A6%95%E0%A7%8D%E0%A6%B0%E0%A6%AC%E0%A6%B0%E0%A7%8D%E0%A6%A4%E0%A7%80_%28%E0%A7%A7%E0%A7%AE%E0%A7%AF%E0%A7%A6%29.pdf).

## Files ported from transformers

`src/trocr.jl` is a port to Julia of Hugging Face's [transformers](https://github.com/huggingface/transformers) 5.8.1:
the networks of TrOCR as it builds them (`models/vit/modeling_vit.py`, `models/dinov2/modeling_dinov2.py`, `models/trocr/modeling_trocr.py`, `models/roberta/modeling_roberta.py`,
`models/vision_encoder_decoder/modeling_vision_encoder_decoder.py`), its beam search and greedy search (`generation/utils.py`) and its
ban of repeated n-grams (`generation/logits_process.py`), and the preparation of an image by its image processor of PIL
(`image_processing_backends.py`, `image_transforms.py`), and, in `src/trocr_training.jl`, the training of a RoBERTa decoder
as `RobertaForCausalLM` (`models/roberta/modeling_roberta.py`: its embeddings, positions from `create_position_ids_from_input_ids`
and output head) and the saving of NDLkotenOCR's weights in PyTorch's format, Copyright 2018–2026 The Hugging Face Team and Microsoft
Research, under the Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)), changed in being written
in another language. The model TRIDIS v2, which `load_model(:tridis_v2)` installs, is Sergio Torres Aguilar's
([huggingface.co/magistermilitum/tridis_v2_HTR_historical_manuscripts](https://huggingface.co/magistermilitum/tridis_v2_HTR_historical_manuscripts)),
under the MIT licence, and so is TrOCR Medieval Base, which `load_model(:trocr_medieval_base)` installs, Medieval Data's
([huggingface.co/medieval-data/trocr-medieval-base](https://huggingface.co/medieval-data/trocr-medieval-base)),
and Himanis, which `load_model(:himanis)` installs, a PyLaia model with its language model of characters, Teklia's
([huggingface.co/Teklia/pylaia-himanis](https://huggingface.co/Teklia/pylaia-himanis)), with the language model of
HOME-Alcar ([huggingface.co/Teklia/pylaia-home-alcar](https://huggingface.co/Teklia/pylaia-home-alcar)), and Teklia's
PyLaia models NewsEye Austrian, which `load_model(:newseye_austrian)` installs
([huggingface.co/Teklia/pylaia-newseye-austrian](https://huggingface.co/Teklia/pylaia-newseye-austrian)), with a
language model of characters that Seshat.jl estimated from the text of the training lines of
[Teklia/NewsEye-Austrian-line](https://huggingface.co/datasets/Teklia/NewsEye-Austrian-line) (MIT), the lines of the
NewsEye / READ OCR training dataset from Austrian Newspapers (19th C.) by Guenter Muehlberger and Guenter Hackl
([doi:10.5281/zenodo.3387369](https://doi.org/10.5281/zenodo.3387369), CC BY 4.0), and
CASIA-HWDB2, which `load_model(:casia_hwdb2)` installs, with its language model of characters
([huggingface.co/Teklia/pylaia-casia-hwdb2](https://huggingface.co/Teklia/pylaia-casia-hwdb2)).
Gujarati OCR, which `load_model(:gujarati_ocr)` installs, is GIL AI Department's
([huggingface.co/umangchaudhari/gujarati-ocr](https://huggingface.co/umangchaudhari/gujarati-ocr)), under the Apache
License 2.0. The test line `test/data/trocr_gujarati.png` is cut from page 22 of Govardhanram Tripathi's
Saraswatichandra, Part 1 (1887), in the public domain, from
[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Saraswati_Chandra_Part_1.pdf).
ru-trocr-1700s, which `load_model(:ru_trocr_1700s)` installs, is Maria Levchenko's
([huggingface.co/taiga75/ru-trocr-1700s](https://huggingface.co/taiga75/ru-trocr-1700s)), under the MIT licence, fine-tuned
from raxtemur's trocr-base-ru ([huggingface.co/raxtemur/trocr-base-ru](https://huggingface.co/raxtemur/trocr-base-ru),
Apache License 2.0). The test lines `test/data/trocr_russian.png` are the first seven lines of page 40 of Mikhail
Lomonosov's Russian Grammar (1755), cut from the page and scaled to half its size, in the public domain, from
[Wikimedia Commons](https://commons.wikimedia.org/wiki/File:%D0%A0%D0%BE%D1%81%D1%81%D0%B8%D0%B9%D1%81%D0%BA%D0%B0%D1%8F_%D0%B3%D1%80%D0%B0%D0%BC%D0%BC%D0%B0%D1%82%D0%B8%D0%BA%D0%B0_%28%D0%9B%D0%BE%D0%BC%D0%BE%D0%BD%D0%BE%D1%81%D0%BE%D0%B2_1755%29.djvu).
cyrillic-htr-model, which `load_model(:cyrillic_htr)` installs, is the National Archives of Finland's (Kansallisarkisto,
[huggingface.co/Kansallisarkisto/cyrillic-htr-model](https://huggingface.co/Kansallisarkisto/cyrillic-htr-model)), under the
Apache License 2.0, fine-tuned from Microsoft's trocr-large-handwritten. The test lines `test/data/trocr_cyrillic_hand.png`
are the ten lines of Alexander Pushkin's autograph of the Akathist to Ekaterina Nikolaevna Karamzina (1827), in grey, in
the public domain, from [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:%D0%90%D0%BA%D0%B0%D1%84%D0%B8%D1%81%D1%82_%D0%95%D0%BA%D0%B0%D1%82%D0%B5%D1%80%D0%B8%D0%BD%D0%B5_%D0%9D%D0%B8%D0%BA%D0%BE%D0%BB%D0%B0%D0%B5%D0%B2%D0%BD%D0%B5_%D0%9A%D0%B0%D1%80%D0%B0%D0%BC%D0%B7%D0%B8%D0%BD%D0%BE%D0%B9.jpg).
cyrillic-large-handwritten, which `load_model(:cyrillic_large)` installs, is the National Archives of Finland's too
([huggingface.co/Kansallisarkisto/cyrillic-large-handwritten](https://huggingface.co/Kansallisarkisto/cyrillic-large-handwritten)),
under the Apache License 2.0, a DINOv2 encoder and a RoBERTa decoder fine-tuned from their cyrillic-large-stage1; it is
tested on the same lines of Pushkin's.
The test line `test/data/trocr_line.png` is cut from folio 228r of Leipzig,
Universitätsbibliothek, Ms 758, and scaled to half its size, from
[CREMMA Medieval LAT](https://github.com/HTR-United/CREMMA-Medieval-LAT), under the Creative Commons Attribution 4.0
International licence ([creativecommons.org/licenses/by/4.0](https://creativecommons.org/licenses/by/4.0/)).

`src/trocr.jl` also ports to Julia how [NDLkotenOCR](https://github.com/ndl-lab/ndlkotenocr_cli) at commit 939cbfa
cuts and turns a line before reading it (`src/text_kotenseki_recognition/text_recognition.py`), Copyright the National
Diet Library, under the Creative Commons Attribution 4.0 International licence, changed in being written in another
language. Four of the files of NDLkotenOCR's model (`model-ver2.zip`), which `load_model(:ndlkotenocr)` installs, are the
National Diet Library's, under the same licence.

`src/vit.jl` is a port to Julia of the encoders of Hugging Face's [transformers](https://github.com/huggingface/transformers)
5.27.1, in reading and training: ViT (`models/vit/modeling_vit.py`), DINOv2 (`models/dinov2/modeling_dinov2.py`, its
LayerScale and its SwiGLU feed-forward layer), DINOv2 with registers
(`models/dinov2_with_registers/modeling_dinov2_with_registers.py`) and DINOv3 (`models/dinov3_vit/modeling_dinov3_vit.py`,
its rotary positions and gated feed-forward layer), Copyright 2018–2026 The Hugging Face Team, under the
Apache License 2.0, and of the bicubic interpolation of PyTorch's `interpolate`, with and without antialiasing
(`aten/src/ATen/native/UpSample.h`, `aten/src/ATen/native/cpu/UpSampleKernel.cpp`), under the BSD 3-Clause licence, changed
in being written in another language. The files of `test/data/vit_registers`, `test/data/vit_dinov3_gelu` and
`test/data/vit_dinov3_gated`, models of random weights and their gradients, were made by transformers 5.27.1 and PyTorch
2.14.0.

`src/lora.jl` follows Hugging Face's [peft](https://github.com/huggingface/peft) 0.22.0 in its low-rank adapters
(`src/peft/tuners/lora/layer.py`, `src/peft/tuners/lora/model.py`: the initialisation of A and B, the scale, the layers
of `"all-linear"`, the merge) and in the files of an adapter it saves and reads (`adapter_model.safetensors`,
`adapter_config.json`), Copyright 2023–2026 The Hugging Face Team, under the Apache License 2.0, changed in being
written in another language. The files of `test/data/lora_vit_registers` and `test/data/lora_vit_dinov3_gated`,
adapters of random weights and their gradients, were made by peft 0.22.0, transformers 5.27.1 and PyTorch 2.14.0.

`src/causal_decoder.jl` follows Hugging Face's transformers 5.8.1 (`models/llama`, `models/paddleocr_vl`), Copyright The
HuggingFace Team and The PaddlePaddle Team, under the Apache License 2.0, in a decoder of the Llama family (its RMS
normalisation, grouped-query attention, rotary positions, of one section or of three as Qwen2-VL's, and SwiGLU), changed in
being written in another language, with a backward pass of its own. The files of `test/data/causal_decoder`, a decoder of
random weights, its gradients and those of LoRA adapters, were made by transformers 5.27.1, peft 0.22.0 and PyTorch 2.14.0.

`src/vision_encoder.jl` follows Hugging Face's transformers 5.27.1 (`models/siglip`, `models/paddleocr_vl`), Copyright The
HuggingFace Team and The PaddlePaddle Team, under the Apache License 2.0, in a vision encoder of the SigLIP family (its layer
normalisations, attention with rotary positions in two dimensions, the GELU of its feed-forward layers and the bilinear
interpolation of its learned positions) and the projector that joins its patches, changed in being written in another
language, with a backward pass of its own. The files of `test/data/paddleocrvl_training`, a PaddleOCR-VL of random weights,
its gradients and those of LoRA adapters, were made by transformers 5.27.1, peft 0.22.0 and PyTorch 2.14.0.

`src/trocr_tokens.jl` is a port to Julia of parts of Hugging Face's [tokenizers](https://github.com/huggingface/tokenizers)
0.23.3: the BPE trainer (`models/bpe/trainer.rs`, `models/bpe/word.rs`), the Unigram model's best path
(`encode_optimized` of `models/unigram/model.rs`, after SentencePiece's `unigram_model.cc`), the added tokens, the
pre-tokenizers WhitespaceSplit and Metaspace and the decoder Metaspace, BERT's normaliser (`normalizers/bert.rs`) and the
WordPiece tokens of one character each of NDLkotenOCR's tokenizer, and of
[spm_precompiled](https://github.com/huggingface/spm_precompiled) 0.1.4, which reads SentencePiece's compiled rules of
normalisation (Precompiled), Copyright The HuggingFace Team, under the Apache License 2.0, changed in being written in
another language. XLM-RoBERTa's `tokenizer.json`, which `new_model(TrOCRRecogniser, folder; tokens = :xlm_roberta)`
downloads from [huggingface.co/FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base), is
Facebook AI's, under the MIT licence (`LICENSES/XLM-RoBERTa-MIT.txt`). The values of `test/data/trocr_tokens.json` were
computed by tokenizers 0.23.3.

## Files ported from PyLaia

`src/pylaia.jl` is a port to Julia of [PyLaia](https://gitlab.teklia.com/atr/pylaia) 1.1.2: its network LaiaCRNN
(`laia/models/htr/laia_crnn.py`, `laia/models/htr/conv_block.py`), its sequencer of the columns of an image
(`laia/nn/image_pooling_sequencer.py`, `laia/nn/image_to_sequence.py`) and its preparation of a line image
(`laia/data/transforms/vision/transforms.py`), Copyright 2017 Joan Puigcerver, under the MIT licence
([LICENSES/PyLaia-MIT.txt](LICENSES/PyLaia-MIT.txt)), changed in being written in another language.
`src/pylaia_training.jl` ports, under the same licence, the defaults of PyLaia's training (`laia/common/arguments.py`),
its CTC loss (`laia/losses/ctc_loss.py`) and its drawing of a new output layer (`laia/common/loader.py`), changed in
being written in another language and in keeping the running means and variances of the batch normalisations.
`src/pylaia.jl` writes a model's folder as PyLaia's loader (`laia/common/loader.py`) and its training from a checkpoint
read it, under the same licence.
`src/pylaia_onnx.jl` writes LaiaCRNN's network, as `src/pylaia.jl` ports it, as an ONNX graph, the width of each line
after each convolution and pooling computed as PyLaia computes it (`laia/models/htr/conv_block.py`), under the same
licence.

## Unicode data

`src/bidi_data.jl` holds the bidirectional classes, paired brackets and mirrored characters, and
`src/unicode_scripts.jl` the scripts of the code points (`Scripts.txt`), of the Unicode Character Database 17.0.0,
Copyright © 1991–2026 Unicode, Inc., under the Unicode License v3
([LICENSES/Unicode-3.0.txt](LICENSES/Unicode-3.0.txt)).

## Code following other libraries

These files compute some operations as the code of other libraries computes them, so that Seshat gives the
same values as Kraken, which calls those libraries. The parts that follow that code remain under the libraries'
licences, with their copyright.

| Library | Licence | Copyright | Files |
|---|---|---|---|
| [Pillow](https://github.com/python-pillow/Pillow) 13 (`libImaging/Draw.c`, `Geometry.c`, `Resample.c`, `Convert.c`, `GetBBox.c`) | MIT-CMU ([LICENSES/Pillow-MIT-CMU.txt](LICENSES/Pillow-MIT-CMU.txt)) | © 1997–2011 Secret Labs AB; © 1995–2011 Fredrik Lundh and contributors; © 2010 Jeffrey 'Alex' Clark and contributors | `src/pillow.jl` |
| [SciPy](https://github.com/scipy/scipy) 1.16 (`ndimage`) | BSD 3-Clause ([LICENSES/SciPy-BSD-3-Clause.txt](LICENSES/SciPy-BSD-3-Clause.txt)) | © 2001–2002 Enthought, Inc.; 2003 SciPy Developers | `src/filters.jl`, `src/baselines.jl`, `src/outlines.jl` |
| [scikit-image](https://github.com/scikit-image/scikit-image) 0.26 | BSD 3-Clause, and BSD 2-Clause for `graph/_mcp.pyx` and `graph/heap.pyx` ([LICENSES/scikit-image.txt](LICENSES/scikit-image.txt)) | © 2009–2022 the scikit-image team, and the holders that file names | `src/filters.jl`, `src/baselines.jl`, `src/outlines.jl`, `src/lines.jl`, `src/segtraining.jl` |
| [PyTorch](https://github.com/pytorch/pytorch) 2.14 (CTC loss, group normalisation, LSTM, the learning-rate schedulers; `grid_sample`, `linspace` and the bicubic `interpolate`) | BSD 3-Clause ([LICENSES/PyTorch-BSD-3-Clause.txt](LICENSES/PyTorch-BSD-3-Clause.txt)) | © 2016– Facebook, Inc. and the holders that file names | `src/gradient.jl`, `src/backward.jl`, `src/network.jl`, `src/training.jl`, `src/segtraining.jl`, `src/doclayout.jl`, `src/doclayout_training.jl`, `src/pylaia_training.jl`, `src/trocr.jl`, `src/vit.jl` |
| [torchvision](https://github.com/pytorch/vision) 0.29 (`transforms.v2`) | BSD 3-Clause ([LICENSES/torchvision-BSD-3-Clause.txt](LICENSES/torchvision-BSD-3-Clause.txt)) | © 2016 Soumith Chintala | `src/augment.jl` |
| [Shapely](https://github.com/shapely/shapely) 2.1 (`ops.split`) | BSD 3-Clause ([LICENSES/Shapely-BSD-3-Clause.txt](LICENSES/Shapely-BSD-3-Clause.txt)) | © 2007 Sean C. Gillies; 2019 Casper van der Wel; 2007–2022 Shapely Contributors | `src/segtraining.jl` |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) 1.32 (`NonMaxSuppression`) | MIT ([LICENSES/ONNXRuntime-MIT.txt](LICENSES/ONNXRuntime-MIT.txt)) | © Microsoft Corporation | `src/rtmdet.jl` |
| [OpenCV](https://github.com/opencv/opencv) 4.10 (`resize`, `convexHull`, `minAreaRect`, `boxPoints`, `getPerspectiveTransform`, `invert`, `warpPerspective`; `fillPoly`, `clipLine`, `dilate`, `erode`, `getStructuringElement`, `threshold` with Otsu's method, `connectedComponentsWithStats`, `perspectiveTransform`, `contourArea`, `isContourConvex`; and of its Carotene library for Arm processors, `cvtColor` to grey and `divide`) | Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)) | © 2000–2024 Intel Corporation, Willow Garage, the OpenCV Foundation, NVIDIA Corporation and the holders its files name | `src/paddleocr.jl`, `src/paddledet.jl`, `src/doclayout.jl`, `src/opencv.jl` |
| [NumPy](https://github.com/numpy/numpy) 2.3 (`npysort/quicksort.cpp` and `heapsort.cpp`, the argsort of its introsort; the pairwise sum of `add.reduce`; `percentile`, `median`, `interp` and `linspace`) | BSD 3-Clause ([LICENSES/NumPy-BSD-3-Clause.txt](LICENSES/NumPy-BSD-3-Clause.txt)) | © 2005–2025 NumPy Developers | `src/doclayoutpost.jl`, `src/formulasplit.jl` |
| [Clipper](https://sourceforge.net/projects/polyclipping/) 6.4.2, as pyclipper wraps it (`ClipperOffset`) | Boost Software License 1.0 ([LICENSES/BSL-1.0.txt](LICENSES/BSL-1.0.txt)) | © 2010–2017 Angus Johnson | `src/paddledet.jl` |
| [torchmetrics](https://github.com/Lightning-AI/torchmetrics) 1.9 (multilabel accuracy and Jaccard index) | Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)) | © The Lightning team | `src/segtraining.jl` |
