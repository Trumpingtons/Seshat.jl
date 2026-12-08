# Third-party code

Seshat.jl is under the MIT licence ([LICENSE](LICENSE)), except for the files below.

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

## Unicode data

`src/bidi_data.jl` holds the bidirectional classes, paired brackets and mirrored characters of the Unicode Character
Database 17.0.0, Copyright © 1991–2026 Unicode, Inc., under the Unicode License v3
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
| [PyTorch](https://github.com/pytorch/pytorch) 2.14 (CTC loss, group normalisation, LSTM, the learning-rate schedulers) | BSD 3-Clause ([LICENSES/PyTorch-BSD-3-Clause.txt](LICENSES/PyTorch-BSD-3-Clause.txt)) | © 2016– Facebook, Inc. and the holders that file names | `src/gradient.jl`, `src/backward.jl`, `src/network.jl`, `src/training.jl`, `src/segtraining.jl` |
| [torchvision](https://github.com/pytorch/vision) 0.29 (`transforms.v2`) | BSD 3-Clause ([LICENSES/torchvision-BSD-3-Clause.txt](LICENSES/torchvision-BSD-3-Clause.txt)) | © 2016 Soumith Chintala | `src/augment.jl` |
| [Shapely](https://github.com/shapely/shapely) 2.1 (`ops.split`) | BSD 3-Clause ([LICENSES/Shapely-BSD-3-Clause.txt](LICENSES/Shapely-BSD-3-Clause.txt)) | © 2007 Sean C. Gillies; 2019 Casper van der Wel; 2007–2022 Shapely Contributors | `src/segtraining.jl` |
| [torchmetrics](https://github.com/Lightning-AI/torchmetrics) 1.9 (multilabel accuracy and Jaccard index) | Apache License 2.0 ([LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt)) | © The Lightning team | `src/segtraining.jl` |
