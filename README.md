# Seshat.jl

*Seshat, the ancient Egyptian goddess of writing and record-keeping, was the Mistress of Scribes and the Lady of the
House of Books.*

Reading historical manuscripts and printed books in Julia, without Python:

- **Segmentation:** it finds a page's text lines and regions and writes them to an ALTO or PAGE file.
- **Recognition:** it reads each line's text with a published model, such as CATMuS Medieval for manuscripts, or
  CATMuS-Print and, with `Tesseract_jll`, the models of tessdata_best, run by Tesseract, for printed books.
- **Ground truth:** it cuts a transcription without line breaks into a page's lines.
- **Evaluation:** it measures the text read against a ground truth, by its character and word error rates, beside
  other systems, such as BLLA and CATMuS Medieval run by Kraken 7.2, in a Python environment of your own
  (`pip install kraken==7.2`), whose `kraken` is on the PATH or in `ENV["SESHAT_KRAKEN"]`.
- **Fine-tuning:** it trains a recognition model further on transcribed pages.

It reads and writes the model files of [Kraken](https://kraken.re) 7.2, and gives the lines and text the models give when Kraken runs them.

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/Trumpingtons/Seshat.jl")
```

## Quick start

```julia
using Seshat

segmenter = load_segmenter(:default_segmentation)  # downloaded the first time, then kept
image = read_image("folio_12r.jpg")
s = segment(segmenter, image; path = "folio_12r.jpg")
write_alto("folio_12r.alto.xml", s)

model = load_model(:catmus_medieval)
for p in recognise(model, image, s.lines)
    println(p.id, ": ", p.text)
end

tuned, report = fine_tune(model, ["folio_12r.gt.xml", "folio_1v.xml"]; validation = ["folio_2r.xml"])
save_model("my_model.mlmodel", tuned)
```

Start Julia with `-t auto` to use every core.

## Documentation

The [vignette](vignette/Seshat.tex) describes each function and its checks against Kraken 7.2 and PyTorch.

## Licence

MIT, except the files ported from Kraken 7.2 (Apache 2.0) and code following other libraries: see
[NOTICE.md](NOTICE.md). The models are downloaded, not bundled.
