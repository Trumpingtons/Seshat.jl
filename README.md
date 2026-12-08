# Seshat.jl

*Seshat, the ancient Egyptian goddess of writing and record-keeping, was the Mistress of Scribes and the Lady of the
House of Books.*

Reading historical manuscripts and printed books in Julia, without Python:

- **Segmentation:** it finds a page's text lines and regions and writes them to an ALTO or PAGE file.
- **Recognition:** it reads each line's text with a published model: CATMuS Medieval for manuscripts, CATMuS-Print
  for printed books, PP-OCRv6 [Medium] for both, or, with `Tesseract_jll`, Tesseract's tessdata_best.
- **Ground truth:** it cuts a transcription without line breaks into a page's lines.
- **Evaluation:** it measures the text read against a ground truth, by character and word error rates, beside other
  systems.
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

result = fine_tune("ground_truth")  # one call
```

## Documentation

The [vignette](vignette/Seshat.tex) describes each function and its checks against Kraken 7.2 and PyTorch.

## Licence

MIT, except code ported from or following other projects: see [NOTICE.md](NOTICE.md). The models are downloaded, not bundled.
