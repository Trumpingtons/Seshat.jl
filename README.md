# Seshat.jl

*Seshat, the ancient Egyptian goddess of writing and record-keeping, was the Mistress of Scribes and the Lady of the
House of Books.*

Reading historical manuscripts and printed books in Julia, without Python:

- **Segmentation:** it finds a page's lines and regions with Kraken's, NDLkotenOCR-Lite's or PaddlePaddle's models,
  written to ALTO or PAGE.
- **Recognition:** it reads each line's text with a published model: CATMuS Medieval, TRIDIS v2, TrOCR Medieval Base and Himanis for
  manuscripts, cyrillic-htr-model and cyrillic-large-handwritten for Russian handwriting, CATMuS-Print, NewsEye Austrian and ru-trocr-1700s for printed books, PP-OCRv6 [Medium] for both, PaddlePaddle's PP-OCRv6 and CASIA-HWDB2 for Chinese, NDLOCR-Lite, NDLkotenOCR and NDLkotenOCR-Lite
  for Japanese, or Tesseract.
- **Authoritative transcription:** it cuts an unbroken transcription into a page's lines.
- **Evaluation:** it measures character and word error rates against an authoritative transcription.
- **Fine-tuning:** it trains a recognition or layout model further on transcribed pages.

It reads and writes [Kraken](https://kraken.re) 7.2's and PyLaia's models, giving Kraken's lines and text.

## Installation

```julia
using Pkg
Pkg.add(url="https://github.com/Trumpingtons/Seshat.jl")
```

Most models come installed; the others download on first use.

## Quick start

```julia
using Seshat

segmenter = load_segmenter(:default_segmentation)
image = read_image("folio_12r.jpg")
s = segment(segmenter, image; path = "folio_12r.jpg")
write_alto("folio_12r.alto.xml", s)

model = load_model(:catmus_medieval)
for p in recognise(model, image, s.lines)
    println(p.id, ": ", p.text)
end

tuned, report = fine_tune(model, ["folio_12r.xml", "folio_1v.xml"]; validation = ["folio_2r.xml"])
save_model("my_model.mlmodel", tuned)

result = fine_tune("transcribed_pages")
layout = fine_tune_layout("transcribed_pages")
```

## Documentation

The [vignette](vignette/Seshat_vign.tex) describes each function and its checks; the [Companion](vignette/Seshat_comp.tex), Seshat's Palette, explains old writing and how a machine reads it to readers new to both.

## Licence

MIT, except code ported from or following other projects, and the models: see [NOTICE.md](NOTICE.md).
