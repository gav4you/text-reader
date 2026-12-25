# Donors and licences

Checked 24 and 25 December 2026.

## Used

| Donor | What it gives | Licence | In this repository? |
|---|---|---|---|
| [PP-OCRv6 small, recogniser](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_safetensors) | The starting network and weights for our model | Apache-2.0 (code and weights) | Yes, changed: `textreader/models/latin.onnx` |
| [PP-OCRv6 medium, recogniser](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_safetensors) | The starting network and weights for the larger recogniser, which reads unsure lines again | Apache-2.0 (code and weights) | Yes, changed: `textreader/models/latin-large.onnx` |
| [PP-OCRv6 small, line finder](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det) | Finds the lines of text. We use it as it comes, and a copy trained further to notice emojis | Apache-2.0 (code and weights) | The trained copy, yes: `textreader/models/finder.onnx`. The original comes with RapidOCR |
| [RapidOCR](https://github.com/RapidAI/RapidOCR) | Runs the line finder | Apache-2.0 | No, a dependency |
| [Letterpress word list](https://github.com/lorenbrichter/Words) | English words, to settle unsure letters | CC0-1.0 (public domain) | Yes, its words of 3 to 24 letters, taken from the npm copy `an-array-of-english-words` (MIT): `textreader/words/en.txt.xz` |
| [Tesseract](https://github.com/tesseract-ocr/tesseract) | Optional second opinion; reads 100+ languages | Apache-2.0 (code and models) | No, installed separately |
| [Transformers](https://github.com/huggingface/transformers) | The donor network in PyTorch, for training | Apache-2.0 | No, training only |

The network that takes a second look at emojis (`textreader/models/emoji.onnx`)
has no donor. It was trained here from nothing, on the emoji drawings below.

Used only to draw training and test pictures, never included here:

| Material | Used for | Licence |
|---|---|---|
| 252 font families from [Fontsource](https://fontsource.org) | Both, no family shared | OFL-1.1, except Roboto Slab (Apache-2.0) and the three Ubuntu families (UFL-1.0) |
| 471 photos from [Lorem Picsum](https://picsum.photos) | Training | [Unsplash licence](https://unsplash.com/license) |
| Noto Color Emoji | Training | OFL-1.1 |
| [Fluent Emoji](https://github.com/microsoft/fluentui-emoji), flat and 3D | Training | MIT |
| Noto Emoji, first and current drawings (the current ones from [Iconify](https://www.npmjs.com/package/@iconify-json/noto)) | Training | Apache-2.0 |
| [FxEmoji](https://github.com/mozilla/fxemoji) | Training | Apache-2.0 |
| [EmojiOne 2](https://github.com/joypixels/emojione) | Training | CC-BY-4.0 |
| [Twemoji font](https://www.npmjs.com/package/twemoji-colr-font) | Testing | OFL-1.1 as published; the drawings are CC-BY-4.0 |
| [Lucide icons](https://lucide.dev) | Training | ISC |
| [Phosphor](https://phosphoricons.com) and [Bootstrap](https://icons.getbootstrap.com) icons | Training | MIT |
| [Material Design Icons](https://pictogrammers.com/library/mdi/) | Training | Apache-2.0 |
| [Tabler icons](https://tabler.io/icons) | Testing | MIT |
| SCOWL word list (Debian `wamerican`) | Both, no word shared | Permissive, notice required if redistributed |
| Sample photos in scikit-image and scikit-learn | Both, no photo shared | Each has its own open licence, listed in those packages |

## A limit to know about

The donor's weights are Apache-2.0, but its makers trained them on data they
did not publish ([their paper](https://arxiv.org/abs/2606.13108) calls it
in-house). The licence lets us use and change the weights. Nobody outside can
check what the pictures behind them were.

## Looked at, not used

| Project | Why not now |
|---|---|
| [PARSeq](https://github.com/baudm/parseq), [OpenOCR / SVTRv2](https://github.com/topdu/OpenOCR), [docTR](https://github.com/mindee/doctr) | Apache-2.0 code and good designs. Mostly built for words in street photos or scanned documents, and a second network would double the training work. PARSeq and SVTRv2 are the first to try if this network stops improving. |
| [HeOCR Hebrew model](https://huggingface.co/HeOCR/heocr-lines-modern), [a Hebrew fine-tune of PP-OCRv6 small](https://huggingface.co/davidventura/translator-ppocr-rec) | Apache-2.0 weights and the best leads for Hebrew. The second starts from the same donor as ours. HeOCR was trained partly on CC BY-SA text and some reprints of unverified US status, so check that before using it. |
