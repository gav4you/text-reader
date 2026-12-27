# Donors and licences

Checked 24 and 25 December 2026.

## Used

| Donor | What it gives | Licence | In this repository? |
|---|---|---|---|
| [PP-OCRv6 small, recogniser](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_safetensors) | The starting network and weights for our model | Apache-2.0 (code and weights) | Yes, changed: `textreader/models/latin.onnx` |
| [PP-OCRv6 medium, recogniser](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_safetensors) | The starting network and weights for the larger recogniser, which reads unsure lines again | Apache-2.0 (code and weights) | Yes, changed: `textreader/models/latin-large.onnx` |
| [PP-OCRv6 small, line finder](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det) | Finds the lines of text. We use it as it comes, and a copy trained further to notice emojis | Apache-2.0 (code and weights) | The trained copy, yes: `textreader/models/finder.onnx`. The original comes with RapidOCR |
| [PP-OCRv6 medium, line finder](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_onnx) | Finds the lines of the third reading: logos, labels, poor print | Apache-2.0 (code and weights) | Yes, as it comes, its weights stored with 16 bits: `textreader/models/finder-medium.onnx` |
| [RapidOCR](https://github.com/RapidAI/RapidOCR) | Runs the line finders, and carries PP-OCRv6's own small recogniser, which does the third reading | Apache-2.0 | No, a dependency |
| [Letterpress word list](https://github.com/lorenbrichter/Words) | English words, to settle unsure letters | CC0-1.0 (public domain) | Yes, its words of 3 to 24 letters, taken from the npm copy `an-array-of-english-words` (MIT): `textreader/words/en.txt.xz` |
| [Tesseract](https://github.com/tesseract-ocr/tesseract) | Optional second opinion; reads 100+ languages | Apache-2.0 (code and models) | No, installed separately |
| [OpenCLIP ConvNeXt-Base](https://huggingface.co/laion/CLIP-convnext_base_w-laion2B-s13B-b82K-augreg), its picture half, from [timm's copy](https://huggingface.co/timm/convnext_base.clip_laion2b_augreg) | The starting network and weights for the namer, which takes a second look at emojis | MIT (timm's copy: Apache-2.0) | Yes, changed: `textreader/models/emoji.onnx` |
| [timm](https://github.com/huggingface/pytorch-image-models) | That network in PyTorch, for training | Apache-2.0 | No, training only |
| [Transformers](https://github.com/huggingface/transformers) | The donor network in PyTorch, for training | Apache-2.0 | No, training only |

Used only to draw training and test pictures, never included here:

| Material | Used for | Licence |
|---|---|---|
| 252 font families from [Fontsource](https://fontsource.org) | Both, no family shared | OFL-1.1, except Roboto Slab (Apache-2.0) and the three Ubuntu families (UFL-1.0) |
| 471 photos from [Lorem Picsum](https://picsum.photos) | Training | [Unsplash licence](https://unsplash.com/license) |
| Noto Color Emoji | Training | OFL-1.1 |
| [Fluent Emoji](https://github.com/microsoft/fluentui-emoji), flat and 3D | Training | MIT |
| Noto Emoji, first, 2020 and current drawings, and Blobmoji (from [Iconify](https://www.npmjs.com/package/@iconify-json/noto) and [svgmoji](https://github.com/svgmoji/svgmoji)) | Training | Apache-2.0 |
| [Fluent Emoji "modern"](https://www.npmjs.com/package/@lobehub/fluent-emoji-modern) | Training | MIT |
| [FxEmoji](https://github.com/mozilla/fxemoji) | Training | Apache-2.0 |
| [EmojiOne 2](https://github.com/joypixels/emojione), and its successor [EmojiTwo](https://github.com/EmojiTwo/emojitwo) | Training | CC-BY-4.0 |
| [Streamline emojis](https://www.npmjs.com/package/@iconify-json/streamline-emojis), by Streamline | Training | CC-BY-4.0 |
| [Xero Emoji](https://github.com/maximusmaximus/xeroemoji), by Max Infeld | Training | CC-BY-4.0 |
| [With Icons](https://github.com/withevergrow/withicons), three coloured sets, and [Iconito](https://www.npmjs.com/package/@iconify-json/iconito) | Training, where an icon has an emoji's name | MIT |
| [Twemoji font](https://www.npmjs.com/package/twemoji-colr-font) | Testing | OFL-1.1 as published; the drawings are CC-BY-4.0 |
| [Lucide icons](https://lucide.dev) | Training | ISC |
| [Phosphor](https://phosphoricons.com) and [Bootstrap](https://icons.getbootstrap.com) icons | Training | MIT |
| [Material Design Icons](https://pictogrammers.com/library/mdi/) | Training | Apache-2.0 |
| Remix, Carbon and MingCute icons | Training | Apache-2.0 |
| Heroicons, Iconoir, Ionicons, Fluent, Hugeicons and TDesign icons | Training | MIT |
| [Solar](https://www.npmjs.com/package/@iconify-json/solar) by 480 Design, [Streamline](https://www.npmjs.com/package/@iconify-json/streamline) by Streamline, [Font Awesome 7](https://fontawesome.com) by Dave Gandy | Training | CC-BY-4.0 |
| [Game-icons.net](https://game-icons.net), by its many authors | Training | CC-BY-3.0 |
| [OpenMoji](https://openmoji.org) | Testing | CC-BY-SA-4.0 |
| [Toss Face](https://github.com/toss/tossface) | Testing | Its own free licence |
| [Tabler icons](https://tabler.io/icons) | Testing | MIT |
| SCOWL word list (Debian `wamerican`) | Both, no word shared | Permissive, notice required if redistributed |
| Sample photos in scikit-image and scikit-learn | Both, no photo shared | Each has its own open licence, listed in those packages |

## Limits to know about

The donor's weights are Apache-2.0, but its makers trained them on data they
did not publish ([their paper](https://arxiv.org/abs/2606.13108) calls it
in-house). The licence lets us use and change the weights. Nobody outside can
check what the pictures behind them were.

The namer's donor learned from two billion pictures found on the web (LAION-2B)
with their captions. We never train on Twemoji, OpenMoji or Toss Face, but
nobody can say whether some of their drawings were among those pictures. So
the scores on "unseen" styles may flatter it, by how much we can't know.

## Looked at, not used

| Project | Why not now |
|---|---|
| [PARSeq](https://github.com/baudm/parseq), [OpenOCR / SVTRv2](https://github.com/topdu/OpenOCR), [docTR](https://github.com/mindee/doctr) | Apache-2.0 code and good designs. Mostly built for words in street photos or scanned documents, and a second network would double the training work. PARSeq and SVTRv2 are the first to try if this network stops improving. |
| [HeOCR Hebrew model](https://huggingface.co/HeOCR/heocr-lines-modern), [a Hebrew fine-tune of PP-OCRv6 small](https://huggingface.co/davidventura/translator-ppocr-rec) | Apache-2.0 weights and the best leads for Hebrew. The second starts from the same donor as ours. HeOCR was trained partly on CC BY-SA text and some reprints of unverified US status, so check that before using it. |
