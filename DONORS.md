# Donors and licences

Checked 24 to 29 December 2026.

## Used

| Donor | What it gives | Licence | In this repository? |
|---|---|---|---|
| [PP-OCRv6 small, recogniser](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_rec_safetensors) | The starting network and weights for our model | Apache-2.0 (code and weights) | Yes, changed: `textreader/models/latin.onnx` |
| [PP-OCRv6 medium, recogniser](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_safetensors) | The starting network and weights for the larger recogniser, which reads unsure lines again | Apache-2.0 (code and weights) | Yes, changed: `textreader/models/latin-large.onnx` |
| [PP-OCRv6 small, line finder](https://huggingface.co/PaddlePaddle/PP-OCRv6_small_det) | Finds the lines of text. We use it as it comes, a copy trained further to notice emojis, and one trained further on blurred lines | Apache-2.0 (code and weights) | The trained copies, yes: `textreader/models/finder.onnx` and `lead.onnx`. The original comes with RapidOCR |
| [PP-OCRv6 medium, line finder](https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_det_onnx) | Finds the lines of the third reading: logos, labels, poor print | Apache-2.0 (code and weights) | Yes, as it comes, its weights stored with 16 bits: `textreader/models/finder-medium.onnx` |
| [RapidOCR](https://github.com/RapidAI/RapidOCR) | Runs the line finders, and carries PP-OCRv6's own small recogniser, which does the third reading | Apache-2.0 | No, a dependency |
| [Letterpress word list](https://github.com/lorenbrichter/Words) | English words, to settle unsure letters | CC0-1.0 (public domain) | Yes, its words of 3 to 24 letters, taken from the npm copy `an-array-of-english-words` (MIT): `textreader/words/en.txt.xz` |
| [Tesseract](https://github.com/tesseract-ocr/tesseract) | Optional second opinion; reads 100+ languages | Apache-2.0 (code and models) | No, installed separately |
| [OpenCLIP ConvNeXt-Base](https://huggingface.co/laion/CLIP-convnext_base_w-laion2B-s13B-b82K-augreg), its picture half, from [timm's copy](https://huggingface.co/timm/convnext_base.clip_laion2b_augreg) | The starting network and weights for the emoji reader, which takes a second look at emojis | MIT (timm's copy: Apache-2.0) | Yes, changed: `emojireader/model.onnx` and the `.data` files beside it |
| [OpenCLIP ConvNeXt-Large](https://huggingface.co/laion/CLIP-convnext_large_d.laion2B-s26B-b102K-augreg), its picture half, from [timm's copy](https://huggingface.co/timm/convnext_large_mlp.clip_laion2b_augreg) | The same for a second, larger network that names emojis together with the first | MIT (timm's copy: Apache-2.0) | Yes, changed: in the same files |
| [ResNet-18](https://huggingface.co/timm/resnet18.a1_in1k), without its last part | The starting network and weights for the emoji reader's finder, which marks the emojis on a page | Apache-2.0 | Yes, changed: `emojireader/finder.onnx` |
| [timm](https://github.com/huggingface/pytorch-image-models) | Those three networks in PyTorch, for training | Apache-2.0 | No, training only |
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
| [Fluent Emoji 3D, one picture each](https://www.npmjs.com/package/@lobehub/fluent-emoji-3d) | Training | MIT |
| [FxEmoji](https://github.com/mozilla/fxemoji) | Training | Apache-2.0 |
| [EmojiOne 2](https://github.com/joypixels/emojione), and its successor [EmojiTwo](https://github.com/EmojiTwo/emojitwo) | Training | CC-BY-4.0 |
| [Streamline emojis](https://www.npmjs.com/package/@iconify-json/streamline-emojis), by Streamline | Training | CC-BY-4.0 |
| [Xero Emoji](https://github.com/maximusmaximus/xeroemoji), by Max Infeld | Training | CC-BY-4.0 |
| [With Icons](https://github.com/withevergrow/withicons), three coloured sets, and [Iconito](https://www.npmjs.com/package/@iconify-json/iconito) | Training, where an icon has an emoji's name | MIT |
| [Twemoji](https://github.com/jdecked/twemoji), its drawings from [Iconify](https://www.npmjs.com/package/@iconify-json/twemoji) | Training the emoji reader. The recogniser never learned from it | CC-BY-4.0 |
| [Twemoji font](https://www.npmjs.com/package/twemoji-colr-font) | Testing | OFL-1.1 as published; the drawings are CC-BY-4.0 |
| [Sensa Emoji](https://github.com/sensadesign/sensaemoji), by Sensa | Training the emoji reader | MIT |
| [Fluent Emoji High Contrast](https://www.npmjs.com/package/@iconify-json/fluent-emoji-high-contrast) | Training the emoji reader | MIT |
| [EmojiOne in one colour](https://www.npmjs.com/package/@iconify-json/emojione-monotone) | Training the emoji reader | CC-BY-4.0 |
| [Lucide icons](https://lucide.dev) | Training | ISC |
| [Phosphor](https://phosphoricons.com) and [Bootstrap](https://icons.getbootstrap.com) icons | Training | MIT |
| [Material Design Icons](https://pictogrammers.com/library/mdi/) | Training | Apache-2.0 |
| Remix, Carbon and MingCute icons | Training | Apache-2.0 |
| Heroicons, Iconoir, Ionicons, Fluent, Hugeicons and TDesign icons | Training | MIT |
| [Solar](https://www.npmjs.com/package/@iconify-json/solar) by 480 Design, [Streamline](https://www.npmjs.com/package/@iconify-json/streamline) by Streamline, [Font Awesome 7](https://fontawesome.com) by Dave Gandy | Training | CC-BY-4.0 |
| [Game-icons.net](https://game-icons.net), by its many authors | Training | CC-BY-3.0 |
| [Logos](https://www.npmjs.com/package/@iconify-json/logos) and [Cryptocurrency icons](https://www.npmjs.com/package/@iconify-json/cryptocurrency-color), so the emoji reader learns what is no emoji | Training | CC0-1.0; the logos are the marks of their owners |
| [Flag Icons](https://github.com/lipis/flag-icons), [Circle Flags](https://github.com/HatScripts/circle-flags), [VSCode Icons](https://github.com/vscode-icons/vscode-icons), [Devicon](https://github.com/devicons/devicon), [Skill Icons](https://github.com/tandpfun/skill-icons), for the same | Training | MIT; the logos are the marks of their owners |
| [OpenMoji](https://openmoji.org) | Testing | CC-BY-SA-4.0 |
| [Noto Emoji](https://www.npmjs.com/package/@fontsource/noto-emoji), Google's black outlines | Training and testing the emoji reader | OFL-1.1 |
| [Toss Face](https://github.com/toss/tossface) | Testing | Its own free licence |
| [Tabler icons](https://tabler.io/icons) | Testing | MIT |
| [CORD](https://huggingface.co/datasets/naver-clova-ix/cord-v2), train split: 800 photographed receipts, by Park et al. | Training the recogniser, the icon check and, with 250 of them, the emoji finder, no photo shared | CC-BY-4.0 |
| [CORU, or ReceiptSense](https://huggingface.co/datasets/abdoelsayed/CORU), train split of its OCR part: lines of real Egyptian receipts, by Abdallah et al. | Training the recogniser, no picture shared | CC-BY-4.0 |
| [TextOCR](https://textvqa.org/textocr), train split: words on 5,000 photos of signs and things, by Singh et al. | Training the recogniser, the icon check, the finder for blurred lines and, with 450 of them, the emoji finder, no photo shared | CC-BY-4.0; the photos are from [Open Images](https://storage.googleapis.com/openimages/web/index.html), CC-BY-2.0 as listed there |
| SCOWL word list (Debian `wamerican`) | Both, no word shared | Permissive, notice required if redistributed |
| Sample photos in scikit-image and scikit-learn | Both, no photo shared | Each has its own open licence, listed in those packages |

## Limits to know about

The donor's weights are Apache-2.0, but its makers trained them on data they
did not publish ([their paper](https://arxiv.org/abs/2606.13108) calls it
in-house). The licence lets us use and change the weights. Nobody outside can
check what the pictures behind them were.

The two donors of the emoji reader's namer learned from two billion pictures found on the web (LAION-2B)
with their captions. We never train on OpenMoji, Toss Face or the emojis
of Apple, Samsung and Meta, but
nobody can say whether some of their drawings were among those pictures. So
the scores on "unseen" styles may flatter it, by how much we can't know.

The emoji finder's donor learned from ImageNet, photos collected from the web
whose makers hold the rights to them. Its weights are Apache-2.0.

## Looked at, not used

| Project | Why not now |
|---|---|
| [PARSeq](https://github.com/baudm/parseq), [OpenOCR / SVTRv2](https://github.com/topdu/OpenOCR), [docTR](https://github.com/mindee/doctr) | Apache-2.0 code and good designs. Mostly built for words in street photos or scanned documents, and a second network would double the training work. PARSeq and SVTRv2 are the first to try if this network stops improving. |
| [HeOCR Hebrew model](https://huggingface.co/HeOCR/heocr-lines-modern), [a Hebrew fine-tune of PP-OCRv6 small](https://huggingface.co/davidventura/translator-ppocr-rec) | Apache-2.0 weights and the best leads for Hebrew. The second starts from the same donor as ours. HeOCR was trained partly on CC BY-SA text and some reprints of unverified US status, so check that before using it. |
