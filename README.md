# DOTA: Deformable Optimized Transformer Architecture for End-to-End Text Recognition with Retrieval-Augmented Generation

[![Paper](https://img.shields.io/badge/IEEE%20KST-2025-blue)](#citation)

PyTorch code for **DOTA**, from

> Naphat Nithisopa and Teerapong Panboonyuen. *DOTA: Deformable Optimized Transformer Architecture for End-to-End Text Recognition with Retrieval-Augmented Generation.* 2025 17th International Conference on Knowledge and Smart Technology (KST), IEEE, pp. 301–306.

DOTA reads the text in cropped word images ("scene text recognition"). It combines a ResNet-50 backbone, with deformable convolutions in its third and fourth stages, and a Vision Transformer encoder. It adds adaptive dropout, decodes with a Conditional Random Field (CRF), and can correct its output with retrieval from a word list.

## Contents

- [How it works](#how-it-works)
- [Installation](#installation)
- [Quick start on synthetic data](#quick-start-on-synthetic-data)
- [Reproducing the paper setting](#reproducing-the-paper-setting)
- [Using your own data](#using-your-own-data)
- [Command-line options](#command-line-options)
- [Tests](#tests)
- [Results reported in the paper](#results-reported-in-the-paper)
- [Implementation notes](#implementation-notes)
- [Citation](#citation)

## How it works

```
image 3×32×128
  → ResNet-50, deformable convolutions in stages 3–4     local features, adapts to curved/distorted text
  → feature map 2048×2×32 → 64 tokens
  → linear projection + learnable class token + position embeddings
  → Transformer encoder, L pre-norm blocks (LN → MSA → +, LN → MLP → +)
  → first 26 output tokens → character scores            "c o f f e e [EOS] [PAD] …"
  → CRF (Viterbi)                                        best whole sequence, not best character per slot
  → optional retrieval-augmented decoding with a lexicon
```

| Paper | Code |
|---|---|
| Deformable convolutions replace the standard ones in the 3rd and 4th ResNet blocks ("RES50-DEF-(L3~L4)") | [`dota/backbone.py`](dota/backbone.py), [`dota/deform_conv.py`](dota/deform_conv.py) |
| ResNet + Vision Transformer, Fig. 1 (patch + position embedding, class token, Transformer encoder) | [`dota/model.py`](dota/model.py), [`dota/transformer.py`](dota/transformer.py) |
| Output sequence ending in [EOS], Fig. 1 | [`dota/tokenizer.py`](dota/tokenizer.py) |
| Conditional Random Field for sequence modeling ("DOTA + CRF") | [`dota/crf.py`](dota/crf.py) |
| Adaptive dropout | [`dota/adaptive_dropout.py`](dota/adaptive_dropout.py) |
| Dynamic learning-rate adaptation | `ReduceLROnPlateau` in [`train.py`](train.py) |
| Retrieval-Augmented Generation | [`dota/retrieval.py`](dota/retrieval.py) |
| Grad-CAM visualization, Fig. 4 | [`dota/gradcam.py`](dota/gradcam.py), `predict.py --gradcam` |

## Installation

Python 3.10 or newer (tested with 3.11). A CUDA GPU is needed to train on the full datasets. The quick start also runs on a laptop (CPU or Apple Silicon).

```shell
git clone https://github.com/pection/DOTA.git
cd DOTA
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # for a CUDA build of PyTorch, see https://pytorch.org first
python -m pytest                     # optional: 47 tests, about 15 seconds on CPU
```

All commands below are run from the `DOTA` folder with the virtual environment active.

## Quick start on synthetic data

This checks the whole pipeline in a few minutes without downloading anything. It renders 5,000 training and 500 validation word images, trains the `small` model (2.8M parameters), evaluates it, and reads three images.

```shell
# 1. Make the data (about 5 seconds)
python tools/make_synthetic_data.py --out data/synth_demo

# 2. Train (about 8 minutes on an Apple M-series GPU, longer on CPU)
python train.py \
    --train-data data/synth_demo/train \
    --val-data data/synth_demo/val \
    --preset small --lr 1e-3 --batch-size 64 \
    --num-iters 3000 --val-every 500 --warmup-iters 200 \
    --output runs/demo

# 3. Evaluate
python evaluate.py --checkpoint runs/demo/best.pt --data data/synth_demo/val

# 4. Read images, and save Grad-CAM heatmaps
python predict.py --checkpoint runs/demo/best.pt \
    data/synth_demo/val/images/000000.png \
    data/synth_demo/val/images/000001.png \
    data/synth_demo/val/images/000002.png \
    --gradcam runs/demo/gradcam
```

What you should see, from one run on an Apple M-series laptop (training took about 8 minutes):

- `train.py` prints a validation line every 500 iterations. Accuracy rises from about 0% to 60–65% by iteration 3,000, and the adaptive dropout rate moves up and down with the gap between training and validation loss.
- `evaluate.py` prints a table:

  ```
  dataset           samples  skipped  accuracy    1-NED
  val                   500        0    64.80%   86.25%
  total (weighted)      500             64.80%
  mean of datasets                      64.80%
  ```

- `predict.py` prints `path<TAB>text<TAB>confidence` for each image, for example `data/synth_demo/val/images/000001.png	five	0.9452`, and writes heatmaps to `runs/demo/gradcam/`.

The synthetic data is small and uses one font. These numbers only show that the code trains; they say nothing about benchmark accuracy.

## Reproducing the paper setting

The paper trains on MJSynth (90K) and SynthText (ST), and tests on IC13, IC15, SVT, IIIT5K, SVTP and CUTE80. All of them are distributed as LMDB files by Baek et al. (ICCV 2019).

### 1. Download the data

Download `data_lmdb_release.zip` from the [deep-text-recognition-benchmark data link](https://www.dropbox.com/sh/i39abvnefllx2si/AAAbAYRvxzRp3cIE5HzqUw3ra?dl=0) and unzip it into `data/`:

```shell
mkdir -p data
unzip data_lmdb_release.zip -d data/
```

You should then have:

```
data/data_lmdb_release/
├── training/
│   ├── MJ/            MJ_train, MJ_valid, MJ_test   (MJSynth, "90K")
│   └── ST/            SynthText
├── validation/        IC13 + IC15 + IIIT5K + SVT training images
└── evaluation/        CUTE80, IC03_860, IC03_867, IC13_857, IC13_1015,
                       IC15_1811, IC15_2077, IIIT5k_3000, SVT, SVTP
```

`train.py` and `evaluate.py` search folders recursively, so `--train-data data/data_lmdb_release/training` uses every MJ and ST LMDB.

### 2. Train

DOTA + Adaptive Dropout + CRF, with the ResNet-50 started from ImageNet weights (downloaded from PyTorch, 98 MB):

```shell
python train.py \
    --train-data data/data_lmdb_release/training \
    --val-data data/data_lmdb_release/validation \
    --preset base --pretrained-backbone --augment \
    --batch-size 96 --num-iters 300000 --val-every 2000 \
    --amp --workers 8 \
    --output runs/dota_crf
```

For "DOTA + Adaptive Dropout" without the CRF, add `--no-crf` and use another `--output` folder.

At the first start, every label is read to filter the training set (about 14 million images). That takes a few minutes before the first iteration. The output folder gets `last.pt`, `best.pt` (best validation accuracy) and `log.jsonl`. To continue an interrupted run:

```shell
python train.py \
    --train-data data/data_lmdb_release/training \
    --val-data data/data_lmdb_release/validation \
    --batch-size 96 --num-iters 300000 --val-every 2000 --amp --workers 8 \
    --output runs/dota_crf --resume runs/dota_crf/last.pt
```

### 3. Evaluate on the six benchmarks

```shell
python evaluate.py --checkpoint runs/dota_crf/best.pt \
    --data data/data_lmdb_release/evaluation/IC13_857 \
           data/data_lmdb_release/evaluation/IC15_1811 \
           data/data_lmdb_release/evaluation/SVT \
           data/data_lmdb_release/evaluation/IIIT5k_3000 \
           data/data_lmdb_release/evaluation/SVTP \
           data/data_lmdb_release/evaluation/CUTE80 \
    --json runs/dota_crf/benchmarks.json
```

Pass `--data data/data_lmdb_release/evaluation` to score all ten versions, including IC13_1015 and IC15_2077. Scoring follows Baek et al.: lower case, letters and digits only. The script prints accuracy and 1 − normalized edit distance for each dataset, then the total weighted by size and the plain mean.

### 4. Read new images

```shell
python predict.py --checkpoint runs/dota_crf/best.pt path/to/word.png path/to/folder/
```

Each line is `path<TAB>text<TAB>confidence`, where confidence is the model's probability of the whole predicted string. Add `--gradcam out/` to save Grad-CAM heatmaps like Fig. 4.

### 5. Retrieval-augmented decoding

With a word list (one word per line), `evaluate.py` and `predict.py` can correct predictions toward known words:

```shell
python predict.py --checkpoint runs/dota_crf/best.pt word.png --lexicon words.txt
python evaluate.py --checkpoint runs/dota_crf/best.pt --data data/data_lmdb_release/evaluation/SVT \
    --lexicon svt_words.txt --rag-k 10
```

For each image, the decoder retrieves the `--rag-k` words closest to the prediction (`0` = the whole list). It scores each one with the recognizer, log p(word | image), and keeps the best. With `--rag-margin M`, it switches to a lexicon word only if that word's log-probability is at most M below the model's own prediction. The default, `inf`, always returns a lexicon word. The paper's benchmark numbers use no lexicon.

## Using your own data

Put the images in a folder with a `labels.txt` that has one `<image path><TAB><label>` per line, with paths relative to the folder:

```
images/0001.jpg	coffee
images/0002.jpg	EXIT
```

The folder can be passed straight to `--train-data`, `--val-data` or `--data`. For large sets, convert it to LMDB first (faster to read):

```shell
python tools/create_lmdb.py --input my_words/ --output my_words_lmdb/
```

`--train-data` takes several paths, for example `data/data_lmdb_release/training my_words_lmdb`.

With `--charset 36` (the default), labels are lower-cased. Labels with other characters, or longer than `--max-length`, are skipped. Use `--charset 94` for case-sensitive text with punctuation. You can also pass the characters themselves, for example `--charset 0123456789`.

## Command-line options

`python train.py --help` lists everything. The main options:

| Option | Default | Meaning |
|---|---|---|
| `--preset` | `base` | `base` (ResNet-50 + 6-layer Transformer, 35.5M parameters), `small` (2.8M), `tiny` (0.3M) |
| `--no-crf` | off | Per-character softmax instead of the CRF |
| `--pretrained-backbone` | off | Start ResNet-50 from ImageNet weights (`base` only) |
| `--charset` / `--max-length` | `36` / `25` | Characters the model can output, and the longest word |
| `--img-size H W` | `32 128` | Input size; every image is resized to it |
| `--batch-size` / `--num-iters` | `96` / `300000` | |
| `--lr` / `--weight-decay` / `--warmup-iters` | `3e-4` / `0.05` / `1000` | AdamW with linear warm-up |
| `--lr-patience` / `--lr-factor` | `3` / `0.5` | Halve the LR after 3 validations without improvement |
| `--dropout` | `0.1` | Starting adaptive-dropout rate |
| `--dropout-min` / `--dropout-max` / `--dropout-step` | `0` / `0.3` / `0.02` | Range and step of the adaptive rate |
| `--fixed-dropout` | off | Keep the starting rate (turns adaptive dropout off) |
| `--augment` | off | Light brightness, contrast and rotation jitter |
| `--amp` | off | Mixed precision on CUDA |
| `--device` | `auto` | `cuda`, then Apple `mps`, then `cpu` |

## Tests

```shell
python -m pytest
```

The tests run on CPU with tiny models and generated images, and need no download. They check:

- **Deformable convolution:** equals a normal convolution at initialization; integer and fractional offsets sample the right pixels; matches torchvision's kernel.
- **Backbone:** deformable layers only in stages 3–4; parameter names match torchvision's ResNet-50, so ImageNet weights load.
- **CRF:** partition function and Viterbi path against brute-force enumeration.
- **Other components:** tokenizer, adaptive dropout, metrics, retrieval-augmented decoding, Grad-CAM.
- **Data:** LMDB and folder datasets, label filtering.
- **Scripts:** `train.py` (including resume), `evaluate.py` and `predict.py`, end to end.
- **Learning:** that the model can memorize a small batch of word images, with and without the CRF.

## Results reported in the paper

Word accuracy (%) from the paper, trained on MJSynth + SynthText. This repository does not include trained weights, and the numbers have not been re-run with this code.

| Model | IC13 | IC15 | SVT | IIIT5K | SVTP | CUTE80 |
|---|---|---|---|---|---|---|
| DOTA + Adaptive Dropout | 96.9 | 58.02 | 88.10 | 74.00 | 82.02 | 66.67 |
| DOTA + Adaptive Dropout + CRF | **97.32** | **58.26** | **88.10** | **74.13** | **82.17** | **66.67** |

Average over the six datasets with the CRF: 77.77%.

## Implementation notes

The paper describes the components but not every detail. Where it is silent, this code makes the following choices, which you can change with the options above:

- **Backbone strides.** Stages 2 and 3 halve only the height, and stage 4 keeps its size. A 32×128 image therefore gives 2×32 = 64 tokens in left-to-right order.
- **Output layout.** As in Fig. 1, the first `max_length + 1` encoder outputs (the class token first) predict the characters, then [EOS], then [PAD].
- **Adaptive dropout.** After each validation, the dropout rate goes up by `--dropout-step` when the validation loss is more than 5% above the training loss. It goes down when the validation loss is not above the training loss. It is kept within `[--dropout-min, --dropout-max]`.
- **Retrieval-Augmented Generation.** Implemented as lexicon retrieval plus re-scoring by the recognizer at decoding time, as described above. It needs no extra training.
- **Optimizer.** AdamW with warm-up. `ReduceLROnPlateau` on validation accuracy gives the learning-rate adaptation the paper mentions. The paper does not give the batch size, learning rate, Transformer size or number of iterations; the defaults here are common choices for a model of this size.

## Citation

If you find this helpful, please cite:

```bibtex
@inproceedings{nithisopa2025dota,
  title={DOTA: Deformable Optimized Transformer Architecture for End-to-End Text Recognition with Retrieval-Augmented Generation},
  author={Nithisopa, Naphat and Panboonyuen, Teerapong},
  booktitle={2025 17th International Conference on Knowledge and Smart Technology (KST)},
  pages={301--306},
  year={2025},
  organization={IEEE}
}
```

The training and evaluation data come from Baek et al., *What Is Wrong With Scene Text Recognition Model Comparisons? Dataset and Model Analysis*, ICCV 2019. Deformable convolutions are from Dai et al., *Deformable Convolutional Networks*, ICCV 2017.
