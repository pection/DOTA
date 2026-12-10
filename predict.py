"""Read the text in cropped word images.

    python predict.py --checkpoint runs/dota_crf/best.pt word1.png word2.jpg
    python predict.py --checkpoint runs/dota_crf/best.pt images/ --gradcam out/

Prints one line per image: path, prediction, confidence.
"""

import argparse
import math
import os

import torch
from PIL import Image

from dota import load_checkpoint
from dota.data import ImageTransform
from dota.engine import pick_device
from dota.gradcam import grad_cam, overlay
from dota.retrieval import LexiconRetriever, retrieval_augmented_decode

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def list_images(inputs):
    paths = []
    for item in inputs:
        if os.path.isdir(item):
            paths += sorted(
                os.path.join(item, f)
                for f in os.listdir(item)
                if f.lower().endswith(IMAGE_EXTENSIONS)
            )
        else:
            paths.append(item)
    return paths


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Recognize text in cropped word images.")
    p.add_argument("inputs", nargs="+", help="image files or folders")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lexicon", default=None, help="word list for retrieval-augmented decoding")
    p.add_argument("--rag-k", type=int, default=10)
    p.add_argument("--rag-margin", type=float, default=math.inf)
    p.add_argument("--gradcam", default=None, help="folder to save Grad-CAM overlays")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = pick_device(args.device)
    model, _ = load_checkpoint(args.checkpoint)
    model.to(device)
    cfg = model.config
    transform = ImageTransform(cfg.img_height, cfg.img_width, cfg.in_channels)
    retriever = LexiconRetriever.from_file(args.lexicon, model.tokenizer) if args.lexicon else None
    paths = list_images(args.inputs)
    if not paths:
        raise SystemExit("no images found")

    for start in range(0, len(paths), args.batch_size):
        batch_paths = paths[start : start + args.batch_size]
        images = []
        for path in batch_paths:
            with Image.open(path) as img:
                images.append(transform(img))
        images = torch.stack(images).to(device)
        with torch.no_grad():
            emissions = model(images).float()
            ids = model.decode_ids(emissions)
            texts = model.tokenizer.decode_batch(ids)
            if retriever is not None:
                texts = retrieval_augmented_decode(
                    model, emissions, texts, retriever, args.rag_k, args.rag_margin
                )
            targets = [
                model.tokenizer.encode(t) if model.tokenizer.is_valid(t) else None for t in texts
            ]
            conf = []
            for i, t in enumerate(targets):
                if t is None:
                    conf.append(0.0)
                else:
                    lp = model.sequence_log_prob(emissions[i : i + 1], t.unsqueeze(0).to(device))
                    conf.append(float(lp.exp()))
        for path, text, c in zip(batch_paths, texts, conf):
            print("%s\t%s\t%.4f" % (path, text, c))

        if args.gradcam:
            os.makedirs(args.gradcam, exist_ok=True)
            for i, path in enumerate(batch_paths):
                _, heat = grad_cam(model, images[i : i + 1])
                with Image.open(path) as img:
                    name = os.path.splitext(os.path.basename(path))[0] + "_gradcam.png"
                    overlay(img, heat).save(os.path.join(args.gradcam, name))


if __name__ == "__main__":
    main()
