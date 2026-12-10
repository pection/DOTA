"""Render a small synthetic word-image dataset.

Use it to check that training, evaluation and prediction run end to end before
downloading the real data (about 20 GB). It is not a replacement for MJSynth
and SynthText.

    python tools/make_synthetic_data.py --out data/synth_demo

writes data/synth_demo/{train,val}/labels.txt plus the images, and with
--lmdb also data/synth_demo/{train,val}_lmdb in the benchmark LMDB format.
"""

import argparse
import io
import os
import random
import string
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dota.data import LABEL_FILE, write_lmdb  # noqa: E402

WORDS = """
the and coffee street market india state express brothers parisian taqueria
meat mosser open exit sale door know hotel bank cafe pizza bar shop park
road city north south east west station police taxi stop bus london paris
tokyo bangkok garden house kitchen water fire light music book school
office center royal grand golden river ocean mountain thai food fresh
coca cola pepsi apple samsung sony nike adidas toyota honda ford ikea
one two three four five six seven eight nine ten hello welcome love
""".split()


def random_word(rng):
    if rng.random() < 0.6:
        word = rng.choice(WORDS)
    else:
        word = "".join(
            rng.choice(string.ascii_lowercase + string.digits) for _ in range(rng.randint(2, 10))
        )
    style = rng.random()
    if style < 0.3:
        return word.upper()
    if style < 0.5:
        return word.capitalize()
    return word


def load_font(size):
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:  # pragma: no cover - older Pillow
        return ImageFont.load_default()


def render(word, rng):
    font = load_font(rng.randint(22, 34))
    left, top, right, bottom = font.getbbox(word)
    w, h = right - left, bottom - top
    pad_x, pad_y = rng.randint(4, 14), rng.randint(4, 10)
    bg = tuple(rng.randint(0, 255) for _ in range(3))
    # Text colour far enough from the background to be readable.
    while True:
        fg = tuple(rng.randint(0, 255) for _ in range(3))
        if sum(abs(a - b) for a, b in zip(fg, bg)) > 250:
            break
    img = Image.new("RGB", (w + 2 * pad_x, h + 2 * pad_y), bg)
    ImageDraw.Draw(img).text((pad_x - left, pad_y - top), word, font=font, fill=fg)
    if rng.random() < 0.5:
        img = img.rotate(rng.uniform(-4, 4), resample=Image.BILINEAR, expand=False, fillcolor=bg)
    return img


def make_split(out_dir, count, rng):
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    lines, samples = [], []
    for i in range(count):
        word = random_word(rng)
        img = render(word, rng)
        rel = os.path.join("images", "%06d.png" % i)
        img.save(os.path.join(out_dir, rel))
        lines.append("%s\t%s" % (rel, word))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        samples.append((buf.getvalue(), word))
    with open(os.path.join(out_dir, LABEL_FILE), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return samples


def main(argv=None):
    p = argparse.ArgumentParser(description="Render a synthetic word-image dataset.")
    p.add_argument("--out", required=True)
    p.add_argument("--num-train", type=int, default=5000)
    p.add_argument("--num-val", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lmdb", action="store_true", help="also write LMDB copies")
    args = p.parse_args(argv)

    rng = random.Random(args.seed)
    for split, count in (("train", args.num_train), ("val", args.num_val)):
        samples = make_split(os.path.join(args.out, split), count, rng)
        if args.lmdb:
            write_lmdb(samples, os.path.join(args.out, split + "_lmdb"))
        print("%s: %d images in %s" % (split, count, os.path.join(args.out, split)))


if __name__ == "__main__":
    main()
