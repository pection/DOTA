"""Convert a labels.txt folder into an LMDB dataset.

    python tools/create_lmdb.py --input my_words/ --output my_words_lmdb/

my_words/labels.txt has one "<image path>\\t<label>" per line, with image paths
relative to my_words/. The LMDB uses the deep-text-recognition-benchmark
format, so it can be mixed with MJSynth/SynthText in train.py.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dota.data import LABEL_FILE, write_lmdb  # noqa: E402


def read_samples(folder):
    with open(os.path.join(folder, LABEL_FILE), encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.rstrip("\n")
            if not line:
                continue
            if "\t" not in line:
                raise ValueError("%s line %d: expected <path>\\t<label>" % (LABEL_FILE, line_no))
            path, label = line.split("\t", 1)
            with open(os.path.join(folder, path), "rb") as img:
                yield img.read(), label


def main(argv=None):
    p = argparse.ArgumentParser(description="labels.txt folder -> LMDB")
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--map-size-gb", type=float, default=8.0)
    args = p.parse_args(argv)
    count = write_lmdb(read_samples(args.input), args.output, int(args.map_size_gb * (1 << 30)))
    print("wrote %d samples to %s" % (count, args.output))


if __name__ == "__main__":
    main()
