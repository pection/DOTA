"""Evaluate a DOTA checkpoint on one or more datasets.

    python evaluate.py --checkpoint runs/dota_crf/best.pt \\
        --data data/data_lmdb_release/evaluation

Every LMDB (or labels.txt folder) found under --data is scored separately,
then the total (weighted by size) and the mean over datasets are printed.
"""

import argparse
import csv
import json
import math
import os

from torch.utils.data import DataLoader

from dota import load_checkpoint
from dota.data import Collate, ImageTransform, find_datasets
from dota.engine import pick_device, run_evaluation
from dota.retrieval import LexiconRetriever


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Evaluate DOTA (word accuracy and 1 - NED).")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--no-filter",
        action="store_true",
        help="keep samples whose labels are outside the charset or too long",
    )
    p.add_argument(
        "--lexicon", default=None, help="word list (one per line) for retrieval-augmented decoding"
    )
    p.add_argument(
        "--rag-k",
        type=int,
        default=10,
        help="words retrieved per image; 0 scores the whole lexicon",
    )
    p.add_argument(
        "--rag-margin",
        type=float,
        default=math.inf,
        help="max log-prob drop allowed to switch to a lexicon word",
    )
    p.add_argument("--save-predictions", default=None, help="folder for per-dataset CSV files")
    p.add_argument("--json", default=None, help="also write the scores to this JSON file")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    device = pick_device(args.device)
    model, _ = load_checkpoint(args.checkpoint)
    model.to(device)
    cfg, tok = model.config, model.tokenizer
    transform = ImageTransform(cfg.img_height, cfg.img_width, cfg.in_channels)
    retriever = LexiconRetriever.from_file(args.lexicon, tok) if args.lexicon else None
    if retriever is not None:
        print("retrieval-augmented decoding with %d lexicon words" % len(retriever))

    results = []
    for path in args.data:
        for name, dataset in find_datasets(path, tok, transform, not args.no_filter):
            loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=args.workers,
                collate_fn=Collate(tok),
            )
            r = run_evaluation(model, loader, device, retriever, args.rag_k, args.rag_margin)
            r["name"], r["skipped"] = name, dataset.skipped
            results.append(r)
            if args.save_predictions:
                os.makedirs(args.save_predictions, exist_ok=True)
                out = os.path.join(args.save_predictions, name.replace(os.sep, "_") + ".csv")
                with open(out, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["label", "prediction", "correct"])
                    for pred, label in zip(r["predictions"], r["labels"]):
                        writer.writerow([label, pred, tok.filter(pred) == tok.filter(label)])

    width = max(len(r["name"]) for r in results + [{"name": "mean of datasets"}])
    print("%-*s %8s %8s %9s %8s" % (width, "dataset", "samples", "skipped", "accuracy", "1-NED"))
    for r in results:
        print(
            "%-*s %8d %8d %8.2f%% %7.2f%%"
            % (width, r["name"], r["count"], r["skipped"], r["accuracy"], r["ned"])
        )
    total = sum(r["count"] for r in results)
    weighted = sum(r["accuracy"] * r["count"] for r in results) / max(total, 1)
    mean = sum(r["accuracy"] for r in results) / len(results)
    print("%-*s %8d %8s %8.2f%%" % (width, "total (weighted)", total, "", weighted))
    print("%-*s %8s %8s %8.2f%%" % (width, "mean of datasets", "", "", mean))

    if args.json:
        summary = {
            "datasets": {
                r["name"]: {k: r[k] for k in ("accuracy", "ned", "count", "skipped")}
                for r in results
            },
            "total_weighted_accuracy": weighted,
            "mean_accuracy": mean,
        }
        with open(args.json, "w") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
