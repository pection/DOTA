"""Data loading, the command-line scripts end to end, and a small training run."""

import importlib.util
import io
import json
import os
import random

import pytest
import torch

import evaluate
import predict
import train
from dota import DOTA, DOTAConfig, Tokenizer
from dota.data import (
    Collate,
    FolderDataset,
    ImageTransform,
    LmdbDataset,
    build_dataset,
    find_datasets,
    write_lmdb,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, "tools", name + ".py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


synth = load_tool("make_synthetic_data")


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("synth")
    synth.main(["--out", str(out), "--num-train", "64", "--num-val", "16", "--lmdb"])
    return out


# --- data --------------------------------------------------------------------


def test_folder_and_lmdb_give_the_same_samples(dataset_dir):
    tok, tf = Tokenizer("36"), ImageTransform()
    folder = FolderDataset(str(dataset_dir / "train"), tok, tf)
    db = LmdbDataset(str(dataset_dir / "train_lmdb"), tok, tf)
    assert len(folder) == len(db) == 64
    for i in (0, 10, 63):
        (a, la), (b, lb) = folder[i], db[i]
        assert la == lb
        torch.testing.assert_close(a, b)
        assert a.shape == (3, 32, 128) and a.min() >= -1 and a.max() <= 1


def test_filtering(tmp_path):
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (40, 16), "white").save(buf, format="PNG")
    png = buf.getvalue()
    write_lmdb([(png, "ok"), (png, "it's"), (png, "x" * 40), (png, "Fine")], str(tmp_path / "db"))
    tok, tf = Tokenizer("36", max_length=25), ImageTransform()
    kept = LmdbDataset(str(tmp_path / "db"), tok, tf)
    assert [kept[i][1] for i in range(len(kept))] == ["ok", "Fine"]
    assert kept.skipped == 2
    assert len(LmdbDataset(str(tmp_path / "db"), tok, tf, filter_labels=False)) == 4


def test_find_datasets_searches_folders(dataset_dir):
    tok, tf = Tokenizer("36"), ImageTransform()
    names = [name for name, _ in find_datasets(str(dataset_dir), tok, tf)]
    assert names == ["train", "train_lmdb", "val", "val_lmdb"]
    assert len(build_dataset([str(dataset_dir)], tok, tf)) == 160
    with pytest.raises(FileNotFoundError):
        find_datasets(str(dataset_dir / "missing"), tok, tf)


def test_collate(dataset_dir):
    tok = Tokenizer("36")
    ds = FolderDataset(str(dataset_dir / "val"), tok, ImageTransform())
    images, labels, targets = Collate(tok)([ds[0], ds[1]])
    assert images.shape == (2, 3, 32, 128)
    assert targets.shape == (2, 26)
    assert tok.decode(targets[0]) == tok.normalize(labels[0])


# --- command-line scripts --------------------------------------------------------


def test_train_evaluate_predict_scripts(dataset_dir, tmp_path, capsys):
    out = tmp_path / "run"
    common = ["--preset", "tiny", "--batch-size", "8", "--workers", "0", "--device", "cpu"]
    train.main(
        [
            "--train-data",
            str(dataset_dir / "train_lmdb"),
            "--val-data",
            str(dataset_dir / "val"),
            "--output",
            str(out),
            "--num-iters",
            "6",
            "--val-every",
            "3",
            "--warmup-iters",
            "2",
            "--log-every",
            "3",
        ]
        + common
    )
    assert (out / "best.pt").exists() and (out / "last.pt").exists()
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert [r["iteration"] for r in log] == [3, 6]

    # Resume continues from iteration 6.
    train.main(
        [
            "--train-data",
            str(dataset_dir / "train"),
            "--val-data",
            str(dataset_dir / "val"),
            "--output",
            str(out),
            "--num-iters",
            "9",
            "--val-every",
            "3",
            "--resume",
            str(out / "last.pt"),
        ]
        + common
    )
    log = [json.loads(line) for line in (out / "log.jsonl").read_text().splitlines()]
    assert log[-1]["iteration"] == 9

    lexicon = tmp_path / "lexicon.txt"
    lexicon.write_text("coffee\nmarket\nexit\n")
    capsys.readouterr()
    evaluate.main(
        [
            "--checkpoint",
            str(out / "best.pt"),
            "--data",
            str(dataset_dir),
            "--workers",
            "0",
            "--device",
            "cpu",
            "--json",
            str(tmp_path / "scores.json"),
            "--save-predictions",
            str(tmp_path / "preds"),
        ]
    )
    printed = capsys.readouterr().out
    assert "val_lmdb" in printed and "mean of datasets" in printed
    scores = json.loads((tmp_path / "scores.json").read_text())
    assert scores["datasets"]["val"]["count"] == 16
    assert (tmp_path / "preds" / "val.csv").exists()

    evaluate.main(
        [
            "--checkpoint",
            str(out / "best.pt"),
            "--data",
            str(dataset_dir / "val"),
            "--workers",
            "0",
            "--device",
            "cpu",
            "--lexicon",
            str(lexicon),
            "--rag-k",
            "0",
        ]
    )
    printed = capsys.readouterr().out
    assert "retrieval-augmented decoding with 3 lexicon words" in printed

    images = dataset_dir / "val" / "images"
    predict.main(
        [
            str(images),
            "--checkpoint",
            str(out / "best.pt"),
            "--device",
            "cpu",
            "--lexicon",
            str(lexicon),
            "--gradcam",
            str(tmp_path / "cam"),
        ]
    )
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 16
    _, text, conf = lines[0].split("\t")
    assert text in {"coffee", "market", "exit"} and 0.0 <= float(conf) <= 1.0
    assert len(os.listdir(tmp_path / "cam")) == 16


# --- learning ----------------------------------------------------------------


@pytest.mark.parametrize("use_crf", [True, False])
def test_model_can_fit_a_small_batch(use_crf):
    """Sanity check: a tiny model memorizes 12 rendered words."""
    rng = random.Random(0)
    words = [
        "coffee",
        "market",
        "exit",
        "sale",
        "door",
        "taxi",
        "hotel",
        "park",
        "india",
        "meat",
        "open",
        "bank",
    ]
    tf = ImageTransform()
    images = torch.stack([tf(synth.render(w, rng)) for w in words])
    model = DOTA(DOTAConfig.from_preset("tiny", use_crf=use_crf, dropout=0.0))
    targets = model.tokenizer.encode_batch(words)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    for _ in range(250):
        model.train()
        loss = model.loss(model(images), targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    texts, _ = model.predict(images)
    assert sum(t == w for t, w in zip(texts, words)) >= 11, texts
