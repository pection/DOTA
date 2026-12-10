"""Word accuracy and normalized edit distance."""


def edit_distance(a, b):
    """Levenshtein distance between two strings."""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score_predictions(predictions, labels, tokenizer):
    """Word accuracy (%) and 1 - normalized edit distance (%), benchmark style.

    Both strings are compared after tokenizer.filter: for the 36-character
    charset that means lower case, letters and digits only, the usual
    scene-text benchmark protocol.
    """
    if len(predictions) != len(labels):
        raise ValueError("predictions and labels differ in length")
    correct, ned = 0, 0.0
    for pred, label in zip(predictions, labels):
        p, g = tokenizer.filter(pred), tokenizer.filter(label)
        correct += p == g
        ned += 1.0 - edit_distance(p, g) / max(len(p), len(g), 1)
    n = max(len(labels), 1)
    return {"accuracy": 100.0 * correct / n, "ned": 100.0 * ned / n, "count": len(labels)}
