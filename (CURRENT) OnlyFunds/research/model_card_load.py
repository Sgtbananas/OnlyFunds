"""Load a saved Round-1 model only if it is exactly the file its committed model card describes.

The models live in the git-ignored ``state/ml/models``; the cards are committed in ``docs/research/ml_models``. Unpickling
can run code, so the file is read once, those bytes are compared with the card, and the same bytes are unpickled. Every
problem raises ``ModelCardError``; there is no fallback.

Limits: the card's ``code_sha256`` and ``data_sha256`` are not compared here (``ml_lab.predict_with_card`` does that).
``card_sha256`` detects a damaged card, not a deliberate rewrite: the protection against that is git history.
"""
import hashlib
import io
import json
import os

import joblib

MAX_CARD_BYTES = 1 << 20
MAX_MODEL_BYTES = 256 << 20


class ModelCardError(RuntimeError):
    """The model or its card is missing, damaged or different, and nothing was unpickled."""


def _read(path, limit, what):
    try:
        with open(path, "rb") as f:
            blob = f.read(limit + 1)
    except OSError as e:
        raise ModelCardError(f"model_card_load: cannot read {what} {path}: {e.__class__.__name__}: {e}") from e
    if len(blob) > limit:
        raise ModelCardError(f"model_card_load: {what} {path} is larger than {limit} bytes")
    return blob


def carded_model_bytes(app, name, year, kind, target, features):
    """The model file's bytes, after every check. Nothing is unpickled here."""
    card_path = os.path.join(app, "docs", "research", "ml_models", f"{name}_{year}.json")
    blob = _read(card_path, MAX_CARD_BYTES, "model card")
    try:
        card = json.loads(blob.decode("utf-8"))
    except (ValueError, RecursionError) as e:
        raise ModelCardError(f"model_card_load: model card {card_path} is not valid JSON: {e}") from e
    if not isinstance(card, dict):
        raise ModelCardError(f"model_card_load: model card {card_path} is a {type(card).__name__}, not an object")
    body = {k: v for k, v in card.items() if k != "card_sha256"}
    if card.get("card_sha256") != hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest():
        raise ModelCardError(f"model_card_load: model card {card_path} does not match its own card_sha256")
    want = {"model": name, "fold_test_year": year, "kind": kind, "target": target, "features": list(features),
            "model_file": f"state/ml/models/{name}_{year}.pkl"}
    for key, value in want.items():
        if type(card.get(key)) is not type(value) or card[key] != value:
            raise ModelCardError(f"model_card_load: model card {card_path}: {key} is {card.get(key)!r}, "
                                 f"expected {value!r}")
    path = os.path.join(app, *want["model_file"].split("/"))
    data = _read(path, MAX_MODEL_BYTES, "model file")
    got = hashlib.sha256(data).hexdigest()
    if got != card.get("model_sha256"):
        raise ModelCardError(f"model_card_load: model file {path} has sha256 {got}, the card {card_path} says "
                             f"{card.get('model_sha256')!r}; not loaded")
    return data


def load_carded_model(app, name, year, kind, target, features):
    data = carded_model_bytes(app, name, year, kind, target, features)
    return joblib.load(io.BytesIO(data))
