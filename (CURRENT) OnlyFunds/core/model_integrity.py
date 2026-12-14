"""Check a saved ML model before it is unpickled (unpickling can run code).

``core.ml_filter`` is fingerprinted by frozen evidence, so this check sits in front of it. The app records a SHA-256
file next to each model it trains. A model must match that record, and a restricted unpickler must then be able to read
the whole file using only the exact model classes listed here. The fingerprint detects accidental change. The class list
is what stops a replaced model file from running code, even when its fingerprint file was replaced too.
"""
from __future__ import annotations

import hashlib
import io
import logging
import os
import pickle
from typing import Any, NamedTuple, Optional

logger = logging.getLogger(__name__)

_NUMPY = {(module, name) for module in ("numpy.core.multiarray", "numpy._core.multiarray")
          for name in ("scalar", "_reconstruct")}
_NUMPY |= {("_codecs", "encode")}                         # how pickle stores byte strings in object arrays
ML_FILTER_CLASSES = frozenset(_NUMPY | {
    ("_loss", "CyHalfBinomialLoss"), ("sklearn._loss._loss", "CyHalfBinomialLoss"),
    ("joblib.numpy_pickle", "NumpyArrayWrapper"), ("numpy", "dtype"), ("numpy", "ndarray"),
    ("numpy.random._pcg64", "PCG64"), ("numpy.random._pickle", "__bit_generator_ctor"),
    ("numpy.random._pickle", "__generator_ctor"), ("numpy.random.bit_generator", "SeedSequence"),
    ("numpy.random.bit_generator", "__pyx_unpickle_SeedSequence"), ("sklearn._loss.link", "Interval"),
    ("sklearn._loss.link", "LogitLink"), ("sklearn._loss.loss", "HalfBinomialLoss"),
    ("sklearn.ensemble._hist_gradient_boosting.binning", "_BinMapper"),
    ("sklearn.ensemble._hist_gradient_boosting.gradient_boosting", "HistGradientBoostingClassifier"),
    ("sklearn.ensemble._hist_gradient_boosting.predictor", "TreePredictor"),
})
ATR_TUNER_CLASSES = frozenset(_NUMPY | {
    ("joblib.numpy_pickle", "NumpyArrayWrapper"), ("numpy", "dtype"), ("numpy", "ndarray"),
    ("numpy.random._mt19937", "MT19937"), ("numpy.random._pickle", "__bit_generator_ctor"),
    ("numpy.random._pickle", "__randomstate_ctor"), ("numpy.random.mtrand", "RandomState"),
    ("sklearn.ensemble._forest", "RandomForestRegressor"), ("sklearn.tree._classes", "DecisionTreeRegressor"),
    ("sklearn.tree._tree", "Tree"),
})


class ModelRefused(Exception):
    """A saved model failed its integrity check and was not loaded."""


def _restricted(allowed):
    from joblib import numpy_pickle as NP

    class Objects(pickle._Unpickler):
        def find_class(self, module, name):
            if (module, name) not in allowed:
                raise pickle.UnpicklingError(f"{module}.{name} is not a permitted model class")
            return super().find_class(module, name)

    class Scanner(NP.NumpyUnpickler):
        dispatch = NP.NumpyUnpickler.dispatch.copy()

        def find_class(self, module, name):
            if (module, name) not in allowed:
                raise pickle.UnpicklingError(f"{module}.{name} is not a permitted model class")
            return super().find_class(module, name)

        def load_build(self):
            NP.Unpickler.load_build(self)
            top = self.stack[-1]
            if isinstance(top, NP.NDArrayWrapper):
                raise pickle.UnpicklingError("the old companion-file model format is not permitted")
            if isinstance(top, NP.NumpyArrayWrapper):
                self.stack.pop()            # joblib would read object arrays with an unrestricted pickle.load
                self.stack.append(Objects(self.file_handle).load() if top.dtype.hasobject else top.read(self))

        dispatch[pickle.BUILD[0]] = load_build

    return Scanner


def classes_permitted(path: str, allowed=ML_FILTER_CLASSES) -> bool:
    """Read the whole file with only ``allowed`` classes. Nothing outside that list is imported or called."""
    from joblib.numpy_pickle_utils import _read_fileobject
    try:
        with open(path, "rb") as raw, _read_fileobject(raw, path, None) as stream:
            _restricted(allowed)(path, stream, mmap_mode=None).load()
        return True
    except Exception as exc:                # a hostile or damaged file can raise anything: it is simply refused
        logger.error("refusing to load ML model %s: %s", path, exc)
        return False


def _digest(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def digest_path(path: str) -> str:
    return path + ".sha256"


def record(path: str) -> str:
    """Save the fingerprint of a model this app has just trained."""
    value = _digest(path)
    tmp = digest_path(path) + ".tmp"
    with open(tmp, "w", encoding="ascii", newline="\n") as f:
        f.write(value + "\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, digest_path(path))
    return value


class Snapshot(NamedTuple):
    """The outcome of ``load_snapshot``. ``status`` is "missing" (no model file: nothing was read or loaded) or "loaded".
    For "loaded", ``model`` is the object deserialized from exactly the ``size`` bytes whose SHA-256 is ``sha256``."""
    path: str
    status: str
    sha256: Optional[str]
    size: Optional[int]
    model: Any


def _read_once(path: str) -> Optional[bytes]:
    """The file's bytes from a single open, or None only when the file does not exist at that moment."""
    try:
        with open(path, "rb") as f:
            return f.read()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ModelRefused(f"load_snapshot: {path}: the model file could not be read ({type(exc).__name__}: {exc})") from exc


def _recorded_digest(path: str) -> str:
    where = digest_path(path)
    try:
        with open(where, encoding="ascii") as f:
            expected = f.read().strip()
    except (OSError, ValueError) as exc:
        raise ModelRefused(f"load_snapshot: {path}: it has no readable fingerprint file {where} "
                           f"({type(exc).__name__}: {exc})") from exc
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ModelRefused(f"load_snapshot: {path}: the fingerprint file {where} is malformed "
                           f"(expected 64 lowercase hex characters, found {len(expected)} characters)")
    return expected


def _restricted_load(data: bytes, path: str, allowed):
    """Deserialize ``data`` (never the path) with the restricted reader. Object arrays use the restricted unpickler."""
    from joblib.numpy_pickle_utils import _read_fileobject
    with _read_fileobject(io.BytesIO(data), path, None) as stream:
        return _restricted(allowed)(path, stream, mmap_mode=None).load()


def load_snapshot(path: str, allowed=ML_FILTER_CLASSES) -> Snapshot:
    """Read the model file once, check those bytes against the recorded fingerprint, and deserialize only those bytes
    with the restricted reader. The returned object is the one checked; the path is never reopened for loading.

    A missing file returns ``Snapshot(status="missing")``: it authorizes nothing. Every refusal raises ``ModelRefused``
    naming this function, the path and the exact condition (unreadable file, missing or malformed fingerprint,
    fingerprint mismatch, or content the restricted reader refuses)."""
    data = _read_once(path)
    if data is None:
        return Snapshot(path, "missing", None, None, None)
    expected = _recorded_digest(path)
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ModelRefused(f"load_snapshot: {path}: fingerprint mismatch (file bytes {actual}, recorded {expected})")
    try:
        model = _restricted_load(data, path, allowed)
    except Exception as exc:                # a hostile or damaged file can raise anything: it is refused, by name
        raise ModelRefused(f"load_snapshot: {path}: the restricted reader refused the fingerprinted bytes "
                           f"({type(exc).__name__}: {exc})") from exc
    return Snapshot(path, "loaded", actual, len(data), model)


def verified(path: str, allowed=ML_FILTER_CLASSES) -> bool:
    """True if there is no model to load, or it matches its fingerprint and contains only permitted classes.

    Advisory only: it reads the path again for each check, so it cannot protect a separate later load. Load models with
    ``load_snapshot`` (``core.ml_filter.load_bundle`` does). Kept unchanged for its remaining script callers."""
    if not os.path.exists(path):
        return True
    try:
        with open(digest_path(path), encoding="ascii") as f:
            expected = f.read().strip()
        if len(expected) == 64 and expected == _digest(path):
            return classes_permitted(path, allowed)
    except (OSError, ValueError):
        pass
    logger.error("refusing to load ML model %s: it has no matching fingerprint", path)
    return False
