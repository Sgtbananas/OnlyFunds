"""Bundle scan: a folder that cannot be listed, or a folder in the partial manifest's place, rejects the build."""
import os

import pytest

from core import bundle_manifest as BM
from tests.test_bundle_manifest import build, make


def test_an_unreadable_symbol_folder_rejects_the_build(tmp_path, monkeypatch):
    b = make(tmp_path, syms=("BTCUSDT", "ETHUSDT"))
    real = os.scandir

    def scandir(path="."):
        if os.path.basename(os.fspath(path)) == "ETHUSDT":
            raise PermissionError(13, "Permission denied", os.fspath(path))
        return real(path)
    monkeypatch.setattr(os, "scandir", scandir)
    out = build(b)
    assert out["status"] == "REJECTED" and out["exit_code"] == BM.EXIT_REJECTED
    [problem] = [p for p in out["problems"] if p.get("file") == "ETHUSDT"]
    assert problem["code"] == "UNREADABLE" and "Permission denied" in problem["detail"]
    assert not os.path.exists(os.path.join(b, BM.MANIFEST_NAME))


@pytest.mark.parametrize("dry_run", [False, True])
def test_a_folder_named_like_the_partial_manifest_is_rejected_and_kept(tmp_path, dry_run):
    b = make(tmp_path)
    folder = os.path.join(b, BM.PARTIAL_NAME)
    os.mkdir(folder)
    out = build(b, dry_run=dry_run)
    assert out["status"] == "REJECTED" and out["exit_code"] == 2 and out["removed_stale_partial"] is False
    assert [(p["code"], p["file"]) for p in out["problems"]] == [("UNEXPECTED_FILE", BM.PARTIAL_NAME)]
    assert os.path.isdir(folder)
