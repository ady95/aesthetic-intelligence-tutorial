import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
_spec = importlib.util.spec_from_file_location("fetch_data", ROOT / "scripts" / "fetch_data.py")
fd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fd)


def make_zip(path, members):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    return path


def test_extract_keeps_existing_files(tmp_path):
    a = make_zip(tmp_path / "a.zip", {"s/x.png": b"1", "s/y.png": b"2", "s/z.png": b"3"})
    (tmp_path / "s").mkdir()
    (tmp_path / "s" / "x.png").write_bytes(b"1")
    (tmp_path / "s" / "y.png").write_bytes(b"mine")
    assert fd.extract(a, "s", tmp_path) == (1, 1, ["s/y.png"])
    assert (tmp_path / "s" / "y.png").read_bytes() == b"mine"


@pytest.mark.parametrize("name", ["../evil.txt", "s/../../evil.txt", "other/evil.txt"])
def test_extract_rejects_paths_outside_bundle(tmp_path, name):
    dest = tmp_path / "data"
    dest.mkdir()
    a = make_zip(tmp_path / "a.zip", {"s/ok.png": b"1", name: b"x"})
    with pytest.raises(ValueError):
        fd.extract(a, "s", dest)
    assert not list(dest.rglob("*.*"))


def test_release_index_matches_code():
    release = json.loads((ROOT / "data" / "release.json").read_text(encoding="utf-8"))
    assert set(fd.DEFAULT) <= set(release["assets"])
    for a in release["assets"].values():
        assert len(a["sha256"]) == 64 and a["bytes"] < 2 * 1024**3
