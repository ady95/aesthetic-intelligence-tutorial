import base64

import pytest

from aesthetic_intel.config import SYNTHETIC_DIR
from aesthetic_intel.synthetic import load_faces
from aesthetic_intel.vlm import image_to_data_url

needs_data = pytest.mark.skipif(
    not (SYNTHETIC_DIR / "manifest.json").exists(), reason="합성 인물 데이터 미준비"
)


def test_image_to_data_url(tmp_path):
    img = tmp_path / "x.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n")
    url = image_to_data_url(img)
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == b"\x89PNG\r\n\x1a\n"


@needs_data
def test_load_faces_excludes_negative():
    faces = load_faces()
    assert len(faces) == 30
    assert not any(f.face_id.startswith("NEG") for f in faces)
    assert {f.gender for f in faces} == {"F", "M"}
    assert all(f.path.exists() for f in faces)


@needs_data
def test_intended_attrs_have_no_generation_meta():
    face = load_faces()[0]
    assert "prompt" not in face.intended
    assert "label_source" not in face.intended


@needs_data
def test_include_negative():
    assert len(load_faces(include_negative=True)) == 33
