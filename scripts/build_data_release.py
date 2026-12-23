"""예제 데이터 배포 묶음 만들기 (관리자용).

    uv run python scripts/build_data_release.py --out <저장소 밖 폴더>

data/의 합성 인물 이미지와 렌더 배치를 묶음별 zip으로 만들고, 파일 이름·크기·SHA-256을
data/release.json에 적는다. 업로드는 하지 않는다. 같은 입력이면 항상 같은 zip이 나온다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

from aesthetic_intel.config import DATA_DIR, REPO_ROOT

TAG = "data-synthetic-v1"
REPO = "ady95/aesthetic-intelligence-tutorial"
BUNDLES = {
    "faces": ("synthetic_v1", "합성 인물 30명 + 부적합 사진 3장"),
    "brow-sweep": ("renders/03_4_20261203_122903", "눈썹 파라미터 렌더 (03-4, 04장, 07장)"),
    "brow-candidates": ("renders/05_2_20261205_224555", "눈썹 후보 렌더 (05-2~05-4, 06-4, 08·09장)"),
    "lip": ("renders/09_lip_20261207_014024", "입술 렌더 (09장)"),
    "hair": ("renders/09_hair_20261207_014756", "헤어 렌더 (09장)"),
}
SUFFIXES = {".png", ".json"}
GITHUB_LIMIT = 2 * 1024**3  # 릴리스 파일 하나는 2 GiB 미만
# 기록 파일에 내부 정보(경로·주소·키)가 섞였는지 본다
INTERNAL = re.compile(
    r"[A-Za-z]:[\\/]{1,2}\w|/(?:home|Users)/|localhost|\b\d{1,3}(?:\.\d{1,3}){3}\b|https?://|\bsk-\w{6}"
)


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bundle_files(root: Path) -> list[Path]:
    files = sorted(p for p in root.rglob("*") if p.is_file())
    odd = [p.name for p in files if p.suffix not in SUFFIXES]
    if odd or not (root / "manifest.json").exists():
        raise SystemExit(f"{root.name}: 예상하지 못한 파일 {odd[:5]} 또는 manifest.json 없음")
    for p in files:
        if p.suffix == ".json" and (m := INTERNAL.search(p.read_text(encoding="utf-8"))):
            raise SystemExit(f"{p.name}: 내부 정보로 보이는 문자열이 있습니다 (위치 {m.start()})")
    return files


def write_zip(target: Path, folder: str, files: list[Path]) -> None:
    # PNG는 이미 압축돼 있어 그대로 담고, 시각을 고정해 결과를 재현할 수 있게 한다
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as z:
        members = [(f"{folder}/NOTICE.md", DATA_DIR / "NOTICE.md")]
        members += [(p.relative_to(DATA_DIR).as_posix(), p) for p in files]
        for name, path in members:
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o644 << 16
            data = path.read_bytes()
            if path.suffix == ".md":
                data = data.replace(b"\r\n", b"\n")
            z.writestr(info, data)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True, help="zip을 둘 폴더 (저장소 밖)")
    out = ap.parse_args().out.resolve()
    if out.is_relative_to(REPO_ROOT):
        raise SystemExit("--out은 저장소 밖 폴더로 지정하세요.")
    out.mkdir(parents=True, exist_ok=True)

    assets = {}
    for name, (folder, desc) in BUNDLES.items():
        files = bundle_files(DATA_DIR / folder)
        target = out / f"synthetic-v1_{name}.zip"
        write_zip(target, folder, files)
        size = target.stat().st_size
        if size >= GITHUB_LIMIT:
            raise SystemExit(f"{target.name}: GitHub 릴리스 한도(2 GiB)를 넘습니다.")
        assets[name] = {"file": target.name, "folder": folder, "description": desc,
                        "files": len(files) + 1, "bytes": size, "sha256": sha256(target)}
        print(f"{target.name}: {len(files) + 1}개, {size / 1024**2:,.0f} MiB")
    release = {"repo": REPO, "tag": TAG, "assets": assets}
    (DATA_DIR / "release.json").write_text(
        json.dumps(release, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
