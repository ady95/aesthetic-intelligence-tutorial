"""예제 데이터(합성 인물 이미지와 렌더) 내려받기.

    uv run python scripts/fetch_data.py                      # 합성 인물 + 눈썹 파라미터 렌더
    uv run python scripts/fetch_data.py --only brow-candidates lip
    uv run python scripts/fetch_data.py --all                # 전체
    uv run python scripts/fetch_data.py --list               # 묶음과 용량만 보기
    uv run python scripts/fetch_data.py --from-dir <폴더>    # 직접 내려받은 zip 사용

data/release.json에 적힌 SHA-256과 대조한 뒤 data/ 아래에 푼다. 이미 있는 파일은 덮어쓰지 않는다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from aesthetic_intel.config import DATA_DIR

DEFAULT = ["faces", "brow-sweep"]
CHUNK = 1024 * 1024


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url: str, target: Path, total: int) -> None:
    done, shown = 0, 0
    with urllib.request.urlopen(url, timeout=60) as r, target.open("wb") as f:
        while block := r.read(CHUNK):
            f.write(block)
            done += len(block)
            if done * 10 // total > shown:
                shown = done * 10 // total
                print(f"  {shown * 10}%", flush=True)


def extract(archive: Path, folder: str, dest: Path = DATA_DIR) -> tuple[int, int, list[str]]:
    """(새로 푼 수, 이미 같은 파일 수, 내용이 달라 건너뛴 파일). 묶음 폴더 밖에는 쓰지 않는다."""
    new, same, differ = 0, 0, []
    root = (dest / folder).resolve()
    with zipfile.ZipFile(archive) as z:
        names = [i for i in z.infolist() if not i.is_dir()]
        for info in names:
            if not (dest / info.filename).resolve().is_relative_to(root):
                raise ValueError(f"묶음 폴더 밖을 가리키는 경로입니다: {info.filename}")
        for info in names:
            target = dest / info.filename
            data = z.read(info)
            if target.exists():
                if target.read_bytes() == data:
                    same += 1
                else:
                    differ.append(info.filename)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            part.write_bytes(data)
            part.replace(target)
            new += 1
    return new, same, differ


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    release = json.loads((DATA_DIR / "release.json").read_text(encoding="utf-8"))
    assets = release["assets"]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = ap.add_mutually_exclusive_group()
    which.add_argument("--only", nargs="+", choices=list(assets), metavar="묶음",
                       help=f"받을 묶음: {', '.join(assets)}")
    which.add_argument("--all", action="store_true", help="모든 묶음")
    ap.add_argument("--list", action="store_true", help="목록만 출력")
    ap.add_argument("--from-dir", type=Path, help="이미 내려받은 zip이 있는 폴더")
    args = ap.parse_args()

    if args.list:
        for name, a in assets.items():
            print(f"{name:16} {a['bytes'] / 1024**2:6,.0f} MiB  {a['description']}")
        return
    failed = False
    for name in args.only or (list(assets) if args.all else DEFAULT):
        a = assets[name]
        print(f"[{name}] {a['file']} ({a['bytes'] / 1024**2:,.0f} MiB)", flush=True)
        with tempfile.TemporaryDirectory(dir=DATA_DIR) as tmp:  # 끝나면 zip은 지운다
            if args.from_dir:
                archive = args.from_dir / a["file"]
                if not archive.exists():
                    raise SystemExit(f"{archive}가 없습니다.")
            else:
                archive = Path(tmp) / a["file"]
                url = f"https://github.com/{release['repo']}/releases/download/{release['tag']}/{a['file']}"
                try:
                    download(url, archive, a["bytes"])
                except (urllib.error.URLError, TimeoutError) as e:
                    raise SystemExit(f"내려받지 못했습니다: {e}\n{url}") from e
            if sha256(archive) != a["sha256"]:
                raise SystemExit(f"{a['file']}의 SHA-256이 다릅니다. 다시 내려받으세요.")
            new, same, differ = extract(archive, a["folder"])
        print(f"  새로 저장 {new}개, 이미 있음 {same}개")
        if differ:
            failed = True
            print(f"  내용이 달라 건너뛴 파일 {len(differ)}개: {', '.join(differ[:5])}")
    if failed:
        raise SystemExit("기존 파일이 배포본과 다릅니다. 다른 곳으로 옮긴 뒤 다시 실행하세요.")


if __name__ == "__main__":
    main()
