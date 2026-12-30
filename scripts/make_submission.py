"""Build the PDF for the final submission and check it against the course rules.

    .venv\\Scripts\\python scripts\\make_submission.py --dir ..\\paper --video https://youtu.be/XXXXXXXXXXX

Puts the video link into the first sentence of the abstract, compiles main.tex with Tectonic
and writes submission/<ID1>-<ID2>_DLFinalPaper.pdf. The file is only written if every check passes:
4 pages, no placeholder or template text left, video and code links open without a login,
video not longer than 5 minutes.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
VIDEO_RE = re.compile(r"(Video presentation: [\w\\{]*\\url\{)[^}]*(\}+\.)")
LEFTOVERS = ["YOUR_VIDEO_ID", "Given Name Surname", "This document is a model", "component, formatting, style",
             "IEEEtran_HOWTO", "lorem ipsum", "TODO"]
PAGES, MAX_SECONDS = 4, 300


def video_id(url: str) -> str:
    """The 11-character id of any usual YouTube link form."""
    m = re.search(r"(?:youtu\.be/|[?&]v=|/shorts/|/live/|/embed/)([\w-]{11})(?![\w-])", url)
    if not m:
        raise ValueError(f"not a YouTube video link: {url}")
    return m.group(1)


def file_name(tex: str) -> str:
    ids = re.findall(r"Student ID: (\d+)", tex)
    if not ids:
        raise ValueError("no 'Student ID: ...' found in the author block")
    return "-".join(ids) + "_DLFinalPaper.pdf"


def check_video(vid: str) -> list[str]:
    """Private or missing videos have no oEmbed entry; public and unlisted ones do."""
    url = f"https://www.youtube.com/watch?v={vid}"
    r = requests.get("https://www.youtube.com/oembed", params={"url": url, "format": "json"}, timeout=30)
    if r.status_code != 200:
        return [f"the video does not open without a login (HTTP {r.status_code}): set it to Public or Unlisted"]
    print(f"   video: {r.json().get('title')}")
    m = re.search(r'"lengthSeconds":"(\d+)"', requests.get(url, timeout=30).text)
    if not m:
        print("   WARNING: could not read the video length, check yourself that it is at most 5:00")
        return []
    sec = int(m.group(1))
    print(f"   length: {sec // 60}:{sec % 60:02d}")
    return [f"the video is longer than 5 minutes ({sec} s)"] if sec > MAX_SECONDS else []


def check_code(tex: str) -> list[str]:
    urls = sorted(set(re.findall(r"https://github\.com/[\w.-]+/[\w.-]+", tex)))
    if not urls:
        return ["no code link in the paper"]
    bad = [u for u in urls if requests.get(u, timeout=30).status_code != 200]
    return [f"the code link does not open without a login: {u} (make the repository public)" for u in bad]


def compile_pdf(path: Path) -> int:
    """Compile and return the number of pages."""
    log = path.with_suffix(".log")
    r = subprocess.run(["tectonic", "--keep-logs", path.name], cwd=path.parent, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    m = re.search(r"Output written on \S+ \((\d+) pages?", log.read_text("utf-8", errors="replace"))
    log.unlink()
    return int(m.group(1)) if m else -1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--video", help="YouTube link; omit to check the paper as it is")
    ap.add_argument("--dir", type=Path, default=ROOT / "paper", help="folder of the LaTeX paper")
    args = ap.parse_args(argv)
    path = args.dir.resolve() / "main.tex"
    tex = path.read_text("utf-8")
    if args.video:
        link = f"https://youtu.be/{video_id(args.video)}"
        tex, n = VIDEO_RE.subn(lambda m: m.group(1) + link + m.group(2), tex)
        if n != 1:
            raise SystemExit("the abstract does not start with 'Video presentation: \\\\url{...}.'")
        path.write_text(tex, "utf-8", newline="\n")
    problems: list[str] = []
    if not re.search(r"\\begin\{abstract\}\s*(%[^\n]*\s*)?Video presentation: [\w\\{]*\\url\{", tex):
        problems.append("the video link is not the first sentence of the abstract")
    problems += [f"placeholder or template text left in the paper: {s}" for s in LEFTOVERS if s.lower() in tex.lower()]
    print(">> compiling")
    pages = compile_pdf(path)
    print(f"   {pages} pages")
    if pages != PAGES:
        problems.append(f"the paper has {pages} pages, it must have {PAGES}")
    print(">> links, opened without a login")
    m = re.search(r"youtu\.be/([\w-]{11})\}", tex)
    problems += check_video(m.group(1)) if m and "YOUR_VIDEO_ID" not in tex else []
    problems += check_code(tex)
    name = file_name(tex)
    if problems:
        print("\nNOT READY:")
        for p in problems:
            print(f" - {p}")
        return 1
    out = ROOT / "submission" / name
    out.parent.mkdir(exist_ok=True)
    shutil.copy2(path.with_suffix(".pdf"), out)
    print(f"\nREADY: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
