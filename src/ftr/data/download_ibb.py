"""Download the monthly IBB Hourly Traffic Density CSVs through the CKAN API.

    .venv\\Scripts\\python -m ftr.data.download_ibb --config configs/default.yaml
    .venv\\Scripts\\python -m ftr.data.download_ibb --months 2025-01 --dry-run

Files are saved as ``data/raw/traffic_density_YYYYMM.csv`` whatever the name on the portal
(Feb 2024 has had a double underscore). Existing files whose size matches the size reported
by CKAN are skipped, so the command can be re-run after an interruption. If the portal
refuses scripted downloads, the command stops and prints the URLs to fetch in a browser.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import requests
from tqdm import tqdm

from ftr.config import load_config

USER_AGENT = "ftr-course-project/0.1 (academic use)"
TR_MONTHS = {
    "ocak": 1, "şubat": 2, "mart": 3, "nisan": 4, "mayıs": 5, "haziran": 6,
    "temmuz": 7, "ağustos": 8, "eylül": 9, "ekim": 10, "kasım": 11, "aralık": 12,
}


class PortalBlocked(RuntimeError):
    """The portal answered with a status that means scripted access is not allowed."""


@dataclass
class Resource:
    month: str  # "YYYY-MM"
    name: str
    url: str
    size: int | None

    @property
    def filename(self) -> str:
        return f"traffic_density_{self.month.replace('-', '')}.csv"


def _month_of(name: str, url: str) -> str | None:
    m = re.search(r"(20\d{2})(\d{2})\.csv$", url)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    words = name.lower().split()
    for i, w in enumerate(words[:-1]):
        if w in TR_MONTHS and words[i + 1].isdigit():
            return f"{int(words[i + 1]):04d}-{TR_MONTHS[w]:02d}"
    return None


def list_resources(api: str, package_id: str, session: requests.Session) -> list[Resource]:
    r = session.get(api, params={"id": package_id}, timeout=60)
    if r.status_code in (401, 403, 429):
        raise PortalBlocked(f"CKAN API answered HTTP {r.status_code}")
    r.raise_for_status()
    payload = r.json()
    if not payload.get("success"):
        raise RuntimeError(f"CKAN API error: {payload.get('error')}")
    out: list[Resource] = []
    for res in payload["result"]["resources"]:
        if str(res.get("format", "")).upper() != "CSV":
            continue
        month = _month_of(res.get("name", ""), res.get("url", ""))
        if month is None:
            continue
        size = res.get("size")
        out.append(Resource(month, res.get("name", ""), res["url"], int(size) if size else None))
    return sorted(out, key=lambda x: x.month)


def month_range(first: str, last: str) -> list[str]:
    y, m = map(int, first.split("-"))
    y2, m2 = map(int, last.split("-"))
    months = []
    while (y, m) <= (y2, m2):
        months.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return months


def download(res: Resource, dest: Path, session: requests.Session, retries: int = 4) -> float:
    """Stream one CSV to ``dest`` (via a .part file). Returns seconds spent.

    Integrity is checked against the HTTP Content-Length. The CKAN ``size`` field can be
    stale when a file was replaced on the portal (seen for 2022-09), so a difference
    there only prints a warning.
    """
    part = dest.with_suffix(dest.suffix + ".part")
    t0 = time.perf_counter()
    for attempt in range(1, retries + 1):
        try:
            with session.get(res.url, stream=True, timeout=(30, 120)) as r:
                if r.status_code in (401, 403, 429):
                    raise PortalBlocked(f"HTTP {r.status_code} for {res.url}")
                r.raise_for_status()
                expected = int(r.headers.get("Content-Length") or 0) or None
                with open(part, "wb") as f, tqdm(
                    total=expected or res.size, unit="B", unit_scale=True, desc=res.month, leave=False
                ) as bar:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
                        bar.update(len(chunk))
            got = part.stat().st_size
            if expected and got != expected:
                raise IOError(f"incomplete download: got {got}, Content-Length {expected}")
            if res.size and got != res.size:
                print(f"  {res.month}: CKAN metadata says {res.size} bytes, server sent {got} "
                      f"(Content-Length {expected}); keeping the server file", file=sys.stderr)
            part.replace(dest)
            return time.perf_counter() - t0
        except PortalBlocked:
            raise
        except (requests.RequestException, IOError) as exc:
            if attempt == retries:
                raise
            wait = 5 * 2 ** (attempt - 1)
            print(f"  {res.month}: {exc}; retry {attempt}/{retries - 1} in {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise AssertionError("unreachable")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--months", nargs="*", help="YYYY-MM list; default is the config range")
    ap.add_argument("--dry-run", action="store_true", help="list what would be downloaded")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    ibb = cfg["ibb"]
    raw: Path = cfg["paths"]["raw"]
    raw.mkdir(parents=True, exist_ok=True)
    wanted = args.months or month_range(ibb["first_month"], ibb["last_month"])

    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    try:
        resources = {r.month: r for r in list_resources(ibb["api"], ibb["package_id"], session)}
    except PortalBlocked as exc:
        print(f"Portal blocked the API call ({exc}). Open the dataset page in a browser:\n"
              f"  https://data.ibb.gov.tr/dataset/{ibb['package_id']}", file=sys.stderr)
        return 2

    missing_on_portal = [m for m in wanted if m not in resources]
    if missing_on_portal:
        print(f"Not on the portal: {', '.join(missing_on_portal)}", file=sys.stderr)
    todo = [resources[m] for m in wanted if m in resources]

    manifest_path = raw / "manifest.json"
    manifest = json.loads(manifest_path.read_text("utf-8")) if manifest_path.exists() else {}
    pending = []
    for res in todo:
        dest = raw / res.filename
        if dest.exists():
            size = dest.stat().st_size
            known = manifest.get(res.month, {}).get("bytes")
            if res.size is None or size == res.size or size == known:
                manifest[res.month] = asdict(res) | {"file": res.filename, "bytes": size}
                continue
        pending.append(res)

    total_mb = sum((r.size or 0) for r in pending) / 1e6
    print(f"{len(todo) - len(pending)} already present, {len(pending)} to download ({total_mb:,.0f} MB)")
    if args.dry_run:
        for r in pending:
            print(f"  {r.month}  {(r.size or 0) / 1e6:7.1f} MB  {r.url}")
        return 0

    done_bytes, done_secs = 0, 0.0
    for i, res in enumerate(pending, 1):
        try:
            secs = download(res, raw / res.filename, session)
        except PortalBlocked as exc:
            left = pending[i - 1:]
            print(f"\nPortal blocked the download ({exc}). Download these in a browser into "
                  f"{raw} and keep the names shown:", file=sys.stderr)
            for r in left:
                print(f"  {r.filename}  <-  {r.url}", file=sys.stderr)
            manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), "utf-8")
            return 3
        done_bytes += res.size or (raw / res.filename).stat().st_size
        done_secs += secs
        rate = done_bytes / max(done_secs, 1e-6) / 1e6
        eta_min = (total_mb - done_bytes / 1e6) / max(rate, 1e-6) / 60
        print(f"[{i}/{len(pending)}] {res.filename}  {secs:5.1f}s  avg {rate:5.1f} MB/s  ETA {eta_min:4.1f} min")
        manifest[res.month] = asdict(res) | {"file": res.filename,
                                             "bytes": (raw / res.filename).stat().st_size}
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), "utf-8")

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), "utf-8")
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
