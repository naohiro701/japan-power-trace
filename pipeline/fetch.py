"""Download raw inputs and record provenance in raw/manifest.json.

Polite & incremental:
  * historical files are fetched once;
  * "live" files (current/previous months, current fiscal year) are re-requested with
    If-None-Match / If-Modified-Since; a 304 costs the publisher almost nothing;
  * the manifest entry changes only when the bytes change (no churn in git).
"""
import argparse, datetime as dt, hashlib, io, json, pathlib, sys, time, zipfile
import requests

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sources as S

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
MAN = RAW / "manifest.json"
JST = dt.timezone(dt.timedelta(hours=9))
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "japan-power-trace/1.0 (+https://github.com/naohiro701/japan-power-trace)"
LOG = []


def months(a, b):
    y, m = map(int, a.split("-")); y2, m2 = map(int, b.split("-"))
    while (y, m) <= (y2, m2):
        yield f"{y}{m:02d}"
        m += 1
        if m == 13: y, m = y + 1, 1


def fy_of(ym):
    y, m = int(ym[:4]), int(ym[4:6])
    return y if m >= 4 else y - 1


def sha(b): return hashlib.sha256(b).hexdigest()


def load_man(): return json.loads(MAN.read_text()) if MAN.exists() else {}


def save_man(man): MAN.write_text(json.dumps(dict(sorted(man.items())), ensure_ascii=False, indent=1) + "\n")


def record(man, rel, url, data, resp=None, note=None):
    h = sha(data)
    old = man.get(rel, {})
    if old.get("sha256") == h:
        return False
    man[rel] = {"url": url, "bytes": len(data), "sha256": h,
                "retrieved_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    if resp is not None:
        for k in ("ETag", "Last-Modified"):
            if resp.headers.get(k): man[rel][k.lower()] = resp.headers[k]
    if note: man[rel]["note"] = note
    return True


def get(url, man=None, rel=None, method="GET", **kw):
    headers = dict(kw.pop("headers", {}))
    if man is not None and rel in man and (RAW / rel).exists():
        if man[rel].get("etag"): headers["If-None-Match"] = man[rel]["etag"]
        if man[rel].get("last-modified"): headers["If-Modified-Since"] = man[rel]["last-modified"]
    for i in range(3):
        try:
            r = SESSION.request(method, url, headers=headers, timeout=90, **kw)
            if r.status_code in (200, 304, 403, 404):
                return r
        except requests.RequestException:
            pass
        time.sleep(3 * (i + 1))
    return None


def save(man, rel, url, r, note=None):
    p = RAW / rel; p.parent.mkdir(parents=True, exist_ok=True)
    if r is None: LOG.append(f"ERR {rel}"); return
    if r.status_code == 304: return
    if r.status_code != 200: LOG.append(f"{r.status_code} {rel}"); return
    # A future Tohoku CSV can return HTTP 200 with an empty body at year rollover.
    if rel.startswith("tohoku_juyo/") and not r.content.strip():
        LOG.append(f"empty release, keeping previous data: {rel}")
        return
    if record(man, rel, url, r.content, r, note):
        p.write_bytes(r.content); LOG.append(f"updated {rel} ({len(r.content)} B)")


def fetch_area(man, live_months):
    now = dt.datetime.now(JST); cur = f"{now.year}-{now.month:02d}"
    yms = list(months(S.DAILY_START, cur))
    for area, tpl in S.AREA_BALANCE.items():
        if tpl is None: continue
        if tpl.startswith("zip:"):
            for fy in sorted({fy_of(ym) for ym in yms}):
                need = [ym for ym in yms if fy_of(ym) == fy and not (RAW / f"area_balance/{area}/eria_jukyu_{ym}_{area}.csv").exists()]
                need = [ym for ym in need if ym < cur.replace("-", "")]     # monthly product: past months only
                if not need: continue
                url = tpl[4:].format(fy=fy); r = get(url); time.sleep(0.5)
                if r is None or r.status_code != 200: LOG.append(f"{getattr(r,'status_code','ERR')} {url}"); continue
                zf = zipfile.ZipFile(io.BytesIO(r.content))
                for name in zf.namelist():
                    base = pathlib.Path(name).name
                    if any(base == f"eria_jukyu_{ym}_{area}.csv" for ym in need):
                        rel = f"area_balance/{area}/{base}"; data = zf.read(name)
                        if record(man, rel, url + "#" + name, data, note="extracted from FY zip"):
                            (RAW / rel).parent.mkdir(parents=True, exist_ok=True); (RAW / rel).write_bytes(data)
                            LOG.append(f"updated {rel}")
            continue
        for ym in yms:
            rel = f"area_balance/{area}/eria_jukyu_{ym}_{area}.csv"
            if (RAW / rel).exists() and ym not in live_months: continue
            url = tpl.format(ym=ym)
            save(man, rel, url, get(url, man, rel)); time.sleep(0.4)


def fetch_chubu_keito(man, live_months):
    now = dt.datetime.now(JST)
    for ym in months(S.DAILY_START, f"{now.year}-{now.month:02d}"):
        rel = f"chubu_keito/{ym}_keito.zip"
        if (RAW / rel).exists() and ym not in live_months: continue
        url = S.CHUBU_KEITO.format(ym=ym); save(man, rel, url, get(url, man, rel)); time.sleep(0.4)


def fetch_tohoku_juyo(man):
    now = dt.datetime.now(JST)
    for y in range(int(S.DAILY_START[:4]), now.year + 1):
        rel = f"tohoku_juyo/juyo_{y}_tohoku.csv"
        if (RAW / rel).exists() and y != now.year: continue
        url = S.TOHOKU_JUYO.format(y=y); save(man, rel, url, get(url, man, rel)); time.sleep(0.4)


def fetch_jepx(man):
    now = dt.datetime.now(JST)
    cur_fy = now.year if now.month >= 4 else now.year - 1
    for kind, J in S.JEPX.items():
        for fy in range(fy_of(S.DAILY_START.replace("-", "")), cur_fy + 1):
            rel = f"jepx/{J['file'].format(fy=fy)}"
            if (RAW / rel).exists() and fy != cur_fy: continue
            r = get(S.JEPX_URL, method="POST", data={"dir": J["dir"], "file": J["file"].format(fy=fy)},
                    headers={"Referer": S.JEPX_REFERER.format(page=J["page"])})
            save(man, rel, f'{S.JEPX_URL} POST dir={J["dir"]} file={J["file"].format(fy=fy)}', r,
                 "current fiscal year file grows daily; sha256 pins the snapshot")
            time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live-months", type=int, default=3,
                    help="re-check the latest N months (TSOs revise recent data; Tohoku lags ~1-2 months)")
    a = ap.parse_args()
    now = dt.datetime.now(JST)
    live, y, m = set(), now.year, now.month
    for _ in range(a.live_months):
        live.add(f"{y}{m:02d}"); m -= 1
        if m == 0: y, m = y - 1, 12
    man = load_man()
    try:
        fetch_area(man, live); fetch_chubu_keito(man, live); fetch_tohoku_juyo(man); fetch_jepx(man)
    finally:
        save_man(man)
        print("\n".join(LOG) or "no changes")


if __name__ == "__main__":
    main()
