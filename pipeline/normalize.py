"""Parse heterogeneous エリア需給実績 CSVs into one tidy table.

Robust to: cp932/UTF-8, quoted fields (Kyushu since 2026-12), full-width brackets,
extra curtailment columns, interval-END time labels (Kyushu 0:30..24:00),
interconnector sign convention (detected from the accounting identity),
pre-filled empty future rows (current month).

Schema drift: a file missing any REQUIRED column is skipped and reported in
work/qa_area_balance.json ("schema_errors") instead of silently mis-parsing.
Output: work/area_balance.csv.gz  (area, ts [JST slot start], canonical cols, MW 30-min mean)
"""
import csv, io, json, pathlib, re, unicodedata
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, WORK = ROOT / "raw", ROOT / "work"
WORK.mkdir(exist_ok=True)

CANON = {
    "エリア需要": "demand", "原子力": "nuclear", "火力(LNG)": "lng", "火力(石炭)": "coal",
    "火力(石油)": "oil", "火力(その他)": "thermal_other", "火力出力制御量": "thermal_curtail",
    "水力": "hydro", "地熱": "geothermal", "バイオマス": "biomass", "バイオマス出力制御量": "biomass_curtail",
    "太陽光発電実績": "solar", "太陽光出力制御量": "solar_curtail", "風力発電実績": "wind",
    "風力出力制御量": "wind_curtail", "揚水": "pumped", "蓄電池": "battery", "連系線": "interconnect",
    "その他": "other", "合計": "total",
}
REQUIRED = ["demand", "nuclear", "lng", "coal", "oil", "thermal_other", "hydro", "geothermal", "biomass",
            "solar", "wind", "pumped", "interconnect"]
GEN = ["nuclear", "lng", "coal", "oil", "thermal_other", "hydro", "geothermal", "biomass",
       "solar", "wind", "pumped", "battery", "interconnect", "other"]


def read_text(p):
    b = p.read_bytes()
    for enc in ("utf-8-sig", "cp932"):
        try:
            return b.decode(enc)
        except UnicodeDecodeError:
            pass
    raise ValueError(f"undecodable {p}")


def parse(p, area):
    txt = read_text(p).replace("\r\n", "\n").replace("\r", "\n")   # some files use bare CR
    rows = list(csv.reader(io.StringIO(txt)))
    hi = next(i for i, r in enumerate(rows) if r and r[0].strip().strip('"') == "DATE")
    header = [unicodedata.normalize("NFKC", h).strip() for h in rows[hi]]
    cols = {i: CANON[h] for i, h in enumerate(header) if h in CANON}
    missing = [c for c in REQUIRED if c not in cols.values()]
    if missing:
        raise KeyError(f"schema: missing {missing}; header={header}")
    unknown = [h for h in header if h not in CANON and h not in ("DATE", "TIME", "")]
    body = [r for r in rows[hi + 1:] if r and re.match(r"^\d", r[0].strip())]
    d = pd.Series([r[0].strip() for r in body])
    d = d.where(d.str.contains("/"), d.str[:4] + "/" + d.str[4:6] + "/" + d.str[6:8])
    t = pd.Series([r[1].strip() for r in body]).str.replace(r"^(\d+:\d+)(:\d+)?$", r"\1", regex=True)
    hh = t.str.split(":").str[0].astype(int); mm = t.str.split(":").str[1].astype(int)
    ts = pd.to_datetime(d, format="%Y/%m/%d") + pd.to_timedelta(hh * 60 + mm, unit="min")
    end_labelled = bool((t == "24:00").any() or (len(t) and t.iloc[0] == "0:30"))
    if end_labelled:
        ts = ts - pd.Timedelta(minutes=30)
    out = pd.DataFrame({"area": area, "ts": ts.values})
    for i, c in cols.items():
        out[c] = pd.to_numeric(pd.Series([r[i].strip().replace(",", "") if i < len(r) else "" for r in body]),
                               errors="coerce").values
    out = out[out.demand.notna() & out.lng.notna()]          # drop pre-filled empty future rows
    flipped, r_imp, r_exp = False, float("nan"), float("nan")
    if len(out):
        others = out[[c for c in GEN if c in out and c != "interconnect"]].fillna(0).sum(axis=1)
        r_imp = float((out.demand - others - out.interconnect.fillna(0)).abs().mean())
        r_exp = float((out.demand - others + out.interconnect.fillna(0)).abs().mean())
        flipped = r_exp < r_imp
        if flipped:
            out["interconnect"] = -out["interconnect"]
    return out, {"file": str(p.relative_to(RAW)), "rows": int(len(out)), "end_labelled": end_labelled,
                 "interconnect_sign_flipped": bool(flipped), "resid_import_pos": r_imp,
                 "resid_export_pos": r_exp, "unknown_cols": unknown}


def main():
    frames, qa, errs = [], [], []
    for p in sorted((RAW / "area_balance").glob("*/*.csv")):
        try:
            f, q = parse(p, p.parent.name)
        except Exception as e:                                 # schema drift -> report, continue
            errs.append({"file": str(p.relative_to(RAW)), "error": str(e)[:300]}); continue
        if len(f): frames.append(f)
        qa.append(q)
    df = pd.concat(frames, ignore_index=True)
    for c in GEN + ["demand", "solar_curtail", "wind_curtail"]:
        if c not in df: df[c] = np.nan
    df = df.sort_values(["area", "ts"]).drop_duplicates(["area", "ts"], keep="last")
    sup = df[GEN].fillna(0).sum(axis=1)
    df["balance_resid"] = df["demand"] - sup
    summ = {}
    for a, g in df.groupby("area"):
        summ[a] = {"rows": int(len(g)), "first": str(g.ts.min()), "last": str(g.ts.max()),
                   "abs_resid_p99_MW": float(g.balance_resid.abs().quantile(.99)),
                   "abs_resid_rel_mean": float((g.balance_resid.abs() / g.demand).mean())}
    df.to_csv(WORK / "area_balance.csv.gz", index=False, float_format="%.1f")
    (WORK / "qa_area_balance.json").write_text(json.dumps({"files": qa, "areas": summ, "schema_errors": errs},
                                                         ensure_ascii=False, indent=1))
    print(json.dumps({"areas": {a: [v["rows"], v["last"]] for a, v in summ.items()}, "schema_errors": len(errs)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
