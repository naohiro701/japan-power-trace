"""Collapse 12 months of 30-min results into typical days and write web/data.json.

Typical day = month (12) × daytype (0 平日, 1 土日祝) × slot (48).
Shares are consumption-weighted means:  share_k = Σ_t L_t x_tk / Σ_t L_t
Encoding: shares as uint16 (1e-4 resolution) base64, little-endian, C-order [m][d][s][k].
"""
import base64, hashlib, json, pathlib, sys
import numpy as np, pandas as pd, holidays

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sources as S
from trace import AREAS, FUELS, LINES

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, WORK, WEB = ROOT / "raw", ROOT / "work", ROOT / "web"
VARIANTS = [("capw", "X", "Xo", "f"), ("minnorm", "X3", "Xo3", "f3"), ("noloopdc", "X2", "Xo2", "f2")]


def b64u16(a):
    a = np.clip(np.rint(a * 1e4), 0, 65535).astype("<u2")
    return base64.b64encode(a.tobytes()).decode()


def daytype(ts):
    jp = holidays.Japan(years=sorted(set(ts.year)))
    d = ts.normalize()
    hol = d.isin(pd.DatetimeIndex(list(jp.keys()))) | (ts.dayofweek >= 5) | \
          (((ts.month == 12) & (ts.day >= 30)) | ((ts.month == 1) & (ts.day <= 3)))
    return np.asarray(hol, dtype=int)


def _read(p):
    b = p.read_bytes()
    try: return b.decode("utf-8-sig")
    except UnicodeDecodeError: return b.decode("cp932")


def load_jepx_frame():
    """JEPX spot (area prices, system price) + intraday (average, volume) on a ts index."""
    import io
    sp = pd.concat([pd.read_csv(io.StringIO(_read(p))) for p in sorted((RAW / "jepx").glob("spot_summary_*.csv"))])
    sp["ts"] = pd.to_datetime(sp["受渡日"]) + pd.to_timedelta((sp["時刻コード"] - 1) * 30, unit="min")
    sp = sp.drop_duplicates("ts", keep="last").set_index("ts").sort_index()
    out = pd.DataFrame(index=sp.index)
    for a in AREAS:
        out[a] = sp[[c for c in sp.columns if c.startswith("エリアプライス") and S.AREAS[a][0] in c][0]]
    out["sys"] = sp["システムプライス(円/kWh)"]
    ids = sorted((RAW / "jepx").glob("intraday_*.csv"))
    if ids:
        it = pd.concat([pd.read_csv(io.StringIO(_read(p))) for p in ids])
        it["ts"] = pd.to_datetime(it["年月日"]) + pd.to_timedelta((it["時刻コード"] - 1) * 30, unit="min")
        it = it.drop_duplicates("ts", keep="last").set_index("ts")
        out = out.join(it[["平均(円/kWh)", "約定量合計(kWh)"]].rename(columns={"平均(円/kWh)": "intra", "約定量合計(kWh)": "intra_vol"}), how="outer")
    return out.sort_index()


def load_jepx(ts):
    j = load_jepx_frame().reindex(ts)
    return j[AREAS].values.astype(float), j["sys"].values


def main():
    d = np.load(WORK / "trace.npz")
    ts = pd.DatetimeIndex(d["ts"].astype("datetime64[m]"))
    T = len(ts)
    m = ts.month.values - 1
    # month order follows analysis window, but index by calendar month (0=Jan)
    dt_ = daytype(ts)
    s = (ts.hour.values * 2 + ts.minute.values // 30)
    g = m * 96 + dt_ * 48 + s                       # group id 0..1151
    NG = 12 * 2 * 48
    cnt = np.bincount(g, minlength=NG)
    assert cnt.min() > 0, "empty typical-day cell"

    def gmean(v):                                     # v: (T, ...) -> (NG, ...)
        out = np.zeros((NG,) + v.shape[1:])
        np.add.at(out, g, v)
        return out / cnt.reshape((-1,) + (1,) * (v.ndim - 1))

    price, sysp = load_jepx(ts)
    L = d["load"]
    out = {"meta": {
        "period": [str(x) for x in d["window"]], "slots_per_day": 48, "n_obs": int(T),
        "cells": "month(1-12) x daytype(0=平日,1=土日祝・年末年始) x slot(0=00:00-00:30)",
        "encoding": "shares uint16/1e4 base64 LE, C-order [month][daytype][slot][k]",
        "variants": [v[0] for v in VARIANTS]},
        "areas": {a: {"ja": S.AREAS[a][0], "en": S.AREAS[a][1], "hz": S.AREAS[a][2]} for a in S.AREAS},
        "fuels": FUELS, "lines": [{"from": l[0], "to": l[1], "kind": l[2], "name": l[3], "cap": l[4]} for l in LINES],
        "cells_n": cnt.reshape(12, 2, 48).tolist(),
        "A": {}, "flows": {}, "sys_price": np.round(gmean(np.nan_to_num(sysp)) * 100).astype(int).tolist()}
    for i, a in enumerate(AREAS):
        Li = L[:, i]
        Lm = gmean(Li)
        rec = {"load": np.rint(Lm).astype(int).tolist(),
               "dem": np.rint(gmean(d["demand"][:, i])).astype(int).tolist(),
               "imp": np.rint(gmean(d["net_imp"][:, i])).astype(int).tolist(),
               "curt": np.rint(gmean(d["curt"][:, i])).astype(int).tolist(),
               "gen": b64u16(gmean(d["G"][:, i, :]) / 1e4),   # MW/1e4 -> stored as MW (1 MW res)
               "cons": {}, "orig": {}}
        for vn, xk, xok, _ in VARIANTS:
            rec["cons"][vn] = b64u16(gmean(Li[:, None] * d[xk][:, i, :]) / Lm[:, None])
            rec["orig"][vn] = b64u16(gmean(Li[:, None] * d[xok][:, i, :]) / Lm[:, None])
        p = price[:, i]
        ok = ~np.isnan(p)
        pm = np.full((NG, 3), np.nan)
        for k in range(NG):
            v = p[(g == k) & ok]
            if len(v): pm[k] = [v.mean(), np.quantile(v, .1), np.quantile(v, .9)]
        rec["px"] = np.rint(pm * 100).astype(int).tolist()
        # annual (whole-window) figures, consumption-weighted
        rec["annual"] = {"load_TWh": float(Li.sum() * .5 / 1e6), "demand_TWh": float(d["demand"][:, i].sum() * .5 / 1e6),
                         "gen_TWh": (d["G"][:, i, :].sum(0) * .5 / 1e6).round(4).tolist(),
                         "cons_share": {vn: ((Li[:, None] * d[xk][:, i, :]).sum(0) / Li.sum()).round(5).tolist() for vn, xk, _, _ in VARIANTS},
                         "orig_share": {vn: ((Li[:, None] * d[xok][:, i, :]).sum(0) / Li.sum()).round(5).tolist() for vn, _, xok, _ in VARIANTS},
                         "price_mean": float(np.nanmean(p)), "price_dw": float(np.nansum(p * d["demand"][:, i]) / d["demand"][ok, i].sum()),
                         "price_missing_slots": int((~ok).sum())}
        out["A"][a] = rec
    for vn, _, _, fk in VARIANTS:
        out["flows"][vn] = np.rint(gmean(d[fk])).astype(int).tolist()
    WEB.mkdir(exist_ok=True)
    js = json.dumps(out, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    (WORK / "model.json").write_text(js)
    print("model.json", len(js) / 1e6, "MB sha256", hashlib.sha256(js.encode()).hexdigest()[:16])


if __name__ == "__main__":
    main()
