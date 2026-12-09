"""Market indicators from free JEPX data -> docs/data/market.json

Daily, per area: base (00:00–24:00 mean), peak/日中 (08:00–20:00 mean), min, max,
slots at the 0.01 円 floor, slots split from the system price (市場分断).
Monthly realized values on the SAME definitions as the listed futures' underlyings
(TOCOM 電力先物: 東エリア=JEPX東京, 西エリア=JEPX関西, 中部エリア=JEPX中部;
ベースロード=全日0–24時の単純平均, 日中ロード=平日8–20時の単純平均).  For the running month
the value is month-to-date.  Futures prices themselves are NOT included (licensed data).
平日 = Mon–Fri excluding JP national holidays (approximation of the exchange calendar).
"""
import json, pathlib, sys
import numpy as np, pandas as pd, holidays

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sources as S
from aggregate import load_jepx_frame
from trace import AREAS

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data"


def main():
    j = load_jepx_frame()
    j = j[j.index >= pd.Timestamp(S.DAILY_START + "-01")]
    j = j[j["sys"].notna()]
    d = j.index.normalize(); slot = j.index.hour * 2 + j.index.minute // 30
    peak = (slot >= 16) & (slot < 40)
    jp = holidays.Japan(years=sorted(set(j.index.year)))
    wk = (j.index.dayofweek < 5) & ~pd.Index(d).isin(pd.DatetimeIndex(list(jp.keys())))
    daily = []
    for day, g in j.groupby(d):
        pk = g[(g.index.hour * 2 + g.index.minute // 30 >= 16) & (g.index.hour * 2 + g.index.minute // 30 < 40)]
        rec = {"date": str(day.date()), "n": int(len(g)),
               "sys_base": round(float(g["sys"].mean()), 3), "sys_peak": round(float(pk["sys"].mean()), 3),
               "intra_avg": None, "intra_vol_MWh": None, "A": {}}
        if "intra" in g and g["intra"].notna().any():
            v = g["intra_vol"].fillna(0); x = g["intra"]
            rec["intra_avg"] = round(float((x * v).sum() / v.sum()), 3) if v.sum() > 0 else None
            rec["intra_vol_MWh"] = round(float(v.sum() / 1000), 1)
        for a in AREAS:
            p = g[a]
            rec["A"][a] = {"base": round(float(p.mean()), 3), "peak": round(float(pk[a].mean()), 3),
                           "min": round(float(p.min()), 2), "max": round(float(p.max()), 2),
                           "floor_slots": int((p <= 0.01).sum()),
                           "split_slots": int((np.abs(p - g["sys"]) > 1e-9).sum())}
        daily.append(rec)
    # monthly realized values on futures-underlying definitions
    ym = j.index.to_period("M")
    monthly = []
    for m, g in j.groupby(ym):
        gs = g.index.hour * 2 + g.index.minute // 30
        gw = wk[ym == m]
        pk = g[(gs >= 16) & (gs < 40) & gw]
        last = g.index.max()
        complete = bool(len(g) == m.days_in_month * 48)
        monthly.append({"month": str(m), "complete": complete, "through": str(last.date()),
                        "east_base": round(float(g["03"].mean()), 3), "west_base": round(float(g["06"].mean()), 3),
                        "chubu_base": round(float(g["04"].mean()), 3),
                        "east_peak": round(float(pk["03"].mean()), 3) if len(pk) else None,
                        "west_peak": round(float(pk["06"].mean()), 3) if len(pk) else None,
                        "sys_base": round(float(g["sys"].mean()), 3)})
    out = {"daily": daily, "monthly": monthly,
           "definitions": {"base": "00:00–24:00 全48コマの単純平均", "peak": "08:00–20:00（日次は全日、月次は平日のみ）",
                           "east": "JEPX東京エリアプライス", "west": "JEPX関西エリアプライス", "chubu": "JEPX中部エリアプライス"},
           "futures": {"status": "not_included",
                       "reason": "電力先物の清算値段の外部配信はJSCCの有料ライセンス（外部配信 月額10万円・税抜）の対象。ライセンス取得後に差し込める設計。"}}
    OUT.mkdir(parents=True, exist_ok=True)
    js = json.dumps(out, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    p = OUT / "market.json"
    if not p.exists() or p.read_text() != js: p.write_text(js)
    print("market days", len(daily), "months", len(monthly), "last", daily[-1]["date"], round(len(js) / 1e3), "KB")


if __name__ == "__main__":
    main()
