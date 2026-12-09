"""Out-of-sample test of the preliminary (速報) estimator.

On days that are already final, re-run the daily tracer with today's typical data gaps
imposed (北海道 T0, 東北 T3 demand-only, 中部 T2) and compare with the final result for
the areas that are displayed.  Metrics per area: total-variation distance of the
consumption mix (pp, 未確定 counted as error), |Δ CO₂ intensity| (g/kWh) with 未確定
assigned the final mix of the missing areas' exports... (see note), |Δ imported share| (pp).
Output: work/validation_prelim.json
"""
import json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from daily import compute, FU, AREAS

WORK = pathlib.Path(__file__).resolve().parents[1] / "work"
EF = {"coal": 863.8, "oil": 695.1, "thermal_other": 695.1, "lng": 0.8 * 375.1 + 0.2 * 476.1}


def main():
    mask = {"01": 0, "02": 0, "04": 0}     # strip T1 for these; T2/T3 re-enter from their own files
    shift = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    F = compute(); P = compute(mask, impute_month_shift=shift)
    sel = F["has_gen"] & (F["tier"] == 1).all(1) & (F["ts"] >= "2025-11-01") & (F["ts"] < "2026-11-01")
    sel &= (P["tier"][:, AREAS.index("04")] == 2) & (P["tier"][:, AREAS.index("02")] == 3)
    e = np.array([EF.get(f, 0.0) for f in FU])
    out = {"impute_month_shift": shift,
           "note": "shift=1: 未確定分を『前月』の典型日構成で補完（テスト月を含まない＝アウトオブサンプル）。本番は前年同月の典型日を使用。",
           "mask": "北海道=T0（典型日の負荷で代用）, 東北=T3（需要のみ）, 中部=T2（需要・総発電・風力＋太陽光）",
           "n_slots": int(sel.sum()), "areas": {}}
    for i, a in enumerate(AREAS):
        if a in ("01", "02"): continue
        xf, xp = F["X"][sel, i, :], P["X"][sel, i, :]
        tv = 0.5 * np.abs(xf - xp).sum(1) * 100
        unk = xp[:, FU.index("unk")] * 100
        co2_f = xf @ e
        known = 1 - xp[:, FU.index("unk")]
        co2_p_known = (xp @ e) / np.clip(known, 1e-9, None)       # intensity of the identified part
        ii = AREAS.index(a)
        imp_f = (1 - F["Xo"][sel, i, ii]) * 100; imp_p = (1 - P["Xo"][sel, i, ii]) * 100
        xi = P["Xi"][sel, i, :]
        tvi = 0.5 * np.abs(xf - xi).sum(1) * 100
        co2_i = xi @ e
        out["areas"].setdefault(a, {}).update({"imputed_TV_pp_mean": round(float(tvi.mean()), 2),
            "imputed_TV_pp_p95": round(float(np.quantile(tvi, .95)), 2),
            "imputed_co2_abs_err_gkWh_mean": round(float(np.abs(co2_i - co2_f).mean()), 1),
            "imputed_co2_abs_err_gkWh_p95": round(float(np.quantile(np.abs(co2_i - co2_f), .95)), 1),
            "imputed_nonfossil_abs_err_pp_mean": round(float(np.abs((xi - xf)[:, [FU.index(x) for x in ["nuclear","hydro","solar","wind","geothermal","biomass"]]].sum(1)).mean() * 100), 2)})
        out["areas"][a].update({"TV_pp_mean": round(float(tv.mean()), 2), "TV_pp_p95": round(float(np.quantile(tv, .95)), 2),
                           "unk_share_pp_mean": round(float(unk.mean()), 2), "unk_share_pp_p95": round(float(np.quantile(unk, .95)), 2),
                           "co2_abs_err_identified_part_gkWh_mean": round(float(np.abs(co2_p_known - co2_f).mean()), 1),
                           "import_share_abs_err_pp_mean": round(float(np.abs(imp_p - imp_f).mean()), 2)})
    (WORK / "validation_prelim.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
