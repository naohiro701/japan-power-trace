"""External & internal validation.  Writes work/validation.json.

V1  JEPX processing reproduces EGC-published 12-month area-price means (FY2024 window,
    監視等委「小売市場重点モニタリングの対象となる価格水準」2025年4月行).
V2  Area balance identity  demand = Σ supply   (per TSO file, after sign harmonisation).
V3  Network closure  Σ_areas net interconnector ≈ 0  (9 interconnected areas).
V4  Tracing: shares sum to 1; node balance residual of estimated line flows.
V5  Plausibility: national generation-weighted direct CO2 intensity.
V6  Determinism: SHA-256 of model.json recorded; rerun must reproduce it.
"""
import hashlib, io, json, pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, WORK = ROOT / "raw", ROOT / "work"

EGC_FY2024 = {"北海道": 12.64, "東北": 12.69, "東京": 13.66, "中部": 12.83, "北陸": 11.85, "関西": 11.70,
              "中国": 11.66, "四国": 10.66, "九州": 10.86, "システム": 12.29}
EGC_SRC = "https://www.egc.meti.go.jp/info/business/monitoring/pdf/price9.pdf (row 2025年4月: 2024/4/1–2025/3/31, 税抜)"
EF = {"coal": 863.8, "oil": 695.1, "lng_steam": 476.1, "lng_cc": 375.1}   # g-CO2/kWh, 電中研(2009) via METI資料
EF_SRC = "https://www.meti.go.jp/shingikai/enecho/shigen_nenryo/kogyo/pdf/003_s01_00.pdf"


def v1():
    p = RAW / "validation/spot_summary_2024.csv"
    if not p.exists():
        return {"status": "skipped (run fetch for FY2024 file)"}
    b = p.read_bytes()
    try: t = b.decode("utf-8-sig")
    except UnicodeDecodeError: t = b.decode("cp932")
    j = pd.read_csv(io.StringIO(t))
    rows = []
    for k, pub in EGC_FY2024.items():
        c = [c for c in j.columns if k in c and "プライス" in c][0]
        m = float(j[c].mean())
        rows.append({"area": k, "computed": round(m, 4), "published": pub, "diff": round(m - pub, 4)})
    return {"source": EGC_SRC, "n_slots": int(len(j)), "rows": rows,
            "max_abs_diff": max(abs(r["diff"]) for r in rows), "pass": all(abs(r["diff"]) <= 0.005 for r in rows),
            "sha256_input": hashlib.sha256(b).hexdigest()}


def main():
    qa_ab = json.loads((WORK / "qa_area_balance.json").read_text())
    qa_tr = json.loads((WORK / "qa_trace.json").read_text())
    d = np.load(WORK / "trace.npz")
    net = d["net_imp"].sum(1); gross = np.abs(d["net_imp"]).sum(1)
    G = d["G"].astype(float)  # T,N,K  FUELS order
    from trace import FUELS
    tot = G.sum((0, 1))
    ef = {"coal": EF["coal"], "oil": EF["oil"], "thermal_other": EF["oil"],
          "lng": 0.8 * EF["lng_cc"] + 0.2 * EF["lng_steam"]}
    co2 = sum(tot[FUELS.index(k)] * v for k, v in ef.items()) / tot.sum()
    model = (WORK / "model.json").read_bytes()
    out = {
        "V1_jepx_vs_egc": v1(),
        "V2_balance_identity": {a: {"abs_resid_p99_MW": v["abs_resid_p99_MW"], "rows": v["rows"]}
                                for a, v in qa_ab["areas"].items()},
        "V2_sign_flipped_files": sorted({f["file"].split("/")[1] for f in qa_ab["files"] if f["interconnect_sign_flipped"]}),
        "V2_end_labelled_files": sorted({f["file"].split("/")[1] for f in qa_ab["files"] if f["end_labelled"]}),
        "V3_network_closure_MW": {"mean": float(net.mean()), "p05": float(np.quantile(net, .05)),
                                  "p95": float(np.quantile(net, .95)), "mean_gross_abs": float(gross.mean())},
        "V4_trace": {k: qa_tr[k] for k in ("mix_rowsum_maxdev", "node_balance_resid_MW_p99", "node_balance_resid_MW_max")},
        "V4_structural_uncertainty_TV_pp": {"noloopdc_vs_capw": qa_tr["loop_variant_mean_abs_pp_by_area"],
                                            "minnorm_vs_capw": qa_tr["minnorm_vs_capw_mean_TV_pp"]},
        "V4_flow_gt_cap_share": qa_tr["share_slots_flow_gt_cap"],
        "V5_national_direct_CO2_gkWh_9areas": {"value": round(float(co2), 1),
            "assumptions": "LNG 80% CC / 20% steam; 火力その他=石油; non-fossil, storage, その他=0", "ef_source": EF_SRC},
        "V6_model_sha256": hashlib.sha256(model).hexdigest(),
    }
    (WORK / "validation.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1)[:3000])


if __name__ == "__main__":
    import sys; sys.path.insert(0, str(pathlib.Path(__file__).parent))
    main()
