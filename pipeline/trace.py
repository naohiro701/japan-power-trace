"""Flow tracing: what physically reaches consumers in each area, every 30 minutes.

Method
------
1. Inter-area line flows.  TSO data give only each area's NET interconnector position
   (import>0).  Line flows on the 10-line inter-area graph are estimated as the minimum-
   Euclidean-norm solution of the node balance  B f = p  (p = net export), i.e. f = B⁺p.
   On radial parts of the graph this is exact; on the two loops
   (中部–北陸–関西, 関西–中国–四国) it splits flow equally-weighted.
   Robustness variant "noloopdc": DC links inside loops (南福光 BTB, 阿南紀北 HVDC) fixed at 0.
2. Proportional sharing (Bialek 1996, IEEE Proc. Gen. Trans. Distrib. 143(4)):
   every node is a perfect mixer.  For node i with throughput P_i = G_i + Σ_in f,
       P_i x_i − Σ_j F_ji x_j = G_i      (x_i: fuel-share vector of power leaving/consumed at i)
   solved exactly per slot: X = (diag P − Fᵀ)⁻¹ G.   Origin-area shares use G = diag(ΣG).
3. Storage: pumped/battery discharge is its own source category ('storage'); charging is load.
   Negative values of any generation column are treated as load (station service, etc.).
"""
import json, pathlib
import numpy as np, pandas as pd, holidays

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORK = ROOT / "work"

AREAS = ["01", "02", "03", "04", "05", "06", "07", "08", "09"]
FUELS = ["nuclear", "hydro", "geothermal", "biomass", "solar", "wind",
         "lng", "coal", "oil", "thermal_other", "storage", "other"]
# (from, to, kind, name)
# cap_MW: representative operating capacity (OCCTO 連系線運用容量 公表値, FY2020–2022, 平日昼間,
# larger direction).  Used ONLY as flow-allocation weights (conductance analogue), not as limits.
LINES = [("01", "02", "DC", "北海道本州間連系設備", 900), ("02", "03", "AC", "東北東京間連系線", 5300),
         ("03", "04", "DC", "東京中部間連系設備(FC)", 2100), ("04", "05", "DC", "中部北陸間連系設備(BTB)", 300),
         ("04", "06", "AC", "中部関西間連系線", 2000), ("05", "06", "AC", "北陸関西間連系線", 1900),
         ("06", "07", "AC", "関西中国間連系線", 4450), ("06", "08", "DC", "関西四国間連系設備", 1400),
         ("07", "08", "AC", "中国四国間連系線", 1200), ("07", "09", "AC", "中国九州間連系線", 2780)]
LOOP_DC = [3, 7]
WINDOW = None


def incidence():
    B = np.zeros((len(AREAS), len(LINES)))
    for l, (a, b, *_) in enumerate(LINES):
        B[AREAS.index(a), l] = 1; B[AREAS.index(b), l] = -1
    return B


def line_flows(p, variant="capw"):
    """p: (T, N) net export MW. returns (T, L) flows (positive = from->to).
    capw    : min Σ f_l²/cap_l  s.t. Bf=p  ->  f = W Bᵀ (B W Bᵀ)⁺ p   (default)
    minnorm : unweighted min-norm
    noloopdc: DC links inside loops fixed at 0, rest exact (radial)"""
    B = incidence()
    if variant == "capw":
        W = np.diag([l[4] for l in LINES]).astype(float)
        M = W @ B.T @ np.linalg.pinv(B @ W @ B.T)
        return p @ M.T
    if variant == "noloopdc":
        keep = [l for l in range(len(LINES)) if l not in LOOP_DC]
        f = np.zeros((p.shape[0], len(LINES)))
        f[:, keep] = p @ np.linalg.pinv(B[:, keep]).T
        return f
    return p @ np.linalg.pinv(B).T


def trace(G, f):
    """G: (T,N,K) local generation ≥0; f: (T,L).  returns X (T,N,K) mix fractions at node,
    P (T,N) throughput."""
    T, N, K = G.shape
    F = np.zeros((T, N, N))                      # F[t,j,i] = flow j->i (>0)
    for l, (a, b, *_) in enumerate(LINES):
        i, j = AREAS.index(a), AREAS.index(b)
        F[:, i, j] = np.clip(f[:, l], 0, None); F[:, j, i] = np.clip(-f[:, l], 0, None)
    P = G.sum(-1) + F.sum(1)                     # inflow-defined throughput
    A = np.zeros((T, N, N)); idx = np.arange(N)
    A[:, idx, idx] = P
    A -= np.transpose(F, (0, 2, 1))              # row i: P_i x_i - Σ_j F[j,i] x_j
    X = np.linalg.solve(A, G)                    # (T,N,K) share vectors (rows sum to 1)
    return X, P


def build_inputs():
    df = pd.read_csv(WORK / "area_balance.csv.gz", dtype={"area": str}, parse_dates=["ts"])
    df["area"] = df.area.str.zfill(2)
    df = df[df.area.isin(AREAS)]
    df = df[df.demand.notna() & df.lng.notna()]
    # typical-day window: latest 12 consecutive calendar months complete for ALL 9 areas
    df["ym"] = df.ts.dt.to_period("M")
    cnt = df.groupby(["ym", "area"]).size().unstack()
    full = [ym for ym in cnt.index if (cnt.loc[ym] == ym.days_in_month * 48).all() and cnt.loc[ym].notna().all()]
    last = max(full); win = [last - i for i in range(12)]
    assert all(w in full for w in win), f"no 12 complete months ending {last}: {sorted(set(win)-set(full))}"
    df = df[df.ym.isin(win)].drop(columns="ym")
    global WINDOW; WINDOW = (str(min(win)), str(max(win)))
    ts = np.sort(df.ts.unique())
    cube = {c: df.pivot(index="ts", columns="area", values=c).reindex(index=ts, columns=AREAS)
            for c in ["demand", "nuclear", "hydro", "geothermal", "biomass", "solar", "wind", "lng", "coal",
                      "oil", "thermal_other", "pumped", "battery", "other", "interconnect",
                      "solar_curtail", "wind_curtail"]}
    assert not cube["demand"].isna().any().any(), "missing demand"
    T, N = len(ts), len(AREAS)
    G = np.zeros((T, N, len(FUELS))); extra_load = np.zeros((T, N))
    for k, fu in enumerate(FUELS):
        if fu == "storage":
            v = cube["pumped"].fillna(0).values
            vb = cube["battery"].fillna(0).values
            G[:, :, k] = np.clip(v, 0, None) + np.clip(vb, 0, None)
            extra_load += np.clip(-v, 0, None) + np.clip(-vb, 0, None)
        else:
            v = cube[fu].fillna(0).values
            G[:, :, k] = np.clip(v, 0, None); extra_load += np.clip(-v, 0, None)
    net_imp = cube["interconnect"].fillna(0).values
    return pd.DatetimeIndex(ts), G, net_imp, cube, extra_load


def main():
    ts, G, net_imp, cube, extra_load = build_inputs()
    f = line_flows(-net_imp)
    X, P = trace(G, f)
    # origin-area tracing
    Go = np.zeros((len(ts), len(AREAS), len(AREAS)))
    Go[:, np.arange(len(AREAS)), np.arange(len(AREAS))] = G.sum(-1)
    Xo, _ = trace(Go, f)
    # robustness variant
    f2 = line_flows(-net_imp, "noloopdc")
    X2, _ = trace(G, f2)
    Xo2, _ = trace(Go, f2)
    f3 = line_flows(-net_imp, "minnorm")
    X3, _ = trace(G, f3)
    # consumption at node = demand + storage/other charging (load) ; consumer mix = X
    load = cube["demand"].values + extra_load
    Xo3, _ = trace(Go, f3)
    np.savez_compressed(WORK / "trace.npz", window=np.array(WINDOW), ts=ts.values.astype("datetime64[m]").astype(np.int64),
                        G=G.astype(np.float32), X=X.astype(np.float32), Xo=Xo.astype(np.float32),
                        X2=X2.astype(np.float32), Xo2=Xo2.astype(np.float32),
                        X3=X3.astype(np.float32), Xo3=Xo3.astype(np.float32), f3=f3.astype(np.float32),
                        f=f.astype(np.float32),
                        f2=f2.astype(np.float32), load=load.astype(np.float32),
                        demand=cube["demand"].values.astype(np.float32), net_imp=net_imp.astype(np.float32),
                        curt=(cube["solar_curtail"].fillna(0).values + cube["wind_curtail"].fillna(0).values).astype(np.float32))
    # QA
    rowsum = X.sum(-1)
    resid = (-net_imp) - f @ incidence().T
    qa = {"mix_rowsum_maxdev": float(np.abs(rowsum - 1).max()),
          "node_balance_resid_MW_p99": float(np.quantile(np.abs(resid), .99)),
          "node_balance_resid_MW_max": float(np.abs(resid).max()),
          "loop_variant_max_abs_pp_by_area": {a: float(np.abs((X - X2)[:, i, :]).max() * 100) for i, a in enumerate(AREAS)},
          "loop_variant_mean_abs_pp_by_area": {a: float(np.abs((X - X2)[:, i, :]).sum(-1).mean() / 2 * 100) for i, a in enumerate(AREAS)},
          "minnorm_vs_capw_mean_TV_pp": {a: float(np.abs((X - X3)[:, i, :]).sum(-1).mean() / 2 * 100) for i, a in enumerate(AREAS)},
          "mean_abs_flow_MW": {LINES[l][3]: [float(np.abs(f[:, l]).mean()), float(np.abs(f2[:, l]).mean()), float(np.abs(f3[:, l]).mean())] for l in range(len(LINES))},
          "share_slots_flow_gt_cap": {LINES[l][3]: float((np.abs(f[:, l]) > LINES[l][4]).mean()) for l in range(len(LINES))}}
    (WORK / "qa_trace.json").write_text(json.dumps(qa, indent=1, ensure_ascii=False))
    print(json.dumps(qa, indent=1))


if __name__ == "__main__":
    main()
