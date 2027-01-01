"""Daily (actual) tracing with mixed data tiers -> docs/data/daily/YYYY-MM-DD.json

Tier per (area, slot):
  T1  fuel-level エリア需給実績 (net interconnector known, generation by fuel known)
  T2  Chubu 系統の需給: demand, total generation, wind+solar  -> net = gen − demand known;
      VRE booked as 'solar' (Chubu wind ≈ 4% of VRE), remainder as 'unk'
  T3  Tohoku hourly demand only -> net unknown
  T0  nothing -> net unknown; demand proxied by the typical-day load (same month/daytype/slot)

Flows: capacity-weighted minimum-norm solution using ONLY the balance rows of
net-known nodes:  f = W B_Kᵀ (B_K W B_Kᵀ)⁺ p_K.  Unknown nodes' injections follow as (B f)_u.
Unknown node gross generation = demand(+proxy) + net export, booked as 'unk' (未確定).
Then Bialek proportional sharing exactly as in trace.py.  A day is 'final' when all
9 areas are T1 in all 48 slots; otherwise 'prelim'.  Dates with prices but no
generation data yet (e.g. tomorrow after 10:00 JST) are 'price_only'.
"""
import io, json, pathlib, sys, zipfile
import numpy as np, pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import sources as S
from trace import AREAS, FUELS, LINES, incidence, trace as bialek
from aggregate import daytype, load_jepx_frame

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, WORK, OUT = ROOT / "raw", ROOT / "work", ROOT / "docs" / "data" / "daily"
FU = FUELS + ["unk"]
K = len(FU); N = len(AREAS)
GEN_COLS = [f for f in FUELS if f != "storage"]


def load_keito():
    fr = []
    for p in sorted((RAW / "chubu_keito").glob("*_keito.zip")):
        z = zipfile.ZipFile(p)
        for n in z.namelist():
            if not n.endswith("_jisseki.csv"): continue
            t = z.read(n).decode("cp932").splitlines()
            d = pd.read_csv(io.StringIO("\n".join(t[2:])))
            fr.append(d)
    k = pd.concat(fr)
    k["ts"] = pd.to_datetime(k["日付"]) + pd.to_timedelta((k["時間コマ"] - 1) * 30, unit="min")
    k = k.drop_duplicates("ts", keep="last").set_index("ts").sort_index()
    out = pd.DataFrame({"demand": k["エリア総需要量"] / 500, "gen": k["エリア総発電量"] / 500,
                        "vre": k["エリア風力・太陽光発電量"] / 500})          # kWh/30min -> MW
    return out.dropna()


def load_tohoku():
    """Load optional hourly demand, tolerating an unpublished new-year file."""
    # Ignore empty releases only. Continue to fail on unexpected nonempty schemas.
    fr = []
    for p in sorted((RAW / "tohoku_juyo").glob("juyo_*_tohoku.csv")):
        t = p.read_bytes().decode("cp932").splitlines()
        if not any(line.strip() for line in t):
            print(f"Warning: no hourly data in {p.name}", file=sys.stderr)
            continue
        hi = next((i for i, line in enumerate(t) if line.startswith("DATE")), None)
        if hi is None:
            raise ValueError(f"Missing DATE header in {p.name}")
        d = pd.read_csv(io.StringIO("\n".join(t[hi:])))
        d.columns = ["date", "time", "v"]
        d["ts"] = pd.to_datetime(d.date + " " + d.time, format="%Y/%m/%d %H:%M")
        fr.append(d[["ts", "v"]])
    if not fr:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    h = pd.concat(fr).drop_duplicates("ts", keep="last").set_index("ts").v.astype(float) * 10   # 万kW -> MW
    s = pd.concat([h, h.set_axis(h.index + pd.Timedelta(minutes=30))]).sort_index()
    return s


def compute(mask=None, impute_month_shift=0):
    """mask: {area: max_tier} to emulate missing data on final days, e.g. {"01":0,"02":3,"04":2}."""
    ab = pd.read_csv(WORK / "area_balance.csv.gz", dtype={"area": str}, parse_dates=["ts"])
    ab["area"] = ab.area.str.zfill(2); ab = ab[ab.area.isin(AREAS)]
    keito, toh = load_keito(), load_tohoku()
    jf = load_jepx_frame(); pts = jf.index[jf["sys"].notna()]
    model = json.loads((WORK / "model.json").read_text())
    t0 = pd.Timestamp(S.DAILY_START + "-01")
    t_last_gen = ab.ts.max()
    t_end = max(t_last_gen, pts.max()).normalize() + pd.Timedelta(hours=23, minutes=30)
    ts = pd.date_range(t0, t_end, freq="30min"); T = len(ts)
    idx = {a: ab[ab.area == a].set_index("ts").reindex(ts) for a in AREAS}
    jr = jf.reindex(ts); price = jr[AREAS].values.astype(float); sysp = jr["sys"].values.astype(float)
    intra = jr["intra"].values.astype(float); intra_vol = jr["intra_vol"].values.astype(float)

    tier = np.zeros((T, N), dtype=np.int8)
    G = np.zeros((T, N, K)); extra = np.zeros((T, N)); dem = np.full((T, N), np.nan)
    pnet = np.full((T, N), np.nan); curt = np.zeros((T, N))
    for i, a in enumerate(AREAS):
        d = idx[a]; ok = d.demand.notna().values & d.lng.notna().values
        tier[ok, i] = 1
        for k, f in enumerate(FUELS):
            if f == "storage":
                v = d.pumped.fillna(0).values; vb = d.battery.fillna(0).values
                G[:, i, k] = np.where(ok, np.clip(v, 0, None) + np.clip(vb, 0, None), 0)
                extra[:, i] += np.where(ok, np.clip(-v, 0, None) + np.clip(-vb, 0, None), 0)
            else:
                v = d[f].fillna(0).values
                G[:, i, k] = np.where(ok, np.clip(v, 0, None), 0); extra[:, i] += np.where(ok, np.clip(-v, 0, None), 0)
        dem[ok, i] = d.demand.values[ok]
        pnet[ok, i] = -d.interconnect.fillna(0).values[ok]
        curt[:, i] = np.where(ok, d.solar_curtail.fillna(0).values + d.wind_curtail.fillna(0).values, 0)
    if mask:
        for a, mt in mask.items():
            i = AREAS.index(a); dn = tier[:, i] == 1
            if mt < 1:
                tier[dn, i] = 0; G[dn, i, :] = 0; extra[dn, i] = 0; dem[dn, i] = np.nan; pnet[dn, i] = np.nan
    # T2 Chubu
    ci = AREAS.index("04"); kk = keito.reindex(ts)
    t2 = (tier[:, ci] == 0) & kk.demand.notna().values
    tier[t2, ci] = 2
    G[t2, ci, FU.index("solar")] = kk.vre.values[t2]
    G[t2, ci, FU.index("unk")] = np.clip(kk.gen.values[t2] - kk.vre.values[t2], 0, None)
    dem[t2, ci] = kk.demand.values[t2]; pnet[t2, ci] = kk.gen.values[t2] - kk.demand.values[t2]
    # T3 Tohoku
    ti = AREAS.index("02"); tt = toh.reindex(ts)
    t3 = (tier[:, ti] == 0) & tt.notna().values
    tier[t3, ti] = 3; dem[t3, ti] = tt.values[t3]

    has_gen = (tier == 1).any(1)
    B = incidence(); W = np.diag([l[4] for l in LINES]).astype(float)
    f = np.full((T, len(LINES)), np.nan)
    known = (tier == 1) | (tier == 2)
    pats = {}
    for t in np.where(has_gen)[0]:
        pats.setdefault(known[t].tobytes(), []).append(t)
    for key, tl in pats.items():
        kn = np.frombuffer(key, dtype=bool)
        Bk = B[kn]; M = W @ Bk.T @ np.linalg.pinv(Bk @ W @ Bk.T)
        tl = np.array(tl); f[tl] = pnet[tl][:, kn] @ M.T
    inj = f @ B.T                                     # (T,N) net export implied by flows
    # unknown nodes: gross generation = demand (or typical proxy) + net export, booked 'unk'
    m_ = ts.month.values - 1; dtp = daytype(ts); s_ = ts.hour.values * 2 + ts.minute.values // 30
    cell = (m_ * 2 + dtp) * 48 + s_
    for i, a in enumerate(AREAS):
        u = has_gen & ~known[:, i]
        proxy = np.array(model["A"][a]["load"])[cell]
        D = np.where(np.isnan(dem[:, i]), proxy, dem[:, i])
        G[u, i, FU.index("unk")] = np.clip(D[u] + inj[u, i], 0, None)
        dem[u & np.isnan(dem[:, i]), i] = np.nan
    eps = 1e-3
    G[has_gen, :, FU.index("unk")] += eps            # keeps every node's throughput > 0
    X = np.full((T, N, K), np.nan); Xo = np.full((T, N, N), np.nan)
    hg = np.where(has_gen)[0]
    X[hg], _ = bialek(G[hg], f[hg])
    Go = np.zeros((len(hg), N, N)); Go[:, np.arange(N), np.arange(N)] = G[hg].sum(-1)
    Xo[hg], _ = bialek(Go, f[hg])
    load = dem + extra
    # --- imputation (推計補完): split each unknown node's 'unk' generation by that area's
    # typical-day generation mix for the same month/daytype/slot.  For T2 Chubu the typical
    # mix excludes solar/wind (those are observed).  Validated in validate_prelim.py.
    import base64
    Gi = G.copy()
    for i, a in enumerate(AREAS):
        tg = np.frombuffer(base64.b64decode(model["A"][a]["gen"]), dtype="<u2").reshape(-1, len(FUELS)).astype(float)
        u = has_gen & (tier[:, i] != 1)
        if not u.any(): continue
        cu = cell[u]
        if impute_month_shift:                       # out-of-sample test: use another month's typical
            mm = (cu // 96 - impute_month_shift) % 12; cu = mm * 96 + cu % 96
        mix = tg[cu].copy()
        if a == "04":
            mix[:, FUELS.index("solar")] = 0; mix[:, FUELS.index("wind")] = 0
        mix /= np.clip(mix.sum(1, keepdims=True), 1e-9, None)
        amt = G[u, i, FU.index("unk")]
        Gi[u, i, :len(FUELS)] += amt[:, None] * mix
        Gi[u, i, FU.index("unk")] = eps
    Xi = np.full((T, N, K), np.nan)
    Xi[hg], _ = bialek(Gi[hg], f[hg])
    return dict(Xi=Xi, Gi=Gi, ts=ts, tier=tier, G=G, X=X, Xo=Xo, f=f, inj=inj, dem=dem, load=load, curt=curt, has_gen=has_gen,
                known=known, dtp=dtp, price=price, sysp=sysp, intra=intra, intra_vol=intra_vol, idx=idx,
                keito=keito, toh=toh, pts=pts, t_last_gen=t_last_gen)


def main():
    R = compute()
    ts, tier, G, X, Xo, f, inj, dem, load, curt, has_gen, dtp, Xi = (R[k] for k in
        ["ts", "tier", "G", "X", "Xo", "f", "inj", "dem", "load", "curt", "has_gen", "dtp", "Xi"])
    price, sysp, intra, intra_vol, idx, keito, toh, pts, t_last_gen = (R[k] for k in
        ["price", "sysp", "intra", "intra_vol", "idx", "keito", "toh", "pts", "t_last_gen"])
    OUT.mkdir(parents=True, exist_ok=True)
    days = pd.DatetimeIndex(sorted(set(ts.normalize())))
    index = []
    changed = 0
    for day in days:
        sl = np.where(ts.normalize() == day)[0]
        if len(sl) != 48: continue
        anyp = ~np.isnan(price[sl]).all()
        if not has_gen[sl].any() and not anyp: continue
        tiers = {a: "".join(str(int(x)) for x in tier[sl, i]) for i, a in enumerate(AREAS)}
        status = "final" if (tier[sl] == 1).all() else ("prelim" if has_gen[sl].any() else "price_only")
        rec = {"date": str(day.date()), "status": status, "daytype": int(dtp[sl[0]]), "fuels": FU,
               "tiers": tiers, "A": {}, "flows": None, "sys": None, "intraday": None, "intraday_vol": None, "px": {}}
        def ints(x, scale=1):
            return [None if (np.isnan(v) if np.isscalar(v) else False) else int(round(v * scale)) for v in x]
        for i, a in enumerate(AREAS):
            rec["px"][a] = ints(price[sl, i], 100)
            showable = has_gen[sl] & ((tier[sl, i] == 1) | (tier[sl, i] == 2))
            if not showable.any(): continue
            L = np.where(showable, load[sl, i], np.nan)
            cons = np.where(showable[:, None], L[:, None] * X[sl, i, :], np.nan)
            orig = np.where(showable[:, None], L[:, None] * Xo[sl, i, :], np.nan)
            consi = np.where(showable[:, None], L[:, None] * Xi[sl, i, :], np.nan)
            gen = np.where(showable[:, None], G[sl, i, :], np.nan)
            rec["A"][a] = {"load": ints(L), "dem": ints(np.where(showable, dem[sl, i], np.nan)),
                           "cons": [ints(r) if showable[j] else None for j, r in enumerate(cons)],
                           "orig": [ints(r) if showable[j] else None for j, r in enumerate(orig)],
                           "cons_i": [ints(r) if showable[j] else None for j, r in enumerate(consi)],
                           "gen": [ints(r) if showable[j] else None for j, r in enumerate(gen)],
                           "imp": ints(np.where(showable, -inj[sl, i], np.nan)),
                           "curt": ints(np.where(showable, curt[sl, i], np.nan))}
        rec["flows"] = [None if np.isnan(r).any() else [int(round(v)) for v in r] for r in f[sl]]
        rec["sys"] = ints(sysp[sl], 100); rec["intraday"] = ints(intra[sl], 100); rec["intraday_vol"] = ints(intra_vol[sl] / 1000)
        js = json.dumps(rec, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        p = OUT / f"{day.date()}.json"
        if not p.exists() or p.read_text() != js:
            p.write_text(js); changed += 1
        last_slot = int(np.where(has_gen[sl])[0].max()) if has_gen[sl].any() else None
        index.append({"date": str(day.date()), "status": status, "last_slot": last_slot,
                      "t1_areas_full": int((tier[sl] == 1).all(0).sum())})
    health = {a: {"last_T1": str(idx[a].index[idx[a].demand.notna() & idx[a].lng.notna()].max())} for a in AREAS}
    health["04"]["last_T2"] = str(keito.index.max()); health["02"]["last_T3"] = str(toh.index.max())
    health["jepx_spot_last"] = str(pts.max())
    ij = json.dumps({"dates": index, "health": health, "latest_data_slot": str(t_last_gen)},
                    ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    (OUT / "index.json").write_text(ij)
    print(f"days={len(index)} changed={changed} final={sum(d['status']=='final' for d in index)} "
          f"prelim={sum(d['status']=='prelim' for d in index)} price_only={sum(d['status']=='price_only' for d in index)}")
    print(json.dumps(health, ensure_ascii=False))


if __name__ == "__main__":
    main()
