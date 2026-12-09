"""Map layers: simplified prefecture polygons (with default supply area) and a reference
plant registry (≥100 MW).  Plants are a DISPLAY layer: per-plant output is not observed
here (OCCTO unit history sits behind a terms-of-use gate); the UI estimates it by
capacity pro-rata within (area, fuel) and labels it as such.
"""
import io, json, math, pathlib, re, sys, unicodedata
import numpy as np, pandas as pd
from shapely.geometry import shape, Point, mapping
from shapely.ops import unary_union

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW, WORK = ROOT / "raw", ROOT / "work"

PREF_AREA = {
    "北海道": "01", "青森県": "02", "岩手県": "02", "宮城県": "02", "秋田県": "02", "山形県": "02", "福島県": "02",
    "新潟県": "02", "茨城県": "03", "栃木県": "03", "群馬県": "03", "埼玉県": "03", "千葉県": "03", "東京都": "03",
    "神奈川県": "03", "山梨県": "03", "静岡県": "04", "長野県": "04", "愛知県": "04", "岐阜県": "04", "三重県": "04",
    "富山県": "05", "石川県": "05", "福井県": "05", "滋賀県": "06", "京都府": "06", "大阪府": "06", "兵庫県": "06",
    "奈良県": "06", "和歌山県": "06", "鳥取県": "07", "島根県": "07", "岡山県": "07", "広島県": "07", "山口県": "07",
    "徳島県": "08", "香川県": "08", "愛媛県": "08", "高知県": "08", "福岡県": "09", "佐賀県": "09", "長崎県": "09",
    "熊本県": "09", "大分県": "09", "宮崎県": "09", "鹿児島県": "09", "沖縄県": "10"}
# Prefectures straddling a supply-area boundary (UI asks a follow-up question).
SPLIT = {
    "静岡県": [("富士川以東（沼津・富士宮・熱海・伊豆など）", "03"), ("富士川以西（静岡・浜松など）", "04")],
    "福井県": [("嶺北（福井・坂井・越前など）", "05"), ("嶺南の一部（高浜・おおい・美浜の一部）", "06")],
    "岐阜県": [("ほぼ全域", "04"), ("飛騨北部の一部（北陸電力供給区域）", "05")],
    "三重県": [("ほぼ全域", "04"), ("熊野市・南牟婁郡の一部", "06")],
    "兵庫県": [("ほぼ全域", "06"), ("赤穂市の一部（中国電力供給区域）", "07")],
}
# Curated: reactors with non-zero output in the analysis window, cross-checked against
# area 原子力 maxima (02:804, 03:1321, 06:6605, 07:811, 08:882, 09:4170 MW send-end).
NUCLEAR = [  # (GPPD name, ja, area, MW gross operating units, units)
    ("Kashiwazaki Kariwa", "柏崎刈羽原子力発電所", "03", 1356, "6号機"),
    ("Onagawa", "女川原子力発電所", "02", 825, "2号機"),
    ("Shimane", "島根原子力発電所", "07", 820, "2号機"),
    ("Ikata", "伊方発電所", "08", 890, "3号機"),
    ("Takahama", "高浜発電所", "06", 3392, "1-4号機"),
    ("Ohi", "大飯発電所", "06", 2360, "3,4号機"),
    ("Mihama", "美浜発電所", "06", 826, "3号機"),
    ("Sendai", "川内原子力発電所", "09", 1780, "1,2号機"),
    ("Genkai", "玄海原子力発電所", "09", 2360, "3,4号機")]
GPPD_FUEL = {"Coal": "coal", "Gas": "lng", "Oil": "oil", "Hydro": "hydro", "Geothermal": "geothermal",
             "Wind": "wind", "Solar": "solar", "Waste": "biomass", "Biomass": "biomass", "Nuclear": "nuclear"}
WD_FUEL = [("揚水", "storage"), ("石炭", "coal"), ("天然ガス", "lng"), ("ガス", "lng"), ("コンバインド", "lng"),
           ("石油", "oil"), ("原子力", "nuclear"), ("水力", "hydro"), ("ダム", "hydro"), ("地熱", "geothermal"),
           ("風力", "wind"), ("wind", "wind"), ("太陽光", "solar"), ("バイオマス", "biomass"),
           ("焼却", "biomass"), ("清掃", "biomass")]


def norm(s):
    s = unicodedata.normalize("NFKC", str(s))
    s = re.sub(r"(株式会社|\(株\)|電源開発|東北電力|JERA|関西電力|中部電力|九州電力|中国電力)", "", s)
    s = re.sub(r"(原子力発電所|火力発電所|発電所|第?[0-9０-９]+号.*|\(.*?\)|（.*?）|\s)", "", s)
    return s


def prefectures():
    g = json.loads((RAW / "geo/japan.geojson").read_text())
    feats, polys = [], {}
    for f in g["features"]:
        name = f["properties"]["nam_ja"]
        geom = shape(f["geometry"])
        polys[name] = geom
        parts = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        keep = [p for p in parts if p.area > 0.004 or name == "沖縄県" and p.area > 0.001]
        simp = unary_union(keep).simplify(0.012, preserve_topology=True)
        gm = mapping(simp)
        def rnd(c): return [[round(x, 3), round(y, 3)] for x, y in c]
        if gm["type"] == "Polygon":
            rings = [[rnd(r) for r in gm["coordinates"]]]
        else:
            rings = [[rnd(r) for r in poly] for poly in gm["coordinates"]]
        feats.append({"pref": name, "area": PREF_AREA[name], "split": [list(x) for x in SPLIT.get(name, [])],
                      "rings": [[r[0]] for r in rings]})  # outer rings only
    return feats, polys


def registry_names():
    out = {}
    for p in sorted((RAW / "plants").glob("bghatsu_*.csv")):
        area = p.name.split("_")[1]
        b = p.read_bytes()
        try: t = b.decode("utf-8-sig")
        except UnicodeDecodeError: t = b.decode("cp932")
        d = pd.read_csv(io.StringIO(t), dtype=str)
        for n in d["発電所"].unique():
            out.setdefault(norm(n), set()).add(area)
    return out


def main():
    feats, polys = prefectures()
    reg = registry_names()

    def pref_of(lon, lat):
        pt = Point(lon, lat)
        best, bd = None, 9e9
        for n, g in polys.items():
            if g.contains(pt): return n
            d = g.distance(pt)
            if d < bd: best, bd = n, d
        return best if bd < 0.3 else None   # offshore plants: nearest within ~30 km

    gp = pd.read_csv(RAW / "plants/gppd_jpn.csv")
    gp = gp[(gp.capacity_mw >= 100) & (gp.primary_fuel != "Nuclear")]
    rows = [{"src": "GPPD", "en": r["name"], "ja": None, "lat": r.latitude, "lon": r.longitude,
             "mw": float(r.capacity_mw), "fuel": GPPD_FUEL.get(r.primary_fuel, "other")} for _, r in gp.iterrows()]
    wd = pd.read_csv(RAW / "plants/wikidata_jp_powerplants.csv")
    wd = wd[wd.end.isna()]
    for p, gdf in wd.groupby("p"):
        r = gdf.iloc[0]
        m = re.match(r"Point\(([-\d.]+) ([-\d.]+)\)", str(r.coord))
        if not m or pd.isna(gdf.cap.max()) or gdf.cap.max() < 100: continue
        types = " ".join(map(str, gdf.typeLabel.unique())) + " " + " ".join(map(str, gdf.fuelLabel.dropna().unique())) + " " + str(r.en)
        fuel = next((f for k, f in WD_FUEL if k in types), "other")
        if fuel == "nuclear": continue
        rows.append({"src": "Wikidata", "en": r.en if isinstance(r.en, str) else None, "ja": r.ja if isinstance(r.ja, str) else None,
                     "lat": float(m.group(2)), "lon": float(m.group(1)), "mw": float(gdf.cap.max()), "fuel": fuel, "qid": p.rsplit("/", 1)[-1]})
    df = pd.DataFrame(rows)
    # de-duplicate: same fuel family within 2.5 km -> keep Wikidata (has ja label), max capacity
    fam = lambda f: "hydro" if f in ("hydro", "storage") else f
    df["fam"] = df.fuel.map(fam)
    keep, used = [], set()
    order = df.sort_values(["src"], ascending=False).index.tolist()  # Wikidata first
    for i in order:
        if i in used: continue
        r = df.loc[i]
        d = np.hypot((df.lat - r.lat) * 111, (df.lon - r.lon) * 111 * math.cos(math.radians(r.lat)))
        grp = df[(d < 2.5) & (df.fam == r.fam)].index.difference(list(used))
        used |= set(grp)
        rr = r.copy(); rr["mw"] = df.loc[grp, "mw"].max()
        if rr["fuel"] == "hydro" and (df.loc[grp, "fuel"] == "storage").any(): rr["fuel"] = "storage"
        if not isinstance(rr.ja, str):
            ja = df.loc[grp, "ja"].dropna()
            rr["ja"] = ja.iloc[0] if len(ja) else None
        rr["srcs"] = "+".join(sorted(set(df.loc[grp, "src"])))
        keep.append(rr)
    pl = pd.DataFrame(keep)
    # nuclear (curated)
    gpn = pd.read_csv(RAW / "plants/gppd_jpn.csv")
    gpn = gpn[gpn.primary_fuel == "Nuclear"].set_index("name")
    nuc = [{"src": "curated", "srcs": "curated+GPPD座標", "en": n, "ja": ja, "lat": float(gpn.loc[n, "latitude"]),
            "lon": float(gpn.loc[n, "longitude"]), "mw": float(mw), "fuel": "nuclear", "units": u, "area": a}
           for n, ja, a, mw, u in NUCLEAR]
    # area assignment
    areas, how = [], []
    for _, r in pl.iterrows():
        pref = pref_of(r.lon, r.lat)
        a, h = PREF_AREA.get(pref), "都道府県既定"
        if isinstance(r.ja, str) and norm(r.ja) in reg and len(reg[norm(r.ja)]) == 1:
            a2 = next(iter(reg[norm(r.ja)]))
            if a2 != a: a, h = a2, "送配電ユニット公開リスト"
        if isinstance(r.en, str) and re.search(r"Hirono", r.en) and r.fam != "hydro":
            a, h = "03", "個別補正(東京エリア接続)"
        areas.append(a); how.append(h); pl.loc[_, "pref"] = pref
    pl["area"], pl["area_basis"] = areas, how
    pl = pd.concat([pl, pd.DataFrame(nuc).assign(area_basis="個別確認", pref=None)], ignore_index=True)
    pl = pl[pl.area.notna()].copy()
    pl["name"] = pl.ja.where(pl.ja.notna(), pl.en)
    pl = pl.sort_values("mw", ascending=False)
    out = [{"n": r["name"], "en": r.en if isinstance(r.en, str) else "", "lat": round(r.lat, 4), "lon": round(r.lon, 4),
            "mw": round(r.mw), "f": r.fuel, "a": r.area, "src": r.srcs, "ab": r.area_basis,
            **({"u": r.units} if isinstance(r.get("units"), str) else {})} for _, r in pl.iterrows()]
    qa = {"plants": len(out), "by_fuel_GW": pl.groupby("fuel").mw.sum().div(1000).round(1).to_dict(),
          "by_area_GW": pl.groupby("area").mw.sum().div(1000).round(1).to_dict(),
          "area_basis": pl.area_basis.value_counts().to_dict()}
    (WORK / "geo.json").write_text(json.dumps({"prefs": feats, "plants": out}, ensure_ascii=False, separators=(",", ":")))
    (WORK / "qa_plants.json").write_text(json.dumps(qa, ensure_ascii=False, indent=1))
    print(json.dumps(qa, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
