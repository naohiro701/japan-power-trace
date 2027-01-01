"""Publish an optional OCCTO-constrained comparison without changing baseline flows."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests

from flow_bounds import bounded, matrices, violation
from trace import LINES, incidence, trace


def encode(payload):
    """Produce strict, stable JSON bytes for the public data files."""
    # Reject any non-finite result before writing output.
    return json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def limits_for_month(period, folder):
    """Read one public OCCTO month of directional capacities in MW."""
    # The service provides interval ends 00:30 through 24:00 JST.
    uri = "https://web-kohyo.occto.or.jp/kks-web-public/download/downloadCsv"
    path = folder / period.strftime("%Y%m")
    if not path.exists():
        response = requests.get(
            uri,
            params={
                "jhSybt": "04",
                "tgtYmdFrom": period.start_time.strftime("%Y/%m/%d"),
                "tgtYmdTo": period.end_time.strftime("%Y/%m/%d"),
            },
            timeout=45,
        )
        response.raise_for_status()
        if "運用容量" not in response.content[:1200].decode(
            "utf-8-sig", errors="ignore"
        ):
            raise ValueError(f"No OCCTO capacity table for {period}")
        path.write_bytes(response.content)
        time.sleep(1)
    cols = [
        "対象年月日",
        "時刻",
        "連系線名",
        "順方向運用容量(MW)",
        "逆方向運用容量(MW)",
    ]
    df = pd.read_csv(path, skiprows=1, usecols=cols)
    ends = pd.to_timedelta(df["時刻"] + ":00")
    if not ends.between(pd.Timedelta(minutes=30), pd.Timedelta(days=1)).all():
        raise ValueError("Unexpected interval convention")
    ts = pd.to_datetime(df["対象年月日"]) + ends - pd.Timedelta(minutes=30)
    if not (ts.dt.to_period("M") == period).all():
        raise ValueError("Unexpected OCCTO month")
    return df.assign(ts=ts), hashlib.sha256(path.read_bytes()).hexdigest()


def build_limits(times, folder):
    """Match the original edge order and all monitored AC fences."""
    # Reindex against the actual complete calendar, never fill missing limits.
    folder.mkdir(parents=True, exist_ok=True)
    months = times.to_period("M").unique()
    sources = [limits_for_month(period, folder) for period in months]
    rows = pd.concat([s[0] for s in sources], ignore_index=True)
    names = [
        "北海道・本州間電力連系設備",
        "相馬双葉幹線",
        "周波数変換設備",
        "南福光連系所・南福光変電所の連系設備",
        "三重東近江線",
        "越前嶺南線",
        "関西-中国（東）",
        "阿南紀北直流幹線",
        "本四連系線",
        "関門連系線",
        "中部フェンス",
        "北陸フェンス",
        "関西フェンス",
        "関西-中国（西）",
    ]
    if not set(rows["連系線名"]).issubset(names) or not rows.ts.isin(times).all():
        raise ValueError("Unexpected OCCTO schema or timestamp")
    grid = np.stack(
        [
            rows.pivot(index="ts", columns="連系線名", values=column)
            .reindex(index=times, columns=names)
            .to_numpy(float)
            for column in ["順方向運用容量(MW)", "逆方向運用容量(MW)"]
        ],
        axis=2,
    )
    if np.nanmin(grid) < 0 or np.nanmax(grid) > 50000:
        raise ValueError("Invalid capacity value")
    return grid, {str(p): s[1] for p, s in zip(months, sources)}


def packed(flows, shares, origins, correction, counts):
    """Compress derived results for lazy loading by the daily and typical-day UI."""
    # Quantization is applied only after computation, never to the feasibility checks.
    payload = {
        "f": np.round(flows, 2).tolist(),
        "x": np.rint(shares * 100000).astype(int).tolist(),
        "o": np.rint(origins * 100000).astype(int).tolist(),
        "adjust": np.round(correction, 3).tolist(),
        "n": counts.tolist(),
    }
    return gzip.compress(encode(payload), compresslevel=6, mtime=0)


def build(data, times, calendar, folder, key, period, origin):
    """Build trial results in memory and publish the new manifest last."""
    # Reuse the production proportional-sharing routine for every 30-minute slot.
    limits, hashes = build_limits(times, origin)
    request = {**data, "limits": limits}
    system = matrices(request)
    base, trial, _, matched, _ = bounded(request, system)
    errors = violation(trial, system)
    if errors.max() > 1e-5:
        raise ValueError("Unresolved capacity error")
    gen = data["g"]
    demand = data["d"]
    loads = data["load"]
    x, _ = trace(gen, trial)
    x0, _ = trace(gen, base)
    o, _ = trace(gen.sum(2)[:, :, None] * np.eye(9), trial)
    for result in [x, o]:
        np.testing.assert_allclose(result.sum(2), 1, atol=1e-9)
    change = np.abs((trial - base) @ data["B"].T).max(1)
    daytype = np.repeat([day["daytype"] for day in calendar], 48)
    cells = np.asarray(
        (times.month - 1) * 96 + daytype * 48 + times.hour * 2 + times.minute // 30
    )
    counts = np.bincount(cells, minlength=1152)
    if counts.min() == 0:
        raise ValueError("Empty typical-day group")

    def total(values):
        """Aggregate slots into calendar month, day type and half-hour cells."""
        # Each group is indexed with the same convention as aggregate.py.
        out = np.zeros((1152,) + values.shape[1:])
        np.add.at(out, cells, values)
        return out

    grouped_load = total(loads)[:, :, None]
    typ = packed(
        total(trial) / counts[:, None],
        total(x * loads[:, :, None]) / grouped_load,
        total(o * loads[:, :, None]) / grouped_load,
        total((~matched).astype(int)),
        counts,
    )
    files = {"typ.bin": typ}
    monthly = times.to_period("M")
    for month in monthly.unique():
        sub = monthly == month
        files[f"{month}.bin"] = packed(
            trial[sub], x[sub], o[sub], change[sub], matched[sub].astype(int)
        )

    def metrics(mask):
        """Keep the area-demand and flat-load CFE denominators distinct."""
        # Store full-precision weighted fuel shares so UI emission factors remain editable.
        weight = demand[mask]
        return (
            {
                label: {
                    "share": (
                        (values[mask] * weight[:, :, None]).sum(0)
                        / weight.sum(0)[:, None]
                    ).tolist(),
                    "flat": (values[mask, :, :6].sum(2).mean(0) * 100).tolist(),
                }
                for label, values in [("capw", x0), ("bounded", x)]
            }
            if weight.size
            else None
        )

    summary = {
        "period": period,
        "slots": len(times),
        "matched": int(matched.sum()),
        "adjusted": int((~matched).sum()),
        "unbalanced_raw": int((data["p"].sum(1) != 0).sum()),
        "max_extra_MW": float(change.max()),
        "max_bound_error_MW": float(errors.max()),
        "source_sha256": hashes,
        "method": "OCCTO 04 / JST / MW / min squared net correction then capw / both east-west limits",
        "base_over_count": (violation(base, system) > 1e-6).sum(0).tolist(),
        "monitors": [
            "01-02",
            "02-03",
            "03-04",
            "04-05 (incl. radial)",
            "04-06",
            "05-06",
            "06-07",
            "06-08",
            "07-08",
            "07-09",
            "04-out",
            "05-in",
            "06-in",
        ],
        "active_slots": np.isfinite(system[1]).sum(0).tolist(),
    }
    manifest = {
        "key": key,
        "start": str(times[0].date()),
        "end": str(times[-1].date()),
        "summary": summary,
        "year": metrics(np.ones(len(times), dtype=bool)),
        "matched": metrics(matched),
        "files": {
            name: hashlib.sha256(blob).hexdigest() for name, blob in files.items()
        },
    }
    folder.mkdir(exist_ok=True, parents=True)
    for name, blob in files.items():
        (folder / name).write_bytes(blob)
    (folder / "index.json").write_bytes(encode(manifest))
    return manifest


def main():
    """Refresh once per changed final window and report coverage to validation.json."""
    # An incomplete refresh must not advertise outdated results as current.
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("work/occto"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    folder = root / "docs/data/capacity"
    validation = root / "work/validation.json"
    qa = json.loads(validation.read_text())
    if qa.pop("V8_capacity", None) is not None:
        validation.write_text(json.dumps(qa, indent=1, ensure_ascii=False))
    with np.load(root / "work/trace.npz") as source:
        times = pd.DatetimeIndex(source["ts"].astype("datetime64[m]"))
        period = source["window"].tolist()
        data = {
            "B": incidence(),
            "weights": np.array([line[4] for line in LINES]),
            "t": times.values,
            "p": -source["net_imp"].astype(float),
            "g": source["G"].astype(float),
            "d": source["demand"].astype(float),
            "load": source["load"].astype(float),
        }
    index = json.loads((root / "docs/data/daily/index.json").read_text())

    def day_info(date):
        """Retain only fields required for coverage checks and calendar bins."""
        # Avoid retaining all 365 daily payloads in memory.
        day = json.loads((root / f"docs/data/daily/{date}.json").read_text())
        return {k: day[k] for k in ("date", "status", "daytype")}

    days = [
        day_info(d["date"])
        for d in index["dates"]
        if str(times[0].date()) <= d["date"] <= str(times[-1].date())
    ]
    if [r["date"] for r in days] != times[::48].strftime("%Y-%m-%d").tolist() or any(
        r["status"] != "final" for r in days
    ):
        raise ValueError("Only fully final windows can be published")
    digest = hashlib.sha256()
    for name in ["capacity.py", "flow_bounds.py", "trace.py"]:
        digest.update((root / "pipeline" / name).read_bytes())
    for array in data.values():
        digest.update(
            (
                array.astype("datetime64[m]") if array.dtype.kind == "M" else array
            ).tobytes()
        )
    digest.update(bytes(r["daytype"] for r in days))
    key = digest.hexdigest()
    cached = folder / "index.json"
    prior = json.loads(cached.read_text()) if cached.exists() else {}
    if (
        not args.refresh
        and prior.get("key") == key
        and all(
            (folder / n).exists()
            and hashlib.sha256((folder / n).read_bytes()).hexdigest() == sha
            for n, sha in prior["files"].items()
        )
    ):
        manifest = prior
    else:
        manifest = build(data, times, days, folder, key, period, args.source)
    qa["V8_capacity"] = {"key": key, **manifest["summary"]}
    validation.write_text(json.dumps(qa, indent=1, ensure_ascii=False))
    print("OCCTO capacity comparison:", period, qa["V8_capacity"]["matched"], "matched")


if __name__ == "__main__":
    main()
