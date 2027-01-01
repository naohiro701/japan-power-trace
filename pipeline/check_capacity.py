"""Check all exported slots, hashes and demand-weighted public metrics."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    """Validate the optional comparison directly from the published site tree."""
    # Read payloads in the exact order used by the browser.
    root = Path(__file__).resolve().parents[1] / "docs/data"
    folder = root / "capacity"
    index = json.loads((folder / "index.json").read_text())
    validation = json.loads((root / "validation.json").read_text())
    assert validation["V8_capacity"] == {"key": index["key"], **index["summary"]}
    calendar = pd.date_range(index["start"], index["end"], freq="D")
    available = {
        r["date"]
        for r in json.loads((root / "daily/index.json").read_text())["dates"]
        if r["status"] == "final"
    }
    assert set(calendar.strftime("%Y-%m-%d")) <= available
    records = []
    for label in [str(p) for p in calendar.to_period("M").unique()] + ["typ"]:
        name = label + ".bin"
        blob = (folder / name).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == index["files"][name]
        values = json.loads(gzip.decompress(blob))
        count = (
            1152 if label == "typ" else pd.Period(label, freq="M").days_in_month * 48
        )
        assert np.shape(values["f"]) == (count, 10)
        assert len(values["n"]) == len(values["adjust"]) == count
        for kind, n in [("x", 12), ("o", 9)]:
            shares = np.asarray(values[kind])
            assert shares.shape == (count, 9, n) and shares.min() >= 0
            assert np.abs(shares.sum(2) - 100000).max() <= n / 2
        if label == "typ":
            assert sum(values["n"]) == index["summary"]["slots"]
            assert sum(values["adjust"]) == index["summary"]["adjusted"]
        else:
            records.append(values)
    matched = np.concatenate([v["n"] for v in records]).astype(bool)
    assert matched.sum() == index["summary"]["matched"]
    loads = []
    for date in calendar.strftime("%Y-%m-%d"):
        day = json.loads((root / "daily" / (date + ".json")).read_text())
        loads.append(np.array([day["A"][f"{i:02d}"]["dem"] for i in range(1, 10)]).T)
    d = np.concatenate(loads)
    mix = np.concatenate([v["x"] for v in records]) / 1e5
    for key, mask in [("year", np.ones(len(d), dtype=bool)), ("matched", matched)]:
        if not mask.any():
            assert index[key] is None
            continue
        result = index[key]["bounded"]
        np.testing.assert_allclose(
            result["share"],
            (d[mask, :, None] * mix[mask]).sum(0) / d[mask].sum(0)[:, None],
            atol=5.1e-6,
            rtol=0,
        )
        np.testing.assert_allclose(
            result["flat"], mix[mask, :, :6].sum(2).mean(0) * 100, atol=0.0031, rtol=0
        )
    print(len(d), "slots and 1152 typical cells verified")


if __name__ == "__main__":
    main()
