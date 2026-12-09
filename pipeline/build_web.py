"""Assemble the static site in docs/ (served by GitHub Pages).
docs/index.html            <- site/template.html
docs/data/{model,geo,validation,validation_prelim,manifest}.json
docs/data/daily/*.json, docs/data/market.json are written by daily.py / market.py
Files are rewritten only when their bytes change (keeps git history quiet).
"""
import json, pathlib, shutil

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORK, RAW, DOCS = ROOT / "work", ROOT / "raw", ROOT / "docs"


def put(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists() or p.read_text() != text:
        p.write_text(text); print("wrote", p.relative_to(ROOT))


def main():
    put(DOCS / "index.html", (ROOT / "site" / "template.html").read_text())
    put(DOCS / ".nojekyll", "")
    man = json.loads((RAW / "manifest.json").read_text())
    put(DOCS / "data" / "manifest.json", json.dumps({"files": {k: {"bytes": v["bytes"], "sha256": v["sha256"], "url": v["url"]}
                                                     for k, v in sorted(man.items())}}, ensure_ascii=False, separators=(",", ":")))
    for name in ["model.json", "geo.json", "validation.json", "validation_prelim.json"]:
        put(DOCS / "data" / name, (WORK / name).read_text())


if __name__ == "__main__":
    main()
