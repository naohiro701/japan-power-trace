#!/usr/bin/env bash
# Hourly update (also runs locally). Each step is deterministic given raw/.
set -euo pipefail
cd "$(dirname "$0")"
python3 pipeline/fetch.py
python3 pipeline/normalize.py
python3 pipeline/trace.py > /dev/null
python3 pipeline/aggregate.py
[ -f work/geo.json ] || python3 pipeline/plants_geo.py > /dev/null
python3 pipeline/validate.py > /dev/null
python3 pipeline/daily.py
python3 pipeline/market.py
python3 pipeline/validate_prelim.py 1 > /dev/null
python3 pipeline/capacity.py || echo "::warning::OCCTO comparison unavailable. Publishing baseline only."
python3 pipeline/build_web.py
