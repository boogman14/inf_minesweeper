#!/usr/bin/env bash
# Build the GitHub Release assets from the repo root:
#   bash scripts/make_release.sh v1.0
# Writes release/<tag>/: the data and model zips, SHA256SUMS, and
# inventory.txt (size, checksum and keys of every file, for DATA.md).
set -euo pipefail

TAG=${1:-v1.0}
OUT="release/$TAG"
DATA_ZIP="inf_minesweeper_data_$TAG.zip"
MODELS_ZIP="inf_minesweeper_models_$TAG.zip"

if [ ! -f pyproject.toml ] || [ ! -d data/raw ]; then
    echo "Run this from the repo root." >&2
    exit 1
fi

rm -rf "$OUT"
mkdir -p "$OUT"

# Paths inside the zips start at data/ and results/, so unzipping at the
# repo root puts every file where the notebooks expect it.
zip -r -X -q "$OUT/$DATA_ZIP" data/raw data/processed -x '*.DS_Store'
zip -r -X -q "$OUT/$MODELS_ZIP" results/pickles -x '*.DS_Store'

(cd "$OUT" && sha256sum "$DATA_ZIP" "$MODELS_ZIP" > SHA256SUMS)

python - "$OUT/inventory.txt" <<'EOF'
import glob, hashlib, os, sys
import numpy as np

lines = []
for f in sorted(glob.glob("data/raw/**/*.npz", recursive=True)
                + glob.glob("data/processed/*.npz")):
    sha = hashlib.sha256(open(f, "rb").read()).hexdigest()
    d = np.load(f, allow_pickle=False)
    n = len(d[d.files[0]])
    lines.append(f"{f}  {os.path.getsize(f) / 1e6:.1f} MB  {n:,} rows  sha256 {sha[:16]}")
    if "game" in d.files:
        g = d["game"]
        lines.append(f"    games {len(np.unique(g)):,}, ids {g.min()} to {g.max()}")
    for k in d.files:
        a = d[k]
        nan = f"  ({np.isnan(a).sum():,} NaN)" if a.dtype.kind == "f" else ""
        lines.append(f"    {k:14s} {str(a.shape):22s} {a.dtype}{nan}")
for f in sorted(glob.glob("results/pickles/*.pkl")):
    lines.append(f"{f}  {os.path.getsize(f) / 1e6:.2f} MB")
open(sys.argv[1], "w").write("\n".join(lines) + "\n")
EOF

echo "Built $OUT:"
ls -lh "$OUT"
cat "$OUT/SHA256SUMS"