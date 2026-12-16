#!/usr/bin/env bash
# Generate fresh records in a new directory. Keep the distributed measurements intact.
set -euo pipefail
cd "$(dirname "$0")"
python3 -c 'import sys,numpy; sys.exit(0 if __debug__ else "Please enable Python assertions")'
mkdir -p results
out=$(mktemp -d "$PWD/results/run.XXXXXXXX")
echo "Results in $out"
cp *.py "$out/"
cd "$out"
mkdir data
for stage in e1 devrep x1 x1b x2 x2d x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13 x14 x15 x16 x17 x18 x19 x20 x21; do
  echo "$stage"
  python3 "$stage.py" > "$stage.log" 2>&1 || { tail -30 "$stage.log"; exit 1; }
done
python3 verify.py --fresh
