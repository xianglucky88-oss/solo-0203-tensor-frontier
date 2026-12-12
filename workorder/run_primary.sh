#!/usr/bin/env bash
# Reproduce the primary work-order certification and independent re-check.
# Run from the repository root (/workspace):  bash workorder/run_primary.sh
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m compileall -q tensorfrontier workorder

echo "== self-test (rounder cross-check + all adjudication branches) =="
python3 -m workorder.cli selftest

echo "== certify primary work order =="
python3 -m workorder.cli run --spec workorder/data/workorder.json --out workorder/out

echo "== independent re-verification of written artifacts =="
python3 -m workorder.cli recheck --spec workorder/data/workorder.json --out workorder/out

echo "== branch drills (capacity / precision / both-qualified) =="
python3 -m workorder.cli run-bundle --spec workorder/data/workorder_drills.json --out workorder/out_drills
for wo in workorder_capacity:WO-DRILL-CAPACITY workorder_precision:WO-DRILL-PRECISION workorder_both_qualified:WO-DRILL-BOTH-QUALIFIED; do
  spec="${wo%%:*}"; dir="${wo##*:}"
  python3 -m workorder.cli recheck --spec "workorder/data/${spec}.json" --out "workorder/out_drills/${dir}"
done

echo "ALL WORK-ORDER CHECKS COMPLETE"
