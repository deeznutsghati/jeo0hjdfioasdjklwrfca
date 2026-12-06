#!/usr/bin/env bash
# Restore data/gas.db from the "gas-data" branch (the gas bot's own branch; the mortgage bot uses "data").
# First run ever (no gas-data branch yet): start fresh. Any other problem stops the run.
set -euo pipefail
REMOTE="${1:-origin}"
mkdir -p data
set +e
git ls-remote --exit-code --heads "$REMOTE" gas-data >/dev/null 2>&1
code=$?
set -e
if [ "$code" -eq 2 ]; then
  echo "No gas-data branch yet: first run, starting a fresh gas database."
  echo "checks_before=0" >> "${GITHUB_OUTPUT:-/dev/null}"
  exit 0
elif [ "$code" -ne 0 ]; then
  echo "Could not read the gas-data branch (git exit code $code). Stopping so the database isn't replaced." >&2
  exit 1
fi
git fetch --quiet --depth=1 "$REMOTE" gas-data
git show FETCH_HEAD:gas.db > data/gas.db
python3 - <<'PY'
import os, sqlite3
c = sqlite3.connect("data/gas.db")
ok = c.execute("PRAGMA integrity_check").fetchone()[0]
if ok != "ok":
    raise SystemExit(f"Restored gas database failed its integrity check: {ok}")
n = c.execute("SELECT COUNT(*) FROM checks").fetchone()[0]
c.close()
print(f"Restored gas database: {n} checks, {os.path.getsize('data/gas.db') / 1e6:.1f} MB")
with open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a") as f:
    f.write(f"checks_before={n}\n")
PY
