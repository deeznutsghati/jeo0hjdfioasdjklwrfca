#!/usr/bin/env bash
# Restore data/bot.db from the "data" branch. First run ever (no data branch yet): start fresh.
# Any other problem stops the run, so a real database is never replaced by an empty one.
set -euo pipefail
REMOTE="${1:-origin}"
mkdir -p data
set +e
git ls-remote --exit-code --heads "$REMOTE" data >/dev/null 2>&1
code=$?
set -e
if [ "$code" -eq 2 ]; then
  echo "No data branch yet: this is the first run, starting a fresh database."
  echo "checks_before=0" >> "${GITHUB_OUTPUT:-/dev/null}"
  exit 0
elif [ "$code" -ne 0 ]; then
  echo "Could not read the data branch (git exit code $code). Stopping so the database isn't replaced." >&2
  exit 1
fi
git fetch --quiet --depth=1 "$REMOTE" data
git show FETCH_HEAD:bot.db > data/bot.db
python3 - <<'PY'
import os, sqlite3
c = sqlite3.connect("data/bot.db")
ok = c.execute("PRAGMA integrity_check").fetchone()[0]
if ok != "ok":
    raise SystemExit(f"Restored database failed its integrity check: {ok}")
n = c.execute("SELECT COUNT(*) FROM checks").fetchone()[0]
c.close()
print(f"Restored database: {n} checks, {os.path.getsize('data/bot.db') / 1e6:.1f} MB")
with open(os.environ.get("GITHUB_OUTPUT", os.devnull), "a") as f:
    f.write(f"checks_before={n}\n")
PY
