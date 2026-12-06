#!/usr/bin/env bash
# Save data/gas.db to the "gas-data" branch as one commit replacing the last. Refuses to save a damaged
# database or one with fewer checks than it started with. Never touches the mortgage bot's "data" branch.
set -euo pipefail
REMOTE_URL="$1"
BEFORE="${2:-0}"
python3 - "$BEFORE" <<'PY'
import sqlite3, sys
c = sqlite3.connect("data/gas.db")
ok = c.execute("PRAGMA integrity_check").fetchone()[0]
if ok != "ok":
    raise SystemExit(f"Not saving: the gas database failed its integrity check ({ok}).")
n = c.execute("SELECT COUNT(*) FROM checks").fetchone()[0]
c.close()
if n < int(sys.argv[1] or 0):
    raise SystemExit(f"Not saving: {n} checks now, {sys.argv[1]} when restored.")
print(f"Saving gas database: {n} checks.")
PY
work="$(mktemp -d)"
cp data/gas.db "$work/gas.db"
cd "$work"
git init -q
git checkout -q -b gas-data
git add gas.db
git -c user.name="gas-paper-bot" -c user.email="gas-paper-bot@users.noreply.github.com" \
    commit -q -m "gas.db after the check at $(date -u +%Y-%m-%dT%H:%MZ)"
git push -q -f "$REMOTE_URL" gas-data
echo "Saved to the gas-data branch."
