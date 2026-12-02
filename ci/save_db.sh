#!/usr/bin/env bash
# Save data/bot.db to the "data" branch as a single commit that replaces the previous one,
# so the repository doesn't grow with every run. Refuses to save a damaged database or one
# with fewer checks than it started with.
set -euo pipefail
REMOTE_URL="$1"
BEFORE="${2:-0}"
python3 - "$BEFORE" <<'PY'
import sqlite3, sys
c = sqlite3.connect("data/bot.db")
ok = c.execute("PRAGMA integrity_check").fetchone()[0]
if ok != "ok":
    raise SystemExit(f"Not saving: the database failed its integrity check ({ok}).")
n = c.execute("SELECT COUNT(*) FROM checks").fetchone()[0]
c.close()
if n < int(sys.argv[1] or 0):
    raise SystemExit(f"Not saving: {n} checks now, {sys.argv[1]} when restored.")
print(f"Saving database: {n} checks.")
PY
work="$(mktemp -d)"
cp data/bot.db "$work/bot.db"
cd "$work"
git init -q
git checkout -q -b data
git add bot.db
git -c user.name="paper-bot" -c user.email="paper-bot@users.noreply.github.com" \
    commit -q -m "bot.db after the check at $(date -u +%Y-%m-%dT%H:%MZ)"
git push -q -f "$REMOTE_URL" data
echo "Saved to the data branch."
