# Streamlit Community Cloud

Deploy this repository from the TimAuburn GitHub account as one private app.
The free tier provides one private app.

## App settings

- Repository: `TimAuburn/dfs-lineup-generator`
- Branch: `main`
- Main file path: `app.py`
- Python version: 3.12

`app.py` is the Streamlit entrypoint. It is the only script that calls
`st.set_page_config`. The README and `launcher/launch_dfs.bat` both start it
with `streamlit run app.py`.

Community Cloud installs `requirements.txt`. Test-only packages are listed in
`requirements-dev.txt` and are not installed on Cloud. Do not add
`packages.txt`. `pydfs-lineup-optimizer` 3.6.1 requires `PuLP==2.4`, and that
release's Linux build includes the CBC solver binary this app uses.

No `.streamlit/config.toml` is included. Salary and contest uploads are CSV or
ZIP files, and Streamlit's default upload limit is 200 MB.

## Odds API key

In the app's **Advanced settings**, open **Secrets** and add:

```toml
ODDS_API_KEY = "..."
```

`streamlit run` copies that root-level value into the environment before the
app starts. The copy replaces a process environment value of the same name,
and a `.env` file does not override it. The sidebar caption names the source
— Streamlit secrets, the process environment, or a `.env` file — and does
not show the key.

## Contest archive

Set `DATABASE_URL` in Streamlit Secrets to a Neon Postgres connection string.
The app then reads and writes the contest archive in that database.
`postgres://` URLs are accepted. Remote hosts use `sslmode=require` when the
URL does not already set it.

Local SQLite at `data/dfs_tracker.db` keeps the full archive, including every
opponent lineup in `contest_standings`. Neon Postgres stores `slates`
(including winning score, cash cutline, and entry count),
`monitored_contests`, and `player_performance` by default. Raw
`contest_standings` rows are skipped on Postgres writes so a Free Tier
database stays well under the 512 MB storage limit. The `contest_standings`
table is still created, and Streamlit Cloud uploads still parse the standings
CSV to compute slate metadata and player results.

```toml
DATABASE_URL = "postgresql://USER:PASSWORD@HOST/DB?sslmode=require"
```

When `DATABASE_URL` is unset, the app keeps using local SQLite at
`data/dfs_tracker.db`. The Community Cloud filesystem is ephemeral, so that
file is temporary unless Postgres is configured.

The same `DATABASE_URL` secret also stores each Generate click in
`streamlit_slate_snapshots`: the exact uploaded DraftKings salary CSV and the
generated lineup JSON. A missing URL or a Neon error does not stop lineup
generation.

On the local Windows PC, `scripts/sync_contests.py` and
`scripts/harvest_contests.py` always write `data/dfs_tracker.db` first,
including full `contest_standings`. When `DATABASE_URL` is set, harvest also
upserts `slates` and `player_performance` to Postgres and skips opponent
standings. A Postgres failure is logged without the connection string, and
the local SQLite save is kept.

`scripts/sync_entry_history.py --latest-download` imports the newest
`draftkings-contest-entry-history*.csv` from the Downloads folder into
`my_contest_entries` in SQLite and, when `DATABASE_URL` is set, Neon.
`--fetch` needs `DK_COOKIE` and a working CSV URL (`DK_ENTRY_HISTORY_URL` or
`--url`). Prefer `--latest-download` when DraftKings returns 404, 401, 403,
or an HTML login page. See the README section **Entry history and ROI sync**.

Copy an existing local archive into Neon with:

```bash
python scripts/migrate_sqlite_to_postgres.py
```

By default the script migrates `slates`, `monitored_contests`,
`player_performance`, `salary_snapshots`, and `ownership_predictions`, and
prints that `contest_standings` was skipped. The
script is idempotent. Pass `--sqlite-path` or `--db-path` to read a different
SQLite file. Pass `--include-standings` only after upgrading to a paid
database that can hold every opponent lineup:

```bash
python scripts/migrate_sqlite_to_postgres.py --include-standings
```

Free-tier apps sleep after 12 hours without traffic. The next visit starts
the app again.

A 150-lineup Classic GPP run can take 8-10+ minutes. Leave the browser tab
open until it finishes.
