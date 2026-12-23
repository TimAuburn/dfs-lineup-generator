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
The app then reads and writes `slates`, `player_performance`,
`contest_standings`, and `monitored_contests` in that database. `postgres://`
URLs are accepted. Remote hosts use `sslmode=require` when the URL does not
already set it.

```toml
DATABASE_URL = "postgresql://USER:PASSWORD@HOST/DB?sslmode=require"
```

When `DATABASE_URL` is unset, the app keeps using local SQLite at
`data/dfs_tracker.db`. The Community Cloud filesystem is ephemeral, so that
file is temporary unless Postgres is configured.

On the local Windows PC, `scripts/sync_contests.py` and
`scripts/harvest_contests.py` always write `data/dfs_tracker.db` first. When
`DATABASE_URL` is set they also upsert the same rows to Postgres. A Postgres
failure is logged without the connection string, and the local SQLite save is
kept.

Copy an existing local archive into Neon with:

```bash
python scripts/migrate_sqlite_to_postgres.py
```

The script is idempotent. Pass `--sqlite-path` or `--db-path` to read a
different SQLite file.

Free-tier apps sleep after 12 hours without traffic. The next visit starts
the app again.

A 150-lineup Classic GPP run can take 8-10+ minutes. Leave the browser tab
open until it finishes.
