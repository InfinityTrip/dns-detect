"""Save and load tables. Uses DuckDB when installed, CSV files otherwise."""
import pandas as pd

from .config import DATA_PROC, DB_PATH

try:
    import duckdb
except ImportError:  # pragma: no cover
    duckdb = None


def save_table(df: pd.DataFrame, name: str) -> None:
    DATA_PROC.mkdir(parents=True, exist_ok=True)
    if duckdb is None:
        df.to_csv(DATA_PROC / f"{name}.csv", index=False)
        return
    with duckdb.connect(str(DB_PATH)) as con:
        con.register("df_view", df)
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM df_view")


def load_table(name: str) -> pd.DataFrame:
    if duckdb is None:
        return pd.read_csv(DATA_PROC / f"{name}.csv")
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        return con.execute(f"SELECT * FROM {name}").df()


def has_table(name: str) -> bool:
    if duckdb is None:
        return (DATA_PROC / f"{name}.csv").exists()
    if not DB_PATH.exists():
        return False
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        rows = con.execute(
            "SELECT 1 FROM information_schema.tables WHERE table_name = ?", [name]
        ).fetchall()
    return bool(rows)
