import sqlite3

DB = "lichess_db_standard_rated_2015-12.pgn.zst"   # <- change to your actual file name

con = sqlite3.connect(DB)
cur = con.cursor()

for (name, sql) in cur.execute("SELECT name, sql FROM sqlite_master WHERE type='table'").fetchall():
    print(sql)
    print("rows:", cur.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0])
    for row in cur.execute(f"SELECT * FROM {name} LIMIT 5"):
        print(row)
    print()