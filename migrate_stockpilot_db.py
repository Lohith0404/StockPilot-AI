import sqlite3
import shutil
from pathlib import Path
from datetime import datetime

DB = Path("stockpilot.db")

if not DB.exists():
    raise SystemExit("ERROR: stockpilot.db was not found.")

# Create a fresh backup before changing anything.
backup = Path(
    "stockpilot_backup_" +
    datetime.now().strftime("%Y%m%d_%H%M%S") + ".db"
)
shutil.copy2(DB, backup)
print("Backup created:", backup)

conn = sqlite3.connect(DB)
conn.row_factory = sqlite3.Row

def columns(table):
    return {
        row["name"]
        for row in conn.execute(
            f'PRAGMA table_info("{table}")'
        )
    }

try:
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute("BEGIN IMMEDIATE")

    # --------------------------------------------------
    # 1. MIGRATE USERS AND PRESERVE PASSWORDS
    # --------------------------------------------------
        # --------------------------------------------------
    # 1. MIGRATE USERS AND PRESERVE PASSWORDS
    # --------------------------------------------------

    user_cols = columns("users")

    if "id" not in user_cols:
        old_users = conn.execute("""
            SELECT rowid, username, salt, password_hash,
                   cash, created_at
            FROM users
            ORDER BY rowid
        """).fetchall()

        conn.execute("""
            CREATE TABLE users_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                cash REAL DEFAULT 1000000
            )
        """)

        for user in old_users:
            stored_hash = user["password_hash"]

            if "$" not in stored_hash:
                stored_hash = user["salt"] + "$" + stored_hash

            conn.execute("""
                INSERT INTO users_new
                    (id, username, password_hash, created_at, cash)
                VALUES (?, ?, ?, ?, ?)
            """, (
                user["rowid"],
                user["username"],
                stored_hash,
                user["created_at"] or datetime.now().isoformat(
                    timespec="seconds"
                ),
                user["cash"]
            ))

        conn.execute("DROP TABLE users")
        conn.execute("ALTER TABLE users_new RENAME TO users")
    # --------------------------------------------------
    # 2. CREATE / PRESERVE WALLETS
    # --------------------------------------------------
    conn.execute("""
        CREATE TABLE IF NOT EXISTS wallets (
            user_id INTEGER PRIMARY KEY,
            balance REAL NOT NULL DEFAULT 1000000,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)

    wallet_cols = columns("wallets")

    if "updated_at" not in wallet_cols:
        conn.execute("""
            ALTER TABLE wallets
            ADD COLUMN updated_at TEXT NOT NULL DEFAULT ''
        """)

    users = conn.execute("""
        SELECT id, username, cash
        FROM users
    """).fetchall()

    for user in users:
        conn.execute("""
            INSERT OR IGNORE INTO wallets
                (user_id, balance, updated_at)
            VALUES (?, ?, ?)
        """, (
            user["id"],
            user["cash"] if user["cash"] is not None else 1000000,
            datetime.now().isoformat(timespec="seconds")
        ))

    # --------------------------------------------------
    # 3. MIGRATE HOLDINGS
    # --------------------------------------------------
    holding_cols = columns("holdings")

    if "user_id" not in holding_cols:
        old_holdings = conn.execute("""
            SELECT username, symbol, quantity, avg_price,
                   stop_loss, target_price
            FROM holdings
        """).fetchall()

        conn.execute("""
            CREATE TABLE holdings_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                quantity REAL NOT NULL DEFAULT 0,
                average_price REAL NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                stop_loss REAL,
                target_price REAL,
                UNIQUE(user_id, symbol),
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)

        for item in old_holdings:
            user = conn.execute(
                "SELECT id FROM users WHERE username = ?",
                (item["username"],)
            ).fetchone()

            if user:
                conn.execute("""
                    INSERT OR REPLACE INTO holdings_new
                    (user_id, symbol, quantity, average_price,
                     updated_at, stop_loss, target_price)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    user["id"],
                    item["symbol"],
                    item["quantity"],
                    item["avg_price"],
                    datetime.now().isoformat(timespec="seconds"),
                    item["stop_loss"],
                    item["target_price"]
                ))

        conn.execute("DROP TABLE holdings")
        conn.execute("ALTER TABLE holdings_new RENAME TO holdings")

    # --------------------------------------------------
    # 4. MIGRATE WATCHLIST
    # --------------------------------------------------
    watch_cols = columns("watchlist")

    if "user_id" not in watch_cols:
        old_watchlist = conn.execute("""
            SELECT username, symbol
            FROM watchlist
        """).fetchall()

        conn.execute("""
            CREATE TABLE watchlist_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                added_at TEXT NOT NULL,
                UNIQUE(user_id, symbol),
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        """)

        for item in old_watchlist:
            user = conn.execute(
                "SELECT id FROM users WHERE username = ?",
                (item["username"],)
            ).fetchone()

            if user:
                conn.execute("""
                    INSERT OR IGNORE INTO watchlist_new
                        (user_id, symbol, added_at)
                    VALUES (?, ?, ?)
                """, (
                    user["id"],
                    item["symbol"],
                    datetime.now().isoformat(timespec="seconds")
                ))

        conn.execute("DROP TABLE watchlist")
        conn.execute("ALTER TABLE watchlist_new RENAME TO watchlist")

    # --------------------------------------------------
    # 5. PRESERVE AND LINK TRANSACTIONS
    # --------------------------------------------------
    if "transactions" in {
        row["name"] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }:
        transaction_cols = columns("transactions")

        if "user_id" not in transaction_cols:
            conn.execute("""
                ALTER TABLE transactions
                ADD COLUMN user_id INTEGER
            """)

        conn.execute("""
            UPDATE transactions
            SET user_id = (
                SELECT users.id
                FROM users
                WHERE users.username = transactions.username
            )
            WHERE user_id IS NULL
        """)

    # --------------------------------------------------
    # 6. MIGRATE PRICE ALERT COLUMN NAMES
    # --------------------------------------------------
    if "price_alerts" in {
        row["name"] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }:
        alert_cols = columns("price_alerts")

        if "alert_type" not in alert_cols:
            conn.execute("""
                ALTER TABLE price_alerts
                ADD COLUMN alert_type TEXT NOT NULL DEFAULT 'ABOVE'
            """)

            if "direction" in alert_cols:
                conn.execute("""
                    UPDATE price_alerts
                    SET alert_type = direction
                """)

        if "active" not in alert_cols:
            conn.execute("""
                ALTER TABLE price_alerts
                ADD COLUMN active INTEGER NOT NULL DEFAULT 1
            """)

            if "is_active" in alert_cols:
                conn.execute("""
                    UPDATE price_alerts
                    SET active = is_active
                """)

    # --------------------------------------------------
    # 7. ENSURE APP SETTINGS TABLE
    # --------------------------------------------------
    conn.execute("""
        CREATE TABLE IF NOT EXISTS app_settings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            setting_key TEXT NOT NULL,
            setting_value TEXT,
            UNIQUE(user_id, setting_key),
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    """)

    # --------------------------------------------------
    # 8. CREATE INDEXES AFTER MIGRATION
    # --------------------------------------------------
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_trades_user
        ON trades(user_id)
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_trades_time
        ON trades(trade_time)
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_holdings_user
        ON holdings(user_id)
    """)

    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_watchlist_user
        ON watchlist(user_id)
    """)

    conn.commit()
    print("\nSUCCESS: Database migration completed.")

    print("\nMigrated accounts:")
    for user in conn.execute(
        "SELECT id, username FROM users"
    ):
        print("ID:", user["id"], "| Username:", user["username"])

    print("\nHoldings:", conn.execute(
        "SELECT COUNT(*) FROM holdings"
    ).fetchone()[0])

    print("Watchlist:", conn.execute(
        "SELECT COUNT(*) FROM watchlist"
    ).fetchone()[0])

    print("Transactions:", conn.execute(
        "SELECT COUNT(*) FROM transactions"
    ).fetchone()[0])

except Exception:
    conn.rollback()
    print("\nMIGRATION FAILED. Original database changes were rolled back.")
    raise

finally:
    conn.close()
