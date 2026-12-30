
import sqlite3
import hashlib
import secrets

DB_NAME = "users.db"


def initialize_db():

    conn = sqlite3.connect(DB_NAME)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def hash_password(password, salt):

    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        bytes.fromhex(salt),
        310000
    ).hex()


def signup(username, password):

    username = username.strip().lower()

    if len(username) < 3:
        return False, "Username must contain at least 3 characters."

    if len(password) < 8:
        return False, "Password must contain at least 8 characters."

    salt = secrets.token_hex(16)
    password_hash = hash_password(password, salt)

    try:

        conn = sqlite3.connect(DB_NAME)

        conn.execute(
            "INSERT INTO users (username, password_hash, salt) VALUES (?, ?, ?)",
            (username, password_hash, salt)
        )

        conn.commit()
        conn.close()

        return True, "Account created successfully! Please login."

    except sqlite3.IntegrityError:

        return False, "Username already exists."

    except sqlite3.Error:

        return False, "Database error. Please try again."


def login(username, password):

    username = username.strip().lower()

    conn = sqlite3.connect(DB_NAME)

    user = conn.execute(
        "SELECT password_hash, salt FROM users WHERE username = ?",
        (username,)
    ).fetchone()

    conn.close()

    if not user:
        return False, "Invalid username or password."

    stored_hash, salt = user

    entered_hash = hash_password(password, salt)

    if secrets.compare_digest(stored_hash, entered_hash):

        return True, username

    return False, "Invalid username or password."


initialize_db()
