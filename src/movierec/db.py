"""Lưu tài khoản và đánh giá của người dùng web bằng SQLite (một file, không cần server)."""
from __future__ import annotations

import hashlib
import re
import secrets
import sqlite3
import threading
import time
from functools import wraps
from pathlib import Path

ITERATIONS = 600_000      # số vòng PBKDF2-SHA256 cho mật khẩu mới (khuyến nghị OWASP 2023)
OLD_ITERATIONS = 100_000  # tài khoản tạo trước đây; được băm lại với số vòng mới ở lần đăng nhập đúng kế tiếp
MIN_PASSWORD = 6
MAX_FAILS, LOCK_SECONDS = 5, 60  # sai mật khẩu 5 lần liên tiếp thì khóa đăng nhập tài khoản đó 60 giây


def _hash(password: str, salt: bytes, iterations: int = ITERATIONS) -> bytes:
    # Không lưu mật khẩu gốc: chỉ lưu kết quả băm PBKDF2 kèm salt ngẫu nhiên.
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)


class LoginLocked(Exception):
    """Đăng nhập sai quá nhiều lần; thông điệp là câu tiếng Việt để hiện cho người dùng."""


def _locked(method):
    """Mọi phiên Streamlit dùng chung một đối tượng Database (st.cache_resource), nên các thao tác được tuần tự hóa
    bằng một khóa: tránh hai luồng đan xen trong cùng một giao dịch của kết nối SQLite dùng chung."""
    @wraps(method)
    def run(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return run


class Database:
    def __init__(self, path: Path | str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._fails: dict[str, tuple[int, float]] = {}  # tên (chữ thường) -> (số lần sai liên tiếp, khóa đến lúc)
        self.conn = sqlite3.connect(str(path), check_same_thread=False, timeout=10)
        if str(path) != ":memory:":
            self.conn.execute("PRAGMA journal_mode=WAL")  # đọc không chặn ghi, an toàn hơn khi tắt đột ngột
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                salt BLOB NOT NULL,
                pw_hash BLOB NOT NULL,
                genres TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ratings (
                user_id INTEGER NOT NULL REFERENCES users(id),
                item INTEGER NOT NULL,
                rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
                rated_at REAL NOT NULL,
                PRIMARY KEY (user_id, item)
            );
            CREATE TABLE IF NOT EXISTS watchlist (
                user_id INTEGER NOT NULL REFERENCES users(id),
                item INTEGER NOT NULL,
                added_at REAL NOT NULL,
                PRIMARY KEY (user_id, item)
            );
            """
        )
        # cột thêm sau: cơ sở dữ liệu tạo từ bản cũ chưa có thì bổ sung, dữ liệu cũ giữ nguyên
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(users)")}
        for col in ("diversity", "style"):
            if col not in cols:
                with self.conn:
                    self.conn.execute(f"ALTER TABLE users ADD COLUMN {col} TEXT NOT NULL DEFAULT ''")
        for col, default in (("iterations", OLD_ITERATIONS), ("session_ver", 0)):
            if col not in cols:
                with self.conn:
                    self.conn.execute(f"ALTER TABLE users ADD COLUMN {col} INTEGER NOT NULL DEFAULT {default}")

    @_locked
    def register(self, username: str, password: str, reserved: set[str] | frozenset[str] = frozenset()) -> int:
        """reserved: tên dành riêng (tài khoản quản trị), không cho tự đăng ký trên web; tạo bằng scripts/create_admin.py."""
        username = username.strip()
        if len(username) < 3 or len(password.strip()) < MIN_PASSWORD:
            raise ValueError(f"Tên đăng nhập cần ít nhất 3 ký tự, mật khẩu ít nhất {MIN_PASSWORD} ký tự "
                             "(không tính khoảng trắng).")
        if len(username) > 30 or not re.fullmatch(r"[\w.]+", username):
            raise ValueError("Tên đăng nhập chỉ gồm chữ, số, dấu chấm hoặc gạch dưới, tối đa 30 ký tự (không có khoảng trắng).")
        if username.lower() in {r.lower() for r in reserved}:
            raise ValueError("Tên đăng nhập này được dành riêng, hãy chọn tên khác.")
        if self.conn.execute("SELECT 1 FROM users WHERE username = ? COLLATE NOCASE", (username,)).fetchone():
            raise ValueError("Tên đăng nhập đã tồn tại.")  # không phân biệt chữ hoa, chữ thường
        salt = secrets.token_bytes(16)
        try:
            with self.conn:
                cur = self.conn.execute(
                    "INSERT INTO users (username, salt, pw_hash, created_at, iterations) VALUES (?, ?, ?, ?, ?)",
                    (username, salt, _hash(password, salt), time.time(), ITERATIONS),
                )
        except sqlite3.IntegrityError:
            raise ValueError("Tên đăng nhập đã tồn tại.") from None
        return int(cur.lastrowid)

    @_locked
    def login(self, username: str, password: str, now: float | None = None) -> int | None:
        """id nếu đúng, None nếu sai. Sai MAX_FAILS lần liên tiếp thì raise LoginLocked trong LOCK_SECONDS giây."""
        key, now = username.strip().lower(), now or time.time()
        fails, until = self._fails.get(key, (0, 0.0))
        if until > now:
            raise LoginLocked(f"Bạn đã nhập sai {MAX_FAILS} lần. Hãy thử lại sau {int(until - now) + 1} giây.")
        row = self.conn.execute(
            # không phân biệt chữ hoa, chữ thường; nếu dữ liệu cũ có hai tên chỉ khác hoa/thường thì ưu tiên tên khớp đúng
            "SELECT id, salt, pw_hash, iterations FROM users WHERE username = ? COLLATE NOCASE ORDER BY username = ? DESC",
            (username.strip(), username.strip())
        ).fetchone()
        if row and secrets.compare_digest(_hash(password, row[1], int(row[3])), row[2]):
            self._fails.pop(key, None)
            if int(row[3]) < ITERATIONS:  # băm lại mật khẩu cũ với số vòng mới (biết mật khẩu đúng ngay lúc này)
                salt = secrets.token_bytes(16)
                with self.conn:
                    self.conn.execute("UPDATE users SET salt = ?, pw_hash = ?, iterations = ? WHERE id = ?",
                                      (salt, _hash(password, salt), ITERATIONS, row[0]))
            return int(row[0])
        fails += 1
        self._fails[key] = (0, now + LOCK_SECONDS) if fails >= MAX_FAILS else (fails, 0.0)
        return None

    @_locked
    def user(self, user_id: int) -> tuple[str, bytes] | None:
        """(tên đăng nhập, bí mật phiên) của một tài khoản, None nếu không còn. Bí mật phiên ghép mã băm mật khẩu với
        số phiên bản phiên: đổi mật khẩu hoặc đăng xuất (revoke_sessions) đều làm mọi mã phiên cũ hết hiệu lực."""
        row = self.conn.execute("SELECT username, pw_hash, session_ver FROM users WHERE id = ?", (user_id,)).fetchone()
        return (row[0], bytes(row[1]) + f"|v{int(row[2])}".encode()) if row else None

    @_locked
    def revoke_sessions(self, user_id: int) -> None:
        """Đăng xuất: mọi mã phiên đã cấp cho tài khoản này (ở mọi trình duyệt) không dùng được nữa."""
        with self.conn:
            self.conn.execute("UPDATE users SET session_ver = session_ver + 1 WHERE id = ?", (user_id,))

    @_locked
    def set_genres(self, user_id: int, genres: list[str]) -> None:
        with self.conn:
            self.conn.execute("UPDATE users SET genres = ? WHERE id = ?", ("|".join(genres), user_id))

    @_locked
    def set_diversity(self, user_id: int, level: str) -> None:
        """Mức đa dạng thể loại người dùng chọn ở trang gợi ý ("Không", "Nhẹ", "Vừa", "Mạnh")."""
        with self.conn:
            self.conn.execute("UPDATE users SET diversity = ? WHERE id = ?", (level, user_id))

    @_locked
    def set_style(self, user_id: int, style: str) -> None:
        """Kiểu gợi ý người dùng chọn ở trang gợi ý ("Phổ biến", "Cân bằng", "Sát gu nhất")."""
        with self.conn:
            self.conn.execute("UPDATE users SET style = ? WHERE id = ?", (style, user_id))

    @_locked
    def get_style(self, user_id: int) -> str:
        row = self.conn.execute("SELECT style FROM users WHERE id = ?", (user_id,)).fetchone()
        return row[0] if row else ""

    @_locked
    def get_diversity(self, user_id: int) -> str:
        row = self.conn.execute("SELECT diversity FROM users WHERE id = ?", (user_id,)).fetchone()
        return row[0] if row else ""

    @_locked
    def get_genres(self, user_id: int) -> list[str]:
        row = self.conn.execute("SELECT genres FROM users WHERE id = ?", (user_id,)).fetchone()
        return [g for g in (row[0] if row else "").split("|") if g]

    @_locked
    def rate(self, user_id: int, item: int, rating: int | None) -> None:
        """rating=None: xóa đánh giá."""
        with self.conn:
            if rating is None:
                self.conn.execute("DELETE FROM ratings WHERE user_id = ? AND item = ?", (user_id, item))
            else:
                self.conn.execute(
                    "INSERT INTO ratings (user_id, item, rating, rated_at) VALUES (?, ?, ?, ?) "
                    "ON CONFLICT(user_id, item) DO UPDATE SET rating = excluded.rating, rated_at = excluded.rated_at",
                    (user_id, item, int(rating), time.time()),
                )

    @_locked
    def ratings(self, user_id: int) -> dict[int, int]:
        rows = self.conn.execute(
            "SELECT item, rating FROM ratings WHERE user_id = ? ORDER BY rated_at DESC", (user_id,)
        ).fetchall()
        return {int(i): int(r) for i, r in rows}

    # ---------- danh sách "muốn xem" ----------
    @_locked
    def toggle_watch(self, user_id: int, item: int) -> bool:
        """Thêm phim vào danh sách muốn xem, hoặc bỏ ra nếu đã có. Trả về True nếu phim đang ở trong danh sách."""
        with self.conn:
            if self.conn.execute("DELETE FROM watchlist WHERE user_id = ? AND item = ?", (user_id, item)).rowcount:
                return False
            self.conn.execute("INSERT INTO watchlist (user_id, item, added_at) VALUES (?, ?, ?)",
                              (user_id, item, time.time()))
            return True

    @_locked
    def watchlist(self, user_id: int) -> list[int]:
        rows = self.conn.execute("SELECT item FROM watchlist WHERE user_id = ? ORDER BY added_at DESC",
                                 (user_id,)).fetchall()
        return [int(r[0]) for r in rows]

    # ---------- quản trị ----------
    @_locked
    def stats(self) -> dict:
        """Số liệu tổng quan cho trang quản trị."""
        q = lambda sql: self.conn.execute(sql).fetchone()[0]  # noqa: E731
        week = time.time() - 7 * 24 * 3600
        return {"users": q("SELECT COUNT(*) FROM users"), "ratings": q("SELECT COUNT(*) FROM ratings"),
                "avg_rating": q("SELECT AVG(rating) FROM ratings"), "watchlist": q("SELECT COUNT(*) FROM watchlist"),
                "active_7d": self.conn.execute("SELECT COUNT(DISTINCT user_id) FROM ratings WHERE rated_at >= ?",
                                               (week,)).fetchone()[0]}

    @_locked
    def users_overview(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT u.id, u.username, u.created_at, COUNT(r.item), AVG(r.rating), MAX(r.rated_at) "
            "FROM users u LEFT JOIN ratings r ON r.user_id = u.id GROUP BY u.id ORDER BY u.id").fetchall()
        return [{"id": r[0], "username": r[1], "created_at": r[2], "n_ratings": r[3], "avg_rating": r[4],
                 "last_rated": r[5]} for r in rows]

    @_locked
    def all_ratings(self) -> list[tuple[int, int, int, float]]:
        """(user_id, item, rating, rated_at) của mọi người dùng web, để thống kê hoặc xuất ra CSV."""
        return [tuple(r) for r in self.conn.execute("SELECT user_id, item, rating, rated_at FROM ratings")]

    @_locked
    def delete_user(self, user_id: int) -> None:
        with self.conn:
            for table in ("ratings", "watchlist"):
                self.conn.execute(f"DELETE FROM {table} WHERE user_id = ?", (user_id,))
            self.conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
