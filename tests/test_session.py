"""Mã phiên giữ đăng nhập khi tải lại trang."""
from movierec import session as sess
from movierec.db import Database

import pytest

KEY = b"k" * 32


def test_token_roundtrip_and_tampering():
    pw = {1: b"hash-1"}
    tok = sess.make_token(KEY, 1, pw[1], now=1000)
    assert sess.read_token(KEY, tok, pw.get, now=1001) == (True, 1)
    assert sess.read_token(KEY, tok.replace("1.", "2.", 1), pw.get, now=1001)[0] is False  # sửa id: chữ ký sai
    assert sess.read_token(b"x" * 32, tok, pw.get, now=1001)[0] is False                  # khóa khác
    assert sess.read_token(KEY, tok, {1: b"doi-mat-khau"}.get, now=1001)[0] is False      # đổi mật khẩu
    assert sess.read_token(KEY, tok, {}.get, now=1001)[0] is False                        # tài khoản đã xóa
    assert sess.read_token(KEY, tok, pw.get, now=1000 + sess.MAX_AGE + 1)[0] is False     # hết hạn
    for bad in (None, "", "abc", "1.x.y", "a.b.c.d"):
        assert sess.read_token(KEY, bad, pw.get)[0] is False
    guest = sess.make_token(KEY, None, now=1000)
    assert sess.read_token(KEY, guest, pw.get, now=1001) == (True, None)


def test_key_is_created_once(tmp_path):
    key = sess.load_key(tmp_path / ".session_key")
    assert len(key) == 32 and sess.load_key(tmp_path / ".session_key") == key


def test_register_validates_username_and_password(tmp_path):
    db = Database(tmp_path / "a.db")
    for name, pw in [("ab", "123456"), ("abc", "    "), ("Phú Nguyễn", "123456"), ("<b>x</b>", "123456"),
                     ("x" * 31, "123456"), ("vui😀", "123456")]:
        with pytest.raises(ValueError):
            db.register(name, pw)
    uid = db.register("phu_nguyen.2", "123456")
    assert db.user(uid)[0] == "phu_nguyen.2" and db.user(999) is None
    assert db.register("Phú", "123456")  # chữ tiếng Việt có dấu vẫn được


def test_diversity_saved_and_old_db_migrated(tmp_path):
    import sqlite3

    old = tmp_path / "old.db"  # cơ sở dữ liệu tạo từ bản cũ, chưa có cột diversity
    con = sqlite3.connect(old)
    con.execute("CREATE TABLE users (id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT UNIQUE NOT NULL, "
                "salt BLOB NOT NULL, pw_hash BLOB NOT NULL, genres TEXT NOT NULL DEFAULT '', created_at REAL NOT NULL)")
    con.execute("INSERT INTO users (username, salt, pw_hash, created_at) VALUES ('cu', x'00', x'00', 0)")
    con.commit(); con.close()
    db = Database(old)
    assert db.get_diversity(1) == ""  # tài khoản cũ còn nguyên, chưa chọn mức nào
    db.set_diversity(1, "Mạnh")
    assert Database(old).get_diversity(1) == "Mạnh"


def test_login_lockout_rehash_and_logout_revokes(tmp_path):
    """Sai mật khẩu 5 lần thì khóa 60 giây; tài khoản cũ (100.000 vòng) được băm lại; đăng xuất làm mã phiên cũ hết hiệu lực."""
    import pytest

    from movierec.db import ITERATIONS, OLD_ITERATIONS, Database, LoginLocked, _hash

    db = Database(tmp_path / "a.db")
    uid = db.register("phu", "matkhau1")
    for _ in range(5):
        assert db.login("phu", "sai", now=1000) is None
    with pytest.raises(LoginLocked):
        db.login("phu", "matkhau1", now=1010)
    assert db.login("phu", "matkhau1", now=1061) == uid
    salt = b"s" * 16  # giả lập tài khoản tạo trước đây
    with db.conn:
        db.conn.execute("UPDATE users SET salt=?, pw_hash=?, iterations=? WHERE id=?",
                        (salt, _hash("matkhau1", salt, OLD_ITERATIONS), OLD_ITERATIONS, uid))
    assert db.login("phu", "matkhau1") == uid
    assert db.conn.execute("SELECT iterations FROM users WHERE id=?", (uid,)).fetchone()[0] == ITERATIONS
    secret = db.user(uid)[1]
    tok = sess.make_token(KEY, uid, secret, now=1000)
    pw_of = lambda i: (db.user(i) or (None, None))[1]  # noqa: E731
    assert sess.read_token(KEY, tok, pw_of, now=1001) == (True, uid)
    db.revoke_sessions(uid)
    assert sess.read_token(KEY, tok, pw_of, now=1001)[0] is False
