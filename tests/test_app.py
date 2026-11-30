"""Kiểm thử CSDL, lớp phục vụ gợi ý và giao diện web (chạy không cần trình duyệt)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from movierec.data import build_dataset
from movierec.db import Database
from movierec.service import RecommenderService


@pytest.fixture(scope="module")
def service(fake_ml1m, tmp_path_factory):
    svc = RecommenderService.build(build_dataset(fake_ml1m),
                                   {"ImplicitALS": {"factors": 8, "alpha": 1.0, "min_rating": 4.0, "iters": 5},
                                    "ItemKNN": {"k": 20, "shrink": 0.0}})
    path = tmp_path_factory.mktemp("art") / "service.pkl"
    svc.save(path)
    svc = RecommenderService.load(path)
    # Dữ liệu giả chỉ có 120 phim và tín hiệu sở thích yếu hơn nhiều so với MovieLens, nên trọng số độ phổ biến 120/n
    # (chọn trên MovieLens) sẽ lấn át; hạ xuống để các test kiểm tra được phần cá nhân hóa.
    svc.pop_c = 1.0
    return svc, path


def test_service_modes(service):
    """Mặc định: công thức trộn cho mọi người (kể cả nhiều phim thích); mode="two_stage": kiến trúc hai tầng."""
    svc, _ = service
    assert svc.ranker is not None
    group = lambda item: (item + 1) % 4
    liked = dict(list({i: 5 for i in range(len(svc.movies)) if group(i) == 2}.items())[:8])
    for mode in ("blend", "two_stage"):
        recs = svc.recommend(liked, k=10, mode=mode)
        assert recs and all(r["method"] == mode for r in recs)
        assert all(r["item"] not in liked for r in recs)
        assert np.mean([group(r["item"]) == 2 for r in recs]) >= 0.8
        assert all(1 <= len(r["why"]) <= 4 for r in recs)
    assert not any("why" in r for r in svc.recommend({}, k=5))  # chưa thích phim nào: không có giải thích


def test_blend_explanation_is_exact(service):
    """Công thức trộn: các thành phần trong "Vì sao?" cộng lại đúng bằng điểm; trọng số phổ biến = POP_C * n^-POP_P."""
    from movierec.service import POP_C, POP_P, RecommenderService, _z

    svc, path = service
    liked = list(range(0, 24, 4))
    als = svc.Y @ svc._fold_in(liked)
    knn = svc.sim[liked].toarray()
    score = svc._blend_score(liked, [], als, knn)
    parts = svc._blend_parts(liked, [], als, knn)
    assert np.allclose(parts["pop"], svc.pop_c * len(liked) ** -svc.pop_p * _z(np.log1p(svc.pop)))
    web = RecommenderService.load(path)
    assert (web.pop_c, web.pop_p) == (POP_C, POP_P) == (120, 1.0) and web.pop_weight(5) == 24
    for j, factors in zip(range(5), svc._explain_blend(list(range(5)), liked, [], als, knn)):
        assert len(factors) == 4 and abs(sum(v for _, v in factors) - score[j]) < 1e-4


def test_shap_contributions_add_up_to_ranker_score(service):
    """Tổng giá trị SHAP theo nhóm (kể cả 'base') phải bằng đúng điểm của bộ xếp hạng."""
    from movierec.ranker import grouped_contributions

    svc, _ = service
    liked = {i: 5 for i in range(8)}
    als = svc.Y @ svc._fold_in(list(liked))
    score, items, X = svc._rank_two_stage(liked, list(liked), als)
    contrib = grouped_contributions(svc.ranker["booster"], X)
    assert np.allclose(contrib.sum(axis=1).to_numpy(), score[items], atol=1e-4)


def test_service_diversity_option(service):
    svc, _ = service
    liked = {i: 5 for i in range(8)}
    base, div = svc.recommend(liked, k=8), svc.recommend(liked, k=8, diversity=0.4)
    assert len(div) == 8 and div[0]["item"] == base[0]["item"]
    assert all(r["item"] not in liked for r in div)


def test_database_accounts_and_ratings(tmp_path):
    db = Database(tmp_path / "app.db")
    uid = db.register("phu", "matkhau")
    assert db.login("phu", "matkhau") == uid and db.login("phu", "sai") is None
    assert db.get_style(uid) == ""
    db.set_style(uid, "Sát gu nhất")
    assert db.get_style(uid) == "Sát gu nhất"  # kiểu gợi ý lưu theo tài khoản, còn sau khi tải lại trang
    with pytest.raises(ValueError):
        db.register("phu", "khac12")  # trùng tên
    db.rate(uid, 3, 5); db.rate(uid, 3, 2); db.rate(uid, 7, 4)
    assert db.ratings(uid) == {7: 4, 3: 2} or db.ratings(uid) == {3: 2, 7: 4}
    db.rate(uid, 3, None)
    assert db.ratings(uid) == {7: 4}
    db.set_genres(uid, ["Drama", "Sci-Fi"])
    assert db.get_genres(uid) == ["Drama", "Sci-Fi"]


def test_service_personalizes_for_new_user(service):
    svc, _ = service
    # Dữ liệu giả: phim có movie_id % 4 == g thuộc nhóm g. Chỉ số item = movie_id - 1.
    group = lambda item: (item + 1) % 4
    liked = {i: 5 for i in range(len(svc.movies)) if group(i) == 1}
    liked = dict(list(liked.items())[:6])
    recs = svc.recommend(liked, k=10)
    assert all(r["item"] not in liked for r in recs)  # không gợi ý lại phim đã chấm
    assert np.mean([group(r["item"]) == 1 for r in recs]) >= 0.8  # đúng nhóm sở thích
    assert recs[0]["reason"].startswith(("Người thích", "Hay được xem cùng", "Nội dung gần với", "Hợp thể loại"))
    assert len(svc.recommend({}, k=5)) == 5  # người chưa chấm gì vẫn có gợi ý
    cold = svc.recommend({}, ["Drama"], k=5)  # cold-start theo thể loại
    assert all("Drama" in r["genres"] for r in cold)
    assert all(r["reason"] == "Hợp thể loại bạn chọn: Chính kịch" for r in cold)
    top = svc.recommend({}, k=1)[0]
    assert top["reason"].startswith("Hạng 1/")  # lý do phổ biến có số liệu
    assert svc.search("movie 12")[0]["title"].lower().startswith("movie 12")
    assert all(s["item"] != 0 for s in svc.similar(0))


def test_web_register_rate_and_recommend(service, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    _, artifact = service
    monkeypatch.setenv("MOVIEREC_DB", str(tmp_path / "web.db"))
    monkeypatch.setenv("MOVIEREC_ARTIFACT", str(artifact))
    at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"), default_timeout=30).run()
    assert not at.exception and at.title[0].value.endswith("MovieRec")

    at.text_input(key="reg_user").set_value("tester")
    at.text_input(key="reg_pw").set_value("123456")
    at.button(key="reg_btn").click().run()
    assert not at.exception and at.title[0].value == "Gợi ý cho bạn"
    assert [t.label for t in at.tabs] == ["⭐ Phim dành cho bạn", "🎞️ Chấm thêm phim"]  # người mới: có tab chấm phim

    rec_before = [f.key for f in at.feedback if f.key.startswith("rec_")]
    onboarding = [f for f in at.feedback if f.key.startswith("onb_")]
    assert len(onboarding) == 18 and len(rec_before) == 18
    first = onboarding[0].key.split("_")[1]
    onboarding[0].set_value(4).run()  # bấm ngôi sao thứ 5 của phim đầu tiên
    assert not at.exception
    db = Database(tmp_path / "web.db")
    assert db.ratings(1) == {int(first): 5}  # đã lưu 5 sao vào SQLite
    still = [f for f in at.feedback if f.key == f"onb_{first}"]  # phim vừa chấm vẫn nằm tại chỗ, hiện số sao
    assert len(still) == 1 and still[0].value == 4
    assert any(f"Đã lưu 5★" in t.value for t in at.toast)  # có xác nhận đã lưu
    assert f"rec_{first}" not in [f.key for f in at.feedback if f.key.startswith("rec_")]
    # sau lần chấm: có câu tóm tắt thay đổi của danh sách gợi ý và dòng mô hình đang dùng
    assert any("Sau lần chấm vừa rồi" in i.value for i in at.info)
    assert any(e.label.startswith("🧠 Mô hình:") for e in at.expander)
    # mới thích đúng 1 phim: kiểu mặc định tạm dùng công thức trộn 120/n, có dòng giải thích
    assert any("Bạn mới thích 1 phim" in c.value for c in at.caption)
    assert any(e.label.startswith("🧠 Mô hình: Công thức trộn") for e in at.expander)
    # chấm ở tab khác (ghi thẳng vào CSDL): lần chạy sau ngôi sao hiện số sao mới, không giữ số sao cũ
    db.rate(1, int(first), 3)
    at.run()
    assert [f.value for f in at.feedback if f.key == f"onb_{first}"] == [2]
    db.rate(1, int(first), 5)
    at.run()

    at.session_state["start_page"] = "phim-cua-toi"
    at.run()
    assert at.title[0].value == "Phim của tôi"
    hist = [f for f in at.feedback if f.key.startswith("hist_")]
    assert not at.exception and len(hist) == 1 and hist[0].value == 4
    hist[0].set_value(None).run()  # bấm lại ngôi sao đang chọn: bỏ chấm
    assert not at.exception and db.ratings(1) == {}

    # trang tìm theo mô tả: chưa có chỉ mục thì hiện hướng dẫn, không báo lỗi
    monkeypatch.setenv("MOVIEREC_SEMANTIC", str(tmp_path / "khong_ton_tai.npz"))
    at2 = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"), default_timeout=30).run()
    at2.text_input(key="login_user").set_value("tester")
    at2.text_input(key="login_pw").set_value("123456")
    at2.button(key="login_btn").click().run()
    at2.session_state["start_page"] = "tim-theo-mo-ta"
    at2.run()
    assert not at2.exception and any("chưa sẵn sàng" in i.value for i in at2.info)


def test_watchlist_and_admin_queries(tmp_path):
    db = Database(tmp_path / "x.db")
    a, b = db.register("alice", "123456"), db.register("bob", "123456")
    assert db.toggle_watch(a, 7) and db.toggle_watch(a, 3) and db.watchlist(a) == [3, 7]
    assert not db.toggle_watch(a, 7) and db.watchlist(a) == [3]  # bấm lần hai: bỏ khỏi danh sách
    db.rate(a, 1, 5); db.rate(b, 1, 3); db.rate(b, 2, 4)
    st = db.stats()
    assert st["users"] == 2 and st["ratings"] == 3 and st["watchlist"] == 1 and st["active_7d"] == 2
    assert [u["n_ratings"] for u in db.users_overview()] == [1, 2]
    db.delete_user(a)
    assert db.stats()["users"] == 1 and db.watchlist(a) == [] and len(db.all_ratings()) == 2


def _open_app(service, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    _, artifact = service
    monkeypatch.setenv("MOVIEREC_DB", str(tmp_path / "web.db"))
    monkeypatch.setenv("MOVIEREC_ARTIFACT", str(artifact))
    monkeypatch.setenv("MOVIEREC_SEMANTIC", str(tmp_path / "khong_ton_tai.npz"))
    return AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"),
                             default_timeout=30).run()


def test_guest_can_browse_but_not_rate(service, tmp_path, monkeypatch):
    at = _open_app(service, tmp_path, monkeypatch)
    at.button(key="guest_btn").click().run()
    assert not at.exception and at.title[0].value == "Gợi ý cho bạn"
    assert len(at.feedback) == 0  # khách không chấm được: không có hàng sao
    assert any("Đăng nhập để chấm điểm" in c.value for c in at.caption)
    at.session_state["start_page"] = "phim-cua-toi"  # khách mở trang cần đăng nhập: có lời giải thích
    at.run()
    assert at.title[0].value == "Phim của tôi" and "cần đăng nhập" in at.info[0].value and len(at.feedback) == 0
    at.session_state["start_page"] = "tim-phim"
    at.run()
    assert at.title[0].value == "Tìm phim"
    at.text_input(key="search_q").set_value("movie 1").run()
    assert not at.exception
    assert Database(tmp_path / "web.db").stats()["users"] == 0  # không tạo tài khoản nào


def test_admin_page_only_for_admin(service, tmp_path, monkeypatch):
    at = _open_app(service, tmp_path, monkeypatch)
    at.text_input(key="reg_user").set_value("tester")
    at.text_input(key="reg_pw").set_value("123456")
    at.button(key="reg_btn").click().run()
    at.session_state["start_page"] = "quan-tri"  # người dùng thường: chỉ thấy lời giải thích, không có số liệu
    at.run()
    assert "chỉ dành cho tài khoản quản trị" in at.warning[0].value and not [m for m in at.metric if m.label == "Tài khoản"]
    at.button(key="logout_btn").click().run()
    at.run()  # AppTest: chạy lại một lần để trang đăng nhập ổn định sau khi đổi bộ điều hướng
    at.text_input(key="reg_user").set_value("admin")  # tên quản trị không tự đăng ký được trên web
    at.text_input(key="reg_pw").set_value("123456")
    at.button(key="reg_btn").click().run()
    assert "dành riêng" in at.error[0].value and Database(tmp_path / "web.db").stats()["users"] == 1
    Database(tmp_path / "web.db").register("admin", "123456")  # như scripts/create_admin.py
    at.text_input(key="login_user").set_value("admin")
    at.text_input(key="login_pw").set_value("123456")
    at.button(key="login_btn").click().run()
    at.session_state["start_page"] = "quan-tri"
    at.run()
    assert not at.exception and at.title[0].value == "Quản trị hệ thống"
    assert [m.value for m in at.metric if m.label == "Tài khoản"] == ["2"]  # hai tài khoản: tester và admin
    delete = "FormSubmitter:delete_user_form-Xóa tài khoản"
    assert at.selectbox[0].value is None  # không chọn sẵn tài khoản nào
    at.button(key=delete).click().run()  # chưa chọn tài khoản: chỉ nhắc
    assert any("Hãy chọn tài khoản" in w.value for w in at.warning)
    at.selectbox[0].set_value(1)  # id của tài khoản "tester"
    at.button(key=delete).click().run()  # chưa xác nhận: chỉ cảnh báo
    assert any("Tôi chắc chắn" in w.value for w in at.warning) and Database(tmp_path / "web.db").stats()["users"] == 2
    at.selectbox[0].set_value(1)
    at.checkbox[0].check()
    at.button(key=delete).click().run()
    assert not at.exception and Database(tmp_path / "web.db").stats()["users"] == 1
    assert any("Đã xóa tài khoản “tester”" in m.value for m in at.success)


def test_item_stats_match_ratings(service, fake_ml1m):
    """Số lượt chấm, điểm TB, tỉ lệ thích hiển thị trên thẻ phim khớp đúng dữ liệu gốc."""
    svc, _ = service
    ds = build_dataset(fake_ml1m)
    full = pd.concat([ds.train, ds.val, ds.test])
    g = full.groupby("item")["rating"].agg(["count", "mean"])
    like = full.assign(l=full["rating"] >= 4).groupby("item")["l"].mean()
    for j in g.index[:20]:
        st = svc.stats(int(j))
        assert st["n"] == g.loc[j, "count"]
        assert abs(st["mean"] - g.loc[j, "mean"]) < 1e-3
        assert abs(st["like_frac"] - like.loc[j]) < 1e-4
    assert svc.stats(int(np.argmax(svc.pop)))["rank"] == 1


def test_genres_count_in_two_stage_mode(service):
    """Đã đủ phim thích (kiến trúc hai tầng) mà chọn thể loại thì ít nhất một nửa danh sách thuộc thể loại đó."""
    import copy

    svc = copy.copy(service[0])  # dữ liệu giả chỉ có Drama|Comedy: gán "Horror" cho nhóm phim người này không thích
    group = lambda item: (item + 1) % 4
    svc.movies = svc.movies.copy()
    svc.movies["genres"] = ["Horror" if group(i) == 3 else g for i, g in enumerate(svc.movies["genres"])]
    liked = dict(list({i: 5 for i in range(len(svc.movies)) if group(i) == 1}.items())[:6])
    base = svc.recommend(liked, k=10, mode="two_stage")
    assert base[0]["method"] == "two_stage"
    target = "Horror"
    assert sum(target in r["genres"] for r in base) < 5
    recs = svc.recommend(liked, [target], k=10, mode="two_stage")
    assert sum(target in r["genres"].split("|") for r in recs) >= 5
    assert len({r["item"] for r in recs}) == 10 and not set(liked) & {r["item"] for r in recs}
    assert recs[0]["item"] == base[0]["item"]  # phim mô hình chấm cao nhất vẫn đứng đầu
    assert any(r["reason"] == "Hợp thể loại bạn chọn: Kinh dị" for r in recs)


def test_search_ignores_case_articles_and_year():
    from movierec.service import _norm_text, display_title

    assert display_title("Matrix, The (1999)") == "The Matrix (1999)"
    assert display_title("Usual Suspects, The (1995)", year=False) == "The Usual Suspects"
    assert display_title("Toy Story (1995)") == "Toy Story (1995)"
    assert _norm_text("Amélie, the MATRIX!") == ["amelie", "the", "matrix"]
    assert _norm_text("Godfather 2") == _norm_text("Godfather II") == ["godfather", "ii"]


def test_search_matches_words(service):
    svc, _ = service
    first = svc.movies["title"].iloc[11]  # dữ liệu giả: "Movie 12 (...)"
    assert svc.search(first.upper().replace("(", ""))[0]["title"] == first
    assert svc.search("zzzz khong co") == [] and svc.search_all("   ")[1] == 0


def test_reason_matches_explanation(service):
    """Dòng lý do trên thẻ phim lấy từ yếu tố SHAP dương lớn nhất, phim được nêu tên là phim đã thích."""
    from movierec.ranker import FEATURE_GROUPS

    svc, _ = service
    liked = {i: 5 for i in range(0, 40, 4)}
    recs = svc.recommend(liked, k=10, mode="two_stage")
    kind_of = {FEATURE_GROUPS[g]: k for g, k in [("als", "als"), ("knn", "knn"), ("content", "content"),
                                                  ("genre", "genre"), ("item_genre", "genre")]}
    titles = {svc.movies.iloc[i]["title"].split(" (")[0] for i in liked}
    for r in recs:
        pos = [label for label, v in r["why"] if v > 0]
        assert r["reason_kind"] == (kind_of.get(pos[0], "pop") if pos else "pop")
        if r["reason_kind"] == "als":
            assert any(t in r["reason"] for t in titles)
            assert set(r["why_src"]) == {"als", "knn", "content"}


def test_als_attribution_adds_up(service):
    """Phần đóng góp của từng phim đã thích vào điểm ALS (fold-in) cộng lại đúng bằng điểm ALS."""
    svc, _ = service
    liked = list(range(0, 24, 4))
    Yl = svc.Y[liked]
    A = svc._gram + svc.alpha * (Yl.T @ Yl)
    parts = (1.0 + svc.alpha) * svc.Y @ np.linalg.solve(A, Yl.T)
    assert np.allclose(parts.sum(axis=1), svc.Y @ svc._fold_in(liked), atol=1e-4)


def test_low_rating_does_not_pull_similar_films(service):
    """Phim giống phim bị chấm thấp hơn mọi phim đã thích thì không được gợi ý."""
    svc, _ = service
    liked = {i: 5 for i in range(0, 40, 4)}
    disliked = {i: 1 for i in range(1, 13, 4)}
    recs = svc.recommend({**liked, **disliked}, k=10)
    sim = svc.sim
    for r in recs:
        j = r["item"]
        assert sim[list(disliked), j].max() <= sim[list(liked), j].max()


def test_username_case_insensitive(tmp_path):
    """Tên đăng nhập không phân biệt chữ hoa, chữ thường: không tạo được tài khoản trùng, đăng nhập bằng chữ hoa được."""
    db = Database(tmp_path / "u.db")
    uid = db.register("Tester_1", "123456")
    with pytest.raises(ValueError, match="đã tồn tại"):
        db.register("TESTER_1", "123456")
    assert db.login("tester_1", "123456") == uid and db.login("TESTER_1", "sai000") is None


def test_dislike_rule_only_touches_nearest_neighbours():
    """Luật "không thích" chỉ bỏ phim trong topn phim giống nhất của phim bị chấm thấp và giống nó hơn phim đã thích."""
    from scipy import sparse

    from movierec.service import disliked_drop_mask

    sim = sparse.csr_matrix(np.array([[0, .9, .8, .7, .6], [.9, 0, 0, 0, 0], [.8, 0, 0, 0, 0],
                                      [.7, 0, 0, 0, 0], [.6, 0, 0, 0, 0]]))
    near_good = np.array([0, 0, .85, 0, 0])
    drop = disliked_drop_mask(sim, [0], near_good, topn=3)
    assert drop.tolist() == [False, True, False, True, False]  # phim 2 gần phim đã thích hơn; phim 4 ngoài top 3


def test_pop_c_override_is_per_call(service):
    """Lựa chọn "Kiểu gợi ý" đổi hệ số c cho riêng một lượt gợi ý, không làm đổi các lượt sau (nhiều phiên dùng chung)."""
    svc, _ = service
    ratings = {i: 5 for i in range(4)}
    before = [m["item"] for m in svc.recommend(ratings, k=8)]
    svc.recommend(ratings, k=8, pop_c=0.0)
    assert [m["item"] for m in svc.recommend(ratings, k=8)] == before and svc.pop_weight(4) == svc.pop_c / 4
