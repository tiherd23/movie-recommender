"""Lớp phục vụ gợi ý cho web: gói các mô hình đã huấn luyện và gợi ý cho người dùng MỚI.

Vấn đề: người đăng ký trên web không có trong MovieLens, nên mô hình chưa có vector cho họ.
Giải pháp (fold-in): giữ nguyên vector phim Y đã học, giải nghiệm đóng của ALS để tính
vector cho người mới từ các phim họ vừa chấm. Mất vài mili-giây, không phải huấn luyện lại,
nên gợi ý thay đổi ngay sau mỗi lần chấm điểm.
"""
from __future__ import annotations

import json
import pickle
import re
import threading
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .data import ROOT, Dataset
from .models import ContentBased, ImplicitALS, ItemKNN, Popularity
from .tmdb import IMAGE_BASE

DEFAULT_ARTIFACT = ROOT / "artifacts" / "service.pkl"
LIKE = 4  # chấm từ 4 sao trở lên được coi là "thích"
# Trọng số độ phổ biến trong công thức trộn của web: w(n) = POP_C * n^(-POP_P) với n = số phim đã thích. Ít dữ liệu thì
# dựa nhiều vào độ phổ biến, nhiều dữ liệu thì dựa vào sở thích riêng (co rút về phân phối chung). Chọn trên tập phát
# triển của thí nghiệm người dùng mới (scripts/cold_start.py, phần 1): w(n) = 120 / n, tức w(1) = 120, w(5) = 24,
# w(30) = 4; với n = 480 thì bằng trọng số 0,25 của mô hình lai trong thực nghiệm chính.
POP_C = 120.0
POP_P = 1.0
DISLIKE = 2  # chấm từ số sao này trở xuống là không thích
DISLIKE_TOPN = 10  # luật "không thích" chỉ xét 10 phim giống nhất của mỗi phim bị chấm thấp
POP_REASON_MIN_ALS = 0.10  # lý do "cả người thích X" chỉ khi phần ALS chiếm ít nhất 10% tổng phần dương


def disliked_drop_mask(sim, disliked, near_good: np.ndarray, topn: int = DISLIKE_TOPN) -> np.ndarray:
    """Phim cần bỏ vì giống một phim bị chấm thấp: nằm trong topn phim giống nhất (ItemKNN) của phim đó VÀ giống nó
    hơn mọi phim đã thích. Giới hạn topn để một lượt chấm thấp không xóa cả mảng lớn của danh sách."""
    drop = np.zeros(sim.shape[1], dtype=bool)
    for i in disliked:
        row = sim[int(i)]
        if row.nnz == 0:
            continue
        o = np.argsort(-row.data)[:topn]
        idx, val = row.indices[o], row.data[o]
        drop[idx[val > near_good[idx]]] = True
    return drop
GENRE_SHARE = 0.5  # đã chọn thể loại (và đã thích ít nhất 1 phim) thì ít nhất nửa danh sách thuộc các thể loại đó

# Tên tiếng Việt của 18 thể loại MovieLens (chỉ để hiển thị; dữ liệu và mô hình vẫn dùng tên gốc)
GENRE_VI = {
    "Action": "Hành động", "Adventure": "Phiêu lưu", "Animation": "Hoạt hình", "Children's": "Thiếu nhi",
    "Comedy": "Hài", "Crime": "Hình sự", "Documentary": "Tài liệu", "Drama": "Chính kịch", "Fantasy": "Giả tưởng",
    "Film-Noir": "Phim đen (noir)", "Horror": "Kinh dị", "Musical": "Nhạc kịch", "Mystery": "Bí ẩn",
    "Romance": "Lãng mạn", "Sci-Fi": "Khoa học viễn tưởng", "Thriller": "Giật gân", "War": "Chiến tranh",
    "Western": "Miền Tây",
}


def _share(factors, label: str) -> float:
    """Tỉ lệ của một thành phần trong tổng các phần dương ([(nhãn, giá trị)])."""
    pos = {k: v for k, v in (factors or []) if v > 0}
    total = sum(pos.values())
    return pos.get(label, 0.0) / total if total > 0 else 0.0


def short_title(title: str) -> str:
    """Tên ngắn để ghi trong dòng lý do: bỏ năm và phụ đề sau " - " ("Star Wars: Episode IV - A New Hope" ->
    "Star Wars: Episode IV")."""
    return display_title(title, year=False).split(" - ")[0]


def genre_vi(genres: str | list[str], sep: str = ", ") -> str:
    """"Comedy|Drama" hoặc ["Comedy", "Drama"] -> "Hài, Chính kịch"."""
    names = genres.split("|") if isinstance(genres, str) else genres
    return sep.join(GENRE_VI.get(g, g) for g in names if g)


_ARTICLE = re.compile(r"^(?P<base>.*?), (?P<art>The|A|An)(?P<alt>\s*\(.*\))?\s*(?P<year>\(\d{4}\))$")


def display_title(title: str, year: bool = True) -> str:
    """Tên MovieLens -> tên đọc tự nhiên: "Matrix, The (1999)" -> "The Matrix (1999)"."""
    m = _ARTICLE.match(title)
    if m:
        title = f"{m['art']} {m['base']}{m['alt'] or ''} {m['year']}"
    return title if year else re.sub(r"\s*\(\d{4}\)$", "", title)


_SKIP_TOKENS = {"the", "a", "an"}


def _norm_text(text: str) -> list[str]:
    """Chữ thường, bỏ dấu và dấu câu, tách từ, số 2-10 đổi thành số La Mã (để "the matrix", "Matrix 1999" đều khớp
    "Matrix, The (1999)", "godfather 2" khớp "Godfather: Part II")."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return [_ROMAN.get(t, t) for t in re.findall(r"[a-z0-9]+", text)]


# số thứ tự phần phim: "godfather 2" khớp "Godfather: Part II", "star wars 4" khớp "Episode IV"
_ROMAN = {str(n): r for n, r in enumerate(["", "", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x"]) if r}


def _z(v: np.ndarray) -> np.ndarray:
    """Chuẩn hóa z-score để điểm của các mô hình cộng được với nhau."""
    return (v - v.mean()) / (v.std() + 1e-8)


class RecommenderService:
    def __init__(self, movies: pd.DataFrame, item_factors: np.ndarray, sim: sparse.csr_matrix,
                 content: ContentBased, popularity: np.ndarray,
                 reg: float, alpha: float, weights: list[float], ranker: dict | None = None):
        self.movies, self.Y, self.sim = movies, item_factors, sim
        self.content, self.pop = content, popularity
        self.ranker = ranker  # None: chưa huấn luyện bộ xếp hạng, chỉ dùng công thức trộn
        self.item_vecs = content.item_vecs_
        self.reg, self.alpha, self.weights = reg, alpha, weights
        self.pop_c, self.pop_p = POP_C, POP_P  # trọng số độ phổ biến = pop_c * (số phim thích)^(-pop_p)
        # hệ số c riêng cho một lượt gợi ý (lựa chọn "Phổ biến ↔ Đúng gu" trên web); theo luồng vì nhiều phiên web
        # dùng chung một đối tượng dịch vụ
        self._local = threading.local()
        self._gram = self.Y.T @ self.Y + reg * np.eye(self.Y.shape[1], dtype=np.float32)
        self._title_lower = movies["title"].str.lower()
        self._title_tokens = [_norm_text(display_title(t)) for t in movies["title"]]
        self.genres = sorted({g for gs in movies["genres"] for g in gs.split("|")})
        self._init_stats()

    def _init_stats(self) -> None:
        """Số liệu MovieLens của từng phim để hiển thị: số lượt chấm, điểm TB, tỉ lệ thích (>= 4 sao), hạng.

        Lấy lại chính xác từ đặc trưng phim của bộ xếp hạng (không cần huấn luyện lại):
        cột 0 = log1p(n), cột 1 = (tổng điểm + 10*mu) / (n + 10), cột 2 = tỉ lệ thích.
        Chưa có bộ xếp hạng thì chỉ có số lượt thích (self.pop).
        """
        n_items = len(self.pop)
        self.like_rank = np.empty(n_items, dtype=np.int64)  # 1 = phim được thích nhiều nhất
        self.like_rank[np.argsort(-self.pop, kind="stable")] = np.arange(1, n_items + 1)
        self.n_ratings = self.mean_rating = self.like_frac = None
        if self.ranker is not None:
            f = self.ranker["item_feats"].astype(np.float64)
            n = np.rint(np.expm1(f[:, 0]))
            mu = (f[:, 1] * (n + 10)).sum() / (n.sum() + 10 * n_items)
            self.n_ratings = n.astype(np.int64)
            self.mean_rating = np.where(n > 0, (f[:, 1] * (n + 10) - 10 * mu) / np.maximum(n, 1), np.nan)
            self.like_frac = f[:, 2]

    def stats(self, j: int) -> dict:
        """Số liệu của phim j: likes, rank; thêm n, mean, like_frac khi có bộ xếp hạng."""
        out = {"likes": int(self.pop[j]), "rank": int(self.like_rank[j])}
        if self.n_ratings is not None:
            out.update(n=int(self.n_ratings[j]), mean=float(self.mean_rating[j]), like_frac=float(self.like_frac[j]))
        return out

    # ---------- huấn luyện / lưu / nạp ----------
    @classmethod
    def build(cls, ds: Dataset, params: dict | None = None, with_ranker: bool = True,
              profile_ranker: bool = True) -> "RecommenderService":
        """Huấn luyện trên TOÀN BỘ dữ liệu (train + val + test) để phục vụ thật.

        with_ranker=True: huấn luyện thêm bộ xếp hạng hai tầng. Bộ xếp hạng học trên train -> nhãn val
        (để không rò rỉ), còn các mô hình tầng 1 phục vụ web thì học trên toàn bộ dữ liệu.
        profile_ranker=True: bộ xếp hạng học từ hồ sơ mô phỏng theo đúng đường tính của web, gồm cả hồ sơ ngắn của
        người dùng mới (movierec.profile_ranker); False: bộ xếp hạng gốc của thực nghiệm offline.
        Bản cho web không dùng giới tính, tuổi, nghề nghiệp vì người đăng ký không khai các thông tin đó.
        """
        params = params or {}
        full = pd.concat([ds.train, ds.val, ds.test], ignore_index=True)
        als_p = params.get("ImplicitALS", {"factors": 32, "alpha": 1.0, "min_rating": 4.0})
        knn_p = params.get("ItemKNN", {"k": 100, "shrink": 0.0})
        weights = params.get("Hybrid", {}).get("weights", [1.0, 1.0, 0.25, 0.25])
        als = ImplicitALS(**als_p).fit(ds, full)
        knn = ItemKNN(**knn_p).fit(ds, full)
        content = ContentBased().fit(ds, full)
        pop = Popularity().fit(ds, full)
        content.profiles_ = None  # hồ sơ người dùng MovieLens không cần cho web, bỏ để file gọn
        ranker = None
        if with_ranker:
            from .ranker import TwoStageRanker

            if profile_ranker:
                from .profile_ranker import fit_profile_ranker

                booster, _, two = fit_profile_ranker(ds, als_p, knn_p, weights, short=3)  # 3 hồ sơ ngắn/người
                two.booster_ = booster
            else:
                two = TwoStageRanker(als_p, knn_p, use_demographics=False)
                two.fit_ranker(ds, ds.train, ds.val)
            two._fit_base(ds, full)  # thống kê phim (độ phổ biến, điểm trung bình...) trên toàn bộ dữ liệu
            ranker = {"booster": two.booster_, "n_candidates": two.n_candidates,
                      "item_feats": two.item_feats_, "item_genre": two.item_genre_}
        return cls(ds.movies, als.Y_, sparse.csr_matrix(knn.sim_), content, pop.scores_,
                   als.reg, als.alpha, weights, ranker)

    def save(self, path: Path | str = DEFAULT_ARTIFACT) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        state = {k: v for k, v in self.__dict__.items()
                 if not k.startswith("_") and k not in ("genres", "item_vecs", "like_rank", "n_ratings", "mean_rating", "like_frac")}
        Path(path).write_bytes(pickle.dumps(state))

    @classmethod
    def load(cls, path: Path | str = DEFAULT_ARTIFACT) -> "RecommenderService":
        s = pickle.loads(Path(path).read_bytes())
        return cls(s["movies"], s["Y"], s["sim"], s["content"], s["pop"],
                   s["reg"], s["alpha"], s["weights"], s.get("ranker"))

    # ---------- gợi ý ----------
    def _fold_in(self, liked: list[int]) -> np.ndarray:
        """Vector ẩn của người dùng mới: nghiệm đóng của ALS với Y cố định."""
        Yl = self.Y[liked]
        A = self._gram + self.alpha * (Yl.T @ Yl)
        b = (1.0 + self.alpha) * Yl.sum(axis=0)
        return np.linalg.solve(A, b)

    def popular_reason(self, j: int) -> str:
        """Lý do 'phổ biến' bằng số liệu cụ thể thay vì câu chung chung."""
        st = self.stats(j)
        reason = f"Hạng {st['rank']:,}/{len(self.pop):,} về lượt thích · {st['likes']:,} người chấm ≥ 4★"
        return reason.replace(",", ".")

    def _movie(self, j: int, **extra) -> dict:
        """Thông tin hiển thị của một phim (poster và mô tả có khi đã lấy dữ liệu TMDB)."""
        row = self.movies.iloc[j]
        poster = row.get("poster_path", "")
        return {"item": int(j), "title": row["title"], "genres": row["genres"],
                "poster_url": f"{IMAGE_BASE}{poster}" if poster else "",
                "overview": row.get("overview", ""), "stats": self.stats(j), **extra}

    def _rank_two_stage(self, ratings: dict[int, int], liked: list[int], als_score: np.ndarray,
                        seen_items: list[int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Điểm từ bộ xếp hạng hai tầng cho MỘT người dùng web (phim ngoài ứng viên = -inf), kèm chỉ số phim
        ứng viên và ma trận đặc trưng của chúng (dùng để giải thích bằng SHAP).
        seen_items: phim loại khỏi ứng viên (mặc định: các phim trong hồ sơ, như trên web). Thí nghiệm người dùng
        mới truyền mọi phim đã xem để tầng 1 không phí chỗ ứng viên cho phim sẽ bị loại khi đo."""
        items, X = self.profile_features(ratings, liked, als_score, seen_items=seen_items)
        out = np.full(len(self.movies), -np.inf, dtype=np.float32)
        booster = self.ranker["booster"]
        out[items] = booster.predict(X, num_iteration=booster.best_iteration)
        return out, items, X

    def profile_features(self, ratings: dict[int, int], liked: list[int], als_score: np.ndarray,
                         seen_items: list[int] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Ứng viên và ma trận đặc trưng của bộ xếp hạng cho một hồ sơ {phim: số sao}, tính đúng như khi phục vụ
        web (ALS fold-in, ItemKNN, nội dung, độ phổ biến -> candidate_features). Cũng dùng để tạo dữ liệu huấn luyện
        bộ xếp hạng (movierec.profile_ranker), nên đặc trưng lúc huấn luyện và lúc phục vụ là một.
        seen_items: phim loại khỏi ứng viên (mặc định: các phim trong hồ sơ)."""
        from .ranker import candidate_features

        rated = list(ratings)
        values = np.fromiter(ratings.values(), dtype=np.float32)
        profile = self.item_vecs[liked].sum(axis=0)
        scores = {  # cùng thứ tự và cùng cách tính với các mô hình tầng 1 lúc huấn luyện
            "als": als_score[None, :],
            "knn": np.asarray(self.sim[rated].sum(axis=0)).reshape(1, -1),  # ItemKNN dùng mọi phim đã xem
            "pop": self.pop[None, :],
            "content": (self.item_vecs @ (profile / (np.linalg.norm(profile) + 1e-8)))[None, :],
        }
        seen = np.zeros((1, len(self.movies)), dtype=bool)
        seen[0, rated if seen_items is None else seen_items] = True
        user_feats = np.array([[np.log1p(len(rated)), values.mean(), (values >= LIKE).mean()]], dtype=np.float32)
        # item_genre đã chia theo số thể loại của phim; nhân lại để ra cờ 0/1 rồi lập hồ sơ thể loại
        genre_flags = (self.ranker["item_genre"][liked] > 0).astype(np.float32)
        user_genre = genre_flags.sum(axis=0, keepdims=True)
        user_genre /= max(user_genre.sum(), 1.0)
        _, items, X = candidate_features(scores, seen, self.ranker["n_candidates"], user_feats, user_genre,
                                         self.ranker["item_feats"], self.ranker["item_genre"])
        return items, X

    def _explain_two_stage(self, top, items: np.ndarray, X: np.ndarray, n: int = 4) -> list[list[tuple[str, float]]]:
        """Với mỗi phim trong top: tối đa n nhóm đặc trưng ảnh hưởng mạnh nhất đến điểm (giá trị SHAP, + là đẩy lên).
        Bỏ nhóm đặc điểm của người dùng vì nhóm này gần như như nhau cho mọi phim của cùng một người."""
        from .ranker import FEATURE_GROUPS, grouped_contributions

        pos = {int(j): r for r, j in enumerate(items)}
        contrib = grouped_contributions(self.ranker["booster"], X[[pos[int(j)] for j in top]])
        contrib = contrib.drop(columns=[c for c in ("base", "user") if c in contrib.columns])
        out = []
        for _, row in contrib.iterrows():
            row = row[row.abs() >= 0.01].sort_values(key=np.abs, ascending=False)[:n]
            out.append([(FEATURE_GROUPS[g], float(v)) for g, v in row.items()])
        return out

    def recommend(self, ratings: dict[int, int], genres: list[str] | None = None, k: int = 12,
                  diversity: float = 0.0, mode: str = "blend", pop_c: float | None = None) -> list[dict]:
        """ratings: {chỉ số phim: số sao}. Trả về k phim chưa chấm, kèm lý do gợi ý.

        diversity (0..1): mức đa dạng thể loại. > 0 thì xếp hạng lại 50 phim điểm cao nhất bằng MMR với
        lam = 1 - diversity (xem movierec.beyond); 0 giữ nguyên thứ tự của mô hình.

        mode="blend": công thức trộn với trọng số độ phổ biến POP_C * n^-POP_P (kiểu "Cân bằng"/"Phổ biến" trên web,
        và kiểu mặc định khi người dùng mới thích đúng 1 phim, mức mà thí nghiệm người dùng mới cho thấy trộn tốt hơn).
        mode="two_stage": kiến trúc hai tầng, kiểu mặc định "Sát gu nhất" của web (cần ít nhất 1 phim thích), giải thích
        bằng SHAP (scripts/cold_start.py, results/cold_start_tests.csv). Công thức trộn được giải thích bằng cách tách đúng đóng góp của từng thành phần.
        pop_c: thay hệ số c của trọng số độ phổ biến c·n^-POP_P cho riêng lượt này (None: dùng POP_C = 120).
        """
        self._local.pop_c = pop_c
        try:
            return self._recommend(ratings, genres, k, diversity, mode)
        finally:
            self._local.pop_c = None

    def _recommend(self, ratings, genres, k, diversity, mode) -> list[dict]:
        genres = genres or []
        liked = [i for i, r in ratings.items() if r >= LIKE]
        knn_part = self.sim[liked].toarray() if liked else None  # (số phim thích, tổng số phim)
        als_score = self.Y @ self._fold_in(liked) if liked else None

        if mode == "two_stage" and self.ranker is not None and liked:
            (score, cand_items, cand_X), method = self._rank_two_stage(ratings, liked, als_score), "two_stage"
        else:
            method = "blend"
            score = self._blend_score(liked, genres, als_score, knn_part)
            if genres and not liked:
                # cold-start: chưa thích phim nào thì chỉ gợi ý trong các thể loại đã chọn
                score[~self._genre_mask(genres)] = -np.inf
        if ratings:
            score[list(ratings)] = -np.inf  # không gợi ý lại phim đã chấm
        self._drop_disliked_neighbours(score, ratings, liked, knn_part, k)

        top = self._top(score, k, diversity)
        added: set[int] = set()
        if genres and liked:
            top, added = self._genre_quota(top, score, genres, ratings, liked, als_score, knn_part, k)
        why = [None] * len(top)
        if method == "blend" and liked and top:
            why = self._explain_blend(top, liked, genres, als_score, knn_part)
        if method == "two_stage" and top:
            pos = set(int(j) for j in cand_items)
            in_cand = [j for j in top if j in pos]
            factors = dict(zip(in_cand, self._explain_two_stage(in_cand, cand_items, cand_X))) if in_cand else {}
            why = [factors.get(j) for j in top]
        from .ranker import FEATURE_GROUPS

        kinds = self._reason_kinds(top, why, method, liked, genres, als_score, knn_part)
        src = self._source_films(top, liked, knn_part)
        out = []
        for j, factors, kind in zip(top, why, kinds):
            row = self.movies.iloc[j]
            match = [g for g in genres if g in row["genres"].split("|")]
            name = lambda key: " và ".join(short_title(self.movies.iloc[i]["title"]) for i in src[key][j])
            if j in added:  # đưa vào vì thể loại đã chọn
                reason = f"Hợp thể loại bạn chọn: {genre_vi(match)}"
            elif kind == "als":
                reason = f"Người thích {name('als')} cũng thích phim này"
            elif kind == "knn":
                reason = f"Hay được xem cùng {name('knn')}"
            elif kind == "content":
                reason = (f"Hợp thể loại bạn chọn: {genre_vi(match)}" if match and method == "blend"
                          else f"Nội dung gần với {name('content')}")
            elif kind == "genre" and match:
                reason = f"Hợp thể loại bạn chọn: {genre_vi(match)}"
            elif kind == "genre" and liked:
                reason = f"Hợp thể loại bạn hay xem: {self._shared_genres(j, liked)}"
            elif not liked and match:  # chưa thích phim nào: danh sách chỉ gồm phim thuộc thể loại đã chọn
                reason = f"Hợp thể loại bạn chọn: {genre_vi(match)}"
            elif liked and _share(factors, FEATURE_GROUPS["als"]) >= POP_REASON_MIN_ALS:
                # độ phổ biến đóng góp nhiều nhất (thường gặp khi mới thích vài phim) nhưng phần ALS cũng đáng kể
                first = short_title(self.movies.iloc[src["als"][j][0]]["title"])
                reason = f"Phim được nhiều người thích, cả người thích {first}"
            else:
                reason = self.popular_reason(int(j))
            extra = {"added": True} if j in added else {}
            if factors:  # phim nguồn của từng yếu tố, để ô "Vì sao?" nói cùng một điều với dòng lý do
                extra["why"] = factors
                extra["why_src"] = {g: name(g) for g in ("als", "knn", "content") if liked}
            value = float(score[j]) if np.isfinite(score[j]) else None
            out.append(self._movie(int(j), score=value, reason=reason, method=method, reason_kind=kind, **extra))
        return out

    def _explain_blend(self, top, liked, genres, als_score, knn_part, n: int = 4) -> list[list[tuple[str, float]]]:
        """Đóng góp CHÍNH XÁC của từng thành phần vào điểm công thức trộn (điểm = tổng các thành phần), cùng định
        dạng với giải thích SHAP: [(tên nhóm, giá trị)], sắp theo độ lớn. Mỗi thành phần là điểm z có trọng số, tức
        đã so với một phim trung bình trong kho, nên dương là đẩy phim lên."""
        from .ranker import FEATURE_GROUPS

        parts = self._blend_parts(liked, genres, als_score, knn_part)
        out = []
        for j in top:
            items = [(FEATURE_GROUPS[g], float(v[j])) for g, v in parts.items()]
            out.append(sorted(items, key=lambda t: -abs(t[1]))[:n])
        return out

    def _reason_kinds(self, top, why, method, liked, genres, als_score, knn_part) -> list[str]:
        """Loại lý do của từng phim, lấy từ thành phần đóng góp nhiều nhất vào điểm:
        - hai tầng: nhóm đặc trưng gắn với gu người dùng có giá trị SHAP dương lớn nhất trong ô "Vì sao?";
        - công thức trộn: thành phần có điểm z có trọng số lớn nhất.
        Trả về 'als', 'knn', 'content', 'genre' hoặc 'pop'."""
        group_kind = {"als": "als", "knn": "knn", "content": "content", "genre": "genre", "item_genre": "genre"}
        if method == "two_stage":
            from .ranker import FEATURE_GROUPS

            label_kind = {FEATURE_GROUPS[g]: k for g, k in group_kind.items()}
            out = []
            for factors in why:
                # nhóm dương lớn nhất có câu lý do riêng; năm phát hành, điểm trung bình... không nói gì về gu của
                # người dùng nên bỏ qua để lấy nhóm kế tiếp, không có thì dùng câu độ phổ biến
                pos = [label_kind[lab] for lab, v in (factors or []) if v > 0 and lab in label_kind]
                out.append(pos[0] if pos else "pop")
            return out
        if not liked:
            return ["content" if genres else "pop"] * len(top)
        parts = self._blend_parts(liked, genres, als_score, knn_part)
        names = list(parts)
        stacked = np.stack([parts[n][top] for n in names])
        return [names[int(i)] for i in stacked.argmax(axis=0)]

    def _source_films(self, top, liked, knn_part) -> dict[str, dict[int, list[int]]]:
        """Với mỗi phim gợi ý: phim đã thích đóng góp nhiều nhất vào từng thành phần (thêm phim thứ hai nếu
        phần đóng góp của nó đạt ít nhất 80% phim đầu, vì khi đó chọn một phim là thiếu công bằng).
        - als: điểm fold-in là tổng tuyến tính theo phim đã thích, y_j·A⁻¹·(1+alpha)·y_l, nên tách đúng từng phần;
        - knn: độ tương đồng ItemKNN lớn nhất; content: độ tương đồng nội dung lớn nhất."""
        if not liked or not top:
            return {}
        Yl = self.Y[liked]
        A = self._gram + self.alpha * (Yl.T @ Yl)
        als_c = (1.0 + self.alpha) * self.Y[top] @ np.linalg.solve(A, Yl.T)  # (số phim top, số phim thích)
        knn_c = knn_part[:, top].T
        cb_c = self.item_vecs[top] @ self.item_vecs[liked].T
        out = {}
        for key, c in (("als", als_c), ("knn", knn_c), ("content", cb_c)):
            order = np.argsort(-c, axis=1)[:, :2]
            out[key] = {}
            for j, row, o in zip(top, c, order):
                pick = [liked[int(o[0])]]
                if len(o) > 1 and row[o[0]] > 0 and row[o[1]] >= 0.8 * row[o[0]]:
                    pick.append(liked[int(o[1])])
                out[key][j] = pick
        return out

    def _shared_genres(self, j: int, liked: list[int], n: int = 2) -> str:
        """Tối đa n thể loại của phim j mà người dùng thích nhiều nhất (đếm trên các phim đã thích)."""
        count: dict[str, int] = {}
        for i in liked:
            for g in self.movies.iloc[i]["genres"].split("|"):
                count[g] = count.get(g, 0) + 1
        own = [g for g in self.movies.iloc[j]["genres"].split("|") if count.get(g)]
        return genre_vi(sorted(own, key=lambda g: -count[g])[:n]) or genre_vi(self.movies.iloc[j]["genres"])

    def _drop_disliked_neighbours(self, score: np.ndarray, ratings: dict[int, int], liked: list[int], knn_part,
                                  k: int) -> None:
        """Luật hậu xử lý: bỏ phim thuộc 10 phim giống nhất của một phim bị chấm thấp (≤ DISLIKE sao) mà giống phim đó hơn mọi phim đã thích.
        Lý do: đặc trưng ItemKNN của bộ xếp hạng cộng độ tương đồng với mọi phim đã xem (giống lúc huấn luyện), nên
        chấm 1★ vẫn đẩy nhẹ các phim giống phim đó lên (scripts/dislike_check.py). Giữ ít nhất k phim để không thiếu."""
        disliked = [i for i, r in ratings.items() if r <= DISLIKE]
        if not disliked:
            return
        near_good = knn_part.max(axis=0) if liked else np.zeros(len(score))
        drop = disliked_drop_mask(self.sim, disliked, near_good) & np.isfinite(score)
        if np.isfinite(score).sum() - drop.sum() >= k:
            score[drop] = -np.inf

    def _blend_parts(self, liked: list[int], genres: list[str], als_score, knn_part) -> dict[str, np.ndarray]:
        """Các thành phần của công thức trộn (đã nhân trọng số), mỗi phần chuẩn hóa z-score:
        ALS + ItemKNN + nội dung (gồm thể loại đã chọn) + độ phổ biến."""
        w_als, w_knn, w_cb, w_pop = self.weights
        n = len(self.movies)
        parts = {}
        if liked:
            parts["als"] = w_als * _z(als_score)
            parts["knn"] = w_knn * _z(knn_part.sum(axis=0))
        profile = self.item_vecs[liked].sum(axis=0) + len(liked or [0]) * self.content.genre_vector(genres)
        # chưa có phim thích nào: thể loại đã chọn là tín hiệu chính
        parts["content"] = ((w_cb if liked else 1.0) * _z(self.item_vecs @ profile) if np.linalg.norm(profile) > 0
                            else np.zeros(n, dtype=np.float32))
        # log1p: số lượt thích lệch rất mạnh về vài phim, lấy log để phim nổi tiếng không lấn át.
        # Trọng số POP_C * n^-POP_P: ít phim thích thì dựa nhiều vào độ phổ biến (w_pop của Hybrid offline không dùng ở web).
        parts["pop"] = (self.pop_weight(len(liked)) if liked else 1.0) * _z(np.log1p(self.pop))
        return parts

    def pop_weight(self, n_liked: int) -> float:
        """Trọng số độ phổ biến của công thức trộn khi người dùng đã thích n_liked phim."""
        c = getattr(self._local, "pop_c", None) if hasattr(self, "_local") else None
        return float((self.pop_c if c is None else c) * n_liked ** -self.pop_p)

    def _blend_score(self, liked: list[int], genres: list[str], als_score, knn_part) -> np.ndarray:
        """Công thức trộn: tổng các thành phần của _blend_parts."""
        return sum(self._blend_parts(liked, genres, als_score, knn_part).values()).astype(np.float32)

    def _genre_mask(self, genres: list[str]) -> np.ndarray:
        chosen = set(genres)
        return self.movies["genres"].map(lambda g: bool(chosen & set(g.split("|")))).to_numpy()

    def _top(self, score: np.ndarray, k: int, diversity: float) -> list[int]:
        if diversity > 0:
            from .beyond import genre_vectors, mmr_rerank

            if getattr(self, "_gvec", None) is None:  # tính một lần; bản dịch vụ đã lưu từ trước không có thuộc tính này
                self._gvec = genre_vectors(self.movies["genres"].reset_index(drop=True))
            top = mmr_rerank(score, self._gvec, 1.0 - diversity, k) if np.isfinite(score).any() else []
        else:
            top = np.argsort(-score, kind="stable")[:k]
        return [int(j) for j in top if np.isfinite(score[j])]

    def _genre_quota(self, top: list[int], score: np.ndarray, genres: list[str], ratings: dict[int, int],
                     liked: list[int], als_score, knn_part, k: int) -> tuple[list[int], set[int]]:
        """Kiến trúc hai tầng không dùng thể loại đã chọn, nên bảo đảm ít nhất GENRE_SHARE danh sách thuộc các thể
        loại đó: lấy thêm phim hợp thể loại theo điểm hai tầng (trong nhóm ứng viên), thiếu nữa thì theo công thức
        trộn (đã gồm sở thích của người dùng), rồi xen kẽ với các phim còn lại. Trả về (danh sách mới, phim thêm vào)."""
        match = self._genre_mask(genres)
        need = int(np.ceil(k * GENRE_SHARE))
        have = [j for j in top if match[j]]
        if len(have) >= need:
            return top, set()
        taken = set(top) | set(ratings)
        extras: list[int] = []
        for source in (score, None):
            if len(have) + len(extras) >= need:
                break
            s = (self._blend_score(liked, genres, als_score, knn_part) if source is None else source).astype(np.float64)
            s[~match] = -np.inf
            s[list(taken | set(extras))] = -np.inf
            extras += [int(j) for j in np.argsort(-s, kind="stable")[: need - len(have) - len(extras)] if np.isfinite(s[j])]
        picked, others = have + extras, [j for j in top if not match[j]]
        others = others[: k - len(picked)]
        merged: list[int] = []
        for n in range(max(len(picked), len(others))):  # xen kẽ, phim điểm cao nhất của mô hình vẫn đứng đầu
            merged += [x[n] for x in (others, picked) if n < len(x)]
        return merged[:k], set(extras)

    def similar(self, item: int, k: int = 8) -> list[dict]:
        """Phim tương tự = giống về người xem (ItemKNN) VÀ giống về nội dung.
        Chỉ dùng ItemKNN thì phim quá nổi tiếng hay lọt vào vì ai cũng xem."""
        score = _z(self.sim[item].toarray().ravel()) + _z(self.item_vecs @ self.item_vecs[item])
        score[item] = -np.inf
        return [self._movie(int(j)) for j in np.argsort(-score, kind="stable")[:k]]

    def search(self, query: str, limit: int = 20) -> list[dict]:
        """Tìm theo tên, không phân biệt hoa thường, dấu câu, mạo từ đặt cuối ("Matrix, The"): mỗi từ trong câu tìm
        phải là đầu của một từ trong tên (gõ dở "termin" vẫn ra "Terminator"). Tên chứa nguyên văn câu tìm lên trước, rồi tên
        bắt đầu bằng câu tìm, sau đó theo độ phổ biến."""
        hits, _ = self.search_all(query)
        return [self._movie(int(j)) for j in hits[:limit]]

    def search_all(self, query: str) -> tuple[np.ndarray, int]:
        """(chỉ số mọi phim khớp đã xếp thứ tự, tổng số phim khớp)."""
        words = _norm_text(query)
        if not words:
            return np.array([], dtype=np.int64), 0
        def ok(w: str, toks: list[str]) -> bool:
            # số ngắn ("1", "2") không khớp với năm phát hành, nếu không gõ "1" sẽ ra gần như cả kho phim
            pool = toks[:-1] if w.isdigit() and len(w) < 4 and toks and re.fullmatch(r"\d{4}", toks[-1]) else toks
            return any(t.startswith(w) for t in pool)

        hits = [j for j, toks in enumerate(self._title_tokens) if all(ok(w, toks) for w in words)]
        hits = np.array(hits, dtype=np.int64)
        if len(hits):
            # tên trùng hẳn câu tìm (bỏ mạo từ và năm) lên đầu: "alien" -> Alien (1979) trước Alien Escape
            core = [w for w in words if w not in _SKIP_TOKENS]
            full = np.array([[t for t in self._title_tokens[j] if t not in _SKIP_TOKENS and not t.isdigit()] == core
                             for j in hits])
            starts = np.array([len(self._title_tokens[j]) >= len(words) and
                               all(t.startswith(w) for t, w in zip(self._title_tokens[j], words)) for j in hits])
            exact = self._title_lower.iloc[hits].str.contains(query.strip().lower(), regex=False).to_numpy()
            hits = hits[np.lexsort((-self.pop[hits], ~starts, ~exact, ~full))]  # khóa cuối là khóa chính
        return hits, len(hits)

    def popular(self, k: int = 24) -> list[dict]:
        top = np.argsort(-self.pop, kind="stable")[:k]
        return [self._movie(int(j)) for j in top]


def load_or_build(path: Path | str = DEFAULT_ARTIFACT) -> RecommenderService:
    """Nạp mô hình đã lưu; nếu chưa có thì huấn luyện (khoảng 10-20 giây) rồi lưu lại."""
    path = Path(path)
    if path.exists():
        return RecommenderService.load(path)
    from .data import build_dataset

    best = ROOT / "results" / "best_params.json"
    params = json.loads(best.read_text()) if best.exists() else None
    try:
        import lightgbm  # noqa: F401
        with_ranker = True
    except ImportError:
        with_ranker = False
    svc = RecommenderService.build(build_dataset(), params, with_ranker=with_ranker)
    svc.save(path)
    return svc
