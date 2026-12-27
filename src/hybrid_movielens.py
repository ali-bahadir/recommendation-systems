"""Hybrid collaborative filtering on MovieLens (ml-latest-small).

Mixes user-based and item-based scores and compares each of them with a
popularity baseline on held-out ratings.
"""

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "ml-latest-small"
URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def load_movielens() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download once. The licence does not allow committing the data to this repo."""
    if not DATA_DIR.exists():
        print(f"Downloading {URL}")
        with urllib.request.urlopen(URL, timeout=60) as response:
            zipfile.ZipFile(io.BytesIO(response.read())).extractall(DATA_DIR.parent)
    return pd.read_csv(DATA_DIR / "ratings.csv"), pd.read_csv(DATA_DIR / "movies.csv")


def split_last_ratings(ratings: pd.DataFrame, n_test: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out each user's most recent ratings."""
    ordered = ratings.sort_values(["userId", "timestamp", "movieId"])
    from_end = ordered.groupby("userId").cumcount(ascending=False)
    return ordered[from_end >= n_test], ordered[from_end < n_test]


def min_max(scores: np.ndarray) -> np.ndarray:
    """Scale each user's scores to 0-1 so the two methods can be averaged."""
    low, high = scores.min(axis=1, keepdims=True), scores.max(axis=1, keepdims=True)
    return (scores - low) / np.where(high > low, high - low, 1)


class HybridRecommender:
    def __init__(self, min_ratings: int = 10, n_neighbours: int = 30, user_weight: float = 0.5):
        self.min_ratings = min_ratings
        self.n_neighbours = n_neighbours
        self.user_weight = user_weight

    def fit(self, ratings: pd.DataFrame) -> "HybridRecommender":
        counts = ratings["movieId"].value_counts()
        kept = ratings[ratings["movieId"].isin(counts[counts >= self.min_ratings].index)]
        matrix = kept.pivot_table(index="userId", columns="movieId", values="rating")
        self.users, self.movies = matrix.index, matrix.columns
        self.seen = matrix.notna().to_numpy()

        # Centring on each user's mean separates "liked" from "is a generous rater".
        centred = matrix.sub(matrix.mean(axis=1), axis=0).fillna(0).to_numpy()
        user_scores = self._top_neighbours(cosine_similarity(centred)) @ centred
        item_scores = centred @ self._top_neighbours(cosine_similarity(centred.T)).T
        self.scores = {
            "popularity": np.tile(self.seen.sum(axis=0).astype(float), (len(self.users), 1)),
            "user_based": user_scores,
            "item_based": item_scores,
            "hybrid": self.user_weight * min_max(user_scores)
            + (1 - self.user_weight) * min_max(item_scores),
        }
        return self

    def _top_neighbours(self, similarity: np.ndarray) -> np.ndarray:
        """Keep each row's strongest positive similarities, excluding itself."""
        similarity = similarity.copy()
        np.fill_diagonal(similarity, 0)
        k = min(self.n_neighbours, similarity.shape[0] - 1)
        cutoff = np.partition(similarity, -k, axis=1)[:, [-k]]
        return np.where((similarity >= cutoff) & (similarity > 0), similarity, 0)

    def recommend(self, user_id: int, k: int = 10, method: str = "hybrid") -> list[int]:
        row = self.users.get_loc(user_id)
        scores = np.where(self.seen[row], -np.inf, self.scores[method][row])
        return self.movies[np.argsort(-scores, kind="stable")[:k]].tolist()


def evaluate(ratings: pd.DataFrame, k: int = 10, liked: float = 4.0) -> pd.DataFrame:
    """Hit rate and recall@k for held-out movies the user rated `liked` or higher."""
    train, test = split_last_ratings(ratings)
    model = HybridRecommender().fit(train)
    relevant = test[(test["rating"] >= liked) & test["movieId"].isin(model.movies)]
    rows = []
    for user, movies in relevant.groupby("userId")["movieId"].agg(set).items():
        if user not in model.users:
            continue
        for method in model.scores:
            hits = len(movies & set(model.recommend(user, k, method)))
            rows.append({"method": method, "hit_rate": hits > 0, "recall": hits / len(movies)})
    result = pd.DataFrame(rows).groupby("method", sort=False).mean()
    return result.assign(users=len(rows) // len(model.scores))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user", type=int, default=1)
    args = parser.parse_args()
    ratings, movies = load_movielens()
    print(f"{len(ratings):,} ratings from {ratings['userId'].nunique()} users")
    print(evaluate(ratings).round(4).to_string())
    titles = movies.set_index("movieId")["title"]
    print(f"\nHybrid recommendations for user {args.user}:")
    for movie in HybridRecommender().fit(ratings).recommend(args.user):
        print(" -", titles[movie])


if __name__ == "__main__":
    main()
