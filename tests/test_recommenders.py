import pandas as pd

from association_rules_armut import learn_rules, recommend
from hybrid_movielens import HybridRecommender, split_last_ratings


def transactions(baskets):
    return pd.DataFrame(
        [{"basket": i, "service": s} for i, items in enumerate(baskets) for s in items]
    )


def test_rules_find_services_bought_together():
    df = transactions([["a", "b"]] * 5 + [["c", "d"]] * 5 + [["a"], ["c"]])
    rules = learn_rules(df, min_support=0.1)
    assert recommend(rules, "a", k=1) == ["b"]
    assert recommend(rules, "c", k=1) == ["d"]


def test_unknown_service_falls_back_and_never_repeats_itself():
    rules = learn_rules(transactions([["a", "b"]] * 3 + [["c"]]), min_support=0.1)
    assert recommend(rules, "x", k=2, fallback=["x", "a", "b"]) == ["a", "b"]


def ratings():
    # Users 1-3 love movies 10-12 and dislike 20-22; users 4-6 are the opposite.
    rows = []
    for user in range(1, 7):
        for movie in (10, 11, 12, 20, 21, 22):
            if (user, movie) in {(1, 12), (1, 22)}:
                continue
            rows.append((user, movie, 5.0 if (user <= 3) == (movie < 20) else 1.0, movie))
    return pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])


def test_every_personalised_method_prefers_the_users_taste():
    model = HybridRecommender(min_ratings=1, n_neighbours=2).fit(ratings())
    for method in ("user_based", "item_based", "hybrid"):
        assert model.recommend(1, k=1, method=method) == [12]


def test_seen_movies_are_ranked_last():
    model = HybridRecommender(min_ratings=1, n_neighbours=2).fit(ratings())
    assert set(model.recommend(1, k=2)) == {12, 22}


def test_split_holds_out_the_latest_ratings():
    train, test = split_last_ratings(ratings(), n_test=1)
    assert test.groupby("userId").size().eq(1).all()
    latest_train = train.groupby("userId")["timestamp"].max()
    assert (test.set_index("userId")["timestamp"] > latest_train).all()
