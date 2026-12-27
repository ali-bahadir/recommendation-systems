"""Next-service recommendations for Armut using association rules.

Rules are learned on past months and scored on later ones, against a
"recommend the most popular services" baseline.
"""

from pathlib import Path

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "armut_data.csv"
TEST_START = "2018-06-01"


def load_transactions(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["CreateDate"])
    df["service"] = df["ServiceId"].astype(str) + "_" + df["CategoryId"].astype(str)
    # Armut has no invoice concept, so a basket is one user's services in one month.
    df["basket"] = df["UserId"].astype(str) + "_" + df["CreateDate"].dt.strftime("%Y-%m")
    return df


def basket_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return pd.crosstab(df["basket"], df["service"]).astype(bool)


def learn_rules(df: pd.DataFrame, min_support: float = 0.001) -> pd.DataFrame:
    itemsets = apriori(basket_matrix(df), min_support=min_support, use_colnames=True, max_len=2)
    rules = association_rules(itemsets, metric="lift", min_threshold=1.0)
    rules["antecedent"] = rules["antecedents"].apply(lambda s: next(iter(s)))
    rules["consequent"] = rules["consequents"].apply(lambda s: next(iter(s)))
    columns = ["antecedent", "consequent", "support", "confidence", "lift"]
    return rules[columns].sort_values("lift", ascending=False).reset_index(drop=True)


def recommend(
    rules: pd.DataFrame,
    service: str,
    k: int = 3,
    by: str = "lift",
    fallback: list[str] = (),
    exclude: set[str] = frozenset(),
) -> list[str]:
    """Top-k services for someone who took `service`, padded from `fallback`."""
    matches = rules[rules["antecedent"] == service].sort_values(by, ascending=False)
    skip = {service, *exclude}
    ranked = [s for s in [*matches["consequent"], *fallback] if s not in skip]
    return list(dict.fromkeys(ranked))[:k]


def evaluate(df: pd.DataFrame, k: int = 3) -> pd.Series:
    """Hit rate@k: did the user go on to take a recommended service they had not used?"""
    train = df[df["CreateDate"] < TEST_START]
    test = df[df["CreateDate"] >= TEST_START]
    rules = learn_rules(train)
    popular = train["service"].value_counts().index.tolist()

    last_service = train.sort_values("CreateDate").groupby("UserId")["service"].last()
    seen = train.groupby("UserId")["service"].agg(set)
    future = test.groupby("UserId")["service"].agg(set)

    rows = []
    for user in future.index.intersection(last_service.index):
        new_services = future[user] - seen[user]
        if not new_services:
            continue
        last = last_service[user]
        lists = {
            "popularity": [s for s in popular if s not in seen[user]][:k],
            "rules_by_lift": recommend(rules, last, k, "lift", popular, seen[user]),
            "rules_by_confidence": recommend(rules, last, k, "confidence", popular, seen[user]),
        }
        rows.append({name: bool(new_services & set(items)) for name, items in lists.items()})
    result = pd.DataFrame(rows)
    return pd.concat([pd.Series({"users": len(result)}), result.mean()])


def main() -> None:
    df = load_transactions()
    rules = learn_rules(df)
    print(f"{df['basket'].nunique():,} baskets, {df['service'].nunique()} services, {len(rules)} rules")
    print(rules.head(10).round(4).to_string())
    print("Users who last took 2_0 are offered:", recommend(rules, "2_0"))
    print("\nHit rate@3 on users' new services from", TEST_START)
    print(evaluate(df).round(4).to_string())


if __name__ == "__main__":
    main()
