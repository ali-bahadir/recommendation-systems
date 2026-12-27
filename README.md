# Recommendation Systems

Two recommenders, each measured on held-out data against the simplest alternative: recommending whatever is most popular.

| Project | Method | Result on held-out data |
|---|---|---|
| [Movies](src/hybrid_movielens.py) | Hybrid user-based and item-based filtering | Hit rate@10 of **23.0%**, against 15.0% for popularity |
| [Home services](src/association_rules_armut.py) | Association rules | Hit rate@3 of 31.0%, against **32.5%** for popularity |

## 1. Hybrid movie recommender

Uses MovieLens `ml-latest-small`: 100,836 ratings from 610 users. Each user's five latest ratings are held out. A hit means that at least one held-out movie the user rated 4 or higher appears in their top ten.

| Method | Hit rate@10 | Recall@10 |
|---|---:|---:|
| Popularity | 15.0% | 6.0% |
| User-based | 21.9% | 9.3% |
| Item-based | 21.3% | 8.9% |
| **Hybrid** | **23.0%** | **10.0%** |

Based on 508 users. Ratings are centred on each user's mean, so that a generous rater is not mistaken for an enthusiastic one. The gap between the hybrid and the user-based method is small for this sample size.

## 2. Service recommendations for Armut

Armut is a Turkish marketplace for home services. A basket is one user's services in one month, which gives 71,220 baskets over 50 services. Rules learned on data before June 2018 are tested on the services users took for the first time afterwards.

| Method | Hit rate@3 |
|---|---:|
| **Popularity** | **32.5%** |
| Rules ranked by confidence | 31.0% |
| Rules ranked by lift | 20.9% |

Based on 4,116 users.

**The rules do not beat popularity, and ranking by lift is clearly worse.** Lift favours rare services that go together, while most users next take a common one. The rules are better suited to a "goes well with this" suggestion than to a general next-service recommendation.

## Run it

```bash
pip install -r requirements.txt
python src/association_rules_armut.py
python src/hybrid_movielens.py --user 1   # downloads MovieLens on first run
PYTHONPATH=src pytest tests
```

## Credits

The business cases and the Armut dataset come from the Recommendation Systems course by [Miuul](https://miuul.com). Movie ratings are from [MovieLens](https://grouplens.org/datasets/movielens/) by GroupLens. The MIT licence covers the code, not the data.
