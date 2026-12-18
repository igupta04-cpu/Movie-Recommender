# Data

This project uses the **MovieLens Small** dataset (`ml-latest-small`) from GroupLens,
University of Minnesota: 100,836 ratings (0.5 to 5 stars) from 610 users on 9,742 movies,
collected 1996 to 2018.

- Download page: https://grouplens.org/datasets/movielens/latest/
- Direct link: https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
- Citation: F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History
  and Context.* ACM Transactions on Interactive Intelligent Systems 5(4): 19.

## How to get it

`python main.py` downloads and unzips the file into
`data/ml-latest-small/` the first time it runs (about 1 MB).

To do it by hand instead:

```bash
cd data
curl -LO https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
unzip ml-latest-small.zip
```

The raw files are not committed to this repository (see `.gitignore`); the GroupLens
license asks that the data not be redistributed.

## Files used

| File | One row is | Columns used |
|---|---|---|
| `ratings.csv` | one rating by one user of one movie | `userId`, `movieId`, `rating`, `timestamp` |
| `movies.csv` | one movie | `movieId`, `title`, `genres` (pipe-separated) |
