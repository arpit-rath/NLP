"""
Play Store review crawler: Moctale and similar movie apps
=========================================================

Collects public user reviews from the Google Play Store and saves them as one
table (CSV) for the sentiment-analysis project.

Why several apps?
-----------------
Moctale is rated about 4.8 stars, so ~96% of its reviews are positive and
there are too few negative and neutral examples to learn from. Reviews of
similar movie and TV apps use the same vocabulary (ratings, watchlists, ads,
login problems, crashes) and contain many more negative and neutral reviews.
The models are trained on all of them and evaluated separately on Moctale.

| key        | app                     | Play Store package           |
|------------|-------------------------|------------------------------|
| moctale    | Moctale                 | moctale.android.app          |
| imdb       | IMDb                    | com.imdb.mobile              |
| letterboxd | Letterboxd              | com.letterboxd.letterboxd    |
| bookmyshow | BookMyShow              | com.bt.bms                   |
| justwatch  | JustWatch               | com.justwatch.justwatch      |
| tvtime     | TV Time                 | com.tozelabs.tvshowtime      |

How it works
------------
* Uses the open-source `google-play-scraper` library, which reads the same
  public review data the Play Store web page shows.
* Crawls each star rating (1 to 5) separately, newest first. For Moctale it
  collects everything; for the other apps it stops at --max-per-star reviews
  per star rating so no single app or class dominates.
* Pages through results 200 at a time with a pause between requests, and
  retries with a growing wait if a request fails.
* Keeps no usernames or profile pictures: only the text, the rating and
  non-personal details.

Labels (from the reviewer's own star rating)
--------------------------------------------
    1-2 stars -> Negative
    3 stars   -> Neutral
    4-5 stars -> Positive

Usage
-----
    pip install google-play-scraper pandas
    python playstore_review_crawler.py                       # all six apps
    python playstore_review_crawler.py --apps moctale imdb   # only some
    python playstore_review_crawler.py --max-per-star 1000   # smaller crawl
"""

import argparse
import os
import time

import pandas as pd
from google_play_scraper import Sort, app, reviews

APPS = {
    "moctale": ("Moctale", "moctale.android.app"),
    "imdb": ("IMDb", "com.imdb.mobile"),
    "letterboxd": ("Letterboxd", "com.letterboxd.letterboxd"),
    "bookmyshow": ("BookMyShow", "com.bt.bms"),
    "justwatch": ("JustWatch", "com.justwatch.justwatch"),
    "tvtime": ("TV Time", "com.tozelabs.tvshowtime"),
}
TARGET_APP = "moctale"     # always crawled in full

BATCH_SIZE = 200           # the most the Play Store returns per request
MAX_RETRIES = 4
MAX_EMPTY_BATCHES = 2      # Play sometimes returns an empty page before the end

LABELS = {1: "Negative", 2: "Negative", 3: "Neutral", 4: "Positive", 5: "Positive"}


def fetch_app_info(app_id, lang, country):
    """Basic listing details, printed so you can compare against what was crawled."""
    info = app(app_id, lang=lang, country=country)
    return {k: info.get(k) for k in ("title", "score", "ratings", "reviews", "installs")}


def fetch_batch(app_id, lang, country, star, token, pause):
    """One page of reviews, with retries and a growing wait on failure."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return reviews(
                app_id,
                lang=lang,
                country=country,
                sort=Sort.NEWEST,
                count=BATCH_SIZE,
                filter_score_with=star,
                continuation_token=token,
            )
        except Exception as exc:  # network hiccups, rate limiting
            wait = pause * (2 ** attempt)
            print(f"    request failed ({exc.__class__.__name__}: {exc}); "
                  f"retry {attempt}/{MAX_RETRIES} in {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError(f"Giving up on {star}-star reviews of {app_id} after {MAX_RETRIES} retries")


def crawl_star(app_id, lang, country, star, pause, limit=None):
    """Reviews with one star rating, following the continuation token."""
    rows, token, empty = [], None, 0
    while True:
        batch, token = fetch_batch(app_id, lang, country, star, token, pause)
        if batch:
            rows.extend(batch)
            empty = 0
            print(f"    {star} star: {len(rows):>6} collected")
        else:
            empty += 1
        if limit and len(rows) >= limit:
            rows = rows[:limit]
            break
        if token is None or getattr(token, "token", None) is None or empty >= MAX_EMPTY_BATCHES:
            break
        time.sleep(pause)
    return rows


def to_records(raw_rows, app_name, app_id, lang, country):
    """Library dicts -> table rows without personal data."""
    return [{
        "review_id": r.get("reviewId"),
        "app": app_name,
        "app_id": app_id,
        "review_text": r.get("content"),
        "rating": r.get("score"),
        "sentiment": LABELS.get(r.get("score")),
        "thumbs_up": r.get("thumbsUpCount"),
        "app_version": r.get("reviewCreatedVersion") or r.get("appVersion"),
        "review_date": r.get("at"),
        "has_developer_reply": bool(r.get("replyContent")),
        "source": "Google Play Store",
        "lang": lang,
        "country": country,
    } for r in raw_rows]


def summarize(df):
    has_text = df["review_text"].fillna("").str.strip().str.len() > 0
    print("\n================ SUMMARY ================")
    print(f"Total reviews collected : {len(df)}")
    print(f"Reviews with text       : {has_text.sum()}")
    print("\nReviews with text, by app and sentiment:")
    table = pd.crosstab(df.loc[has_text, "app"], df.loc[has_text, "sentiment"], margins=True)
    print(table.reindex(columns=["Negative", "Neutral", "Positive", "All"], fill_value=0).to_string())
    print("=========================================")


def main():
    parser = argparse.ArgumentParser(description="Crawl Play Store reviews of Moctale and similar apps")
    parser.add_argument("--apps", nargs="+", default=list(APPS), choices=list(APPS),
                        help="which apps to crawl (default: all)")
    parser.add_argument("--max-per-star", type=int, default=1500,
                        help="cap per star rating for apps other than Moctale (default 1500)")
    parser.add_argument("--lang", default="en")
    parser.add_argument("--country", default="in")
    parser.add_argument("--pause", type=float, default=1.0,
                        help="seconds to wait between requests (default 1.0)")
    parser.add_argument("--out", default="data/raw_playstore_reviews.csv")
    args = parser.parse_args()

    records = []
    for key in args.apps:
        app_name, app_id = APPS[key]
        limit = None if key == TARGET_APP else args.max_per_star
        print(f"\n=== {app_name} ({app_id}) ===")
        try:
            info = fetch_app_info(app_id, args.lang, args.country)
            print("  listing: " + ", ".join(f"{k}={v}" for k, v in info.items()))
        except Exception as exc:
            print(f"  could not read listing details ({exc}); continuing")
        for star in (1, 2, 3, 4, 5):
            raw = crawl_star(app_id, args.lang, args.country, star, args.pause, limit)
            records.extend(to_records(raw, app_name, app_id, args.lang, args.country))
            time.sleep(args.pause)

    df = pd.DataFrame.from_records(records)
    if df.empty:
        print("\nNo reviews were returned. Check your internet connection.")
        return
    df = df.drop_duplicates(subset="review_id")
    df["review_date"] = pd.to_datetime(df["review_date"], errors="coerce")
    df = df.sort_values(["app", "review_date"], ascending=[True, False]).reset_index(drop=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")  # utf-8-sig opens cleanly in Excel
    print(f"\nSaved {len(df)} reviews to {args.out}")
    summarize(df)


if __name__ == "__main__":
    main()
