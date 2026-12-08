"""
Moctale Review Sentiment Analyzer: training and evaluation
==========================================================

Input : data/raw_playstore_reviews.csv  (from playstore_review_crawler.py)
Output: data/cleaned_reviews.csv
        models/*.joblib, models/model_info.json
        outputs/model_comparison.csv, outputs/classification_reports.txt,
        outputs/top_words.csv, outputs/misclassified_examples.csv
        figures/*.png

Data
----
Play Store reviews of Moctale plus five similar movie / TV apps (IMDb,
Letterboxd, BookMyShow, JustWatch, TV Time). Moctale alone is ~96% positive,
so the other apps supply the negative and neutral examples. Results are
reported twice: on the whole test set and on the Moctale reviews in it.

Three models, all trained and tested on the same split
------------------------------------------------------
1. Bag of Words  : CountVectorizer (word counts)     + Multinomial Naive Bayes
2. TF-IDF        : TfidfVectorizer (weighted counts) + Multinomial Naive Bayes
3. Naive Bayes   : CountVectorizer(binary=True)      + Bernoulli Naive Bayes
                   (only whether a word appears, not how often)

The final chatbot answer is the majority vote of the three.

Method
------
* Stratified 80:20 train/test split (stratified by app and sentiment, so every
  app keeps the same share of each class in both parts). The test set is
  never used for tuning.
* For each model, the smoothing alpha and the n-gram range are tuned with
  stratified 5-fold cross-validation on the training set, scored by macro-F1
  (macro-F1 treats the small Negative and Neutral classes as equally important
  as the large Positive class).
* Class imbalance: each model is tuned twice, once as-is and once with
  "balanced" sample weights (rare classes count more). The version with the
  better cross-validation macro-F1 is kept.

Usage
-----
    python train_models.py
    python train_models.py --data data/raw_playstore_reviews.csv
"""

import argparse
import json
import os
import time

import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import BernoulliNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app_modules.predict import MODEL_FILES, majority_vote  # noqa: E402
from app_modules.text_processing import is_mostly_latin, preprocess  # noqa: E402

LABELS = {1: "Negative", 2: "Negative", 3: "Neutral", 4: "Positive", 5: "Positive"}
CLASS_ORDER = ["Negative", "Neutral", "Positive"]
COLORS = {"Negative": "#E03131", "Neutral": "#868E96", "Positive": "#2F9E44"}
TARGET_APP = "Moctale"
SEED = 42


# --------------------------------------------------------------------------
# 1. Load and clean
# --------------------------------------------------------------------------
def load_and_clean(path):
    print(f"Loading {path}")
    df = pd.read_csv(path)
    if "app" not in df:                       # file from the Moctale-only crawler
        df["app"] = TARGET_APP
    steps = [("Raw reviews", len(df))]

    df = df.dropna(subset=["review_text", "rating"])
    df["review_text"] = df["review_text"].astype(str).str.strip()
    df = df[df["review_text"].str.len() > 0]
    steps.append(("After removing empty reviews", len(df)))

    if "review_id" in df:
        df = df.drop_duplicates(subset="review_id")
    steps.append(("After removing duplicate review IDs", len(df)))

    df = df[df["review_text"].apply(is_mostly_latin)]
    steps.append(("After removing non-Latin-script reviews", len(df)))

    df["rating"] = df["rating"].astype(int)
    df["sentiment"] = df["rating"].map(LABELS)

    print("Preprocessing text ...")
    df["processed_text"] = df["review_text"].apply(preprocess)
    df = df[df["processed_text"].str.len() > 0]
    steps.append(("After removing reviews with no words left", len(df)))

    # The same processed text in both train and test would inflate scores,
    # so keep one row per processed text, labelled with its most common label.
    # Moctale rows are kept first so its reviews survive de-duplication.
    majority = (df.groupby("processed_text")["sentiment"]
                  .agg(lambda s: s.value_counts().index[0]))
    df = (df.assign(_is_target=df["app"].eq(TARGET_APP))
            .sort_values("_is_target", ascending=False)
            .drop_duplicates(subset="processed_text")
            .drop(columns="_is_target")
            .copy())
    df["sentiment"] = df["processed_text"].map(majority)
    steps.append(("After removing duplicate texts", len(df)))

    print("\nCleaning steps:")
    for name, n in steps:
        print(f"  {name:<45} {n:>7}")
    return df.reset_index(drop=True), steps


# --------------------------------------------------------------------------
# 2. Models
# --------------------------------------------------------------------------
def build_pipelines():
    return {
        "Bag of Words": Pipeline([
            ("vectorizer", CountVectorizer(min_df=2)),
            ("clf", MultinomialNB()),
        ]),
        "TF-IDF": Pipeline([
            ("vectorizer", TfidfVectorizer(min_df=2, max_df=0.9, sublinear_tf=True)),
            ("clf", MultinomialNB()),
        ]),
        "Naive Bayes (Bernoulli)": Pipeline([
            ("vectorizer", CountVectorizer(min_df=2, binary=True)),
            ("clf", BernoulliNB()),
        ]),
    }


PARAM_GRID = {
    "vectorizer__ngram_range": [(1, 1), (1, 2)],
    "clf__alpha": [0.001, 0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0],
}


def tune(name, pipe, X_train, y_train):
    """Grid search with and without balanced weights; keep the better one."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    best = None
    for weighting in ("none", "balanced"):
        fit_params = {}
        if weighting == "balanced":
            fit_params["clf__sample_weight"] = compute_sample_weight("balanced", y_train)
        search = GridSearchCV(pipe, PARAM_GRID, scoring="f1_macro", cv=cv, n_jobs=-1)
        search.fit(X_train, y_train, **fit_params)
        print(f"  {name:<25} weights={weighting:<9} CV macro-F1={search.best_score_:.4f} "
              f"params={search.best_params_}")
        if best is None or search.best_score_ > best["cv_macro_f1"]:
            best = {
                "estimator": search.best_estimator_,
                "cv_macro_f1": float(search.best_score_),
                "params": search.best_params_,
                "weighting": weighting,
            }
    return best


# --------------------------------------------------------------------------
# 3. Evaluation helpers
# --------------------------------------------------------------------------
def metrics_row(name, scope, y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_ORDER, zero_division=0)
    row = {
        "model": name,
        "test_set": scope,
        "n_reviews": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": p.mean(),
        "macro_recall": r.mean(),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=CLASS_ORDER, zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=CLASS_ORDER, zero_division=0),
    }
    for cls, pi, ri, fi in zip(CLASS_ORDER, p, r, f):
        row[f"{cls.lower()}_precision"] = pi
        row[f"{cls.lower()}_recall"] = ri
        row[f"{cls.lower()}_f1"] = fi
    return row


def plot_confusion(y_true, y_pred, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_ORDER).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_dataset(df, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    by_app = pd.crosstab(df["app"], df["sentiment"]).reindex(columns=CLASS_ORDER, fill_value=0)
    by_app = by_app.loc[by_app.sum(axis=1).sort_values().index]
    by_app.plot.barh(stacked=True, ax=axes[0], color=[COLORS[c] for c in CLASS_ORDER], width=0.7)
    axes[0].set_title("Reviews by app")
    axes[0].set_xlabel("Reviews")
    axes[0].set_ylabel("")
    axes[0].legend(frameon=False, fontsize=8)

    counts = df["sentiment"].value_counts().reindex(CLASS_ORDER)
    axes[1].bar(CLASS_ORDER, counts, color=[COLORS[c] for c in CLASS_ORDER])
    axes[1].set_title("Sentiment label (all apps)")
    for i, v in enumerate(counts):
        axes[1].text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)

    lengths = df["review_text"].str.split().str.len().clip(upper=150)
    axes[2].hist(lengths, bins=30, color="#4C6EF5")
    axes[2].set_title("Review length (words, capped at 150)")
    axes[2].set_xlabel("Words")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(results_df, path):
    metrics = ["accuracy", "macro_f1", "negative_f1", "neutral_f1", "positive_f1"]
    names = ["Accuracy", "Macro-F1", "Negative F1", "Neutral F1", "Positive F1"]
    scopes = list(results_df["test_set"].unique())
    fig, axes = plt.subplots(1, len(scopes), figsize=(7 * len(scopes), 4.2), squeeze=False)
    for ax, scope in zip(axes[0], scopes):
        sub = results_df[results_df["test_set"] == scope]
        x = np.arange(len(metrics))
        width = 0.8 / len(sub)
        for i, (_, row) in enumerate(sub.iterrows()):
            ax.bar(x + i * width, [row[m] for m in metrics], width, label=row["model"])
        ax.set_xticks(x + width * (len(sub) - 1) / 2)
        ax.set_xticklabels(names, fontsize=9)
        ax.set_ylim(0, 1)
        ax.set_title(f"Test set: {scope} ({int(sub['n_reviews'].iloc[0])} reviews)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def top_words(pipe, n=15):
    """Words most characteristic of each class (log-probability vs. other classes)."""
    vocab = np.array(pipe.named_steps["vectorizer"].get_feature_names_out())
    clf = pipe.named_steps["clf"]
    logp = clf.feature_log_prob_
    rows = []
    for i, cls in enumerate(clf.classes_):
        others = np.delete(logp, i, axis=0).mean(axis=0)
        score = logp[i] - others
        for rank, j in enumerate(np.argsort(score)[::-1][:n], start=1):
            rows.append({"class": cls, "rank": rank, "word": vocab[j], "score": round(float(score[j]), 3)})
    return rows


def slug(name):
    return MODEL_FILES[name].replace(".joblib", "") if name in MODEL_FILES else "majority_vote"


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw_playstore_reviews.csv")
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()

    for d in ("data", "models", "outputs", "figures"):
        os.makedirs(d, exist_ok=True)
    start = time.time()

    # 1. Clean
    df, steps = load_and_clean(args.data)
    df.to_csv("data/cleaned_reviews.csv", index=False, encoding="utf-8-sig")
    plot_dataset(df, "figures/dataset_overview.png")

    by_app = pd.crosstab(df["app"], df["sentiment"], margins=True).reindex(
        columns=CLASS_ORDER + ["All"], fill_value=0)
    print("\nReviews after cleaning, by app and sentiment:")
    print(by_app.to_string())
    counts = df["sentiment"].value_counts().reindex(CLASS_ORDER).fillna(0).astype(int)
    if (counts < 10).any():
        raise SystemExit("A class has fewer than 10 reviews; collect more data before training.")

    # 2. Split, stratified by app + sentiment where every group is big enough
    strata = df["app"] + "|" + df["sentiment"]
    if strata.value_counts().min() < 2:
        strata = df["sentiment"]
    train_idx, test_idx = train_test_split(
        df.index, test_size=args.test_size, stratify=strata, random_state=SEED)
    X_train, y_train = df.loc[train_idx, "processed_text"], df.loc[train_idx, "sentiment"]
    X_test, y_test = df.loc[test_idx, "processed_text"], df.loc[test_idx, "sentiment"]
    target_mask = (df.loc[test_idx, "app"] == TARGET_APP).to_numpy()
    print(f"\nTrain: {len(X_train)}   Test: {len(X_test)} "
          f"(of which {target_mask.sum()} are {TARGET_APP} reviews)")

    # 3. Tune and train
    print("\nTuning (5-fold CV on the training set):")
    tuned = {name: tune(name, pipe, X_train, y_train)
             for name, pipe in build_pipelines().items()}

    # 4. Predict on the untouched test set
    preds, probas = {}, {}
    for name, info in tuned.items():
        preds[name] = info["estimator"].predict(X_test)
        probas[name] = info["estimator"].predict_proba(X_test).max(axis=1)
    preds["Majority vote"] = np.array([
        majority_vote([(preds[m][i], probas[m][i]) for m in tuned])[0]
        for i in range(len(X_test))])

    # 5. Score on the whole test set and on the Moctale part of it
    scopes = {"All apps": np.ones(len(X_test), dtype=bool)}
    if target_mask.sum() > 0:
        scopes[TARGET_APP] = target_mask
    y_true = y_test.to_numpy()
    rows, reports = [], []
    for scope, mask in scopes.items():
        for name, pred in preds.items():
            rows.append(metrics_row(name, scope, y_true[mask], pred[mask]))
            reports.append(f"===== {name} | test set: {scope} =====\n" +
                           classification_report(y_true[mask], pred[mask], labels=CLASS_ORDER,
                                                 digits=4, zero_division=0))
            suffix = "" if scope == "All apps" else "_" + scope.lower()
            plot_confusion(y_true[mask], pred[mask], f"{name} ({scope})",
                           f"figures/confusion_{slug(name)}{suffix}.png")
        common = pd.Series(y_train).value_counts().index[0]
        rows.append(metrics_row(f"Baseline (always {common})", scope,
                                y_true[mask], [common] * int(mask.sum())))

    results = pd.DataFrame(rows)
    results.round(4).to_csv("outputs/model_comparison.csv", index=False)
    with open("outputs/classification_reports.txt", "w", encoding="utf-8") as f:
        f.write("\n\n".join(reports))
    plot_comparison(results[~results["model"].str.startswith("Baseline")],
                    "figures/model_comparison.png")

    # Misclassified examples for error analysis
    test_df = df.loc[test_idx, ["app", "review_text", "rating", "sentiment"]].copy()
    for name, pred in preds.items():
        test_df[f"pred_{slug(name)}"] = pred
    test_df[test_df["pred_majority_vote"] != test_df["sentiment"]].to_csv(
        "outputs/misclassified_examples.csv", index=False, encoding="utf-8-sig")

    # Top words (TF-IDF model)
    pd.DataFrame(top_words(tuned["TF-IDF"]["estimator"])).to_csv(
        "outputs/top_words.csv", index=False)

    # 6. Save models
    for name, info in tuned.items():
        joblib.dump(info["estimator"], os.path.join("models", MODEL_FILES[name]))

    def result(model, scope):
        hit = results[(results["model"] == model) & (results["test_set"] == scope)]
        if hit.empty:
            return None
        return {k: round(float(v), 4) for k, v in hit.iloc[0].items()
                if k not in ("model", "test_set")}

    model_info = {
        "trained_on": time.strftime("%Y-%m-%d %H:%M"),
        "data_file": args.data,
        "scikit_learn_version": sklearn.__version__,
        "cleaning_steps": dict(steps),
        "reviews_by_app_and_sentiment": {
            app: {c: int(by_app.loc[app, c]) for c in CLASS_ORDER}
            for app in by_app.index if app != "All"},
        "class_counts": counts.to_dict(),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "moctale_test_size": int(target_mask.sum()),
        "models": {
            name: {
                "file": MODEL_FILES[name],
                "params": {k: (list(v) if isinstance(v, tuple) else v)
                           for k, v in info["params"].items()},
                "class_weighting": info["weighting"],
                "cv_macro_f1": round(info["cv_macro_f1"], 4),
                "test_all_apps": result(name, "All apps"),
                "test_moctale": result(name, TARGET_APP),
            } for name, info in tuned.items()
        },
        "majority_vote": {
            "test_all_apps": result("Majority vote", "All apps"),
            "test_moctale": result("Majority vote", TARGET_APP),
        },
    }
    with open("models/model_info.json", "w", encoding="utf-8") as f:
        json.dump(model_info, f, indent=2)

    # 7. Print summary
    cols = ["model", "accuracy", "macro_f1", "negative_f1", "neutral_f1", "positive_f1"]
    for scope in scopes:
        sub = results[results["test_set"] == scope]
        print(f"\nTest-set results: {scope} ({int(sub['n_reviews'].iloc[0])} reviews)")
        print(sub[cols].round(4).to_string(index=False))
    print(f"\nSaved models to models/, reports to outputs/, charts to figures/ "
          f"({time.time() - start:.0f}s)")


if __name__ == "__main__":
    main()
