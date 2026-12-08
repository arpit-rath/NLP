# 🎬 Moctale Review Sentiment Analyzer

Sentiment analysis of real user reviews of **Moctale**, an Indian movie and TV discovery platform, served through a simple chatbot: type a review, press send, and three machine learning models classify it as **Positive**, **Neutral** or **Negative**.

The project follows the full workflow: **crawl → tabular data → cleaning → preprocessing → model building → evaluation → deployment**.

## Data source

Google Play Store reviews, collected with `playstore_review_crawler.py` (uses the open-source `google-play-scraper` library).

| App | Play Store package | Role |
|---|---|---|
| **Moctale** | `moctale.android.app` | Target app: all reviews collected |
| IMDb | `com.imdb.mobile` | Similar app: up to 1,500 reviews per star rating |
| Letterboxd | `com.letterboxd.letterboxd` | Similar app |
| BookMyShow | `com.bt.bms` | Similar app |
| JustWatch | `com.justwatch.justwatch` | Similar app |
| TV Time | `com.tozelabs.tvshowtime` | Similar app |

**Why similar apps?** Moctale is rated about 4.8 stars. Of its 2,782 usable reviews, 96% were positive, with only 80 negative and 33 neutral. A model that always answers "Positive" scored 95.9% accuracy on them, and models trained on Moctale alone learned almost nothing about the other two classes (Neutral F1 = 0). Reviews of similar movie and TV apps use the same vocabulary (ratings, watchlists, ads, logins, crashes) and add thousands of negative and neutral examples. App names are removed during preprocessing so the models cannot learn shortcuts such as "this app's name means negative".

**Labels** come from the reviewer's own star rating, so no manual annotation is needed:

| Stars | Sentiment |
|---|---|
| 1–2 | Negative |
| 3 | Neutral |
| 4–5 | Positive |

The crawler collects each star rating separately so the rarer 1–3 star reviews are captured, and it stores no usernames or profile pictures.

## Pipeline

1. **Crawling** (`playstore_review_crawler.py`): pages through the reviews 200 at a time with a pause between requests and retries on failure. Output: `data/raw_playstore_reviews.csv`.
2. **Cleaning** (`train_models.py`): removes empty reviews, duplicate IDs, reviews not written in Latin script, and duplicate texts (so the same text cannot appear in both training and test data).
   The 80:20 split is stratified by app and sentiment, and every metric is reported twice: on the whole test set and on the **Moctale reviews only**.
3. **Preprocessing** (`app_modules/text_processing.py`): lowercasing; HTML, URL and mention removal; emojis converted to words (😍 → "smiling face with heart eyes"); stretched letters shortened ("gooood" → "good"); English and Hinglish stopword removal that **keeps negations** ("not", "nahi") because they flip sentiment; WordNet lemmatization.
4. **Models**: three pipelines trained on the same stratified 80:20 split.

| Model | Features | Classifier |
|---|---|---|
| Bag of Words | Word counts (`CountVectorizer`) | Multinomial Naive Bayes |
| TF-IDF | Term frequency × inverse document frequency (`TfidfVectorizer`) | Multinomial Naive Bayes |
| Naive Bayes (Bernoulli) | Word present or absent (`CountVectorizer(binary=True)`) | Bernoulli Naive Bayes |

5. **Tuning**: smoothing `alpha` and n-gram range (unigrams or unigrams + bigrams) are chosen by stratified 5-fold cross-validation on the training set, scored by macro-F1. Each model is tuned with and without balanced class weights, and the better version is kept, because most reviews are positive.
6. **Evaluation**: accuracy, per-class precision / recall / F1, macro-F1 and confusion matrices on the untouched test set, compared against a baseline that always predicts the most common class.
7. **Chatbot** (`app.py`): a single Streamlit chat screen with a text box and send button. It shows each model's prediction and confidence, and the final answer is the **majority vote** of the three models (if all three disagree, the most confident model is used).

## Results

## Project structure

```
├── playstore_review_crawler.py   # step 1: collect reviews
├── train_models.py               # steps 2-6: clean, preprocess, train, evaluate, save
├── app.py                        # step 7: chatbot interface
├── app_modules/
│   ├── text_processing.py        # cleaning + preprocessing (shared by training and app)
│   └── predict.py                # loads models, majority vote
├── data/
│   ├── raw_playstore_reviews.csv
│   └── cleaned_reviews.csv
├── models/                       # three trained pipelines + model_info.json
├── outputs/                      # metrics, classification reports, top words, errors
├── figures/                      # dataset overview, confusion matrices, comparison chart
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt

python playstore_review_crawler.py   # 1. collect reviews (a few minutes)
python train_models.py               # 2. clean, train and evaluate
streamlit run app.py                 # 3. open the chatbot at http://localhost:8501
```

On first run, NLTK downloads its stopword and WordNet data (a few MB).

## Limitations

- **Star ratings are not pure sentiment.** A 5-star review can contain a complaint, and a 1-star review can be about a single bug.
- **Class imbalance.** Moctale is rated about 4.8 stars, so negative and neutral reviews are a small share of its data. Macro-F1 is reported for this reason.
- **Borrowed data.** Reviews of other apps fix the imbalance but bring some topics Moctale doesn't have (for example ticket refunds on BookMyShow). The Moctale-only test results show how well this transfers.
- **Neutral is the hardest class.** 3-star reviews mix praise and criticism, which word-frequency models handle poorly.
- **Naive Bayes ignores word order**, so sarcasm and contrast ("good idea but buggy") are difficult. Bigrams help only partly.
- **Hinglish spelling varies** ("maza" / "maja"), which splits the same word into several features.
