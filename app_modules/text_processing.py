"""
Text cleaning and NLP preprocessing for Moctale app reviews.

The training script and the chatbot app both call `preprocess()`, so a review
typed into the chatbot is transformed exactly like the training data.

Steps
-----
1. clean_text      : lowercase, emojis -> words, remove URLs / mentions / HTML,
                     shorten stretched letters ("gooood" -> "good"),
                     keep letters only
2. tokenize        : split on whitespace
3. remove stopwords: English (NLTK) + a small Hinglish list, but KEEP negations
                     such as "not", "no", "never", "nahi" because they flip
                     sentiment ("not good")
4. lemmatize       : WordNet lemmatizer ("crashes" -> "crash")

Hinglish words ("maza", "bekaar") are left as they are: there is no reliable
lemmatizer for them, and the vectorizers still learn from them.
"""

import html
import re

import emoji
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

_NLTK_PACKAGES = {
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
}


def ensure_nltk_data():
    """Download the small NLTK resources once if they are missing."""
    for package, path in _NLTK_PACKAGES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


ensure_nltk_data()

NEGATIONS = {
    "no", "not", "nor", "never", "none", "nothing", "nobody", "nowhere",
    "cannot", "cant", "dont", "doesnt", "didnt", "isnt", "wasnt", "arent",
    "werent", "wont", "wouldnt", "shouldnt", "couldnt", "hasnt", "havent",
    "hadnt", "aint", "without",
    # Hinglish negations
    "nahi", "nahin", "nhi", "na", "mat",
}

# Very common Hinglish function words that carry no sentiment.
HINGLISH_STOPWORDS = {
    "hai", "hain", "ho", "hota", "hoti", "hote", "tha", "thi", "the",
    "ka", "ki", "ke", "ko", "se", "me", "mein", "par", "pe",
    "ye", "yeh", "wo", "woh", "vo", "is", "us", "isme", "usme",
    "aur", "bhi", "toh", "to", "hi", "ek", "kya", "koi", "kuch",
    "jo", "ki", "ab", "app", "apps",
}

# Generic words and app names. Training uses reviews of several apps; if the
# names stayed in, a model could learn "bookmyshow" = negative instead of
# learning sentiment words.
DOMAIN_STOPWORDS = {
    "app", "apps", "application",
    "moctale", "mocktale", "imdb", "letterboxd", "letterbox", "bookmyshow",
    "bms", "justwatch", "tvtime", "tvshowtime",
}

STOPWORDS = (set(stopwords.words("english")) | HINGLISH_STOPWORDS | DOMAIN_STOPWORDS) - NEGATIONS

_lemmatizer = WordNetLemmatizer()

_URL = re.compile(r"https?://\S+|www\.\S+")
_MENTION = re.compile(r"[@#]\w+")
_HTML_TAG = re.compile(r"<[^>]+>")
_APOSTROPHE = re.compile(r"[’'`]")
_STRETCHED = re.compile(r"(.)\1{2,}")          # 3+ repeats -> 2
_NON_LETTER = re.compile(r"[^a-z\s]")
_SPACES = re.compile(r"\s+")


def clean_text(text):
    """Basic cleaning; returns lowercase letters and spaces only."""
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = _HTML_TAG.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    # 😍 -> " smiling face with heart eyes " so emojis become features
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = text.replace("_", " ").replace("-", " ")
    text = text.lower()
    text = _APOSTROPHE.sub("", text)            # don't -> dont (kept as negation)
    text = _STRETCHED.sub(r"\1\1", text)        # gooood -> good
    text = _NON_LETTER.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def tokenize(text):
    return text.split()


def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOPWORDS and (len(t) > 1 or t in NEGATIONS)]


def lemmatize(tokens):
    return [_lemmatizer.lemmatize(_lemmatizer.lemmatize(t), pos="v") for t in tokens]


def preprocess(text):
    """Full pipeline: raw review -> cleaned, lemmatized string for the vectorizers."""
    return " ".join(lemmatize(remove_stopwords(tokenize(clean_text(text)))))


def is_mostly_latin(text, threshold=0.6):
    """True when most letters are Latin script; filters out Devanagari-only reviews."""
    if not isinstance(text, str):
        return False
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False
    latin = sum(1 for ch in letters if "a" <= ch.lower() <= "z")
    return latin / len(letters) >= threshold
