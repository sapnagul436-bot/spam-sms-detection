"""Text cleaning and TF-IDF feature extraction."""
import re

from sklearn.feature_extraction.text import TfidfVectorizer

URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
NUMBER_RE = re.compile(r"\d+")
SPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase text and replace URLs and numbers with placeholder tokens."""
    text = str(text).lower()
    text = URL_RE.sub(" urltoken ", text)
    text = NUMBER_RE.sub(" numtoken ", text)
    return SPACE_RE.sub(" ", text).strip()


def build_vectorizer() -> TfidfVectorizer:
    """TF-IDF over unigrams and bigrams, using clean_text as preprocessor."""
    return TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), sublinear_tf=True)
