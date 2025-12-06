
import re
import nltk
import spacy
import contractions
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

import warnings

# Suppress all warnings universally for maximum hiding effect
warnings.filterwarnings("ignore")

# one-time downloads (safe if already present)
nltk.download("punkt", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
nltk.download("stopwords", quiet=True)

try:
    _nlp = spacy.load("en_core_web_sm")
except Exception:
    # in case the small model isn't present; user can run: python -m spacy download en_core_web_sm
    _nlp = None

_STOP = set(stopwords.words("english"))
_LEM = WordNetLemmatizer()

def sentence_split(text: str):
    # robust sentence split via spaCy if available; fallback to NLTK
    if _nlp:
        doc = _nlp(text)
        return [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    from nltk.tokenize import sent_tokenize
    return [s.strip() for s in sent_tokenize(text) if s.strip()]

def clean_sentence(
    s: str,
    lowercase=True,
    expand_contr=True,
    remove_stop=True,
    lemmatize=True,
    min_len=3,
):
    if expand_contr:
        s = contractions.fix(s)
    if lowercase:
        s = s.lower()

    # token-level ops via simple regex split to keep speed
    tokens = re.findall(r"[A-Za-z0-9\-]+", s)

    if remove_stop:
        tokens = [t for t in tokens if t not in _STOP]

    if lemmatize:
        tokens = [_LEM.lemmatize(t) for t in tokens]

    if len(tokens) < min_len:
        return None

    return " ".join(tokens)

def preprocess_document(text: str, cfg: dict):
    sents = sentence_split(text)
    cleaned = []
    # NEW: Store indices of raw sentences that were kept
    raw_indices = []

    for i, s in enumerate(sents):
        c = clean_sentence(
            s,
            lowercase=cfg["lowercase"],
            expand_contr=cfg["expand_contractions"],
            remove_stop=cfg["remove_stopwords"],
            lemmatize=cfg["lemmatize"],
            min_len=cfg["min_sentence_len"],
        )
        if c:
            cleaned.append(c)
            # Store the original index 'i' of the raw sentence
            raw_indices.append(i)

    # return sents, cleaned # OLD
    return sents, cleaned, raw_indices # NEW: return the mapping indices