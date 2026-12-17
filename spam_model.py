"""Shared code for the spam detector: text cleaning, training, and checked prediction.

Used by train_and_save.py (to build model.joblib) and by app.py (to answer in the web app),
so the app cleans a message in exactly the same way as the training data was cleaned.
"""
import string
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).parent
MODEL_PATH = HERE / "model.joblib"
DATA_PATH = HERE / "sms_messages.csv"
RANDOM_STATE = 42
MAX_CHARS = 1000


def clean_text(text):
    """Lowercase, remove punctuation, collapse whitespace (same as Task 2)."""
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


def train(data_path=DATA_PATH):
    """Train TF-IDF + Logistic Regression exactly as in Task 2. Returns (model, metrics)."""
    df = pd.read_csv(data_path)
    df["clean"] = df["message"].apply(clean_text)
    # Remove repeated copies first, so the same message is never in both train and test.
    data = df.drop_duplicates("clean").reset_index(drop=True)
    X_train, X_test, y_train, y_test = train_test_split(
        data["clean"], data["label"], test_size=0.2, stratify=data["label"], random_state=RANDOM_STATE
    )
    # The pipeline keeps the vectorizer and the classifier together in one file.
    # It is fitted on the training messages only; the test messages are only transformed.
    model = make_pipeline(
        TfidfVectorizer(),
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    )
    model.fit(X_train, y_train)

    pred = model.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, pred, pos_label="spam", average="binary"
    )
    metrics = {
        "messages": int(len(df)),
        "unique_messages": int(len(data)),
        "train": int(len(X_train)),
        "test": int(len(X_test)),
        "precision_spam": float(precision),
        "recall_spam": float(recall),
        "f1_spam": float(f1),
        "accuracy": float(accuracy_score(y_test, pred)),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=["ham", "spam"]).tolist(),
    }
    return model, metrics


def load_model():
    """Load model.joblib. If it is missing or was saved with another scikit-learn
    version, train it again from sms_messages.csv (this takes about a second)."""
    try:
        return joblib.load(MODEL_PATH)
    except Exception as error:  # missing file, or a version mismatch when unpickling
        if not DATA_PATH.exists():
            raise SystemExit(
                "model.joblib could not be loaded and sms_messages.csv is missing. "
                "Put sms_messages.csv next to app.py and run: python train_and_save.py"
            ) from error
        print(f"model.joblib not usable ({type(error).__name__}); training it again...")
        model, _ = train()
        joblib.dump(model, MODEL_PATH)
        return model


def check_message(message):
    """Return (cleaned_text, None) if the message can be classified,
    or (None, helpful_message) if it cannot."""
    if message is None or not str(message).strip():
        return None, "Please type a message first. The box is empty."
    message = str(message).strip()
    if len(message) > MAX_CHARS:
        return None, (
            f"That message is too long: {len(message):,} characters. "
            f"Please shorten it to {MAX_CHARS:,} characters or fewer."
        )
    cleaned = clean_text(message)
    if not any(ch.isalpha() for ch in cleaned):
        return None, (
            "I could not find any words in that message. "
            "Please type a sentence with letters, not only numbers or symbols."
        )
    return cleaned, None


def predict(model, message):
    """Classify one message. Returns a dict that always has 'ok'.

    ok=False -> 'error' holds a helpful message (nothing was predicted).
    ok=True  -> 'label', 'spam_probability', and 'known_words' / 'unknown_words'.
    """
    cleaned, problem = check_message(message)
    if problem:
        return {"ok": False, "error": problem}

    vectorizer = model.named_steps["tfidfvectorizer"]
    analyse = vectorizer.build_analyzer()
    words = list(dict.fromkeys(analyse(cleaned)))
    known = [w for w in words if w in vectorizer.vocabulary_]
    unknown = [w for w in words if w not in vectorizer.vocabulary_]

    spam_column = list(model.classes_).index("spam")
    probability = float(model.predict_proba([cleaned])[0, spam_column])
    return {
        "ok": True,
        "label": str(model.predict([cleaned])[0]),
        "spam_probability": probability,
        "known_words": known,
        "unknown_words": unknown,
    }
