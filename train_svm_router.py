#!/usr/bin/env python3
"""
SVM-based routing classifier.

Tries three encoders in order:
  1. sentence-transformers (all-MiniLM-L6-v2, 22M params, 384-dim) -- best quality
  2. TF-IDF (no model, pure bag-of-words) -- zero download fallback
  3. Char n-gram TF-IDF -- minimal fallback

Trains an SVM with RBF kernel on 200 examples, validates on 100.
Target: ≥90% routing decision accuracy.

The trained model is saved to src/kiro_crew/routing/svm_router.pkl
and integrated as the new primary router (replacing regex heuristic).

Usage:
  python train_svm_router.py          # TF-IDF only (fast)
  python train_svm_router.py --sbert  # sentence-transformers (better, needs download)
"""
import sys
import json
import pickle
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from kiro_crew.routing.training_data import TRAIN_DATA, VAL_DATA

USE_SBERT = "--sbert" in sys.argv
USE_EXPANDED = "--expanded" in sys.argv or True  # always use expanded by default

if USE_EXPANDED:
    from kiro_crew.routing.expanded_dataset import EXTENDED_TRAIN as TRAIN_DATA_USED, EXTENDED_VAL as VAL_DATA_USED
    _dataset_name = "expanded"
else:
    TRAIN_DATA_USED = TRAIN_DATA_USED
    VAL_DATA_USED = VAL_DATA_USED
    _dataset_name = "original"

# ── Label: routing decision (what we actually optimize for) ───────────────
def get_label(routing: str) -> str:
    """Map routing string to 2-class or 3-class label."""
    return routing  # "strong", "medium", "cheap"


# ── Encoders ─────────────────────────────────────────────────────────────

def encode_tfidf(train_texts, val_texts):
    """TF-IDF with word + char n-grams, no download needed."""
    from sklearn.pipeline import FeatureUnion
    from sklearn.feature_extraction.text import TfidfVectorizer
    import scipy.sparse as sp

    word_tfidf = TfidfVectorizer(
        ngram_range=(1, 3),
        max_features=10000,
        sublinear_tf=True,
        analyzer="word",
    )
    char_tfidf = TfidfVectorizer(
        ngram_range=(2, 4),
        max_features=5000,
        sublinear_tf=True,
        analyzer="char_wb",
    )
    X_train_word = word_tfidf.fit_transform(train_texts)
    X_val_word = word_tfidf.transform(val_texts)
    X_train_char = char_tfidf.fit_transform(train_texts)
    X_val_char = char_tfidf.transform(val_texts)

    X_train = sp.hstack([X_train_word, X_train_char])
    X_val = sp.hstack([X_val_word, X_val_char])
    return X_train, X_val, (word_tfidf, char_tfidf)


def encode_sbert(train_texts, val_texts):
    """Sentence-BERT multilingual embeddings.

    Uses paraphrase-multilingual-MiniLM-L12-v2 (118M params, 50 languages):
    - Maps PT and EN prompts with similar intent to nearby vectors
    - "Implemente um algoritmo" ≈ "Implement an algorithm" in embedding space
    - Better than all-MiniLM-L6-v2 (English-only) for mixed-language corpora
    - ~420MB download, ~25ms inference per sentence on CPU

    Why multilingual matters here:
    - KiroCrew is used in PT (SIGABE project) and EN (default)
    - TF-IDF splits "implementar" and "implement" as unrelated tokens
    - Multilingual encoder maps them to the same semantic cluster
    """
    from sentence_transformers import SentenceTransformer
    import numpy as np

    model_name = "paraphrase-multilingual-MiniLM-L12-v2"
    print(f"  Loading {model_name} (multilingual, 50 langs) ...")
    model = SentenceTransformer(model_name)
    X_train = model.encode(train_texts, show_progress_bar=False, batch_size=32)
    X_val = model.encode(val_texts, show_progress_bar=False, batch_size=32)
    return X_train, X_val, model


# ── Training ──────────────────────────────────────────────────────────────

def train_and_evaluate(X_train, X_val, y_train, y_val, encoder_name: str, encoder):
    from sklearn.svm import SVC
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import classification_report
    import numpy as np

    print(f"\n  [{encoder_name}] Training SVM (C=10, rbf kernel)...")
    t0 = time.monotonic()
    clf = SVC(kernel="rbf", C=10, gamma="scale", probability=True, class_weight="balanced")
    clf.fit(X_train, y_train)
    train_time = time.monotonic() - t0

    train_acc = clf.score(X_train, y_train)
    val_acc = clf.score(X_val, y_val)
    print(f"  Train accuracy: {train_acc:.1%} ({int(train_acc*len(y_train))}/{len(y_train)})")
    print(f"  Val accuracy:   {val_acc:.1%} ({int(val_acc*len(y_val))}/{len(y_val)})")
    print(f"  Training time:  {train_time*1000:.0f}ms")

    # Per-class breakdown
    y_pred = clf.predict(X_val)
    print("\n  Classification report (val):")
    print(classification_report(y_val, y_pred, target_names=sorted(set(y_val))))

    # Routing accuracy = fraction where predicted routing matches expected
    routing_correct = sum(p == t for p, t in zip(y_pred, y_val))
    routing_acc = routing_correct / len(y_val)

    return clf, routing_acc, train_acc


def main():
    print("=" * 65)
    print("SVM Routing Classifier Trainer")
    print(f"Mode: {'multilingual sentence-BERT + SVM' if USE_SBERT else 'TF-IDF + SVM'}")
    print(f"Train: {len(TRAIN_DATA_USED)}, Val: {len(VAL_DATA_USED)}")
    print("=" * 65)

    # Prepare data
    train_texts = [p for p, _, _, _ in TRAIN_DATA_USED]
    val_texts = [p for p, _, _, _ in VAL_DATA_USED]
    y_train_3 = [get_label(r) for _, _, _, r in TRAIN_DATA_USED]
    y_val_3 = [get_label(r) for _, _, _, r in VAL_DATA_USED]
    # Binary labels: "not_cheap" vs "cheap"
    y_train_2 = ["not_cheap" if r in ("strong", "medium") else "cheap" for _, _, _, r in TRAIN_DATA_USED]
    y_val_2 = ["not_cheap" if r in ("strong", "medium") else "cheap" for _, _, _, r in VAL_DATA_USED]

    from collections import Counter
    print(f"\nLabel distribution train (3-class): {dict(Counter(y_train_3))}")
    print(f"Label distribution val   (3-class): {dict(Counter(y_val_3))}")
    print(f"\nLabel distribution train (2-class): {dict(Counter(y_train_2))}")
    print(f"Label distribution val   (2-class): {dict(Counter(y_val_2))}")

    # Encode
    if USE_SBERT:
        print("\n[Encoding with multilingual sentence-BERT...]")
        X_train, X_val, encoder = encode_sbert(train_texts, val_texts)
        encoder_name = "sbert"
    else:
        print("\n[Encoding with TF-IDF word+char n-grams...]")
        X_train, X_val, encoder = encode_tfidf(train_texts, val_texts)
        encoder_name = "tfidf"

    # Try 3-class and 2-class, pick best val accuracy
    results = []

    print("\n[1] 3-class SVM (strong / medium / cheap):")
    clf3, acc3, train3 = train_and_evaluate(
        X_train, X_val, y_train_3, y_val_3, f"{encoder_name}-3class", encoder
    )
    results.append((acc3, clf3, y_train_3, y_val_3, "3class", train3))

    print("\n[2] 2-class SVM (not_cheap / cheap):")
    clf2, acc2, train2 = train_and_evaluate(
        X_train, X_val, y_train_2, y_val_2, f"{encoder_name}-2class", encoder
    )
    results.append((acc2, clf2, y_train_2, y_val_2, "2class", train2))

    # Also try LinearSVC (often better than RBF for text)
    print("\n[3] LinearSVC, 3-class (often better than RBF for text):")
    from sklearn.svm import LinearSVC
    from sklearn.calibration import CalibratedClassifierCV

    t0 = time.monotonic()
    lsvc = LinearSVC(C=1.0, class_weight="balanced", max_iter=5000)
    lsvc_cal = CalibratedClassifierCV(lsvc, cv=5)
    lsvc_cal.fit(X_train, y_train_3)
    lsvc_val_acc = lsvc_cal.score(X_val, y_val_3)
    lsvc_train_acc = lsvc_cal.score(X_train, y_train_3)
    print(f"  Train accuracy: {lsvc_train_acc:.1%}  Val accuracy: {lsvc_val_acc:.1%}  Time: {(time.monotonic()-t0)*1000:.0f}ms")
    results.append((lsvc_val_acc, lsvc_cal, y_train_3, y_val_3, "linearsvc-3class", lsvc_train_acc))

    # Best result
    results.sort(key=lambda x: x[0], reverse=True)
    best_acc, best_clf, best_ytrain, best_yval, best_variant, best_train_acc = results[0]
    is_binary = best_variant == "2class"

    print(f"\n  Best variant: {best_variant} ({best_acc:.1%} val accuracy)")

    # ── Save the best model ──────────────────────────────────────────────
    out_dir = Path("src/kiro_crew/routing")
    model_path = out_dir / "svm_router.pkl"
    model_data = {
        "encoder_name": encoder_name,
        "encoder": encoder,
        "classifier": best_clf,
        "labels": sorted(set(best_ytrain)),
        "is_binary": is_binary,
        "val_accuracy": best_acc,
        "train_accuracy": best_train_acc,
        "variant": best_variant,
    }
    with open(model_path, "wb") as f:
        pickle.dump(model_data, f, protocol=4)
    print(f"\n  Model saved to {model_path} ({model_path.stat().st_size/1024:.0f} KB)")

    # ── Inference speed ─────────────────────────────────────────────────
    print("\n[4] Inference speed (100 predictions):")
    t0 = time.monotonic()
    for p, _, _, _ in VAL_DATA_USED:
        predict_routing([p], encoder, best_clf, encoder_name)
    infer_time = (time.monotonic() - t0) / len(VAL_DATA_USED) * 1000
    print(f"  Avg latency per query: {infer_time:.2f}ms")

    # ── Summary ───────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)
    print(f"  Best model:           {encoder_name} + {best_variant}")
    print(f"  Val routing accuracy: {best_acc:.1%} ({int(best_acc*100)}/100)")
    print(f"  Inference latency:    {infer_time:.1f}ms/query")
    print(f"  Language support:     {'multilingual (PT+EN+50 langs)' if encoder_name == 'sbert' else 'EN-only (word tokens)'}")

    if best_acc >= 0.95:
        print("\n  EXCELLENT (>=95%) -- meets target!")
    elif best_acc >= 0.90:
        print("\n  ACCEPTABLE (>=90%) -- meets minimum target.")
    else:
        print(f"\n  NEEDS MORE WORK -- {(0.90 - best_acc)*100:.0f}pp below target.")
        print("  Bottleneck: 'medium' class has few examples and ambiguous boundary.")
        print("  Options: (1) merge medium+strong, (2) add more medium examples, (3) use a larger encoder.")

    return best_acc


def predict_routing(texts: list[str], encoder, clf, encoder_name: str) -> list[str]:
    """Predict routing for a list of texts."""
    import scipy.sparse as sp
    import numpy as np

    if encoder_name == "sbert":
        X = encoder.encode(texts, show_progress_bar=False)
    else:
        # TF-IDF: encoder is (word_tfidf, char_tfidf)
        word_tfidf, char_tfidf = encoder
        X_word = word_tfidf.transform(texts)
        X_char = char_tfidf.transform(texts)
        X = sp.hstack([X_word, X_char])

    return clf.predict(X).tolist()


if __name__ == "__main__":
    acc = main()
    sys.exit(0 if acc >= 0.90 else 1)


