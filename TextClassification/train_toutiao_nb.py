from __future__ import annotations

import argparse
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Sequence

try:
    import jieba  # type: ignore
except ModuleNotFoundError:
    jieba = None

try:
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.model_selection import train_test_split
except ModuleNotFoundError as exc:
    raise SystemExit(
        "This script needs scikit-learn for evaluation. Install it first."
    ) from exc


DATASET_PATH = (
    Path(__file__).resolve().parent
    / "Dataset"
    / "toutiao-text-classfication-dataset"
    / "toutiao_cat_data.txt"
)

TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")


def normalize_text(text: str) -> str:
    return " ".join(text.replace(",", " ").replace("\uFF0C", " ").split())


def char_tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for chunk in TOKEN_PATTERN.findall(text):
        if re.fullmatch(r"[\u4e00-\u9fff]+", chunk):
            tokens.extend(list(chunk))
        else:
            tokens.append(chunk.lower())
    return tokens


def jieba_tokenize(text: str) -> list[str]:
    assert jieba is not None
    tokens: list[str] = []
    for word in jieba.lcut(text):
        word = word.strip().lower()
        if not word:
            continue
        if not TOKEN_PATTERN.fullmatch(word):
            continue
        tokens.append(word)
    return tokens


def tokenize(text: str, tokenizer: str) -> list[str]:
    text = normalize_text(text)
    if tokenizer == "jieba":
        return jieba_tokenize(text)
    return char_tokenize(text)


def load_toutiao_data(
    path: Path, tokenizer: str, limit: int | None = None
) -> tuple[list[str], list[list[str]], list[str]]:
    labels: list[str] = []
    documents: list[list[str]] = []
    raw_texts: list[str] = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("_!_")
            if len(parts) != 5:
                continue

            _, _, label, title, keywords = parts
            text = f"{title} {keywords}".strip()
            tokens = tokenize(text, tokenizer)
            if not tokens:
                continue

            labels.append(label)
            documents.append(tokens)
            raw_texts.append(text)

            if limit is not None and len(labels) >= limit:
                break

    return labels, documents, raw_texts


class MultinomialNaiveBayes:
    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self.class_count: Counter[str] = Counter()
        self.word_count: dict[str, Counter[str]] = defaultdict(Counter)
        self.total_words_in_class: Counter[str] = Counter()
        self.vocab: set[str] = set()
        self.prior_prob: dict[str, float] = {}
        self.labels_: list[str] = []
        self._denominator: dict[str, float] = {}

    def fit(self, documents: Sequence[Sequence[str]], labels: Sequence[str]) -> None:
        for label, tokens in zip(labels, documents):
            self.class_count[label] += 1
            for token in tokens:
                self.vocab.add(token)
                self.word_count[label][token] += 1
                self.total_words_in_class[label] += 1

        total_docs = len(labels)
        self.labels_ = sorted(self.class_count)
        vocab_size = len(self.vocab) + 1

        for label in self.labels_:
            self.prior_prob[label] = self.class_count[label] / total_docs
            self._denominator[label] = (
                self.total_words_in_class[label] + self.alpha * vocab_size
            )

    def predict_one(self, tokens: Sequence[str]) -> tuple[str, dict[str, float]]:
        scores: dict[str, float] = {}

        for label in self.labels_:
            score = math.log(self.prior_prob[label])
            denominator = self._denominator[label]

            for token in tokens:
                numerator = self.word_count[label][token] + self.alpha
                score += math.log(numerator / denominator)

            scores[label] = score

        best_label = max(scores, key=scores.get)
        return best_label, scores

    def predict(self, documents: Sequence[Sequence[str]]) -> list[str]:
        return [self.predict_one(tokens)[0] for tokens in documents]


def show_examples(
    model: MultinomialNaiveBayes,
    labels: Sequence[str],
    documents: Sequence[Sequence[str]],
    raw_texts: Sequence[str],
) -> None:
    print("\nSample predictions:")
    for truth, tokens, raw_text in zip(labels, documents, raw_texts):
        pred, scores = model.predict_one(tokens)
        print(f"- text: {raw_text[:60]}")
        print(f"  true={truth}, pred={pred}, score={scores[pred]:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the handwritten Naive Bayes classifier on Toutiao data."
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Use only the first N rows."
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2, help="Proportion of test set."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--alpha", type=float, default=1.0, help="Laplace smoothing coefficient."
    )
    parser.add_argument(
        "--tokenizer",
        choices=["auto", "char", "jieba"],
        default="auto",
        help="Tokenization mode.",
    )
    parser.add_argument(
        "--show-examples",
        type=int,
        default=5,
        help="How many prediction examples to print.",
    )
    args = parser.parse_args()

    if not DATASET_PATH.exists():
        raise SystemExit(f"Dataset not found: {DATASET_PATH}")

    if args.tokenizer == "auto":
        tokenizer = "jieba" if jieba is not None else "char"
    else:
        tokenizer = args.tokenizer

    if tokenizer == "jieba" and jieba is None:
        raise SystemExit("Tokenizer 'jieba' requested, but jieba is not installed.")

    print(f"Dataset: {DATASET_PATH}")
    print(f"Tokenizer: {tokenizer}")
    print(f"Limit: {args.limit if args.limit is not None else 'all rows'}")

    labels, documents, raw_texts = load_toutiao_data(
        DATASET_PATH, tokenizer=tokenizer, limit=args.limit
    )
    print(f"Loaded samples: {len(labels)}")
    print(f"Class distribution: {dict(sorted(Counter(labels).items()))}")

    indices = list(range(len(labels)))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=labels,
    )

    train_docs = [documents[i] for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    test_docs = [documents[i] for i in test_idx]
    test_labels = [labels[i] for i in test_idx]
    test_raw_texts = [raw_texts[i] for i in test_idx]

    model = MultinomialNaiveBayes(alpha=args.alpha)
    model.fit(train_docs, train_labels)
    predictions = model.predict(test_docs)

    acc = accuracy_score(test_labels, predictions)
    print(f"\nTest accuracy: {acc:.4%}")
    print("\nClassification report:")
    print(classification_report(test_labels, predictions, digits=4, zero_division=0))

    if args.show_examples > 0:
        random.seed(args.seed)
        sample_indices = list(range(len(test_docs)))
        random.shuffle(sample_indices)
        pick = sample_indices[: args.show_examples]
        show_examples(
            model,
            [test_labels[i] for i in pick],
            [test_docs[i] for i in pick],
            [test_raw_texts[i] for i in pick],
        )


if __name__ == "__main__":
    main()
