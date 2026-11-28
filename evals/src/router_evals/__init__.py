"""Zero-leakage dataset utilities, ML router training, calibration, and conformance generation."""

from router_evals.dataset import (
    BENCHMARK_BUCKETS,
    CANONICAL_CLASSES,
    DEFAULT_BENCHMARK_PATH,
    DEFAULT_TRAIN_VAL_PATH,
    BenchmarkRecord,
    LeakagePair,
    LeakageReport,
    TrainValRecord,
    check_leakage,
    compute_file_sha256,
    load_benchmark_dataset,
    load_train_val_dataset,
    normalize_for_leakage,
    tokenize_words_for_leakage,
    word_ngrams_for_jaccard,
    word_trigram_jaccard,
)

__all__ = [
    "BENCHMARK_BUCKETS",
    "CANONICAL_CLASSES",
    "DEFAULT_BENCHMARK_PATH",
    "DEFAULT_TRAIN_VAL_PATH",
    "BenchmarkRecord",
    "LeakagePair",
    "LeakageReport",
    "TrainValRecord",
    "check_leakage",
    "compute_file_sha256",
    "load_benchmark_dataset",
    "load_train_val_dataset",
    "normalize_for_leakage",
    "tokenize_words_for_leakage",
    "word_ngrams_for_jaccard",
    "word_trigram_jaccard",
]
