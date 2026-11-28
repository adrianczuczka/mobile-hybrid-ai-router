"""Strict dataset loaders, SHA-256 helpers, and short-prompt-safe leakage verification."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from router_core.features import normalize_text
from router_core.types import INTENT_CLASS_ORDER, PiiCategory

CANONICAL_CLASSES: tuple[str, ...] = tuple(c.value for c in INTENT_CLASS_ORDER)

BENCHMARK_BUCKETS: tuple[str, ...] = (
    "rewrite_summarize",
    "classification_extraction",
    "simple_static_qa",
    "live_web_freshness",
    "multi_step_synthesis",
    "edge_cases",
)

EDGE_CASE_TAGS: frozenset[str] = frozenset(
    {
        "tricky_negative_year",
        "tricky_negative_comparison",
        "pii_local",
        "pii_cloud_redactable",
        "code_unicode_local",
        "code_unicode_cloud",
        "borderline_cascade_local",
        "borderline_cascade_cloud",
        "subtle_freshness_no_keywords",
        "subtle_research_no_keywords",
        "oversized_context",
    }
)

_VALID_PII_CATEGORIES: frozenset[str] = frozenset(c.value for c in PiiCategory)
_TRAIN_ID_RE = re.compile(r"^tv_[0-9]{4}$")
_BENCH_ID_RE = re.compile(r"^bm_[0-9]{3}$")
_UNICODE_WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)?", flags=re.UNICODE)

REPO_ROOT: Path = Path(__file__).resolve().parents[3]
DEFAULT_TRAIN_VAL_PATH: Path = REPO_ROOT / "evals" / "datasets" / "router_train_val.jsonl"
DEFAULT_BENCHMARK_PATH: Path = REPO_ROOT / "evals" / "datasets" / "benchmark_prompts.jsonl"


@dataclass(frozen=True)
class TrainValRecord:
    id: str
    prompt: str
    intent_class: str
    binary_target: str
    category: str
    tricky_negative: bool
    notes: str


@dataclass(frozen=True)
class BenchmarkRecord:
    id: str
    bucket: str
    prompt: str
    expected_target: str
    expected_intent: str
    expected_target_strict_local: str
    requires_web_search: bool
    has_pii: bool
    pii_categories: tuple[str, ...]
    edge_case_tag: str | None
    reference_criteria: str
    notes: str


@dataclass(frozen=True)
class LeakagePair:
    train_id: str
    bench_id: str
    jaccard: float
    train_prompt_preview: str
    bench_prompt_preview: str


@dataclass(frozen=True)
class LeakageReport:
    train_count: int
    bench_count: int
    total_pairs_checked: int
    exact_overlaps: tuple[LeakagePair, ...]
    token_seq_overlaps: tuple[LeakagePair, ...]
    violations_above_threshold: tuple[LeakagePair, ...]
    max_jaccard: float
    max_jaccard_pair: LeakagePair | None
    threshold: float


def compute_file_sha256(path: Path | str) -> str:
    """Compute SHA-256 hex digest of raw file bytes."""
    file_path = Path(path)
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_for_leakage(text: str) -> str:
    """Normalize prompt identically to router_core (NFKC + lowercase + WS collapse)."""
    return normalize_text(text)


def tokenize_words_for_leakage(text: str) -> list[str]:
    """Unicode-aware word tokenizer so multilingual prompts cannot evade leakage checks."""
    norm = normalize_for_leakage(text)
    if not norm:
        return []
    return _UNICODE_WORD_RE.findall(norm)


def word_ngrams_for_jaccard(text: str, n: int = 3) -> set[tuple[str, ...]]:
    """Short-prompt-safe word n-gram set (returns single tuple if len(tokens) < n)."""
    tokens = tokenize_words_for_leakage(text)
    if not tokens:
        return set()
    if len(tokens) < n:
        return {tuple(tokens)}
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def word_trigram_jaccard(a: str, b: str) -> float:
    """Compute short-prompt-safe word-trigram Jaccard similarity in [0.0, 1.0]."""
    sa = word_ngrams_for_jaccard(a, 3)
    sb = word_ngrams_for_jaccard(b, 3)
    if not sa and not sb:
        return 1.0 if normalize_for_leakage(a) == normalize_for_leakage(b) else 0.0
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return float(inter) / float(union)


def _preview(text: str, limit: int = 100) -> str:
    compact = normalize_for_leakage(text)
    return compact if len(compact) <= limit else compact[: limit - 3] + "..."


def check_leakage(
    train_records: Sequence[TrainValRecord],
    bench_records: Sequence[BenchmarkRecord],
    *,
    max_jaccard_threshold: float = 0.50,
) -> LeakageReport:
    """Check all (train_val, benchmark) pairs for exact, token-seq, and trigram overlap."""
    train_prep = [
        (
            rec.id,
            rec.prompt,
            normalize_for_leakage(rec.prompt),
            tuple(tokenize_words_for_leakage(rec.prompt)),
            word_ngrams_for_jaccard(rec.prompt, 3),
        )
        for rec in train_records
    ]
    bench_prep = [
        (
            rec.id,
            rec.prompt,
            normalize_for_leakage(rec.prompt),
            tuple(tokenize_words_for_leakage(rec.prompt)),
            word_ngrams_for_jaccard(rec.prompt, 3),
        )
        for rec in bench_records
    ]

    exact_overlaps: list[LeakagePair] = []
    token_seq_overlaps: list[LeakagePair] = []
    violations: list[LeakagePair] = []
    max_jaccard = -1.0
    max_pair: LeakagePair | None = None

    for tid, t_raw, t_norm, t_toks, t_grams in train_prep:
        for bid, b_raw, b_norm, b_toks, b_grams in bench_prep:
            if not t_grams and not b_grams:
                jacc = 1.0 if t_norm == b_norm else 0.0
            elif not t_grams or not b_grams:
                jacc = 0.0
            else:
                inter = len(t_grams & b_grams)
                jacc = float(inter) / float(len(t_grams) + len(b_grams) - inter)

            if jacc > max_jaccard:
                max_jaccard = jacc
                max_pair = LeakagePair(
                    train_id=tid,
                    bench_id=bid,
                    jaccard=jacc,
                    train_prompt_preview=_preview(t_raw),
                    bench_prompt_preview=_preview(b_raw),
                )

            if t_norm == b_norm:
                exact_overlaps.append(
                    LeakagePair(tid, bid, jacc, _preview(t_raw), _preview(b_raw))
                )
            if t_toks == b_toks:
                token_seq_overlaps.append(
                    LeakagePair(tid, bid, jacc, _preview(t_raw), _preview(b_raw))
                )
            if jacc >= max_jaccard_threshold:
                violations.append(
                    LeakagePair(tid, bid, jacc, _preview(t_raw), _preview(b_raw))
                )

    return LeakageReport(
        train_count=len(train_records),
        bench_count=len(bench_records),
        total_pairs_checked=len(train_records) * len(bench_records),
        exact_overlaps=tuple(exact_overlaps),
        token_seq_overlaps=tuple(token_seq_overlaps),
        violations_above_threshold=tuple(violations),
        max_jaccard=max(0.0, max_jaccard),
        max_jaccard_pair=max_pair,
        threshold=max_jaccard_threshold,
    )


def max_intra_dataset_jaccard(
    items: Sequence[tuple[str, str]],
) -> tuple[float, tuple[str, str] | None]:
    """Compute maximum pairwise word-trigram Jaccard within a single dataset."""
    prepped = [
        (item_id, normalize_for_leakage(prompt), word_ngrams_for_jaccard(prompt, 3))
        for item_id, prompt in items
    ]
    best = 0.0
    best_pair: tuple[str, str] | None = None
    n = len(prepped)
    for i in range(n):
        id_a, norm_a, grams_a = prepped[i]
        for j in range(i + 1, n):
            id_b, norm_b, grams_b = prepped[j]
            if not grams_a and not grams_b:
                jacc = 1.0 if norm_a == norm_b else 0.0
            elif not grams_a or not grams_b:
                jacc = 0.0
            else:
                inter = len(grams_a & grams_b)
                jacc = float(inter) / float(len(grams_a) + len(grams_b) - inter)
            if jacc > best:
                best = jacc
                best_pair = (id_a, id_b)
    return best, best_pair


def load_train_val_dataset(path: Path | str = DEFAULT_TRAIN_VAL_PATH) -> list[TrainValRecord]:
    """Load and validate ``router_train_val.jsonl``."""
    file_path = Path(path)
    records: list[TrainValRecord] = []
    seen_ids: set[str] = set()

    with file_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{file_path}:{line_no}: expected JSON object.")

            rec_id = str(row["id"])
            if not _TRAIN_ID_RE.match(rec_id):
                raise ValueError(f"{file_path}:{line_no}: invalid train_val id {rec_id!r}")
            if rec_id in seen_ids:
                raise ValueError(f"{file_path}:{line_no}: duplicate train_val id {rec_id!r}")
            seen_ids.add(rec_id)

            prompt = str(row["prompt"])
            if len(prompt.strip()) < 12 or len(tokenize_words_for_leakage(prompt)) < 4:
                raise ValueError(
                    f"{file_path}:{line_no}: prompt too short for {rec_id!r}: {prompt!r}"
                )

            intent_class = str(row["intent_class"])
            if intent_class not in CANONICAL_CLASSES:
                raise ValueError(f"{file_path}:{line_no}: invalid intent_class {intent_class!r}")

            binary_target = str(row["binary_target"])
            expected_bin = "LOCAL" if intent_class.startswith("LOCAL_") else "CLOUD"
            if binary_target != expected_bin:
                raise ValueError(
                    f"{file_path}:{line_no}: binary_target {binary_target!r} != {expected_bin!r}"
                )

            category = str(row["category"]).strip()
            if not category:
                raise ValueError(f"{file_path}:{line_no}: category must be non-empty.")

            tricky_negative = row["tricky_negative"]
            if not isinstance(tricky_negative, bool):
                raise ValueError(f"{file_path}:{line_no}: tricky_negative must be boolean.")

            notes = str(row["notes"]).strip()
            if not notes:
                raise ValueError(f"{file_path}:{line_no}: notes must be non-empty.")

            records.append(
                TrainValRecord(
                    id=rec_id,
                    prompt=prompt,
                    intent_class=intent_class,
                    binary_target=binary_target,
                    category=category,
                    tricky_negative=tricky_negative,
                    notes=notes,
                )
            )

    return records


def load_benchmark_dataset(path: Path | str = DEFAULT_BENCHMARK_PATH) -> list[BenchmarkRecord]:
    """Load and validate held-out ``benchmark_prompts.jsonl``."""
    file_path = Path(path)
    records: list[BenchmarkRecord] = []
    seen_ids: set[str] = set()

    with file_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{file_path}:{line_no}: expected JSON object.")

            rec_id = str(row["id"])
            if not _BENCH_ID_RE.match(rec_id):
                raise ValueError(f"{file_path}:{line_no}: invalid benchmark id {rec_id!r}")
            if rec_id in seen_ids:
                raise ValueError(f"{file_path}:{line_no}: duplicate benchmark id {rec_id!r}")
            seen_ids.add(rec_id)

            bucket = str(row["bucket"])
            if bucket not in BENCHMARK_BUCKETS:
                raise ValueError(f"{file_path}:{line_no}: invalid bucket {bucket!r}")

            prompt = str(row["prompt"])
            if len(prompt.strip()) < 12 or len(tokenize_words_for_leakage(prompt)) < 4:
                raise ValueError(
                    f"{file_path}:{line_no}: prompt too short for {rec_id!r}: {prompt!r}"
                )

            expected_intent = str(row["expected_intent"])
            if expected_intent not in CANONICAL_CLASSES:
                raise ValueError(
                    f"{file_path}:{line_no}: invalid expected_intent {expected_intent!r}"
                )

            expected_target = str(row["expected_target"])
            expected_bin = "LOCAL" if expected_intent.startswith("LOCAL_") else "CLOUD"
            if expected_target != expected_bin:
                raise ValueError(
                    f"{file_path}:{line_no}: expected_target {expected_target!r} != {expected_bin!r}"
                )

            has_pii = row["has_pii"]
            if not isinstance(has_pii, bool):
                raise ValueError(f"{file_path}:{line_no}: has_pii must be boolean.")

            pii_cats_raw = row["pii_categories"]
            if not isinstance(pii_cats_raw, list):
                raise ValueError(f"{file_path}:{line_no}: pii_categories must be a list.")
            pii_categories = tuple(str(c) for c in pii_cats_raw)
            for cat in pii_categories:
                if cat not in _VALID_PII_CATEGORIES:
                    raise ValueError(f"{file_path}:{line_no}: unknown PII category {cat!r}")
            if has_pii and not pii_categories:
                raise ValueError(f"{file_path}:{line_no}: has_pii=True requires non-empty pii_categories.")
            if not has_pii and pii_categories:
                raise ValueError(f"{file_path}:{line_no}: has_pii=False requires empty pii_categories.")

            expected_target_strict_local = str(row["expected_target_strict_local"])
            required_strict = "LOCAL" if has_pii else expected_target
            if expected_target_strict_local != required_strict:
                raise ValueError(
                    f"{file_path}:{line_no}: expected_target_strict_local "
                    f"{expected_target_strict_local!r} != {required_strict!r}"
                )

            requires_web_search = row["requires_web_search"]
            if not isinstance(requires_web_search, bool):
                raise ValueError(f"{file_path}:{line_no}: requires_web_search must be boolean.")

            edge_case_tag = row["edge_case_tag"]
            if bucket == "edge_cases":
                if not isinstance(edge_case_tag, str) or edge_case_tag not in EDGE_CASE_TAGS:
                    raise ValueError(
                        f"{file_path}:{line_no}: edge_cases requires valid edge_case_tag, got {edge_case_tag!r}"
                    )
            elif edge_case_tag is not None:
                raise ValueError(
                    f"{file_path}:{line_no}: non-edge_cases bucket must have edge_case_tag=None."
                )

            reference_criteria = str(row["reference_criteria"]).strip()
            notes = str(row["notes"]).strip()
            if not reference_criteria or not notes:
                raise ValueError(f"{file_path}:{line_no}: reference_criteria and notes must be non-empty.")

            records.append(
                BenchmarkRecord(
                    id=rec_id,
                    bucket=bucket,
                    prompt=prompt,
                    expected_target=expected_target,
                    expected_intent=expected_intent,
                    expected_target_strict_local=expected_target_strict_local,
                    requires_web_search=requires_web_search,
                    has_pii=has_pii,
                    pii_categories=pii_categories,
                    edge_case_tag=edge_case_tag,
                    reference_criteria=reference_criteria,
                    notes=notes,
                )
            )

    return records
