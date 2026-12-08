"""Leakage-free v3 payload-aware, norm-balanced router training & conformance generator.

Trains strictly on ``evals/datasets/router_train_val.jsonl`` using an 80% train (544) /
20% val (136) stratified split (``seed=42``). Tunes regularization ``C`` and post-hoc
scalar temperature ``T`` strictly on the 20% validation split, exports
``shared/router_model/router_model_v2_balanced.json`` stamped with
``train_dataset_sha256`` and raw-UTF-8 ``artifact_sha256``, verifies ``<= 1e-12``
numerical parity between scikit-learn and :class:`router_core.v3_classifier.PayloadAwareRouterClassifier`,
and generates the deterministic cross-language conformance fixture
``shared/conformance/golden_v3_ood_brain.json``.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from router_core.features import DEFAULT_CUE_LISTS, WORD_TOKEN_REGEX
from router_core.model_loader import stamp_model_sha256_json
from router_core.payload_splitter import (
    MAX_MULTILINE_PREFIX_CHARS,
    MIN_MULTILINE_PAYLOAD_CHARS,
    MIN_QUOTED_BLOCK_CHARS,
)
from router_core.v3_classifier import (
    DEFAULT_DENSE_BLOCK_SCALE,
    DEFAULT_DENSE_Z_CLIP,
    V2_BALANCED_MODEL_FILENAME,
    V3_ARCHITECTURE,
    V3_DENSE_FEATURE_NAMES,
    V3_SCHEMA_VERSION,
    PayloadAwareRouterClassifier,
    extract_v3_dense_features,
    extract_v3_tfidf_terms_from_raw,
    load_payload_aware_model,
)
from router_evals.dataset import (
    CANONICAL_CLASSES,
    DEFAULT_TRAIN_VAL_PATH,
    compute_file_sha256,
    load_train_val_dataset,
)
from router_evals.training.train_router import (
    C_GRID,
    CLASS_TO_IDX,
    RANDOM_SEED,
    evaluate_predictions,
    fit_temperature,
    stable_softmax,
)

REPO_ROOT: Path = Path(__file__).resolve().parents[4]
DEFAULT_V2_BALANCED_MODEL_PATH: Path = (
    REPO_ROOT / "shared" / "router_model" / V2_BALANCED_MODEL_FILENAME
)
DEFAULT_GOLDEN_V3_CONFORMANCE_PATH: Path = (
    REPO_ROOT / "shared" / "conformance" / "golden_v3_ood_brain.json"
)
MODEL_ID_V2_BALANCED: str = "hybrid-router-multinomial-v2-balanced"


def fit_v3_balanced_vocab(
    train_prompts: Sequence[str],
    *,
    min_df_word: int = 2,
    max_word_features: int = 2000,
    min_df_char: int = 3,
    max_char_features: int = 1500,
) -> list[str]:
    """Select a deterministic balanced word + char_wb vocabulary on instruction_text ONLY."""
    word_df: Counter[str] = Counter()
    char_df: Counter[str] = Counter()

    for prompt in train_prompts:
        unique_terms = set(extract_v3_tfidf_terms_from_raw(prompt))
        for term in unique_terms:
            if term.startswith("w:"):
                word_df[term] += 1
            elif term.startswith("c:"):
                char_df[term] += 1

    word_candidates = [(term, df) for term, df in word_df.items() if df >= min_df_word]
    word_candidates.sort(key=lambda item: (-item[1], item[0]))
    selected_words = {term for term, _ in word_candidates[:max_word_features]}

    char_candidates = [(term, df) for term, df in char_df.items() if df >= min_df_char]
    char_candidates.sort(key=lambda item: (-item[1], item[0]))
    selected_chars = {term for term, _ in char_candidates[:max_char_features]}

    return sorted(selected_words | selected_chars)


def extract_v3_dense_matrix(prompts: Sequence[str]) -> np.ndarray:
    """Extract float64 (N, 15) instruction-aware + payload dense feature matrix."""
    return np.asarray([extract_v3_dense_features(p) for p in prompts], dtype=np.float64)


def fit_v3_feature_transformers(
    train_prompts: Sequence[str],
    *,
    dense_z_clip: float = DEFAULT_DENSE_Z_CLIP,
    dense_block_scale: float = DEFAULT_DENSE_BLOCK_SCALE,
) -> tuple[TfidfVectorizer, StandardScaler, np.ndarray, scipy.sparse.csr_matrix]:
    """Fit instruction-only TF-IDF vectorizer and clipped, norm-balanced dense scaler on train."""
    vocab = fit_v3_balanced_vocab(train_prompts)
    vectorizer = TfidfVectorizer(
        analyzer=extract_v3_tfidf_terms_from_raw,
        vocabulary=vocab,
        sublinear_tf=True,
        smooth_idf=True,
        use_idf=True,
        norm="l2",
        dtype=np.float64,
    )
    x_tfidf = vectorizer.fit_transform(train_prompts)

    dense_raw = extract_v3_dense_matrix(train_prompts)
    scaler = StandardScaler(with_mean=True, with_std=True)
    scaler.fit(dense_raw)
    safe_std = np.where(scaler.scale_ > 1e-12, scaler.scale_, 1.0)
    dense_z = (dense_raw - scaler.mean_) / safe_std
    dense_scaled = np.clip(dense_z, -dense_z_clip, dense_z_clip) * dense_block_scale

    x_combined = scipy.sparse.hstack(
        [x_tfidf, scipy.sparse.csr_matrix(dense_scaled)],
        format="csr",
        dtype=np.float64,
    )
    return vectorizer, scaler, safe_std, x_combined


def transform_v3_features(
    prompts: Sequence[str],
    vectorizer: TfidfVectorizer,
    scaler: StandardScaler,
    safe_std: np.ndarray,
    *,
    dense_z_clip: float = DEFAULT_DENSE_Z_CLIP,
    dense_block_scale: float = DEFAULT_DENSE_BLOCK_SCALE,
) -> scipy.sparse.csr_matrix:
    """Transform unseen prompts with frozen train-fitted v3 vectorizer and scaler."""
    x_tfidf = vectorizer.transform(prompts)
    dense_raw = extract_v3_dense_matrix(prompts)
    dense_z = (dense_raw - scaler.mean_) / safe_std
    dense_scaled = np.clip(dense_z, -dense_z_clip, dense_z_clip) * dense_block_scale
    return scipy.sparse.hstack(
        [x_tfidf, scipy.sparse.csr_matrix(dense_scaled)],
        format="csr",
        dtype=np.float64,
    )


def _build_synthetic_conformance_cases() -> list[dict[str, Any]]:
    """Return 40 deterministic synthetic test vectors covering splitter & classifier edge cases."""
    long_filler = " ".join(f"item{i}" for i in range(1200))
    return [
        # 1. Fenced code + freshness (5)
        {
            "id": "v3_01_fenced_kotlin_freshness",
            "category": "fenced_code_freshness",
            "query": (
                "Has Google fixed the Compose stability inference regression affecting this data class "
                "in the newest Android Studio release?\n"
                "```kotlin\n"
                "@Stable\n"
                "data class CartSummary(val totalCents: Long, val coupons: List<String>)\n"
                "```"
            ),
            "top_k": 8,
        },
        {
            "id": "v3_02_fenced_python_freshness",
            "category": "fenced_code_freshness",
            "query": (
                "Did FastAPI deprecate this lifespan context manager signature in its latest PyPI release?\n"
                "```python\n"
                "from contextlib import asynccontextmanager\n\n"
                "@asynccontextmanager\n"
                "async def lifespan(app):\n"
                "    yield\n"
                "```"
            ),
            "top_k": 8,
        },
        {
            "id": "v3_03_fenced_sql_freshness",
            "category": "fenced_code_freshness",
            "query": (
                "Does DuckDB support pushing down this struct filter over Parquet files on S3 today?\n"
                "```sql\n"
                "SELECT event_id FROM read_parquet('s3://logs/events.parquet')\n"
                "WHERE meta.region = 'eu-central-1';\n"
                "```"
            ),
            "top_k": 8,
        },
        {
            "id": "v3_04_fenced_rust_freshness",
            "category": "fenced_code_freshness",
            "query": (
                "Are there active security advisories on crates.io affecting this hyper HTTP client builder?\n"
                "```rust\n"
                "let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();\n"
                "```"
            ),
            "top_k": 8,
        },
        {
            "id": "v3_05_multiple_fences_freshness",
            "category": "fenced_code_freshness",
            "query": (
                "Which stable Node.js LTS channel ships native TypeScript stripping for these two modules?\n"
                "```ts\nexport type Config = { port: number };\n```\n"
                "```ts\nimport type { Config } from './cfg.ts';\nconsole.log(8080);\n```"
            ),
            "top_k": 8,
        },
        # 2. Fenced code + research (5)
        {
            "id": "v3_06_fenced_rust_memory_model_research",
            "category": "fenced_code_research",
            "query": (
                "Can weak-memory store reordering break this lock-free ring buffer on ARM64, and what "
                "acquire-release fence invariants prevent torn reads under high contention?\n"
                "```rust\n"
                "pub fn write_next(&self, v: u64) {\n"
                "    let idx = self.write_pos.load(Ordering::Relaxed);\n"
                "    self.slots[idx & 255].store(v, Ordering::Relaxed);\n"
                "    self.write_pos.store(idx + 1, Ordering::Relaxed);\n"
                "}\n"
                "```"
            ),
            "top_k": 8,
        },
        {
            "id": "v3_07_fenced_kotlin_flow_research",
            "category": "fenced_code_research",
            "query": (
                "How can this Kotlin Flow collector trigger unbounded buffer growth or dispatcher starvation "
                "under bursty mobile sensor streams, and how do conflated channels compare?\n"
                "```kotlin\n"
                "fun collectReadings(src: Flow<Int>) = src.buffer(Channel.UNLIMITED).map { heavyWork(it) }\n"
                "```"
            ),
            "top_k": 8,
        },
        {
            "id": "v3_08_fenced_sql_isolation_research",
            "category": "fenced_code_research",
            "query": (
                "What write-skew anomalies persist under snapshot isolation for this reservation query, "
                "and what retry-overhead trade-offs emerge under serializable predicate locking?\n"
                "```sql\n"
                "BEGIN ISOLATION LEVEL REPEATABLE READ;\n"
                "SELECT COUNT(*) FROM oncall WHERE shift = 'night';\n"
                "UPDATE oncall SET active = false WHERE engineer_id = 42;\n"
                "COMMIT;\n"
                "```"
            ),
            "top_k": 8,
        },
        {
            "id": "v3_09_fenced_yaml_k8s_research",
            "category": "fenced_code_research",
            "query": (
                "Why can this Kubernetes topology spread and disruption budget stall rolling cluster upgrades, "
                "and how should readiness gates be engineered to avoid cascading pod evictions?\n"
                "```yaml\n"
                "apiVersion: policy/v1\n"
                "kind: PodDisruptionBudget\n"
                "spec:\n"
                "  maxUnavailable: 0\n"
                "```"
            ),
            "top_k": 8,
        },
        {
            "id": "v3_10_prefix_fence_post_instruction_research",
            "category": "fenced_code_research",
            "query": (
                "We deploy this collector snippet across regional clusters:\n"
                "```yaml\n"
                "exporters:\n"
                "  otlp:\n"
                "    endpoint: collector.internal:4317\n"
                "```\n"
                "Analyze tail-sampling consistency and memory overhead when scaling horizontally "
                "across twenty stateless replicas versus stateful load-balanced routing."
            ),
            "top_k": 8,
        },
        # 3. Fenced code + local transform & QA & unclosed fence (3)
        {
            "id": "v3_11_fenced_local_transform",
            "category": "fenced_code_local",
            "query": (
                "Convert this YAML block into minified JSON:\n"
                "```yaml\n"
                "app: router\n"
                "retries: 2\n"
                "```"
            ),
            "top_k": 8,
        },
        {
            "id": "v3_12_fenced_local_qa",
            "category": "fenced_code_local",
            "query": (
                "What does this short Python snippet print?\n"
                "```python\n"
                "vals = [10, 20, 30]\n"
                "print(vals[-1])\n"
                "```"
            ),
            "top_k": 8,
        },
        {
            "id": "v3_13_unclosed_fence",
            "category": "fenced_code_unclosed",
            "query": (
                "Format this truncated JSON snippet cleanly:\n"
                "```json\n"
                "{\"service\": \"edge-worker\", \"timeout_ms\": 1500"
            ),
            "top_k": 8,
        },
        # 4. Quoted cue local transforms & short/curly/unpaired quotes (5)
        {
            "id": "v3_14_quoted_cues_ascii",
            "category": "quoted_cue_local_transform",
            "query": (
                "Shorten this pasted footnote to one crisp sentence without searching online:\n"
                "\"All latest release notes, stock price references, weather advisories, and "
                "comparative benchmark citations must be archived in Appendix C.\""
            ),
            "top_k": 8,
        },
        {
            "id": "v3_15_quoted_cues_curly",
            "category": "quoted_cue_local_transform",
            "query": (
                "Proofread only the quoted announcement below for grammar:\n"
                "\u201cOur recent quarterly survey compared current version benchmarks versus "
                "older pros and cons reports and included external sources.\u201d"
            ),
            "top_k": 8,
        },
        {
            "id": "v3_16_short_inline_quotes_kept",
            "category": "short_quote_preserved",
            "query": (
                "Explain the difference between \"pass by value\" and \"pass by reference\" "
                "in introductory computer science."
            ),
            "top_k": 8,
        },
        {
            "id": "v3_17_multiple_long_quotes",
            "category": "quoted_cue_local_transform",
            "query": (
                "Rewrite both quoted customer replies in a calmer tone:\n"
                "1. \"Your latest release notes broke our morning export workflow and support never replied.\"\n"
                "2. \"We compared your current pricing versus two rivals and still see missing invoice fields.\""
            ),
            "top_k": 8,
        },
        {
            "id": "v3_18_unpaired_quote_safe",
            "category": "unpaired_quote",
            "query": "What is the standard pitch diameter of a 1/2\" UNC bolt thread?",
            "top_k": 8,
        },
        # 5. Pure code-only & pure quote-only fallback (3)
        {
            "id": "v3_19_pure_code_only_fallback",
            "category": "blank_instruction_fallback",
            "query": "```python\ndef add(a: int, b: int) -> int:\n    return a + b\n```",
            "top_k": 8,
        },
        {
            "id": "v3_20_padded_code_only_fallback",
            "category": "blank_instruction_fallback",
            "query": "  \n\t```sql\nSELECT id, created_at FROM sessions LIMIT 5;\n```\n  ",
            "top_k": 8,
        },
        {
            "id": "v3_21_pure_quote_only_fallback",
            "category": "blank_instruction_fallback",
            "query": (
                "\"Quarterly warehouse throughput rose fourteen percent after barcode scanners "
                "were mounted on every inbound conveyor lane.\""
            ),
            "top_k": 8,
        },
        # 6. Multi-line pasted payloads (4)
        {
            "id": "v3_22_colon_newline_email_summarize",
            "category": "multiline_payload_colon",
            "query": (
                "Summarize this internal project update into two bullets:\n"
                "Hi everyone, staging load tests completed with zero dropped frames across 200 devices.\n"
                "Design sign-off on the new settings drawer moves to Thursday afternoon."
            ),
            "top_k": 8,
        },
        {
            "id": "v3_23_blank_line_report_summarize",
            "category": "multiline_payload_blankline",
            "query": (
                "Draft a one-line executive takeaway from this field note.\n\n"
                "Crew B finished replacing twelve corroded valve seals along north canal gate 4.\n"
                "Pressure gauges stayed nominal during the three-hour soak test and no leaks recurred."
            ),
            "top_k": 8,
        },
        {
            "id": "v3_24_colon_newline_slack_single_mid_q",
            "category": "multiline_payload_colon",
            "query": (
                "Rewrite this rough Slack message as a polite ticket summary:\n"
                "hey folks why does csv export drop leading zeros on zip codes? noticed it on two regional reports."
            ),
            "top_k": 8,
        },
        {
            "id": "v3_25_blank_line_email_with_signoff_q",
            "category": "multiline_payload_blankline",
            "query": (
                "Extract the requested action from this customer email.\n\n"
                "Hello billing team,\n"
                "Invoice 4821 charged our studio seat count twice on Monday.\n"
                "Could you issue a credit memo before Friday?\n"
                "Thanks,\n"
                "Nadia"
            ),
            "top_k": 8,
        },
        {
            "id": "v3_25b_question_prefix_long_pasted_payload",
            "category": "multiline_payload_question_prefix",
            "query": (
                "Could you tighten up this shipping warehouse handoff memo into one sentence?\n"
                "Morning dock crew completed pallet inspection across bays one through six, sealed forty-two "
                "refrigerated crates before departure, and logged two minor latch repairs for maintenance."
            ),
            "top_k": 8,
        },
        {
            "id": "v3_25c_question_prefix_short_context_kept",
            "category": "multiline_questions_preserved",
            "query": (
                "How does TCP slow start ramp up the congestion window?\n"
                "Please answer briefly for an introductory networking class."
            ),
            "top_k": 8,
        },
        # 7. Multi-line questions NOT stripped (4)
        {
            "id": "v3_26_colon_newline_question_list_kept",
            "category": "multiline_questions_preserved",
            "query": (
                "Evaluate migrating our telemetry store from Elasticsearch to ClickHouse:\n"
                "- How do ZSTD compression ratios compare on high-cardinality JSON logs?\n"
                "- What operational pitfalls appear during cluster shard rebalancing?"
            ),
            "top_k": 8,
        },
        {
            "id": "v3_27_numbered_question_list_kept",
            "category": "multiline_questions_preserved",
            "query": (
                "Compare SQLite WAL mode versus DuckDB for local mobile analytics:\n"
                "1. Which engine handles concurrent background writes more safely?\n"
                "2. How do cold-start memory footprints compare under 128 MB limits?"
            ),
            "top_k": 8,
        },
        {
            "id": "v3_28_blank_line_question_kept",
            "category": "multiline_questions_preserved",
            "query": (
                "We are reviewing zero-copy IPC options on Linux.\n\n"
                "How does io_uring registered buffer pooling reduce syscall overhead?"
            ),
            "top_k": 8,
        },
        {
            "id": "v3_29_two_line_question_no_sep_kept",
            "category": "multiline_questions_preserved",
            "query": (
                "How does garbage collection mark-and-sweep reclaim cyclic object graphs?\n"
                "Why can pure reference counting leak cycles without weak pointers?"
            ),
            "top_k": 8,
        },
        # 8. Emoji / astral Unicode / NFKC / portable whitespace (4)
        {
            "id": "v3_30_astral_emoji_quote_codepoints",
            "category": "unicode_emoji",
            "query": (
                "Shorten this social caption:\n"
                "\"\U0001f525\U0001f680 Launching our autumn bakery menu with warm cardamom buns, "
                "rye loaves, and espresso flights!\""
            ),
            "top_k": 8,
        },
        {
            "id": "v3_31_nfkc_fullwidth_portable_ws",
            "category": "unicode_nfkc_ws",
            "query": "\u3000\uff33\uff55\uff4d\uff4d\uff41\uff52\uff49\uff5a\uff45\u00a0this\u2003note:\nAll\u00a0shipments\u00a0cleared\u00a0customs\u00a0early\u00a0and\u00a0arrived\u00a0at\u00a0the\u00a0regional\u00a0hub\u00a0intact.",
            "top_k": 8,
        },
        {
            "id": "v3_32_crlf_line_endings",
            "category": "unicode_crlf",
            "query": (
                "Polish this release blurb:\r\n"
                "Offline drafts now save automatically every five seconds and sync cleanly once signal returns."
            ),
            "top_k": 8,
        },
        {
            "id": "v3_33_multilingual_accents_cjk",
            "category": "unicode_multilingual",
            "query": "Translate this greeting into polite Japanese and Spanish: Bonjour, ravi de vous rencontrer aujourd'hui.",
            "top_k": 8,
        },
        # 9. Empty / blank / OOV / extreme length / homonym traps (7)
        {
            "id": "v3_34_empty_string",
            "category": "empty_blank",
            "query": "",
            "top_k": 8,
        },
        {
            "id": "v3_35_portable_whitespace_only",
            "category": "empty_blank",
            "query": "   \t\u00a0\u3000\r\n  ",
            "top_k": 8,
        },
        {
            "id": "v3_36_pure_oov_tokens",
            "category": "oov_prompt",
            "query": "qxzwv plmnbv kjhfg zxcvbq",
            "top_k": 8,
        },
        {
            "id": "v3_37_extreme_length_clipping",
            "category": "extreme_length",
            "query": f"Summarize the following verbose warehouse inventory ledger:\n{long_filler}",
            "top_k": 8,
        },
        {
            "id": "v3_38_homonym_musical_score",
            "category": "homonym_trap",
            "query": "How are orchestral staves arranged from top to bottom on a printed symphony score?",
            "top_k": 8,
        },
        {
            "id": "v3_39_homonym_electrical_current",
            "category": "homonym_trap",
            "query": "How does Ohm's law relate voltage, electrical current, and resistance in a DC resistor circuit?",
            "top_k": 8,
        },
        {
            "id": "v3_40_homonym_git_version_dag",
            "category": "homonym_trap",
            "query": "How does a three-way merge in a distributed version control commit graph find the merge base?",
            "top_k": 8,
        },
    ]


def generate_golden_v3_conformance(
    *,
    model_path: Path | str = DEFAULT_V2_BALANCED_MODEL_PATH,
    output_path: Path | str = DEFAULT_GOLDEN_V3_CONFORMANCE_PATH,
) -> dict[str, Any]:
    """Generate ``shared/conformance/golden_v3_ood_brain.json`` with exact float64 expectations."""
    artifact = load_payload_aware_model(model_path, verify_sha256=True)
    classifier = PayloadAwareRouterClassifier(artifact)

    vectors: list[dict[str, Any]] = []
    for spec in _build_synthetic_conformance_cases():
        query = str(spec["query"])
        top_k = int(spec["top_k"])
        pred, split = classifier.predict_with_split(query, top_k=top_k)
        vectors.append(
            {
                "id": spec["id"],
                "category": spec["category"],
                "query": query,
                "top_k": top_k,
                "expected_split": {
                    "instruction_text": split.instruction_text,
                    "payload_text": split.payload_text,
                    "has_fenced_code": split.has_fenced_code,
                    "has_quoted_block": split.has_quoted_block,
                    "has_pasted_multiline_payload": split.has_pasted_multiline_payload,
                    "payload_char_ratio": float(split.payload_char_ratio),
                },
                "expected_prediction": {
                    "model_id": pred.model_id,
                    "predicted_class": pred.predicted_class.value,
                    "p_cloud": float(pred.p_cloud),
                    "confidence": float(pred.confidence),
                    "normalized_entropy": float(pred.normalized_entropy),
                    "estimated_tokens": int(pred.estimated_tokens),
                    "class_probabilities": {
                        cls: float(pred.class_probabilities[cls]) for cls in CANONICAL_CLASSES
                    },
                    "logits": [float(z) for z in pred.logits],
                    "raw_dense_features": [float(v) for v in pred.dense_features],
                    "top_features": [fc.to_dict() for fc in pred.top_features],
                },
            }
        )

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "model_id": artifact.model_id,
        "model_artifact_sha256": artifact.artifact_sha256,
        "parity_tolerance": 1e-12,
        "dense_feature_names": list(V3_DENSE_FEATURE_NAMES),
        "vector_count": len(vectors),
        "vectors": vectors,
    }

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n")
    return payload


def train_v3_balanced(
    *,
    train_dataset_path: Path | str = DEFAULT_TRAIN_VAL_PATH,
    model_output_path: Path | str = DEFAULT_V2_BALANCED_MODEL_PATH,
    conformance_output_path: Path | str | None = DEFAULT_GOLDEN_V3_CONFORMANCE_PATH,
    dense_z_clip: float = DEFAULT_DENSE_Z_CLIP,
    dense_block_scale: float = DEFAULT_DENSE_BLOCK_SCALE,
    c_grid: Sequence[float] = C_GRID,
    trained_at_utc: str | None = None,
) -> dict[str, Any]:
    """Train, validate, calibrate, verify parity, and export ``router_model_v2_balanced.json``."""
    dataset_path = Path(train_dataset_path)
    model_path = Path(model_output_path)

    records = load_train_val_dataset(dataset_path)
    train_dataset_sha256 = compute_file_sha256(dataset_path)
    prompts_all = [r.prompt for r in records]
    y_all = np.asarray([CLASS_TO_IDX[r.intent_class] for r in records], dtype=np.int64)

    # 1. Deterministic stratified 80% train (544) / 20% val (136) split (seed=42)
    indices = np.arange(len(records))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=0.20,
        stratify=y_all,
        random_state=RANDOM_SEED,
    )
    train_prompts = [prompts_all[i] for i in train_idx]
    val_prompts = [prompts_all[i] for i in val_idx]
    y_train = y_all[train_idx]
    y_val = y_all[val_idx]

    # 2. Fit instruction-only TF-IDF and clipped, norm-balanced 15d dense scaler strictly on train
    vectorizer, scaler, safe_std, x_train = fit_v3_feature_transformers(
        train_prompts,
        dense_z_clip=dense_z_clip,
        dense_block_scale=dense_block_scale,
    )
    x_val = transform_v3_features(
        val_prompts,
        vectorizer,
        scaler,
        safe_std,
        dense_z_clip=dense_z_clip,
        dense_block_scale=dense_block_scale,
    )

    zero_var_dense = [
        V3_DENSE_FEATURE_NAMES[i]
        for i in range(len(V3_DENSE_FEATURE_NAMES))
        if scaler.scale_[i] <= 1e-12
    ]
    if zero_var_dense:
        raise RuntimeError(
            f"All 15 v3 dense features must have non-zero variance on train; zero-var: {zero_var_dense}"
        )

    # 3. Tune C and post-hoc temperature T strictly on the 20% val split (N=136)
    val_grid_results: list[dict[str, Any]] = []
    best_c = float(c_grid[0])
    best_val_f1 = -1.0
    best_clf: LogisticRegression | None = None
    best_z_val: np.ndarray | None = None
    best_temperature = 1.0
    best_metrics_uncal: dict[str, Any] = {}
    best_metrics_cal: dict[str, Any] = {}

    for c_val in c_grid:
        clf_cand = LogisticRegression(
            solver="lbfgs",
            C=float(c_val),
            max_iter=2000,
            random_state=RANDOM_SEED,
        )
        clf_cand.fit(x_train, y_train)
        z_cand = np.asarray(clf_cand.decision_function(x_val), dtype=np.float64)
        p_uncal = stable_softmax(z_cand)
        m_uncal = evaluate_predictions(p_uncal, y_val)
        temp_cand = fit_temperature(z_cand, y_val)
        p_cal = stable_softmax(z_cand / temp_cand)
        m_cal = evaluate_predictions(p_cal, y_val)

        val_grid_results.append(
            {
                "C": float(c_val),
                "temperature": float(temp_cand),
                "val_accuracy_4class": float(m_cal["accuracy_4class"]),
                "val_macro_f1": float(m_cal["macro_f1"]),
                "val_binary_accuracy": float(m_cal["binary_accuracy"]),
                "val_nll_calibrated": float(m_cal["nll"]),
                "val_ece_multiclass_calibrated": float(m_cal["ece_multiclass"]),
                "val_ece_binary_cloud_calibrated": float(m_cal["ece_binary_cloud"]),
            }
        )
        # Strictly greater keeps smaller C on exact Macro-F1 ties for stronger L2 regularization
        if m_cal["macro_f1"] > best_val_f1 + 1e-12:
            best_val_f1 = float(m_cal["macro_f1"])
            best_c = float(c_val)
            best_clf = clf_cand
            best_z_val = z_cand
            best_temperature = float(temp_cand)
            best_metrics_uncal = m_uncal
            best_metrics_cal = m_cal

    assert best_clf is not None and best_z_val is not None
    if list(best_clf.classes_) != [0, 1, 2, 3]:
        raise RuntimeError(f"Expected classes [0, 1, 2, 3], got {list(best_clf.classes_)}")

    vocab_size = len(vectorizer.vocabulary_)
    expected_cols = vocab_size + len(V3_DENSE_FEATURE_NAMES)
    if best_clf.coef_.shape != (4, expected_cols) or best_clf.intercept_.shape != (4,):
        raise RuntimeError(
            f"Unexpected coef/intercept shape: {best_clf.coef_.shape}, {best_clf.intercept_.shape}"
        )

    p_val_cal = stable_softmax(best_z_val / best_temperature)

    # Fail-fast validation quality gates
    if best_metrics_cal["macro_f1"] < 0.90:
        raise RuntimeError(
            f"Validation Macro-F1 {best_metrics_cal['macro_f1']:.4f} below 0.90 gate"
        )
    if best_metrics_cal["ece_multiclass"] >= 0.08:
        raise RuntimeError(
            f"Calibrated multiclass ECE {best_metrics_cal['ece_multiclass']:.4f} >= 0.08 gate"
        )
    if best_metrics_cal["ece_binary_cloud"] >= 0.08:
        raise RuntimeError(
            f"Calibrated binary cloud ECE {best_metrics_cal['ece_binary_cloud']:.4f} >= 0.08 gate"
        )

    # 4. Export portable router_model_v2_balanced.json with raw-UTF-8 artifact_sha256
    idx_to_term = {idx: term for term, idx in vectorizer.vocabulary_.items()}
    tfidf_vocab_export: dict[str, dict[str, Any]] = {}
    word_term_count = 0
    char_term_count = 0
    for idx in range(vocab_size):
        term = idx_to_term[idx]
        if term.startswith("w:"):
            word_term_count += 1
        else:
            char_term_count += 1
        tfidf_vocab_export[term] = {
            "index": int(idx),
            "idf": float(vectorizer.idf_[idx]),
            "weights": [float(best_clf.coef_[k, idx]) for k in range(4)],
        }

    dense_features_export: list[dict[str, Any]] = []
    for j, feat_name in enumerate(V3_DENSE_FEATURE_NAMES):
        col = vocab_size + j
        dense_features_export.append(
            {
                "name": feat_name,
                "mean": float(scaler.mean_[j]),
                "std": float(safe_std[j]),
                "weights": [float(best_clf.coef_[k, col]) for k in range(4)],
            }
        )

    timestamp = (
        trained_at_utc
        if trained_at_utc is not None
        else datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    model_payload: dict[str, Any] = {
        "schema_version": V3_SCHEMA_VERSION,
        "model_id": MODEL_ID_V2_BALANCED,
        "architecture": V3_ARCHITECTURE,
        "trained_at_utc": timestamp,
        "train_dataset_sha256": train_dataset_sha256,
        "artifact_sha256": "",
        "classes": list(CANONICAL_CLASSES),
        "calibration": {"temperature": float(best_temperature)},
        "thresholds": {
            "tau_low": 0.38,
            "tau_high": 0.62,
            "default_binary_tau": 0.50,
        },
        "dense_normalization": {
            "z_clip": float(dense_z_clip),
            "block_scale": float(dense_block_scale),
            "strategy": "clip_z_and_scale_inv_sqrt_d",
        },
        "payload_splitter": {
            "version": "1.0.0",
            "min_quoted_block_chars": MIN_QUOTED_BLOCK_CHARS,
            "max_multiline_prefix_chars": MAX_MULTILINE_PREFIX_CHARS,
            "min_multiline_payload_chars": MIN_MULTILINE_PAYLOAD_CHARS,
        },
        "text_preprocessing": {
            "lowercase": True,
            "unicode_norm": "NFKC",
            "collapse_whitespace": True,
            "word_token_regex": WORD_TOKEN_REGEX,
            "word_ngram_range": [1, 2],
            "char_wb_ngram_range": [3, 4],
            "char_mode": "char_wb_per_whitespace_token_codepoints",
            "sublinear_tf": True,
            "l2_normalize_tfidf": True,
            "tfidf_target": "instruction_text",
        },
        "cue_lists": {k: list(v) for k, v in DEFAULT_CUE_LISTS.items()},
        "tfidf_vocab": tfidf_vocab_export,
        "dense_features": dense_features_export,
        "intercepts": [float(best_clf.intercept_[k]) for k in range(4)],
        "metadata": {
            "selected_C": float(best_c),
            "val_accuracy_4class": float(best_metrics_cal["accuracy_4class"]),
            "val_macro_f1": float(best_metrics_cal["macro_f1"]),
            "val_binary_accuracy": float(best_metrics_cal["binary_accuracy"]),
            "val_nll_uncalibrated": float(best_metrics_uncal["nll"]),
            "val_nll_calibrated": float(best_metrics_cal["nll"]),
            "val_ece_multiclass_uncalibrated": float(best_metrics_uncal["ece_multiclass"]),
            "val_ece_multiclass_calibrated": float(best_metrics_cal["ece_multiclass"]),
            "val_ece_binary_cloud_calibrated": float(best_metrics_cal["ece_binary_cloud"]),
            "train_examples": int(len(train_prompts)),
            "val_examples": int(len(val_prompts)),
            "vocab_size": int(vocab_size),
            "word_vocab_size": int(word_term_count),
            "char_vocab_size": int(char_term_count),
            "dense_feature_count": int(len(V3_DENSE_FEATURE_NAMES)),
            "random_seed": RANDOM_SEED,
        },
    }

    final_json_text, artifact_sha256 = stamp_model_sha256_json(model_payload)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(final_json_text)

    # 5. Verify <= 1e-12 numerical parity between sklearn and pure-Python PayloadAwareRouterClassifier
    loaded = load_payload_aware_model(model_path, verify_sha256=True)
    rt_classifier = PayloadAwareRouterClassifier(loaded)

    max_abs_prob_diff = 0.0
    max_abs_p_cloud_diff = 0.0
    for idx_i, prompt in enumerate(val_prompts):
        pred = rt_classifier.predict(prompt)
        rt_probs = np.asarray(
            [pred.class_probabilities[c] for c in CANONICAL_CLASSES],
            dtype=np.float64,
        )
        diff = float(np.max(np.abs(rt_probs - p_val_cal[idx_i])))
        if diff > max_abs_prob_diff:
            max_abs_prob_diff = diff
        p_cloud_sk = float(p_val_cal[idx_i, 2] + p_val_cal[idx_i, 3])
        c_diff = abs(pred.p_cloud - p_cloud_sk)
        if c_diff > max_abs_p_cloud_diff:
            max_abs_p_cloud_diff = c_diff

    if max_abs_prob_diff > 1e-12:
        raise RuntimeError(
            f"sklearn vs PayloadAwareRouterClassifier parity drift {max_abs_prob_diff:.3e} > 1e-12"
        )

    conformance_summary: dict[str, Any] | None = None
    if conformance_output_path is not None:
        conformance_payload = generate_golden_v3_conformance(
            model_path=model_path,
            output_path=conformance_output_path,
        )
        conformance_summary = {
            "output_path": str(conformance_output_path),
            "vector_count": int(conformance_payload["vector_count"]),
        }

    return {
        "model_id": MODEL_ID_V2_BALANCED,
        "schema_version": V3_SCHEMA_VERSION,
        "architecture": V3_ARCHITECTURE,
        "trained_at_utc": timestamp,
        "train_dataset_sha256": train_dataset_sha256,
        "artifact_sha256": artifact_sha256,
        "selected_C": float(best_c),
        "temperature": float(best_temperature),
        "dense_z_clip": float(dense_z_clip),
        "dense_block_scale": float(dense_block_scale),
        "train_examples": int(len(train_prompts)),
        "val_examples": int(len(val_prompts)),
        "vocab_size": int(vocab_size),
        "word_vocab_size": int(word_term_count),
        "char_vocab_size": int(char_term_count),
        "val_grid_results": val_grid_results,
        "validation_metrics_uncalibrated": best_metrics_uncal,
        "validation_metrics_calibrated": best_metrics_cal,
        "sklearn_vs_router_core_parity": {
            "val_examples_checked": int(len(val_prompts)),
            "max_abs_prob_diff": float(max_abs_prob_diff),
            "max_abs_p_cloud_diff": float(max_abs_p_cloud_diff),
            "passed_1e_12": bool(max_abs_prob_diff <= 1e-12),
        },
        "conformance": conformance_summary,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train v3 payload-aware, norm-balanced router model strictly on train_val."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_TRAIN_VAL_PATH)
    parser.add_argument("--model-out", type=Path, default=DEFAULT_V2_BALANCED_MODEL_PATH)
    parser.add_argument(
        "--conformance-out",
        type=Path,
        default=DEFAULT_GOLDEN_V3_CONFORMANCE_PATH,
    )
    parser.add_argument("--skip-conformance", action="store_true")
    parser.add_argument("--dense-z-clip", type=float, default=DEFAULT_DENSE_Z_CLIP)
    parser.add_argument("--dense-block-scale", type=float, default=DEFAULT_DENSE_BLOCK_SCALE)
    parser.add_argument("--trained-at-utc", type=str, default=None)
    args = parser.parse_args(argv)

    result = train_v3_balanced(
        train_dataset_path=args.dataset,
        model_output_path=args.model_out,
        conformance_output_path=None if args.skip_conformance else args.conformance_out,
        dense_z_clip=args.dense_z_clip,
        dense_block_scale=args.dense_block_scale,
        trained_at_utc=args.trained_at_utc,
    )
    cal = result["validation_metrics_calibrated"]
    parity = result["sklearn_vs_router_core_parity"]
    print(
        f"Trained {result['model_id']} | C={result['selected_C']} | "
        f"val Macro-F1={cal['macro_f1']:.4f} | val BinAcc={cal['binary_accuracy']:.4f} | "
        f"T={result['temperature']:.4f} | ECE4={cal['ece_multiclass']:.4f} | "
        f"max_|Δp|={parity['max_abs_prob_diff']:.2e} | "
        f"sha256={result['artifact_sha256'][:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
