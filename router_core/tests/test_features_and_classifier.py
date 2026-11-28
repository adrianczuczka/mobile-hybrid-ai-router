"""Exact unit tests for portable normalization, TF-IDF extraction, 18 dense features, and classifier."""

from __future__ import annotations

import math
import time

import pytest

from router_core.classifier import MlRouterClassifier
from router_core.features import (
    DENSE_FEATURE_NAMES,
    estimate_tokens,
    extract_char_wb_ngrams,
    extract_dense_features,
    extract_tfidf_terms,
    extract_word_ngrams,
    normalize_text,
    tokenize_words,
    trim_portable,
)
from router_core.types import DenseFeatureSpec, IntentClass, TfidfTermSpec

from .conftest import make_analytical_model


class TestNormalizationAndTokenization:
    def test_nfkc_lowercase_unicode_whitespace_collapse(self) -> None:
        raw = "\u00a0\u3000  ﬁle\tＡＢＣ™   cafe\u0301\r\n  "
        assert trim_portable(raw) == "ﬁle\tＡＢＣ™   cafe\u0301"
        norm = normalize_text(raw)
        assert norm == "file abctm café"

    def test_blank_and_unicode_whitespace_only(self) -> None:
        for s in ("", "   ", "\t\r\n", "\u00a0\u2003\u3000"):
            assert trim_portable(s) == ""
            assert normalize_text(s) == ""
            assert tokenize_words(normalize_text(s)) == []
            assert extract_tfidf_terms(normalize_text(s)) == []
            assert estimate_tokens(s) == 0

    def test_smart_quotes_zero_width_and_emoji(self) -> None:
        # Smart quote preserved verbatim by NFKC -> splits ASCII token deterministically
        assert tokenize_words(normalize_text("Don’t stop")) == ["don", "t", "stop"]
        assert tokenize_words(normalize_text("Don't stop")) == ["don't", "stop"]

        # Zero-width characters do not crash or cause division by zero
        feats_zw = extract_dense_features("\u200b\ufeff")
        assert len(feats_zw) == 18
        assert feats_zw[1] == 0.0  # word_count_log1p == 0
        assert feats_zw[3] == 0.0  # avg_word_len == 0

        # Astral emoji counts as 1 code point
        assert len(trim_portable("  🚀  ")) == 1
        assert extract_dense_features("🚀")[0] == pytest.approx(math.log1p(1.0))

    def test_word_ngrams_and_char_wb_no_cross_word_noise(self) -> None:
        norm = normalize_text("Go fast!")
        words = tokenize_words(norm)
        assert words == ["go", "fast"]
        w_grams = extract_word_ngrams(words)
        assert w_grams == ["w:go", "w:fast", "w:go fast"]

        c_grams = extract_char_wb_ngrams(norm)
        # Padded token " go " -> 3g: " go", "go "; 4g: " go "
        assert "c: go" in c_grams
        assert "c:go " in c_grams
        assert "c: go " in c_grams
        # Must NOT leak cross-word bigrams like "o f"
        assert "c:o f" not in c_grams
        assert "c:o fa" not in c_grams

    def test_trim_portable_all_25_unicode_ws_and_30kb_linear_time(self) -> None:
        portable_ws_25 = (
            " \t\n\r\x0b\x0c\u0085\u00a0\u1680"
            "\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
            "\u2028\u2029\u202f\u205f\u3000"
        )
        assert len(portable_ws_25) == 25
        for ch in portable_ws_25:
            assert trim_portable(ch) == ""
            assert trim_portable(f"{ch}{ch}core{ch}{ch}") == "core"
        assert trim_portable(f"{portable_ws_25}payload{portable_ws_25}") == "payload"

        # Non-portable zero-width characters must remain untouched
        for non_ws in ("\u200b", "\ufeff", "\u180e"):
            assert trim_portable(f"{non_ws}ok{non_ws}") == f"{non_ws}ok{non_ws}"

        # R3-01 regression: 30 KB internal whitespace run must complete in < 5.0 ms (not 15.5 s)
        payload = "dob" + (" " * 30000) + "X"
        t0 = time.perf_counter_ns()
        trimmed = trim_portable(payload)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        assert trimmed == payload
        assert elapsed_ms < 5.0, f"trim_portable took {elapsed_ms:.3f} ms on 30 KB payload"

        padded_payload = f"{portable_ws_25}{payload}{portable_ws_25}"
        t1 = time.perf_counter_ns()
        trimmed_padded = trim_portable(padded_payload)
        elapsed_padded_ms = (time.perf_counter_ns() - t1) / 1_000_000.0
        assert trimmed_padded == payload
        assert elapsed_padded_ms < 5.0, (
            f"trim_portable took {elapsed_padded_ms:.3f} ms on padded 30 KB payload"
        )


class TestEighteenDenseFeatures:
    def test_feature_count_and_names(self) -> None:
        assert len(DENSE_FEATURE_NAMES) == 18
        feats = extract_dense_features("Summarize this short note.")
        assert len(feats) == 18

    def test_structural_and_punctuation_features(self) -> None:
        text = (
            "Check https://example.org/a and HTTP://example.org/b?\n"
            "- Item one\n"
            "* Item two\n"
            "• Item three\n"
            "1. Numbered\n"
            "2) Second?\n"
            "-notalist\n"
            "1.5 decimal"
        )
        feats = dict(zip(DENSE_FEATURE_NAMES, extract_dense_features(text), strict=True))
        assert feats["question_mark_count"] == 2.0
        assert feats["has_multiple_questions"] == 1.0
        assert feats["newline_count"] == 7.0
        assert feats["list_item_count"] == 5.0
        assert feats["url_count"] == 2.0
        # Colon in https:// must NOT trigger embedded_block_indicator
        assert feats["embedded_block_indicator"] == 0.0

    def test_embedded_block_variants(self) -> None:
        # Triple backticks
        f_fence = dict(
            zip(DENSE_FEATURE_NAMES, extract_dense_features("Format:\n```json\n{}\n```"), strict=True)
        )
        assert f_fence["embedded_block_indicator"] == 1.0
        assert f_fence["code_markup_ratio"] > 0.0

        # Colon followed by >= 60 chars
        long_after_colon = "Summary: " + ("x" * 60)
        f_colon = dict(
            zip(DENSE_FEATURE_NAMES, extract_dense_features(long_after_colon), strict=True)
        )
        assert f_colon["embedded_block_indicator"] == 1.0

        # URL-only with >= 60 chars after https:// must NOT trigger colon rule
        url_only = "Visit https://example.org/" + ("a" * 80)
        f_url = dict(zip(DENSE_FEATURE_NAMES, extract_dense_features(url_only), strict=True))
        assert f_url["embedded_block_indicator"] == 0.0

        # Quoted block >= 40 chars (ASCII & smart quotes)
        quoted = 'Edit "' + ("hello world " * 4) + '"'
        assert extract_dense_features(quoted)[9] == 1.0
        smart_quoted = "Edit \u201c" + ("hello world " * 4) + "\u201d"
        assert extract_dense_features(smart_quoted)[9] == 1.0

    def test_curly_quoted_block_boundaries_nested_and_30kb_redos_guard(self) -> None:
        # Exact 40-char curly-quoted block triggers embedded_block_indicator; 39-char does not
        valid_40 = "\u201c" + ("a" * 40) + "\u201d"
        short_39 = "\u201c" + ("a" * 39) + "\u201d"
        assert extract_dense_features(valid_40)[9] == 1.0
        assert extract_dense_features(short_39)[9] == 0.0

        # Nested opening curly quote followed by a >= 40-char curly-quoted block
        nested_valid = "\u201cshort \u201c" + ("a" * 40) + "\u201d"
        nested_short = "\u201cshort \u201c" + ("a" * 39) + "\u201d"
        assert extract_dense_features(nested_valid)[9] == 1.0
        assert extract_dense_features(nested_short)[9] == 0.0

        # R3-02 regression: 30 KB repeated left curly quotes must finish in < 10.0 ms (not 910 ms)
        adversarial_30k = "\u201c" * 30000
        t0 = time.perf_counter_ns()
        feats = extract_dense_features(adversarial_30k)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        assert feats[9] == 0.0
        assert elapsed_ms < 10.0, (
            f"extract_dense_features took {elapsed_ms:.3f} ms on 30 KB left curly quotes"
        )

        # Unclosed repeated curly-quoted 40-char segments also stay strictly linear
        repeated_unclosed = ("\u201c" + ("a" * 40)) * 700
        t1 = time.perf_counter_ns()
        feats_unclosed = extract_dense_features(repeated_unclosed)
        elapsed_unclosed_ms = (time.perf_counter_ns() - t1) / 1_000_000.0
        assert feats_unclosed[9] == 0.0
        assert elapsed_unclosed_ms < 20.0, (
            f"extract_dense_features took {elapsed_unclosed_ms:.3f} ms on unclosed curly quotes"
        )

    def test_digit_ratio_ascii_only_and_recent_years(self) -> None:
        # Superscript '²' and Arabic-Indic '٢' are NOT ASCII digits
        feats_non_ascii = dict(
            zip(DENSE_FEATURE_NAMES, extract_dense_features("x² + ٢ = 4"), strict=True)
        )
        # Only '4' is ASCII digit out of 10 chars
        assert feats_non_ascii["digit_ratio"] == pytest.approx(1.0 / 10.0)

        # Recent year boundaries: 2024..2029 match, 2023/2030/20260/v2026 rejected
        text = "2023 2024 2026's 2029? 2030 20260 v2026"
        feats_yr = dict(zip(DENSE_FEATURE_NAMES, extract_dense_features(text), strict=True))
        assert feats_yr["recent_year_count"] == 3.0

    def test_cue_lists_boundaries_and_no_double_counting(self) -> None:
        # 'currently' must NOT double-count 'current'; 'benchmarks' must NOT double-count 'benchmark'
        # 'devs' must NOT match 'vs'
        text = "Currently devs review benchmarks vs current trade-offs and cite sources with links."
        feats = dict(zip(DENSE_FEATURE_NAMES, extract_dense_features(text), strict=True))
        assert feats["temporal_recency_cue_count"] == 2.0  # 'currently' + 'current'
        assert feats["comparative_research_cue_count"] == 2.0  # 'benchmarks' + 'vs'
        assert feats["citation_web_cue_count"] == 3.0  # 'cite', 'sources', 'with links'

    def test_local_transform_prefix_boundaries(self) -> None:
        assert extract_dense_features("TL;DR: quick memo")[16] == 1.0
        assert extract_dense_features("Summarize this text")[16] == 1.0
        assert extract_dense_features("Extracting oil from shale?")[16] == 0.0
        assert extract_dense_features("Please summarize this text")[16] == 0.0

    def test_sentence_count_and_estimated_tokens_ratio_cap(self) -> None:
        assert extract_dense_features("...")[2] == 1.0
        assert extract_dense_features("Hello. World!\nThird")[2] == 3.0
        assert extract_dense_features("")[2] == 0.0

        # Cap at 4.0 when raw_trimmed_len >= 12288
        huge = "a" * 20000
        assert extract_dense_features(huge)[17] == 4.0
        assert estimate_tokens("abcd") == 1
        assert estimate_tokens("abcde") == 2


class TestAnalyticalForwardPass:
    def test_hand_calculated_sublinear_tfidf_l2_softmax_and_top_features(self) -> None:
        vocab = {
            "w:alpha": TfidfTermSpec(index=0, idf=2.0, weights=(1.0, -0.5, 0.25, 0.75)),
            "w:beta": TfidfTermSpec(index=1, idf=3.0, weights=(-0.4, 0.8, 1.2, -0.6)),
        }
        model = make_analytical_model(
            temperature=2.0,
            vocab=vocab,
            dense_weights={"question_mark_count": (-0.2, 0.1, 0.5, 0.6)},
            intercepts=(0.1, 0.2, -0.3, 0.4),
        )
        clf = MlRouterClassifier(model)

        # Prompt has 'alpha' twice (sublinear tf = 1 + ln(2)), 'beta' once (tf = 1), 1 '?'
        prompt = "alpha alpha beta?"
        pred = clf.predict(prompt, top_k=5)

        raw_a = (1.0 + math.log(2.0)) * 2.0
        raw_b = 1.0 * 3.0
        norm = math.sqrt(raw_a * raw_a + raw_b * raw_b)
        na = raw_a / norm
        nb = raw_b / norm

        expected_logits = []
        for k in range(4):
            dot_t = na * vocab["w:alpha"].weights[k] + nb * vocab["w:beta"].weights[k]
            dot_d = 1.0 * (-0.2, 0.1, 0.5, 0.6)[k]
            expected_logits.append((dot_t + dot_d + model.intercepts[k]) / 2.0)

        max_z = max(expected_logits)
        exps = [math.exp(z - max_z) for z in expected_logits]
        s = sum(exps)
        expected_probs = [e / s for e in exps]

        for k, cls in enumerate(
            ("LOCAL_TRANSFORM", "LOCAL_SIMPLE_QA", "CLOUD_FRESHNESS", "CLOUD_COMPLEX_RESEARCH")
        ):
            assert pred.class_probabilities[cls] == pytest.approx(expected_probs[k], abs=1e-14)
        assert pred.p_cloud == pytest.approx(expected_probs[2] + expected_probs[3], abs=1e-14)
        assert pred.confidence == pytest.approx(max(pred.p_cloud, 1.0 - pred.p_cloud), abs=1e-14)
        assert 0.0 <= pred.normalized_entropy <= 1.0

        # Verify top_features sign, ordering, and exact additive formula
        names = [fc.name for fc in pred.top_features]
        assert "dense:question_mark_count" in names
        assert "w:alpha" in names
        assert "w:beta" in names
        for fc in pred.top_features:
            assert fc.direction == ("CLOUD" if fc.cloud_contribution >= 0.0 else "LOCAL")
        abs_contribs = [abs(fc.cloud_contribution) for fc in pred.top_features]
        assert abs_contribs == sorted(abs_contribs, reverse=True)

    def test_oov_zero_norm_and_extreme_logit_stability(self) -> None:
        model = make_analytical_model(
            temperature=0.01,
            vocab={},
            intercepts=(1000.0, -1000.0, -1000.0, -1000.0),
        )
        clf = MlRouterClassifier(model)
        pred = clf.predict("completely unknown tokens xyzzy")
        assert pred.predicted_class == IntentClass.LOCAL_TRANSFORM
        assert pred.class_probabilities["LOCAL_TRANSFORM"] == pytest.approx(1.0, abs=1e-12)
        assert pred.p_cloud == pytest.approx(0.0, abs=1e-12)
        assert pred.normalized_entropy == pytest.approx(0.0, abs=1e-9)

    def test_uniform_distribution_entropy_is_one_and_lowest_index_tiebreak(self) -> None:
        model = make_analytical_model(
            temperature=1.0,
            vocab={},
            intercepts=(0.0, 0.0, 0.0, 0.0),
        )
        clf = MlRouterClassifier(model)
        pred = clf.predict("tie breaker check")
        assert pred.predicted_class == IntentClass.LOCAL_TRANSFORM
        assert pred.normalized_entropy == pytest.approx(1.0, abs=1e-12)
        assert pred.p_cloud == pytest.approx(0.5, abs=1e-12)
        assert pred.confidence == pytest.approx(0.5, abs=1e-12)

    def test_dense_std_zero_guard_does_not_divide_by_zero(self) -> None:
        base = make_analytical_model()
        zero_std_specs = tuple(
            DenseFeatureSpec(name=s.name, mean=s.mean, std=0.0, weights=(1.0, 1.0, 1.0, 1.0))
            if i == 0
            else s
            for i, s in enumerate(base.dense_features)
        )
        from dataclasses import replace

        model = replace(base, dense_features=zero_std_specs)
        pred = MlRouterClassifier(model).predict("hello world")
        assert math.isfinite(pred.p_cloud)
