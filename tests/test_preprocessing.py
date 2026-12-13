"""Unit and integration tests for Phase 04: Text Preprocessing & Feature Engineering.

All tests run on controlled synthetic DataFrames and temporary directories
without downloading the full Hugging Face dataset. Compatible with both
``unittest`` and ``pytest``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from pandas.testing import assert_frame_equal
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.labeling import LabelEngineeringConfig
from src.data.loader import compute_file_sha256
from src.data.phase03_pipeline import run_phase03_pipeline
from src.data.splitting import SplittingConfig
from src.features.vectorizer import (
    TfidfConfig,
    TfidfFeatureExtractor,
    check_oov_terms_not_in_vocabulary,
    load_sparse_matrix,
    load_tfidf_config,
    load_vectorizer,
    save_sparse_matrix,
    save_vectorizer,
    validate_tfidf_outputs,
)
from src.preprocessing.cleaning import (
    TextCleaningConfig,
    clean_dataframe,
    clean_text,
    clean_texts,
    load_cleaning_config,
)
from src.preprocessing.text_processor import (
    Phase04Config,
    load_phase04_cleaned_splits,
    load_phase04_config,
    load_phase04_metadata,
    load_phase04_tfidf_data,
    run_phase04_pipeline,
)
from src.preprocessing.tokenizer import (
    ConfigurableTokenizer,
    TokenizerConfig,
    compute_token_statistics,
    load_tokenizer_config,
    tokenize_text,
    tokenize_texts,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_reviews(n_rows: int = 90, seed: int = 42) -> pd.DataFrame:
    """Create realistic synthetic Amazon reviews covering HTML, URLs, contractions, and duplicates."""
    rng = np.random.default_rng(seed)
    scores = np.array(([1, 2, 3, 4, 5] * ((n_rows // 5) + 1))[:n_rows], dtype=np.int64)
    rng.shuffle(scores)

    templates = [
        "Great<br />product! I don't regret buying it at all &amp; love the taste.",
        "Terrible item... <p>Wouldn't recommend</p> check https://example.com/bad for details.",
        "It's okay for the price, not amazing but not terrible either!!",
        "Sooooo goooood!! Best coffee ever, 5 stars!!",
        "Did NOT work for me :( waste of money, www.refund-info.org",
    ]
    texts = [
        f"{templates[i % len(templates)]} review_{i}" for i in range(n_rows)
    ]

    return pd.DataFrame(
        {
            "Id": np.arange(1, n_rows + 1, dtype=np.int64),
            "ProductId": [f"P{i % 15:03d}" for i in range(n_rows)],
            "UserId": [f"U{i % 25:03d}" for i in range(n_rows)],
            "ProfileName": [f"User_{i % 25}" for i in range(n_rows)],
            "HelpfulnessNumerator": np.zeros(n_rows, dtype=np.int64),
            "HelpfulnessDenominator": np.zeros(n_rows, dtype=np.int64),
            "Score": scores,
            "Time": 1300000000 + np.arange(n_rows, dtype=np.int64) * 3600,
            "Summary": [f"Summary {i}" for i in range(n_rows)],
            "Text": texts,
        }
    )


class TestTextCleaning(unittest.TestCase):
    """Tests for deterministic, configurable text cleaning and edge cases."""

    def test_html_tags_and_entities_cleaned_without_word_merging(self) -> None:
        raw = "Good<br />product! &amp; <b>very</b> tasty &quot;coffee&quot;<!--hidden--> <3"
        cleaned = clean_text(raw)
        self.assertNotIn("goodproduct", cleaned)
        self.assertIn("good product", cleaned)
        self.assertIn("very tasty coffee", cleaned)
        self.assertNotIn("hidden", cleaned)
        self.assertNotIn("amp", cleaned)
        self.assertNotIn("quot", cleaned)
        # "<3" should not be treated as an HTML tag
        self.assertIn("3", cleaned)

        # Verify encoded HTML tags (&lt;br /&gt;) are also decoded and stripped cleanly
        encoded = "Nice&lt;br /&gt;flavor"
        self.assertEqual(clean_text(encoded), "nice flavor")

    def test_url_and_email_policies(self) -> None:
        raw = "Visit https://amazon.com/dp/123 or www.shop.org and mail help@shop.com today"
        self.assertEqual(
            clean_text(raw, TextCleaningConfig(url_policy="remove", email_policy="remove")),
            "visit or and mail today",
        )
        self.assertEqual(
            clean_text(
                raw,
                TextCleaningConfig(
                    url_policy="placeholder",
                    url_placeholder="urltoken",
                    email_policy="placeholder",
                    email_placeholder="emailtoken",
                ),
            ),
            "visit urltoken or urltoken and mail emailtoken today",
        )
        kept = clean_text(
            raw,
            TextCleaningConfig(url_policy="keep", email_policy="keep", punctuation_policy="keep"),
        )
        self.assertIn("https://amazon.com/dp/123", kept)
        self.assertIn("help@shop.com", kept)

    def test_contractions_negation_elongation_and_possessives(self) -> None:
        raw = "I don’t think it's worth it; wouldn't've bought the dog's treat!! Sooooo baaad!!"
        cleaned = clean_text(raw)
        self.assertEqual(
            cleaned,
            "i do not think it is worth it would not have bought the dog treat soo baad",
        )

        # Case-preserving when lowercase=False
        cased = clean_text("I'm NOT happy; Don't buy!", TextCleaningConfig(lowercase=False))
        self.assertEqual(cased, "I am NOT happy Do not buy")

        # Disable elongation normalization
        raw_elong = "goooood"
        self.assertEqual(
            clean_text(raw_elong, TextCleaningConfig(normalize_elongated=False)),
            "goooood",
        )

    def test_numbers_punctuation_unicode_and_control_chars(self) -> None:
        raw = "Ｇｒｅａｔ\titem\n5/5 stars!! well-made"
        self.assertEqual(clean_text(raw), "great item 5 5 stars well made")

        no_nums = clean_text(raw, TextCleaningConfig(remove_numbers=True))
        self.assertEqual(no_nums, "great item stars well made")

        kept_punct = clean_text(raw, TextCleaningConfig(punctuation_policy="keep"))
        self.assertEqual(kept_punct, "great item 5/5 stars!! well-made")

    def test_missing_non_string_and_empty_after_cleaning_edge_cases(self) -> None:
        for val in (None, np.nan, pd.NA, "", "   \t\n  ", "<br /> https://example.com"):
            self.assertEqual(clean_text(val), "")

        self.assertEqual(clean_text(12345), "12345")
        self.assertEqual(
            clean_text(12345, TextCleaningConfig(non_string_policy="empty")),
            "",
        )
        with self.assertRaises(TypeError):
            clean_text(12345, TextCleaningConfig(non_string_policy="raise"))
        with self.assertRaises(ValueError):
            clean_text(None, TextCleaningConfig(missing_text_policy="raise"))
        with self.assertRaises(ValueError):
            clean_text("<br />", TextCleaningConfig(empty_after_cleaning_policy="raise"))
        self.assertEqual(
            clean_text(
                "<br />",
                TextCleaningConfig(empty_after_cleaning_policy="placeholder", empty_placeholder="emptytoken"),
            ),
            "emptytoken",
        )

    def test_determinism_immutability_and_non_unique_index_safety(self) -> None:
        df = _make_synthetic_reviews(12)
        df.index = [0, 0, 1, 1, 2, 2, 0, 1, 2, 3, 3, 3]
        snapshot = df.copy(deep=True)

        res1 = clean_dataframe(df)
        res2 = clean_dataframe(df)

        assert_frame_equal(df, snapshot, check_dtype=True, check_exact=True)
        self.assertEqual(res1.df["Text"].tolist(), df["Text"].tolist())
        self.assertEqual(res1.df["cleaned_text"].tolist(), res2.df["cleaned_text"].tolist())
        self.assertEqual(res1.df.index.tolist(), df.index.tolist())

        # Overwrite guard
        with self.assertRaises(ValueError):
            clean_dataframe(res1.df, TextCleaningConfig(allow_overwrite=False))
        res_over = clean_dataframe(res1.df, TextCleaningConfig(allow_overwrite=True))
        self.assertEqual(res_over.df["cleaned_text"].tolist(), res1.df["cleaned_text"].tolist())

        # Missing source column
        with self.assertRaises(ValueError):
            clean_dataframe(df.drop(columns=["Text"]))

        # Empty DataFrame edge case
        empty_res = clean_dataframe(df.iloc[0:0])
        self.assertEqual(len(empty_res.df), 0)
        self.assertIn("cleaned_text", empty_res.df.columns)
        self.assertEqual(empty_res.stats["row_count"], 0)

    def test_invalid_cleaning_configs_rejected(self) -> None:
        for kwargs in [
            {"source_column": "Text", "output_column": "Text"},
            {"unicode_form": "INVALID"},
            {"url_policy": "bad"},
            {"email_policy": "bad"},
            {"punctuation_policy": "bad"},
            {"max_char_repeat": 0},
            {"url_policy": "placeholder", "url_placeholder": "  "},
        ]:
            with self.assertRaises(ValueError):
                TextCleaningConfig(**kwargs)


class TestTokenizer(unittest.TestCase):
    """Tests for configurable, negation-safe, picklable tokenization."""

    def test_regex_and_whitespace_tokenization_and_filters(self) -> None:
        text = "Don't buy good_product 123 café!"
        self.assertEqual(
            tokenize_text(text, TokenizerConfig(strategy="regex")),
            ["don't", "buy", "good", "product", "123", "café"],
        )
        self.assertEqual(
            tokenize_text(text, TokenizerConfig(strategy="whitespace")),
            ["don't", "buy", "good_product", "123", "café!"],
        )
        self.assertEqual(
            tokenize_text(text, TokenizerConfig(keep_numbers=False, min_token_length=4)),
            ["don't", "good", "product", "café"],
        )
        self.assertEqual(
            tokenize_text(text, TokenizerConfig(max_token_length=4)),
            ["buy", "good", "123", "café"],
        )

    def test_negation_safe_stopword_filtering(self) -> None:
        text = "this product is not good and never works without effort"
        neg_safe = tokenize_text(
            text, TokenizerConfig(remove_stopwords=True, preserve_negations=True)
        )
        self.assertIn("not", neg_safe)
        self.assertIn("never", neg_safe)
        self.assertIn("without", neg_safe)
        self.assertNotIn("this", neg_safe)
        self.assertNotIn("and", neg_safe)

        neg_dropped = tokenize_text(
            text, TokenizerConfig(remove_stopwords=True, preserve_negations=False)
        )
        self.assertNotIn("not", neg_dropped)
        self.assertNotIn("never", neg_dropped)

        custom_sw = tokenize_text(
            text,
            TokenizerConfig(remove_stopwords=True, custom_stopwords=("product", "effort")),
        )
        self.assertNotIn("product", custom_sw)
        self.assertNotIn("effort", custom_sw)
        self.assertIn("not", custom_sw)

    def test_tokenizer_edge_cases_and_picklability(self) -> None:
        tok = ConfigurableTokenizer(TokenizerConfig(remove_stopwords=True))
        for empty_in in ("", "   ", "!!!???", None, np.nan, pd.NA):
            self.assertEqual(tok.tokenize(empty_in), [])

        with tempfile.TemporaryDirectory() as tmpdir:
            import joblib

            p = Path(tmpdir) / "tok.joblib"
            joblib.dump(tok, p)
            reloaded = joblib.load(p)
            self.assertEqual(reloaded("Not great, 5 stars!"), tok("Not great, 5 stars!"))

        stats = compute_token_statistics([["a", "b"], [], ["c", "d", "e"]])
        self.assertEqual(stats["document_count"], 3)
        self.assertEqual(stats["empty_token_doc_count"], 1)
        self.assertEqual(stats["total_tokens"], 5)
        self.assertEqual(stats["unique_token_count"], 5)
        self.assertEqual(stats["min_tokens"], 0)
        self.assertEqual(stats["max_tokens"], 3)

        empty_stats = compute_token_statistics([])
        self.assertEqual(empty_stats["document_count"], 0)

    def test_invalid_tokenizer_config_rejected(self) -> None:
        for kwargs in [
            {"strategy": "spacy"},
            {"token_pattern": "["},
            {"min_token_length": 0},
            {"min_token_length": 5, "max_token_length": 3},
        ]:
            with self.assertRaises(ValueError):
                TokenizerConfig(**kwargs)


class TestTfidfVectorizerAndLeakageProof(unittest.TestCase):
    """Tests proving training-only fitting, zero leakage, sparse format, and reloadability."""

    def test_transform_before_fit_and_empty_inputs_handled(self) -> None:
        ext = TfidfFeatureExtractor(TfidfConfig(min_df=1))
        with self.assertRaises(RuntimeError):
            ext.transform(["hello world"])

        with self.assertRaises(ValueError):
            ext.fit([])

        # Empty string corpus raises ValueError cleanly
        with self.assertRaises(ValueError):
            ext.fit(["", "   "])

        # Transform on empty batch and missing scalars after fit
        ext_ok = TfidfFeatureExtractor(TfidfConfig(min_df=1, max_df=1.0, dtype="float32"))
        ext_ok.fit(["good product", "bad quality"])
        empty_mat = ext_ok.transform([])
        self.assertIsInstance(empty_mat, sp.csr_matrix)
        self.assertEqual(empty_mat.shape, (0, ext_ok.vocabulary_size))

        na_mat = ext_ok.transform([None, np.nan, pd.NA])
        self.assertEqual(na_mat.shape, (3, ext_ok.vocabulary_size))
        self.assertEqual(na_mat.nnz, 0)

        with self.assertRaises(FileNotFoundError):
            load_sparse_matrix(PROJECT_ROOT / "__nonexistent_phase04__.npz")
        with self.assertRaises(FileNotFoundError):
            load_vectorizer(PROJECT_ROOT / "__nonexistent_phase04__.joblib")

    def test_strict_no_cross_split_vocabulary_or_idf_leakage(self) -> None:
        train_texts = [
            "great coffee taste and fast shipping",
            "terrible flavor do not buy again",
            "okay tea good aroma",
            "great coffee aroma and rich flavor",
            "not good taste at all",
            "fast shipping great product",
        ]
        val_texts = [
            "valonlyuniquetoken great coffee",
            "anothervalonlyword terrible taste",
            "completelyunseenvalonlyphrase",
        ]
        test_texts = [
            "testonlyuniquetoken fast shipping",
            "onlyintestsplitxyz",
        ]

        cfg = TfidfConfig(ngram_range=(1, 2), min_df=1, max_df=1.0, dtype="float32")
        ext = TfidfFeatureExtractor(cfg)
        X_train = ext.fit_transform(train_texts)
        X_val = ext.transform(val_texts)
        X_test = ext.transform(test_texts)

        vec = ext._require_fitted()

        # 1. Val-only and test-only tokens must NEVER appear in vocabulary_
        for oov_term in (
            "valonlyuniquetoken",
            "anothervalonlyword",
            "completelyunseenvalonlyphrase",
            "testonlyuniquetoken",
            "onlyintestsplitxyz",
            "valonlyuniquetoken great",
            "testonlyuniquetoken fast",
        ):
            self.assertNotIn(oov_term, vec.vocabulary_)

        # 2. Explicit OOV leakage audit passes for both val and test
        val_leak = check_oov_terms_not_in_vocabulary(train_texts, val_texts, vec)
        test_leak = check_oov_terms_not_in_vocabulary(train_texts, test_texts, vec)
        self.assertTrue(val_leak["no_leakage"])
        self.assertEqual(val_leak["leaked_term_count"], 0)
        self.assertTrue(test_leak["no_leakage"])
        self.assertEqual(test_leak["leaked_term_count"], 0)

        # 3. Document containing ONLY OOV tokens produces an all-zero sparse row
        self.assertEqual(X_val[2].nnz, 0)
        self.assertEqual(X_test[1].nnz, 0)

        # 4. Fitting an independent reference vectorizer ONLY on train produces identical
        #    vocabulary and IDF weights, whereas fitting on train+val alters both.
        ref_train_only = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_df=1.0,
            sublinear_tf=True,
            norm="l2",
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float32,
        )
        ref_train_only.fit(train_texts)
        self.assertEqual(vec.vocabulary_, ref_train_only.vocabulary_)
        np.testing.assert_allclose(vec.idf_, ref_train_only.idf_)

        leaky_ref = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_df=1.0,
            sublinear_tf=True,
            norm="l2",
            token_pattern=r"(?u)\b\w+\b",
            dtype=np.float32,
        )
        leaky_ref.fit(train_texts + val_texts)
        self.assertNotEqual(len(vec.vocabulary_), len(leaky_ref.vocabulary_))

        # 5. Sparse validation passes on valid CSR matrices and fails on injected leakage
        val_report = validate_tfidf_outputs(
            X_train, X_val, X_test, vec, len(train_texts), len(val_texts), len(test_texts)
        )
        self.assertTrue(val_report["is_valid"])
        self.assertEqual(val_report["zero_train_support_terms"], 0)

        # Simulate leaked column with zero occurrences in X_train
        X_train_bad = sp.hstack([X_train, sp.csr_matrix((len(train_texts), 1), dtype=np.float32)], format="csr")
        X_val_bad = sp.hstack([X_val, sp.csr_matrix((len(val_texts), 1), dtype=np.float32)], format="csr")
        X_test_bad = sp.hstack([X_test, sp.csr_matrix((len(test_texts), 1), dtype=np.float32)], format="csr")
        vec.vocabulary_["__leaked_val_token__"] = len(vec.vocabulary_)
        bad_report = validate_tfidf_outputs(
            X_train_bad, X_val_bad, X_test_bad, vec, len(train_texts), len(val_texts), len(test_texts)
        )
        self.assertFalse(bad_report["is_valid"])
        self.assertEqual(bad_report["zero_train_support_terms"], 1)

    def test_sparse_matrix_and_vectorizer_persistence_and_custom_tokenizer(self) -> None:
        train_texts = ["not good coffee", "great tea taste", "not worth buying", "great shipping"]
        val_texts = ["not bad coffee", "unseenword"]

        for use_custom in (False, True):
            cfg = TfidfConfig(
                ngram_range=(1, 2),
                min_df=1,
                max_df=1.0,
                stop_words="english_negation_safe",
                use_custom_tokenizer=use_custom,
                dtype="float32",
            )
            tok_cfg = TokenizerConfig(remove_stopwords=True, preserve_negations=True)
            ext = TfidfFeatureExtractor(cfg, tokenizer_config=tok_cfg)
            X_tr = ext.fit_transform(train_texts)
            X_va = ext.transform(val_texts)

            # Negation "not" must survive english_negation_safe stopwords
            self.assertIn("not", ext.get_vocabulary())

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp = Path(tmpdir)
                mat_path = save_sparse_matrix(X_tr, tmp / "X_train.npz")
                vec_path = save_vectorizer(ext._require_fitted(), tmp / "vec.joblib")

                X_tr_loaded = load_sparse_matrix(mat_path)
                vec_loaded = load_vectorizer(vec_path)
                ext_loaded = TfidfFeatureExtractor.load(vec_path)

                self.assertIsInstance(X_tr_loaded, sp.csr_matrix)
                self.assertEqual(X_tr_loaded.dtype, np.float32)
                self.assertEqual(X_tr_loaded.shape, X_tr.shape)
                np.testing.assert_allclose(X_tr_loaded.toarray(), X_tr.toarray())

                X_va_from_vec = sp.csr_matrix(vec_loaded.transform(val_texts))
                X_va_from_ext = ext_loaded.transform(val_texts)
                np.testing.assert_allclose(X_va_from_vec.toarray(), X_va.toarray())
                np.testing.assert_allclose(X_va_from_ext.toarray(), X_va.toarray())

    def test_invalid_tfidf_config_rejected(self) -> None:
        for kwargs in [
            {"ngram_range": (2, 1)},
            {"min_df": 0},
            {"min_df": 5, "max_df": 2},
            {"min_df": 0.6, "max_df": 0.4},
            {"dtype": "int32"},
            {"norm": "l3"},
            {"stop_words": "french"},
        ]:
            with self.assertRaises(ValueError):
                TfidfConfig(**kwargs)


class TestPhase04EndToEndIntegration(unittest.TestCase):
    """Integration tests exercising Phase 03 -> Phase 04 pipeline, reload helpers, and CLI."""

    def test_project_config_loads_cleanly(self) -> None:
        cfg = load_phase04_config()
        self.assertEqual(cfg.cleaning.source_column, "Text")
        self.assertEqual(cfg.cleaning.output_column, "cleaned_text")
        self.assertTrue(cfg.cleaning.expand_contractions)
        self.assertTrue(cfg.tokenizer.preserve_negations)
        self.assertEqual(cfg.tfidf.ngram_range, (1, 2))
        self.assertEqual(cfg.tfidf.dtype, "float32")
        self.assertIsInstance(load_cleaning_config(), TextCleaningConfig)
        self.assertIsInstance(load_tokenizer_config(), TokenizerConfig)
        self.assertIsInstance(load_tfidf_config(), TfidfConfig)

    def test_phase03_to_phase04_full_integration_and_immutability(self) -> None:
        raw_df = _make_synthetic_reviews(90, seed=123)
        # Inject duplicate review variants across products and a non-unique index
        raw_df.loc[0, "Text"] = "Amazing<br />coffee!! I don't want any other brand."
        raw_df.loc[1, "Text"] = "  amazing<br />coffee!! i don't want any other brand. "
        raw_df.index = [i % 30 for i in range(90)]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            cfg_path = tmp_root / "data_config.yaml"
            cfg_path.write_text(
                "\n".join(
                    [
                        "huggingface:",
                        "  repo_id: 'dummy'",
                        "label_engineering:",
                        "  output_path: 'DataSet/processed/labeled_reviews.parquet'",
                        "  metrics_path: 'reports/metrics/phase03_label_summary.json'",
                        "splitting:",
                        "  output_dir: 'DataSet/processed'",
                        "  metrics_path: 'reports/metrics/phase03_split_summary.json'",
                        "preprocessing:",
                        "  compute_token_stats: true",
                        "  cleaning:",
                        "    source_column: 'Text'",
                        "    output_column: 'cleaned_text'",
                        "  tokenizer:",
                        "    strategy: 'regex'",
                        "feature_engineering:",
                        "  output_dir: 'DataSet/processed/phase04'",
                        "  metrics_path: 'reports/metrics/phase04_preprocessing_summary.json'",
                        "  tfidf:",
                        "    ngram_range: [1, 2]",
                        "    min_df: 1",
                        "    max_df: 1.0",
                        "    max_features: 5000",
                        "    dtype: 'float32'",
                    ]
                ),
                encoding="utf-8",
            )

            # Execute Phase 03 first
            p3_res = run_phase03_pipeline(
                df=raw_df,
                config_path=cfg_path,
                project_root=tmp_root,
                label_config=LabelEngineeringConfig(),
                split_config=SplittingConfig(random_seed=42),
                validate_input=False,
                save_outputs=True,
            )
            p3_hashes_before = {
                k: compute_file_sha256(p3_res.output_paths[k])
                for k in ("train", "val", "test", "metadata")
            }

            # Execute Phase 04 loading Phase 03 splits via load_phase03_splits()
            p4_res = run_phase04_pipeline(
                config_path=cfg_path,
                project_root=tmp_root,
                save_outputs=True,
            )

            self.assertTrue(p4_res.validation["is_valid"])
            self.assertEqual(p4_res.validation["status"], "PASSED")

            # Verify original Phase 03 splits on disk are untouched
            p3_hashes_after = {
                k: compute_file_sha256(p3_res.output_paths[k])
                for k in ("train", "val", "test", "metadata")
            }
            self.assertEqual(p3_hashes_before, p3_hashes_after)

            # Verify all Phase 04 artifacts exist
            for p in p4_res.output_paths.values():
                self.assertTrue(p.exists(), msg=f"Missing Phase 04 artifact: {p}")

            # Verify Phase 05 reload helpers
            tr_c, va_c, te_c = load_phase04_cleaned_splits(
                config_path=cfg_path, project_root=tmp_root
            )
            X_tr, X_va, X_te, y_tr, y_va, y_te, vec = load_phase04_tfidf_data(
                config_path=cfg_path, project_root=tmp_root
            )
            meta = load_phase04_metadata(config_path=cfg_path, project_root=tmp_root)

            # Row counts & raw Text preservation & label alignment
            self.assertEqual(len(tr_c), len(p3_res.split_result.train_df))
            self.assertEqual(len(va_c), len(p3_res.split_result.val_df))
            self.assertEqual(len(te_c), len(p3_res.split_result.test_df))
            self.assertEqual(tr_c["Text"].tolist(), p3_res.split_result.train_df["Text"].tolist())
            self.assertEqual(va_c["Text"].tolist(), p3_res.split_result.val_df["Text"].tolist())
            self.assertEqual(te_c["Text"].tolist(), p3_res.split_result.test_df["Text"].tolist())

            self.assertEqual(X_tr.shape[0], len(tr_c))
            self.assertEqual(X_va.shape[0], len(va_c))
            self.assertEqual(X_te.shape[0], len(te_c))
            self.assertEqual(X_tr.shape[1], len(vec.vocabulary_))
            self.assertEqual(X_va.shape[1], len(vec.vocabulary_))
            self.assertEqual(X_te.shape[1], len(vec.vocabulary_))

            np.testing.assert_array_equal(y_tr, tr_c["label"].to_numpy(dtype=np.int64))
            np.testing.assert_array_equal(y_va, va_c["label"].to_numpy(dtype=np.int64))
            np.testing.assert_array_equal(y_te, te_c["label"].to_numpy(dtype=np.int64))

            # Cross-split OOV leakage audit on cleaned text
            val_oov = check_oov_terms_not_in_vocabulary(
                tr_c["cleaned_text"].tolist(), va_c["cleaned_text"].tolist(), vec
            )
            test_oov = check_oov_terms_not_in_vocabulary(
                tr_c["cleaned_text"].tolist(), te_c["cleaned_text"].tolist(), vec
            )
            self.assertTrue(val_oov["no_leakage"])
            self.assertTrue(test_oov["no_leakage"])
            self.assertEqual(meta["dimensions"]["vocabulary_size"], len(vec.vocabulary_))

            # Verify CLI entrypoint works end-to-end against temp project root
            cli_proc = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "scripts" / "run_phase04.py"),
                    "--config",
                    str(cfg_path),
                    "--project-root",
                    str(tmp_root),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(cli_proc.returncode, 0, msg=cli_proc.stderr)
            self.assertIn("Phase 04 Completed Successfully", cli_proc.stdout)
            self.assertIn("Zero Train Support : 0 leaked terms", cli_proc.stdout)

    def test_pipeline_rejects_overlapping_input_splits(self) -> None:
        df = _make_synthetic_reviews(30, seed=9)
        p3 = run_phase03_pipeline(df=df, validate_input=False, save_outputs=False)
        tr = p3.split_result.train_df
        va = pd.concat([p3.split_result.val_df, tr.iloc[[0]]], ignore_index=True)
        te = p3.split_result.test_df

        cfg = Phase04Config(tfidf=TfidfConfig(min_df=1, max_df=1.0))
        with self.assertRaises(ValueError):
            run_phase04_pipeline(
                train_df=tr, val_df=va, test_df=te, phase04_config=cfg, save_outputs=False
            )

    def test_pipeline_preserves_pd_na_in_raw_text_without_crashing(self) -> None:
        df = _make_synthetic_reviews(30, seed=17)
        p3 = run_phase03_pipeline(df=df, validate_input=False, save_outputs=False)
        tr = p3.split_result.train_df.copy()
        va = p3.split_result.val_df.copy()
        te = p3.split_result.test_df.copy()
        tr["Text"] = tr["Text"].astype("object")
        tr.iloc[0, tr.columns.get_loc("Text")] = pd.NA

        cfg = Phase04Config(tfidf=TfidfConfig(min_df=1, max_df=1.0))
        res = run_phase04_pipeline(
            train_df=tr, val_df=va, test_df=te, phase04_config=cfg, save_outputs=False
        )
        self.assertTrue(res.validation["is_valid"])
        self.assertTrue(res.train_df.iloc[0]["Text"] is pd.NA)
        self.assertEqual(res.train_df.iloc[0]["cleaned_text"], "")


if __name__ == "__main__":
    unittest.main()
