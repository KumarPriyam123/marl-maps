"""Offline regression tests for the scripted pipeline's global evidence cap."""
import unittest
from unittest.mock import Mock

from pipeline.maps_scripted import run_maps
from retriever.retriever import BM25Retriever, get_retriever


class RetrieverSettingsTests(unittest.TestCase):
    def test_rejects_unknown_retrievers_instead_of_mislabelling_bm25(self):
        with self.assertRaisesRegex(ValueError, "denes"):
            get_retriever([], kind="denes")

    def test_default_is_still_bm25(self):
        self.assertIsInstance(get_retriever([]), BM25Retriever)

    def test_invalid_limits_fail_before_retrieving(self):
        for limits in ({"top_k": -1}, {"top_k": 0}, {"max_chunks": -1}):
            with self.subTest(limits=limits):
                retriever = Mock()
                with self.assertRaises(ValueError):
                    run_maps("seed", retriever, Mock(), Mock(), Mock(), **limits)
                retriever.retrieve.assert_not_called()


class RetrievalBudgetTests(unittest.TestCase):
    def run_with_cap(self, cap, available=3):
        retriever, query, judge, answer = Mock(), Mock(), Mock(), Mock()
        retriever.retrieve.side_effect = lambda text, k: [{"text": text}] * min(k, available)
        query.run.return_value = "follow-up"
        judge.run.return_value = False
        answer.run.return_value = "answer"
        result = run_maps("seed", retriever, query, judge, answer,
                          top_k=3, max_rounds=3, max_chunks=cap)
        pool = answer.run.call_args.args[1]
        actual = sum(len(entry["chunks"]) for entry in pool)
        self.assertEqual(actual, result["n_chunks"])
        self.assertEqual(actual, result["sgwm"]["Gamma_ops"]["n_chunks"])
        self.assertLessEqual(actual, cap)
        return [call.kwargs["k"] for call in retriever.retrieve.call_args_list]

    def test_seed_respects_remaining_capacity(self):
        self.assertEqual(self.run_with_cap(2), [2])

    def test_last_query_requests_only_remaining_chunks(self):
        self.assertEqual(self.run_with_cap(4), [3, 1])

    def test_capacity_counts_returned_chunks(self):
        self.assertEqual(self.run_with_cap(5, available=2), [3, 3, 1])

    def test_zero_capacity_skips_retrieval(self):
        self.assertEqual(self.run_with_cap(0), [])

    def test_default_capacity_preserves_full_requests(self):
        self.assertEqual(self.run_with_cap(20), [3, 3, 3, 3])


if __name__ == "__main__":
    unittest.main()
