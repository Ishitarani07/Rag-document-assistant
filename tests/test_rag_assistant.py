import sys
import types
import unittest
from unittest.mock import Mock, patch

from rag_assistant import DocumentChunk, create_chunks, generate_answer, split_text


class SplitTextTests(unittest.TestCase):
    def test_splits_text_on_word_boundaries_with_overlap(self) -> None:
        chunks = split_text("one two three four five six", chunk_size=14, overlap=4)

        self.assertEqual(chunks, ["one two three four", "four five six"])

    def test_empty_text_returns_no_chunks(self) -> None:
        self.assertEqual(split_text(" \n\t "), [])

    def test_rejects_invalid_overlap(self) -> None:
        with self.assertRaises(ValueError):
            split_text("some text", chunk_size=10, overlap=10)

    def test_chunks_keep_source_page_numbers_and_skip_blank_pages(self) -> None:
        chunks = create_chunks(
            ["first page", "  ", "third page"],
            "notes.pdf",
            chunk_size=20,
            overlap=4,
        )

        self.assertEqual(
            [(chunk.text, chunk.source, chunk.page_number) for chunk in chunks],
            [("first page", "notes.pdf", 1), ("third page", "notes.pdf", 3)],
        )

    def test_answer_uses_current_model_and_stateless_interactions(self) -> None:
        client = Mock()
        client.interactions.create.return_value.output_text = "The answer is 92% [Source 1]."
        genai_module = types.ModuleType("google.genai")
        genai_module.Client = Mock(return_value=client)
        google_module = types.ModuleType("google")
        google_module.genai = genai_module
        errors_module = types.ModuleType("google.genai.errors")
        errors_module.APIError = type("APIError", (Exception,), {})
        genai_module.__path__ = []

        with patch.dict(
            sys.modules,
            {
                "google": google_module,
                "google.genai": genai_module,
                "google.genai.errors": errors_module,
            },
        ):
            answer = generate_answer(
                "What is the candidate's 10th percentage?",
                [DocumentChunk("10th percentage: 92%", "resume.pdf", 1)],
                "test-api-key",
            )

        self.assertEqual(answer, "The answer is 92% [Source 1].")
        client.interactions.create.assert_called_once()
        call = client.interactions.create.call_args
        self.assertEqual(call.kwargs["model"], "gemini-3.5-flash-lite")
        self.assertFalse(call.kwargs["store"])
        self.assertIn("10th percentage: 92%", call.kwargs["input"])


if __name__ == "__main__":
    unittest.main()
