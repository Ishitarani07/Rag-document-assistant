import base64
import sys
import types
import unittest
import wave
from io import BytesIO
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

from rag_assistant import (
    DocumentChunk,
    create_chunks,
    detect_document_language,
    detect_language,
    extract_pdf_pages,
    extract_pdf_pages_with_ocr,
    generate_answer,
    generate_speech,
    split_text,
    summarize_document,
    transcribe_audio,
    translate_document,
    translate_query_for_retrieval,
)


def make_pypdf_modules(page_texts: list[str]) -> dict[str, types.ModuleType]:
    pypdf_module = types.ModuleType("pypdf")
    errors_module = types.ModuleType("pypdf.errors")

    class FakePdfReader:
        def __init__(self, _pdf_stream: BytesIO) -> None:
            self.is_encrypted = False
            self.pages = [
                SimpleNamespace(extract_text=lambda text=text: text)
                for text in page_texts
            ]

    pypdf_module.PdfReader = FakePdfReader
    errors_module.PdfReadError = type("PdfReadError", (Exception,), {})
    return {"pypdf": pypdf_module, "pypdf.errors": errors_module}


def make_ocr_modules(
    page_colors: list[tuple[int, int, int]],
    languages: tuple[str, ...] = ("eng", "hin", "pan"),
    confidence: str = "90",
    ocr_error: Exception | None = None,
) -> tuple[dict[str, types.ModuleType], Mock]:
    from PIL import Image

    pymupdf_module = types.ModuleType("pymupdf")
    pytesseract_module = types.ModuleType("pytesseract")
    image_bytes: list[bytes] = []
    for color in page_colors:
        image_buffer = BytesIO()
        Image.new("RGB", (20, 20), color).save(image_buffer, format="PNG")
        image_bytes.append(image_buffer.getvalue())

    class FakePixmap:
        def __init__(self, data: bytes) -> None:
            self.data = data

        def tobytes(self, _format: str) -> bytes:
            return self.data

    class FakePage:
        def __init__(self, data: bytes) -> None:
            self.pixmap = FakePixmap(data)

        def get_pixmap(self, **_kwargs: Any) -> FakePixmap:
            return self.pixmap

    class FakeDocument(list):
        closed = False

        def close(self) -> None:
            self.closed = True

    document = FakeDocument(FakePage(data) for data in image_bytes)
    pymupdf_module.open = Mock(return_value=document)
    pymupdf_module.Matrix = Mock(side_effect=lambda *args: args)

    pytesseract_module.TesseractError = type("TesseractError", (Exception,), {})
    pytesseract_module.TesseractNotFoundError = type(
        "TesseractNotFoundError", (Exception,), {}
    )
    pytesseract_module.Output = SimpleNamespace(DICT="dict")
    pytesseract_module.get_tesseract_version = Mock(return_value="5.5")
    pytesseract_module.get_languages = Mock(return_value=list(languages))
    result = {
        "text": ["recognized", "scanned", "text"],
        "conf": [confidence, confidence, confidence],
        "block_num": [1, 1, 1],
        "par_num": [1, 1, 1],
        "line_num": [1, 1, 2],
    }
    pytesseract_module.image_to_data = Mock(
        side_effect=ocr_error if ocr_error else None,
        return_value=result,
    )
    return (
        {"pymupdf": pymupdf_module, "pytesseract": pytesseract_module},
        pytesseract_module.image_to_data,
    )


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


class PDFOCRTests(unittest.TestCase):
    def test_text_pdf_skips_ocr(self) -> None:
        modules = make_pypdf_modules(["A sufficiently long selectable PDF page."])
        with patch.dict(sys.modules, modules):
            pages = extract_pdf_pages(b"pdf")

        self.assertEqual(pages, ["A sufficiently long selectable PDF page."])

    def test_mixed_pdf_ocr_preserves_original_page_numbers_and_quality(self) -> None:
        page_texts = [
            "This selectable page already has enough text to avoid OCR.",
            "Scanned title",
            "",
        ]
        ocr_modules, image_to_data = make_ocr_modules(
            [(0, 0, 0), (0, 0, 0), (255, 255, 255)],
            confidence="25",
        )
        modules = {**make_pypdf_modules(page_texts), **ocr_modules}
        progress: list[tuple[int, int, int]] = []

        with patch.dict(sys.modules, modules):
            result = extract_pdf_pages_with_ocr(
                b"pdf",
                progress_callback=lambda current, total, page: progress.append(
                    (current, total, page)
                ),
            )

        self.assertEqual(result.ocr_page_numbers, (2,))
        self.assertEqual(result.low_quality_page_numbers, (2,))
        self.assertIn("recognized scanned\ntext", result.pages[1])
        self.assertEqual(progress, [(1, 2, 2), (2, 2, 3)])
        self.assertEqual(image_to_data.call_count, 1)
        self.assertEqual(image_to_data.call_args.kwargs["lang"], "eng+hin+pan")
        chunks = create_chunks(result.pages, "mixed.pdf")
        self.assertTrue(any(chunk.page_number == 2 for chunk in chunks))

    def test_missing_ocr_language_data_is_reported_clearly(self) -> None:
        ocr_modules, _ = make_ocr_modules(
            [(0, 0, 0)],
            languages=("eng", "pan"),
        )
        modules = {**make_pypdf_modules([""]), **ocr_modules}

        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(RuntimeError, "Hindi \\(hin\\)"):
                extract_pdf_pages_with_ocr(b"pdf")

    def test_ocr_timeout_reports_the_original_pdf_page(self) -> None:
        ocr_modules, _ = make_ocr_modules(
            [(0, 0, 0)],
            ocr_error=RuntimeError("timed out"),
        )
        modules = {**make_pypdf_modules([""]), **ocr_modules}

        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(RuntimeError, "OCR failed on PDF page 1"):
                extract_pdf_pages_with_ocr(b"pdf")


class MultilingualTests(unittest.TestCase):
    def test_detects_hindi_punjabi_and_romanized_mixed_questions(self) -> None:
        self.assertEqual(detect_language("यह छात्रवृत्ति किसके लिए है?"), "Hindi")
        self.assertEqual(detect_language("ਇਹ ਸਕਾਲਰਸ਼ਿਪ ਕਿਸ ਲਈ ਹੈ?"), "Punjabi")
        self.assertEqual(
            detect_language("Is document mein scholarship ke liye eligibility kya hai?"),
            "Hinglish",
        )
        self.assertEqual(
            detect_language("What documents are required for me to apply?"),
            "English",
        )
        self.assertEqual(
            detect_language("Main is scholarship layi eligible haan?"),
            "Punjabi",
        )
        self.assertEqual(detect_language("Mujhe kya documents dene hain?"), "Hinglish")

    def test_detects_native_document_languages(self) -> None:
        self.assertEqual(detect_document_language(["Eligibility and application rules"]), "English")
        self.assertEqual(detect_document_language(["छात्रवृत्ति के लिए आवेदन और पात्रता शर्तें"]), "Hindi")
        self.assertEqual(detect_document_language(["ਵਜ਼ੀਫ਼ੇ ਲਈ ਅਰਜ਼ੀ ਅਤੇ ਯੋਗਤਾ ਦੀਆਂ ਸ਼ਰਤਾਂ"]), "Punjabi")

    def test_auto_answer_prompt_handles_english_hindi_punjabi_and_hinglish(self) -> None:
        cases = (
            ("What are the eligibility rules?", "Answer in English"),
            ("यह छात्रवृत्ति किसके लिए है?", "Answer in Hindi"),
            ("ਇਹ ਸਕਾਲਰਸ਼ਿਪ ਕਿਸ ਲਈ ਹੈ?", "Answer in Punjabi"),
            ("Mujhe kya documents dene hain?", "Answer in Hinglish"),
        )
        for question, expected_language in cases:
            with self.subTest(question=question), patch(
                "rag_assistant._generate_text",
                return_value="Grounded answer [Source 1].",
            ) as generate_text:
                answer = generate_answer(
                    question,
                    [DocumentChunk("Eligible students must apply.", "guide.pdf", 2)],
                    "test-api-key",
                )
                self.assertIn("[Source 1]", answer)
                self.assertIn(
                    expected_language,
                    generate_text.call_args.args[0],
                )

    def test_answer_prompt_requests_language_simplification_and_source_citations(self) -> None:
        client = Mock()
        client.interactions.create.return_value.output_text = (
            "यह सहायता पात्र छात्रों के लिए है। [Source 1]"
        )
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
                "यह छात्रवृत्ति किसके लिए है?",
                [DocumentChunk("Only eligible students may apply.", "guide.pdf", 4)],
                "test-api-key",
                response_language="Hindi",
                simple_language=True,
            )

        self.assertIn("[Source 1]", answer)
        request = client.interactions.create.call_args.kwargs["input"]
        self.assertIn("Answer in Hindi", request)
        self.assertIn("Explain in simple everyday language", request)
        self.assertIn("guide.pdf, page 4", request)

    def test_hinglish_answers_use_roman_script_and_keep_page_citations(self) -> None:
        question = "Mujhe simple words mein eligibility samjhao"
        with patch(
            "rag_assistant._generate_text",
            return_value="Aap eligible hain agar income limit meet hoti hai. [Source 1]",
        ) as generate_text:
            answer = generate_answer(
                question,
                [DocumentChunk("Applicants must meet the income limit.", "guide.pdf", 7)],
                "test-api-key",
                response_language="Hinglish",
            )

        prompt = generate_text.call_args.args[0]
        self.assertIn("[Source 1]", answer)
        self.assertIn("natural, conversational Hinglish in the Roman/Latin alphabet", prompt)
        self.assertIn("guide.pdf, page 7", prompt)
        self.assertIn("Explain in simple everyday language", prompt)

    def test_translation_keeps_original_page_markers_and_rejects_bad_page(self) -> None:
        with patch(
            "rag_assistant._generate_text",
            return_value="[Original PDF page 2]\nअनुवादित पाठ",
        ) as generate_text:
            result = translate_document(
                ["first page", "second page"],
                "test-api-key",
                "Hindi",
                selected_pages=[2],
            )

        self.assertIn("[Original PDF page 2]", result)
        self.assertIn("second page", generate_text.call_args.args[0])
        with self.assertRaises(ValueError):
            translate_document(["first page"], "test-api-key", "Hindi", [2])

    def test_summary_prompt_includes_page_citation_and_required_sections(self) -> None:
        with patch(
            "rag_assistant._generate_text",
            return_value="Key points [Page 1].",
        ) as generate_text:
            result = summarize_document(
                ["Eligibility details"],
                "test-api-key",
                "Punjabi",
            )

        self.assertIn("[Page 1]", result)
        prompt = generate_text.call_args.args[0]
        self.assertIn("eligibility criteria", prompt)
        self.assertIn("actionable checklist", prompt)
        self.assertIn("Write in Punjabi", prompt)

    def test_hinglish_summary_and_translation_request_romanized_output(self) -> None:
        with patch(
            "rag_assistant._generate_text",
            return_value="Document ka summary [Page 1].",
        ) as generate_text:
            summary = summarize_document(
                ["Applicants must submit proof of residence."],
                "test-api-key",
                "Hinglish",
                summary_type="Short summary",
            )
            translation = translate_document(
                ["Applicants must submit proof of residence."],
                "test-api-key",
                "Hinglish",
                selected_pages=[1],
            )

        self.assertIn("[Page 1]", summary)
        self.assertIn("Document ka summary", translation)
        self.assertIn("Roman/Latin alphabet", generate_text.call_args_list[0].args[0])
        self.assertIn("Roman/Latin alphabet", generate_text.call_args_list[1].args[0])

    def test_retrieval_translation_only_calls_gemini_for_non_english(self) -> None:
        with patch(
            "rag_assistant._generate_text",
            return_value="Am I eligible for this scholarship?",
        ) as generate_text:
            translated = translate_query_for_retrieval(
                "Main is scholarship layi eligible haan?",
                "test-api-key",
            )
            english = translate_query_for_retrieval(
                "Am I eligible for this scholarship?",
                "test-api-key",
            )

        self.assertEqual(translated, "Am I eligible for this scholarship?")
        self.assertEqual(english, "Am I eligible for this scholarship?")
        generate_text.assert_called_once()

    def test_hinglish_query_is_normalized_to_document_language(self) -> None:
        with patch(
            "rag_assistant._generate_text",
            side_effect=[
                "What scholarship eligibility requirements apply?",
                "इस छात्रवृत्ति के लिए कौन पात्र है?",
                "ਇਸ ਵਜ਼ੀਫ਼ੇ ਲਈ ਕੌਣ ਯੋਗ ਹੈ?",
            ],
        ) as generate_text:
            english_query = translate_query_for_retrieval(
                "Is document mein scholarship ke liye eligibility kya hai?",
                "test-api-key",
                document_language="English",
            )
            hindi_query = translate_query_for_retrieval(
                "Is document mein scholarship ke liye eligibility kya hai?",
                "test-api-key",
                document_language="Hindi",
            )
            punjabi_query = translate_query_for_retrieval(
                "Is document mein scholarship ke liye eligibility kya hai?",
                "test-api-key",
                document_language="Punjabi",
            )

        self.assertEqual(
            english_query,
            "What scholarship eligibility requirements apply?",
        )
        self.assertEqual(hindi_query, "इस छात्रवृत्ति के लिए कौन पात्र है?")
        self.assertEqual(punjabi_query, "ਇਸ ਵਜ਼ੀਫ਼ੇ ਲਈ ਕੌਣ ਯੋਗ ਹੈ?")
        self.assertIn("concise English", generate_text.call_args_list[0].args[0])
        self.assertIn("concise Hindi", generate_text.call_args_list[1].args[0])
        self.assertIn("concise Punjabi", generate_text.call_args_list[2].args[0])

    def test_followup_reuses_prior_question_for_retrieval_and_simple_hinglish(self) -> None:
        history = [
            {"role": "user", "content": "Explain the scholarship eligibility criteria."},
            {"role": "assistant", "content": "The applicant must meet the income limit. [Source 1]"},
        ]
        with patch(
            "rag_assistant._generate_text",
            side_effect=[
                "Explain the scholarship eligibility criteria simply.",
                "Eligibility is based on the stated income limit. [Source 1]",
            ],
        ) as generate_text:
            retrieval_query = translate_query_for_retrieval(
                "Ab mujhe simple Hinglish mein samjhao",
                "test-api-key",
                document_language="English",
                history=history,
            )
            answer = generate_answer(
                "Ab mujhe simple Hinglish mein samjhao",
                [DocumentChunk("Applicants must meet the income limit.", "guide.pdf", 9)],
                "test-api-key",
                history=history,
                response_language="Auto-detect",
            )

        self.assertIn("scholarship eligibility criteria", retrieval_query.lower())
        self.assertIn(
            "Previous user question: Explain the scholarship eligibility criteria.",
            generate_text.call_args_list[0].args[0],
        )
        answer_prompt = generate_text.call_args_list[1].args[0]
        self.assertIn("Answer in Hinglish", answer_prompt)
        self.assertIn("Roman/Latin alphabet", answer_prompt)
        self.assertIn("Explain in simple everyday language", answer_prompt)
        self.assertIn("guide.pdf, page 9", answer_prompt)

    def test_audio_transcription_returns_text_from_gemini(self) -> None:
        with patch("google.genai.Client") as client_class:
            client_class.return_value.interactions.create.return_value = (
                SimpleNamespace(output_text="यह छात्रवृत्ति किसके लिए है?")
            )

            transcript = transcribe_audio(b"wav-data", "audio/wav", "test-api-key")

        self.assertEqual(transcript, "यह छात्रवृत्ति किसके लिए है?")
        call = client_class.return_value.interactions.create.call_args
        self.assertEqual(call.kwargs["model"], "gemini-3.5-flash-lite")
        self.assertFalse(call.kwargs["store"])
        self.assertEqual(call.kwargs["input"][0]["data"].getvalue(), b"wav-data")
        self.assertEqual(call.kwargs["input"][0]["mime_type"], "audio/wav")

    def test_speech_audio_is_returned_as_wav(self) -> None:
        response = SimpleNamespace(
            output_audio=SimpleNamespace(
                data=base64.b64encode(b"\x00\x00" * 8).decode("ascii")
            )
        )
        with patch("google.genai.Client") as client_class:
            client_class.return_value.interactions.create.return_value = response
            audio = generate_speech("Grounded answer", "test-api-key", "Hindi")

        self.assertTrue(audio.startswith(b"RIFF"))
        with wave.open(BytesIO(audio), "rb") as wav_file:
            self.assertEqual(wav_file.getframerate(), 24000)
            self.assertEqual(wav_file.getnframes(), 8)
        client_class.assert_called_once_with(
            api_key="test-api-key",
            http_options={"api_version": "v1beta"},
        )
        request = client_class.return_value.interactions.create.call_args.kwargs
        self.assertEqual(request["model"], "gemini-3.8-flash-tts")
        self.assertEqual(request["input"], "Grounded answer")
        self.assertEqual(request["response_format"], {"type": "audio"})
        self.assertEqual(
            request["generation_config"], {"speech_config": [{"voice": "Kore"}]}
        )
        self.assertFalse(request["store"])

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
