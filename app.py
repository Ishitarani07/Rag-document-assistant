import hashlib
import os
from typing import Any

import streamlit as st
from sentence_transformers import SentenceTransformer

from rag_assistant import (
    AUTO_LANGUAGE,
    SUPPORTED_LANGUAGES,
    DocumentChunk,
    build_faiss_index,
    create_chunks,
    detect_language,
    detect_document_language,
    extract_pdf_pages_with_ocr,
    generate_answer,
    generate_speech,
    retrieve_chunks,
    summarize_document,
    transcribe_audio,
    translate_document,
    translate_query_for_retrieval,
)
from ui_styles import apply_app_styles


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MULTILINGUAL_EMBEDDING_MODEL = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
GEMINI_MODEL = "gemini-3.5-flash-lite"
LANGUAGE_OPTIONS = {
    "Auto Detect": AUTO_LANGUAGE,
    "English": "English",
    "Hindi": "Hindi",
    "Punjabi": "Punjabi",
    "Hinglish": "Hinglish",
}
SUMMARY_TYPES = (
    "Complete guide",
    "Short summary",
    "Detailed summary",
    "Key takeaways",
    "Important dates",
    "Eligibility criteria",
    "Action checklist",
)
UI_TEXT = {
    "English": {
        "title": "Document Assistant",
        "caption": "Ask questions about your PDF and get answers grounded in its contents.",
        "document": "Your document",
        "upload": "Upload a PDF",
        "api_key": "Gemini API key",
        "api_help": "Used only for Gemini requests. Set GEMINI_API_KEY to avoid entering it here.",
        "clear": "Clear chat",
        "settings": "Language and accessibility",
        "simple": "Explain in simple language",
        "translate_toggle": "Translate document",
        "voice": "Voice input",
        "transcribe": "Transcribe and ask",
        "upload_hint": "Upload a PDF to get started. Scanned pages are automatically processed with OCR.",
        "current": "Currently searching",
        "question": "Ask a question about this document",
        "api_warning": "Add a Gemini API key in the sidebar to use AI features.",
        "searching": "Searching the document and generating an answer...",
        "reading": "Reading and indexing your PDF...",
        "ocr_progress": "OCR: processing PDF page {page} ({current}/{total})...",
        "ocr_complete": "OCR processed {count} PDF page(s).",
        "ocr_quality": "OCR may be unreliable on PDF page(s) {pages}. Review the original pages; OCR can be inaccurate, especially for handwriting.",
        "sources": "Sources",
        "translate_heading": "Document translation",
        "translation_scope": "Pages to translate",
        "whole_document": "Entire document",
        "selected_pages": "Selected pages",
        "choose_pages": "Select PDF pages",
        "translate": "Translate",
        "translated_notice": "Translation is AI-generated. Page references point to the original PDF; review uncertain wording against the source.",
        "view": "Document view",
        "original": "Original",
        "translated": "Translated",
        "summary_heading": "Document summary",
        "summary_type": "Summary format",
        "summarize": "Generate summary",
        "summary_note": "Summary claims include original PDF page citations.",
        "summary_stale": "This summary uses a different language or format. Generate it again to refresh.",
        "empty_pages": "Select at least one PDF page.",
        "translation_stale": "The saved translation uses different language or pages. Translate again to refresh it.",
        "speech_error": "Could not generate speech",
        "transcription_error": "Could not transcribe audio",
        "answer_error": "Could not answer this question",
        "translation_error": "Could not translate the document",
        "summary_error": "Could not summarize the document",
        "no_translation": "Translate the document to view translated text.",
        "listen": "Listen to answer",
        "retrieval_error": "Could not prepare the question for document search",
    },
    "Hindi": {
        "title": "दस्तावेज़ सहायक",
        "caption": "अपने PDF के बारे में सवाल पूछें और दस्तावेज़ पर आधारित जवाब पाएँ।",
        "document": "आपका दस्तावेज़",
        "upload": "PDF अपलोड करें",
        "api_key": "Gemini API key",
        "api_help": "केवल Gemini अनुरोधों के लिए। GEMINI_API_KEY सेट करके इसे यहाँ दर्ज करने से बचें।",
        "clear": "चैट साफ़ करें",
        "settings": "भाषा और सुलभता",
        "simple": "सरल भाषा में समझाएँ",
        "translate_toggle": "दस्तावेज़ का अनुवाद करें",
        "voice": "आवाज़ से सवाल",
        "transcribe": "आवाज़ लिखें और पूछें",
        "upload_hint": "शुरू करने के लिए PDF अपलोड करें। स्कैन किए पेज अपने-आप OCR से प्रोसेस होंगे।",
        "current": "अभी खोजा जा रहा है",
        "question": "इस दस्तावेज़ के बारे में सवाल पूछें",
        "api_warning": "AI सुविधाओं के लिए साइडबार में Gemini API key जोड़ें।",
        "searching": "दस्तावेज़ खोजकर जवाब बनाया जा रहा है...",
        "reading": "PDF पढ़कर इंडेक्स बनाया जा रहा है...",
        "ocr_progress": "OCR: PDF पेज {page} प्रोसेस हो रहा है ({current}/{total})...",
        "ocr_complete": "OCR से {count} PDF पेज प्रोसेस किए गए।",
        "ocr_quality": "PDF पेज {pages} पर OCR भरोसेमंद नहीं हो सकता। मूल पेज जाँचें; हस्तलिखित पाठ में OCR गलतियाँ हो सकती हैं।",
        "sources": "स्रोत",
        "translate_heading": "दस्तावेज़ का अनुवाद",
        "translation_scope": "अनुवाद के पेज",
        "whole_document": "पूरा दस्तावेज़",
        "selected_pages": "चुने हुए पेज",
        "choose_pages": "PDF पेज चुनें",
        "translate": "अनुवाद करें",
        "translated_notice": "अनुवाद AI से बनाया गया है। पेज संदर्भ मूल PDF के हैं; संदिग्ध शब्दों को स्रोत से जाँचें।",
        "view": "दस्तावेज़ दृश्य",
        "original": "मूल",
        "translated": "अनुवाद",
        "summary_heading": "दस्तावेज़ का सारांश",
        "summary_type": "सारांश का प्रकार",
        "summarize": "सारांश बनाएँ",
        "summary_note": "सारांश के दावों के साथ मूल PDF पेज संदर्भ हैं।",
        "summary_stale": "यह सारांश दूसरी भाषा या प्रारूप में है। इसे फिर से बनाएँ।",
        "empty_pages": "कम-से-कम एक PDF पेज चुनें।",
        "translation_stale": "सहेजा गया अनुवाद दूसरी भाषा या पेजों का है। इसे फिर से अनुवाद करें।",
        "speech_error": "आवाज़ नहीं बना सके",
        "transcription_error": "आवाज़ लिख नहीं सके",
        "answer_error": "इस सवाल का जवाब नहीं दे सके",
        "translation_error": "दस्तावेज़ का अनुवाद नहीं कर सके",
        "summary_error": "दस्तावेज़ का सारांश नहीं बना सके",
        "no_translation": "अनुवाद देखने के लिए दस्तावेज़ का अनुवाद करें।",
        "listen": "जवाब सुनें",
        "retrieval_error": "दस्तावेज़ खोजने के लिए सवाल तैयार नहीं कर सके",
    },
    "Punjabi": {
        "title": "ਦਸਤਾਵੇਜ਼ ਸਹਾਇਕ",
        "caption": "ਆਪਣੇ PDF ਬਾਰੇ ਸਵਾਲ ਪੁੱਛੋ ਅਤੇ ਦਸਤਾਵੇਜ਼ ਉੱਤੇ ਆਧਾਰਿਤ ਜਵਾਬ ਲਵੋ।",
        "document": "ਤੁਹਾਡਾ ਦਸਤਾਵੇਜ਼",
        "upload": "PDF ਅੱਪਲੋਡ ਕਰੋ",
        "api_key": "Gemini API key",
        "api_help": "ਸਿਰਫ਼ Gemini ਬੇਨਤੀਆਂ ਲਈ। ਇੱਥੇ ਦਰਜ ਕਰਨ ਤੋਂ ਬਚਣ ਲਈ GEMINI_API_KEY ਸੈੱਟ ਕਰੋ।",
        "clear": "ਚੈਟ ਸਾਫ਼ ਕਰੋ",
        "settings": "ਭਾਸ਼ਾ ਅਤੇ ਪਹੁੰਚਯੋਗਤਾ",
        "simple": "ਸੌਖੀ ਭਾਸ਼ਾ ਵਿੱਚ ਸਮਝਾਓ",
        "translate_toggle": "ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਕਰੋ",
        "voice": "ਆਵਾਜ਼ ਰਾਹੀਂ ਸਵਾਲ",
        "transcribe": "ਆਵਾਜ਼ ਲਿਖੋ ਅਤੇ ਪੁੱਛੋ",
        "upload_hint": "ਸ਼ੁਰੂ ਕਰਨ ਲਈ PDF ਅੱਪਲੋਡ ਕਰੋ। ਸਕੈਨ ਕੀਤੇ ਪੰਨੇ ਆਪਣੇ-ਆਪ OCR ਨਾਲ ਪ੍ਰੋਸੈਸ ਹੋਣਗੇ।",
        "current": "ਹੁਣ ਖੋਜਿਆ ਜਾ ਰਿਹਾ ਹੈ",
        "question": "ਇਸ ਦਸਤਾਵੇਜ਼ ਬਾਰੇ ਸਵਾਲ ਪੁੱਛੋ",
        "api_warning": "AI ਵਿਸ਼ੇਸ਼ਤਾਵਾਂ ਲਈ ਸਾਈਡਬਾਰ ਵਿੱਚ Gemini API key ਜੋੜੋ।",
        "searching": "ਦਸਤਾਵੇਜ਼ ਵਿੱਚੋਂ ਜਾਣਕਾਰੀ ਲੱਭੀ ਜਾ ਰਹੀ ਹੈ...",
        "reading": "PDF ਪੜ੍ਹ ਕੇ ਇੰਡੈਕਸ ਬਣਾਇਆ ਜਾ ਰਿਹਾ ਹੈ...",
        "ocr_progress": "OCR: PDF ਪੰਨਾ {page} ਪ੍ਰੋਸੈਸ ਹੋ ਰਿਹਾ ਹੈ ({current}/{total})...",
        "ocr_complete": "OCR ਨਾਲ {count} PDF ਪੰਨੇ ਪ੍ਰੋਸੈਸ ਕੀਤੇ ਗਏ।",
        "ocr_quality": "PDF ਪੰਨਾ {pages} ਉੱਤੇ OCR ਭਰੋਸੇਯੋਗ ਨਹੀਂ ਹੋ ਸਕਦਾ। ਅਸਲ ਪੰਨੇ ਜਾਂਚੋ; ਹੱਥ-ਲਿਖਤ ਪਾਠ ਵਿੱਚ OCR ਗਲਤੀਆਂ ਹੋ ਸਕਦੀਆਂ ਹਨ।",
        "sources": "ਸਰੋਤ",
        "translate_heading": "ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ",
        "translation_scope": "ਅਨੁਵਾਦ ਲਈ ਪੰਨੇ",
        "whole_document": "ਪੂਰਾ ਦਸਤਾਵੇਜ਼",
        "selected_pages": "ਚੁਣੇ ਹੋਏ ਪੰਨੇ",
        "choose_pages": "PDF ਪੰਨੇ ਚੁਣੋ",
        "translate": "ਅਨੁਵਾਦ ਕਰੋ",
        "translated_notice": "ਅਨੁਵਾਦ AI ਨਾਲ ਬਣਾਇਆ ਗਿਆ ਹੈ। ਪੰਨਾ ਹਵਾਲੇ ਅਸਲ PDF ਦੇ ਹਨ; ਸ਼ੱਕੀ ਸ਼ਬਦਾਂ ਨੂੰ ਸਰੋਤ ਨਾਲ ਜਾਂਚੋ।",
        "view": "ਦਸਤਾਵੇਜ਼ ਦ੍ਰਿਸ਼",
        "original": "ਅਸਲ",
        "translated": "ਅਨੁਵਾਦ",
        "summary_heading": "ਦਸਤਾਵੇਜ਼ ਦਾ ਸਾਰ",
        "summary_type": "ਸਾਰ ਦੀ ਕਿਸਮ",
        "summarize": "ਸਾਰ ਬਣਾਓ",
        "summary_note": "ਸਾਰ ਦੇ ਦਾਅਵਿਆਂ ਨਾਲ ਅਸਲ PDF ਪੰਨਾ ਹਵਾਲੇ ਦਿੱਤੇ ਗਏ ਹਨ।",
        "summary_stale": "ਇਹ ਸਾਰ ਵੱਖਰੀ ਭਾਸ਼ਾ ਜਾਂ ਰੂਪ ਵਿੱਚ ਹੈ। ਇਸਨੂੰ ਮੁੜ ਬਣਾਓ।",
        "empty_pages": "ਘੱਟੋ-ਘੱਟ ਇੱਕ PDF ਪੰਨਾ ਚੁਣੋ।",
        "translation_stale": "ਸੰਭਾਲਿਆ ਅਨੁਵਾਦ ਵੱਖਰੀ ਭਾਸ਼ਾ ਜਾਂ ਪੰਨਿਆਂ ਲਈ ਹੈ। ਮੁੜ ਅਨੁਵਾਦ ਕਰੋ।",
        "speech_error": "ਆਵਾਜ਼ ਨਹੀਂ ਬਣ ਸਕੀ",
        "transcription_error": "ਆਵਾਜ਼ ਲਿਖੀ ਨਹੀਂ ਜਾ ਸਕੀ",
        "answer_error": "ਇਸ ਸਵਾਲ ਦਾ ਜਵਾਬ ਨਹੀਂ ਦੇ ਸਕੇ",
        "translation_error": "ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਨਹੀਂ ਕਰ ਸਕੇ",
        "summary_error": "ਦਸਤਾਵੇਜ਼ ਦਾ ਸਾਰ ਨਹੀਂ ਬਣਾ ਸਕੇ",
        "no_translation": "ਅਨੁਵਾਦ ਵੇਖਣ ਲਈ ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਕਰੋ।",
        "listen": "ਜਵਾਬ ਸੁਣੋ",
        "retrieval_error": "ਦਸਤਾਵੇਜ਼ ਖੋਜਣ ਲਈ ਸਵਾਲ ਤਿਆਰ ਨਹੀਂ ਕਰ ਸਕੇ",
    },
}
UI_TEXT["Hinglish"] = {
    **UI_TEXT["English"],
    "title": "Document Assistant",
    "caption": "Apne PDF ke baare mein sawaal poochhein aur document se grounded jawab paayen.",
    "document": "Aapka document",
    "upload": "PDF upload karein",
    "api_help": "Sirf Gemini requests ke liye. GEMINI_API_KEY set karke yahan key dene se bachein.",
    "clear": "Chat clear karein",
    "settings": "Language aur accessibility",
    "simple": "Simple language mein samjhao",
    "translate_toggle": "Document translate karein",
    "voice": "Voice input",
    "transcribe": "Transcribe karke poochhein",
    "upload_hint": "Shuru karne ke liye PDF upload karein. Scanned pages automatically OCR se process honge.",
    "current": "Abhi search ho raha hai",
    "question": "Is document ke baare mein sawaal poochhein",
    "api_warning": "AI features use karne ke liye sidebar mein Gemini API key add karein.",
    "searching": "Document search karke jawab banaya ja raha hai...",
    "reading": "PDF read karke index banaya ja raha hai...",
    "ocr_progress": "OCR: PDF page {page} process ho raha hai ({current}/{total})...",
    "ocr_complete": "OCR se {count} PDF page(s) process hue.",
    "ocr_quality": "PDF page(s) {pages} par OCR galat ho sakta hai. Original pages check karein; handwriting mein OCR ki accuracy kam ho sakti hai.",
    "sources": "Sources",
    "translate_heading": "Document translation",
    "translation_scope": "Kaunse pages translate karne hain",
    "whole_document": "Poora document",
    "selected_pages": "Selected pages",
    "choose_pages": "PDF pages select karein",
    "translate": "Translate karein",
    "translated_notice": "Translation AI se banayi gayi hai. Page references original PDF ke hain; uncertain wording ko source se check karein.",
    "view": "Document view",
    "original": "Original",
    "translated": "Translated",
    "summary_heading": "Document summary",
    "summary_type": "Summary format",
    "summarize": "Summary banayein",
    "summary_note": "Summary ke claims ke saath original PDF page citations hain.",
    "summary_stale": "Yeh summary kisi aur language ya format mein hai. Refresh karne ke liye dobara generate karein.",
    "empty_pages": "Kam se kam ek PDF page select karein.",
    "translation_stale": "Saved translation kisi aur language ya pages ki hai. Refresh karne ke liye dobara translate karein.",
    "speech_error": "Speech generate nahi ho paayi",
    "transcription_error": "Audio transcribe nahi ho paaya",
    "answer_error": "Is sawaal ka jawab nahi mil paaya",
    "translation_error": "Document translate nahi ho paaya",
    "summary_error": "Document summary nahi ban paayi",
    "no_translation": "Translated text dekhne ke liye document translate karein.",
    "listen": "Answer sunayein",
    "retrieval_error": "Document search ke liye sawaal prepare nahi ho paaya",
}
SUMMARY_LABELS = {
    "English": dict(zip(SUMMARY_TYPES, SUMMARY_TYPES)),
    "Hindi": dict(
        zip(
            SUMMARY_TYPES,
            (
                "पूरा मार्गदर्शन",
                "संक्षिप्त सारांश",
                "विस्तृत सारांश",
                "मुख्य बातें",
                "महत्वपूर्ण तारीखें",
                "पात्रता शर्तें",
                "काम की सूची",
            ),
        )
    ),
    "Punjabi": dict(
        zip(
            SUMMARY_TYPES,
            (
                "ਪੂਰੀ ਜਾਣਕਾਰੀ",
                "ਛੋਟਾ ਸਾਰ",
                "ਵਿਸਥਾਰ ਨਾਲ ਸਾਰ",
                "ਮੁੱਖ ਗੱਲਾਂ",
                "ਮਹੱਤਵਪੂਰਨ ਤਾਰੀਖਾਂ",
                "ਯੋਗਤਾ ਦੀਆਂ ਸ਼ਰਤਾਂ",
                "ਕੰਮਾਂ ਦੀ ਸੂਚੀ",
            ),
        )
    ),
    "Hinglish": {
        "Complete guide": "Poora guide",
        "Short summary": "Short summary",
        "Detailed summary": "Detailed summary",
        "Key takeaways": "Main points",
        "Important dates": "Important dates",
        "Eligibility criteria": "Eligibility conditions",
        "Action checklist": "Karne ke kaam",
    },
}


@st.cache_resource(show_spinner="Loading the embedding model...")
def load_embedding_model(model_name: str = EMBEDDING_MODEL) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def embedding_model_for_document(document_language: str) -> str:
    if document_language in {"Hindi", "Punjabi"}:
        return MULTILINGUAL_EMBEDDING_MODEL
    return EMBEDDING_MODEL


def get_api_key(label: str, help_text: str) -> str:
    configured_key = os.getenv("GEMINI_API_KEY", "")
    if "gemini_api_key" not in st.session_state:
        st.session_state["gemini_api_key"] = configured_key
    return st.text_input(
        label,
        type="password",
        help=help_text,
        key="gemini_api_key",
    ).strip()


def initialize_session() -> None:
    defaults: dict[str, Any] = {
        "document_hash": None,
        "document_name": None,
        "document_language": None,
        "embedding_model": EMBEDDING_MODEL,
        "pages": [],
        "ocr_page_numbers": [],
        "low_quality_page_numbers": [],
        "chunks": [],
        "index": None,
        "messages": [],
        "translation": None,
        "translation_language": None,
        "translation_pages": None,
        "summary": None,
        "summary_language": None,
        "summary_type": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def index_upload(uploaded_file: Any, labels: dict[str, str]) -> None:
    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    if file_hash == st.session_state.document_hash:
        document_language = st.session_state.document_language or detect_document_language(
            st.session_state.pages
        )
        embedding_model = embedding_model_for_document(document_language)
        if st.session_state.embedding_model == embedding_model:
            st.session_state.document_language = document_language
            return

    st.session_state.document_hash = None
    st.session_state.document_name = None
    st.session_state.document_language = None
    st.session_state.embedding_model = EMBEDDING_MODEL
    st.session_state.pages = []
    st.session_state.ocr_page_numbers = []
    st.session_state.low_quality_page_numbers = []
    st.session_state.chunks = []
    st.session_state.index = None
    st.session_state.messages = []
    st.session_state.translation = None
    st.session_state.translation_language = None
    st.session_state.translation_pages = None
    st.session_state.summary = None
    st.session_state.summary_language = None
    st.session_state.summary_type = None
    progress_bar = st.progress(0, text=labels["reading"])
    processing_status = st.status(labels["reading"], expanded=True)

    def update_ocr_progress(current: int, total: int, page_number: int) -> None:
        progress_bar.progress(
            current / total,
            text=labels["ocr_progress"].format(
                page=page_number,
                current=current,
                total=total,
            ),
        )

    try:
        extraction = extract_pdf_pages_with_ocr(
            file_bytes,
            progress_callback=update_ocr_progress,
        )
        pages = extraction.pages
        chunks = create_chunks(pages, uploaded_file.name)
        document_language = detect_document_language(pages)
        embedding_model = embedding_model_for_document(document_language)
        embedder = load_embedding_model(embedding_model)
        index = build_faiss_index(chunks, embedder)
    except (ValueError, RuntimeError) as error:
        progress_bar.empty()
        processing_status.update(label=labels["reading"], state="error")
        st.error(str(error))
        return

    progress_bar.empty()
    processing_status.update(label=labels["reading"], state="complete")
    st.session_state.document_hash = file_hash
    st.session_state.document_name = uploaded_file.name
    st.session_state.document_language = document_language
    st.session_state.embedding_model = embedding_model
    st.session_state.pages = pages
    st.session_state.ocr_page_numbers = list(extraction.ocr_page_numbers)
    st.session_state.low_quality_page_numbers = list(
        extraction.low_quality_page_numbers
    )
    st.session_state.chunks = chunks
    st.session_state.index = index
    st.success(f"Indexed {len(pages)} pages into {len(chunks)} searchable chunks.")


def show_sources(sources: list[DocumentChunk], label: str) -> None:
    with st.expander(label):
        for number, chunk in enumerate(sources, start=1):
            st.markdown(f"**[{number}] {chunk.source}, page {chunk.page_number}**")
            st.caption(chunk.text)


def render_assistant_message(
    message: dict[str, Any],
    message_index: int,
    api_key: str,
    language: str,
    labels: dict[str, str],
) -> None:
    st.markdown(message["content"])
    if message.get("sources"):
        show_sources(message["sources"], labels["sources"])

    if st.button(labels["listen"], key=f"listen_{message_index}"):
        if not api_key:
            st.warning(labels["api_warning"])
        else:
            try:
                message["audio"] = generate_speech(
                    message["content"],
                    api_key,
                    message.get("speech_language", language),
                )
            except (ValueError, RuntimeError) as error:
                st.error(f"{labels['speech_error']}: {error}")
    if message.get("audio"):
        st.audio(message["audio"], format="audio/wav", alt="Spoken answer")


def render_empty_state(upload_hint: str) -> None:
    with st.container(key="empty-state"):
        st.subheader(
            "Your document workspace is ready",
            icon=":material/auto_awesome:",
        )
        st.markdown(upload_hint)
        st.caption(
            "Text PDFs, scanned pages, and mixed documents are supported. "
            "Your indexed content stays in this session."
        )


def render_document_overview() -> None:
    page_count = len(st.session_state.pages)
    chunk_count = len(st.session_state.chunks)
    ocr_page_count = len(st.session_state.ocr_page_numbers)

    with st.container(key="document-overview"):
        st.caption(
            f":material/description: {st.session_state.document_name} "
            f"· {st.session_state.document_language} document"
        )
        page_column, chunk_column, ocr_column = st.columns(3)
        page_column.metric("Pages indexed", page_count)
        chunk_column.metric("Searchable chunks", chunk_count)
        ocr_column.metric("Pages processed with OCR", ocr_page_count)

        with st.container(horizontal=True):
            st.badge("Index ready", icon=":material/check_circle:", color="green")
            if ocr_page_count:
                st.badge(
                    f"OCR · {ocr_page_count} pages",
                    icon=":material/document_scanner:",
                    color="violet",
                )
            else:
                st.badge(
                    "OCR not needed",
                    icon=":material/text_snippet:",
                    color="blue",
                )


def main() -> None:
    st.set_page_config(
        page_title="Document Intelligence Assistant",
        page_icon=":material/auto_awesome:",
        layout="wide",
    )
    initialize_session()
    apply_app_styles()

    with st.sidebar:
        with st.container(key="app-brand"):
            st.markdown(":material/auto_awesome: **Document Assistant**")
            st.caption("A focused workspace for your documents")

        display_language = st.selectbox(
            "Language preference / पसंदीदा भाषा / ਪਸੰਦੀਦਾ ਭਾਸ਼ਾ / Bhasha chunein",
            list(LANGUAGE_OPTIONS),
            key="preferred_language",
        )
        preferred_language = LANGUAGE_OPTIONS[display_language]
        ui_language = preferred_language if preferred_language in UI_TEXT else "English"
        labels = UI_TEXT[ui_language]
        st.caption("DOCUMENT WORKSPACE")
        with st.container(key="upload-card"):
            uploaded_file = st.file_uploader(
                labels["upload"],
                type=["pdf"],
                key="document_upload",
            )
            if uploaded_file is not None:
                st.markdown(f":material/picture_as_pdf: **{uploaded_file.name}**")
                st.caption(f"{uploaded_file.size / 1024:.0f} KB · PDF selected")

        st.caption("GEMINI")
        api_key = get_api_key(labels["api_key"], labels["api_help"])

        st.subheader(labels["settings"], icon=":material/tune:")
        st.toggle(labels["simple"], key="simple_language")
        translate_enabled = st.toggle(labels["translate_toggle"], key="translate_enabled")

        st.subheader("Voice", icon=":material/graphic_eq:")
        audio_file = st.audio_input(labels["voice"], key="voice_input")
        transcribe_clicked = st.button(
            labels["transcribe"],
            disabled=audio_file is None,
            key="transcribe_audio",
            icon=":material/mic:",
            width="stretch",
        )
        if st.button(
            labels["clear"],
            icon=":material/delete_sweep:",
            width="stretch",
        ):
            st.session_state.messages = []
            st.rerun()

    with st.container(key="app-hero"):
        st.caption("AI DOCUMENT WORKSPACE")
        st.title(
            "Document Intelligence Assistant",
            icon=":material/auto_awesome:",
        )
        st.markdown("Understand, analyze and interact with your documents using AI.")

    if uploaded_file is None:
        render_empty_state(labels["upload_hint"])
        return

    index_upload(uploaded_file, labels)
    if st.session_state.index is None:
        return

    render_document_overview()
    if st.session_state.low_quality_page_numbers:
        st.warning(
            labels["ocr_quality"].format(
                pages=", ".join(
                    str(page_number)
                    for page_number in st.session_state.low_quality_page_numbers
                )
            )
        )

    if translate_enabled:
        with st.container(key="translation-panel", border=True):
            st.subheader(labels["translate_heading"], icon=":material/translate:")
            scope_labels = [labels["whole_document"], labels["selected_pages"]]
            selected_scope = st.selectbox(labels["translation_scope"], scope_labels)
            page_numbers = list(range(1, len(st.session_state.pages) + 1))
            if selected_scope == labels["selected_pages"]:
                selected_pages = st.multiselect(
                    labels["choose_pages"],
                    page_numbers,
                    default=page_numbers[:1],
                )
            else:
                selected_pages = page_numbers

            if st.button(
                labels["translate"],
                disabled=not selected_pages or not api_key,
                key="translate_document",
                icon=":material/translate:",
            ):
                try:
                    with st.spinner(labels["searching"]):
                        st.session_state.translation = translate_document(
                            st.session_state.pages,
                            api_key,
                            preferred_language
                            if preferred_language in SUPPORTED_LANGUAGES
                            else "English",
                            selected_pages=selected_pages,
                            model=GEMINI_MODEL,
                        )
                    st.session_state.translation_language = (
                        preferred_language
                        if preferred_language in SUPPORTED_LANGUAGES
                        else "English"
                    )
                    st.session_state.translation_pages = list(selected_pages)
                except (ValueError, RuntimeError) as error:
                    st.error(f"{labels['translation_error']}: {error}")

            translation_matches = (
                st.session_state.translation
                and st.session_state.translation_language
                == (
                    preferred_language
                    if preferred_language in SUPPORTED_LANGUAGES
                    else "English"
                )
                and st.session_state.translation_pages == list(selected_pages)
            )
            document_view = st.segmented_control(
                labels["view"],
                [labels["original"], labels["translated"]],
                default=labels["original"],
            )
            if document_view == labels["translated"]:
                if translation_matches:
                    st.markdown(st.session_state.translation)
                    st.caption(labels["translated_notice"])
                else:
                    st.info(
                        labels["translation_stale"]
                        if st.session_state.translation
                        else labels["no_translation"]
                    )
            elif selected_pages:
                for page_number in selected_pages:
                    page_text = st.session_state.pages[page_number - 1]
                    if page_text.strip():
                        st.markdown(
                            f"**{st.session_state.document_name}, page {page_number}**"
                        )
                        st.text(page_text)
            elif selected_scope == labels["selected_pages"]:
                st.info(labels["empty_pages"])

    with st.expander(
        labels["summary_heading"],
        icon=":material/summarize:",
    ):
        summary_labels = SUMMARY_LABELS[ui_language]
        selected_summary_label = st.selectbox(
            labels["summary_type"],
            list(summary_labels.values()),
            key=f"summary_type_choice_{ui_language}",
        )
        summary_type = next(
            kind for kind, translated_label in summary_labels.items()
            if translated_label == selected_summary_label
        )
        if st.button(
            labels["summarize"],
            disabled=not api_key,
            key="summarize_document",
        ):
            try:
                summary_language = (
                    preferred_language
                    if preferred_language in SUPPORTED_LANGUAGES
                    else "English"
                )
                with st.spinner(labels["searching"]):
                    st.session_state.summary = summarize_document(
                        st.session_state.pages,
                        api_key,
                        summary_language,
                        summary_type=summary_type,
                        model=GEMINI_MODEL,
                    )
                st.session_state.summary_language = summary_language
                st.session_state.summary_type = summary_type
            except (ValueError, RuntimeError) as error:
                st.error(f"{labels['summary_error']}: {error}")
        active_summary_language = (
            preferred_language
            if preferred_language in SUPPORTED_LANGUAGES
            else "English"
        )
        if (
            st.session_state.summary
            and st.session_state.summary_language == active_summary_language
            and st.session_state.summary_type == summary_type
        ):
            st.markdown(st.session_state.summary)
            st.caption(labels["summary_note"])
        elif st.session_state.summary:
            st.info(labels["summary_stale"])

    st.subheader("Conversation", icon=":material/chat:")
    if not st.session_state.messages:
        with st.container(key="chat-empty-state"):
            st.caption(
                ":material/forum: Ask a question about this document to begin. "
                "Answers use retrieved passages and include page references."
            )

    for message_index, message in enumerate(st.session_state.messages):
        role = message["role"]
        with st.container(key=f"message-{role}-{message_index}"):
            with st.chat_message(
                role,
                avatar=(
                    ":material/auto_awesome:"
                    if role == "assistant"
                    else ":material/person:"
                ),
            ):
                if role == "assistant":
                    render_assistant_message(
                        message,
                        message_index,
                        api_key,
                        preferred_language
                        if preferred_language in SUPPORTED_LANGUAGES
                        else "English",
                        labels,
                    )
                else:
                    st.markdown(message["content"])

    prompt = st.chat_input(labels["question"], key="chat_prompt")
    if transcribe_clicked and audio_file is not None:
        if not api_key:
            st.warning(labels["api_warning"])
            return
        try:
            with st.spinner(labels["searching"]):
                prompt = transcribe_audio(
                    audio_file.getvalue(),
                    audio_file.type or "audio/wav",
                    api_key,
                )
        except (ValueError, RuntimeError) as error:
            st.error(f"{labels['transcription_error']}: {error}")
            return

    if not prompt:
        return
    if not api_key:
        st.warning(labels["api_warning"])
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    history = st.session_state.messages[:-1]
    try:
        retrieval_query = translate_query_for_retrieval(
            prompt,
            api_key,
            model=GEMINI_MODEL,
            document_language=st.session_state.document_language,
            history=history,
        )
    except (ValueError, RuntimeError) as error:
        st.error(f"{labels['retrieval_error']}: {error}")
        return

    try:
        embedder = load_embedding_model(st.session_state.embedding_model)
        sources = retrieve_chunks(
            retrieval_query,
            st.session_state.index,
            st.session_state.chunks,
            embedder,
        )
        speech_language = (
            preferred_language
            if preferred_language in SUPPORTED_LANGUAGES
            else detect_language(prompt)
        )
        if speech_language not in SUPPORTED_LANGUAGES:
            speech_language = "Hindi" if speech_language == "Hinglish" else "Punjabi"
        with st.chat_message("assistant"):
            with st.spinner(labels["searching"]):
                answer = generate_answer(
                    prompt,
                    sources,
                    api_key,
                    history=history,
                    model=GEMINI_MODEL,
                    response_language=preferred_language,
                    simple_language=st.session_state.simple_language,
                )
            assistant_message: dict[str, Any] = {
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "speech_language": speech_language,
            }
            st.session_state.messages.append(assistant_message)
            render_assistant_message(
                assistant_message,
                len(st.session_state.messages) - 1,
                api_key,
                speech_language,
                labels,
            )
    except (ValueError, RuntimeError) as error:
        st.error(f"{labels['answer_error']}: {error}")


if __name__ == "__main__":
    main()
