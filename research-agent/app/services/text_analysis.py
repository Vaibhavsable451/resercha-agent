from langdetect import DetectorFactory, LangDetectException, detect
from yake import KeywordExtractor

DetectorFactory.seed = 0

SUPPORTED_KEYWORD_LANGUAGES = {
    "de",
    "en",
    "es",
    "fr",
    "hi",
    "it",
    "ja",
    "pt",
    "ru",
    "zh",
}


def classify_query_intent(text: str) -> str:
    lowered = text.casefold()
    if any(term in lowered for term in ("compare", "versus", "vs.", "difference")):
        return "comparison"
    if any(term in lowered for term in ("forecast", "predict", "future", "outlook")):
        return "forecast"
    if any(term in lowered for term in ("how ", "why ")):
        return "explanation"
    if any(term in lowered for term in ("review", "overview", "summarize", "summary")):
        return "review"
    if lowered.startswith(("what ", "who ", "when ", "where ", "which ")):
        return "fact_finding"
    return "other"


def analyze_text(text: str) -> dict[str, str | list[str]]:
    try:
        language = detect(text)
    except LangDetectException:
        language = "unknown"

    keyword_language = (
        language if language in SUPPORTED_KEYWORD_LANGUAGES else "en"
    )
    extractor = KeywordExtractor(lan=keyword_language, n=1, top=8, dedupLim=0.9)
    keywords = [
        phrase
        for phrase, _score in extractor.extract_keywords(text)
        if phrase.strip()
    ]
    return {"language": language, "keywords": keywords}
