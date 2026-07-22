import re
import math
import time

STOPWORDS = {
    "a", "an", "and", "the", "of", "in", "on", "at", "for", "with",
    "to", "from", "by", "is", "are", "was", "were", "be", "been",
    "has", "have", "had", "it", "this", "that", "these", "those",
    "as", "but", "or", "if", "so", "such", "into", "its", "then",
    "than", "too", "very", "can", "will", "just", "out", "about",
    "we", "i", "you", "he", "she", "they", "me", "him", "her",
    "us", "our", "your", "their", "my", "his", "do", "did", "does",
    "not", "no", "up", "all", "one", "two", "also", "would", "could",
    "should", "there", "what", "which", "who", "when", "how", "get",
    "like", "know", "think", "want", "go", "going", "got", "really",
    "okay", "right", "yeah", "uh", "um", "oh", "well", "now", "here",
    "see", "let", "make", "take", "come", "back", "way", "look",
    "even", "still", "another", "may", "might", "need",
    "use", "used", "using", "things", "thing", "put", "good", "new"
}

LAST_SUMMARY_TIME = 0
SUMMARY_MIN_INTERVAL = 1

# Filler/noise words common in spoken transcripts
FILLER_PATTERN = re.compile(
    r"\b(um+|uh+|hmm+|ah+|er+|oh+|yeah+|yep|nope|okay|ok|right|"
    r"alright|basically|literally|actually|honestly|obviously|"
    r"you know|i mean|kind of|sort of|like i said|so yeah|"
    r"guys|folks)\b",
    re.IGNORECASE
)


def strip_fillers(text: str) -> str:
    """Remove spoken filler words from transcript text."""
    text = FILLER_PATTERN.sub("", text)
    text = re.sub(r"\s{2,}", " ", text)
    # Remove stray punctuation left after filler removal
    text = re.sub(r'\s+([?.!,])', r'\1', text) # space before punctuation
    text = re.sub(r'[,.]\s*,', ',', text)      # ".," or ",," -> ","
    text = re.sub(r'[,.]\s*\.', '.', text)     # ",." or ".." -> "."
    text = re.sub(r'[.,]\s*\?', '?', text)     # ".?" or ",?" -> "?"
    text = re.sub(r'\?\s*[.,]', '?', text)     # "?." or "?," -> "?"
    text = re.sub(r'([?.!,])\1+', r'\1', text) # duplicate punctuation
    text = re.sub(r'^[,?.!\s]+', '', text)     # remove leading punctuation/spaces
    text = re.sub(r'\s*,\s*\?', '.', text)
    text = re.sub(r'\s*\?\s*\.', '.', text)
    text = re.sub(r',\s*\.', '.', text)
    text = re.sub(r'\s+([?.!,])', r'\1', text)
    text = re.sub(r'^[,?.!\s]+', '', text)
    
    return text.strip()


def to_third_person(text: str) -> str:
    """
    Convert first/second person transcript language to third person
    so the summary reads like a description of the video, not the transcript.
    """
    replacements = [
        # Possessives first (order matters)
        (r"\bmy\b", "the speaker's"),
        (r"\bour\b", "their"),
        (r"\byour\b", "the viewer's"),

        # Subject pronouns
        (r"\bI am\b", "The speaker is"),
        (r"\bI'm\b", "The speaker is"),
        (r"\bI've\b", "The speaker has"),
        (r"\bI'll\b", "The speaker will"),
        (r"\bI'd\b", "The speaker would"),
        (r"\bI\b", "The speaker"),
        (r"\bWe are\b", "The speaker is"),
        (r"\bWe're\b", "The speaker is"),
        (r"\bWe've\b", "The speaker has"),
        (r"\bWe'll\b", "The speaker will"),
        (r"\bWe\b", "The speaker"),
        (r"\bwe are\b", "the speaker is"),
        (r"\bwe're\b", "the speaker is"),
        (r"\bwe've\b", "the speaker has"),
        (r"\bwe'll\b", "the speaker will"),
        (r"\bwe\b", "the speaker"),

        # Object pronouns
        (r"\bme\b", "the speaker"),
        (r"\bus\b", "them"),

        # Second person
        (r"\bYou are\b", "Viewers are"),
        (r"\bYou're\b", "Viewers are"),
        (r"\bYou've\b", "Viewers have"),
        (r"\bYou'll\b", "Viewers will"),
        (r"\bYou\b", "Viewers"),
        (r"\byou are\b", "viewers are"),
        (r"\byou're\b", "viewers are"),
        (r"\byou've\b", "viewers have"),
        (r"\byou'll\b", "viewers will"),
        (r"\byou\b", "viewers"),
    ]

    for pattern, replacement in replacements:
        text = re.sub(pattern, replacement, text)

    # Fix wrongly capitalized "The speaker" / "The video" in mid-sentence positions
    # (when they appear after a lowercase word or comma, they should be lowercase)
    text = re.sub(r'(?<=[a-z,]) The speaker\b', ' the speaker', text)
    text = re.sub(r'(?<=[a-z,]) Viewers\b', ' viewers', text)

    return text


def split_sentences(text: str) -> list:
    """Split transcript into clean sentence units."""
    text = re.sub(r"\s+", " ", text.strip())
    sentences = re.split(r"(?<=[.!?])\s+", text)
    result = []
    for s in sentences:
        s = s.strip()
        s = re.sub(r'^[,;:\s]+', '', s)  # strip leading garbage
        if not s:
            continue
        # skip fragments that are clearly mid-sentence (start lowercase after stripping)
        words = s.split()
        if len(words) < 4:  # too short to be meaningful
            continue
        if len(words) > 70:
            for i in range(0, len(words), 50):
                chunk = " ".join(words[i:i + 50])
                if chunk.strip():
                    result.append(chunk)
        else:
            result.append(s)
    # Remove fragments that start with lowercase (mid-sentence cuts)
    result = [s for s in result if s and (s[0].isupper() or s[0].isdigit())]
    return result


def normalize_words(text: str) -> list:
    words = re.findall(r"[a-zA-Z]+", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


def sentence_similarity(s1: set, s2: set) -> float:
    if not s1 or not s2:
        return 0.0
    inter = len(s1 & s2)
    if inter == 0:
        return 0.0
    return inter / (math.log(len(s1) + 1) + math.log(len(s2) + 1))


def textrank_scores(sentences: list) -> list:
    n = len(sentences)
    if n == 0:
        return []
    word_sets = [set(normalize_words(s)) for s in sentences]
    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j:
                sim[i][j] = sentence_similarity(word_sets[i], word_sets[j])
    for i in range(n):
        row_sum = sum(sim[i])
        if row_sum > 0:
            sim[i] = [v / row_sum for v in sim[i]]
    damping = 0.85
    scores = [1.0 / n] * n
    for _ in range(50):
        new_scores = [(1 - damping) / n] * n
        for j in range(n):
            for i in range(n):
                new_scores[j] += damping * scores[i] * sim[i][j]
        scores = new_scores
    # Slight boost for opening context
    for idx in range(n):
        if idx < n * 0.15:
            scores[idx] *= 1.25
    return scores


def polish_sentence(s: str) -> str:
    """Clean, convert to third person, and properly punctuate a sentence."""
    s = re.sub(r'^[,;:\s]+', '', s)
    if not s:
        return ""
    # Remove filler words
    s = strip_fillers(s)
    # Convert to third person
    s = to_third_person(s)
    # Collapse extra spaces
    s = re.sub(r"\s{2,}", " ", s).strip()
    # Remove leading conjunctions that look odd at sentence start
    s = re.sub(r"^(And|But|So|Also|Then|Now|Well|Because)\s+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s{2,}", " ", s).strip()
    if not s:
        return ""
    # Capitalize first letter
    s = s[0].upper() + s[1:]
    # Ensure ends with a full stop
    if s[-1] not in ".!?":
        s += "."
    return s


def is_meaningful(s: str) -> bool:
    """Filter out very short or near-empty sentences."""
    words = re.findall(r"[a-zA-Z]+", s)
    return len(words) >= 6


def generate_comprehensive_summary(segments, target_length: int = 900):
    """
    Generate a proper third-person summary of the video — reads like a
    description of the video's content, not the transcript itself.
    Output: clean paragraph with full stops, third-person perspective.
    """
    global LAST_SUMMARY_TIME
    elapsed = time.time() - LAST_SUMMARY_TIME
    if elapsed < SUMMARY_MIN_INTERVAL:
        time.sleep(SUMMARY_MIN_INTERVAL - elapsed)
    LAST_SUMMARY_TIME = time.time()

    if not segments:
        return "No transcript available to summarize."

    full_text = " ".join(seg.get("text", "") for seg in segments).strip()
    if not full_text:
        return "No transcript text was found."

    # Clean filler words before splitting
    cleaned_text = strip_fillers(full_text)
    sentences = split_sentences(cleaned_text)
    sentences = [s for s in sentences if is_meaningful(s)]

    if not sentences:
        return "The video does not contain enough spoken content to summarize."

    if len(sentences) <= 6:
        return " ".join(polish_sentence(s) for s in sentences)

    # Score with TextRank
    scores = textrank_scores(sentences)

    # Pick sentence count — always aim for 6-7 line paragraph
    n = len(sentences)
    if n <= 10:
        top_n = min(n, 4)
    elif n <= 30:
        top_n = 5
    elif n <= 70:
        top_n = 6
    else:
        top_n = 7

    ranked = sorted(range(n), key=lambda i: scores[i], reverse=True)
    selected = sorted(ranked[:top_n])  # restore chronological order

    # Polish and deduplicate (relaxed threshold so 6-7 sentences make it through)
    seen_words = set()
    final_sentences = []
    for idx in selected:
        polished = polish_sentence(sentences[idx])
        if not polished:
            continue
        words = set(normalize_words(polished))
        overlap = len(words & seen_words) / max(len(words), 1)
        if overlap < 0.70:  # only skip very close duplicates
            final_sentences.append(polished)
            seen_words |= words

    if not final_sentences:
        return "Unable to generate a summary for this video."

    # Join into a clean paragraph
    summary = " ".join(final_sentences)
    return summary


def summarize_segments(segments, max_sentences: int = 5):
    """Lightweight fallback summarizer."""
    if not segments:
        return "No transcript available to summarize."
    full_text = " ".join(seg.get("text", "") for seg in segments).strip()
    if not full_text:
        return "No transcript text was found."
    sentences = [s for s in split_sentences(full_text) if is_meaningful(s)]
    if len(sentences) <= max_sentences:
        return " ".join(polish_sentence(s) for s in sentences)
    scores = textrank_scores(sentences)
    ranked = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)
    selected = sorted(ranked[:max_sentences])
    return " ".join(polish_sentence(sentences[i]) for i in selected)
