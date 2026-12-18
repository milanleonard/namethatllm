"""Fast, deterministic, leak-free stylometric features, stats prefix, and fold-safe class compression.

Exports:
    extract_stylo_df(texts) -> pd.DataFrame
    format_stats_prefix(text) -> str
    ClassCompressionExtractor
"""
from __future__ import annotations

import math
import re
import threading
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Sequence

import numpy as np
import pandas as pd
import zstandard as zstd
from scipy.special import softmax
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .config import NUM_CLASSES

# ---------------------------------------------------------------------------
# Precompiled regexes & static lexicons (100% domain-general, zero leakage)
# ---------------------------------------------------------------------------
_RE_WORD = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*")
_RE_ALPHA_WORD = re.compile(r"[A-Za-z]+")
_RE_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[A-Z\"“'‘(\[])|(?<=[.!?…])[\"”'’)\]]?\s+")
_RE_HYPHEN_WORD = re.compile(r"\b[A-Za-z]+-[A-Za-z]+(?:-[A-Za-z]+)*\b")
_RE_NUMBER_TOK = re.compile(r"\b\d+(?:[.,:/-]\d+)*%?\b")
_RE_EM_SPACED = re.compile(r"\s—\s")
_RE_EM_UNSPACED = re.compile(r"\S—\S")
_RE_OXFORD = re.compile(r",\s+(?:and|or)\b", re.IGNORECASE)
_RE_NOT_ONLY_BUT = re.compile(
    r"\b(?:not\s+only|not\s+just|isn['’]t\s+just|aren['’]t\s+just|more\s+than\s+just)\b",
    re.IGNORECASE,
)
_RE_NOT_X_BUT_Y = re.compile(
    r"\bnot\s+[a-z]+(?:\s+[a-z]+){0,3}[,;—-]\s*but\b",
    re.IGNORECASE,
)

# Contraction buckets (matching both straight ' and curly ’)
_RE_CONTR_NT = re.compile(r"\b[A-Za-z]+n['’]t\b", re.IGNORECASE)
_RE_CONTR_S = re.compile(r"\b(?:it|that|there|here|what|who|where|when|why|how|he|she|let)['’]s\b", re.IGNORECASE)
_RE_CONTR_RE_VE_LL = re.compile(r"\b[A-Za-z]+['’](?:re|ve|ll)\b", re.IGNORECASE)
_RE_CONTR_M_D = re.compile(r"\b[A-Za-z]+['’](?:m|d)\b", re.IGNORECASE)
_RE_CONTR_ANY = re.compile(r"\b[A-Za-z]+(?:n['’]t|['’](?:re|ve|ll|m|d))\b|\b(?:it|that|there|here|what|who|where|when|why|how|he|she|let)['’]s\b", re.IGNORECASE)

_PUNCT_SET = set(".,;:!?\"'()[]{}—–-…/")

_STOPWORDS = frozenset({
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i",
    "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
    "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
    "or", "an", "will", "my", "one", "all", "would", "there", "their", "what",
    "so", "up", "out", "if", "about", "who", "get", "which", "go", "me",
    "when", "make", "can", "like", "time", "no", "just", "him", "know", "take",
    "into", "year", "your", "some", "could", "them", "see", "other", "than", "then",
    "now", "only", "come", "its", "over", "also", "back", "after", "use", "two",
    "how", "our", "work", "first", "well", "way", "even", "new", "want", "because",
    "any", "these", "give", "most", "us", "is", "are", "was", "were", "been",
    "being", "has", "had", "does", "did", "doing", "am", "may", "might", "must",
    "shall", "should", "can", "could", "would", "will", "such", "very", "more",
    "through", "between", "under", "while", "where", "both", "each", "few",
    "own", "same", "too", "without", "within", "during", "before", "above", "below",
})

_PRON_1SG = frozenset({"i", "me", "my", "mine", "myself"})
_PRON_1PL = frozenset({"we", "us", "our", "ours", "ourselves"})
_PRON_2ND = frozenset({"you", "your", "yours", "yourself", "yourselves"})
_PRON_3RD = frozenset({"he", "him", "his", "himself", "she", "her", "hers", "herself", "they", "them", "their", "theirs", "themselves", "it", "its", "itself"})
_CONJ_START = frozenset({"and", "but", "yet", "or", "so", "however", "still", "nor", "for"})

_DISC_CONTRAST = frozenset({
    "however", "yet", "whereas", "while", "although", "though", "rather",
    "instead", "nevertheless", "nonetheless", "conversely", "still",
})
_DISC_ADDITIVE = frozenset({
    "moreover", "furthermore", "additionally", "indeed", "notably",
    "importantly", "specifically", "particularly", "especially", "crucially",
})
_DISC_SUMMARY = frozenset({
    "ultimately", "essentially", "fundamentally", "overall", "therefore",
    "thus", "hence", "consequently", "accordingly", "finally",
})
_DISC_HEDGE = frozenset({
    "perhaps", "likely", "often", "sometimes", "generally", "typically",
    "arguably", "seemingly", "tends", "tend", "might", "may", "appears", "suggests",
})
_DISC_CASUAL = frozenset({
    "actually", "basically", "simply", "frankly", "really", "just",
    "quite", "pretty", "honestly", "merely", "literally",
})
_DISC_AI_TELL = frozenset({
    "delve", "delves", "delving", "nuanced", "nuance", "tapestry", "crucial",
    "intricate", "multifaceted", "testament", "underscore", "underscores",
    "foster", "fosters", "fostering", "landscape", "paradigm", "realm",
    "pivotal", "interplay", "resonate", "resonates", "beacon", "symphony",
    "kaleidoscope", "embark", "vibrant", "profound", "quiet", "quietly",
    "hush", "hum", "echo", "echoes", "whisper", "whispers", "loom", "looms",
})

_INDIVIDUAL_MARKERS = (
    "however", "moreover", "furthermore", "notably", "essentially",
    "ultimately", "specifically", "importantly", "crucial", "indeed",
    "rather", "yet", "while", "whereas", "actually", "simply", "just",
    "often", "perhaps", "instead",
)

# Thread-local ZstdCompressor for thread-safe self-compression (ZSTD_CCtx is not thread-safe)
_TLS = threading.local()


def _get_zstd_l3() -> zstd.ZstdCompressor:
    comp = getattr(_TLS, "zstd_l3", None)
    if comp is None:
        comp = zstd.ZstdCompressor(level=3)
        _TLS.zstd_l3 = comp
    return comp


def _skew(arr: np.ndarray) -> float:
    n = len(arr)
    if n < 3:
        return 0.0
    m = float(arr.mean())
    s = float(arr.std())
    if s < 1e-9:
        return 0.0
    return float(np.mean(((arr - m) / s) ** 3))


def _shannon_entropy(counts: Counter) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts.values():
        p = c / total
        ent -= p * math.log2(p)
    return ent


def _split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _RE_SENT_SPLIT.split(text.strip()) if s.strip()]
    return parts if parts else [text.strip()]


def _extract_single(text: str) -> dict[str, float]:
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    n_chars = len(text)
    raw_bytes = text.encode("utf-8")
    n_bytes = max(len(raw_bytes), 1)
    c_div = max(n_chars, 1)

    words_raw = _RE_WORD.findall(text)
    n_words = len(words_raw)
    w_div = max(n_words, 1)
    per100w = 100.0 / w_div
    per100c = 100.0 / c_div

    words_lower = [w.lower() for w in words_raw]
    word_lens = np.array([len(w) for w in words_raw], dtype=np.float64) if n_words > 0 else np.zeros(1, dtype=np.float64)

    sents = _split_sentences(text)
    n_sents = len(sents)
    s_div = max(n_sents, 1)
    sent_word_lists = [_RE_WORD.findall(s) for s in sents]
    sent_lens = np.array([len(sw) for sw in sent_word_lists], dtype=np.float64)

    # ---- 1. Length & rhythm ----
    wps_mean = float(sent_lens.mean())
    wps_std = float(sent_lens.std())
    wps_min = float(sent_lens.min())
    wps_max = float(sent_lens.max())
    wps_skew = _skew(sent_lens)
    wps_cv = wps_std / max(wps_mean, 1e-6)

    wl_mean = float(word_lens.mean())
    wl_std = float(word_lens.std())
    wl_min = float(word_lens.min())
    wl_max = float(word_lens.max())
    wl_skew = _skew(word_lens)

    short_w = float((word_lens <= 3).mean())
    mid_w = float(((word_lens >= 4) & (word_lens <= 7)).mean())
    long_w = float((word_lens >= 8).mean())
    vlong_w = float((word_lens >= 12).mean())

    first_sent_w = float(sent_lens[0])
    last_sent_w = float(sent_lens[-1])
    first_last_ratio = first_sent_w / max(last_sent_w, 1.0)

    # ---- 2. Typography & punctuation ----
    cnt_em = text.count("—")
    cnt_en = text.count("–")
    cnt_dbl_hy = text.count("--")
    cnt_em_sp = len(_RE_EM_SPACED.findall(text))
    cnt_em_unsp = len(_RE_EM_UNSPACED.findall(text))
    em_spaced_ratio = cnt_em_sp / cnt_em if cnt_em > 0 else -1.0

    cnt_hy_word = len(_RE_HYPHEN_WORD.findall(text))
    cnt_cq_d = text.count("“") + text.count("”")
    cnt_cq_s = text.count("‘") + text.count("’")
    cnt_sq_d = text.count('"')
    cnt_sq_s = text.count("'")
    cnt_semi = text.count(";")
    cnt_colon = text.count(":")
    cnt_comma = text.count(",")
    cnt_period = text.count(".")
    cnt_paren = text.count("(") + text.count(")")
    cnt_bracket = text.count("[") + text.count("]")
    cnt_uni_ell = text.count("…")
    cnt_asc_ell = text.count("...")
    cnt_excl = text.count("!")
    cnt_quest = text.count("?")
    cnt_slash = text.count("/")

    cnt_digits = sum(1 for ch in text if ch.isdigit())
    cnt_num_tok = len(_RE_NUMBER_TOK.findall(text))
    cnt_upper = sum(1 for ch in text if ch.isupper())
    cnt_alpha = sum(1 for ch in text if ch.isalpha())
    cnt_non_ascii = sum(1 for ch in text if ord(ch) > 127)
    cnt_punct = sum(1 for ch in text if ch in _PUNCT_SET)
    unique_punct = len({ch for ch in text if ch in _PUNCT_SET})

    # Title-case & all-caps words
    alpha_words = _RE_ALPHA_WORD.findall(text)
    n_aw = max(len(alpha_words), 1)
    allcaps_ratio = sum(1 for w in alpha_words if len(w) >= 2 and w.isupper()) / n_aw
    titlecase_ratio = sum(1 for w in alpha_words if len(w) >= 2 and w[0].isupper() and w[1:].islower()) / n_aw
    # Mid-sentence title-case words (excluding first word of each sentence)
    nonstart_total = 0
    nonstart_title = 0
    for sw in sent_word_lists:
        for w in sw[1:]:
            nonstart_total += 1
            if len(w) >= 2 and w[0].isupper() and w[1:].islower():
                nonstart_title += 1
    titlecase_nonstart_ratio = nonstart_title / max(nonstart_total, 1)

    # Contractions
    cnt_contr_any = len(_RE_CONTR_ANY.findall(text))
    cnt_contr_nt = len(_RE_CONTR_NT.findall(text))
    cnt_contr_s = len(_RE_CONTR_S.findall(text))
    cnt_contr_rvl = len(_RE_CONTR_RE_VE_LL.findall(text))
    cnt_contr_md = len(_RE_CONTR_M_D.findall(text))

    # Oxford comma & syntactic tells
    cnt_oxford = len(_RE_OXFORD.findall(text))
    cnt_not_only = len(_RE_NOT_ONLY_BUT.findall(text))
    cnt_not_x_but = len(_RE_NOT_X_BUT_Y.findall(text))

    stripped = text.rstrip()
    ends_period = 1.0 if stripped.endswith(".") else 0.0
    ends_quest_excl = 1.0 if stripped.endswith(("?", "!")) else 0.0

    # ---- 3. Lexical, pronoun & discourse markers ----
    wc = Counter(words_lower)
    n_unique = len(wc)
    ttr = n_unique / w_div
    root_ttr = n_unique / math.sqrt(w_div)
    log_ttr = math.log(max(n_unique, 1)) / math.log(max(w_div, 2))
    hapax_ratio = sum(1 for c in wc.values() if c == 1) / w_div
    dis_ratio = sum(1 for c in wc.values() if c == 2) / w_div
    stop_ratio = sum(c for w, c in wc.items() if w in _STOPWORDS) / w_div

    pron_1sg = sum(c for w, c in wc.items() if w in _PRON_1SG) * per100w
    pron_1pl = sum(c for w, c in wc.items() if w in _PRON_1PL) * per100w
    pron_2nd = sum(c for w, c in wc.items() if w in _PRON_2ND) * per100w
    pron_3rd = sum(c for w, c in wc.items() if w in _PRON_3RD) * per100w

    disc_contrast = sum(c for w, c in wc.items() if w in _DISC_CONTRAST) * per100w
    disc_additive = sum(c for w, c in wc.items() if w in _DISC_ADDITIVE) * per100w
    disc_summary = sum(c for w, c in wc.items() if w in _DISC_SUMMARY) * per100w
    disc_hedge = sum(c for w, c in wc.items() if w in _DISC_HEDGE) * per100w
    disc_casual = sum(c for w, c in wc.items() if w in _DISC_CASUAL) * per100w
    disc_ai_tell = sum(c for w, c in wc.items() if w in _DISC_AI_TELL) * per100w

    adv_ly = sum(1 for w in words_lower if len(w) >= 5 and w.endswith("ly")) * per100w

    # Sentence-initial patterns
    st_the = 0
    st_pron = 0
    st_conj = 0
    st_adv_ly = 0
    all_prons = _PRON_1SG | _PRON_1PL | _PRON_2ND | _PRON_3RD
    for sw in sent_word_lists:
        if not sw:
            continue
        w0 = sw[0].lower()
        if w0 == "the":
            st_the += 1
        if w0 in all_prons:
            st_pron += 1
        if w0 in _CONJ_START:
            st_conj += 1
        if len(w0) >= 5 and w0.endswith("ly"):
            st_adv_ly += 1

    char_ent = _shannon_entropy(Counter(text))
    wl_ent = _shannon_entropy(Counter(int(x) for x in word_lens))

    # ---- 4. Self-compression ----
    z_zlib = len(zlib.compress(raw_bytes, level=6))
    z_zstd = len(_get_zstd_l3().compress(raw_bytes))
    zlib_ratio = z_zlib / n_bytes
    zlib_bpc = (8.0 * z_zlib) / c_div
    zstd_ratio = z_zstd / n_bytes
    zstd_bpc = (8.0 * z_zstd) / c_div

    row: dict[str, float] = {
        # Length & rhythm (22)
        "char_count": float(n_chars),
        "word_count": float(n_words),
        "sent_count": float(n_sents),
        "log_char_count": math.log1p(n_chars),
        "log_word_count": math.log1p(n_words),
        "words_per_sent_mean": wps_mean,
        "words_per_sent_std": wps_std,
        "words_per_sent_min": wps_min,
        "words_per_sent_max": wps_max,
        "words_per_sent_skew": wps_skew,
        "words_per_sent_cv": wps_cv,
        "word_len_mean": wl_mean,
        "word_len_std": wl_std,
        "word_len_min": wl_min,
        "word_len_max": wl_max,
        "word_len_skew": wl_skew,
        "short_word_ratio": short_w,
        "mid_word_ratio": mid_w,
        "long_word_ratio": long_w,
        "very_long_word_ratio": vlong_w,
        "commas_per_sent": cnt_comma / s_div,
        "first_sent_words": first_sent_w,
        "last_sent_words": last_sent_w,
        "first_to_last_sent_ratio": first_last_ratio,
        # Typography & punctuation rates + presence (48)
        "em_dash_per100w": cnt_em * per100w,
        "has_em_dash": float(cnt_em > 0),
        "em_dash_spaced_per100w": cnt_em_sp * per100w,
        "em_dash_unspaced_per100w": cnt_em_unsp * per100w,
        "em_dash_spaced_ratio": em_spaced_ratio,
        "en_dash_per100w": cnt_en * per100w,
        "has_en_dash": float(cnt_en > 0),
        "dbl_hyphen_per100w": cnt_dbl_hy * per100w,
        "has_dbl_hyphen": float(cnt_dbl_hy > 0),
        "hyphen_word_per100w": cnt_hy_word * per100w,
        "has_hyphen_word": float(cnt_hy_word > 0),
        "curly_dquote_per100w": cnt_cq_d * per100w,
        "has_curly_dquote": float(cnt_cq_d > 0),
        "curly_squote_per100w": cnt_cq_s * per100w,
        "has_curly_squote": float(cnt_cq_s > 0),
        "straight_dquote_per100w": cnt_sq_d * per100w,
        "has_straight_dquote": float(cnt_sq_d > 0),
        "straight_squote_per100w": cnt_sq_s * per100w,
        "has_straight_squote": float(cnt_sq_s > 0),
        "semicolon_per100w": cnt_semi * per100w,
        "has_semicolon": float(cnt_semi > 0),
        "colon_per100w": cnt_colon * per100w,
        "has_colon": float(cnt_colon > 0),
        "comma_per100w": cnt_comma * per100w,
        "period_per100w": cnt_period * per100w,
        "paren_per100w": cnt_paren * per100w,
        "has_paren": float(cnt_paren > 0),
        "bracket_per100w": cnt_bracket * per100w,
        "has_bracket": float(cnt_bracket > 0),
        "uni_ellipsis_per100w": cnt_uni_ell * per100w,
        "has_uni_ellipsis": float(cnt_uni_ell > 0),
        "ascii_ellipsis_per100w": cnt_asc_ell * per100w,
        "has_ascii_ellipsis": float(cnt_asc_ell > 0),
        "excl_per100w": cnt_excl * per100w,
        "has_excl": float(cnt_excl > 0),
        "quest_per100w": cnt_quest * per100w,
        "has_quest": float(cnt_quest > 0),
        "slash_per100w": cnt_slash * per100w,
        "has_slash": float(cnt_slash > 0),
        "digit_per100w": cnt_digits * per100w,
        "has_digit": float(cnt_digits > 0),
        "number_tok_per100w": cnt_num_tok * per100w,
        "upper_char_ratio": cnt_upper / max(cnt_alpha, 1),
        "allcaps_word_ratio": allcaps_ratio,
        "titlecase_word_ratio": titlecase_ratio,
        "titlecase_nonstart_ratio": titlecase_nonstart_ratio,
        "non_ascii_per100c": cnt_non_ascii * per100c,
        "has_non_ascii": float(cnt_non_ascii > 0),
        "punct_per100c": cnt_punct * per100c,
        "unique_punct_count": float(unique_punct),
        "contraction_per100w": cnt_contr_any * per100w,
        "has_contraction": float(cnt_contr_any > 0),
        "contr_nt_per100w": cnt_contr_nt * per100w,
        "contr_s_per100w": cnt_contr_s * per100w,
        "contr_re_ve_ll_per100w": cnt_contr_rvl * per100w,
        "contr_m_d_per100w": cnt_contr_md * per100w,
        "oxford_comma_per100w": cnt_oxford * per100w,
        "not_only_but_per100w": cnt_not_only * per100w,
        "not_x_but_y_per100w": cnt_not_x_but * per100w,
        "ends_period": ends_period,
        "ends_quest_excl": ends_quest_excl,
        # Lexical, pronoun & discourse (22 + 20 individual)
        "ttr": ttr,
        "root_ttr": root_ttr,
        "log_ttr": log_ttr,
        "hapax_ratio": hapax_ratio,
        "dis_legomena_ratio": dis_ratio,
        "stopword_ratio": stop_ratio,
        "pron_1sg_per100w": pron_1sg,
        "pron_1pl_per100w": pron_1pl,
        "pron_2nd_per100w": pron_2nd,
        "pron_3rd_per100w": pron_3rd,
        "disc_contrast_per100w": disc_contrast,
        "disc_additive_per100w": disc_additive,
        "disc_summary_per100w": disc_summary,
        "disc_hedge_per100w": disc_hedge,
        "disc_casual_per100w": disc_casual,
        "disc_ai_tell_per100w": disc_ai_tell,
        "adverb_ly_per100w": adv_ly,
        "sent_start_the_ratio": st_the / s_div,
        "sent_start_pron_ratio": st_pron / s_div,
        "sent_start_conj_ratio": st_conj / s_div,
        "sent_start_adv_ly_ratio": st_adv_ly / s_div,
        "char_entropy": char_ent,
        "word_len_entropy": wl_ent,
        # Self-compression (5)
        "zlib_ratio": zlib_ratio,
        "zlib_bpc": zlib_bpc,
        "zstd_ratio": zstd_ratio,
        "zstd_bpc": zstd_bpc,
        "zlib_zstd_diff": zlib_ratio - zstd_ratio,
    }

    for mk in _INDIVIDUAL_MARKERS:
        row[f"mk_{mk}_per100w"] = wc.get(mk, 0) * per100w

    return row


def extract_stylo_df(texts: Sequence[str], n_jobs: int = 1) -> pd.DataFrame:
    """Extract ~110 fast, deterministic stylometric & structural features with zero target leakage."""
    text_list = list(texts)
    if n_jobs > 1 and len(text_list) >= 2000:
        # Chunk work for ThreadPoolExecutor or just run fast in Python; regex/zlib release GIL partially
        with ThreadPoolExecutor(max_workers=n_jobs) as ex:
            rows = list(ex.map(_extract_single, text_list, chunksize=max(64, len(text_list) // (n_jobs * 4))))
    else:
        rows = [_extract_single(t) for t in text_list]
    df = pd.DataFrame(rows, dtype=np.float32)
    return df


def format_stats_prefix(text: str) -> str:
    """Compact, deterministic 1-line stylometric metadata prefix for LLM/encoder A/B tests."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    words = _RE_WORD.findall(text)
    w = len(words)
    sents = _split_sentences(text)
    s = max(len(sents), 1)
    wps = w / s
    em = text.count("—")
    en = text.count("–")
    cq = text.count("“") + text.count("”") + text.count("‘") + text.count("’")
    sq = text.count('"') + text.count("'")
    sc = text.count(";")
    co = text.count(":")
    hy = len(_RE_HYPHEN_WORD.findall(text))
    raw = text.encode("utf-8")
    zstd_r = len(_get_zstd_l3().compress(raw)) / max(len(raw), 1)
    return (
        f"[w={w} s={s} wps={wps:.1f} em={em} en={en} "
        f"cq={cq} sq={sq} sc={sc} co={co} hy={hy} zstd={zstd_r:.2f}]"
    )


# ---------------------------------------------------------------------------
# Strictly fold-safe class-conditional Zstandard compression extractor
# ---------------------------------------------------------------------------
class ClassCompressionExtractor:
    """Fold-safe class-conditional Zstandard dictionary compression feature extractor.

    Trains one Zstandard dictionary per class strictly on provided training texts
    (training fold + optional external pool texts) and computes class-conditional
    compression ratios, training-mean-centered relative scores, row-normalized
    softmax probabilities, and margin/entropy summary statistics.

    Use `fit_transform_oof(...)` on training data to avoid any in-fold dictionary
    memorization leakage, then `transform(val_texts)` on held-out validation data.
    """

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        dict_size: int = 65536,
        level: int = 9,
        softmax_temp: float = 0.75,
        n_jobs: int = 14,
        max_samples_per_class: int = 4000,
        seed: int = 42,
    ) -> None:
        self.num_classes = num_classes
        self.dict_size = dict_size
        self.level = level
        self.softmax_temp = softmax_temp
        self.n_jobs = n_jobs
        self.max_samples_per_class = max_samples_per_class
        self.seed = seed

        self.dicts_: list[zstd.ZstdCompressionDict] = []
        self.col_mean_: np.ndarray | None = None
        self.col_std_: np.ndarray | None = None

    @staticmethod
    def _build_dict_for_class(
        samples: list[bytes], dict_size: int
    ) -> zstd.ZstdCompressionDict:
        total_bytes = sum(len(s) for s in samples)
        # zstd.train_dictionary requires enough sample data; use adaptive size + raw fallback
        if len(samples) >= 16 and total_bytes >= 8192:
            eff_size = min(dict_size, max(8192, total_bytes // 4))
            try:
                return zstd.train_dictionary(eff_size, samples)
            except zstd.ZstdError:
                pass
        raw = b"\n".join(samples)[:dict_size]
        return zstd.ZstdCompressionDict(raw, dict_type=zstd.DICT_TYPE_RAWCONTENT)

    def _fit_dicts_only(self, texts: Sequence[str], labels: np.ndarray) -> list[zstd.ZstdCompressionDict]:
        y = np.asarray(labels, dtype=np.int64)
        rng = np.random.default_rng(self.seed)
        per_class_samples: list[list[bytes]] = []
        for c in range(self.num_classes):
            idx = np.flatnonzero(y == c)
            if len(idx) > self.max_samples_per_class:
                idx = rng.choice(idx, size=self.max_samples_per_class, replace=False)
            samples = [texts[i].encode("utf-8") for i in idx]
            per_class_samples.append(samples)

        def _train_one(c: int) -> zstd.ZstdCompressionDict:
            return self._build_dict_for_class(per_class_samples[c], self.dict_size)

        if self.n_jobs > 1:
            with ThreadPoolExecutor(max_workers=min(self.n_jobs, self.num_classes)) as ex:
                dicts = list(ex.map(_train_one, range(self.num_classes)))
        else:
            dicts = [_train_one(c) for c in range(self.num_classes)]
        return dicts

    def _raw_ratios(self, texts: Sequence[str], dicts: list[zstd.ZstdCompressionDict]) -> np.ndarray:
        text_bytes = [t.encode("utf-8") for t in texts]
        n = len(text_bytes)
        base_comp = zstd.ZstdCompressor(level=self.level)
        base_lens = np.array(
            [max(len(base_comp.compress(b)), 1) for b in text_bytes],
            dtype=np.float64,
        )

        def _score_class(c: int) -> np.ndarray:
            comp = zstd.ZstdCompressor(level=self.level, dict_data=dicts[c])
            return np.fromiter(
                (len(comp.compress(b)) for b in text_bytes),
                dtype=np.float64,
                count=n,
            )

        if self.n_jobs > 1:
            with ThreadPoolExecutor(max_workers=min(self.n_jobs, self.num_classes)) as ex:
                cols = list(ex.map(_score_class, range(self.num_classes)))
        else:
            cols = [_score_class(c) for c in range(self.num_classes)]

        c_lens = np.column_stack(cols)
        return c_lens / base_lens[:, None]

    def _ratios_to_df(self, ratios: np.ndarray) -> pd.DataFrame:
        assert self.col_mean_ is not None and self.col_std_ is not None
        # Class-bias centered ratios (lower = better compression match)
        centered = ratios - self.col_mean_[None, :]
        # Row-wise z-score of centered ratios (negated so higher = better class match)
        row_mean = centered.mean(axis=1, keepdims=True)
        row_std = np.maximum(centered.std(axis=1, keepdims=True), 1e-6)
        z_adv = -(centered - row_mean) / row_std

        probs = softmax(z_adv / self.softmax_temp, axis=1)
        probs_clip = np.clip(probs, 1e-12, 1.0)
        entropy = -(probs_clip * np.log(probs_clip)).sum(axis=1)

        part = np.partition(centered, 1, axis=1)
        best_cen = part[:, 0]
        second_cen = part[:, 1]
        margin_1_2 = second_cen - best_cen

        best_ratio = ratios.min(axis=1)
        ratio_std = ratios.std(axis=1)

        data: dict[str, np.ndarray] = {}
        for c in range(self.num_classes):
            data[f"zstd_ratio_c{c:02d}"] = ratios[:, c].astype(np.float32)
        for c in range(self.num_classes):
            data[f"zstd_zadv_c{c:02d}"] = z_adv[:, c].astype(np.float32)
        for c in range(self.num_classes):
            data[f"zstd_prob_c{c:02d}"] = probs[:, c].astype(np.float32)

        data["zstd_best_ratio"] = best_ratio.astype(np.float32)
        data["zstd_best_centered"] = best_cen.astype(np.float32)
        data["zstd_margin_1_2"] = margin_1_2.astype(np.float32)
        data["zstd_ratio_std"] = ratio_std.astype(np.float32)
        data["zstd_prob_entropy"] = entropy.astype(np.float32)

        return pd.DataFrame(data)

    def fit(self, texts: Sequence[str], labels: np.ndarray) -> "ClassCompressionExtractor":
        """Fit class dictionaries on (texts, labels) and estimate column means via self-scoring."""
        self.dicts_ = self._fit_dicts_only(texts, labels)
        # Estimate column mean on a capped random subsample if very large
        n = len(texts)
        if n > 4000:
            rng = np.random.default_rng(self.seed)
            idx = rng.choice(n, size=4000, replace=False)
            sub_texts = [texts[i] for i in idx]
        else:
            sub_texts = list(texts)
        ratios = self._raw_ratios(sub_texts, self.dicts_)
        self.col_mean_ = ratios.mean(axis=0)
        self.col_std_ = np.maximum(ratios.std(axis=0), 1e-6)
        return self

    def transform(self, texts: Sequence[str]) -> pd.DataFrame:
        assert self.dicts_, "ClassCompressionExtractor must be fit before transform()"
        ratios = self._raw_ratios(texts, self.dicts_)
        return self._ratios_to_df(ratios)

    def fit_transform_oof(
        self,
        texts: Sequence[str],
        labels: np.ndarray,
        groups: np.ndarray | None = None,
        n_splits: int = 5,
    ) -> pd.DataFrame:
        """Compute strictly leak-free internal-OOF compression features for training rows,
        then fit full dictionaries on all provided training rows for future `transform()` calls.
        """
        text_list = list(texts)
        y = np.asarray(labels, dtype=np.int64)
        n = len(text_list)
        oof_ratios = np.zeros((n, self.num_classes), dtype=np.float64)

        if groups is not None:
            cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
            splits = list(cv.split(np.zeros(n), y, groups=groups))
        else:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
            splits = list(cv.split(np.zeros(n), y))

        for tr_idx, va_idx in splits:
            tr_texts = [text_list[i] for i in tr_idx]
            va_texts = [text_list[i] for i in va_idx]
            fold_dicts = self._fit_dicts_only(tr_texts, y[tr_idx])
            oof_ratios[va_idx] = self._raw_ratios(va_texts, fold_dicts)

        # Fit column stats strictly on the leak-free internal-OOF ratios
        self.col_mean_ = oof_ratios.mean(axis=0)
        self.col_std_ = np.maximum(oof_ratios.std(axis=0), 1e-6)

        # Now fit full training-fold dictionaries for held-out validation / test transform()
        self.dicts_ = self._fit_dicts_only(text_list, y)
        return self._ratios_to_df(oof_ratios)
