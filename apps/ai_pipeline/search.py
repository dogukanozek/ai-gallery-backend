import hashlib
import json
import logging
import math
import re
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, time as dt_time, timezone as dt_timezone
from typing import Any

from django.conf import settings
from django.contrib.postgres.search import SearchQuery, SearchRank, SearchVector
from django.db.models import Q, QuerySet
from django.db.models.functions import Coalesce
from pgvector.django import CosineDistance

from apps.ai_pipeline.adapters.embedder_siglip2 import normalize_turkish_lower
from apps.ai_pipeline.models import PersonCluster, PhotoVLMCache
from apps.ai_pipeline.registry import get_semantic_embedder
from apps.gallery.models import Photo
from config.redis_client import get_redis_client

logger = logging.getLogger(__name__)

INTENT_EXACT_FILTER = "EXACT_FILTER"
INTENT_SEMANTIC_HYBRID = "SEMANTIC_HYBRID"
INTENT_VLM_REASONING = "VLM_REASONING"

MAX_QUERY_LENGTH = 256
MAX_QUERY_TOKENS = 16
_SESSION_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_TURKISH_PERSON_SUFFIXES = (
    "in", "ın", "un", "ün", "nin", "nın", "nun", "nün",
    "e", "a", "ye", "ya", "i", "ı", "u", "ü", "yi", "yı", "yu", "yü",
    "de", "da", "te", "ta", "den", "dan", "ten", "tan",
    "le", "la", "yle", "yla",
)

_SEASON_MONTHS = {
    "kış": (12, 2),
    "kis": (12, 2),
    "kışı": (12, 2),
    "kisi": (12, 2),
    "winter": (12, 2),
    "ilkbahar": (3, 5),
    "bahar": (3, 5),
    "spring": (3, 5),
    "yaz": (6, 8),
    "yazı": (6, 8),
    "yazi": (6, 8),
    "summer": (6, 8),
    "sonbahar": (9, 11),
    "güz": (9, 11),
    "autumn": (9, 11),
    "fall": (9, 11),
}

_VLM_REASONING_MARKERS = (
    "neydi",
    "hangisi",
    "hangisinde",
    "kaç tane",
    "kac tane",
    "nerede",
    "yanındaki",
    "yanindaki",
    "üstündeki",
    "ustundeki",
    "tutarı",
    "tutari",
    "okunuyor",
    "var mı",
    "var mi",
    "how many",
    "which",
    "what is",
    "what was",
    "where is",
    "next to",
    "wearing",
    "holding",
)
_VLM_MARKER_RE = re.compile(
    r"\?|\b(?:" + "|".join(re.escape(m) for m in _VLM_REASONING_MARKERS) + r")\b",
    re.IGNORECASE,
)

_OCR_BOOST_MARKERS = (
    "fatura",
    "fiş",
    "fis",
    "plaka",
    "makbuz",
    "belge",
    "kod",
    "tutar",
    "iban",
    "tc",
    "receipt",
    "invoice",
    "plate",
    "document",
    "ticket",
)
_OCR_MARKER_RE = re.compile(
    r"\d{2,}|\b(?:" + "|".join(re.escape(m) for m in _OCR_BOOST_MARKERS) + r")\b",
    re.IGNORECASE,
)

CAPTION_TR_EN_MAP = {
    "kız": ["girl", "woman", "female"],
    "kiz": ["girl", "woman", "female"],
    "kadın": ["woman", "girl", "female", "lady"],
    "kadin": ["woman", "girl", "female", "lady"],
    "erkek": ["man", "boy", "male"],
    "adam": ["man", "male"],
    "insan": ["person", "people", "man", "woman", "girl", "boy"],
    "kişi": ["person", "people"],
    "çocuk": ["child", "kid", "boy", "girl"],
    "cocuk": ["child", "kid", "boy", "girl"],
    "bebek": ["baby", "infant"],
    "kedi": ["cat", "kitten"],
    "köpek": ["dog", "puppy"],
    "kopek": ["dog", "puppy"],
    "araba": ["car", "vehicle", "sedan", "suv"],
    "ağaç": ["tree", "trees", "forest"],
    "agac": ["tree", "trees", "forest"],
    "doğa": ["nature", "landscape", "forest", "tree", "mountain"],
    "doga": ["nature", "landscape", "forest", "tree", "mountain"],
    "manzara": ["landscape", "scenery", "view", "mountain", "nature"],
    "deniz": ["sea", "ocean", "beach", "water"],
    "sahil": ["beach", "coast", "shore"],
    "dağ": ["mountain", "hill"],
    "gökyüzü": ["sky", "clouds"],
    "yemek": ["food", "meal", "dish", "plate"],
    "kahve": ["coffee", "cup", "mug"],
    "kitap": ["book", "books"],
    "bilgisayar": ["computer", "laptop", "screen", "monitor"],
    "ekran": ["screen", "monitor", "display", "screenshot"],
    "telefon": ["phone", "smartphone"],
    "gece": ["night", "dark"],
    "sokak": ["street", "road"],
    "ev": ["house", "home", "building", "room"],
    "çiçek": ["flower", "flowers"],
    "cicek": ["flower", "flowers"],
    "kırmızı": ["red"],
    "kirmizi": ["red"],
    "mavi": ["blue"],
    "yeşil": ["green"],
    "yesil": ["green"],
    "siyah": ["black"],
    "beyaz": ["white"],
    "sarı": ["yellow"],
    "sari": ["yellow"],
}


@dataclass(frozen=True)
class ParsedQuery:
    raw_query: str
    residual_query: str
    intent: str
    date_from: date | None = None
    date_to: date | None = None
    person_ids: list[str] = field(default_factory=list)
    person_names: list[str] = field(default_factory=list)
    exact_phrases: list[str] = field(default_factory=list)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "intent": self.intent,
            "residual_query": self.residual_query,
            "date_from": self.date_from.isoformat() if self.date_from else None,
            "date_to": self.date_to.isoformat() if self.date_to else None,
            "person_names": self.person_names,
            "exact_phrases": self.exact_phrases,
        }


@dataclass(frozen=True)
class FusedCandidate:
    photo_id: str
    rrf_score: float
    visual_sim: float
    channels: list[str] = field(default_factory=list)


def _clamp_similarity(value: float | None, default: float = 0.09) -> float:
    if value is None:
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(parsed):
        return default
    return max(0.0, min(1.0, parsed))


def _ensure_effective_date(qs: QuerySet[Photo]) -> QuerySet[Photo]:
    if "effective_date" in qs.query.annotations:
        return qs
    return qs.annotate(effective_date=Coalesce("taken_at", "created_at"))


def _season_date_range(year: int, season: str) -> tuple[date, date]:
    start_month, end_month = _SEASON_MONTHS[season]
    if start_month <= end_month:
        start_d = date(year, start_month, 1)
        if end_month == 12:
            end_d = date(year, 12, 31)
        else:
            next_m = date(year, end_month + 1, 1)
            end_d = date.fromordinal(next_m.toordinal() - 1)
        return start_d, end_d
    # Winter spans Dec (year-1) to Feb (year)
    start_d = date(year - 1, 12, 1)
    next_m = date(year, 3, 1)
    end_d = date.fromordinal(next_m.toordinal() - 1)
    return start_d, end_d


def parse_query_and_intent(query: str) -> ParsedQuery:
    """
    Stage 1 (~1-5 ms rule-based): extract structured filters (quoted text, year/season,
    named people) and classify remaining query into EXACT_FILTER, SEMANTIC_HYBRID, or VLM_REASONING.
    """
    raw = (query or "").strip()[:MAX_QUERY_LENGTH]
    if not raw:
        return ParsedQuery(raw_query="", residual_query="", intent=INTENT_EXACT_FILTER)

    working = raw
    exact_phrases: list[str] = []

    # 1. Extract quoted exact phrases
    for match in re.findall(r'"([^"]+)"', working):
        cleaned = match.strip()
        if cleaned:
            exact_phrases.append(cleaned)
    working = re.sub(r'"[^"]+"', " ", working)

    # 2. Extract year + optional season (bounded to plausible photo years)
    current_year = date.today().year
    min_year, max_year = 1900, current_year + 1
    date_from: date | None = None
    date_to: date | None = None
    season_pattern = "|".join(re.escape(k) for k in _SEASON_MONTHS)
    year_season_re = re.compile(
        rf"\b((?:19|20)\d{{2}})\s*({season_pattern})\b|\b({season_pattern})\s*((?:19|20)\d{{2}})\b",
        re.IGNORECASE,
    )
    m = year_season_re.search(working)
    if m:
        year = int(m.group(1) or m.group(4))
        if min_year <= year <= max_year:
            season = normalize_turkish_lower(m.group(2) or m.group(3))
            if season in _SEASON_MONTHS:
                date_from, date_to = _season_date_range(year, season)
                working = working[: m.start()] + " " + working[m.end() :]
    else:
        for year_match in re.finditer(r"\b((?:19|20)\d{2})\b", working):
            year = int(year_match.group(1))
            if not (min_year <= year <= max_year):
                continue
            # Avoid turning amounts like "2015 TL" or "2015 usd" into year filters
            trailing = working[year_match.end() : year_match.end() + 8].strip().lower()
            if re.match(r"^(?:tl|try|usd|eur|gbp|\$|€|₺|px|mb|kb|kg|cm|mm)\b", trailing):
                continue
            date_from = date(year, 1, 1)
            date_to = date(year, 12, 31)
            working = working[: year_match.start()] + " " + working[year_match.end() :]
            break

    # 3. Match named PersonCluster records (longest name first, strict Turkish suffixes)
    person_ids: list[str] = []
    person_names: list[str] = []
    try:
        named_clusters = list(
            PersonCluster.objects.exclude(name__isnull=True)
            .exclude(name="")
            .values_list("id", "name")
        )
        # Deduplicate names and sort longest first so "Ali Can" matches before "Ali"
        named_clusters.sort(key=lambda pair: len((pair[1] or "").strip()), reverse=True)
        seen_names: set[str] = set()
        suffix_alt = "|".join(_TURKISH_PERSON_SUFFIXES)

        for cid, cname in named_clusters:
            cname_clean = (cname or "").strip()
            norm_name = normalize_turkish_lower(cname_clean)
            if len(cname_clean) < 2 or norm_name in seen_names:
                continue
            # For very short names (<=3 chars), require exact word or apostrophe suffix
            if len(cname_clean) <= 3:
                pattern = rf"(?<!\w){re.escape(cname_clean)}(?:'(?:{suffix_alt}))?(?!\w)"
            else:
                pattern = rf"(?<!\w){re.escape(cname_clean)}(?:'?(?:{suffix_alt}))?(?!\w)"
            p_re = re.compile(pattern, re.IGNORECASE)
            if p_re.search(working):
                seen_names.add(norm_name)
                person_ids.append(str(cid))
                person_names.append(cname_clean)
                working = p_re.sub(" ", working)
    except Exception as exc:
        logger.warning("Person name lookup failed during query parsing: %s", exc)

    residual = re.sub(r"\s+", " ", working).strip(" ,.-")
    has_structured = bool(date_from or person_ids or exact_phrases)

    if _VLM_MARKER_RE.search(raw):
        intent = INTENT_VLM_REASONING
    elif not residual and has_structured:
        intent = INTENT_EXACT_FILTER
    else:
        intent = INTENT_SEMANTIC_HYBRID

    return ParsedQuery(
        raw_query=raw,
        residual_query=residual,
        intent=intent,
        date_from=date_from,
        date_to=date_to,
        person_ids=person_ids,
        person_names=person_names,
        exact_phrases=exact_phrases,
    )


def apply_parsed_hard_filters(qs: QuerySet[Photo], parsed: ParsedQuery) -> QuerySet[Photo]:
    """Stage 2: apply extracted deterministic SQL WHERE filters before retrieval."""
    if parsed.date_from or parsed.date_to:
        qs = _ensure_effective_date(qs)
    if parsed.date_from:
        start_dt = datetime.combine(parsed.date_from, dt_time.min, tzinfo=dt_timezone.utc)
        qs = qs.filter(effective_date__gte=start_dt)
    if parsed.date_to:
        end_dt = datetime.combine(parsed.date_to, dt_time.max, tzinfo=dt_timezone.utc)
        qs = qs.filter(effective_date__lte=end_dt)
    for pid in parsed.person_ids:
        qs = qs.filter(faces__cluster_id=pid)
    if parsed.person_ids:
        qs = qs.distinct()
    for phrase in parsed.exact_phrases:
        qs = qs.filter(
            Q(ocr_text__icontains=phrase)
            | Q(original_filename__icontains=phrase)
            | Q(vlm_cache__caption__icontains=phrase)
            | Q(ai_caption__icontains=phrase)
        )
    return qs


def _expand_query_terms(query: str) -> list[str]:
    tokens = [
        normalize_turkish_lower(t.strip(".,!?;:\"'()[]{}"))
        for t in (query or "").split()
    ]
    tokens = [t for t in tokens if len(t) >= 2][:MAX_QUERY_TOKENS]
    terms: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        for t in [tok, *CAPTION_TR_EN_MAP.get(tok, [])]:
            if t not in seen:
                seen.add(t)
                terms.append(t)
    return terms


def build_caption_regex_q(query: str, field_prefix: str = "caption") -> Q | None:
    """Word-boundary TR->EN expanded regex filter for captions."""
    tokens = [
        normalize_turkish_lower(t.strip(".,!?;:\"'()[]{}"))
        for t in (query or "").split()
    ]
    tokens = [t for t in tokens if len(t) >= 2][:MAX_QUERY_TOKENS]
    if not tokens:
        return None
    combined = Q()
    for token in tokens:
        terms = [token]
        if token in CAPTION_TR_EN_MAP:
            terms.extend(CAPTION_TR_EN_MAP[token])
        token_q = Q()
        for term in terms:
            token_q |= Q(**{f"{field_prefix}__iregex": rf"\y{re.escape(term)}\y"})
        combined &= token_q
    return combined


def tune_weights(intent: str, query: str) -> dict[str, float]:
    """Adjust RRF channel weights based on query characteristics."""
    if _OCR_MARKER_RE.search(query or ""):
        return {
            "visual_vec": 1.0,
            "ocr_fts": 1.6,
            "caption_fts": 1.1,
            "caption_vec": 0.9,
        }
    if intent == INTENT_VLM_REASONING:
        return {
            "visual_vec": 1.3,
            "ocr_fts": 1.2,
            "caption_fts": 1.5,
            "caption_vec": 1.2,
        }
    return {
        "visual_vec": 1.4,
        "ocr_fts": 0.9,
        "caption_fts": 1.4,
        "caption_vec": 1.0,
    }


def fuse_rrf(
    rankings: dict[str, list[str]],
    weights: dict[str, float],
    k: int = 60,
) -> list[tuple[str, float, list[str]]]:
    """
    Stage 4: Reciprocal Rank Fusion across heterogeneous channels.
    RRF(d) = sum_{r in R} w_r / (k + rank_r(d))
    """
    scores: dict[str, float] = defaultdict(float)
    hits: dict[str, list[str]] = defaultdict(list)
    for channel, photo_ids in rankings.items():
        w = weights.get(channel, 1.0)
        seen: set[str] = set()
        rank = 0
        for pid in photo_ids:
            if pid in seen:
                continue
            seen.add(pid)
            rank += 1
            scores[pid] += w / (k + rank)
            hits[pid].append(channel)

    ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    return [(pid, score, hits[pid]) for pid, score in ordered]


def run_hybrid_retrieval(
    base_qs: QuerySet[Photo],
    parsed: ParsedQuery,
    *,
    min_similarity: float | None = None,
    top_k: int = 30,
) -> tuple[list[FusedCandidate], list[float]]:
    """
    Stage 3 + 4: run 4 independent retrieval channels on the pre-filtered pool
    and merge via Reciprocal Rank Fusion (RRF).
    """
    search_text = (parsed.residual_query or parsed.raw_query)[:MAX_QUERY_LENGTH]
    if not search_text:
        return [], []

    base_qs = _ensure_effective_date(base_qs)
    default_min_sim = float(getattr(settings, "SEMANTIC_MIN_SIMILARITY", 0.09))
    min_sim = _clamp_similarity(min_similarity, default=default_min_sim)
    max_distance = max(0.0, 1.0 - min_sim)

    query_vec: list[float] = []
    if getattr(settings, "AI_ENABLE_SEMANTIC", True):
        embed_result = get_semantic_embedder().embed_text(search_text)
        query_vec = embed_result.vector

    # Channel 1: Visual-Text vector (pgvector HNSW)
    visual_ids: list[str] = []
    visual_sims: dict[str, float] = {}
    if query_vec:
        vis_rows = list(
            base_qs.filter(semantic_embedding__isnull=False)
            .annotate(distance=CosineDistance("semantic_embedding", query_vec))
            .filter(distance__lte=max_distance)
            .order_by("distance")
            .values_list("id", "distance")[:50]
        )
        for pid, dist in vis_rows:
            sid = str(pid)
            visual_ids.append(sid)
            visual_sims[sid] = round(min(1.0, max(0.0, 1.0 - float(dist))), 4)

    # Channel 2: OCR + filename FTS / trigram (capped tokens)
    ocr_ids: list[str] = []
    tokens = [t for t in re.split(r"\s+", search_text.strip()) if len(t) >= 2][:MAX_QUERY_TOKENS]
    if tokens:
        ocr_q = Q(ocr_text__icontains=search_text) | Q(original_filename__icontains=search_text)
        for tok in tokens:
            ocr_q |= Q(ocr_text__icontains=tok)
        ocr_rows = list(
            base_qs.filter(ocr_q)
            .annotate(
                ocr_rank=SearchRank(
                    SearchVector("ocr_text", config="simple"),
                    SearchQuery(search_text, config="simple", search_type="plain"),
                )
            )
            .order_by("-ocr_rank", "-effective_date")
            .values_list("id", flat=True)[:50]
        )
        ocr_ids = [str(pid) for pid in ocr_rows]

    # Channel 3: Cached VLM captions using GIN SearchVector index with OR-expanded TR->EN terms
    caption_fts_ids: list[str] = []
    expanded_terms = _expand_query_terms(search_text)
    if expanded_terms:
        allowed_ids = base_qs.values_list("id", flat=True)
        or_tsquery = " | ".join(
            re.sub(r"[^0-9a-zçğıöşü]+", "", t) for t in expanded_terms
        )
        or_tsquery = " | ".join(p for p in (part.strip() for part in or_tsquery.split("|")) if p)
        if or_tsquery:
            sv = SearchVector("caption", config="simple")
            sq = SearchQuery(or_tsquery, config="simple", search_type="raw")
            cache_cap_ids = [
                str(pid)
                for pid in (
                    PhotoVLMCache.objects.filter(photo_id__in=allowed_ids)
                    .annotate(tsv=sv)
                    .filter(tsv=sq)
                    .annotate(rank=SearchRank(sv, sq))
                    .order_by("-rank")
                    .values_list("photo_id", flat=True)[:30]
                )
            ]
            caption_fts_ids.extend(cache_cap_ids)

        if len(caption_fts_ids) < 30:
            photo_regex_q = build_caption_regex_q(search_text, field_prefix="ai_caption")
            if photo_regex_q is not None:
                extra_rows = (
                    base_qs.filter(photo_regex_q)
                    .exclude(id__in=caption_fts_ids)
                    .order_by("-effective_date")
                    .values_list("id", flat=True)[: 30 - len(caption_fts_ids)]
                )
                caption_fts_ids.extend(str(pid) for pid in extra_rows)

    # Channel 4: Query PhotoVLMCache directly so vlm_cache_emb_hnsw_idx can be used
    caption_vec_ids: list[str] = []
    if query_vec:
        allowed_ids = base_qs.values_list("id", flat=True)
        cap_vec_rows = list(
            PhotoVLMCache.objects.filter(
                photo_id__in=allowed_ids,
                caption_embedding__isnull=False,
            )
            .annotate(cap_dist=CosineDistance("caption_embedding", query_vec))
            .filter(cap_dist__lte=max_distance)
            .order_by("cap_dist")
            .values_list("photo_id", flat=True)[:30]
        )
        caption_vec_ids = [str(pid) for pid in cap_vec_rows]

    weights = tune_weights(parsed.intent, search_text)
    rrf_k = int(getattr(settings, "RRF_K", 60))
    fused = fuse_rrf(
        {
            "visual_vec": visual_ids,
            "ocr_fts": ocr_ids,
            "caption_fts": caption_fts_ids,
            "caption_vec": caption_vec_ids,
        },
        weights=weights,
        k=rrf_k,
    )

    candidates = [
        FusedCandidate(
            photo_id=pid,
            rrf_score=round(score, 6),
            visual_sim=visual_sims.get(pid, 0.0),
            channels=channels,
        )
        for pid, score, channels in fused[:top_k]
    ]
    return candidates, query_vec


def query_cache_hash(query: str) -> str:
    return hashlib.sha256((query or "").strip().lower().encode("utf-8")).hexdigest()[:16]


def create_vlm_search_session(
    *,
    query: str,
    intent: str,
    candidate_ids: list[str],
    shortlist_ids: list[str],
    parsed_meta: dict[str, Any],
) -> str:
    """Persist initial RRF session in Redis so pagination & async VLM polling stay stable."""
    session_id = uuid.uuid4().hex
    ttl = int(getattr(settings, "SEARCH_SESSION_TTL_SECONDS", 300))
    payload = {
        "session_id": session_id,
        "status": "pending",
        "query": query[:MAX_QUERY_LENGTH],
        "intent": intent,
        "parsed": parsed_meta,
        "photo_ids": candidate_ids,
        "shortlist_ids": shortlist_ids,
        "summary_answer": None,
        "vlm_details": {},
        "vlm_used": False,
        "error": "",
    }
    try:
        client = get_redis_client(decode_responses=True)
        client.setex(f"vlm_search:{session_id}", ttl, json.dumps(payload))
    except Exception as exc:
        logger.warning("Failed to store VLM search session in Redis: %s", exc)
    return session_id


def get_vlm_search_session(session_id: str) -> dict[str, Any] | None:
    if not _SESSION_ID_RE.match(session_id or ""):
        return None
    try:
        client = get_redis_client(decode_responses=True)
        raw = client.get(f"vlm_search:{session_id}")
        if not raw:
            return None
        return json.loads(raw)
    except Exception as exc:
        logger.warning("Failed to read VLM search session %s: %s", session_id, exc)
        return None


def update_vlm_search_session(session_id: str, updates: dict[str, Any]) -> None:
    if not _SESSION_ID_RE.match(session_id or ""):
        return
    ttl = int(getattr(settings, "SEARCH_SESSION_TTL_SECONDS", 300))
    key = f"vlm_search:{session_id}"
    try:
        client = get_redis_client(decode_responses=True)
        raw = client.get(key)
        existing = json.loads(raw) if raw else {"session_id": session_id}
        existing.update(updates)
        client.setex(key, ttl, json.dumps(existing))
    except Exception as exc:
        logger.warning("Failed to update VLM search session %s: %s", session_id, exc)
