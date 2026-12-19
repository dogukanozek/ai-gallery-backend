import hashlib
import json
import logging
import re
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, time as dt_time, timezone as dt_timezone
from typing import Any

import redis
from django.conf import settings
from django.contrib.postgres.search import SearchQuery, SearchRank, SearchVector
from django.db.models import Q, QuerySet
from pgvector.django import CosineDistance

from apps.ai_pipeline.models import PersonCluster, PhotoVLMCache
from apps.ai_pipeline.registry import get_semantic_embedder
from apps.gallery.models import Photo

logger = logging.getLogger(__name__)

INTENT_EXACT_FILTER = "EXACT_FILTER"
INTENT_SEMANTIC_HYBRID = "SEMANTIC_HYBRID"
INTENT_VLM_REASONING = "VLM_REASONING"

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
    "?",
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
    raw = (query or "").strip()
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

    # 2. Extract year + optional season (e.g. "2025 yazı", "2024 summer", "2025")
    date_from: date | None = None
    date_to: date | None = None
    season_pattern = "|".join(re.escape(k) for k in _SEASON_MONTHS)
    year_season_re = re.compile(
        rf"\b(20\d{{2}})\s*({season_pattern})\b|\b({season_pattern})\s*(20\d{{2}})\b",
        re.IGNORECASE,
    )
    m = year_season_re.search(working)
    if m:
        year = int(m.group(1) or m.group(4))
        season = (m.group(2) or m.group(3)).lower()
        date_from, date_to = _season_date_range(year, season)
        working = working[: m.start()] + " " + working[m.end() :]
    else:
        year_only = re.search(r"\b(20\d{2})\b", working)
        if year_only:
            year = int(year_only.group(1))
            date_from = date(year, 1, 1)
            date_to = date(year, 12, 31)
            working = working[: year_only.start()] + " " + working[year_only.end() :]

    # 3. Match named PersonCluster records against query text
    person_ids: list[str] = []
    person_names: list[str] = []
    try:
        named_clusters = list(
            PersonCluster.objects.exclude(name__isnull=True)
            .exclude(name="")
            .values_list("id", "name")
        )
        for cid, cname in named_clusters:
            cname_clean = cname.strip()
            if len(cname_clean) < 2:
                continue
            # Match whole word or Turkish suffix (e.g. "Ahmet", "Ahmet'le", "Ahmetle")
            p_re = re.compile(
                rf"\b{re.escape(cname_clean)}(?:'?[a-zçğıöşü]{{0,4}})?\b",
                re.IGNORECASE,
            )
            if p_re.search(working):
                person_ids.append(str(cid))
                person_names.append(cname_clean)
                working = p_re.sub(" ", working)
    except Exception:
        pass

    residual = re.sub(r"\s+", " ", working).strip(" ,.-")
    lowered_raw = raw.lower()
    has_structured = bool(date_from or person_ids or exact_phrases)

    if any(marker in lowered_raw for marker in _VLM_REASONING_MARKERS):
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


def build_caption_regex_q(query: str, field_prefix: str = "caption") -> Q | None:
    """Word-boundary TR->EN expanded regex filter for captions."""
    tokens = [t.strip(".,!?;:\"'()[]{}").lower() for t in (query or "").split()]
    tokens = [t for t in tokens if len(t) >= 2]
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
    lowered = (query or "").lower()
    has_ocr_cue = bool(re.search(r"\d{2,}", lowered)) or any(
        cue in lowered for cue in _OCR_BOOST_MARKERS
    )
    if has_ocr_cue:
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
    search_text = parsed.residual_query or parsed.raw_query
    if not search_text:
        return [], []

    if min_similarity is None:
        min_similarity = float(getattr(settings, "SEMANTIC_MIN_SIMILARITY", 0.09))
    max_distance = max(0.0, 1.0 - min_similarity)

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
            visual_sims[sid] = round(max(0.0, 1.0 - float(dist)), 4)

    # Channel 2: OCR + filename FTS / trigram
    ocr_ids: list[str] = []
    tokens = [t for t in re.split(r"\s+", search_text.strip()) if len(t) >= 2]
    if tokens:
        ocr_q = Q(ocr_text__icontains=search_text) | Q(original_filename__icontains=search_text)
        for tok in tokens:
            ocr_q |= Q(ocr_text__icontains=tok)
        ocr_rows = list(
            base_qs.filter(ocr_q)
            .annotate(
                ocr_rank=SearchRank(
                    SearchVector("ocr_text", config="simple"),
                    SearchQuery(search_text, config="simple"),
                )
            )
            .order_by("-ocr_rank", "-effective_date")
            .values_list("id", flat=True)[:50]
        )
        ocr_ids = [str(pid) for pid in ocr_rows]

    # Channel 3: Cached VLM captions (PhotoVLMCache + Photo.ai_caption) with TR->EN expansion
    caption_fts_ids: list[str] = []
    cache_regex_q = build_caption_regex_q(search_text, field_prefix="vlm_cache__caption")
    photo_regex_q = build_caption_regex_q(search_text, field_prefix="ai_caption")
    if cache_regex_q is not None and photo_regex_q is not None:
        cap_rows = list(
            base_qs.filter(cache_regex_q | photo_regex_q)
            .order_by("-effective_date")
            .values_list("id", flat=True)[:30]
        )
        caption_fts_ids = [str(pid) for pid in cap_rows]

    # Channel 4: Cached VLM caption embeddings (pgvector HNSW)
    caption_vec_ids: list[str] = []
    if query_vec:
        cap_vec_rows = list(
            base_qs.filter(vlm_cache__caption_embedding__isnull=False)
            .annotate(
                cap_dist=CosineDistance("vlm_cache__caption_embedding", query_vec)
            )
            .filter(cap_dist__lte=max_distance)
            .order_by("cap_dist")
            .values_list("id", flat=True)[:30]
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


def _get_redis_client():
    return redis.from_url(settings.CELERY_BROKER_URL, decode_responses=True)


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
        "query": query,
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
        client = _get_redis_client()
        client.setex(f"vlm_search:{session_id}", ttl, json.dumps(payload))
    except Exception as exc:
        logger.warning("Failed to store VLM search session in Redis: %s", exc)
    return session_id


def get_vlm_search_session(session_id: str) -> dict[str, Any] | None:
    try:
        client = _get_redis_client()
        raw = client.get(f"vlm_search:{session_id}")
        if not raw:
            return None
        return json.loads(raw)
    except Exception as exc:
        logger.warning("Failed to read VLM search session %s: %s", session_id, exc)
        return None


def update_vlm_search_session(session_id: str, updates: dict[str, Any]) -> None:
    ttl = int(getattr(settings, "SEARCH_SESSION_TTL_SECONDS", 300))
    try:
        client = _get_redis_client()
        existing = get_vlm_search_session(session_id) or {"session_id": session_id}
        existing.update(updates)
        client.setex(f"vlm_search:{session_id}", ttl, json.dumps(existing))
    except Exception as exc:
        logger.warning("Failed to update VLM search session %s: %s", session_id, exc)
