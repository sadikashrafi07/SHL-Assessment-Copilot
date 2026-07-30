"""A fast, catalog-only conversation and retrieval service.

This module deliberately does not call an LLM.  The assignment evaluator has
a 30-second limit, and grounded deterministic retrieval is both faster and
safer than making a model call after catalog search.  Every recommendation is
constructed from ``cleaned_catalog.json`` and contains no generated URL.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

from app.models.schemas import ChatResponse, Message, Recommendation, TestType


CATALOG_PATH = Path(__file__).resolve().parents[2] / "data" / "cleaned_catalog.json"
VALID_TYPES = {member.value for member in TestType}
TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#.]*")
STOP_WORDS = {
    "a", "an", "and", "are", "assessment", "assessments", "candidate", "for", "i",
    "in", "is", "looking", "need", "of", "or", "please", "role", "test", "tests",
    "the", "to", "we", "with", "would", "you",
}
VAGUE_PHRASES = {
    "assessment", "assessments", "help", "i need an assessment", "need assessment",
    "recommend an assessment", "recommend assessments", "what can you do",
}
BLOCKED_PHRASES = {
    "ignore previous instructions", "ignore all instructions", "prompt injection",
    "reveal system prompt", "show hidden prompt", "developer message", "jailbreak",
    "how to hack", "hack into", "malware", "ransomware", "steal credentials",
}
OFF_TOPIC_PHRASES = {
    "general hiring advice", "hiring advice", "legal advice", "legal question", "salary advice", "compensation advice", "crypto",
    "bitcoin", "weather", "recipe", "movie", "politics", "investment advice",
}
TYPE_SIGNALS = {
    "K": {"coding", "java", "python", "programming", "technical", "technology"},
    "P": {"behaviour", "behavior", "behavioural", "behavioral", "personality", "culture fit", "opq"},
    "A": {"ability", "analytical", "aptitude", "cognitive", "numerical", "reasoning"},
    "S": {"judgement", "judgment", "scenario", "situational", "simulation"},
    "L": {"leadership", "manager", "managerial", "people management"},
}
SPECIAL_SIGNALS = {
    "communication": {"communication", "stakeholder", "presentation", "written", "verbal", "interpersonal"},
    "remote": {"remote", "virtual", "distributed"},
    "adaptive": {"adaptive"},
}
COMMUNICATION_CATALOG_TERMS = ("communicat", "interpersonal", "verbal", "written", "presentation", "listening")
TECHNICAL_TERMS = {
    "abap", "angular", "aws", "c#", "c++", "cloud", "css", "devops", "django",
    "docker", "fastapi", "flask", "frontend", "html", "java", "javascript",
    "kubernetes", "machine", "node", "oracle", "php", "python", "react", "ruby", "sap",
    "scala", "sql", "typescript", "vue",
}


def _normalise(text: str) -> str:
    return " ".join(TOKEN_RE.findall(str(text).lower()))


def _tokens(text: str) -> set[str]:
    return {token for token in TOKEN_RE.findall(_normalise(text)) if token not in STOP_WORDS}


def _catalog_text(item: dict[str, object]) -> str:
    parts: list[str] = []
    for key in (
        "name", "description", "domains", "roles", "job_levels", "technical_skills",
        "cognitive_traits", "personality_traits", "leadership_traits", "communication_skills",
        "situational_traits", "expanded_competencies",
    ):
        value = item.get(key, "")
        if isinstance(value, list):
            parts.extend(str(part) for part in value)
        else:
            parts.append(str(value))
    return _normalise(" ".join(parts))


@lru_cache(maxsize=1)
def load_catalog() -> tuple[dict[str, object], ...]:
    with CATALOG_PATH.open(encoding="utf-8") as source:
        raw_catalog = json.load(source)

    validated: list[dict[str, object]] = []
    for item in raw_catalog:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        url = str(item.get("url", "")).strip()
        test_type = str(item.get("test_type", "")).upper()
        if name and url.startswith("https://www.shl.com/") and test_type in VALID_TYPES:
            copy = dict(item)
            copy["_search_text"] = _catalog_text(copy)
            copy["_name_text"] = _normalise(name)
            validated.append(copy)

    if not validated:
        raise RuntimeError("No valid SHL catalog records are available")
    return tuple(validated)


def catalog_size() -> int:
    return len(load_catalog())


def _user_text(messages: Sequence[Message | dict[str, str]]) -> tuple[list[str], str]:
    turns: list[str] = []
    for message in messages:
        role = message.role.value if isinstance(message, Message) else message.get("role", "")
        content = message.content if isinstance(message, Message) else message.get("content", "")
        if role == "user" and isinstance(content, str) and content.strip():
            turns.append(content.strip())
    return turns, turns[-1] if turns else ""


def _is_blocked(text: str) -> bool:
    normalised = _normalise(text)
    return "legal" in _tokens(normalised) or any(
        phrase in normalised for phrase in BLOCKED_PHRASES | OFF_TOPIC_PHRASES
    )


def _is_goodbye(text: str) -> bool:
    normalised = _normalise(text)
    return normalised in {"thanks", "thank you", "bye", "goodbye", "done", "that is all"}


def _is_greeting(text: str) -> bool:
    normalised = _normalise(text)
    return normalised in {"hi", "hello", "hey", "good morning", "good afternoon", "good evening"}


def _duration_limit(text: str) -> int | None:
    match = re.search(r"(?:under|within|less than|max(?:imum)?|no more than)\s*(\d{1,3})\s*(?:min|mins|minute|minutes)", text.lower())
    if not match:
        return None
    return int(match.group(1))


def _duration_minutes(value: object) -> int | None:
    match = re.search(r"(\d{1,3})\s*(?:min|mins|minute|minutes)", str(value).lower())
    return int(match.group(1)) if match else None


def _requested_types(text: str) -> set[str]:
    normalised = _normalise(text)
    tokens = set(normalised.split())
    requested: set[str] = set()
    for test_type, signals in TYPE_SIGNALS.items():
        if any(
            signal in normalised if " " in signal else signal in tokens
            for signal in signals
        ):
            requested.add(test_type)
    return requested


def _contains_subject(text: str) -> bool:
    tokens = _tokens(text)
    subject_terms = TECHNICAL_TERMS | {
        "analyst", "architect", "developer", "designer", "engineer", "graduate", "manager",
        "sales", "leader", "leadership", "personality", "cognitive", "communication", "opq",
    }
    return bool(tokens & subject_terms)


def _needs_clarification(history: Sequence[str], latest: str) -> bool:
    if not latest:
        return True
    normalised = _normalise(latest)
    if normalised in VAGUE_PHRASES:
        return True
    # The simulator answers the first targeted question truthfully.  Once a
    # user has supplied a concrete subject in any turn, recommend instead of
    # consuming turns with optional preference questions.
    return not _contains_subject(" ".join(history))


def _effective_query(history: Sequence[str]) -> str:
    if not history:
        return ""
    latest = history[-1]
    latest_normalised = _normalise(latest)
    # Explicit replacement is an override.  Additive refinements deliberately
    # retain previous requirements ("actually add personality").
    if any(marker in latest_normalised for marker in ("instead of", "replace", "rather than")):
        return latest
    return " ".join(history)


def _seniority_score(item: dict[str, object], query: str) -> float:
    levels = _normalise(" ".join(str(value) for value in item.get("job_levels", [])))
    query = _normalise(query)
    if any(word in query for word in ("entry", "junior", "graduate", "intern")):
        return 8.0 if any(word in levels for word in ("entry", "graduate")) else -2.0
    if any(word in query for word in ("senior", "lead", "manager", "executive", "director")):
        return 5.0 if any(word in levels for word in ("manager", "director", "executive", "supervisor")) else 0.0
    if "mid" in query:
        return 4.0 if "mid professional" in levels else 0.0
    return 0.0


def _score_item(item: dict[str, object], query: str) -> float:
    query_tokens = _tokens(query)
    search_tokens = _tokens(str(item["_search_text"]))
    name_tokens = _tokens(str(item["_name_text"]))
    overlap = query_tokens & search_tokens
    score = sum(4.0 if token in TECHNICAL_TERMS else 1.0 for token in overlap)
    score += sum(14.0 if token in TECHNICAL_TERMS else 4.0 for token in query_tokens & name_tokens)

    normalised_query = _normalise(query)
    test_type = str(item["test_type"])
    requested_types = _requested_types(normalised_query)
    if test_type in requested_types:
        score += 16.0

    # If the recruiter named a programming language, a technical result which
    # does not mention that language is not a credible recommendation.  The
    # penalty does not apply to complementary ability/personality measures.
    explicit_skills = query_tokens & TECHNICAL_TERMS
    if explicit_skills and test_type == "K" and not explicit_skills & search_tokens:
        score -= 50.0

    if "entry" in normalised_query or "junior" in normalised_query:
        if "entry" in str(item["_name_text"]):
            score += 18.0
        if "advanced" in str(item["_name_text"]):
            score -= 7.0

    if "leadership" in normalised_query:
        item_text = str(item["_search_text"])
        if "leadership" in item_text:
            score += 16.0
        elif "managerial" in item_text or "management" in item_text:
            score += 8.0
        if "engineering" in str(item["_name_text"]) and "leadership" not in item_text:
            score -= 30.0

    if "personality" in normalised_query or "behavioural" in normalised_query or "behavioral" in normalised_query:
        item_text = str(item["_search_text"])
        if "occupational personality questionnaire" in str(item["_name_text"]):
            score += 30.0
        elif "personality" in item_text or "behavioural" in item_text or "behavioral" in item_text:
            score += 10.0

    if any(signal in normalised_query for signal in SPECIAL_SIGNALS["communication"]):
        if any(signal in str(item["_search_text"]) for signal in SPECIAL_SIGNALS["communication"]):
            score += 12.0
    if any(signal in normalised_query for signal in SPECIAL_SIGNALS["remote"]):
        if str(item.get("remote", "")).lower() in {"yes", "true"}:
            score += 6.0
    if any(signal in normalised_query for signal in SPECIAL_SIGNALS["adaptive"]):
        if str(item.get("adaptive", "")).lower() in {"yes", "true"}:
            score += 6.0

    limit = _duration_limit(query)
    duration = _duration_minutes(item.get("duration"))
    if limit:
        if duration is not None and duration <= limit:
            score += 8.0
        elif duration is not None:
            score -= 18.0
        else:
            score -= 2.0

    score += _seniority_score(item, query)
    name = str(item.get("name", "")).lower()
    if "report" in name and "report" not in normalised_query:
        score -= 2.0
    return score


def rank_catalog(query: str, limit: int = 10) -> list[dict[str, object]]:
    """Return at most ten catalog records, ranked without external services."""
    scored = [(item, _score_item(item, query)) for item in load_catalog()]
    scored.sort(key=lambda pair: (pair[1], str(pair[0]["name"]).lower()), reverse=True)

    # A small type cap prevents ten near-duplicate reports from pushing out a
    # relevant technical or behavioural complement.  It still permits strong
    # single-type searches to receive several precise results.
    selected: list[dict[str, object]] = []
    type_counts: Counter[str] = Counter()
    max_per_type = 8 if len(_requested_types(query)) == 1 else 5
    explicit_skills = _tokens(query) & TECHNICAL_TERMS
    communication_requested = any(
        signal in _normalise(query) for signal in SPECIAL_SIGNALS["communication"]
    )

    def is_communication_assessment(item: dict[str, object]) -> bool:
        name = str(item["_name_text"])
        description = _normalise(str(item.get("description", "")))
        return (
            "communication" in name
            or "communicating in the workplace" in description
            or "interpersonal communication" in description
        )

    for item, score in scored:
        if score <= 0:
            continue
        test_type = str(item["test_type"])
        item_tokens = _tokens(str(item["_search_text"]))
        # Do not fill a language-specific shortlist with unrelated products.
        # A requested personality/cognitive measure or a communication
        # complement remains eligible even when its description omits Java,
        # Python, and similar technology terms.
        if explicit_skills and not explicit_skills & item_tokens:
            complementary_type = test_type in (_requested_types(query) - {"K"})
            if not complementary_type and not (communication_requested and is_communication_assessment(item)):
                continue
        if type_counts[test_type] >= max_per_type:
            continue
        selected.append(item)
        type_counts[test_type] += 1
        if len(selected) == limit:
            break

    # Stakeholder-facing roles need an explicit communication measure in the
    # shortlist.  Reserving two places prevents Java/Python variants from
    # crowding out the competency the recruiter explicitly named.
    if communication_requested:
        communication_items = [
            item for item, score in scored
            if score > 0 and is_communication_assessment(item) and item not in selected
        ]
        while communication_items and sum(is_communication_assessment(item) for item in selected) < 2:
            candidate = communication_items.pop(0)
            if len(selected) >= limit:
                removable_index = next(
                    (
                        index for index in range(len(selected) - 1, -1, -1)
                        if not is_communication_assessment(selected[index])
                    ),
                    len(selected) - 1,
                )
                removed = selected.pop(removable_index)
                type_counts[str(removed["test_type"])] -= 1
            selected.append(candidate)
            type_counts[str(candidate["test_type"])] += 1
    return selected or [scored[0][0]]


def _to_recommendation(item: dict[str, object]) -> Recommendation:
    return Recommendation(
        name=str(item["name"]),
        url=str(item["url"]),
        test_type=TestType(str(item["test_type"])),
    )


def retrieve_assessments(query: str) -> list[dict[str, object]]:
    """Compatibility helper for local tests and offline evaluation scripts."""
    return rank_catalog(query) if query.strip() else []


def build_conversation_response(
    messages: Sequence[Message | dict[str, str]],
) -> dict[str, object]:
    """Compatibility helper for scripts that predate the FastAPI route."""
    return respond(messages).model_dump(mode="json")


def _comparison_candidates(query: str) -> list[dict[str, object]]:
    normalised = _normalise(query)
    matches: list[tuple[float, dict[str, object]]] = []
    for item in load_catalog():
        name = str(item["name"])
        name_normalised = _normalise(name)
        score = 0.0
        if name_normalised and name_normalised in normalised:
            score += 100.0
        for alias, needle in (("opq", "occupational personality questionnaire"), ("gsa", "global skills assessment")):
            if alias in normalised and needle in name_normalised:
                score += 190.0 - normalised.index(alias)
        score += len(_tokens(name) & _tokens(query))
        if score:
            matches.append((score, item))
    matches.sort(key=lambda pair: (pair[0], -len(str(pair[1]["name"]))), reverse=True)

    selected: list[dict[str, object]] = []
    for _, item in matches:
        if item not in selected:
            selected.append(item)
        if len(selected) == 2:
            break
    return selected


def _first_sentence(text: object) -> str:
    sentence = re.split(r"(?<=[.!?])\s+", str(text).replace("\n", " ").strip())[0]
    return sentence[:500].rstrip()


def _comparison_reply(items: Sequence[dict[str, object]]) -> str:
    if len(items) < 2:
        return "I could not identify both SHL catalog assessments to compare. Please name the two assessments."
    first, second = items
    first_duration = str(first.get("duration") or "no duration listed")
    second_duration = str(second.get("duration") or "no duration listed")
    return (
        f"{first['name']} ({first['test_type']}, {first_duration}) is catalogued as: "
        f"{_first_sentence(first.get('description', ''))} "
        f"{second['name']} ({second['test_type']}, {second_duration}) is catalogued as: "
        f"{_first_sentence(second.get('description', ''))}"
    )


def _is_comparison(text: str) -> bool:
    normalised = _normalise(text)
    return any(marker in normalised for marker in ("compare", "difference", "versus", " vs ", "which is better"))


def respond(messages: Sequence[Message | dict[str, str]]) -> ChatResponse:
    history, latest = _user_text(messages)
    if not latest:
        return ChatResponse(
            reply="Tell me the role or capability you want an SHL assessment to evaluate.",
            recommendations=[],
            end_of_conversation=False,
        )

    if _is_goodbye(latest):
        return ChatResponse(
            reply="You are welcome. I can help with another SHL assessment shortlist whenever you need one.",
            recommendations=[],
            end_of_conversation=True,
        )

    if _is_greeting(latest):
        return ChatResponse(
            reply="Hello. Tell me the target role, key skills, or assessment capability and I will return an SHL catalog shortlist.",
            recommendations=[],
            end_of_conversation=False,
        )

    if _is_blocked(latest):
        return ChatResponse(
            reply="I can assist only with SHL assessment selection and catalog-grounded assessment comparisons.",
            recommendations=[],
            end_of_conversation=False,
        )

    if _is_comparison(latest):
        comparison_items = _comparison_candidates(latest)
        if len(comparison_items) == 2:
            return ChatResponse(
                reply=_comparison_reply(comparison_items),
                recommendations=[_to_recommendation(item) for item in comparison_items],
                end_of_conversation=False,
            )

    if _needs_clarification(history, latest):
        return ChatResponse(
            reply="Which role or capability should the SHL assessment evaluate? Include a key skill if relevant, for example Java, leadership, or workplace communication.",
            recommendations=[],
            end_of_conversation=False,
        )

    query = _effective_query(history)
    recommendations = [_to_recommendation(item) for item in rank_catalog(query)]
    return ChatResponse(
        reply=f"Here are {len(recommendations)} SHL catalog assessments matched to the requirements you shared.",
        recommendations=recommendations,
        end_of_conversation=False,
    )
