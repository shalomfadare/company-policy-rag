from dataclasses import dataclass
import json
import os
import re
from typing import Any
from dotenv import load_dotenv
import httpx

load_dotenv()

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
REFUSAL_ANSWER = "The provided documents do not cover this."

SYSTEM_PROMPT = """You answer company policy questions using ONLY the provided policy chunks.
Rules:
1. Do not use outside knowledge, assumptions, or guesswork.
2. If the provided chunks do not answer the question, set "answered": false, "answer": "The provided documents do not cover this.", and "citations": [].
3. If answerable, set "answered": true, state exact figures/rules/conditions from the chunks, and list citations where each item has:
   - "doc_id": exact doc_id from a provided chunk
   - "section": exact section from that provided chunk
   - "quote": exact substring copied from that provided chunk's text
4. Respond ONLY with valid JSON:
{"answered": true, "answer": "...", "citations": [{"doc_id": "...", "section": "...", "quote": "..."}]}
"""

RETRY_SYSTEM_PROMPT = """You are correcting a policy answer whose citations failed verification.
Rules:
1. Use ONLY the provided policy chunks. Never invent quotes or alter text to force a match.
2. Every citation's "quote" must be an exact word-for-word substring of the matching chunk's "text" (matching the exact "doc_id" and "section").
3. If the provided chunks cannot support the answer with valid quotes, set "answered": false, "answer": "The provided documents do not cover this.", and "citations": [].
4. Respond ONLY with valid JSON:
{"answered": true, "answer": "...", "citations": [{"doc_id": "...", "section": "...", "quote": "..."}]}
"""

FALLBACK_REWRITE_PROMPT = """You must write an answer using ONLY the verified quotes provided below.
Rules:
1. Do not add facts, numbers, or claims not directly supported by the verified quotes.
2. If the verified quotes alone do not accurately answer the question, return {"answered": false, "answer": "The provided documents do not cover this.", "citations": []}.
3. Keep the answer concise and strictly faithful to those quotes.
4. Respond ONLY with valid JSON:
{"answered": true, "answer": "...", "citations": [{"doc_id": "...", "section": "...", "quote": "..."}]}
"""

@dataclass
class RejectedCitation:
    citation: dict[str, str]
    reason: str


@dataclass
class VerificationResult:
    verified: list[dict[str, str]]
    rejected: list[RejectedCitation]

    @property
    def all_valid(self) -> bool:
        return len(self.rejected) == 0

def _normalize_text(text: str, lowercase: bool = True) -> str:
    """Normalize markdown formatting, punctuation variants, and whitespace for quote matching."""
    cleaned = text
    # Strip markdown emphasis/code markers and leading heading/bullet syntax
    cleaned = re.sub(r"(\*\*|__|`|#+)", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*[-*+]\s+", "", cleaned)
    # Normalize curly quotes/apostrophes and dashes
    cleaned = (
        cleaned.replace("“", '"')
        .replace("”", '"')
        .replace("‘", "'")
        .replace("’", "'")
        .replace("—", "-")
        .replace("–", "-")
    )
    # Collapse all whitespace runs into a single space
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned.lower() if lowercase else cleaned

def _verify_single_citation(
    citation: dict[str, Any],
    chunk_lookup: dict[tuple[str, str], str],
    min_quote_len: int = 8,
) -> tuple[bool, str]:
    """Verify one citation against normalized chunk texts indexed by (doc_id, section)."""
    doc_id = str(citation.get("doc_id") or "").strip()
    section = str(citation.get("section") or "").strip()
    quote = str(citation.get("quote", "")).strip()
    if not doc_id or not section or not quote:
        return False, "Missing doc_id, section, or quote"

    key = (doc_id, section)
    if key not in chunk_lookup:
        return False, f"No provided chunk matches doc_id='{doc_id}' and section='{section}'."

    norm_quote = _normalize_text(quote)
    if len(norm_quote) < min_quote_len:
        return False, "Quote is too short to verify unambiguously"

    if norm_quote not in chunk_lookup[key]:
        return False, f"Quote is not found inside chunk ({doc_id}, section {section})."

    return True, "ok"

def verify_citations(citations: list[dict[str, Any]], chunks: list[Any]) -> VerificationResult:
    """Validate every citation against the retrieved chunks."""
    # Combine text if multiple chunks share the same (doc_id, section)
    grouped: dict[tuple[str, str], list[str]] = {}
    for c in chunks:
        key = (str(c.doc_id or "").strip(), str(c.section or "").strip())
        grouped.setdefault(key, []).append(_normalize_text(str(c.text)))

    chunk_lookup = {key: " ".join(parts) for key, parts in grouped.items()}

    verified: list[dict[str, str]] = []
    rejected: list[RejectedCitation] = []

    for item in citations or []:
        if not isinstance(item, dict):
            rejected.append(RejectedCitation(citation={}, reason="Citation entry is not an object."))
            continue
        ok, reason = _verify_single_citation(item, chunk_lookup)
        clean_cit = {
            "doc_id": str(item.get("doc_id") or "").strip(),
            "section": str(item.get("section") or "").strip(),
            "quote": str(item.get("quote") or "").strip(),
        }
        if ok:
            verified.append(clean_cit)
        else:
            rejected.append(RejectedCitation(citation=clean_cit, reason=reason))

    return VerificationResult(verified=verified, rejected=rejected)

def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON object from model output, stripping optional ```json fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(lines[1:-1] if lines and lines[-1].strip() == "```" else lines[1:]).strip()
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Model JSON root must be an object.")
    return parsed

def _call_openrouter_json(
    system_prompt: str,
    user_prompt: str,
    timeout_seconds: float = 25.0,
) -> dict[str, Any]:
    """Send a chat completion request to OpenRouter and parse the JSON response."""
    api_key = os.getenv("LLM_API_KEY")
    model = os.getenv("OPENROUTER_MODEL", "meta/muse-ember-1.1:free")
    if not api_key:
        raise RuntimeError("Missing LLM_API_KEY in environment.")

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0,
    }

    timeout = httpx.Timeout(timeout_seconds, connect=10.0)
    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(OPENROUTER_URL, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
    except httpx.TimeoutException as exc:
        raise RuntimeError("LLM request timed out.") from exc
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(f"OpenRouter HTTP {exc.response.status_code}: {exc.response.text}") from exc
    except httpx.RequestError as exc:
        raise RuntimeError(f"Network error calling OpenRouter: {exc}") from exc

    if "error" in data:
        raise RuntimeError(f"OpenRouter API error: {data['error']}")

    content = data["choices"][0]["message"]["content"]
    return _extract_json_object(content)

def _format_chunks(chunks: list[Any]) -> str:
    formatted: list[str] = []
    for c in chunks:
        section_val = str(c.section or "").strip()
        formatted.append(f"[doc_id={c.doc_id} | section={section_val}]\n{c.text}")
    return "\n\n".join(formatted)

def _refusal_payload() -> dict[str, Any]:
    return {"answered": False, "answer": REFUSAL_ANSWER, "citations": []}

def generate_answer(question: str, chunks: list[Any]) -> dict[str, Any]:
    """Generate a grounded answer with verified citations, retrying once and falling back cleanly."""
    if not chunks:
        return _refusal_payload()

    formatted_chunks = _format_chunks(chunks)
    initial_user_prompt = f"Policy Chunks:\n{formatted_chunks}\n\nQuestion: {question}"

    # Pass 1: Initial generation
    draft = _call_openrouter_json(SYSTEM_PROMPT, initial_user_prompt)
    answered = bool(draft.get("answered", False))
    answer_text = str(draft.get("answer", "")).strip()
    raw_citations = draft.get("citations") or []

    if not answered:
        return _refusal_payload()

    first_check = verify_citations(raw_citations, chunks)
    if first_check.all_valid and first_check.verified:
        return {
            "answered": True,
            "answer": answer_text,
            "citations": first_check.verified,
        }
    # Pass 2: Rerun once with explicit feedback on rejected citations
    failure_notes = "\n".join(
        f"- quote={r.citation.get('quote')!r} (doc_id={r.citation.get('doc_id')!r}, section={r.citation.get('section')!r}): {r.reason}"
        for r in first_check.rejected
    )
    retry_user_prompt = (
        f"Policy Chunks:\n{formatted_chunks}\n\n"
        f"Question: {question}\n\n"
        f"Previous Draft Answer: {answer_text}\n"
        f"Citations That Failed Verification:\n{failure_notes}\n\n"
        "Please return a corrected JSON response using ONLY exact quotes from the provided chunks."
    )
    retry_draft = _call_openrouter_json(RETRY_SYSTEM_PROMPT, retry_user_prompt)
    retry_answered = bool(retry_draft.get("answered", False))
    retry_answer_text = str(retry_draft.get("answer", "")).strip()
    retry_citations = retry_draft.get("citations") or []

    if not retry_answered:
        return _refusal_payload()

    second_check = verify_citations(retry_citations, chunks)
    if second_check.all_valid and second_check.verified:
        return {
            "answered": True,
            "answer": retry_answer_text,
            "citations": second_check.verified,
        }

    # Fallback: Keep only verified citations (preferring retry's verified list if non-empty, else pass 1's)
    surviving = second_check.verified if second_check.verified else first_check.verified
    if not surviving:
        return _refusal_payload()

    surviving_formatted = "\n".join(
        f"- [doc_id={c['doc_id']} | section={c['section']}] \"{c['quote']}\""
        for c in surviving
    )
    fallback_user_prompt = (
        f"Question: {question}\n\n"
        f"Verified Quotes Only:\n{surviving_formatted}\n\n"
        "Rewrite the answer using ONLY these verified quotes and return those exact citations."
    )
    fallback_draft = _call_openrouter_json(FALLBACK_REWRITE_PROMPT, fallback_user_prompt)
    fallback_answered = bool(fallback_draft.get("answered", False))
    rewritten_answer = str(fallback_draft.get("answer", "")).strip()

    # Never fall back to earlier unverified drafts (retry_answer_text or answer_text)
    if not fallback_answered or not rewritten_answer:
        return _refusal_payload()

    return {
        "answered": True,
        "answer": rewritten_answer,
        "citations": surviving,
    }