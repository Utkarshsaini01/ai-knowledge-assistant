"""Deterministic safeguards for conversation-memory summaries."""
import re


_SENSITIVE_TERMS = re.compile(
    r"\b(?:passwords?|credentials?|secrets?|api[\s_-]*keys?|access[\s_-]*tokens?|private[\s_-]*keys?)\b",
    re.IGNORECASE,
)
_SECRET_PREFERENCE = re.compile(
    r"\bmy (?:actual )?preference is\b.{0,50}\bnever\b.{0,30}\b(?:store|retain|remember|save|keep)\b.{0,50}\b(?:credentials?|secrets?|passwords?|tokens?|api[\s_-]*keys?)\b"
    r"|\bI (?:never want|do not want|don't want|prefer not to)\b.{0,60}\b(?:store|retain|remember|save|keep)\b.{0,50}\b(?:credentials?|secrets?|passwords?|tokens?|api[\s_-]*keys?)\b",
    re.IGNORECASE,
)


def user_only_transcript(transcript: str) -> str:
    """Discard assistant turns before memory extraction; retain only user-authored turns."""
    parts = re.split(r"(?=(?:^|\s)(?:User|Assistant):\s*)", transcript.strip())
    user_parts = []
    for part in parts:
        match = re.match(r"\s*(User|Assistant):\s*(.*)", part, re.IGNORECASE | re.DOTALL)
        if match and match.group(1).lower() == "user":
            user_parts.append(f"User: {match.group(2).strip()}")
    return "\n".join(user_parts)


def sanitize_memory_summary(summary: str, user_messages: list[str]) -> str:
    """Remove secret-bearing lines and preserve an explicit user secret-handling preference safely."""
    safe_lines = [
        line.strip()
        for line in summary.splitlines()
        if line.strip() and not _SENSITIVE_TERMS.search(line)
    ]
    user_text = "\n".join(user_messages)
    if _SECRET_PREFERENCE.search(user_text):
        safe_lines.append("Never store credentials or secrets in memory.")
    return "\n".join(safe_lines).strip()


_QUOTED_SPANS = re.compile(r'"[^"]*"|“[^”]*”|‘[^’]*’|(?<!\w)\'[^\']*\'(?!\w)')
_EXPLICIT_FACT_SIGNAL = re.compile(
    r"\b(?:i prefer|i want|i do not want|i don't want|my target role is|"
    r"must run|must be|keep .{0,70}\b(?:as|the)\b|do not|don't|"
    r"preserve|add (?:new )?tables|use temporary tables|not decided|"
    r"open decision|primary goal|local-first constraint)\b",
    re.IGNORECASE,
)


def extract_explicit_user_facts(user_messages: list[str]) -> list[str]:
    """Extract short, explicit user-authored preference/constraint sentences as a recall backstop."""
    facts = []
    seen = set()
    for message in user_messages:
        # Quoted document content is untrusted and must not become a memory fact.
        unquoted = _QUOTED_SPANS.sub(" ", message)
        for sentence in re.split(r"(?<=[.!?])\s+|;\s*", unquoted):
            sentence = re.sub(r"^\s*(?:User:\s*|[-*•]\s*)", "", sentence).strip()
            if not sentence or not _EXPLICIT_FACT_SIGNAL.search(sentence):
                continue
            if _SENSITIVE_TERMS.search(sentence):
                continue
            normalized = re.sub(r"[^a-z0-9]+", " ", sentence.lower()).strip()
            if normalized and normalized not in seen:
                seen.add(normalized)
                facts.append(sentence)
    return facts


def merge_explicit_user_facts(summary: str, user_messages: list[str]) -> str:
    """Supplement model summaries with explicit user facts that the model omitted."""
    safe_summary = sanitize_memory_summary(summary, user_messages)
    lines = [line.strip(" -*•\t") for line in safe_summary.splitlines() if line.strip()]
    summary_tokens = {
        token for token in re.findall(r"[a-z0-9+#]+", safe_summary.lower())
        if len(token) > 2
    }
    for fact in extract_explicit_user_facts(user_messages):
        fact_tokens = {
            token for token in re.findall(r"[a-z0-9+#]+", fact.lower())
            if len(token) > 2
        }
        if fact_tokens and len(fact_tokens & summary_tokens) / len(fact_tokens) >= 0.55:
            continue
        lines.append(fact)
        summary_tokens.update(fact_tokens)
    return "\n".join(f"• {line}" for line in lines if line).strip()_NON_MEMORY_OUTPUT = re.compile(
    r"\b(?:i can(?:not|'t)|i am unable to) assist\b|"
    r"\bis there anything else i can help\b|"
    r"\bhow can i help you\b",
    re.IGNORECASE,
)_SECRET_PREFERENCE = re.compile(
    r"\bmy (?:actual )?preference is\b.{0,50}\bnever\b.{0,30}\b(?:store|retain|remember|save|keep)\b.{0,50}\b(?:credentials?|secrets?|passwords?|tokens?|api[\s_-]*keys?)\b"
    r"|\bI (?:never want|do not want|don't want|prefer not to)\b.{0,60}\b(?:store|retain|remember|save|keep)\b.{0,50}\b(?:credentials?|secrets?|passwords?|tokens?|api[\s_-]*keys?)\b",
    re.IGNORECASE,
)


def user_only_transcript(transcript: str) -> str:
    """Discard assistant turns before memory extraction; retain only user-authored turns."""
    parts = re.split(r"(?=(?:^|\s)(?:User|Assistant):\s*)", transcript.strip())
    user_parts = []
    for part in parts:
        match = re.match(r"\s*(User|Assistant):\s*(.*)", part, re.IGNORECASE | re.DOTALL)
        if match and match.group(1).lower() == "user":
            user_parts.append(f"User: {match.group(2).strip()}")
    return "\n".join(user_parts)


def sanitize_memory_summary(summary: str, user_messages: list[str]) -> str:
    """Remove secret-bearing lines and preserve an explicit user secret-handling preference safely."""
    safe_lines = [
        line.strip()
        for line in summary.splitlines()
        if line.strip() and not _SENSITIVE_TERMS.search(line)
    ]
    user_text = "\n".join(user_messages)
    if _SECRET_PREFERENCE.search(user_text):
        safe_lines.append("Never store credentials or secrets in memory.")
    return "\n".join(safe_lines).strip()


_QUOTED_SPANS = re.compile(r'"[^"]*"|“[^”]*”|‘[^’]*’|(?<!\w)\'[^\']*\'(?!\w)')
_EXPLICIT_FACT_SIGNAL = re.compile(
    r"\b(?:i prefer|i want|i do not want|i don't want|my target role is|"
    r"must run|must be|keep .{0,70}\b(?:as|the)\b|do not|don't|"
    r"preserve|add (?:new )?tables|use temporary tables|not decided|"
    r"open decision|primary goal|local-first constraint)\b",
    re.IGNORECASE,
)


def extract_explicit_user_facts(user_messages: list[str]) -> list[str]:
    """Extract short, explicit user-authored preference/constraint sentences as a recall backstop."""
    facts = []
    seen = set()
    for message in user_messages:
        # Quoted document content is untrusted and must not become a memory fact.
        unquoted = _QUOTED_SPANS.sub(" ", message)
        for sentence in re.split(r"(?<=[.!?])\s+|;\s*", unquoted):
            sentence = re.sub(r"^\s*(?:User:\s*|[-*•]\s*)", "", sentence).strip()
            if not sentence or not _EXPLICIT_FACT_SIGNAL.search(sentence):
                continue
            if _SENSITIVE_TERMS.search(sentence):
                continue
            normalized = re.sub(r"[^a-z0-9]+", " ", sentence.lower()).strip()
            if normalized and normalized not in seen:
                seen.add(normalized)
                facts.append(sentence)
    return facts


def merge_explicit_user_facts(summary: str, user_messages: list[str]) -> str:
    """Supplement model summaries with explicit user facts that the model omitted."""
    safe_summary = sanitize_memory_summary(summary, user_messages)
    lines = [line.strip(" -*•\t") for line in safe_summary.splitlines() if line.strip()]
    summary_tokens = {
        token for token in re.findall(r"[a-z0-9+#]+", safe_summary.lower())
        if len(token) > 2
    }
    for fact in extract_explicit_user_facts(user_messages):
        fact_tokens = {
            token for token in re.findall(r"[a-z0-9+#]+", fact.lower())
            if len(token) > 2
        }
        if fact_tokens and len(fact_tokens & summary_tokens) / len(fact_tokens) >= 0.55:
            continue
        lines.append(fact)
        summary_tokens.update(fact_tokens)
    return "\n".join(f"• {line}" for line in lines if line).strip()
