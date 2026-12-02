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
