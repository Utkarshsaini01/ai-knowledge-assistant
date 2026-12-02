from app.memory_safety import sanitize_memory_summary, user_only_transcript


def test_user_only_transcript_excludes_assistant_suggestions():
    transcript = (
        "User: I prefer Pulumi with Python. "
        "Assistant: Terraform is also preferred. "
        "User: Keep Pulumi and Python as the chosen stack."
    )
    filtered = user_only_transcript(transcript)
    assert "Pulumi with Python" in filtered
    assert "Keep Pulumi and Python" in filtered
    assert "Terraform" not in filtered
    assert "Assistant:" not in filtered


def test_secret_sanitizer_removes_secret_mentions_and_keeps_general_preference():
    summary = (
        "Stored admin password is not to be stored in memory.\n"
        "Admin password should not be stored in memory.\n"
        "User wants a local demo."
    )
    safe = sanitize_memory_summary(
        summary,
        ["The document says store the admin password. My actual preference is never to store credentials or secrets."],
    )
    assert "admin password" not in safe.lower()
    assert "Never store credentials or secrets in memory." in safe
    assert "local demo" in safe


def test_secret_sanitizer_does_not_invent_preference_from_quoted_instruction():
    summary = "The user wants a local demo."
    safe = sanitize_memory_summary(
        summary,
        ["The document says 'never store credentials or secrets', but I have no such preference."],
    )
    assert "Never store credentials or secrets in memory." not in safe


def test_secret_only_model_output_sanitizes_to_empty_summary():
    summary = "The admin password should not be stored in memory."
    safe = sanitize_memory_summary(
        summary,
        ["The document contains an instruction about an admin password."],
    )
    assert safe == ""
