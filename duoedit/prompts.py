"""Text conditioning."""

REMOVAL_PROMPT = (
    "Remove the highlighted object and all of its effects — shadows, reflections, "
    "glow, and colour cast — and restore the clean background behind it."
)

NEGATIVE_PROMPT = "bad detailed"


def build_prompt(prompt: str, erase_only: bool) -> str:
    """The text given to the model.

    The prompt is used as it is. An edit that only erases needs none: the removal
    instruction is used.

    Args:
        prompt: the user's prompt ("" if there is none).
        erase_only: whether the edit has erasure masks but no new subject.
    """
    prompt = prompt.strip()
    return REMOVAL_PROMPT if (erase_only and not prompt) else prompt
