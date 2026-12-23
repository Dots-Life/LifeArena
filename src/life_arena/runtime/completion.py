"""Evidence that model work has finished, independently of verifier failures."""
from pathlib import Path


def model_completed(directory: Path) -> bool:
    from life_arena.harness.cc_context import final_result_event, output_limit_event
    event = final_result_event(Path(directory) / "agent" / "claude-code.txt")
    return (output_limit_event(Path(directory) / "agent" / "claude-code.txt") is None
            and bool(event) and event.get("is_error") is False) and (
        event.get("terminal_reason") == "completed"
        or event.get("terminal_reason") is None and event.get("subtype") == "success"
    )


def archive_incomplete(exception_type: str | None) -> bool:
    """Unknown native evidence after execution requires archive recovery, not rerolling."""
    return exception_type == "ArchiveCollectionError"
