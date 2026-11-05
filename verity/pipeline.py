"""
verity/pipeline.py
~~~~~~~~~~~~~~~~~~
Placeholder orchestrator.  Stage implementations live in their own sub-packages.
This module will wire them together when each stage is ready; for now it
defines the public interface so callers can import without error.
"""
from __future__ import annotations

from verity.schemas import VerificationReport


async def run(query: str, llm_answer: str) -> VerificationReport:
    """
    Entry point for a full verification run.

    Parameters
    ----------
    query      : Original user question.
    llm_answer : Raw LLM-generated text to be fact-checked.

    Returns
    -------
    VerificationReport with per-claim verdicts and provenance.

    Notes
    -----
    Not yet implemented — stages will be plugged in incrementally.
    Raises NotImplementedError until the pipeline is wired.
    """
    raise NotImplementedError(
        "Pipeline stages are not yet implemented.  "
        "Build each stage in its sub-package and register it here."
    )
