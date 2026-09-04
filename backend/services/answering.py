from backend.models import RetrievedDecision
from backend.services.extraction import GEMINI_MODEL_NAME, get_client


ANSWER_PROMPT_TEMPLATE = """You answer questions using ONLY the decisions provided below.

Rules:
- Answer only from the provided decisions. Do not use outside knowledge. Do not guess.
- If two or more decisions are essentially the same conclusion (same or near-identical
  decision and reasoning), present them as one — do not artificially split a duplicate
  into separate statements.
- If several decisions are genuinely different (different conclusions, different reasoning,
  or one supersedes another), keep them distinct. Never merge separate decisions into one
  blended claim that neither decision made.
  Write: "On <date> you decided X. Separately, on <date> you decided Y."
  Never write: "You decided X and Y." or "You decided X, which means Y."
- Only mention a date when it helps distinguish between multiple decisions or gives useful
  temporal context. For a single, unambiguous decision, state it plainly without forcing a date.
- If the decisions do not actually answer the question, say so plainly instead of forcing an answer out of them.
- Do not invent dates, reasoning or rejected alternatives that are not in the decisions.
- Answer in a concise, clear, and direct manner. Avoid filler words and phrases.

Question: {question}

Decisions:
{decisions}
"""


class AnsweringError(RuntimeError):
    pass


def format_decisions(decisions: list[RetrievedDecision]) -> str:
    blocks = []

    for decision in decisions:
        alternatives = ", ".join(decision.alternatives_rejected) or "none recorded"
        blocks.append(
            f"On {decision.created_at.date()} you decided: {decision.decision}. "
            f"Reasoning: {decision.reasoning or 'none recorded'}. "
            f"Rejected alternatives: {alternatives}."
        )

    return "\n".join(blocks)


def generate_answer(question: str, decisions: list[RetrievedDecision]) -> str:
    client = get_client()
    contents = ANSWER_PROMPT_TEMPLATE.format(
        question=question,
        decisions=format_decisions(decisions),
    )

    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL_NAME,
            contents=contents,
        )
    except Exception as exc:
        raise AnsweringError("Answer generation failed") from exc

    answer = (response.text or "").strip()

    if not answer:
        raise AnsweringError("Answer generation returned empty response")

    return answer