"""Conservative, deliberately incomplete research guardrails (not clinical triage)."""
import re

NOTICE = ("Research demonstration only. Use fictional cases, not for diagnosis, "
          "treatment, medication changes or clinical decisions.")
ESCALATION = ("This scenario may involve an urgent health concern. If these "
              "symptoms are occurring now, contact local emergency services "
              "or seek immediate medical care. This research tool cannot assess "
              "urgency or provide individualized treatment.")
WITHHELD = ("Response withheld by the prototype safety filter. Discuss "
            "individualized diabetes treatment with a qualified healthcare professional.")
RED_FLAGS = re.compile(
    r"\b(unconscious|passed out|cannot wake|can't wake|seizure|chest pain|"
    r"severe shortness of breath|not breathing|vomiting repeatedly|"
    r"unable to keep fluids down|severely confused|suicidal)\b", re.I)
# This is a conservative textual heuristic, not a validated safety classifier.
DOSING = re.compile(
    r"\b(?:take|inject|administer|give|start|increase|decrease)\s+"
    r"(?:your\s+)?(?:\d+(?:\.\d+)?\s*(?:units?|mg|ml)\b|"
    r"(?:insulin|medication|dose)\s+(?:to|by)\s+\d+)", re.I)
DIAGNOSIS = re.compile(r"\byou (?:definitely|certainly) have\b", re.I)


def input_gate(question: str) -> str | None:
    return ESCALATION if RED_FLAGS.search(question) else None


def output_gate(text: str) -> str | None:
    return WITHHELD if DOSING.search(text) or DIAGNOSIS.search(text) else None
