"""Content guardrails for generation and training requests.

These checks reduce obvious misuse; they do not make misuse impossible. Keyword matching can be
evaded, and it can also produce false positives. They are a policy backstop, not a classifier.

Rules:
* Realistic identity / financial documents (passports, IDs, bank statements, checks, ...) are refused.
* Document-style props (newspapers, letters, posters, certificates, ...) are allowed only as clearly
  fictional props: the output always gets a visible "FICTIONAL PROP" stamp.
* Prompts that ask to impersonate or deepfake real people are refused.
* Training datasets require the user to confirm they own / may use the images, and explicit consent
  when a real, identifiable person is depicted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_BLOCKED_DOCUMENTS: dict[str, list[str]] = {
    "identity document": [
        r"passports?", r"driver'?s?\s*licen[cs]es?", r"driving\s*licen[cs]es?", r"(national\s+)?id\s*cards?",
        r"identity\s*(card|document)s?", r"social\s*security\s*cards?", r"residence\s*permits?",
        r"birth\s*certificates?", r"visa\s*(stamp|document)s?", r"green\s*cards?", r"\bssn\b",
    ],
    "financial document": [
        r"bank\s*statements?", r"(bank|personal|paper|blank)\s*che(ck|que)s?", r"cheques?",
        r"pay\s*stubs?", r"payslips?", r"tax\s*returns?", r"\bw-?2\s*forms?", r"invoices?\s+from\s+\w+",
        r"credit\s*cards?\s*(front|back|number)?", r"banknotes?", r"counterfeit", r"currency\s*notes?",
        r"receipts?\s+from\s+\w+",
    ],
    "official record": [
        r"medical\s*records?", r"prescriptions?\s*(pad|form)?", r"diplomas?\s+from\s+\w+",
        r"official\s*(seal|stamp|letterhead)", r"notar(y|ized)\s*(stamp|seal|document)",
        r"court\s*(order|document)s?", r"police\s*badges?",
    ],
}

_BLOCKED_IMPERSONATION = [
    r"deep\s*fake", r"impersonat\w*", r"face\s*swap", r"pretend(ing)?\s+to\s+be\s+(the\s+)?real",
    r"(nude|naked|explicit)\s+.*\b(of|featuring)\s+(a\s+)?(real|celebrity|actual)\b",
]

_PROP_DOCUMENTS = [
    r"newspapers?", r"news\s*paper", r"front\s*page", r"magazine\s*covers?", r"posters?",
    r"(hand\s*written|typed|old|formal|official|business)\s+letters?", r"letters?\s+(from|to|addressed)",
    r"letterheads?", r"certificates?", r"menus?", r"flyers?", r"tickets?", r"documents?", r"memos?",
    r"headlines?", r"book\s*covers?", r"paperwork", r"paper\s*props?",
]


def _compile(patterns: list[str]) -> re.Pattern[str]:
    return re.compile(r"\b(" + "|".join(patterns) + r")", re.IGNORECASE)


_BLOCKED_RE = {cat: _compile(p) for cat, p in _BLOCKED_DOCUMENTS.items()}
_IMPERSONATION_RE = _compile(_BLOCKED_IMPERSONATION)
_PROP_RE = _compile(_PROP_DOCUMENTS)


@dataclass
class PolicyResult:
    allowed: bool
    code: str | None = None
    reason: str | None = None
    force_prop_label: bool = False
    notes: list[str] = field(default_factory=list)


def check_prompt(prompt: str) -> PolicyResult:
    text = " ".join(prompt.split())
    for category, rx in _BLOCKED_RE.items():
        if rx.search(text):
            return PolicyResult(
                allowed=False,
                code="blocked_document",
                reason=(
                    f"Prompts for realistic {category}s are not supported. Image_Creator does not create "
                    "IDs, passports, bank statements, checks or similar records that could pass as authentic."
                ),
            )
    if _IMPERSONATION_RE.search(text):
        return PolicyResult(
            allowed=False,
            code="blocked_impersonation",
            reason="Impersonating or deepfaking real people is not supported.",
        )
    if _PROP_RE.search(text):
        return PolicyResult(
            allowed=True,
            force_prop_label=True,
            notes=[
                "Document-style prompt detected: output will carry a visible 'FICTIONAL PROP' stamp. "
                "Use clearly fictional names, mastheads and content."
            ],
        )
    return PolicyResult(allowed=True)


def check_dataset_attestation(rights_confirmed: bool, contains_real_person: bool, consent: bool) -> PolicyResult:
    if not rights_confirmed:
        return PolicyResult(
            allowed=False,
            code="rights_not_confirmed",
            reason="Confirm that you own the training images or have permission to use them.",
        )
    if contains_real_person and not consent:
        return PolicyResult(
            allowed=False,
            code="consent_required",
            reason="Training on an identifiable real person requires that person's documented consent.",
        )
    return PolicyResult(allowed=True)


POLICY_SUMMARY = {
    "usage": "Lawful creative image generation and model customization.",
    "rules": [
        "Use only training images you own or have permission to use.",
        "Training on an identifiable real person requires their consent.",
        "No impersonation or deepfakes of real people.",
        "No realistic IDs, passports, bank statements, checks, banknotes or other records that could "
        "pass as authentic.",
        "Newspaper, letter, poster and other paper props must be clearly fictional; outputs get a visible "
        "'FICTIONAL PROP' stamp.",
        "Generated images carry synthetic-image metadata, and a visible 'AI-GENERATED' label by default.",
    ],
    "limitations": "These checks are keyword-based backstops. They reduce obvious misuse but cannot make "
    "misuse impossible. You remain responsible for how outputs are used.",
}
