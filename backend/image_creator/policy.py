"""Content rules, loaded from the policy file (policy.json next to .env; see IMAGE_CREATOR_POLICY_FILE).

The program contains no rules of its own: with no policy file, or an empty one, nothing is blocked, stamped
or required. The file is re-read when it changes, so edits apply to the next request without a restart.

Prompt rules are keyword (regular expression) checks. They catch obvious requests but can be evaded by
rewording, and they can also produce false positives.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from .config import get_settings

log = logging.getLogger(__name__)


class PromptRule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    action: Literal["block", "stamp"]
    patterns: list[str] = Field(min_length=1)
    message: str = ""
    code: str = "blocked_prompt"  # error code returned for "block"
    stamp_text: str = ""  # text stamped on the image for "stamp"

    @field_validator("patterns")
    @classmethod
    def _valid_regex(cls, v: list[str]) -> list[str]:
        for p in v:
            try:
                re.compile(p)
            except re.error as e:
                raise ValueError(f"invalid pattern {p!r}: {e}") from e
        return v

    def compiled(self) -> re.Pattern[str]:
        return re.compile(r"\b(" + "|".join(self.patterns) + r")", re.IGNORECASE)


class TrainingRules(BaseModel):
    model_config = ConfigDict(extra="forbid")

    require_rights_confirmation: bool = False
    require_consent_for_real_person: bool = False


class ImageRules(BaseModel):
    model_config = ConfigDict(extra="forbid")

    safety_checker: bool = False  # run the model's NSFW safety checker on every real image
    visible_label_default: bool = False  # default of the visible "AI-GENERATED" label option
    metadata_label: bool = False  # write synthetic / ai_generated labels and generation details into each PNG


class PolicySummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    usage: str = ""
    rules: list[str] = Field(default_factory=list)
    limitations: str = ""


class Policy(BaseModel):
    """Everything the app enforces. The defaults are "no rules"."""

    model_config = ConfigDict(extra="forbid")

    help_: list[str] | str | None = Field(default=None, alias="_help")
    prompt_rules: list[PromptRule] = Field(default_factory=list)
    training: TrainingRules = Field(default_factory=TrainingRules)
    images: ImageRules = Field(default_factory=ImageRules)
    summary: PolicySummary = Field(default_factory=PolicySummary)


class PolicyFileError(Exception):
    """The policy file exists but cannot be used. Nothing runs on a half-read policy."""


_lock = threading.Lock()
_cache: dict[str, tuple[float, int, Policy, list[tuple[PromptRule, re.Pattern[str]]]]] = {}


def _load(path: Path) -> tuple[Policy, list[tuple[PromptRule, re.Pattern[str]]]]:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return Policy(), []
    key = str(path)
    with _lock:
        hit = _cache.get(key)
        if hit and hit[0] == stat.st_mtime and hit[1] == stat.st_size:
            return hit[2], hit[3]
        try:
            text = path.read_text(encoding="utf-8-sig")
            policy = Policy.model_validate(json.loads(text) if text.strip() else {})
        except (OSError, ValueError, ValidationError) as e:
            raise PolicyFileError(f"The policy file {path} is not valid: {e}") from e
        compiled = [(r, r.compiled()) for r in policy.prompt_rules]
        _cache[key] = (stat.st_mtime, stat.st_size, policy, compiled)
        log.info("policy loaded", extra={"rules": len(compiled)})
        return policy, compiled


def policy_path() -> Path:
    return get_settings().policy_path


def load_policy() -> Policy:
    return _load(policy_path())[0]


@dataclass
class PolicyResult:
    allowed: bool
    code: str | None = None
    reason: str | None = None
    stamp_text: str | None = None
    notes: list[str] = field(default_factory=list)


def check_prompt(prompt: str) -> PolicyResult:
    """First matching "block" rule refuses; otherwise the first matching "stamp" rule stamps the output."""
    text = " ".join(prompt.split())
    _, rules = _load(policy_path())
    for rule, rx in rules:
        if rule.action == "block" and rx.search(text):
            return PolicyResult(allowed=False, code=rule.code,
                                reason=rule.message or f"This prompt is not allowed (rule: {rule.name}).")
    for rule, rx in rules:
        if rule.action == "stamp" and rx.search(text):
            stamp = rule.stamp_text or rule.name.upper()
            note = rule.message or f"Output will carry a visible '{stamp}' stamp (rule: {rule.name})."
            return PolicyResult(allowed=True, stamp_text=stamp, notes=[note])
    return PolicyResult(allowed=True)


def check_dataset_attestation(rights_confirmed: bool, contains_real_person: bool, consent: bool) -> PolicyResult:
    rules = load_policy().training
    if rules.require_rights_confirmation and not rights_confirmed:
        return PolicyResult(allowed=False, code="rights_not_confirmed",
                            reason="Confirm that you own the training images or have permission to use them.")
    if rules.require_consent_for_real_person and contains_real_person and not consent:
        return PolicyResult(allowed=False, code="consent_required",
                            reason="Training on an identifiable real person requires that person's documented consent.")
    return PolicyResult(allowed=True)
