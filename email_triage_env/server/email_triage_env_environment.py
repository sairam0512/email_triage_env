"""
server/email_triage_env_environment.py
=======================================
Contains:
  - EmailTask dataclass and TASKS dict  (was tasks.py — now merged here)
  - GRADERS dict
  - Lightweight StepResult / State / BaseEnvironment (no openenv-core needed)
  - EmailTriageEnvironment  — the main environment class
"""

import uuid
import sys
import os
from dataclasses import dataclass
from typing import Any, Optional
from pydantic import BaseModel

# ── Path fixups: works both locally (server/) and flat in Docker (/app/) ──
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                       # server/ itself
sys.path.insert(0, os.path.join(_HERE, ".."))   # project root (models.py)

from models import EmailTriageAction, EmailTriageObservation


# ══════════════════════════════════════════════════════════════════════════
# Task definitions  (previously tasks.py — merged here per project spec)
# ══════════════════════════════════════════════════════════════════════════

@dataclass
class EmailTask:
    task_id: str
    subject: str
    body: str
    sender: str
    correct_urgency: str
    correct_department: str
    expected_action_items: list[str]
    expected_reply_keywords: list[str]


TASKS: dict[str, EmailTask] = {
    "easy": EmailTask(
        task_id="easy",
        subject="URGENT: Production server is down",
        body=(
            "Hi team,\n\n"
            "Our production server has been down for 30 minutes and customers "
            "cannot access the platform. We're losing approximately $5,000/hour. "
            "Please escalate immediately.\n\nBest, Alex"
        ),
        sender="alex@bigclient.com",
        correct_urgency="urgent",
        correct_department="technical",
        expected_action_items=["escalate", "server", "investigate"],
        expected_reply_keywords=["investigating", "escalated", "team", "soon"],
    ),
    "medium": EmailTask(
        task_id="medium",
        subject="Invoice dispute - overcharged by $200",
        body=(
            "Hello,\n\n"
            "I received invoice #INV-2024-0892 dated March 10th. "
            "The amount billed is $850, but my contract clearly states $650/month. "
            "I have attached the contract for reference. "
            "Please correct this and issue a credit note.\n\nRegards, Sarah Miller"
        ),
        sender="sarah.miller@customer.org",
        correct_urgency="normal",
        correct_department="billing",
        expected_action_items=["invoice", "credit", "contract", "overcharge"],
        expected_reply_keywords=["invoice", "review", "credit", "apologize"],
    ),
    "hard": EmailTask(
        task_id="hard",
        subject="Partnership proposal — Q3 joint marketing campaign",
        body=(
            "Dear team,\n\n"
            "I'm reaching out on behalf of Nexus Digital to propose a joint marketing "
            "campaign for Q3. We envision co-branded content, a shared webinar series, "
            "and cross-promotion to our combined 200k subscriber base. "
            "Our budget for this initiative is $50,000.\n\n"
            "We'd need:\n"
            "1. Agreement in principle by April 20th\n"
            "2. A kick-off meeting scheduled for the first week of May\n"
            "3. Your marketing team lead's contact\n\n"
            "Looking forward to hearing from you.\nBest, Jordan"
        ),
        sender="jordan@nexusdigital.io",
        correct_urgency="normal",
        correct_department="sales",
        expected_action_items=["april 20", "kick-off", "marketing", "contact"],
        expected_reply_keywords=["interest", "discuss", "proposal", "team", "meeting"],
    ),
}


# ══════════════════════════════════════════════════════════════════════════
# Graders  (previously tasks.py — merged here per project spec)
# ══════════════════════════════════════════════════════════════════════════

def grade_easy(action: EmailTriageAction) -> tuple[float, str]:
    """Score urgency + department. Reward ∈ [0, 1]."""
    urgency_ok = action.urgency == TASKS["easy"].correct_urgency
    dept_ok    = action.department == TASKS["easy"].correct_department
    score = (0.6 if urgency_ok else 0.0) + (0.4 if dept_ok else 0.0)
    feedback = (
        f"Urgency: {'correct ✓' if urgency_ok else 'incorrect ✗ (expected: urgent)'}. "
        f"Department: {'correct ✓' if dept_ok else 'incorrect ✗ (expected: technical)'}."
    )
    return score, feedback


def grade_medium(action: EmailTriageAction) -> tuple[float, str]:
    """Score urgency + department + action items. Reward ∈ [0, 1]."""
    task = TASKS["medium"]
    urgency_ok = action.urgency == task.correct_urgency
    dept_ok    = action.department == task.correct_department

    items_text    = " ".join(action.action_items or []).lower()
    keyword_hits  = sum(1 for kw in task.expected_action_items if kw in items_text)
    items_score   = keyword_hits / len(task.expected_action_items)

    score = (
        0.35 * (1.0 if urgency_ok else 0.0)
        + 0.35 * (1.0 if dept_ok else 0.0)
        + 0.30 * items_score
    )
    feedback = (
        f"Urgency {'✓' if urgency_ok else '✗'}. "
        f"Dept {'✓' if dept_ok else '✗ (expected: billing)'}. "
        f"Action items: {keyword_hits}/{len(task.expected_action_items)} keywords matched."
    )
    return round(score, 3), feedback


def grade_hard(action: EmailTriageAction) -> tuple[float, str]:
    """Score urgency + department + action items + reply quality. Reward ∈ [0, 1]."""
    task = TASKS["hard"]
    urgency_ok = action.urgency == task.correct_urgency
    dept_ok    = action.department == task.correct_department

    items_text  = " ".join(action.action_items or []).lower()
    item_hits   = sum(1 for kw in task.expected_action_items if kw in items_text)
    items_score = item_hits / len(task.expected_action_items)

    reply_text  = (action.reply_draft or "").lower()
    reply_hits  = sum(1 for kw in task.expected_reply_keywords if kw in reply_text)
    reply_score = reply_hits / len(task.expected_reply_keywords)
    if len(reply_text) < 50:   # penalize empty / very short replies
        reply_score *= 0.3

    score = (
        0.20 * (1.0 if urgency_ok else 0.0)
        + 0.20 * (1.0 if dept_ok else 0.0)
        + 0.25 * items_score
        + 0.35 * reply_score
    )
    feedback = (
        f"Urgency {'✓' if urgency_ok else '✗'}. "
        f"Dept {'✓' if dept_ok else '✗ (expected: sales)'}. "
        f"Items: {item_hits}/{len(task.expected_action_items)}. "
        f"Reply keywords: {reply_hits}/{len(task.expected_reply_keywords)}."
    )
    return round(score, 3), feedback


GRADERS: dict[str, Any] = {
    "easy":   grade_easy,
    "medium": grade_medium,
    "hard":   grade_hard,
}


# ══════════════════════════════════════════════════════════════════════════
# Lightweight openenv-core replacements
# ══════════════════════════════════════════════════════════════════════════

class StepResult(BaseModel):
    observation: Any
    reward: float
    done: bool
    info: dict = {}


class State(BaseModel):
    episode_id: Optional[str] = None
    step_count: int = 0
    done: bool = False
    task_id: Optional[str] = None


class BaseEnvironment:
    def reset(self): raise NotImplementedError
    def step(self, action): raise NotImplementedError
    def state(self): raise NotImplementedError


# ══════════════════════════════════════════════════════════════════════════
# EmailTriageEnvironment
# ══════════════════════════════════════════════════════════════════════════

class EmailTriageEnvironment(BaseEnvironment):
    """
    Email triage environment — three tasks of increasing difficulty.

    Tasks
    -----
    easy   — classify urgency + route to department
    medium — + extract action items
    hard   — + draft a professional reply with deadlined action items
    """

    TASK_INSTRUCTIONS: dict[str, str] = {
        "easy": (
            "Classify the email urgency (urgent/normal/low) and route it to "
            "the correct department (billing/technical/sales/hr/legal/other)."
        ),
        "medium": (
            "Classify urgency, route to the correct department, and list every "
            "action item that must be resolved to close this request."
        ),
        "hard": (
            "Classify urgency, route to the correct department, extract all "
            "action items with their deadlines, and draft a professional reply "
            "to the sender."
        ),
    }

    def __init__(self, task_id: str = "easy"):
        if task_id not in TASKS:
            raise ValueError(f"Unknown task_id {task_id!r}. Choose from: {list(TASKS)}")
        self.task_id         = task_id
        self._task           = TASKS[task_id]
        self._episode_id:    Optional[str]   = None
        self._step_count:    int             = 0
        self._done:          bool            = False
        self._last_feedback: Optional[str]   = None
        self._last_reward:   float           = 0.0

    # ── OpenEnv interface ─────────────────────────────────────────────────

    def reset(self) -> EmailTriageObservation:
        self._episode_id    = str(uuid.uuid4())
        self._step_count    = 0
        self._done          = False
        self._last_feedback = None
        self._last_reward   = 0.0
        return self._make_obs()

    def step(self, action: EmailTriageAction) -> StepResult:
        if self._done:
            self._done = False   # allow retry steps within episode budget
        self._step_count += 1
        reward, feedback     = GRADERS[self.task_id](action)
        self._last_reward    = reward
        self._last_feedback  = feedback
        self._done           = True
        return StepResult(
            observation=self._make_obs(),
            reward=reward,
            done=self._done,
            info={"feedback": feedback, "task_id": self.task_id, "episode": self._episode_id},
        )

    def state(self) -> State:
        return State(
            episode_id=self._episode_id,
            step_count=self._step_count,
            done=self._done,
            task_id=self.task_id,
        )

    # ── Internal ──────────────────────────────────────────────────────────

    def _make_obs(self) -> EmailTriageObservation:
        return EmailTriageObservation(
            email_subject   = self._task.subject,
            email_body      = self._task.body,
            sender          = self._task.sender,
            task_instruction= self.TASK_INSTRUCTIONS[self.task_id],
            step_number     = self._step_count,
            feedback        = self._last_feedback,
        )