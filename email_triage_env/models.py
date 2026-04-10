"""
models.py — Typed Action and Observation models for the Email Triage Environment.
Pure Pydantic — no openenv-core dependency required.
"""
from pydantic import BaseModel, Field
from typing import Optional, Literal


class EmailTriageAction(BaseModel):
    """Action submitted by the agent to triage an email."""

    urgency: Literal["urgent", "normal", "low"] = Field(
        description="Urgency classification of the email"
    )
    department: Literal["billing", "technical", "sales", "hr", "legal", "other"] = Field(
        description="Department to route this email to"
    )
    reply_draft: Optional[str] = Field(
        default=None,
        description="Optional draft reply to the sender (required for hard task)"
    )
    action_items: Optional[list[str]] = Field(
        default=None,
        description="List of extracted action items from the email"
    )


class EmailTriageObservation(BaseModel):
    """Observation returned by the environment after reset() or step()."""

    email_subject: str = Field(description="Subject line of the email")
    email_body: str = Field(description="Full body of the email")
    sender: str = Field(description="Sender email address")
    task_instruction: str = Field(description="What the agent must do for this task")
    step_number: int = Field(description="Current step in the episode")
    feedback: Optional[str] = Field(
        default=None,
        description="Feedback on the last action (None on first step)"
    )