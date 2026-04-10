"""
Email Triage Environment — Inference Script
============================================
Mandatory environment variables
  HF_TOKEN          Hugging Face / API key
  API_BASE_URL      LLM router endpoint    (default: https://router.huggingface.co/v1)
  MODEL_NAME        model identifier       (default: Qwen/Qwen2.5-72B-Instruct)
  ENV_BASE_URL      environment server URL (default: http://localhost:8000)
  LOCAL_IMAGE_NAME  local Docker image     (optional; used if ENV_BASE_URL not set)

STDOUT format (mandatory — do NOT modify)
  [START] task=<task> env=email-triage model=<model>
  [STEP]  step=<n> action=<str> reward=<0.00> done=<true|false> error=<msg|null>
  [END]   success=<true|false> steps=<n> score=<0.00> rewards=<r1,r2,...>
"""

import asyncio
import os
import json
import textwrap
from typing import List, Optional

from openai import OpenAI
import httpx

# ── Required / optional variables ─────────────────────────────────────────
HF_TOKEN      = os.getenv("HF_TOKEN") or os.getenv("API_KEY", "")
API_BASE_URL  = os.getenv("API_BASE_URL",   "https://router.huggingface.co/v1")
MODEL_NAME    = os.getenv("MODEL_NAME",     "Qwen/Qwen2.5-72B-Instruct")
ENV_BASE_URL  = os.getenv("ENV_BASE_URL",   "http://localhost:8000").rstrip("/")
IMAGE_NAME    = os.getenv("LOCAL_IMAGE_NAME", "")   # e.g. "email-triage:latest"

TASKS    = ["easy", "medium", "hard"]
MAX_STEPS = 3   # triage is mostly single-turn; budget for retries
SUCCESS_THRESHOLD = 0.5

# ── Logging helpers (mandatory format) ────────────────────────────────────
def log_start(task: str, model: str) -> None:
    print(f"[START] task={task} env=email-triage model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    err = error if error else "null"
    print(
        f"[STEP] step={step} action={action} "
        f"reward={reward:.2f} done={str(done).lower()} error={err}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rstr = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} "
        f"score={score:.2f} rewards={rstr}",
        flush=True,
    )


# ── System prompt ──────────────────────────────────────────────────────────
SYSTEM_PROMPT = textwrap.dedent("""
    You are an expert email triage assistant.
    Given an email, respond with a JSON object:
    {
      "urgency":      "urgent" | "normal" | "low",
      "department":   "billing" | "technical" | "sales" | "hr" | "legal" | "other",
      "action_items": ["item1", "item2"],
      "reply_draft":  "Professional reply text here"
    }
    Output ONLY valid JSON. No markdown fences, no extra text.
""").strip()


# ── LLM call ──────────────────────────────────────────────────────────────
def get_action(client: OpenAI, obs: dict) -> dict:
    user_msg = (
        f"From: {obs.get('sender', '')}\n"
        f"Subject: {obs.get('email_subject', '')}\n\n"
        f"{obs.get('email_body', '')}\n\n"
        f"Task: {obs.get('task_instruction', '')}"
    )
    if obs.get("feedback"):
        user_msg += f"\n\nFeedback on previous attempt: {obs['feedback']}"

    try:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_msg},
            ],
            temperature=0.2,
            max_tokens=512,
        )
        raw = (resp.choices[0].message.content or "{}").strip()
        # Strip ```json ... ``` fences if present
        if raw.startswith("```"):
            parts = raw.split("```")
            raw = parts[1] if len(parts) > 1 else raw
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw.strip())
    except Exception as e:
        print(f"[DEBUG] LLM error: {e}", flush=True)
        return {
            "urgency":      "normal",
            "department":   "other",
            "action_items": [],
            "reply_draft":  "",
        }


# ── Run one task episode ───────────────────────────────────────────────────
async def run_task(client: OpenAI, task_id: str) -> float:
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_id, model=MODEL_NAME)

    try:
        # ── reset ──────────────────────────────────────────────
        r = httpx.post(
            f"{ENV_BASE_URL}/reset",
            json={"task_id": task_id},
            timeout=30,
        )
        r.raise_for_status()
        obs = r.json()["observation"]

        for step in range(1, MAX_STEPS + 1):
            action_dict = get_action(client, obs)

            # ── step ───────────────────────────────────────────
            step_r = httpx.post(
                f"{ENV_BASE_URL}/step",
                json={"action": action_dict},
                timeout=30,
            )
            step_r.raise_for_status()
            result = step_r.json()

            reward = float(result.get("reward", 0.0))
            done   = bool(result.get("done",   False))
            error  = result.get("info", {}).get("error")
            obs    = result.get("observation", obs)

            rewards.append(reward)
            steps_taken = step

            action_str = (
                f"urgency={action_dict.get('urgency','?')} "
                f"dept={action_dict.get('department','?')}"
            )
            log_step(step=step, action=action_str, reward=reward, done=done, error=error)

            if done:
                break

        score = max(rewards) if rewards else 0.0
        score = min(max(score, 0.0), 1.0)
        success = score >= SUCCESS_THRESHOLD

    except Exception as e:
        print(f"[DEBUG] Episode error for task={task_id}: {e}", flush=True)
    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score


# ── Main ──────────────────────────────────────────────────────────────────
async def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN or "placeholder")

    all_scores: dict[str, float] = {}
    for task_id in TASKS:
        score = await run_task(client, task_id)
        all_scores[task_id] = score

    # Summary line (informational, not part of mandatory format)
    scores_str = " ".join(f"{k}={v:.2f}" for k, v in all_scores.items())
    mean = sum(all_scores.values()) / len(all_scores)
    print(f"\n[SUMMARY] {scores_str} mean={mean:.2f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())