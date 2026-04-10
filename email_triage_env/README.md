---
title: Email Triage Env
emoji: 📧
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
tags:
  - openenv
  - email
  - nlp
  - triage
  - real-world
---

# 📧 Email Triage Environment

An **OpenEnv-compliant** environment where AI agents learn to triage emails:
classify urgency, route to the right department, extract action items, and draft replies.

## Real-world motivation

Email triage is performed millions of times daily by support, sales, and ops teams.
Automating it well requires multi-label classification, deadline extraction, and
tone-appropriate generation — making it an ideal RL/agent training task.

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness probe |
| POST | `/reset` | Reset episode, get initial observation |
| POST | `/step` | Submit action, receive reward + observation |
| GET | `/state` | Current episode state |
| GET | `/schema` | Action + observation JSON schemas |
| GET | `/metadata` | Environment metadata |
| WS | `/ws` | Persistent WebSocket session |
| GET | `/web` | Interactive browser UI |
| GET | `/docs` | Swagger / OpenAPI documentation |

## Action space

| Field | Type | Values | Required |
|-------|------|--------|----------|
| `urgency` | string | `urgent` / `normal` / `low` | ✅ |
| `department` | string | `billing` / `technical` / `sales` / `hr` / `legal` / `other` | ✅ |
| `action_items` | string[] | extracted action items | optional |
| `reply_draft` | string | professional reply draft | optional |

## Observation space

`email_subject`, `email_body`, `sender`, `task_instruction`, `step_number`, `feedback`

## Tasks

| Task | Difficulty | Scoring |
|------|-----------|---------|
| `easy` | 🟢 Easy | 60% urgency + 40% department |
| `medium` | 🟡 Medium | 35% urgency + 35% dept + 30% action items |
| `hard` | 🔴 Hard | 20% urgency + 20% dept + 25% items + 35% reply |

## Setup (local Docker)

```bash
# Build
docker build -t email-triage-env .

# Run (default easy task)
docker run -p 7860:7860 \
  -e HF_TOKEN="hf_xxx" \
  -e API_BASE_URL="https://router.huggingface.co/v1" \
  -e MODEL_NAME="Qwen/Qwen2.5-72B-Instruct" \
  email-triage-env

# Open browser
open http://localhost:7860/web
```

## Quick API test

```bash
# Health
curl http://localhost:7860/health

# Reset (easy)
curl -X POST http://localhost:7860/reset \
  -H "Content-Type: application/json" \
  -d '{"task_id": "easy"}'

# Step
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"action": {"urgency": "urgent", "department": "technical"}}'
```

## Run inference

```bash
HF_TOKEN=hf_xxx \
API_BASE_URL=https://router.huggingface.co/v1 \
MODEL_NAME=Qwen/Qwen2.5-72B-Instruct \
ENV_BASE_URL=http://localhost:7860 \
python inference.py
```

## Baseline scores (Qwen/Qwen2.5-72B-Instruct)

| Task | Score |
|------|-------|
| Easy | ~0.85 |
| Medium | ~0.72 |
| Hard | ~0.58 |