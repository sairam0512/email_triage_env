"""
EmailTriageEnv client
======================
Provides a typed Python client for the Email Triage Environment server.

Usage (async — recommended):
    from client import EmailTriageEnvClient, EmailTriageAction

    async with EmailTriageEnvClient(base_url="http://localhost:8000") as client:
        obs  = await client.reset(task_id="easy")
        result = await client.step(EmailTriageAction(
            urgency="urgent", department="technical"
        ))
        print(result["reward"])

Usage (sync):
    with EmailTriageEnvClient(base_url="http://localhost:8000").sync() as client:
        obs    = client.reset(task_id="easy")
        result = client.step(EmailTriageAction(urgency="urgent", department="technical"))
"""

import asyncio
import json
import os
from typing import Any, Dict, Literal, Optional

import httpx

from models import EmailTriageAction, EmailTriageObservation

ENV_BASE_URL = os.getenv("ENV_BASE_URL", "http://localhost:8000")


class EmailTriageEnvClient:
    """
    Async HTTP client for the Email Triage Environment.

    Parameters
    ----------
    base_url : str
        Base URL of the running environment server, e.g.
        ``"http://localhost:8000"`` or
        ``"https://<your-space>.hf.space"``.
    """

    def __init__(self, base_url: str = ENV_BASE_URL):
        self.base_url = base_url.rstrip("/")
        self._client: Optional[httpx.AsyncClient] = None

    # ── Context-manager support ───────────────────────────────────────────

    async def __aenter__(self) -> "EmailTriageEnvClient":
        self._client = httpx.AsyncClient(base_url=self.base_url, timeout=30)
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    async def close(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    def sync(self) -> "_SyncWrapper":
        """Return a synchronous wrapper so the client can be used without asyncio."""
        return _SyncWrapper(self)

    # ── Internal helper ───────────────────────────────────────────────────

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            raise RuntimeError(
                "Client not open. Use `async with EmailTriageEnvClient(...) as c:` "
                "or call await client.__aenter__() manually."
            )
        return self._client

    # ── API methods ───────────────────────────────────────────────────────

    async def health(self) -> Dict[str, Any]:
        """Return ``{"status": "healthy"}`` if the server is running."""
        r = await self._http().get("/health")
        r.raise_for_status()
        return r.json()

    async def reset(
        self,
        task_id: Literal["easy", "medium", "hard"] = "easy",
    ) -> EmailTriageObservation:
        """
        Reset the environment and return the initial observation.

        Parameters
        ----------
        task_id : "easy" | "medium" | "hard"
            Which task to load.

        Returns
        -------
        EmailTriageObservation
        """
        r = await self._http().post("/reset", json={"task_id": task_id})
        r.raise_for_status()
        data = r.json()
        return EmailTriageObservation(**data["observation"])

    async def step(self, action: EmailTriageAction) -> Dict[str, Any]:
        """
        Submit a triage action and return the step result.

        Parameters
        ----------
        action : EmailTriageAction

        Returns
        -------
        dict with keys: observation, reward (float), done (bool), info (dict)
        """
        r = await self._http().post(
            "/step",
            json={"action": action.model_dump()},
        )
        r.raise_for_status()
        data = r.json()
        data["observation"] = EmailTriageObservation(**data["observation"])
        return data

    async def state(self) -> Dict[str, Any]:
        """Return the current episode state."""
        r = await self._http().get("/state")
        r.raise_for_status()
        return r.json()

    async def schema(self) -> Dict[str, Any]:
        """Return the action + observation JSON schemas."""
        r = await self._http().get("/schema")
        r.raise_for_status()
        return r.json()


# ── Sync wrapper ──────────────────────────────────────────────────────────

class _SyncWrapper:
    """Wraps EmailTriageEnvClient to expose a blocking (synchronous) API."""

    def __init__(self, async_client: EmailTriageEnvClient):
        self._async = async_client
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def __enter__(self) -> "_SyncWrapper":
        self._loop = asyncio.new_event_loop()
        self._loop.run_until_complete(self._async.__aenter__())
        return self

    def __exit__(self, *_: Any) -> None:
        if self._loop:
            self._loop.run_until_complete(self._async.__aexit__(None, None, None))
            self._loop.close()
            self._loop = None

    def _run(self, coro: Any) -> Any:
        if not self._loop:
            raise RuntimeError("Sync client not open. Use `with client.sync() as c:`.")
        return self._loop.run_until_complete(coro)

    def health(self) -> Dict[str, Any]:
        return self._run(self._async.health())

    def reset(self, task_id: str = "easy") -> EmailTriageObservation:
        return self._run(self._async.reset(task_id=task_id))  # type: ignore[arg-type]

    def step(self, action: EmailTriageAction) -> Dict[str, Any]:
        return self._run(self._async.step(action))

    def state(self) -> Dict[str, Any]:
        return self._run(self._async.state())

    def schema(self) -> Dict[str, Any]:
        return self._run(self._async.schema())


# ── Quick smoke-test ──────────────────────────────────────────────────────

async def _smoke_test() -> None:
    print(f"Connecting to {ENV_BASE_URL} ...")
    async with EmailTriageEnvClient(base_url=ENV_BASE_URL) as client:
        print("health:", await client.health())
        for task_id in ("easy", "medium", "hard"):
            obs = await client.reset(task_id=task_id)           # type: ignore[arg-type]
            print(f"\n[{task_id}] subject: {obs.email_subject}")
            result = await client.step(EmailTriageAction(
                urgency="normal",
                department="other",
                action_items=["test"],
                reply_draft="Test reply.",
            ))
            print(f"  reward={result['reward']:.3f}  done={result['done']}")
            print(f"  feedback: {result['info'].get('feedback', '')}")


if __name__ == "__main__":
    asyncio.run(_smoke_test())