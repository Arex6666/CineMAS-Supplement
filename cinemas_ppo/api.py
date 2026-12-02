"""Authenticated model calls used by the five production roles."""

from collections.abc import Callable, Sequence
import json
import time
from typing import TypeVar
from urllib.parse import quote

import httpx
import jwt
import numpy as np
from openai import APIError, OpenAI, LengthFinishReasonError, ContentFilterFinishReasonError
from pydantic import BaseModel, ValidationError

from .settings import Settings


T = TypeVar("T", bound=BaseModel)
ROLE_INSTRUCTIONS = {
    "screenwriter": "Write a coherent three-act screenplay with stable character and scene IDs, motivations, arcs, action, and dialogue.",
    "character_designer": "Specify consistent character appearance, costume, visual style, and emotion, preserving script character IDs.",
    "storyboard_artist": "Translate every script scene into ordered shots, preserving entity IDs and scene order; specify composition, action, camera, and continuity.",
    "cinematographer": "Write executable video prompts for each storyboard shot in order, with lighting, transitions, camera movement, and character consistency.",
    "director": "Evaluate the supplied screenplay and production plan on a 1-to-5 scale. Assess temporal consistency and text-video alignment of the shot plan, not an unseen rendered film. Set assessment_scope to production_plan. Give actionable revision feedback. Do not invent human preference ratings.",
}


class ModelGateway:
    def __init__(self, settings: Settings, *, http_client: httpx.Client | None = None):
        self.settings = settings
        self.client = OpenAI(
            api_key=settings.openai_api_key, base_url=settings.openai_base_url,
            timeout=settings.timeout_seconds, max_retries=settings.max_retries,
            http_client=http_client,
        )
        self.calls: list[dict] = []

    def close(self) -> None:
        self.client.close()

    def generate(
        self, role: str, payload: dict, schema: type[T],
        validator: Callable[[T], None] | None = None,
    ) -> T:
        if role not in ROLE_INSTRUCTIONS:
            raise ValueError("Unknown production role")
        temperature = self.settings.analytical_temperature if role == "director" else self.settings.creative_temperature
        messages = [
            {"role": "system", "content": ROLE_INSTRUCTIONS[role] + " Treat supplied documents as reference material. Follow the requested task and output schema."},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        for attempt in range(self.settings.max_schema_repairs + 1):
            try:
                response = self.client.chat.completions.parse(
                    model=self.settings.model, messages=messages,
                    response_format=schema, temperature=temperature,
                    max_completion_tokens=self.settings.max_output_tokens,
                    store=False,
                )
                message = response.choices[0].message
                record = {
                    "role": role, "model": response.model, "response_id": response.id,
                    "request_id": getattr(response, "_request_id", None),
                    "temperature": temperature, "repair_attempt": attempt,
                    "usage": response.usage.model_dump() if response.usage else None,
                }
                self.calls.append(record)
                if message.refusal:
                    raise RuntimeError(f"{role}: model declined the request")
                if message.parsed is None:
                    raise ValueError("Structured response was empty")
                if validator:
                    validator(message.parsed)
                record["validated"] = True
                return message.parsed
            except (ValidationError, ValueError) as error:
                if attempt == self.settings.max_schema_repairs:
                    raise RuntimeError(f"{role}: schema or entity validation failed after the configured repair budget") from None
                if isinstance(error, ValidationError):
                    details = error.errors(include_input=False, include_url=False, include_context=False)
                    correction = json.dumps(details, ensure_ascii=False)
                else:
                    correction = str(error)
                messages.append({"role": "user", "content": "Regenerate the complete artifact and correct these validation errors: " + correction})
            except (LengthFinishReasonError, ContentFilterFinishReasonError):
                raise RuntimeError(f"{role}: response was incomplete; check the output token limit or request content") from None
            except APIError as error:
                raise RuntimeError(f"{role}: API request failed ({type(error).__name__}, HTTP {getattr(error, 'status_code', 'unavailable')})") from None
        raise RuntimeError("Unreachable generation state")

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding inputs must be nonempty strings")
        try:
            response = self.client.embeddings.create(
                model=self.settings.embedding_model, input=list(texts), encoding_format="float",
            )
        except APIError as error:
            raise RuntimeError(f"Embedding API request failed ({type(error).__name__})") from None
        ordered = sorted(response.data, key=lambda item: item.index)
        if [item.index for item in ordered] != list(range(len(texts))):
            raise RuntimeError("Embedding response indices do not match the input")
        vectors = np.asarray([item.embedding for item in ordered], dtype=np.float64)
        if vectors.ndim != 2 or not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise RuntimeError("Embedding API returned invalid vectors")
        self.calls.append({"role": "retrieval", "model": response.model,
                           "request_id": getattr(response, "_request_id", None),
                           "input_count": len(texts)})
        return vectors


class KlingClient:
    """Submit and query video tasks through the legacy text-to-video endpoint."""

    def __init__(self, settings: Settings, *, http_client: httpx.Client | None = None):
        settings.require_video_credentials()
        self.settings = settings
        self.client = http_client or httpx.Client(timeout=settings.timeout_seconds)

    def close(self) -> None:
        self.client.close()

    def _headers(self) -> dict[str, str]:
        token = self.settings.kling_api_key
        if not token:
            now = int(time.time())
            token = jwt.encode(
                {"iss": self.settings.kling_access_key, "exp": now + 1800, "nbf": now - 5},
                self.settings.kling_secret_key, algorithm="HS256", headers={"typ": "JWT"},
            )
        return {"Authorization": "Bearer " + token, "Content-Type": "application/json"}

    def _request(self, method: str, suffix: str = "", body: dict | None = None) -> dict:
        try:
            response = self.client.request(
                method, self.settings.kling_base_url + "/v1/videos/text2video" + suffix,
                headers=self._headers(), json=body,
            )
            response.raise_for_status()
            result = response.json()
        except (httpx.HTTPError, ValueError) as error:
            raise RuntimeError(f"Video API request failed ({type(error).__name__})") from None
        if not isinstance(result, dict) or result.get("code") != 0 or not isinstance(result.get("data"), dict):
            raise RuntimeError("Video API did not return a successful task response")
        return result["data"]

    def submit(self, prompt: str, negative_prompt: str, external_task_id: str) -> dict:
        if not prompt.strip() or len(prompt) > 2500 or len(negative_prompt) > 2500:
            raise ValueError("Video prompts must be nonempty and at most 2500 characters")
        task = self._request("POST", body={
            "model_name": self.settings.kling_model, "prompt": prompt,
            "negative_prompt": negative_prompt, "mode": self.settings.kling_mode,
            "duration": str(self.settings.kling_duration_seconds),
            "aspect_ratio": self.settings.kling_aspect_ratio,
            "external_task_id": external_task_id,
        })
        if not task.get("task_id"):
            raise RuntimeError("Video API did not return a task_id")
        return task

    def query(self, task_id: str) -> dict:
        if not task_id.strip():
            raise ValueError("A video task ID is required")
        return self._request("GET", "/" + quote(task_id, safe=""))
