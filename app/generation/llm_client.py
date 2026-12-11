import logging
import os
import time
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Base error raised when LLM generation fails."""


class LLMRateLimitError(LLMError):
    """Raised when the LLM provider rate-limits requests."""


class LLMTimeoutError(LLMError):
    """Raised when an LLM request times out."""


def _is_rate_limit_error(error: Exception) -> bool:
    message = str(error).lower()
    return any(
        token in message
        for token in ("429", "rate limit", "resource_exhausted", "quota")
    )


def _is_timeout_error(error: Exception) -> bool:
    if isinstance(error, TimeoutError):
        return True
    message = str(error).lower()
    return "timeout" in message or "timed out" in message or "deadline" in message


def _is_transient_error(error: Exception) -> bool:
    message = str(error).lower()
    return _is_rate_limit_error(error) or _is_timeout_error(error) or any(
        token in message for token in ("503", "502", "500", "unavailable", "connection")
    )


class LLMClient:
    """Wrapper around Google Gemini API with retries, timeouts, and safe error handling."""

    def __init__(
        self,
        model: Optional[str] = None,
        client: Any = None,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
    ):
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("Model name cannot be empty")

        self.model = self.model.strip()

        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds cannot be negative")

        self.timeout_seconds = float(timeout_seconds)
        self.max_retries = int(max_retries)
        self.retry_backoff_seconds = float(retry_backoff_seconds)

        if client is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key or not api_key.strip():
                raise ValueError("GEMINI_API_KEY is not configured")

            http_options = types.HttpOptions(timeout=int(self.timeout_seconds * 1000))
            client = genai.Client(
                api_key=api_key.strip(),
                http_options=http_options,
            )

        self.client = client

    def generate(self, prompt: Dict[str, str]) -> str:
        if not isinstance(prompt, dict):
            raise ValueError("Prompt must be a dictionary")

        system_prompt = prompt.get("system")
        user_prompt = prompt.get("user")

        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("System prompt cannot be empty")

        if not isinstance(user_prompt, str) or not user_prompt.strip():
            raise ValueError("User prompt cannot be empty")

        last_error: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config={
                        "system_instruction": system_prompt,
                    },
                )

                answer = getattr(response, "text", None)
                if not isinstance(answer, str) or not answer.strip():
                    raise LLMError("Gemini returned an empty response")

                return answer.strip()

            except LLMError:
                raise

            except Exception as error:
                last_error = error
                if attempt < self.max_retries and _is_transient_error(error):
                    delay = self.retry_backoff_seconds * (2 ** attempt)
                    logger.warning(
                        "Transient Gemini API error (attempt %d/%d); retrying in %.1fs.",
                        attempt + 1,
                        self.max_retries + 1,
                        delay,
                    )
                    if delay > 0:
                        time.sleep(delay)
                    continue
                break

        if last_error is not None:
            if _is_rate_limit_error(last_error):
                logger.error("Gemini API rate limit exceeded.")
                raise LLMRateLimitError(
                    "LLM rate limit reached. Please retry shortly."
                ) from last_error

            if _is_timeout_error(last_error):
                logger.error("Gemini API request timed out.")
                raise LLMTimeoutError(
                    "LLM request timed out. Please try again."
                ) from last_error

            logger.error("Gemini API generation failed: %s", type(last_error).__name__)
            raise LLMError("Failed to generate response from LLM service.") from last_error

        raise LLMError("Failed to generate response from LLM service.")
