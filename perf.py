"""Per-request performance and token-usage tracking for live user-queries."""
from threading import Lock

from langchain_core.callbacks import BaseCallbackHandler


HYPOTHETICAL_COST_PER_MILLION_TOKENS = 2.0


def _token_count(value):
    try:
        count = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return count if count >= 0 else None


class PerfTracker(BaseCallbackHandler):
    """Collect model usage callbacks and timings for one live query."""

    def __init__(self):
        self._lock = Lock()
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._total_tokens = 0
        self._model_calls = 0
        self._completed_model_calls = 0
        self._usage_calls = 0
        self._prompt_usage_complete = True
        self._completion_usage_complete = True
        self._total_usage_complete = True
        self._durations = {}

    def on_llm_start(self, serialized, prompts, **kwargs):
        with self._lock:
            self._model_calls += 1

    def on_chat_model_start(self, serialized, messages, **kwargs):
        with self._lock:
            self._model_calls += 1

    def on_llm_end(self, response, **kwargs):
        usage = getattr(response, "llm_output", None) or {}
        usage = usage.get("token_usage") or usage.get("usage") or {}
        input_tokens = _token_count(
            usage.get("prompt_tokens", usage.get("input_tokens"))
        )
        output_tokens = _token_count(
            usage.get("completion_tokens", usage.get("output_tokens"))
        )
        total_tokens = _token_count(usage.get("total_tokens"))

        if input_tokens is None and output_tokens is None:
            for generation_group in getattr(response, "generations", []):
                for generation in generation_group:
                    message = getattr(generation, "message", None)
                    metadata = getattr(message, "usage_metadata", None) or {}
                    input_tokens = _token_count(metadata.get("input_tokens"))
                    output_tokens = _token_count(metadata.get("output_tokens"))
                    if input_tokens is not None or output_tokens is not None:
                        break
                if input_tokens is not None or output_tokens is not None:
                    break

        with self._lock:
            self._completed_model_calls += 1
            if input_tokens is not None or output_tokens is not None or total_tokens is not None:
                self._usage_calls += 1
                if input_tokens is None:
                    self._prompt_usage_complete = False
                else:
                    self._prompt_tokens += input_tokens
                if output_tokens is None:
                    self._completion_usage_complete = False
                else:
                    self._completion_tokens += output_tokens

                if total_tokens is None and input_tokens is not None and output_tokens is not None:
                    total_tokens = input_tokens + output_tokens
                if total_tokens is None:
                    self._total_usage_complete = False
                else:
                    self._total_tokens += total_tokens
            else:
                self._prompt_usage_complete = False
                self._completion_usage_complete = False
                self._total_usage_complete = False

    def record_duration(self, name, seconds):
        with self._lock:
            self._durations[name] = max(0.0, float(seconds))

    def snapshot(self):
        with self._lock:
            usage_complete = (
                self._model_calls > 0
                and self._completed_model_calls == self._model_calls
                and self._usage_calls == self._completed_model_calls
            )
            total_tokens = (
                self._total_tokens
                if usage_complete and self._total_usage_complete
                else None
            )
            return {
                "durations": dict(self._durations),
                "prompt_tokens": (
                    self._prompt_tokens
                    if usage_complete and self._prompt_usage_complete
                    else None
                ),
                "completion_tokens": (
                    self._completion_tokens
                    if usage_complete and self._completion_usage_complete
                    else None
                ),
                "total_tokens": total_tokens,
                "model_calls": self._model_calls,
                "estimated_cost": (
                    total_tokens / 1_000_000 * HYPOTHETICAL_COST_PER_MILLION_TOKENS
                    if total_tokens is not None
                    else None
                ),
                "cost_per_million_tokens": HYPOTHETICAL_COST_PER_MILLION_TOKENS,
            }
