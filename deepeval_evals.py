import os
import re
import time

os.environ["DEEPEVAL_RETRY_MAX_ATTEMPTS"] = "5"
os.environ["DEEPEVAL_RETRY_INITIAL_SECONDS"] = "5"
os.environ["DEEPEVAL_RETRY_EXP_BASE"] = "2"
os.environ["DEEPEVAL_RETRY_CAP_SECONDS"] = "60"

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    HallucinationMetric,
)
from deepeval.evaluate import AsyncConfig, CacheConfig
from dotenv import load_dotenv
from golden_dataset import cases
from config import EVAL_MODEL
from groq_judge import GroqJudgeModel
from generate import generate_answer
from retrieve import EarningsRetriever


def generate_with_rate_limit_retry(query, context, max_attempts=5):
    """Retry answer generation when Groq responds with a temporary rate limit."""
    for attempt in range(max_attempts):
        answer = generate_answer(query, context)

        if not answer.startswith("[Error invoking LLM"):
            return answer

        if "429" not in answer and "rate_limit" not in answer.lower():
            raise RuntimeError(f"Answer generation failed for {query!r}: {answer}")

        retry_match = re.search(
            r"try again in\s+([\d.]+)\s*s",
            answer,
            re.IGNORECASE,
        )
        retry_after = (
            float(retry_match.group(1))
            if retry_match
            else 10 * (2 ** attempt)
        )
        wait_seconds = retry_after + 1
        print(
            f"Groq rate limit; retrying generation in "
            f"{wait_seconds:.1f}s (attempt {attempt + 1}/{max_attempts})."
        )
        time.sleep(wait_seconds)

    raise RuntimeError(
        f"Answer generation kept hitting Groq rate limits after "
        f"{max_attempts} attempts for {query!r}."
    )


load_dotenv()
api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise RuntimeError("GROQ_API_KEY not set.")


JUDGE_LLM = GroqJudgeModel(model_name=EVAL_MODEL, api_key=api_key)
retriever = EarningsRetriever()

test_cases = []
for item in cases[:2]:
    query = item.get("query")
    expected_output = item.get("ground_truth")
    if not query or not expected_output:
        raise ValueError(f"Evaluation case is missing query or ground_truth: {item!r}")

    retrieved = retriever.retrieve(query, top_k=5, symbol=item.get("symbol"))
    passages = [result["text"] for result in retrieved if result.get("text")]
    if not passages:
        raise RuntimeError(
            f"Transcript passages are missing for: {query!r}"
            "Cannot evaluate grounded generation for this case."
        )

    actual_output = generate_with_rate_limit_retry(query, retrieved)

    test_cases.append(
        LLMTestCase(
            input=query,
            actual_output=actual_output,
            expected_output=expected_output,
            retrieval_context=passages,
            context=passages,
        )
    )


metrics = [
    FaithfulnessMetric(threshold=0.7, model=JUDGE_LLM,  include_reason=True),
    AnswerRelevancyMetric(threshold=0.7, model=JUDGE_LLM, include_reason=True),
    ContextualRelevancyMetric(threshold=0.7, model=JUDGE_LLM, include_reason=True),
    HallucinationMetric(threshold=0.7, model=JUDGE_LLM, include_reason=True),
]

results = evaluate(
    test_cases = test_cases,
    metrics = metrics,
    async_config = AsyncConfig(run_async=True, max_concurrent=1, throttle_value=15),
    cache_config=CacheConfig(write_cache=False, use_cache=False),
)