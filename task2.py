"""Exponential backoff and jitter:
1. Backoff means waiting longer after each failure: 1 s, 2 s, 4 s, 8 s.
2. This gives a busy or rate-limited server time to recover.
3. Jitter adds a small random delay to each wait.
4. So many clients do not all retry at the same moment and overload it again.
"""
import asyncio
import logging
import os
import time
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import httpx
from dotenv import load_dotenv
from openai import APIStatusError, AsyncOpenAI, AuthenticationError, RateLimitError
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

load_dotenv()
MODEL = "openai/gpt-oss-20b"

log = logging.getLogger("retry")
log.setLevel(logging.INFO)
log.addHandler(logging.StreamHandler())
log.addHandler(logging.FileHandler("retry.log"))


def should_retry(error):
    """Retry only on 429 and 5xx."""
    return isinstance(error, APIStatusError) and (
        error.status_code == 429 or error.status_code >= 500
    )


def log_retry(state):
    status = state.outcome.exception().status_code
    log.info(
        "Attempt %d failed (%d) -> wait %.0f s",
        state.attempt_number, status, state.next_action.sleep,
    )


async def ask(client, question, model=MODEL):
    async for attempt in AsyncRetrying(
        retry=retry_if_exception(should_retry),
        wait=wait_exponential(multiplier=1, min=1, max=16),
        stop=stop_after_attempt(5),
        before_sleep=log_retry,
        reraise=True,
    ):
        with attempt:
            response = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": question}],
                max_completion_tokens=200,
                reasoning_effort="low",
            )
    number = attempt.retry_state.attempt_number
    if number > 1:
        log.info("Attempt %d succeeded", number)
    return response.choices[0].message.content


def fake_error(error_class, status):
    request = httpx.Request("POST", "https://example.test")
    response = httpx.Response(status, request=request)
    return error_class("mock error", response=response, body=None)


def fake_client(side_effect):
    client = NS(chat=NS(completions=NS()))
    client.chat.completions.create = AsyncMock(side_effect=side_effect)
    return client


async def mock_proof():
    print("--- Mock 1: two 429 errors, then success ---")
    ok = NS(choices=[NS(message=NS(content="OK"))])
    error = fake_error(RateLimitError, 429)
    client = fake_client([error, error, ok])
    assert await ask(client, "Hi") == "OK"
    assert client.chat.completions.create.await_count == 3
    print("PASS: retried twice, then succeeded")

    print("\n--- Mock 2: 401 error ---")
    client = fake_client([fake_error(AuthenticationError, 401)])
    try:
        await ask(client, "Hi")
    except AuthenticationError:
        pass
    assert client.chat.completions.create.await_count == 1
    print("PASS: 401 was not retried (only 1 call)")


async def run_parallel(client, jobs):
    semaphore = asyncio.Semaphore(3)

    async def limited(question, model):
        async with semaphore:
            return await ask(client, question, model)

    # return_exceptions=True keeps the other results when one call fails
    return await asyncio.gather(
        *(limited(q, m) for q, m in jobs), return_exceptions=True
    )


async def main():
    await mock_proof()

    client = AsyncOpenAI(
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
        max_retries=0,
    )
    questions = [f"What is {n} + {n}? Reply with the number only." for n in range(1, 11)]

    print("\n--- 10 questions ---")
    start = time.perf_counter()
    for question in questions:
        await ask(client, question)
    sequential = time.perf_counter() - start

    start = time.perf_counter()
    results = await run_parallel(client, [(q, MODEL) for q in questions])
    parallel = time.perf_counter() - start
    failed = sum(isinstance(r, Exception) for r in results)
    print(f"Sequential {sequential:.1f} s | Parallel (limit 3) {parallel:.1f} s")
    print(f"Parallel results: {len(results) - failed} ok, {failed} failed")

    print("\n--- One failing call ---")
    jobs = [("Say A", MODEL), ("Say B", "wrong-model"), ("Say C", MODEL)]
    for (question, _), result in zip(jobs, await run_parallel(client, jobs)):
        if isinstance(result, Exception):
            print(f"{question}: FAILED ({type(result).__name__})")
        else:
            print(f"{question}: {result}")


if __name__ == "__main__":
    asyncio.run(main())