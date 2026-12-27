import json
import os
import time
from datetime import date

import tiktoken
from anthropic import Anthropic
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

# OpenAI SDK format, served free by Groq
openai_client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"), base_url="https://api.groq.com/openai/v1"
)
# Anthropic SDK format, served by a free model on OpenRouter
claude_client = Anthropic(
    auth_token=os.getenv("OPENROUTER_API_KEY"), base_url="https://openrouter.ai/api"
)

OPENAI_MODEL = "openai/gpt-oss-20b"
CLAUDE_MODEL = "openrouter/free"
PRICES = {OPENAI_MODEL: (0.075, 0.30)}  # USD per 1M tokens; free models cost 0
MAX_INPUT_TOKENS = 1000
LOG_FILE = "usage_log.jsonl"


def count_tokens(messages):
    encoding = tiktoken.get_encoding("o200k_base")
    return sum(len(encoding.encode(m["content"])) + 4 for m in messages)


def check_limit(messages):
    total = count_tokens(messages)
    if total > MAX_INPUT_TOKENS:
        raise ValueError(f"Too many tokens: {total}, limit {MAX_INPUT_TOKENS}")


def log_call(model, input_tokens, output_tokens):
    input_price, output_price = PRICES.get(model, (0, 0))
    cost = (input_tokens * input_price + output_tokens * output_price) / 1_000_000
    entry = {
        "date": str(date.today()),
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost,
    }
    with open(LOG_FILE, "a") as log:
        log.write(json.dumps(entry) + "\n")
    return cost


def ask_openai(prompt):
    messages = [{"role": "user", "content": prompt}]
    check_limit(messages)
    response = openai_client.chat.completions.create(
        model=OPENAI_MODEL, messages=messages
    )
    usage = response.usage
    cost = log_call(OPENAI_MODEL, usage.prompt_tokens, usage.completion_tokens)
    print("Answer:", response.choices[0].message.content)
    print("Model:", response.model)
    print(f"Tokens: {usage.prompt_tokens} in, {usage.completion_tokens} out")
    print(f"Cost: ${cost:.6f}")


def ask_claude(prompt, system):
    messages = [{"role": "user", "content": prompt}]
    check_limit([{"role": "system", "content": system}] + messages)
    response = claude_client.messages.create(
        model=CLAUDE_MODEL, max_tokens=1000, system=system, messages=messages
    )
    usage = response.usage
    log_call(CLAUDE_MODEL, usage.input_tokens, usage.output_tokens)
    print("Answer:", "".join(b.text for b in response.content if b.type == "text"))
    print("Model:", response.model)
    print(f"Tokens: {usage.input_tokens} in, {usage.output_tokens} out")


def stream_tokens(messages):
    stream = openai_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=messages,
        stream=True,
        stream_options={"include_usage": True},
    )
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
        if chunk.usage:
            log_call(
                OPENAI_MODEL, chunk.usage.prompt_tokens, chunk.usage.completion_tokens
            )


def compare_speed(prompt):
    messages = [{"role": "user", "content": prompt}]
    check_limit(messages)

    start = time.perf_counter()
    response = openai_client.chat.completions.create(
        model=OPENAI_MODEL, messages=messages
    )
    normal = time.perf_counter() - start
    log_call(
        OPENAI_MODEL, response.usage.prompt_tokens, response.usage.completion_tokens
    )

    start = time.perf_counter()
    first = None
    for _ in stream_tokens(messages):
        if first is None:
            first = time.perf_counter() - start

    print(
        f"Non-streaming: first output after {normal:.2f} s | "
        f"Streaming: first token after {first:.2f} s"
    )


app = FastAPI()


class ChatRequest(BaseModel):
    message: str


@app.post("/chat/stream")
def chat_stream(body: ChatRequest):
    messages = [{"role": "user", "content": body.message}]
    try:
        check_limit(messages)
    except ValueError as error:
        raise HTTPException(status_code=413, detail=str(error))

    def events():
        try:
            for text in stream_tokens(messages):
                yield "data: " + json.dumps({"token": text}) + "\n\n"
        except Exception as error:
            print("LLM error:", error)
            yield "data: " + json.dumps({"error": "LLM unavailable"}) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/usage")
def usage_today():
    entries = []
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE) as log:
            entries = [json.loads(line) for line in log]
    today = [e for e in entries if e["date"] == str(date.today())]
    return {
        "date": str(date.today()),
        "calls": len(today),
        "total_tokens": sum(e["input_tokens"] + e["output_tokens"] for e in today),
        "cost_usd": round(sum(e["cost_usd"] for e in today), 6),
    }


if __name__ == "__main__":
    print("--- ask_openai ---")
    ask_openai("What is Python? Answer in 2 lines.")
    print("\n--- ask_claude ---")
    ask_claude("What is an API?", "You are a teacher. Answer in 2 lines.")
    print("\n--- speed test ---")
    compare_speed("Explain streaming in 100 words.")