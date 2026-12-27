LLM Assessment

Run

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install openai anthropic fastapi uvicorn python-dotenv tiktoken tenacity httpx
.\.venv\Scripts\python.exe task1.py
.\.venv\Scripts\python.exe -m uvicorn task1:app
.\.venv\Scripts\python.exe task2.py
.\.venv\Scripts\python.exe task3.py
.\.venv\Scripts\python.exe -m uvicorn task4:app
.\.venv\Scripts\python.exe -m pip install pytest pytest-cov
.\.venv\Scripts\python.exe -m pytest test_task4.py -v -s --cov=task4

Keys in .env: GROQ_API_KEY, OPENROUTER_API_KEY, APP_API_KEY

Decisions

* Free APIs only. ask_openai uses the OpenAI SDK with Groq.
* ask_claude uses the Anthropic SDK with a free OpenRouter model, so the answer is not from a Claude model. Only the SDK format is the same.
* Task 1: requests above 1000 input tokens are refused. Calls are logged in usage_log.jsonl. The cost figures are estimates from per-token prices set in the code.
* Task 2: retry only on 429 and 5xx, at most 5 attempts. A semaphore of 3 protects the rate limit.
* Task 3: a Qwen model runs the tools because it supports parallel tool calls. Tool errors go back to the model as results.
* Memory: when history passes 3000 tokens, older turns are summarised and the last 6 messages are kept.
* Task 4: async routes with Depends() for settings, LLM client and an in-memory store (data is lost on restart).
* Auth: 401 for a missing key, 403 for a wrong key, compared with secrets.compare_digest. /health is public.
* Errors share one JSON shape. An empty message gives 422, over 2000 characters gives 413, a failed LLM call gives 502.
* CORS allows only two origins. Tests replace the LLM with dependency_overrides.