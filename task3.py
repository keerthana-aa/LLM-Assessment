import json
import os
from concurrent.futures import ThreadPoolExecutor

import tiktoken
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
    max_retries=8,  # waits automatically when the free limit is hit
)
TOOL_MODEL = "qwen/qwen3.8-27b"  # supports parallel tool calls
CHAT_MODEL = "openai/gpt-oss-20b"

ORDERS = {"1001": "Shipped", "1002": "Processing"}
CUSTOMERS = {"C1": {"name": "Asha", "city": "Vellore"}}


# ---------- Tools ----------
def get_order_status(order_id):
    if order_id not in ORDERS:
        raise ValueError(f"Order {order_id} not found")
    return {"order_id": order_id, "status": ORDERS[order_id]}


def get_customer(customer_id):
    if customer_id not in CUSTOMERS:
        raise ValueError(f"Customer {customer_id} not found")
    return CUSTOMERS[customer_id]


def calculate_discount(amount, percent):
    numbers = isinstance(amount, (int, float)) and isinstance(percent, (int, float))
    if not numbers or amount <= 0 or not 0 <= percent <= 100:
        raise ValueError("Invalid argument: amount must be > 0 and percent 0 to 100")
    return {"final_price": round(amount - amount * percent / 100, 2)}


FUNCTIONS = {
    "get_order_status": get_order_status,
    "get_customer": get_customer,
    "calculate_discount": calculate_discount,
}


def schema(name, description, properties):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
                "additionalProperties": False,
            },
        },
    }


TOOLS = [
    schema(
        "get_order_status",
        "Get the delivery status of one order by its order ID.",
        {"order_id": {"type": "string", "description": "Order ID, e.g. 1001"}},
    ),
    schema(
        "get_customer",
        "Get a customer's name and city by customer ID.",
        {"customer_id": {"type": "string", "description": "Customer ID, e.g. C1"}},
    ),
    schema(
        "calculate_discount",
        "Calculate the final price after a percentage discount.",
        {
            "amount": {"type": "number", "description": "Original price, above 0"},
            "percent": {"type": "number", "description": "Discount from 0 to 100"},
        },
    ),
]


def run_tool(name, arguments):
    """Errors are returned as results, so the model can recover."""
    if name not in FUNCTIONS:
        return {"error": f"Unknown tool: {name}"}
    try:
        return FUNCTIONS[name](**json.loads(arguments))
    except ValueError as error:
        return {"error": str(error)}
    except TypeError:
        return {"error": "Invalid argument"}


def tool_loop(question, max_rounds=5):
    messages = [{"role": "user", "content": question}]
    for _ in range(max_rounds):
        reply = client.chat.completions.create(
            model=TOOL_MODEL,
            messages=messages,
            tools=TOOLS,
            reasoning_effort="none",
            max_completion_tokens=1000,
        ).choices[0].message
        if not reply.tool_calls:
            return reply.content

        calls = reply.tool_calls
        print("Tool calls in one round:", len(calls))
        messages.append({
            "role": "assistant",
            "content": reply.content or "",
            "tool_calls": [call.model_dump() for call in calls],
        })
        with ThreadPoolExecutor() as pool:  # run independent calls in parallel
            results = list(pool.map(
                lambda c: run_tool(c.function.name, c.function.arguments), calls
            ))
        for call, result in zip(calls, results):
            print(f"  {call.id} | {call.function.name} -> {json.dumps(result)}")
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": json.dumps(result),
            })
    return "Stopped: reached the maximum number of tool rounds."


def test_errors():
    cases = [
        ("unknown order", "get_order_status", '{"order_id": "9999"}'),
        ("invalid argument", "calculate_discount", '{"amount": -5, "percent": 10}'),
        ("unknown tool", "delete_order", "{}"),
        ("broken arguments", "get_customer", "not json"),
    ]
    for label, name, arguments in cases:
        result = run_tool(name, arguments)
        assert "error" in result
        print(f"PASS {label}: {json.dumps(result)}")


# ---------- Memory ----------
ENCODING = tiktoken.get_encoding("o200k_base")
SYSTEM_BUDGET, HISTORY_BUDGET, OUTPUT_BUDGET = 500, 3000, 1000
KEEP_RECENT = 6  # sliding window: last 3 turns stay word for word


def count_tokens(messages):
    return sum(len(ENCODING.encode(m["content"])) + 4 for m in messages)


def llm(messages, max_tokens=OUTPUT_BUDGET):
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        max_completion_tokens=max_tokens,
        reasoning_effort="low",
    )
    return response.choices[0].message.content or ""


class Conversation:
    def __init__(self, system="You are a helpful assistant. Reply in one short line."):
        if count_tokens([{"content": system}]) > SYSTEM_BUDGET:
            raise ValueError("System prompt is over its token budget")
        self.system = {"role": "system", "content": system}
        self.messages = []  # [{role: ..., content: ...}]
        self.summary = ""
        self.full_tokens = 0  # size if nothing was ever summarised

    def history(self):
        if not self.summary:
            return list(self.messages)
        note = {"role": "system", "content": "Earlier facts: " + self.summary}
        return [note] + self.messages

    def add(self, role, content):
        message = {"role": role, "content": content}
        self.messages.append(message)
        self.full_tokens += count_tokens([message])

    def summarise_if_needed(self):
        if count_tokens(self.history()) <= HISTORY_BUDGET:
            return
        older = self.messages[:-KEEP_RECENT]
        text = "\n".join(f"{m['role']}: {m['content']}" for m in older)
        self.summary = llm([{
            "role": "user",
            "content": "Summarise in under 100 words. Keep every name, code, city "
                       f"and number.\nOld summary: {self.summary}\n{text}",
        }])
        self.messages = self.messages[-KEEP_RECENT:]
        print("  (older turns summarised)")

    def ask(self, text):
        self.add("user", text)
        self.summarise_if_needed()
        answer = llm([self.system] + self.history())
        self.add("assistant", answer)
        return answer


def prove_stateless():
    llm([{"role": "user", "content": "My name is Keerthana. Say OK."}])
    print("Without history:", llm([{"role": "user", "content": "What is my name?"}]))
    chat = Conversation()
    chat.ask("My name is Keerthana. Say OK.")
    print("With history:", chat.ask("What is my name?"))


def long_conversation():
    chat = Conversation()
    filler = "The team reviewed the delivery report and found no new issues. " * 25
    chat.ask("Remember this: my order code is ZX-4417 and I live in Vellore.")
    for turn in range(2, 15):
        chat.ask(f"Note {turn}: {filler}")
        print(f"Turn {turn}: sent history {count_tokens(chat.history())} tokens")
    answer = chat.ask("What is my order code and which city do I live in?")
    print(
        f"Turn 15: history {chat.full_tokens} tokens -> "
        f"{count_tokens(chat.history())} after summarising"
    )
    print("Early fact survived:", answer)


if __name__ == "__main__":
    print("--- Parallel tool calls ---")
    print(tool_loop(
        "Do all three at once: status of order 1001, details of customer C1, "
        "and the price of 2000 after 15 percent discount."
    ))
    print("\n--- Error returned to the model ---")
    print(tool_loop("What is the status of order 9999?"))
    print("\n--- 4 error cases ---")
    test_errors()
    print("\n--- LLM is stateless ---")
    prove_stateless()
    print("\n--- 15 turn conversation (takes a few minutes) ---")
    long_conversation()