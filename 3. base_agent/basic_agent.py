import ast
import json
import operator
import os
import sys

from dotenv import load_dotenv
from groq import Groq
from tavily import TavilyClient

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")
tavily_api_key = os.getenv("TAVILY_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found in .env")
if not tavily_api_key:
    raise ValueError("TAVILY_API_KEY not found in .env")

client = Groq(api_key=groq_api_key)
tavily_client = TavilyClient(api_key=tavily_api_key)
MODEL = "openai/gpt-oss-120b"


# ---------------------------------------------------------------- tools
def web_search(query: str) -> str:
    """Search the web with Tavily and return an answer plus supporting sources."""
    result = tavily_client.search(query=query, include_answer=True, max_results=5)
    lines = [f"Answer: {result.get('answer') or 'No direct answer found.'}", "Sources:"]
    for r in result.get("results", []):
        lines.append(f"- {r['title']} ({r['url']}): {r['content'][:300]}")
    return "\n".join(lines)


_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_eval_node(node.operand))
    raise ValueError("Unsupported expression")


def calculate(expression: str) -> float:
    """Safely evaluate a basic math expression like '2*2' and return a number."""
    return _eval_node(ast.parse(expression, mode="eval").body)


TOOL_FUNCTIONS = {
    "web_search": web_search,
    "calculate": calculate,
}

# ---------------------------------------------------------------- tool schemas
tools = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for current or factual information and return an "
                "answer with sources. Use for news, facts, or anything you don't know."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query.",
                    }
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "Evaluate a basic math expression (+, -, *, /, //, %, **, parentheses) "
                "and return the numeric result."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "The math expression, e.g. '2*2' or '(10+5)/3'.",
                    }
                },
                "required": ["expression"],
            },
        },
    },
]


# ---------------------------------------------------------------- agent
def run_agent(user_input: str, max_steps: int = 5) -> str:
    messages = [{"role": "user", "content": user_input}]

    for _ in range(max_steps):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        message = response.choices[0].message

        # No tool requested -> this is the final answer
        if not message.tool_calls:
            return message.content

        messages.append(message)

        for tool_call in message.tool_calls:
            name = tool_call.function.name
            try:
                args = json.loads(tool_call.function.arguments)
                result = TOOL_FUNCTIONS[name](**args)
            except Exception as e:
                result = f"Error: {e}"
            print(f"[tool] {name}({tool_call.function.arguments}) -> {str(result)[:100]}")
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result),
                }
            )

    return "Stopped: too many tool-calling steps."


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # avoid Windows console encoding errors
    query = input("Ask me anything: ")
    print(run_agent(query))
