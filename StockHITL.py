"""
Human-in-the-loop practice: a stock assistant that asks for your approval before buying.

Flow:
    you -> chat node -> (needs a tool?) -> tools node -> back to chat node
    buy_stock pauses with interrupt() and waits for your "yes" or "no"

The purchase is SIMULATED. No real order is placed and no money is used.

Run:  python StockHITL.py     (type "exit" to quit)
"""
from typing import Annotated, TypedDict

import requests
from dotenv import load_dotenv
from langchain_cohere import ChatCohere
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command, interrupt

load_dotenv()  # loads COHERE_API_KEY

# The last price fetched for each symbol: {"AAPL": (price, currency)}
last_quotes = {}


# ---------- Tools ----------

@tool
def get_stock_price(symbol: str) -> str:
    """Get the latest stock price. Input: the ticker symbol, for example 'AAPL', 'MSFT'
    or 'INFY.NS' (Indian NSE stocks end with .NS)."""
    symbol = symbol.upper().strip()
    try:
        # Yahoo Finance's public chart address (free, unofficial, needs no key)
        response = requests.get(
            f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        data = response.json()["chart"]["result"][0]["meta"]
        price, currency = data["regularMarketPrice"], data["currency"]
    except Exception as e:
        return f"Could not get the price for {symbol}: {e}"

    last_quotes[symbol] = (price, currency)
    return f"{symbol}: {price} {currency}"


@tool
def buy_stock(symbol: str, quantity: int, price: float) -> str:
    """Buy shares of a stock (simulated). Call get_stock_price first, then pass
    the same price here. The user is asked to approve before anything is bought."""
    symbol = symbol.upper().strip()

    # Checks come before the pause, so the user is never asked to approve a bad order
    if quantity <= 0:
        return "Quantity must be at least 1."
    if symbol not in last_quotes:
        return "No price fetched yet. Call get_stock_price first."
    quoted_price, currency = last_quotes[symbol]
    if abs(price - quoted_price) > 0.01 * quoted_price:  # the model must not invent a price
        return f"Price mismatch. The fetched price is {quoted_price}. Use that."

    # PAUSE: the graph stops here until the human answers.
    # On resume this function runs again from the top, so nothing above may change anything.
    decision = interrupt(
        f"Buy {quantity} shares of {symbol} at {price} {currency} "
        f"(total {quantity * price:,.2f} {currency})? (yes/no)"
    )

    if decision.strip().lower() != "yes":
        return "The user did not approve. Nothing was bought."

    # The real action belongs here, AFTER the approval
    return f"SIMULATED order placed: {quantity} shares of {symbol} at {price} {currency}."


tools = [get_stock_price, buy_stock]


# ---------- Graph ----------

class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


model = ChatCohere(model="command-a-03-2025", temperature=0).bind_tools(tools)

SYSTEM = SystemMessage(content=(
    "You are a stock assistant. To buy, first call get_stock_price, wait for the result, "
    "and only then call buy_stock with that price. Do not ask the user to confirm in text: "
    "buy_stock asks for approval itself."
))


def chat_node(state: ChatState):
    # The model either answers, or asks for a tool
    return {"messages": [model.invoke([SYSTEM] + state["messages"])]}


graph = StateGraph(ChatState)
graph.add_node("chat", chat_node)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "chat")
graph.add_conditional_edges("chat", tools_condition)  # tool call -> "tools", otherwise END
graph.add_edge("tools", "chat")

# The checkpointer saves the paused run and also remembers the conversation
bot = graph.compile(checkpointer=MemorySaver())


# ---------- Chat loop ----------

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "stock-1"}}
    while True:
        text = input("\nYou: ").strip()
        if text.lower() in ("exit", "quit"):
            break
        if not text:
            continue

        result = bot.invoke({"messages": [HumanMessage(content=text)]}, config=config)

        # While the graph is paused, ask the human and resume with the answer
        while "__interrupt__" in result:
            answer = input(f"\nAPPROVAL NEEDED: {result['__interrupt__'][0].value} ")
            result = bot.invoke(Command(resume=answer), config=config)

        print("AI:", result["messages"][-1].content)
