from typing import TypedDict, Annotated

from dotenv import load_dotenv
from langchain_cohere import ChatCohere
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

load_dotenv()

model = ChatCohere(model="command-a-03-2025")


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    print("Node Started")
    question = state["messages"][-1].content

    # Pause the graph here and wait for the human.
    # When resumed, interrupt() returns whatever the human sent back.
    decision = interrupt(f"Do you want me to answer: '{question}'? (yes/no)")

    if decision.strip().lower() != "yes":
        return {"messages": [AIMessage(content="Okay, I will not answer that.")]}

    # The model is called only after the human approves
    return {"messages": [model.invoke(state["messages"])]}

graph = StateGraph(ChatState)
graph.add_node("chat", chat_node)
graph.add_edge(START, "chat")
graph.add_edge("chat", END)

# A checkpointer is required: it saves the paused graph so it can continue later
bot = graph.compile(checkpointer=MemorySaver())

config = {"configurable": {"thread_id": "1"}}   # same thread_id = same paused run

question = input("You: ")

# 1st call: runs until interrupt() and then stops
result = bot.invoke({"messages": [HumanMessage(content=question)]}, config=config)

# Show the permission question and read the human's answer
answer = input(result["__interrupt__"][0].value + " ")

# 2nd call: resume the same thread with the human's answer
result = bot.invoke(Command(resume=answer), config=config)

print("AI:", result["messages"][-1].content)