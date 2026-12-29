from typing import TypedDict
from dotenv import load_dotenv
from langchain_cohere import ChatCohere
from langgraph.graph import END, START, StateGraph

load_dotenv()
model = ChatCohere(model="command-a-03-2025", temperature=0)

class TranslateState(TypedDict):
    text: str          # input
    translation: str   # output

def translate_text(state: TranslateState):
    reply = model.invoke(f"Translate to Hindi. Reply with the translation only:\n{state['text']}")
    return {"translation": reply.content}

sub_builder = StateGraph(TranslateState)
sub_builder.add_node("translate_text", translate_text)
sub_builder.add_edge(START, "translate_text")
sub_builder.add_edge("translate_text", END)
subgraph = sub_builder.compile()

class ParentState(TypedDict):
    question: str
    answer_english: str
    answer_hindi: str

def answer(state: ParentState):
    reply = model.invoke(f"Answer in two short sentences:\n{state['question']}")
    return {"answer_english": reply.content}

def translate(state: ParentState):
    result = subgraph.invoke({"text": state["answer_english"]})   # parent → subgraph
    return {"answer_hindi": result["translation"]}                # subgraph → parent

builder = StateGraph(ParentState)
builder.add_node("answer", answer)
builder.add_node("translate", translate)
builder.add_edge(START, "answer")
builder.add_edge("answer", "translate")
builder.add_edge("translate", END)
graph = builder.compile()

result = graph.invoke({"question": "What is the capital of France?"})
print("English:", result["answer_english"])
print("Hindi:  ", result["answer_hindi"])