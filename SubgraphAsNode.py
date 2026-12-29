from typing import TypedDict
from dotenv import load_dotenv
from langchain_cohere import ChatCohere
from langgraph.graph import END, START, StateGraph

load_dotenv()
model = ChatCohere(model="command-a-03-2025", temperature=0)


class ParentState(TypedDict):
    question: str
    answer_english: str
    answer_hindi: str


class TranslateState(TypedDict):
    answer_english: str   # shared with the parent: read
    answer_hindi: str     # shared with the parent: written

def translate_text(state: TranslateState):
    reply = model.invoke(f"Translate to Hindi. Reply with the translation only:\n{state['answer_english']}")
    return {"answer_hindi": reply.content}


sub_builder = StateGraph(TranslateState)
sub_builder.add_node("translate_text", translate_text)
sub_builder.add_edge(START, "translate_text")
sub_builder.add_edge("translate_text", END)
subgraph = sub_builder.compile()

def answer(state: ParentState):
    reply = model.invoke(f"Answer in two short sentences:\n{state['question']}")
    return {"answer_english": reply.content}

builder = StateGraph(ParentState)
builder.add_node("answer", answer)
builder.add_node("translate", subgraph)    # the compiled graph itself is the node
builder.add_edge(START, "answer")
builder.add_edge("answer", "translate")
builder.add_edge("translate", END)
graph = builder.compile()


result = graph.invoke({"question": "What is the capital of France?"})
print("English:", result["answer_english"])
print("Hindi:  ", result["answer_hindi"])

print(graph.get_graph(xray=True).draw_mermaid())  # shows the inside of the subgraph too