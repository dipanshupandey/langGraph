# Learning Agentic AI with LangGraph

This repository holds my notes and practice notebooks while learning how to build agentic AI workflows with [LangGraph](https://langchain-ai.github.io/langgraph/).

It is a personal learning project, not production code.

## Contents

| Notebook | Topic |
| --- | --- |
| `1_BMI_Workflow.ipynb` | First workflow: a `TypedDict` state and a node that calculates BMI |
| `2_Simple_LLM_Workflow.ipynb` | Simple LLM workflow: a node that sends a prompt to a Cohere model and stores the answer in state |
| `3_Prompt_Chaining.ipynb` | Prompt chaining: a 3-step workflow (outline, content, evaluation) where each node's output feeds the next |
| `4_Parallel_simple_workflow.ipynb` | Parallel workflow: three independent cricket-stat nodes (strike rate, boundary %, boundaries per delivery) run in parallel and merge into a summary node |
| `5_Parallel_LLM_workflow.ipynb` | Parallel LLM workflow: an essay is evaluated in parallel for language, depth of analysis, and clarity, using structured output; scores are collected with a reducer and averaged |
| `6_Conditional_Simple_Workflow.ipynb` | Conditional workflow: a node generates random marks, and a routing function sends the graph to a fail, average, or good node based on the score |
| `7_Conditional_LLM_Workflow.ipynb` | Conditional LLM workflow: an LLM classifies a review as positive or negative; positive reviews get a thank-you reply, negative ones are diagnosed (issue type, tone, urgency) with structured output and get a support reply |
| `8_Iterative_LLM_Workflow.ipynb` | Iterative (loop) LLM workflow: one model generates a tweet, a second evaluates it with structured output, and a third rewrites it from the feedback; the loop repeats until the tweet is approved or a maximum iteration count is reached |
| `9_Project_Chatbot.ipynb` | Chatbot project: a LangGraph chatbot using a Cohere model, with conversation memory per `thread_id` (via `MemorySaver`) and a terminal chat loop that streams replies. It also has four tools: web search and a weather API as local tools, and a calculator and a PDF search (RAG) served by my own MCP servers (`mcp-calculator/`, `mcp-rag/`). The model decides whether to answer or call a tool, and the tool results go back to the model, traced in LangSmith |

More notebooks will be added as I progress.

## Setup

```zsh
python3 -m venv myenv
source myenv/bin/activate
pip install langgraph langgraph-checkpoint-sqlite cohere langchain-cohere pydantic python-dotenv jupyter streamlit ddgs mcp langchain-mcp-adapters langchain-community faiss-cpu pypdf
```

Create a `.env` file in the project root with your API key (it is git-ignored, so it is never committed):

```
COHERE_API_KEY=your-key-here
```

Then open a notebook in VS Code or run `jupyter notebook`.

## Chatbot app

`projectChatBot/` turns the chatbot from `9_Project_Chatbot.ipynb` into a small app with a Streamlit UI:

| File | Role |
| --- | --- |
| `projectChatBot/backend.py` | LangGraph chatbot (Cohere model). Chats are saved in a SQLite database (`chatbot.db`) through `SqliteSaver`, and `retrieve_all_threads()` returns the ids of all saved chats. It has no terminal chat; use the Streamlit app. |
| `projectChatBot/frontend.py` | Streamlit chat UI that imports `bot` from `backend.py` and streams replies as they are generated. Each chat has its own `thread_id` (separate memory); a sidebar lists the chats (saved chats are loaded from the database when the app opens), with a "New Chat" button, and clicking a past chat reloads its messages. |

To run the web app, from the project root:

```zsh
streamlit run projectChatBot/frontend.py
```

Chats are saved to `chatbot.db`, so they survive restarts. The file is created in the folder you launch the app from. It contains your conversations, so don't commit it (add it to `.gitignore`). A new chat is saved only after its first message, so an unused chat disappears when the page is refreshed.

## MCP server

MCP (Model Context Protocol) is a standard way to put tools in their own program, so any app that speaks MCP can use them. I built a calculator MCP server and connected it to the chatbot in `9_Project_Chatbot.ipynb`.

| Part | Role |
| --- | --- |
| `mcp-calculator/calculator_server.py` | The server. `FastMCP("calculator")` with one tool, `calculate` (add, subtract, multiply, divide on two numbers), started with `mcp.run(transport="stdio")` |
| `9_Project_Chatbot.ipynb` | The client. `MultiServerMCPClient` (from `langchain-mcp-adapters`) starts the server and `await client.get_tools()` turns its tools into LangChain tools |

I don't start the server myself: with the `stdio` transport, the notebook launches it as a child process and they talk through standard input and output.

What I learned:

- `@mcp.tool()` works like `@tool`: the function name, docstring, and type hints become the tool's name, description, and argument schema, which is all the model sees.
- A stdio server must not `print()`, because standard output carries the protocol messages. Debug output has to go to `logging` or `stderr`.
- A raw MCP client only needs three calls: `initialize`, `list_tools`, and `call_tool`. Testing the server this way, before connecting it to LangGraph, shows the exact schema the model receives.
- The rest of the graph is unchanged. `bind_tools`, `ToolNode`, and `tools_condition` work the same, and `ToolNode` does not care whether a tool is local or from MCP.
- Local and MCP tools can be mixed in one list (`[search_web, get_weather] + mcp_tools`). Two tools with the same name would clash, so the local `calculate` is left out of the list.
- MCP tools from the adapter only have an async version, because calling them means sending a message to another process and waiting. The sync `bot.stream` fails with `StructuredTool does not support sync invocation`, so the chat loop uses `async for ... in bot.astream(...)`. Local sync tools still work in the async loop.
- `for` goes with `bot.stream` and `async for` goes with `bot.astream`. Mixing them gives `'async for' requires an object with __aiter__`.
- Jupyter allows `await` and `async for` directly in a cell, so no extra setup was needed.

### RAG tool as a second MCP server

I then built a RAG (retrieval-augmented generation) tool with FAISS as the vector store, and added it to the same chatbot.

| File | Role |
| --- | --- |
| `mcp-rag/build_index.py` | Run once, by hand: loads a PDF (`PyPDFLoader`), splits it into 1,000-character chunks with 150 overlap, embeds them with `CohereEmbeddings` (`embed-english-v3.0`), and saves a FAISS index to `mcp-rag/faiss_index/` |
| `mcp-rag/rag_server.py` | MCP server with one tool, `search_documents`, which loads the saved index and returns the 4 most relevant passages with page numbers |

Build the index before starting the chatbot (from the project root). It uses the test PDF by default, or a PDF path you pass:

```zsh
python mcp-rag/build_index.py
```

What I learned:

- The tool only retrieves. The chatbot's model reads the returned passages and writes the answer, and it decides when a question needs the document.
- Indexing and searching are separate. The notebook never calls `build_index.py`. It only starts the server, which loads the index from disk.
- `MultiServerMCPClient` can run several servers at once, so one answer can use tools from both (for example, search the PDF, then calculate).
- The server is its own process, so it loads the API key from `.env` itself.
- Questions must be embedded with the same model as the chunks.
- Building again with a new PDF replaces the old index, so it holds one document at a time. It has to be rebuilt by hand when the PDF changes.
- FAISS saves part of the index as a pickle file, so `load_local` needs `allow_dangerous_deserialization=True`. Only load an index you built yourself.
- The index is git-ignored, because it contains the text of the PDF.

## LangSmith

`langsmith-masterclass/1_simple_llm_call.py` is a simple chain (prompt → model → string parser) that uses a Cohere model, with every run traced in LangSmith.

What I learned:

- A chain is built with the `|` operator (`prompt | model | parser`): the prompt fills its placeholders, the model answers, and the parser turns the reply into a plain string. `chain.invoke({...})` runs it.
- `ChatPromptTemplate` (separate system and human messages) is different from `PromptTemplate` (one block of text). A system message only reaches the model if it is part of the template, and extra input keys are silently ignored.
- Tracing needs no code changes. Setting `LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, and `LANGCHAIN_PROJECT` in `.env` is enough for each run to appear in LangSmith.
- A trace shows each step's input, output, latency, tokens, and cost. The model step's input showed me that my `system_message` never reached the model, which is how I found the bug.
- Reusing a variable name (`prompt` for both the template and the input values) is confusing. The chain keeps its own reference to the template, but separate names like `inputs` are clearer.

`langsmith-masterclass/2_sequential_chain.py` is a sequential chain with two prompts and two model calls (`prompt1 | model | parser | prompt2 | model | parser`): the first call generates a report on a topic, and the second turns that report into a 5-point summary. I ran it and looked at the trace in LangSmith, where each step appears as its own node.

`langsmith-masterclass/3_rag_v1.py` is a RAG (retrieval-augmented generation) pipeline over a PDF, with the run traced in LangSmith:

- `PyPDFLoader` loads the PDF (one document per page), and LangChain's `RecursiveCharacterTextSplitter` (`langchain_text_splitters`) cuts it into 1,000-character chunks with a 150-character overlap.
- `CohereEmbeddings` (`embed-english-v3.0`) turns each chunk into a vector, and a FAISS index stores the vectors in memory. A retriever returns the 4 chunks closest to a question.
- The chain is `RunnableParallel` (the retriever plus `RunnableLambda(format_docs)` builds `context`, `RunnablePassthrough` keeps `question`) → `ChatPromptTemplate` → `ChatCohere` (`command-a-03-2025`, temperature 0) → `StrOutputParser`. The prompt tells the model to answer only from the context.
- I tested it on a small generated 4-page PDF about a fictional island, so a correct answer shows the answer came from the document. Questions that need facts from two pages also worked.
- In LangSmith, the trace of a question shows the retriever's chunks and the final prompt sent to the model.
- A large PDF (a 441-page book) hit the Cohere trial key's rate limit while embedding, so I used the small PDF for testing.

`langsmith-masterclass/3_rag_v2.py` is the same RAG pipeline, but with the setup steps traced too using `@traceable` from `langsmith`:

- In v1, only the chain was traced. The load, split, and embed steps ran as plain functions, so they did not show up in LangSmith.
- Putting `@traceable(name="...")` on a function makes each call to it a run in LangSmith, with its inputs and outputs. I wrapped `load_pdf`, `split_documents`, and `build_vectorstore`, and a `setup_pipeline` function that calls the three, so they appear as one parent run with the steps nested inside.
- The `name` argument sets the run's label, so runs are easy to find instead of showing a generic function name.
- The query is traced as before by passing `config={"run_name": "pdf_rag_query"}` to `chain.invoke(...)`, which gives that run a readable name.
- `@traceable` works on any Python function, not only LangChain components, so a whole pipeline can be traced end to end.

`langsmith-masterclass/3_rag_v3.py` traces the whole flow (load, split, embed, and query) under one root run:

- In v2, the setup and the query were two separate top-level runs. In v3, one function, `setup_pipeline_and_query`, is decorated with `@traceable(name="pdf_rag_full_run")` and does both the setup and the question, so it becomes the root run.
- Everything called inside it nests under that root: `setup_pipeline` (with `load_pdf`, `split_documents`, and `build_vectorstore` inside it) and the LangChain chain, which is named with `run_name` in its `config`.
- `tags=["setup"]` on `setup_pipeline` adds a tag to that run, which helps with filtering runs in LangSmith.
- One question gives one entry in LangSmith with every step inside it, instead of separate entries to piece together.

`langsmith-masterclass/4_agent.py` is a ReAct agent: instead of fixed steps, the model decides which tool to call, reads the result, and repeats until it can answer. It has two tools, `get_weather_data` (Weatherstack API) and `search_web_query` (DuckDuckGo search through `ddgs`), and it runs through `create_react_agent` and `AgentExecutor`.

What I learned about the agent flow:

- `@tool` turns a Python function into a tool. The model chooses tools from the function name and docstring, so the docstring matters.
- The ReAct prompt is pulled with `hub.pull("hwchase17/react")`. It gives the model a fixed format (`Thought`, `Action`, `Action Input`, `Observation`) and has placeholders for the tools, the question, and the earlier steps (`agent_scratchpad`).
- The model only writes text. `AgentExecutor` reads the `Action` and `Action Input` lines, runs the real function, and writes the `Observation` itself. Then it calls the model again, until there is a `Final Answer`.
- A stop sequence (`stop_sequence=["Observation:"]`) tells the model to stop before it writes the `Observation`, so it cannot make up a tool result.
- `max_iterations=5` caps the loop. "Agent stopped due to iteration limit" meant every round was failing.

How I debugged it, using the run output and the trace in LangSmith, where each round's model output and each tool's input and output are visible:

- **Every tool got a stray letter.** The `Action Input` showed `GurgaonO` instead of `Gurgaon`, so both tools received a wrong input. Testing the model directly showed that Cohere leaves the first letter of a `\nObservation` stop sequence behind. Using `["Observation:"]` fixed it.
- **The ready-made DuckDuckGo tool returned nothing,** because it uses an old package. I replaced it with a small `@tool` function that uses `ddgs`. That search is sometimes unreliable, and an error that is not caught inside a tool ends the whole run.
- **The weather tool returned API errors** (`615`, then `101 invalid_access_key`). The key only worked once I subscribed to the Weatherstack API in my APILayer account and called its APILayer endpoint.
- **The API key lives in `.env`,** read with `os.getenv("WEATHERSTACK_API_KEY")`, never in the code.
- **A wrong virtual environment gave an `ImportError` for `create_react_agent`.** The agent classes in this script need the older LangChain 0.3 in the masterclass venv, not the newer one in the root venv.

I also traced the chatbot with tools in `9_Project_Chatbot.ipynb`. Its runs go to their own LangSmith project (`my-agentic-chatbot`, set with `LANGCHAIN_PROJECT` in the root `.env`), so they do not appear in the project of the masterclass scripts. What the traces showed me:

- **The loop is visible.** One question appears as `chatNode`, then `tools`, then `chatNode` again, repeated for each round. A question asking for three cities' temperatures, an average, and a difference took five model rounds, and the three weather calls ran together in one round.
- **A tool error goes back to the model.** The model called `calculate` with `operation: "mean"`, which my `Literal` type does not allow. The tool node returned the validation error as a message, and the model corrected itself in the next round. My docstring only said "Perform basic arithmetic operations", so the model guessed an operation.
- **`invalid_tool_calls` are streaming fragments, not failures.** With `stream_mode="messages"`, `langchain-cohere` sends the JSON arguments in many small pieces. The real calls are intact in `tool_calls`, and the pieces end up in `invalid_tool_calls`. Before I filtered the calls in `chatNode`, the same pieces also made empty tool calls and a `BadRequestError`.
- **The final answer was wrong, and the trace showed why.** The weather tool returns only the `current` part of the response, so the city is not visible. Searching `"Delhi"` gave Delhi, Ontario, Canada (5°C), while `"Delhi, India"` gave Delhi, India. The model also averaged the wrong numbers: with a calculator that takes only two numbers, it added Mumbai and Chennai and divided by 3, which gave 20 instead of about 21.67.
- **Tokens grow every round.** Input tokens went from 148 to about 1,500 over the rounds, because each round resends the whole history, including the long weather responses.

## Human in the loop (HITL)

Human in the loop means the graph pauses and waits for a person before it carries on.

| File | What it does |
| --- | --- |
| `BasicHITL.py` | One node. It asks for permission (yes/no) before the model answers the question |
| `StockHITL.py` | A stock assistant with two tools, `get_stock_price` (Yahoo Finance, unofficial) and `buy_stock`. Looking up a price runs freely, but buying pauses for approval. The purchase is simulated |

Run them from the project root:

```zsh
python BasicHITL.py
python StockHITL.py
```

What I learned:

- `interrupt(question)` pauses the graph, and the question comes back to the program in `result["__interrupt__"]`.
- `bot.invoke(Command(resume=answer), config=config)` continues the run, and `answer` becomes the return value of `interrupt()`.
- A checkpointer and the same `thread_id` are needed, because the paused run is saved under that id.
- On resume the node (or tool) runs again from the top. The `interrupt()` line runs again too, but returns the saved answer instead of pausing.
- With several interrupts, the answers are matched by order, and each resume moves on to the next unanswered one. A `while "__interrupt__" in result:` loop handles them all.
- Because code before `interrupt()` is repeated, the real action (calling the model, placing an order) goes after it.
- An interrupt can sit inside a tool, so only the risky tool asks for approval.

## Subgraphs

A subgraph is a compiled graph that is used inside another graph.

`SubgraphInvoke.py` shows the first way to do it: a node of the parent graph calls the subgraph with `subgraph.invoke(...)`. The parent answers a question in English, and the subgraph translates the answer to Hindi.

```
Parent:    START → answer → translate → END
                               │ subgraph.invoke(...)
Subgraph:            START → translate_text → END
```

Run it from the project root:

```zsh
python SubgraphInvoke.py
```

What I learned:

- A subgraph is built and compiled like any other graph, and can also be invoked on its own.
- This way is useful when the two graphs have different states. The parent's keys (`question`, `answer_english`, `answer_hindi`) and the subgraph's keys (`text`, `translation`) do not overlap.
- The calling node does the mapping: it passes parent data in (`{"text": state["answer_english"]}`) and writes the result back (`result["translation"]` to `answer_hindi`).
- To the parent, the calling node is an ordinary node.

`SubgraphAsNode.py` shows the second way: the compiled subgraph is added as a node itself, with `builder.add_node("translate", subgraph)`.

```
Parent:    START → answer → translate → END
                                │ this node is the subgraph
                             START → translate_text → END
```

Run it from the project root:

```zsh
python SubgraphAsNode.py
```

What I learned:

- No wrapper function or `invoke` call is needed for the subgraph.
- The two graphs pass data through keys with the same name (`answer_english`, `answer_hindi`).
- If the subgraph's key is renamed (e.g. `answer_english` to `text`), the parent's value is not passed in, and reading `state["text"]` fails with a `KeyError`.
- `graph.get_graph(xray=True)` shows the inside of the subgraph in the diagram.

Use the first way when the two graphs have different state keys, and the second when they share them.

## Concepts covered so far

- Defining graph state with `TypedDict`
- Writing nodes as plain Python functions that take and return state
- Building graphs with `StateGraph` and running them with `invoke`
- Calling an LLM (Cohere) from a node using the chat message format
- Loading API keys from a `.env` file instead of hardcoding them
- Handling reasoning-model responses by extracting only the text item from the content list
- Prompt chaining: connecting nodes in sequence with `add_edge`, using `START` and `END`
- Rendering LLM output in notebooks with `IPython.display.Markdown`
- Parallel workflows: fanning out from `START` to several nodes and merging them into one node
- Returning partial state updates (e.g. `{'sr': sr}`) so parallel nodes don't write the same key
- How LangGraph runs supersteps: parallel nodes read a state snapshot, and their updates are applied together after all of them finish
- Pydantic models (`BaseModel`, `Field`) for validated data schemas
- Structured output with `model.with_structured_output(Schema)` from LangChain, which returns a typed object instead of free text
- Using `ChatCohere` (`langchain-cohere`) instead of the raw Cohere SDK, since `with_structured_output` is a LangChain method
- Cohere's structured output does not support numeric constraints like `ge`/`le`, so the allowed range goes in the field description
- Reducers (`Annotated[list[int], operator.add]`) to safely combine values written by parallel nodes
- Conditional workflows: `add_conditional_edges` with a routing function that returns the name of the next node
- Mapping routing-function outputs to node names with a path map, so only one branch runs
- Using an LLM to decide the route: structured output with `Literal` fields (e.g. sentiment, issue type, tone, urgency) feeding a routing function
- Nodes on a skipped branch never run, so their state keys (e.g. `diagnosis` for positive reviews) are missing from the final state
- Extracting plain text from a reasoning model's content list with a small helper (`get_text`)
- Giving the LLM the original input (not just extracted labels) in later prompts so replies stay specific, and not letting it invent actions it can't perform
- Iterative workflows: a conditional edge that routes back to an earlier node (evaluate, optimize, evaluate, ...) to form a loop
- Stopping a loop safely with an iteration counter and a max-iteration limit in state
- Using a different Cohere model per role (generator, evaluator, optimizer) and setting `temperature` per role (high for creative, `0` for evaluation)
- Building prompts with `SystemMessage` and `HumanMessage` from `langchain_core.messages`, and calling models with `.invoke(...)` (models are not called directly)
- Accumulating history across loop passes with reducer fields (`tweetHistory`, `feedBackHistory`)
- Testing a loop by forcing the evaluator to reject for a few rounds, since a lenient evaluator may approve on the first pass
- Chatbot state with `messages: Annotated[list[BaseMessage], add_messages]`, where nodes return new messages as a list and `add_messages` appends them
- Invoking a graph with a dict that matches the state (`{"messages": [HumanMessage(...)]}`), not a raw string
- Conversation memory with a checkpointer (`MemorySaver`) and a `thread_id` in the config: the same `thread_id` continues a conversation, a new one starts fresh
- `MemorySaver` keeps memory only in the running process; a database-backed checkpointer such as `SqliteSaver` persists chats across restarts
- Listing saved chats with `checkpointer.list(None)` and reading each checkpoint's `thread_id`, so the sidebar can show past chats when the app opens
- Structured output returns a Pydantic object, not a message, so it must be converted (e.g. to `AIMessage`) before going into `messages`
- Splitting an app into a LangGraph backend and a Streamlit frontend, with an `if __name__ == "__main__":` guard so importing the backend doesn't start the terminal loop
- Streamlit basics: the script reruns on every interaction, so per-session data (display history, `thread_id`) lives in `st.session_state`; chat UI with `st.chat_message` and `st.chat_input`
- Streaming replies: `bot.stream(..., stream_mode="messages")` yields `(chunk, metadata)` pairs as the model generates text, and `st.write_stream` displays them live and returns the full reply
- Multiple chats in one app: one `thread_id` per chat, a sidebar of chats, and `bot.get_state(config).values["messages"]` to reload a past chat's messages from the checkpointer
- Streamlit button callbacks (`on_click` with `args`) run before the script reruns, which keeps "New Chat" and "switch chat" logic in small functions
- Tools for a LangGraph chatbot: `@tool` turns a Python function into a tool, and `model.bind_tools(tools)` tells the model which tools exist. The model then replies with `tool_calls` (a request with a name and arguments) instead of text, and it does not run anything itself
- `ToolNode(tools)` runs the requested tools and adds the results as `ToolMessage`s. `add_conditional_edges("chatNode", tools_condition)` sends the graph to `tools` when the reply has tool calls and to `END` when it does not, and an edge from `tools` back to `chatNode` closes the loop
- A model can ask for several tools in one reply, and `ToolNode` runs them together
- A tool's name, docstring, and type hints (such as a `Literal`) are all the model knows about it, so a vague docstring leads to invented arguments. Bad arguments come back as an error message, and tools should catch their own errors and return them as text so the model can react instead of the run crashing
- Streaming (`stream_mode="messages"`) with Cohere tool calls can produce empty or fragmented tool calls. Filtering `tool_calls` in the node fixes it, and printing only `chatNode` text (`metadata["langgraph_node"]`) keeps raw tool output off the screen
- After a failed run, the saved history in that `thread_id` can stay broken, so a new `thread_id` is needed. A graph also keeps the node functions it was built with, so the graph cell must be run again after editing a node
- Tracing a LangGraph app in LangSmith needs only environment variables (`LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT`). A separate project per app keeps runs apart
- MCP: a server (here `FastMCP` with `@mcp.tool()`) owns the tools, and a client asks it for its tools and calls them. The `stdio` transport lets the client start the server as a child process
- `langchain-mcp-adapters` (`MultiServerMCPClient`, `get_tools()`) turns MCP tools into normal LangChain tools, so the existing graph (`bind_tools`, `ToolNode`) works unchanged and local and MCP tools can be combined in one list
- MCP tools are async-only, so a graph that uses them is run with `astream` and `async for`, while local sync tools keep working
- Subgraphs: a node can call a compiled graph with `invoke` and map the data itself, or the compiled graph can be added as a node that shares state keys with the parent
