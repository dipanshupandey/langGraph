import os
from ddgs import DDGS
from langchain_cohere import ChatCohere
from langchain_core.tools import tool
import requests
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub
from dotenv import load_dotenv


load_dotenv()


@tool
def get_weather_data(city: str) -> str:
  """
  This function fetches the current weather data for a given city
  """
  url = "https://api.apilayer.net/weatherstack/current"
  params = {
    "access_key": os.getenv("WEATHERSTACK_API_KEY"),
    "query": city
  }

  response = requests.get(url, params=params)
  return response.json()


@tool
def search_web_query(query: str) -> str:
    """
    This function performs a web search using DuckDuckGo and returns the results.
    """
    results= DDGS().text(query,max_results=3)
    return "\n".join(f"{r['title']}: {r['body']}" for r in results)
llm = ChatCohere()

# Step 2: Pull the ReAct prompt from LangChain Hub
prompt = hub.pull("hwchase17/react")  # pulls the standard ReAct agent prompt
print(prompt)  # print the prompt to see its structure
# Step 3: Create the ReAct agent manually with the pulled prompt
agent = create_react_agent(
    llm=llm,
    tools=[search_web_query, get_weather_data],
    prompt=prompt,
    stop_sequence=["Observation:"],
)

# Step 4: Wrap it with AgentExecutor
agent_executor = AgentExecutor(
    agent=agent,
    tools=[search_web_query, get_weather_data],
    verbose=True,
    max_iterations=5
)

# What is the release date of Dhadak 2?
# What is the current temp of gurgaon
# Identify the birthplace city of Kalpana Chawla (search) and give its current temperature.
# What is the current temp of gurgaon
# Step 5: Invoke
response = agent_executor.invoke({"input": "Identify the birthplace city of Kalpana Chawla (search) and give its current temperature."})
print(response)

print(response['output'])