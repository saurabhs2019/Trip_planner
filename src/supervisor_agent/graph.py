from typing import TypedDict, Literal, Annotated
from pydantic import BaseModel
from langchain_core.runnables import RunnableConfig
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage
from langchain_aws import ChatBedrockConverse
import boto3
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import AIMessage
from langgraph.graph import END, StateGraph, START
import functools
from flight_agent import graph as flight_agent_graph
from hotel_agent import graph as hotel_agent_graph
from destination_agent import graph as destination_agent_graph
import os

members = ["flight_agent", "hotel_agent", "destination_agent"]
options = ["FINISH"] + members
memory = MemorySaver()

from dotenv import load_dotenv

load_dotenv()

AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_REGION = os.getenv("AWS_REGION")

bedrock_client = boto3.client("bedrock-runtime", region_name=AWS_REGION,
    aws_access_key_id=AWS_ACCESS_KEY_ID,
    aws_secret_access_key=AWS_SECRET_ACCESS_KEY,)

    
llm = ChatBedrockConverse(
    model_id="anthropic.claude-3-5-sonnet-20240620-v1:0",
    client = bedrock_client, 
    temperature=0,
    max_tokens=None,
)

class routeResponse(BaseModel):
    """
    Return next agent name.
    """

    next: Literal[tuple(options)]


prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
        Given the conversation below who should act next
        1. Suggest vacation destination using 'destination_agent'. Get the current location and recommended destination  from 'destination_agent' then to call 'flight_agent'
        2. Don't ask user for any confirmation. Just give flight and hotel options
        3. Use 'flight_agent' to search flights. Send destination city and travel date to flight agent
        4. Once 'flight_agent' has finished call 'hotel_agent' to search hotels. Do not ask user to book flights.
        5. If you have the answer return 'FINISH'
        6. When member has finished the task, and you notice FINISHED in the message then don't repeat same member again
        
        """,
        ),
        ("placeholder", "{messages}"),
    ]
).partial(options=str(options), members=", ".join(members))

supervisor_chain = prompt | llm.with_structured_output(routeResponse)


class State(TypedDict):
    messages: Annotated[list, add_messages]
    next: str | None


def supervisor_agent(state: State):
    result = supervisor_chain.invoke(state)
    output = {
        "next": result.next,
        "messages": [
            HumanMessage(
                content=f"Supervisor decided: {result.next}", name="supervisor"
            )
        ],
    }
    print(f"Supervisor output: {output}")
    return output

from destination_agent.graph import graph as destination_agent_runnable
from flight_agent.graph import graph as flight_agent_runnable
from hotel_agent.graph import graph as hotel_agent_runnable

# A dictionary to easily access the runnable agents
agent_runnables = {
    "destination_agent": destination_agent_runnable,
    "flight_agent": flight_agent_runnable,
    "hotel_agent": hotel_agent_runnable,
}

def agent_node(state, agent, name):
    next_agent_name = state['next']
    
    # Select the correct runnable from the dictionary
    agent = agent_runnables[next_agent_name]

    # Now this will work, because you are calling .invoke() on the compiled graph object
    result = agent.invoke(state)
    print(result["messages"][-1].content[0]["text"])
    return {
        "messages": [
            HumanMessage(content=result["messages"][-1].content[0]["text"], name=name)
        ]
    }


full_workflow = StateGraph(State, config_schema=RunnableConfig)
full_workflow.add_node("supervisor", supervisor_agent)

full_workflow.add_edge(START, "supervisor")

planner_node = functools.partial(
    agent_node, agent=destination_agent_graph, name="destination_agent"
)

flight_node = functools.partial(
    agent_node, agent=flight_agent_graph, name="flight_agent"
)

hotel_node = functools.partial(agent_node, agent=hotel_agent_graph, name="hotel_agent")

full_workflow.add_node("destination_agent", planner_node)
full_workflow.add_node("flight_agent", flight_node)
full_workflow.add_node("hotel_agent", hotel_node)


def process_output(state):
    messages = state["messages"]
    for message in reversed(messages):
        if isinstance(message, AIMessage) and isinstance(message.content, str):
            print(message.content)
            return {
                "messages": [HumanMessage(content=message.content, name="hotel_agent")]
            }
    return None


# full_workflow.add_node("process_output", process_output)
full_workflow.add_edge("destination_agent", "supervisor")
full_workflow.add_edge("flight_agent", "supervisor")
full_workflow.add_edge("hotel_agent", "supervisor")
# full_workflow.add_edge("process_output", "supervisor")

conditional_map = {k: k for k in members}
conditional_map["FINISH"] = END
full_workflow.add_conditional_edges("supervisor", lambda x: x["next"], conditional_map)

graph = full_workflow.compile(
)

graph.name = "SupervisorAgentGraph"