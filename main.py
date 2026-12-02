from logging import lastResort
from typing import Literal
from langchain_core.messages import AIMessage, ToolMessage
from langgraph import graph
from langgraph.graph import END, START, StateGraph, MessagesState
from chains import revisor, first_responder
from tool_executor import execute_tools

MAX_ITERATIONS = 2


def draft_node(state: MessagesState):
    """Draft the initial response."""
    response = first_responder.invoke({"messages": state["messages"]})
    return {"messages": [response]}


def revise_node(state: MessagesState):
    """Revise the answer based on tool results."""
    response = revisor.invoke({"messages": state["messages"]})
    return {"messages": [response]}


def event_loop(state: MessagesState) -> Literal["execute_tools", "__end__"]:
    tool_messages = sum(
        isinstance(message, ToolMessage) for message in state["messages"]
    )

    last_message = state["messages"][-1]

    print(
        "tool_messages =",
        tool_messages,
        "last_tool_calls =",
        getattr(last_message, "tool_calls", None),
    )

    if tool_messages >= MAX_ITERATIONS:
        return END

    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return END

    return "execute_tools"


builder = StateGraph(MessagesState)
builder.add_node("draft", draft_node)
builder.add_node("execute_tools", execute_tools)
builder.add_node("revise", revise_node)
builder.add_edge(START, "draft")
builder.add_edge("draft", "execute_tools")
builder.add_edge("execute_tools", "revise")
builder.add_conditional_edges("revise", event_loop, ["execute_tools", END])
graph = builder.compile()

print(graph.get_graph().draw_mermaid())


def main():
    print("Hello from reflexion-agent!")
    res = graph.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Write about efficient RAG techniques guaranteed to be cost-effective and reducing model hallucinations.",
                }
            ]
        }
    )
    last_message = res["messages"][-1]
    if isinstance(last_message, AIMessage) and last_message.tool_calls:
        print(last_message.tool_Calls[0]["args"]["answer"])
    print(res)


if __name__ == "__main__":
    main()
