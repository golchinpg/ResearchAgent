# main.py
from dotenv import load_dotenv
from typing import List
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent

from tools import search_tool, wiki_tool, save_tool

load_dotenv()

# -------- Schema for final structured output --------
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: List[str]
    tools_used: List[str]

# Pick an LLM. (Either one works; keep one uncommented.)
# llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)   # needs OPENAI_API_KEY
llm = ChatAnthropic(model="claude-3-haiku-20240307", temperature=0)  # needs ANTHROPIC_API_KEY

# Tools available to the agent
tools = [search_tool, wiki_tool, save_tool]

# Keep the agent prompt simple; let the prebuilt ReAct do its job.
agent = create_react_agent(
    llm,
    tools,
    prompt=(
        "You are a meticulous research assistant. "
        "Cite specific URLs when possible. Prefer concise, factual summaries."
    ),
)

def _content_to_text(content) -> str:
    """Normalize message.content into a plain string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        # Content could be a list of parts; join any 'text' fields
        parts = []
        for part in content:
            if isinstance(part, dict) and "text" in part:
                parts.append(part["text"])
            else:
                parts.append(str(part))
        return "\n".join(parts)
    return str(content)

def run():
    query = input("Enter your research topic: ").strip()
    if not query:
        print("Please enter a non-empty topic.")
        return

    # Run the ReAct agent
    result = agent.invoke({"messages": [("human", query)]})

    # Get the final assistant message
    messages = result.get("messages", [])
    if not messages:
        print("No messages returned from the agent:", result)
        return

    final_msg = messages[-1]
    final_text = _content_to_text(getattr(final_msg, "content", ""))

    # Ask the LLM to convert the raw answer into our Pydantic schema.
    # with_structured_output() validates and returns a ResearchResponse object.
    struct_llm = llm.with_structured_output(ResearchResponse)

    # We let the model infer sources and tools_used from the final text.
    # You could also track tool calls explicitly in state, but this is a solid simple start.
    structured: ResearchResponse = struct_llm.invoke(
        f"""
Given the user's topic and the assistant's final answer below, extract:
- topic: the user's topic (short)
- summary: a concise synthesis (5-10 sentences)
- sources: a list of cited URLs or page titles (prefer URLs)
- tools_used: which tools appear to have been used (from: search, wiki, save_to_text_file)

User topic:
{query}

Assistant final answer:
{final_text}
"""
    )

    # Print nicely
    print("\n=== Structured Research Response ===")
    print(structured.model_dump_json(indent=2))

    # Optionally persist to file via the save tool (or leave that to the agent in a follow-up)
    # save_tool.func(structured.model_dump_json())

if __name__ == "__main__":
    run()
