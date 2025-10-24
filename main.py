# main.py
from dotenv import load_dotenv
from typing import List
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langgraph.prebuilt import create_react_agent

from tools import search_tool, wiki_tool, save_tool

load_dotenv()

# -------- Schema for planning structure--------
class ResearchPlan(BaseModel):
    topic: str
    objectives: List[str] = Field(..., description = "what to accomplish with the research on the topic")
    sub_questions: List[str] = Field(..., description = "specific questions related to the research topic which can guide the investigation")
    keywords: List[str] = Field(..., description = "key terms related to the research topic")
    suggested_tools: List[str] = Field(..., description = "tools that may assist in the research")

# -------- Schema for final structured output --------
class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: List[str]
    tools_used: List[str]
    plan: ResearchPlan | None = None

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

def make_plan(topic: str) -> ResearchPlan:
    """Use the LLM for a tiny structured planning pass before the ReAct agent runs."""
    planner = llm.with_structured_output(ResearchPlan)
    plan: ResearchPlan = planner.invoke(
        f"""Create a practical research plan for the topic below.
Topic: {topic}
Guidelines:
- List 3-5 clear objectives for the research.
- Break the topic into 4-8 sub-questions in logical orders.
- Include 6-15 focused keywords (short phrases ok).
- Suggest which tools (from: search, wiki, save_to_text_file) would be most useful for this research.
Return the plan as a ResearchPlan object."""
    )
    return plan

def run():
    query = input("Enter your research topic: ").strip()
    if not query:
        print("Please enter a non-empty topic.")
        return

    # first, make a research plan (optional)
    plan = make_plan(query)

    planning_context = (
        "\n\nResearch Plan:\n"
        f"Objectives: {', '.join(plan.objectives)}\n"
        f"Sub-questions: {', '.join(plan.sub_questions)}\n"
        f"Keywords: {', '.join(plan.keywords)}\n"
        f"Suggested Tools: {', '.join(plan.suggested_tools)}\n"
    )

    # Run the ReAct agent
    result = agent.invoke({
        "messages": [
            ("system", planning_context),
            ("human", query)
        ]
    })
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
    structured: ResearchResponse = struct_llm.invoke(
    f"""
    Extract a structured result from the assistant's final answer.
    - topic: short
    - summary: 5–10 sentences
    - sources: a list of cited URLs or page titles (prefer URLs)
    - tools_used: which tools appear to have been used (subset of: search, wiki, save_to_text_file)
    Also include the provided research plan as `plan`.

    Assistant final answer:
    {final_text}

    Research plan (JSON-ish):
    topic: {plan.topic}
    objectives: {plan.objectives}
    sub_questions: {plan.sub_questions}
    keywords: {plan.keywords}
    suggested_tools: {plan.suggested_tools}
    """
        )

    # Print nicely
    print("\n=== Structured Research Response ===")
    print(structured.model_dump_json(indent=2))

    # Optionally persist to file via the save tool (or leave that to the agent in a follow-up)
    # save_tool.func(structured.model_dump_json())

if __name__ == "__main__":
    run()
