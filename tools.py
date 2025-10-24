from langchain_community.tools import WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.tools import Tool
from datetime import datetime


def save_to_text(data: str, filename: str = "research_output.txt") -> str:
    """Saves data to a text file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    formatted_text = f"--- Research Output ({timestamp}) ---\n{data}\n\n"

    with open(filename, "a", encoding="utf-8") as f:
        f.write(formatted_text)

    return f"Data saved to {filename}"

save_tool = Tool(
    name="save_to_text_file",
    func = save_to_text,
    description="Saves the provided text data to a text file. Input should be a string."
)

search = DuckDuckGoSearchRun()
search_tool = Tool(
    name = "search",
    func=search.run,
    description="Useful for when you need to look up current information on the web.")

api_wrapper = WikipediaAPIWrapper(top_k_results = 1, doc_content_chars = 100)
wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)
