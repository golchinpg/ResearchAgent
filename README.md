# Research Agent

An AI-powered research assistant built with LangChain, LangGraph, and Anthropic Claude.  
The agent now performs a planning step before conducting research to improve the depth and structure of its responses.

## Features

- **Research Planning (New)**: The agent first generates a research plan that defines objectives, sub-questions, keywords, and suggested tools.
- **Multi-tool Research**: Combines web search, Wikipedia queries, and file saving.
- **Structured Output**: Produces results in a consistent JSON format, including both the research summary and the plan used.
- **ReAct Agent**: Uses the Reasoning + Acting (ReAct) pattern to decide when and how to use tools.
- **LLM Integration**: Supports both OpenAI GPT and Anthropic Claude models.

## Setup

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd ResearchAgent


2. **Create a virtual environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On macOS/Linux
   ```

3. **Install dependencies:**
   ```bash
   pip install -r Requirements.txt
   ```

4. **Set up environment variables:**
   Create a `.env` file and add your API keys:
   ```
   ANTHROPIC_API_KEY=your_anthropic_key_here
   OPENAI_API_KEY=your_openai_key_here  # Optional
   ```

## Usage

Run the research agent:

```bash
python main.py
```

## Example Output

```json
{
  "topic": "artificial intelligence",
  "summary": "Artificial intelligence (AI) refers to...",
  "sources": ["https://en.wikipedia.org/wiki/Artificial_intelligence"],
  "tools_used": ["wiki"]
}
```

## Project Structure

- `main.py` - Main application with the research agent
- `tools.py` - Custom tools for web search, Wikipedia, and file operations
- `Requirements.txt` - Python dependencies

## License

MIT License
