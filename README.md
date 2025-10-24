# Research Agent

An AI-powered research assistant built with LangChain and Anthropic Claude that can search the web, query Wikipedia, and generate structured research reports.

## Features

- **Multi-tool Research**: Combines web search, Wikipedia queries, and file saving
- **Structured Output**: Returns research results in a consistent JSON format
- **LLM Integration**: Supports both OpenAI GPT and Anthropic Claude models
- **ReAct Agent**: Uses the ReAct (Reasoning + Acting) pattern for intelligent tool selection

## Setup

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd ResearchAgent
   ```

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
