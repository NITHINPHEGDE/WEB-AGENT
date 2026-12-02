# Browser AI Agent

An AI-powered browser automation project with a Gradio WebUI for controlling browsers using natural language tasks, multi-provider LLM support, and persistent browser sessions.

## Features

- **Interactive WebUI**: Gradio-based interface for configuring agents, browser settings, and running tasks.
- **Multi-Provider LLM Support**: Works with OpenAI, Anthropic, Google Gemini, DeepSeek (including `deepseek-reasoner`), Groq, Mistral, Ollama, Azure OpenAI, Alibaba Qwen, IBM Watsonx, Moonshot, Unbound, SiliconFlow, and ModelScope.
- **Custom & Persistent Browser Sessions**: Connect to your own browser or keep sessions open between tasks with optional screen recording.
- **Deep Research Agent**: Built-in research workflow tab alongside standard browser agent execution.
- **Docker Support**: Ready-to-use `Dockerfile` and `docker-compose.yml` with VNC viewer support.

## Project Structure

```text
browser-ai-agent/
├── pyproject.toml          # Project metadata and dependencies
├── requirements.txt        # Python requirements
├── src/browser_ai_agent/   # Core package entry point
└── web-ui/                 # Gradio WebUI, agent/browser managers, and Docker config
    ├── webui.py            # WebUI entry point
    ├── src/                # Agent, browser, controller, utils, and UI components
    ├── tests/              # Test suite
    ├── Dockerfile
    └── docker-compose.yml
```

## Quick Start

### 1. Set Up Python Environment

Using `uv` (recommended):

```bash
uv venv --python 3.12
```

Activate the virtual environment:

- **Windows (PowerShell)**:
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux**:
  ```bash
  source .venv/bin/activate
  ```

Install dependencies and Playwright browsers:

```bash
uv pip install -r web-ui/requirements.txt
playwright install chromium
```

### 2. Configure Environment Variables

Copy the example environment file and add your API keys:

```bash
cp web-ui/.env.example web-ui/.env
```

### 3. Run the WebUI

```bash
cd web-ui
python webui.py --ip 127.0.0.1 --port 7788
```

Then open `http://127.0.0.1:7788` in your browser.

## Docker Usage

```bash
cd web-ui
cp .env.example .env
docker compose up --build
```

- **WebUI**: `http://localhost:7788`
- **VNC Viewer**: `http://localhost:6080/vnc.html`
