# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

**Development setup:**
```bash
uv sync --dev  # Install dependencies including dev tools
```

**Running the application:**
```bash
python app.py  # Run the multi-agent synopsis refinement
```

**Testing:**
```bash
pytest  # Run all tests
pytest tests/test_app.py  # Run specific test file
pytest -v  # Run tests with verbose output
```

**Code quality:**
```bash
ruff check  # Lint code
ruff format  # Format code
mypy .  # Type checking
```

## Architecture

This is a **multi-agent synopsis refinement system** built with pydantic-ai. The core architecture consists of:

**Main Components:**
- `SynopsisState`: Dataclass tracking the synopsis text and turn counter
- Three specialized agents: `academic_agent`, `editorial_agent`, `author_agent`
- `refine_synopsis()`: Async function that orchestrates sequential agent processing

**Agent Flow:**
The system processes text through a pipeline where each agent refines the synopsis in sequence:
1. Academic agent improves academic aspects
2. Editorial agent improves editorial quality  
3. Author agent improves authorial voice

Each agent uses `TestModel` with custom output for predictable testing behavior.

**Key Design Patterns:**
- **Sequential Processing**: Agents process in a fixed order, each building on previous output
- **State Management**: `SynopsisState` tracks both content and processing progress
- **Async Pipeline**: Uses asyncio for agent execution

The application demonstrates pydantic-ai multi-agent coordination for iterative text improvement, with a focus on Japanese science fiction synopsis refinement.