# Agentic Data Analyzer

A FastAPI-based AI agent for data analysis. It can load datasets, run SQL queries with DuckDB on pandas DataFrames, fetch information via DuckDuckGo, and evaluate user questions with a Python execution sandbox that includes safety checks and cycle-detection to avoid endless loops.

## Table of contents
- Overview
- Features
- Prerequisites
- Installation
- Configuration
- Running the server
- API usage
- Safety & design decisions
- Limitations
- Directory layout
- Contributing
- License

## Overview
This project exposes a REST API to let clients ask questions about datasets. The agent can:
- Load datasets from HuggingFace
- Query data with DuckDB
- Perform targeted web searches
- Execute small Python code snippets in a guarded subprocess with timeouts and safety filters

## Features
- Load datasets from HuggingFace via load_dataset
- Run DuckDB SQL on in-memory pandas DataFrames
- Web search via duckduckgo_search_tool
- Python code execution with safety guards and cycle detection
- API endpoints to analyze user prompts with safety options
- Lightweight heartbeat and basic input validation

## Prerequisites
- Python 3.8+ (or as required by the project)
- Environment variables for optional services:
  - GOOGLE_API_KEY: Google provider API key
  - LOGFIRE_TOKEN: Logfire token for logging integration
- dotenv support for local development

## Installation
1. Create a Python virtual environment
2. Install dependencies (adjust file name if you keep a requirements.txt or pyproject.toml):
   - pip install -r requirements.txt
3. Copy or create a .env file with required environment variables (GOOGLE_API_KEY, LOGFIRE_TOKEN)

Example:
export GOOGLE_API_KEY=your_key
export LOGFIRE_TOKEN=your_token
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

## Configuration
- The app uses dotenv to load environment variables from a .env file.
- Ensure GOOGLE_API_KEY and LOGFIRE_TOKEN are set if you plan to use Google provider or Logfire integration.

## Running the server
uvicorn app:app --host 0.0.0.0 --port 8000 --reload

## API usage
- POST /api
  - Accepts multipart form-data with a file named "questions.txt"
  - Returns a JSON with the analysis result

Payload example (curl)
curl -X POST "http://localhost:8000/api" -F "questions.txt=@path/to/questions.txt"



## Safety and design decisions
- Runtime safety: forbids using dangerous Python constructs and uses a code cycle guard to prevent endless prompt/code generation loops.
- Each code execution runs in a subprocess with a timeout and basic isolation.
- Basic checks are augmented by simple AST checks (to be extended).

## Limitations
- This is a prototype; for production, consider stronger sandboxing (containers) and per-user isolation.

## Directory layout
- app.py: FastAPI application, endpoints, and the AnalystAgent with safety guards
- README.md: this document

## Contributing
- PRs welcome. Please open an issue first for major changes.

## License
- MIT

