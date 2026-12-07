# smolagents experiments

Agents built with Hugging Face [smolagents](https://github.com/huggingface/smolagents), running against models served by Ollama's OpenAI-compatible API.

## police_contact_finder.py

Finds a police station's phone numbers, email and address from the web, with a hard cap on agent steps to keep it fast and cheap.

- `ToolCallingAgent` with Google (SerpApi), DuckDuckGo and page-visit tools; no code execution
- Output as JSON (normalised to a fixed schema) or text
- Works with a local Ollama model or a cloud model through the same endpoint

```sh
python police_contact_finder.py "Manickpur Police Station Vasai" --format json --max-steps 3
python police_contact_finder.py --local-model llama3.2 --format text
```

## main.py

A playground with both agent types (`CodeAgent` and `ToolCallingAgent`) and a mix of tools:

- function tools (`@tool`): current time, trip budget, packing list
- class tools (`Tool`): activity recommender, and a BM25 retriever over support articles chunked with LangChain
- web search (DuckDuckGo, plus Google when `SERPAPI_API_KEY` is set) and page visits

## Setup

Needs [Ollama](https://ollama.com) running on `localhost:11434`.

```sh
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # optional keys
python police_contact_finder.py
```
