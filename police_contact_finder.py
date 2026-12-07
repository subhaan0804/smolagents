"""
police_contact_finder.py
------------------------
Low-latency smolagents-based agent to fetch contact details of a police station.

Configuration (top of file):
  MAX_SEARCH_STEPS  – hard cap on total agent steps (controls web searches)
  OUTPUT_FORMAT     – "json" | "text"
  STATION_NAME      – the police station to look up (or pass via CLI arg)

Usage:
  python police_contact_finder.py
  python police_contact_finder.py "Manickpur Police Station Vasai Mumbai"
  python police_contact_finder.py "Manickpur Police Station" --format json --max-steps 5
"""

# ── stdlib ───────────────────────────────────────────────────────────────────
import argparse
import json
import os
import time
import textwrap

# ── third-party ──────────────────────────────────────────────────────────────
import dotenv
import requests
from smolagents import (
    ToolCallingAgent,
    DuckDuckGoSearchTool,
    FinalAnswerTool,
    OpenAIModel,
    Tool,
    VisitWebpageTool,
)
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax

dotenv.load_dotenv()
console = Console()

# ════════════════════════════════════════════════════════════════════════════
# ▶  CONFIGURABLE DEFAULTS  (edit these or pass CLI flags)
# ════════════════════════════════════════════════════════════════════════════
MAX_SEARCH_STEPS: int = 2        # max agent steps – fewer = faster / cheaper
OUTPUT_FORMAT: str = "json"      # "json" or "text"
# STATION_NAME: str = "Manickpur Police Station Vasai Mumbai"
STATION_NAME: str = "Virar Police Station"

# Local Ollama model – e.g. "mistral", "llama3.2:3b", "phi4-mini", "qwen2.5:7b"
# Leave empty ("") to use the cloud model via CLOUD_API_KEY instead.
LOCAL_MODEL: str = "mistral-large-3:675b-cloud"     # run: ollama list  to see what you have
# ════════════════════════════════════════════════════════════════════════════


# ── Google search via SerpApi ─────────────────────────────────────────────

class SerpApiGoogleSearchTool(Tool):
    """
    Google Search powered by SerpApi (https://serpapi.com).
    Returns organic result titles, snippets, and URLs.
    Requires SERPAPI_API_KEY in the environment.
    """
    name = "google_search"
    description = (
        "Search Google via SerpApi for real-time results. "
        "Use this to find police station phone numbers, addresses, and emails. "
        "Returns top organic results as structured text."
    )
    inputs = {
        "query": {
            "type": "string",
            "description": "The search query string, e.g. 'Manickpur Police Station Vasai contact number'",
        }
    }
    output_type = "string"

    ENDPOINT = "https://serpapi.com/search.json"

    def forward(self, query: str) -> str:
        api_key = os.getenv("SERPAPI_API_KEY")
        if not api_key:
            return "[google_search] SERPAPI_API_KEY not set – skipping Google search."

        try:
            resp = requests.get(
                self.ENDPOINT,
                params={
                    "q": query,
                    "api_key": api_key,
                    "num": 5,
                    "hl": "en",
                    "gl": "in",          # India results
                },
                timeout=10,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            return f"[google_search] Request failed: {exc}"

        results = data.get("organic_results", [])
        if not results:
            return "[google_search] No organic results found."

        lines = []
        for r in results[:5]:
            lines.append(f"Title: {r.get('title', '')}")
            lines.append(f"URL  : {r.get('link', '')}")
            lines.append(f"Snippet: {r.get('snippet', '')}")
            lines.append("")

        # Also surface the answer box / local pack if present
        if "answer_box" in data:
            ab = data["answer_box"]
            lines.insert(0, f"[Answer Box] {ab.get('answer', ab.get('snippet', ''))}\n")

        return "\n".join(lines)


# ── BraveSearch tool (free tier, 2k queries/month) ────────────────────────

class BraveSearchTool(Tool):
    """
    Brave Search API – privacy-first, independent web index.
    Free tier: 2 000 queries / month.
    Requires BRAVE_SEARCH_API_KEY in the environment.
    Falls back gracefully if key is absent.
    """
    name = "brave_search"
    description = (
        "Search the web with Brave Search (independent index, not Google/Bing). "
        "Good for finding local business listings and government websites. "
        "Returns top results with titles, URLs, and descriptions."
    )
    inputs = {
        "query": {
            "type": "string",
            "description": "Search query string",
        }
    }
    output_type = "string"

    ENDPOINT = "https://api.search.brave.com/res/v1/web/search"

    def forward(self, query: str) -> str:
        api_key = os.getenv("BRAVE_SEARCH_API_KEY")
        if not api_key:
            return "[brave_search] BRAVE_SEARCH_API_KEY not set – skipping Brave search."

        try:
            resp = requests.get(
                self.ENDPOINT,
                headers={
                    "Accept": "application/json",
                    "Accept-Encoding": "gzip",
                    "X-Subscription-Token": api_key,
                },
                params={"q": query, "count": 5, "country": "IN", "lang": "en"},
                timeout=10,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            return f"[brave_search] Request failed: {exc}"

        web_results = data.get("web", {}).get("results", [])
        if not web_results:
            return "[brave_search] No results found."

        lines = []
        for r in web_results[:5]:
            lines.append(f"Title: {r.get('title', '')}")
            lines.append(f"URL  : {r.get('url', '')}")
            lines.append(f"Desc : {r.get('description', '')}")
            lines.append("")
        return "\n".join(lines)


# ── System prompt ─────────────────────────────────────────────────────────

def build_instructions(output_format: str) -> str:
    if output_format == "json":
        fmt_instruction = textwrap.dedent("""\
        OUTPUT INSTRUCTION:
        Call the final_answer tool with the answer argument set to a JSON string.
        The JSON must use EXACTLY these keys (no extras, no nesting):

          station_name   (string)  – official station name
          address        (string)  – full postal address
          phone_numbers  (array)   – ALL phone/landline numbers found
          emails         (array)   – ALL emails found, empty array [] if none
          officer_name   (string)  – officer name + rank, or "N/A"
          officer_phone  (string)  – officer direct mobile, or "N/A"
          hours          (string)  – working hours e.g. "Open 24 hours", or "N/A"
          website        (string)  – official URL, or "N/A"
          source_urls    (array)   – URLs where the data was found

        All string fields MUST be present. Use "N/A" for unknowns.
        Arrays MUST be present. Use [] for unknowns.

        Correct call example (DO NOT output raw JSON — wrap it in final_answer):
        final_answer(answer='{"station_name":"Kasara Police Station","address":"Kasara, Shahapur, Thane 421602","phone_numbers":["02527-246030"],"emails":[],"officer_name":"N/A","officer_phone":"N/A","hours":"Open 24 hours","website":"N/A","source_urls":["https://example.com"]}')
        """)
    else:
        fmt_instruction = textwrap.dedent("""\
        OUTPUT INSTRUCTION:
        Call the final_answer tool. Pass a plain-text string as the answer
        in EXACTLY this format (one field per line):
        Station Name  : <value>
        Address       : <value>
        Phone Numbers : <comma-separated or N/A>
        Emails        : <comma-separated or N/A>
        Officer Name  : <value or N/A>
        Officer Phone : <value or N/A>
        Hours         : <value or N/A>
        Website       : <value or N/A>
        Sources       : <comma-separated URLs>
        """)

    return textwrap.dedent(f"""
    You are a fast, precise research agent that finds Indian police station
    contact details in exactly 2 steps.

    MANDATORY 2-STEP PLAN – follow this exactly, no deviations:
    Step 1 – Call google_search (preferred) or duckduckgo_search with the query:
             "<station name> contact number address email phone"
             Extract ALL data directly from the search snippets.
    Step 2 – Call final_answer with everything you found.
             Do NOT visit any webpage. Do NOT search again.
             Fill unknown fields with "N/A" or [] as appropriate.

    STRICT RULES:
    - You have ONLY 2 steps. Use them: 1 search → 1 final_answer tool call.
    - NEVER call visit_webpage (it wastes your only remaining step).
    - NEVER call a search tool twice.
    - Extract all phone numbers and emails from snippets directly.
    - You MUST call final_answer as a tool – do NOT output raw JSON or text.

    {fmt_instruction}
    """).strip()


# ── Agent factory ─────────────────────────────────────────────────────────

def build_agent(max_steps: int, output_format: str, local_model: str = "") -> ToolCallingAgent:
    # ── Model selection ──────────────────────────────────────────────────────
    # Local Ollama: uses its OpenAI-compatible endpoint at port 11434.
    # Any model you have pulled (e.g. mistral, llama3.2:3b) works here.
    # Cloud: uses CLOUD_API_KEY against the custom base URL.
    if local_model:
        model = OpenAIModel(
            model_id=local_model,
            api_base="http://localhost:11434/v1",
            api_key="ollama",   # Ollama ignores auth but the client requires a non-empty value
        )
    else:
        model = OpenAIModel(
            model_id="gpt-oss:120b-cloud",
            api_base="http://localhost:11434/v1",
            api_key=os.getenv("CLOUD_API_KEY", "ollama"),
        )

    # ToolCallingAgent: pure tool-dispatch, NO Python code execution sandbox.
    # BraveSearchTool class is kept above for future use (add BRAVE_SEARCH_API_KEY to .env)
    # but is NOT given to the agent — excluded until the API key is available.
    tools = [
        SerpApiGoogleSearchTool(),
        DuckDuckGoSearchTool(),
        # BraveSearchTool(),   ← re-enable once BRAVE_SEARCH_API_KEY is set in .env
        VisitWebpageTool(),
        FinalAnswerTool(),
    ]

    agent = ToolCallingAgent(
        model=model,
        tools=tools,
        max_steps=max_steps,
        verbosity_level=1,
        instructions=build_instructions(output_format),
    )
    return agent


# ── JSON schema normaliser ────────────────────────────────────────────────
# Canonical key order + defaults. This is the ONLY schema ever returned.
_SCHEMA_DEFAULTS: dict = {
    "station_name" : "N/A",
    "address"      : "N/A",
    "phone_numbers": [],
    "emails"       : [],
    "officer_name" : "N/A",
    "officer_phone": "N/A",
    "hours"        : "N/A",
    "website"      : "N/A",
    "source_urls"  : [],
}

# Maps any model-invented key → canonical key
_KEY_ALIASES: dict[str, str] = {
    "name"                : "station_name",
    "station"             : "station_name",
    "ps_name"             : "station_name",
    "phone"               : "phone_numbers",
    "phones"              : "phone_numbers",
    "phone_number"        : "phone_numbers",
    "contact"             : "phone_numbers",
    "contact_numbers"     : "phone_numbers",
    "contact_number"      : "phone_numbers",
    "landline"            : "phone_numbers",
    "email"               : "emails",
    "email_address"       : "emails",
    "email_addresses"     : "emails",
    "mail"                : "emails",
    "officer"             : "officer_name",
    "officer_in_charge"   : "officer_name",
    "incharge"            : "officer_name",
    "pi"                  : "officer_name",
    "senior_inspector"    : "officer_name",
    "inspector"           : "officer_name",
    "officer_mobile"      : "officer_phone",
    "officer_contact"     : "officer_phone",
    "mobile"              : "officer_phone",
    "working_hours"       : "hours",
    "timing"              : "hours",
    "timings"             : "hours",
    "open_hours"          : "hours",
    "url"                 : "website",
    "site"                : "website",
    "web"                 : "website",
    "source_url"          : "source_urls",
    "source"              : "source_urls",
    "sources"             : "source_urls",
    "references"          : "source_urls",
}

def normalize_json(raw: dict) -> dict:
    """Flatten and remap a model-produced dict to the fixed canonical schema."""
    out = dict(_SCHEMA_DEFAULTS)  # start with all defaults

    def _coerce_list(val) -> list:
        """Ensure a value is a list of strings."""
        if isinstance(val, list):
            # flatten one level of nesting (e.g. [["a","b"]] → ["a","b"])
            flat = []
            for item in val:
                if isinstance(item, list):
                    flat.extend(str(i) for i in item)
                elif isinstance(item, dict):
                    flat.extend(str(v) for v in item.values())
                else:
                    flat.append(str(item))
            return [s for s in flat if s and s != "N/A"]
        if isinstance(val, str) and val not in ("N/A", "", "null"):
            return [val]
        return []

    def _coerce_str(val) -> str:
        if isinstance(val, (list, dict)):
            return str(val)
        return str(val) if val not in (None, "null", "") else "N/A"

    # Process every key in what the model returned
    for raw_key, raw_val in raw.items():
        key = _KEY_ALIASES.get(raw_key, raw_key)  # remap alias → canonical
        if key not in out:
            continue  # silently drop unknown keys
        default = _SCHEMA_DEFAULTS[key]
        if isinstance(default, list):
            merged = _coerce_list(raw_val)
            if merged:          # only overwrite if non-empty
                out[key] = merged
        else:
            out[key] = _coerce_str(raw_val)

    return out


# ── Query builder ─────────────────────────────────────────────────────────

def build_query(station_name: str, output_format: str) -> str:
    fmt_note = (
        "Return all contact details as a JSON string."
        if output_format == "json"
        else "Return all contact details as plain text."
    )
    return (
        f"Find ALL contact details of '{station_name}': "
        f"full address, all phone/landline numbers, all email addresses, "
        f"officer name and direct mobile (if listed), working hours, and official website. "
        f"{fmt_note}"
    )


# ── Pretty printer ────────────────────────────────────────────────────────

def print_result(result: str, output_format: str, elapsed: float) -> None:
    console.print()

    # Guard against empty / None result (e.g. agent hit max steps)
    if not result or result.strip() in ("", "None"):
        console.print(
            Panel(
                "[red]Agent returned no result. Try increasing --max-steps or check the model.[/red]",
                title="[bold red]No Output[/bold red]",
                border_style="red",
            )
        )
        return

    if output_format == "json":
        # Try to locate and pretty-print the JSON block inside the response
        try:
            raw = result.strip()
            # Strip markdown code fences if present
            if "```" in raw:
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            # Handle leading/trailing garbage before the first {
            start = raw.find("{")
            end   = raw.rfind("}") + 1
            if start != -1 and end > start:
                raw = raw[start:end]
            parsed = normalize_json(json.loads(raw.strip()))  # canonical schema
            parsed["elapsed_seconds"] = round(elapsed, 2)   # append timing
            pretty = json.dumps(parsed, indent=2, ensure_ascii=False)
            console.print(
                Panel(
                    Syntax(pretty, "json", theme="monokai", line_numbers=False),
                    title="[bold green]Police Station Contact Details[/bold green]",
                    border_style="green",
                )
            )
            return
        except (json.JSONDecodeError, IndexError, ValueError):
            pass  # fall through to raw print

    # Plain-text format: append timing at the bottom
    timed_result = result.rstrip() + f"\nTime          : {round(elapsed, 2)}s"
    console.print(
        Panel(
            timed_result,
            title="[bold cyan]Police Station Contact Details[/bold cyan]",
            border_style="cyan",
        )
    )


# ── CLI ───────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Find contact details of a police station using a smolagents web-search agent.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:
          python police_contact_finder.py
          python police_contact_finder.py "Bandra Police Station Mumbai"
          python police_contact_finder.py "Lalbazar Police HQ Kolkata" --format text --max-steps 4
        """),
    )
    parser.add_argument(
        "station",
        nargs="?",
        default=STATION_NAME,
        help=f"Name of the police station to look up (default: '{STATION_NAME}')",
    )
    parser.add_argument(
        "--format",
        dest="output_format",
        choices=["json", "text"],
        default=OUTPUT_FORMAT,
        help="Output format for contact details (default: json)",
    )
    parser.add_argument(
        "--max-steps",
        dest="max_steps",
        type=int,
        default=MAX_SEARCH_STEPS,
        help=f"Maximum number of agent steps / web searches (default: {MAX_SEARCH_STEPS})",
    )
    parser.add_argument(
        "--local-model",
        dest="local_model",
        default=LOCAL_MODEL,
        metavar="MODEL",
        help="Use a local Ollama model instead of cloud (e.g. mistral, llama3.2:3b, phi4-mini). "
             "Run 'ollama list' to see available models.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose agent output (verbosity_level=2)",
    )
    return parser.parse_args()


# ── Entry point ───────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    console.rule("[bold blue]Police Station Contact Finder[/bold blue]")
    console.print(f"[dim]Station   :[/dim] {args.station}")
    console.print(f"[dim]Max steps :[/dim] {args.max_steps}")
    console.print(f"[dim]Format    :[/dim] {args.output_format}")
    model_label = args.local_model if args.local_model else "cloud (gpt-oss:120b-cloud)"
    console.print(f"[dim]Model     :[/dim] {model_label}")
    console.print()

    agent = build_agent(
        max_steps=args.max_steps,
        output_format=args.output_format,
        local_model=args.local_model,
    )

    if args.verbose:
        agent.verbosity_level = 2

    query = build_query(args.station, args.output_format)
    t0     = time.perf_counter()
    result = agent.run(query)
    elapsed = time.perf_counter() - t0

    console.print(f"\n[dim]Total time: {round(elapsed, 2)}s[/dim]")
    print_result(str(result), args.output_format, elapsed)


if __name__ == "__main__":
    main()
