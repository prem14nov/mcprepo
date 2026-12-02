"""MCP server with Wikipedia and Tavily search tools for agentic workflows.

Supports stdio (local) and streamable-http / sse (EC2 + AgentCore Gateway).
Outbound authorization from AgentCore Gateway is validated via API key or
Bearer token middleware before any MCP request is processed.
"""

import argparse
import os
from typing import Callable

import wikipediaapi
from fastmcp import FastMCP
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from tavily import TavilyClient

mcp = FastMCP(
    name="research-tools",
    instructions=(
        "You have access to two research tools: "
        "wikipedia_search for encyclopedic knowledge and "
        "tavily_search for real-time web search. "
        "Use wikipedia_search for established facts and background knowledge. "
        "Use tavily_search for current events, recent data, or anything Wikipedia might not cover."
    ),
)

_wiki = wikipediaapi.Wikipedia(
    user_agent="mcp-research-tools/1.0",
    language="en",
)


# ---------------------------------------------------------------------------
# AgentCore Gateway outbound authorization middleware
# ---------------------------------------------------------------------------

class AgentCoreAuthMiddleware(BaseHTTPMiddleware):
    """Validates inbound requests from AgentCore Gateway.

    AgentCore Gateway sends one of:
      - API key:     x-api-key: <secret>
      - Bearer token: Authorization: Bearer <token>

    Set exactly one of these env vars on the EC2 instance:
      AGENTCORE_API_KEY   — for API key auth
      AGENTCORE_AUTH_TOKEN — for Bearer token auth

    If neither is set, auth is disabled (safe only inside a private VPC).
    """

    def __init__(self, app, api_key: str | None, bearer_token: str | None):
        super().__init__(app)
        self._api_key = api_key
        self._bearer_token = bearer_token
        self._auth_enabled = bool(api_key or bearer_token)

    async def dispatch(self, request: Request, call_next: Callable):
        # Health-check endpoint skips auth
        if request.url.path in ("/health", "/ping"):
            return await call_next(request)

        if not self._auth_enabled:
            return await call_next(request)

        # --- API key check ---
        if self._api_key:
            incoming = request.headers.get("x-api-key", "")
            if incoming == self._api_key:
                return await call_next(request)

        # --- Bearer token check ---
        if self._bearer_token:
            auth_header = request.headers.get("Authorization", "")
            if auth_header == f"Bearer {self._bearer_token}":
                return await call_next(request)

        return JSONResponse(
            {"error": "Unauthorized", "message": "Invalid or missing AgentCore auth credentials"},
            status_code=401,
        )


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@mcp.tool
def wikipedia_search(query: str, sentences: int = 5) -> str:
    """Search Wikipedia and return a summary for the given query.

    Args:
        query: The topic or question to look up on Wikipedia.
        sentences: Number of sentences to return from the summary (default 5).

    Returns:
        A summary of the Wikipedia article, or an error message if not found.
    """
    page = _wiki.page(query)
    if not page.exists():
        return f"No Wikipedia article found for '{query}'. Try a different search term."

    summary_sentences = page.summary.split(". ")
    result_sentences = summary_sentences[:sentences]
    summary = ". ".join(result_sentences)
    if not summary.endswith("."):
        summary += "."

    return f"**{page.title}**\n\n{summary}\n\nSource: {page.fullurl}"


@mcp.tool
def tavily_search(query: str, max_results: int = 5, search_depth: str = "basic") -> str:
    """Search the web using Tavily and return relevant results.

    Args:
        query: The search query.
        max_results: Maximum number of results to return (1-10, default 5).
        search_depth: Either 'basic' (faster) or 'advanced' (more thorough).

    Returns:
        Formatted search results with titles, URLs, and content snippets.
    """
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        return "Error: TAVILY_API_KEY environment variable is not set."

    client = TavilyClient(api_key=api_key)

    max_results = max(1, min(10, max_results))
    if search_depth not in ("basic", "advanced"):
        search_depth = "basic"

    response = client.search(
        query=query,
        max_results=max_results,
        search_depth=search_depth,
        include_answer=True,
    )

    parts = []

    if response.get("answer"):
        parts.append(f"**Direct Answer:** {response['answer']}\n")

    results = response.get("results", [])
    if results:
        parts.append(f"**Top {len(results)} Results:**\n")
        for i, r in enumerate(results, 1):
            title = r.get("title", "No title")
            url = r.get("url", "")
            content = r.get("content", "")[:300]
            score = r.get("score", 0)
            parts.append(f"{i}. **{title}** (relevance: {score:.2f})\n   {url}\n   {content}\n")

    return "\n".join(parts) if parts else "No results found."


# ---------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------


@mcp.resource("info://tools")
def tools_info() -> str:
    """Overview of available tools and when to use them."""
    return """# Research Tools Overview

## wikipedia_search
- **Purpose:** Retrieve encyclopedic summaries from Wikipedia.
- **Best for:** Established facts, historical events, scientific concepts, biographies.
- **Parameters:**
  - `query` (required): Topic or question to search.
  - `sentences` (optional, default 5): How many sentences of summary to return.

## tavily_search
- **Purpose:** Real-time web search powered by Tavily AI.
- **Best for:** Current events, recent data, news, product information, anything time-sensitive.
- **Parameters:**
  - `query` (required): Search query string.
  - `max_results` (optional, default 5): Number of results (1-10).
  - `search_depth` (optional, default "basic"): `"basic"` for speed, `"advanced"` for depth.
- **Requires:** `TAVILY_API_KEY` environment variable.

## Usage Strategy
1. Start with `wikipedia_search` for background and established knowledge.
2. Use `tavily_search` to supplement with current or web-sourced information.
3. Combine both for comprehensive research on any topic.
"""


@mcp.resource("config://agentcore")
def agentcore_config() -> str:
    """AgentCore Gateway configuration reference for this MCP server."""
    return """# AgentCore Gateway + EC2 Configuration

## Transport
Run on EC2 with streamable-http transport:
```bash
python server.py --transport streamable-http --host 0.0.0.0 --port 8080
```

## Environment Variables on EC2
| Variable | Required | Description |
|---|---|---|
| `TAVILY_API_KEY` | Yes | API key from tavily.com |
| `AGENTCORE_API_KEY` | One of these | Secret AgentCore sends as x-api-key header |
| `AGENTCORE_AUTH_TOKEN` | One of these | Secret AgentCore sends as Bearer token |

## AgentCore Gateway — Register MCP Server
In the AgentCore Gateway console / API, register this server with:
- **Endpoint URL:** https://<ec2-domain-or-alb>:8080/mcp
- **Auth type:** API Key or OAuth Bearer
- **Auth value:** matches AGENTCORE_API_KEY or AGENTCORE_AUTH_TOKEN on EC2

## Security Checklist
- [ ] EC2 security group allows inbound 8080 only from AgentCore Gateway IP range
- [ ] TLS terminated at an ALB in front of EC2 (never plain HTTP from internet)
- [ ] AGENTCORE_API_KEY / AGENTCORE_AUTH_TOKEN stored in AWS Secrets Manager,
      injected at startup via EC2 user-data or ECS task definition
- [ ] TAVILY_API_KEY also in Secrets Manager

## Available Tools
- `wikipedia_search` — encyclopedic knowledge lookup
- `tavily_search` — real-time web search

## Available Resources
- `info://tools` — tool usage guide
- `config://agentcore` — this configuration reference
"""


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Research Tools MCP Server")
    parser.add_argument(
        "--transport",
        default="stdio",
        choices=["stdio", "sse", "streamable-http"],
        help="MCP transport (default: stdio)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind host for HTTP transports")
    parser.add_argument("--port", type=int, default=8080, help="Bind port for HTTP transports")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        # Attach AgentCore outbound auth middleware for HTTP transports
        api_key = os.environ.get("AGENTCORE_API_KEY")
        bearer_token = os.environ.get("AGENTCORE_AUTH_TOKEN")

        if not api_key and not bearer_token:
            print(
                "WARNING: Neither AGENTCORE_API_KEY nor AGENTCORE_AUTH_TOKEN is set. "
                "Auth is disabled — only safe inside a private VPC."
            )

        app = mcp.http_app(transport=args.transport)
        app.add_middleware(AgentCoreAuthMiddleware, api_key=api_key, bearer_token=bearer_token)

        import uvicorn
        uvicorn.run(app, host=args.host, port=args.port)
