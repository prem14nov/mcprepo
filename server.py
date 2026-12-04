"""MCP server with Wikipedia and Tavily search tools for agentic workflows."""

import logging
import os
import wikipediaapi
from fastmcp import FastMCP
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from tavily import TavilyClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("research-tools")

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
    logger.info("wikipedia_search called: query=%r sentences=%d", query, sentences)
    page = _wiki.page(query)
    if not page.exists():
        logger.warning("wikipedia_search: no article found for %r", query)
        return f"No Wikipedia article found for '{query}'. Try a different search term."

    summary_sentences = page.summary.split(". ")
    result_sentences = summary_sentences[:sentences]
    summary = ". ".join(result_sentences)
    if not summary.endswith("."):
        summary += "."

    logger.info("wikipedia_search: returning %d sentence(s) for %r", len(result_sentences), page.title)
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
    logger.info("tavily_search called: query=%r max_results=%d depth=%s", query, max_results, search_depth)
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        logger.error("tavily_search: TAVILY_API_KEY is not set")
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
    logger.info("tavily_search: received %d result(s) for %r", len(results), query)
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
    return """# AgentCore Gateway Configuration

## MCP Server Details
- **Server name:** research-tools
- **Transport:** stdio (default) or SSE

## Environment Variables Required
| Variable | Description |
|---|---|
| `TAVILY_API_KEY` | API key from https://tavily.com |

## AgentCore Gateway Setup

### Register the MCP server with AgentCore Gateway (stdio transport):
```json
{
  "mcpServers": {
    "research-tools": {
      "command": "python",
      "args": ["server.py"],
      "env": {
        "TAVILY_API_KEY": "<your-tavily-api-key>"
      }
    }
  }
}
```

### For SSE transport (recommended for AgentCore Runtime):
```bash
python server.py --transport sse --port 8080
```

Then register the SSE endpoint in AgentCore Gateway:
```json
{
  "mcpServers": {
    "research-tools": {
      "url": "http://localhost:8080/sse"
    }
  }
}
```

## Available Tools (exposed to agents)
- `wikipedia_search` — encyclopedic knowledge lookup
- `tavily_search` — real-time web search

## Available Resources (exposed to agents)
- `info://tools` — tool usage guide
- `config://agentcore` — this configuration reference
"""


# ---------------------------------------------------------------------------
# Health check endpoint (required for ALB target group health checks)
# ---------------------------------------------------------------------------

async def _health(request: Request) -> JSONResponse:
    return JSONResponse({"status": "ok"})


_mcp_app = mcp.http_app()

app = Starlette(
    lifespan=_mcp_app.router.lifespan_context,
    routes=[
        Route("/health", _health),
        Mount("/", _mcp_app),
    ],
)


if __name__ == "__main__":
    import uvicorn
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    logger.info("Starting MCP server on %s:%d", args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port)
