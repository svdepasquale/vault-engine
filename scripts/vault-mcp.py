#!/usr/bin/env python3
"""vault-mcp.py — the vault's read path as an MCP server over stdio.

One interface for any agent that speaks the Model Context Protocol, whatever
its vendor: three read-only tools over the scripts in this folder.

  vault_search   retrieve.py --chunks --compact   (the measured read path)
  vault_read     one page under wiki/, by lines
  vault_catalog  catalog.py

Design:
- Read-only. Writing a page stays what it is without this server: an edit and
  a commit under the vault's own rules. A server-side write check would not
  hold anyway against an agent that also has a shell.
- Nothing resident. Each call runs the same script the command line runs, as a
  child process, so a search through this server returns what `retrieve.py`
  returns, at the same cost, and no model stays loaded between calls.
- Standard library only, one file: registering it is one command per client
  (README.md §MCP server) and there is nothing to install.
- The wire is newline-delimited JSON-RPC 2.0 with the `initialize` handshake
  (protocol revisions 2024-11-05, 2025-06-18, 2025-11-25). No batches. A
  client that first probes a later revision (`server/discover`) gets
  "Method not found" and falls back to `initialize`.

Environment:
  WIKI_VAULT          the vault (default ~/projects/knowledge-vault), as for
                      every script here
  WIKI_MCP_TIMEOUT    seconds a child may take (default 60)
  WIKI_MCP_TRACE      a file that gets one line per incoming message: method,
                      and for `initialize` the client and its protocol version.
                      Never arguments. For checking a new client.

Exit: 0 when stdin closes.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

SERVER_NAME = "vault-engine"
SERVER_VERSION = "0.1.0"
# Newest first: the answer to a client that asks for a revision not listed.
PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2024-11-05")

# The scripts are found beside this file; the vault through WIKI_VAULT.
SCRIPTS_DIR = Path(__file__).resolve().parent
VAULT_ROOT = Path(os.environ.get("WIKI_VAULT") or Path.home() / "projects" / "knowledge-vault").resolve()
WIKI_DIR = VAULT_ROOT / "wiki"

MAX_TOP = 10
DEFAULT_TOP = 3
MAX_QUERY_CHARS = 2000
DEFAULT_LINES = 400
MAX_LINES = 2000
MAX_READ_CHARS = 24000      # one read stays near 6k tokens whatever the page
MAX_ERROR_CHARS = 2000

INSTRUCTIONS = (
    "Read-only access to a markdown knowledge vault. Search first: vault_search, "
    "with the query written in English, and answer from the chunks it returns. "
    "Read a page with vault_read only when its chunk is not enough. "
    "wiki/hot.md is the summary of the current state."
)

TOOLS = [
    {
        "name": "vault_search",
        "description": "Search the vault: BM25 plus an embedding rerank. Write the query in "
                       "English. Returns the best chunks as JSON (page, line, text, score).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for, in English."},
                "top": {"type": "integer", "minimum": 1, "maximum": MAX_TOP,
                        "description": f"Chunks to return (default {DEFAULT_TOP})."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "vault_read",
        "description": "Read a vault page: the `page` path a search returned (wiki/...md) or a "
                       "page name. Returns `limit` lines from `offset`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "page": {"type": "string", "description": "Path under the vault, or a page name."},
                "offset": {"type": "integer", "minimum": 1,
                           "description": "First line, from 1 (default 1). A search result's "
                                          "`line` is inside its chunk: start above it."},
                "limit": {"type": "integer", "minimum": 1, "maximum": MAX_LINES,
                          "description": f"Lines to return (default {DEFAULT_LINES})."},
            },
            "required": ["page"],
        },
    },
    {
        "name": "vault_catalog",
        "description": "List the vault's pages: every page name, or one section (a folder "
                       "under wiki/) with each page's description.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "section": {"type": "string",
                            "description": "A folder under wiki/. Omit for all page names."},
            },
        },
    },
]

# Every tool only reads the vault. A client that asks its user before calling a
# tool without this hint (Codex does) can then call these without a prompt.
for _tool in TOOLS:
    _tool["annotations"] = {"readOnlyHint": True}


class ToolError(Exception):
    """A failure the calling model can read and act on (isError: true)."""


def timeout_seconds():
    try:
        value = float(os.environ.get("WIKI_MCP_TIMEOUT", "60"))
    except ValueError:
        return 60.0
    return value if value > 0 else 60.0


def run_script(name, args, stdin_text=None):
    """Run a sibling script and return its stdout.

    The child never inherits this process's stdin or stdout: stdin carries the
    client's next messages and stdout must hold protocol messages only. It leads
    its own session, so that a timeout, or this server being stopped, kills the
    embedder it started too (recall.py's reason: llama-embedding outlives a
    killed retrieve.py).
    """
    cmd = [sys.executable, str(SCRIPTS_DIR / name), *args]
    try:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", start_new_session=True)
    except OSError as e:
        raise ToolError(f"{name} could not start: {e}")
    try:
        out, err = proc.communicate(input=stdin_text or "", timeout=timeout_seconds())
    except BaseException as e:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        if isinstance(e, subprocess.TimeoutExpired):
            raise ToolError(f"{name} did not answer in {timeout_seconds():g} s")
        raise
    if proc.returncode != 0:
        detail = (err or out or "").strip()[-MAX_ERROR_CHARS:]
        raise ToolError(f"{name} exited {proc.returncode}: {detail}")
    return out


def as_int(arguments, key, default, low, high):
    value = arguments.get(key, default)
    # A small model may send 3.0 or "3" where the schema says integer.
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    elif isinstance(value, str) and value.strip().isdecimal():
        value = int(value.strip())
    if isinstance(value, bool) or not isinstance(value, int):
        raise ToolError(f"`{key}` must be an integer")
    if not low <= value <= high:
        raise ToolError(f"`{key}` must be between {low} and {high}")
    return value


def tool_search(arguments):
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ToolError("`query` must be a non-empty string")
    top = as_int(arguments, "top", DEFAULT_TOP, 1, MAX_TOP)
    out = run_script("retrieve.py", ["-", "--top", str(top), "--chunks", "--compact"],
                     stdin_text=query.strip()[:MAX_QUERY_CHARS])
    return out.strip()


def resolve_page(page):
    """The file a `page` argument names, with its vault-relative name.

    Confined to wiki/**.md after resolving: a path that leaves the wiki, by
    `..`, by an absolute path or through a symlink, is answered like a page
    that does not exist.
    """
    wiki = WIKI_DIR.resolve()
    given = Path(page)
    if given.is_absolute():
        tries = [given]
    else:
        tries = [VAULT_ROOT / given, WIKI_DIR / given]
        if given.suffix != ".md":
            tries += [VAULT_ROOT / f"{page}.md", WIKI_DIR / f"{page}.md"]

    def confined(paths):
        out = []
        for p in paths:
            real = p.resolve()
            if real.suffix == ".md" and real.is_file() and real.is_relative_to(wiki) \
                    and real not in out:
                out.append(real)
        return out

    found = confined(tries)
    if not found and not given.is_absolute() and not set(page) & set("/\\*?["):
        # A bare page name: look for it in every folder of the wiki.
        stem = page[:-3] if page.endswith(".md") else page
        found = confined(sorted(wiki.rglob(f"{stem}.md"))) if stem.strip(".") else []
        if len(found) > 1:
            names = ", ".join(f"wiki/{p.relative_to(wiki).as_posix()}" for p in found[:5])
            raise ToolError(f"several pages are named `{page}`: {names}")
    if not found:
        raise ToolError(f"no page `{page}` under wiki/; vault_catalog lists the pages")
    return found[0], f"wiki/{found[0].relative_to(wiki).as_posix()}"


def tool_read(arguments):
    page = arguments.get("page")
    if not isinstance(page, str) or not page.strip() or "\x00" in page:
        raise ToolError("`page` must be a non-empty string")
    offset = as_int(arguments, "offset", 1, 1, 10**9)
    limit = as_int(arguments, "limit", DEFAULT_LINES, 1, MAX_LINES)
    path, name = resolve_page(page.strip())
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as e:
        raise ToolError(f"cannot read the page: {e.strerror or e}")
    total = len(lines)
    if total == 0:
        return f"{name} is empty"
    if offset > total:
        raise ToolError(f"{name} has {total} lines; `offset` {offset} is past the end")
    taken, size, cut = [], 0, 0
    for line in lines[offset - 1:offset - 1 + limit]:
        if taken and size + len(line) + 1 > MAX_READ_CHARS:
            break
        # A single line longer than the cap is cut, so that a read always advances.
        taken.append(line[:MAX_READ_CHARS])
        cut += len(line) > MAX_READ_CHARS
        size += len(taken[-1]) + 1
    last = offset + len(taken) - 1
    head = f"{name} lines {offset}-{last} of {total}"
    if last < total:
        head += f" (more: offset={last + 1})"
    if cut:
        head += f" (a line over {MAX_READ_CHARS} characters is cut there)"
    return head + "\n\n" + "\n".join(taken)


def tool_catalog(arguments):
    section = arguments.get("section")
    if section is None or section == "":
        return run_script("catalog.py", ["--names"]).strip()
    # "(root)": catalog.py's name for the pages directly under wiki/.
    if not isinstance(section, str) or ".." in section \
            or not re.fullmatch(r"\(root\)|[A-Za-z0-9_][A-Za-z0-9_./-]*", section):
        raise ToolError("`section` must be a folder name under wiki/")
    return run_script("catalog.py", [section]).strip()


HANDLERS = {"vault_search": tool_search, "vault_read": tool_read, "vault_catalog": tool_catalog}


def call_tool(params):
    """The result of tools/call, or a (code, message) protocol error."""
    name = params.get("name") if isinstance(params, dict) else None
    handler = HANDLERS.get(name)
    if handler is None:
        return None, (-32602, f"Unknown tool: {name}")
    arguments = params.get("arguments")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return None, (-32602, "`arguments` must be an object")
    try:
        text, failed = handler(arguments), False
    except ToolError as e:
        text, failed = str(e), True
    return {"content": [{"type": "text", "text": text}], "isError": failed}, None


def trace(message):
    path = os.environ.get("WIKI_MCP_TRACE")
    if not path:
        return
    fields = [time.strftime("%Y-%m-%dT%H:%M:%S"), str(message.get("method"))]
    if message.get("method") == "initialize":
        params = message.get("params") if isinstance(message.get("params"), dict) else {}
        client = params.get("clientInfo") if isinstance(params.get("clientInfo"), dict) else {}
        fields += [str(params.get("protocolVersion")), str(client.get("name")),
                   str(client.get("version"))]
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write("\t".join(fields) + "\n")
    except OSError:
        pass


def handle(message):
    """The reply to one message, or None when none is owed."""
    if not isinstance(message, dict):
        # An array is a JSON-RPC batch, which the supported revisions do not have.
        return error(None, -32600, "Invalid request: one JSON-RPC message per line")
    method = message.get("method")
    if not isinstance(method, str):
        # A response to a request this server never sends, or a malformed message.
        return None if ("result" in message or "error" in message) \
            else error(message.get("id"), -32600, "Invalid request")
    trace(message)
    if "id" not in message:
        return None                                   # a notification: never answered
    ident = message["id"]
    params = message.get("params")
    if method == "initialize":
        asked = params.get("protocolVersion") if isinstance(params, dict) else None
        version = asked if asked in PROTOCOL_VERSIONS else PROTOCOL_VERSIONS[0]
        return result(ident, {
            "protocolVersion": version,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            "instructions": INSTRUCTIONS,
        })
    if method == "ping":
        return result(ident, {})
    if method == "tools/list":
        return result(ident, {"tools": TOOLS})
    if method == "tools/call":
        outcome, failure = call_tool(params)
        return error(ident, *failure) if failure else result(ident, outcome)
    return error(ident, -32601, f"Method not found: {method}")


def result(ident, value):
    return {"jsonrpc": "2.0", "id": ident, "result": value}


def error(ident, code, message):
    return {"jsonrpc": "2.0", "id": ident, "error": {"code": code, "message": message}}


def main():
    for sig in (signal.SIGTERM, signal.SIGHUP):        # leave through run_script's clean-up
        signal.signal(sig, lambda number, _frame: sys.exit(128 + number))
    stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
    while True:
        raw = stdin.readline()
        if not raw:
            return 0
        line = raw.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except (ValueError, RecursionError):           # not JSON, a number or a nesting Python refuses
            reply = error(None, -32700, "Parse error")
        else:
            try:
                reply = handle(message)
            except Exception as e:                     # never die on one bad request
                ident = message.get("id") if isinstance(message, dict) else None
                reply = error(ident, -32603, f"Internal error: {type(e).__name__}")
        if reply is None:
            continue
        # json.dumps escapes newlines, so a message is always one line.
        try:
            wire = json.dumps(reply, ensure_ascii=False).encode("utf-8")
        except UnicodeEncodeError:                     # a lone surrogate echoed from the request
            wire = json.dumps(reply).encode("ascii")
        try:
            stdout.write(wire + b"\n")
            stdout.flush()
        except (BrokenPipeError, OSError):
            return 0


if __name__ == "__main__":
    sys.exit(main())
