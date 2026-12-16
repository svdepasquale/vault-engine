"""Pytest suite for scripts/vault-mcp.py: the wire (handshake, errors, one
message per line) and the three read-only tools, on a small synthetic vault
with no embedder."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent.parent / "scripts"
SERVER = SCRIPTS / "vault-mcp.py"

PAGE = """---
name: {name}
description: {description}
type: entity
tags: [test]
---

# {name}

{body}
"""


def env_for(vault, tmp_path, **extra):
    env = {k: v for k, v in os.environ.items()
           if k not in {"WIKI_MCP_TRACE", "WIKI_MCP_TIMEOUT"}}
    # An empty model folder and a dead port for the HTTP backend: retrieval answers
    # in BM25 order, as on a machine with no embedder, whatever the machine running
    # the suite has installed or is serving.
    env.update({"WIKI_VAULT": str(vault), "WIKI_GGUF_DIR": str(tmp_path / "no-models"),
                "WIKI_EMBED_URL": "http://127.0.0.1:9"})
    env.update(extra)
    return env


@pytest.fixture
def vault(tmp_path):
    root = tmp_path / "vault"
    things = root / "wiki" / "things"
    things.mkdir(parents=True)
    (things / "walrus.md").write_text(PAGE.format(
        name="walrus", description="A large animal with tusks.",
        body="\n".join(f"walrus line {i}" for i in range(1, 31))), encoding="utf-8")
    (things / "otter.md").write_text(PAGE.format(
        name="otter", description="A small animal that floats.",
        body="otter body"), encoding="utf-8")
    (root / "wiki" / "hot.md").write_text("# Hot\n\ncurrent state\n", encoding="utf-8")
    (root / "outside.md").write_text("OUTSIDE-THE-WIKI\n", encoding="utf-8")
    (root / "wiki" / "data.json").write_text('{"not": "a page"}', encoding="utf-8")
    (root / "wiki" / "escape.md").symlink_to(root / "outside.md")
    chunks = root / ".vault-meta" / "chunks"
    for addr, page, text in [("c-000001", "wiki/things/walrus.md", "walrus walrus tusks on the ice"),
                             ("c-000002", "wiki/things/otter.md", "otter floats, a walrus watches")]:
        d = chunks / addr
        d.mkdir(parents=True)
        (d / "chunk-000.json").write_text(json.dumps({
            "page_path": page, "page_address": addr, "chunk_index": 0,
            "raw_text": text, "contextualized_text": text}), encoding="utf-8")
    subprocess.run([sys.executable, str(SCRIPTS / "bm25-index.py"), "build"],
                   env=env_for(root, tmp_path), check=True, capture_output=True)
    return root


def talk(vault, tmp_path, *messages, **extra_env):
    """Send the messages, one per line, and return every line the server wrote."""
    lines = "".join((m if isinstance(m, str) else json.dumps(m)) + "\n" for m in messages)
    proc = subprocess.run([sys.executable, str(SERVER)], input=lines, capture_output=True,
                          text=True, env=env_for(vault, tmp_path, **extra_env), timeout=120)
    assert proc.returncode == 0, proc.stderr
    replies = [json.loads(line) for line in proc.stdout.splitlines()]   # stdout: messages only
    assert all(r.get("jsonrpc") == "2.0" for r in replies)
    return replies


def request(ident, method, params=None):
    message = {"jsonrpc": "2.0", "id": ident, "method": method}
    if params is not None:
        message["params"] = params
    return message


def call(ident, name, **arguments):
    return request(ident, "tools/call", {"name": name, "arguments": arguments})


def text_of(reply):
    return reply["result"]["content"][0]["text"]


def initialize(version):
    return request(1, "initialize", {"protocolVersion": version, "capabilities": {},
                                     "clientInfo": {"name": "test", "version": "0"}})


@pytest.mark.parametrize("asked, answered", [
    ("2024-11-05", "2024-11-05"), ("2025-06-18", "2025-06-18"), ("2025-11-25", "2025-11-25"),
    ("2025-03-26", "2025-11-25"),      # the revision with batches is not offered
    ("2099-01-01", "2025-11-25"), (None, "2025-11-25")])
def test_handshake_echoes_a_supported_revision_and_offers_its_newest_otherwise(
        vault, tmp_path, asked, answered):
    (reply,) = talk(vault, tmp_path, initialize(asked))
    result = reply["result"]
    assert result["protocolVersion"] == answered
    assert result["capabilities"] == {"tools": {}}
    assert result["serverInfo"]["name"] == "vault-engine" and result["serverInfo"]["version"]
    assert "English" in result["instructions"]


def test_a_notification_is_never_answered(vault, tmp_path):
    replies = talk(vault, tmp_path, initialize("2025-11-25"),
                   {"jsonrpc": "2.0", "method": "notifications/initialized"},
                   {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 9}},
                   request(2, "ping"))
    assert [r["id"] for r in replies] == [1, 2]
    assert replies[1]["result"] == {}


def test_tools_list_is_three_read_only_tools_in_a_small_payload(vault, tmp_path):
    (reply,) = talk(vault, tmp_path, request(1, "tools/list"))
    tools = reply["result"]["tools"]
    assert [t["name"] for t in tools] == ["vault_search", "vault_read", "vault_catalog"]
    for tool in tools:
        assert tool["description"] and tool["inputSchema"]["type"] == "object"
        # What lets a client that gates tool calls on annotations skip its prompt.
        assert tool["annotations"] == {"readOnlyHint": True}
    assert tools[0]["inputSchema"]["required"] == ["query"]
    # A client pays for this text in every session that loads the server.
    assert len(json.dumps(reply["result"])) < 1500


def test_unknown_methods_and_tools_are_protocol_errors(vault, tmp_path):
    replies = talk(vault, tmp_path, request(1, "resources/list"),
                   call(2, "vault_delete", page="x"),
                   request(3, "tools/call", {"name": "vault_read", "arguments": ["x"]}))
    assert [r["error"]["code"] for r in replies] == [-32601, -32602, -32602]
    assert "vault_delete" in replies[1]["error"]["message"]


def test_a_batch_or_a_broken_line_is_refused_and_the_server_goes_on(vault, tmp_path):
    replies = talk(vault, tmp_path, json.dumps([request(1, "ping")]), "{not json", "",
                   {"jsonrpc": "2.0", "id": 5, "result": {}},        # a stray response
                   request(2, "ping"))
    assert [(r["id"], r.get("error", {}).get("code")) for r in replies] == [
        (None, -32600), (None, -32700), (2, None)]


def test_search_returns_what_retrieve_returns_and_leaves_stdin_alone(vault, tmp_path):
    direct = subprocess.run(
        [sys.executable, str(SCRIPTS / "retrieve.py"), "walrus tusks", "--top", "2",
         "--chunks", "--compact"], env=env_for(vault, tmp_path), check=True,
        capture_output=True, text=True).stdout.strip()
    # Both requests go down the pipe at once: a child that read the server's
    # stdin would swallow the ping.
    replies = talk(vault, tmp_path, call(1, "vault_search", query="walrus tusks", top=2),
                   request(2, "ping"))
    assert [r["id"] for r in replies] == [1, 2]
    assert replies[0]["result"]["isError"] is False
    assert text_of(replies[0]) == direct
    found = json.loads(text_of(replies[0]))
    assert found["candidates"][0]["page"] == "wiki/things/walrus.md"
    assert "cosine:" not in found["strategy"]          # no embedder here, and it says so


def test_search_defaults_to_three_chunks(vault, tmp_path):
    (reply,) = talk(vault, tmp_path, call(1, "vault_search", query="walrus"))
    assert json.loads(text_of(reply))["top_k"] == 3


@pytest.mark.parametrize("top", [1, 1.0, "1", " 1 "])
def test_an_integer_sent_as_a_float_or_a_string_is_still_an_integer(vault, tmp_path, top):
    (reply,) = talk(vault, tmp_path, call(1, "vault_search", query="walrus", top=top))
    assert reply["result"]["isError"] is False and json.loads(text_of(reply))["top_k"] == 1


def test_search_without_an_index_is_a_readable_tool_error(tmp_path):
    empty = tmp_path / "empty"
    (empty / "wiki").mkdir(parents=True)
    (reply,) = talk(empty, tmp_path, call(1, "vault_search", query="anything"))
    assert reply["result"]["isError"] is True
    assert "bm25-index.py build" in text_of(reply)


@pytest.mark.parametrize("arguments", [
    {}, {"query": "  "}, {"query": 7}, {"query": "x", "top": 0}, {"query": "x", "top": 11},
    {"query": "x", "top": "three"}, {"query": "x", "top": 2.5}, {"query": "x", "top": True}])
def test_search_refuses_bad_arguments_as_a_tool_error(vault, tmp_path, arguments):
    (reply,) = talk(vault, tmp_path, request(1, "tools/call",
                                             {"name": "vault_search", "arguments": arguments}))
    assert reply["result"]["isError"] is True


def test_a_child_that_takes_too_long_is_a_tool_error_not_a_hang(vault, tmp_path):
    replies = talk(vault, tmp_path, call(1, "vault_search", query="walrus"), request(2, "ping"),
                   WIKI_MCP_TIMEOUT="0.001")
    assert replies[0]["result"]["isError"] is True and "did not answer" in text_of(replies[0])
    assert replies[1]["result"] == {}


def server_with_a_slow_search(tmp_path):
    """The server beside a retrieve.py that starts a child (as it starts llama-embedding) and hangs."""
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "vault-mcp.py").write_text(SERVER.read_text(encoding="utf-8"), encoding="utf-8")
    pidfile = tmp_path / "embedder.pid"
    (scripts / "retrieve.py").write_text(
        "import os, subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"open({str(pidfile)!r} + '.new', 'w').write(str(p.pid))\n"
        f"os.replace({str(pidfile)!r} + '.new', {str(pidfile)!r})\n"
        "time.sleep(60)\n", encoding="utf-8")
    return [sys.executable, str(scripts / "vault-mcp.py")], pidfile


def assert_gone(pid):
    for _ in range(50):
        stat = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        if not stat or stat.startswith("Z"):          # a zombie has exited: its parent has not collected it
            return
        time.sleep(0.1)
    os.kill(pid, 9)
    pytest.fail("the embedder outlived the server's call")


def test_a_timeout_kills_what_the_script_started_too(vault, tmp_path):
    command, pidfile = server_with_a_slow_search(tmp_path)
    proc = subprocess.run(command, input=json.dumps(call(1, "vault_search", query="walrus")) + "\n",
                          capture_output=True, text=True, timeout=30,
                          env=env_for(vault, tmp_path, WIKI_MCP_TIMEOUT="3"))
    assert "did not answer" in text_of(json.loads(proc.stdout))
    assert_gone(int(pidfile.read_text()))


def test_stopping_the_server_stops_the_search_in_progress(vault, tmp_path):
    command, pidfile = server_with_a_slow_search(tmp_path)
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                          env=env_for(vault, tmp_path)) as server:
        server.stdin.write(json.dumps(call(1, "vault_search", query="walrus")) + "\n")
        server.stdin.flush()
        for _ in range(100):
            if pidfile.exists():
                break
            time.sleep(0.1)
        server.terminate()
        assert server.wait(timeout=10) == 128 + 15
    assert_gone(int(pidfile.read_text()))


def test_a_message_python_cannot_read_or_echo_does_not_end_the_session(vault, tmp_path):
    replies = talk(vault, tmp_path, '{"jsonrpc": "2.0", "id": ' + "9" * 5000 + ', "method": "ping"}',
                   '{"jsonrpc": "2.0", "id": "\\ud800", "method": "ping"}', request(2, "ping"))
    assert replies[0]["error"]["code"] == -32700
    assert replies[1]["result"] == {} and replies[2]["id"] == 2


def test_read_returns_lines_with_where_to_continue(vault, tmp_path):
    replies = talk(vault, tmp_path, call(1, "vault_read", page="wiki/things/walrus.md", limit=3),
                   call(2, "vault_read", page="wiki/things/walrus.md", offset=37, limit=50),
                   call(3, "vault_read", page="wiki/things/walrus.md", offset=999))
    head, _, body = text_of(replies[0]).partition("\n\n")
    assert head == "wiki/things/walrus.md lines 1-3 of 39 (more: offset=4)"
    assert body.splitlines() == ["---", "name: walrus", "description: A large animal with tusks."]
    assert text_of(replies[1]).startswith("wiki/things/walrus.md lines 37-39 of 39\n\n")
    assert text_of(replies[1]).endswith("walrus line 30")
    assert replies[2]["result"]["isError"] is True and "past the end" in text_of(replies[2])


def test_read_finds_a_page_by_name_and_refuses_an_ambiguous_one(vault, tmp_path):
    other = vault / "wiki" / "notes"
    other.mkdir()
    (other / "otter.md").write_text("# another otter\n", encoding="utf-8")
    replies = talk(vault, tmp_path, call(1, "vault_read", page="walrus", limit=1),
                   call(2, "vault_read", page="things/walrus", limit=1),
                   call(3, "vault_read", page="hot.md"),
                   call(4, "vault_read", page="otter"),
                   call(5, "vault_read", page="no-such-page"))
    assert text_of(replies[0]).startswith("wiki/things/walrus.md lines 1-1 of 39")
    assert text_of(replies[1]).startswith("wiki/things/walrus.md lines 1-1 of 39")
    assert "current state" in text_of(replies[2])
    assert replies[3]["result"]["isError"] is True
    assert "wiki/notes/otter.md" in text_of(replies[3]) and "wiki/things/otter.md" in text_of(replies[3])
    assert replies[4]["result"]["isError"] is True and "vault_catalog" in text_of(replies[4])


def test_read_never_leaves_the_wiki(vault, tmp_path):
    pages = ["outside.md", "../outside.md", "wiki/../outside.md", str(vault / "outside.md"),
             "wiki/escape.md", "escape", "wiki/data.json", "data.json", "/etc/hosts",
             "wiki/things", "*", ""]
    replies = talk(vault, tmp_path, *[call(i, "vault_read", page=p) for i, p in enumerate(pages)])
    assert len(replies) == len(pages)
    for page, reply in zip(pages, replies):
        assert reply["result"]["isError"] is True, page
        assert "OUTSIDE-THE-WIKI" not in text_of(reply) and "not a page" not in text_of(reply)
    # A file outside the wiki is answered like one that does not exist.
    absent = talk(vault, tmp_path, call(1, "vault_read", page=str(vault / "no-such-file.md")))
    there = replies[pages.index(str(vault / "outside.md"))]
    assert text_of(absent[0]).split("`")[0] == text_of(there).split("`")[0]


def test_read_says_when_a_page_is_empty(vault, tmp_path):
    (vault / "wiki" / "things" / "blank.md").write_text("", encoding="utf-8")
    (reply,) = talk(vault, tmp_path, call(1, "vault_read", page="blank"))
    assert reply["result"]["isError"] is False and text_of(reply) == "wiki/things/blank.md is empty"


def test_read_cuts_a_line_longer_than_one_answer_and_still_advances(vault, tmp_path):
    (vault / "wiki" / "things" / "long.md").write_text(
        "first\n" + "x" * 60000 + "\nlast\n", encoding="utf-8")
    replies = talk(vault, tmp_path, call(1, "vault_read", page="long"),
                   call(2, "vault_read", page="long", offset=2),
                   call(3, "vault_read", page="long", offset=3))
    assert text_of(replies[0]).startswith("wiki/things/long.md lines 1-1 of 3 (more: offset=2)")
    assert text_of(replies[1]).startswith("wiki/things/long.md lines 2-2 of 3 (more: offset=3)")
    assert len(text_of(replies[1])) < 25000
    assert "is cut there" in text_of(replies[1]).splitlines()[0]
    assert "is cut there" not in text_of(replies[0])
    assert text_of(replies[2]).endswith("last")


def test_catalog_lists_every_name_or_one_section_with_descriptions(vault, tmp_path):
    replies = talk(vault, tmp_path, call(1, "vault_catalog"), call(2, "vault_catalog", section="things"),
                   call(3, "vault_catalog", section="../things"),
                   call(4, "vault_catalog", section=5))
    names = text_of(replies[0])
    assert "walrus" in names and "otter" in names and "tusks" not in names
    assert "A large animal with tusks." in text_of(replies[1])
    assert replies[2]["result"]["isError"] is True and replies[3]["result"]["isError"] is True


def test_catalog_takes_the_root_section_it_lists(vault, tmp_path):
    (vault / "wiki" / "alone.md").write_text(PAGE.format(
        name="alone", description="A page in no folder.", body="x"), encoding="utf-8")
    replies = talk(vault, tmp_path, call(1, "vault_catalog", section="(root)"))
    assert "A page in no folder." in text_of(replies[0])


def test_the_trace_names_methods_and_the_client_never_the_arguments(vault, tmp_path):
    log = tmp_path / "trace.log"
    talk(vault, tmp_path, initialize("2025-11-25"),
         call(2, "vault_search", query="SECRET-QUESTION walrus"), WIKI_MCP_TRACE=str(log))
    written = log.read_text(encoding="utf-8")
    assert "initialize\t2025-11-25\ttest\t0" in written and "tools/call" in written
    assert "SECRET-QUESTION" not in written
