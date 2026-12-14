"""consolidate.workflow.js under a stub Workflow runtime (node).

A dead agent (agent() -> null) must leave an error entry for its unit and keep the
others. The agents read the old pages from files: the prompts name them, and an
answer whose agent did not reach the end of an old file is an error entry too,
before the zero-findings shortcut can pass its draft unrevised."""
from __future__ import annotations
import json, shutil, subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "consolidate.workflow.js"
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="node not installed")

# agent() returns the smallest object its schema requires, or null for the dead
# label; pipeline() runs the stages in order and drops an item that throws.
# old_read is what an agent that read every OLD file to its end would return,
# except for the label in `partial`: one line short, or (with `omit`) without that
# page; `style` picks how the page is named in it, and `percall` adds an earlier
# entry for the first part of each file, as an agent that lists every Read call does.
HARNESS = r"""
const [script, argsJson, optsJson] = process.argv.slice(1)
const A = JSON.parse(argsJson), opts = JSON.parse(optsJson)
const src = require('fs').readFileSync(script, 'utf8').replace(/^export const meta/m, 'const meta')
const calls = [], prompts = {}, logs = []
const named = (p) => opts.style === 'old_file' ? p.old_file : opts.style === 'absolute' ? `${A.vault}/${p.path}` : p.path
const oldRead = (label) => A.units.find(u => u.id === label.split(':')[1]).pages
  .filter(p => !(label === opts.partial && p.path === opts.omit))
  .flatMap(p => {
    const last = { path: named(p), last_line: label === opts.partial && !opts.omit ? p.lines - 1 : p.lines }
    return opts.percall ? [{ path: named(p), last_line: 1 }, last] : [last]
  })
const fill = (s, label) => Object.fromEntries((s.required || []).map(k => {
  const t = s.properties[k].type
  if (k === 'findings') return [k, opts.nofindings ? [] : [{ kind: 'LOST', page: 'p', why: 'w', fix: 'f' }]]
  if (k === 'old_read') return [k, oldRead(label)]
  return [k, t === 'array' ? [] : t === 'integer' ? 0 : `${k}`]
}))
const agent = async (p, o) => {
  calls.push(o.label); prompts[o.label] = p
  if (!p.split("\n").includes("Call the advisor only if stuck after 2+ serious attempts")) process.exitCode = 1
  return o.label === opts.dead ? null : fill(o.schema, o.label)
}
const pipeline = (items, ...stages) => Promise.all(items.map(async (it, i) => {
  let prev = it
  for (const st of stages) { try { prev = await st(prev, it, i) } catch (e) { return null } }
  return prev
}))
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor
new AsyncFunction('agent', 'pipeline', 'phase', 'log', 'args', src)(
  agent, pipeline, () => {}, (m) => logs.push(m), A)
  .then(r => console.log(JSON.stringify({ result: r, calls, prompts, logs })),
        e => { console.error(String(e.message)); process.exit(3) })
"""


def page(path, lines):
    return {"path": path, "kb": 20, "old_file": f"/o/old/{path}", "lines": lines}


ARGS = {"vault": "/v", "base": "b", "out": "/o", "date": "2026-01-01",
        "units": [{"id": "u1", "pages": [page("wiki/a.md", 7311), page("wiki/c.md", 8123)], "notes": ""},
                  {"id": "u2", "pages": [page("wiki/b.md", 9412)], "notes": ""}]}


def run(args=ARGS, **opts):
    return subprocess.run([NODE, "-e", HARNESS, str(SCRIPT), json.dumps(args), json.dumps(opts)],
                          capture_output=True, text=True, check=False)


def ok(args=ARGS, **opts):
    r = run(args, **opts)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.parametrize("stage", ["draft", "verify", "revise"])
def test_dead_agent_keeps_other_units_and_reports_its_own(stage):
    out = ok(dead=f"{stage}:u1")["result"]
    assert [x["unit"] for x in out] == ["u2", "u1"]
    assert "error" not in out[0] and out[0]["findings"] == 1
    assert out[1] == {"unit": "u1", "error": stage}


def test_every_stage_reads_the_old_pages_from_their_files():
    prompts = ok()["prompts"]
    assert sorted(prompts) == ["draft:u1", "draft:u2", "revise:u1", "revise:u2", "verify:u1", "verify:u2"]
    for label, p in prompts.items():
        mine = [x for u in ARGS["units"] if u["id"] == label.split(":")[1] for x in u["pages"]]
        for pg in mine:
            assert pg["old_file"] in p, label
            # The agent says where it stopped; the count it is checked against stays out.
            assert str(pg["lines"]) not in p, label
        assert "through the shell" in p and "PARTIAL view" in p and "Output too large" in p, label
        # The old instruction printed the page through the shell, where a long one is cut.
        for gone in ("Read the vault through git", "read each with `git", "OLD versions: `git"):
            assert gone not in p, label
    # Other pages are still read at the base commit; the pointer the page itself carries stays.
    assert "git -C /v show b:<path>" in prompts["draft:u1"] and "git -C /v show b:<path>" in prompts["verify:u1"]


@pytest.mark.parametrize("stage, later", [("draft", ["verify:u1", "revise:u1"]), ("verify", ["revise:u1"])])
def test_a_partial_read_of_an_old_file_is_an_error_entry(stage, later):
    got = ok(partial=f"{stage}:u1")
    out = got["result"]
    assert [x["unit"] for x in out] == ["u2", "u1"] and "error" not in out[0]
    assert out[1] == {"unit": "u1", "error": f"{stage}-incomplete", "unread": ["wiki/a.md", "wiki/c.md"]}
    assert not set(later) & set(got["calls"])
    assert any("not a resume" in m and "u1" in m for m in got["logs"])
    assert not any("resume to re-run" in m for m in got["logs"])


def test_a_page_missing_from_old_read_counts_as_unread():
    out = ok(partial="verify:u1", omit="wiki/c.md")["result"]
    assert out[1] == {"unit": "u1", "error": "verify-incomplete", "unread": ["wiki/c.md"]}


def test_zero_findings_do_not_pass_a_partial_read():
    got = ok(partial="verify:u1", nofindings=True)
    out = got["result"]
    assert out[1]["error"] == "verify-incomplete"
    assert out[0]["unit"] == "u2" and out[0]["findings"] == 0 and "no findings" in out[0]["notes"]
    assert not [c for c in got["calls"] if c.startswith("revise")]


def test_zero_findings_after_a_complete_read_skip_the_revision():
    got = ok(nofindings=True)
    assert [x.get("error") for x in got["result"]] == [None, None]
    assert all(x["findings"] == 0 and "no findings" in x["notes"] for x in got["result"])
    assert not [c for c in got["calls"] if c.startswith("revise")]


@pytest.mark.parametrize("style", ["old_file", "absolute"])
def test_a_page_named_by_its_file_or_full_path_is_still_matched(style):
    assert [x.get("error") for x in ok(style=style)["result"]] == [None, None]


def test_one_entry_per_read_call_counts_as_far_as_the_furthest():
    assert [x.get("error") for x in ok(percall=True)["result"]] == [None, None]
    cut = ok(percall=True, partial="verify:u1")["result"]
    assert {x["unit"]: x.get("error") for x in cut} == {"u1": "verify-incomplete", "u2": None}


@pytest.mark.parametrize("drop", ["old_file", "lines"])
def test_args_without_the_old_files_stop_before_any_agent(drop):
    args = json.loads(json.dumps(ARGS))
    del args["units"][1]["pages"][0][drop]
    r = run(args)
    assert r.returncode != 0 and r.stdout == ""
    assert "consolidate-units.py" in r.stderr and "u2" in r.stderr
