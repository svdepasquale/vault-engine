"""dream-claude.workflow.js under a stub Workflow runtime (node): a gate stage
that throws must leave its candidate in errored, not drop it silently."""
from __future__ import annotations
import json, shutil, subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "dream-claude.workflow.js"
NODE = shutil.which("node")

# agent() answers each label with the smallest object its schema requires, throws
# for the dead label, and refutes at premises:c1 when refute is set; pipeline()
# runs the gates in order and turns a throwing item into null.
HARNESS = r"""
const [script, argsJson, dead, refute] = process.argv.slice(1)
const src = require('fs').readFileSync(script, 'utf8').replace(/^export const meta/m, 'const meta')
const idea = { title: 't', kind: 'fix', pages: [], idea: 'i', first_step: 'f', value: 'v',
               premises: [], checked: {} }
const prompts = {}
const agent = async (p, o) => {
  prompts[o.label] = p
  if (o.label === dead) throw new Error('budget exhausted')
  if (o.label.startsWith('bridge') || ['open-threads', 'recurring-failures', 'simplification', 'reuse'].includes(o.label))
    return { ideas: [idea] }
  if (o.label === 'triage') return { kept: [{ id: 'c1', index: 0 }, { id: 'c2', index: 1 }], dropped: [] }
  if (o.label === 'synthesis') return { ranked: [{ id: 'c1', title: 't', pitch: 'p', first_step: 'f', evidence: 'e', benefit: 'b', cost: 'c' }] }
  if (refute === '1' && o.label === 'premises:c1')
    return { pass: false, reason: 'stale', evidence: [{ path: 'wiki/a.md', quote: 'q' }] }
  return { pass: true, reason: 'ok', evidence: [] }
}
const pipeline = (items, ...stages) => Promise.all(items.map(async (it, i) => {
  let prev = it
  for (const st of stages) { try { prev = await st(prev, it, i) } catch (e) { return null } }
  return prev
}))
const parallel = (th) => Promise.all(th.map(t => t().catch(() => null)))
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor
new AsyncFunction('agent', 'pipeline', 'parallel', 'phase', 'log', 'args', src)(
  agent, pipeline, parallel, () => {}, () => {}, JSON.parse(argsJson))
  .then(r => console.log(JSON.stringify({ candidates: r.candidates.length,
    survivors: r.survivors.map(s => s.c.id), refuted: r.refuted, errored: r.errored,
    shortlist: r.shortlist, prompts })))
"""

ARGS = {"vault": "/v", "engine": "/e",
        "pairs": [{"page_a": "wiki/a.md", "page_b": "wiki/b.md"}]}


def run(dead, refute="0", **extra):
    r = subprocess.run([NODE, "-e", HARNESS, str(SCRIPT), json.dumps({**ARGS, **extra}), dead, refute],
                       capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_throwing_gate_reports_the_candidate_as_errored():
    out = run("value:c2")
    assert out["candidates"] == 2
    assert out["survivors"] == ["c1"]
    assert out["refuted"] == []
    assert [(e["id"], e["gate"]) for e in out["errored"]] == [("c2", "threw")]
    assert out["shortlist"]["ranked"][0]["id"] == "c1"


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_throwing_gate_reports_the_candidate_even_when_another_is_refuted():
    out = run("value:c2", refute="1")
    assert out["survivors"] == []
    assert [(x["id"], x["gate"]) for x in out["refuted"]] == [("c1", "premises")]
    assert [(e["id"], e["gate"]) for e in out["errored"]] == [("c2", "threw")]
    assert out["shortlist"] is None


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_shell_reads_stay_under_the_size_that_arrives_as_a_preview():
    # A shell result over about 30,000 characters reaches an agent as a 2 KB preview:
    # the catalog and the log are asked for in parts, and every agent is told what
    # a saved result and a partial Read look like.
    prompts = run("none")["prompts"]
    assert all("Output too large" in p and "PARTIAL view" in p for p in prompts.values())
    simplification = prompts["simplification"]
    assert 'WIKI_VAULT="/v" python3 "/e/scripts/catalog.py" entities`' in simplification
    assert "catalog.py entities sources runbooks" not in simplification
    novelty = prompts["novelty:c1"]
    assert "log --since='60 days ago'" in novelty and "| grep -i -E" in novelty
    assert "log --oneline" not in novelty


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_host_since_failure_pages_and_extra_modes_reach_the_prompts():
    prompts = run("none", host="You run on box-a; box-b cannot be checked.", since="2026-01-02",
                  failurePages="wiki/entities/box-a.md",
                  extraModes=[{"label": "area", "mode": "area. Read wiki/entities/x.md."}])["prompts"]
    assert all("You run on box-a; box-b cannot be checked." in p for p in prompts.values())
    assert "*-gotchas.md page, and wiki/entities/box-a.md. Find" in prompts["recurring-failures"]
    assert "log --since='2026-01-02'" in prompts["novelty:c1"]
    area = prompts["area"]
    assert "MODE: area. Read wiki/entities/x.md." in area
    assert "Ideas already judged" in area and "Return at most 3 ideas" in area


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_without_the_optional_args_the_prompts_carry_no_gap():
    prompts = run("none")["prompts"]
    assert "area" not in prompts
    assert "*-gotchas.md page. Find" in prompts["recurring-failures"]
    assert not any("undefined" in p for p in prompts.values())
