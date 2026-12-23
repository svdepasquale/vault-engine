"""dream-claude.workflow.js under a stub Workflow runtime (node): an agent that
dies or throws, or a triage answer that points nowhere, must show in the result
and the log, never drop an idea silently or end the run without one."""
from __future__ import annotations
import json, shutil, subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "dream-claude.workflow.js"
NODE = shutil.which("node")

# agent() answers each label with the smallest object its schema requires, throws
# for the dead label, returns null for the `silent` one, and refutes at premises:c1
# when refute is set; `kept` replaces triage's answer; pipeline() runs the gates in
# order and turns a throwing item into null.
HARNESS = r"""
const [script, argsJson, dead, refute, optsJson] = process.argv.slice(1)
const opts = JSON.parse(optsJson), logs = []
const src = require('fs').readFileSync(script, 'utf8').replace(/^export const meta/m, 'const meta')
const idea = { title: 't', kind: 'fix', pages: [], idea: 'i', first_step: 'f', value: 'v',
               premises: [], checked: {} }
const prompts = {}
const agent = async (p, o) => {
  prompts[o.label] = p
  if (o.label === dead) throw new Error('budget exhausted')
  if (o.label === opts.silent) return null
  if (o.label === 'seeds') return { pairs: [{ page_a: 'wiki/a.md', page_b: 'wiki/b.md' }] }
  if (o.label.startsWith('bridge') || ['open-threads', 'recurring-failures', 'simplification', 'reuse'].includes(o.label))
    return { ideas: [idea] }
  if (o.label === 'triage')
    return { kept: opts.kept || [{ id: 'c1', index: 0 }, { id: 'c2', index: 1 }], dropped: [] }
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
  agent, pipeline, parallel, () => {}, m => logs.push(m), JSON.parse(argsJson))
  .then(r => console.log(JSON.stringify({ candidates: r.candidates.length,
    survivors: r.survivors.map(s => s.c.id), refuted: r.refuted, errored: r.errored,
    shortlist: r.shortlist, error: r.error, dropped: r.dropped, generated: r.generated.length, logs, prompts })))
"""

ARGS = {"vault": "/v", "engine": "/e",
        "pairs": [{"page_a": "wiki/a.md", "page_b": "wiki/b.md"}]}


def run(dead, refute="0", opts=None, **extra):
    r = subprocess.run([NODE, "-e", HARNESS, str(SCRIPT), json.dumps({**ARGS, **extra}), dead, refute,
                        json.dumps(opts or {})],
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
@pytest.mark.parametrize("how", ["silent", "throws"])
def test_a_dead_synthesis_is_named_and_the_survivors_come_back(how):
    out = run("synthesis") if how == "throws" else run("none", opts={"silent": "synthesis"})
    assert out["error"] == "synthesis"
    assert out["survivors"] == ["c1", "c2"] and out["shortlist"] is None
    assert "synthesis agent died" in out["logs"][-1] and "resume" in out["logs"][-1]
    assert any("budget exhausted" in m for m in out["logs"]) == (how == "throws")


@pytest.mark.skipif(NODE is None, reason="node not installed")
@pytest.mark.parametrize("how", ["silent", "throws"])
@pytest.mark.parametrize("label, extra, generated", [("seeds", {"pairs": []}, 0), ("triage", {}, 5)])
def test_a_dead_seeds_or_triage_agent_returns_what_there_is(label, extra, generated, how):
    out = run(label, **extra) if how == "throws" else run("none", opts={"silent": label}, **extra)
    assert (out["error"], out["generated"], out["candidates"]) == (label, generated, 0)
    assert f"{label} agent died" in out["logs"][-1]


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_a_run_that_ends_well_or_with_no_survivor_carries_no_error():
    assert "error" not in run("none")
    out = run("value:c2", refute="1")
    assert out["survivors"] == [] and "error" not in out


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_a_kept_idea_with_an_index_that_does_not_exist_lands_in_dropped():
    merged = {"title": "m", "kind": "fix", "pages": [], "idea": "i", "first_step": "f", "value": "v",
              "premises": [], "checked": {}}
    out = run("none", opts={"kept": [{"id": "c1", "index": 0}, {"id": "c2", "index": 99}, {"id": "c3", "index": -1},
                                     {"id": "c4", "index": 99, "merged_idea": merged}]})
    assert out["survivors"] == ["c1", "c4"]          # a merged idea carries its own text
    assert [(d["title"], d["reason"]) for d in out["dropped"]] == [
        ("c2", "triage returned index 99, which does not exist"),
        ("c3", "triage returned index -1, which does not exist")]
    assert any("c2, c3" in m for m in out["logs"])
    assert "triage: 2 kept, 2 dropped (cap 10)" in out["logs"]
    # None left: the run ends there, and still says where they went.
    out = run("none", opts={"kept": [{"id": "c1", "index": 99}]})
    assert out["candidates"] == 0 and [d["title"] for d in out["dropped"]] == ["c1"]


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_shell_reads_stay_under_the_size_that_arrives_as_a_preview():
    # A shell result over about 30,000 characters reaches an agent as a 2 KB preview:
    # the catalog is asked for in parts, and every agent is told what a saved result
    # and a partial Read look like.
    prompts = run("none")["prompts"]
    assert all("Output too large" in p and "PARTIAL view" in p for p in prompts.values())
    simplification = prompts["simplification"]
    assert 'WIKI_VAULT="/v" python3 "/e/scripts/catalog.py" entities`' in simplification
    assert "catalog.py entities sources runbooks" not in simplification


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_two_gates_and_an_idea_that_settles_a_pending_item_is_kept():
    out = run("none", pending=["PENDING-ITEM"])
    gates = [k for k in out["prompts"] if k.endswith(":c1")]
    assert gates == ["premises:c1", "value:c1"] and out["survivors"] == ["c1", "c2"]
    assert "GATE 1 of 2" in out["prompts"]["premises:c1"] and "GATE 2 of 2" in out["prompts"]["value:c1"]
    # What is pending is not proposed again, but its missing piece is, to generators and triage alike.
    for label in ("open-threads", "triage"):
        assert "PENDING-ITEM" in out["prompts"][label]
        assert "settles a pending item" in out["prompts"][label]


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_host_failure_pages_and_extra_modes_reach_the_prompts():
    prompts = run("none", host="You run on box-a; box-b cannot be checked.",
                  failurePages="wiki/entities/box-a.md",
                  extraModes=[{"label": "area", "mode": "area. Read wiki/entities/x.md."}])["prompts"]
    assert all("You run on box-a; box-b cannot be checked." in p for p in prompts.values())
    assert "*-gotchas.md page, and wiki/entities/box-a.md. Find" in prompts["recurring-failures"]
    area = prompts["area"]
    assert "MODE: area. Read wiki/entities/x.md." in area
    assert "Ideas already judged" in area and "Return at most 3 ideas" in area


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_without_the_optional_args_the_prompts_carry_no_gap():
    prompts = run("none")["prompts"]
    assert "area" not in prompts
    assert "*-gotchas.md page. Find" in prompts["recurring-failures"]
    assert not any("undefined" in p for p in prompts.values())
