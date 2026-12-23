from __future__ import annotations
import importlib.util, io, json, sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "wiki-lint.py"


@pytest.fixture
def lint_module(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("wiki_lint", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "VAULT", tmp_path)
    return mod


def write(p: Path, text: str):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def run(mod, monkeypatch) -> list[dict]:
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    mod.main()
    return json.loads(buf.getvalue())["findings"]


PAGE = "---\nname: {n}\ndescription: d\ntype: entity\n---\n{body}\n"


def test_path_style_link_is_not_orphan(lint_module, tmp_path, monkeypatch):
    # Regression 2026-09-26: [[runbooks/x]] resolved for dead-link purposes
    # but did not count as an inbound link, so x was reported as orphan.
    write(tmp_path / "entities/a.md", PAGE.format(n="a", body="see [[runbooks/x]] and [[b]]"))
    write(tmp_path / "entities/b.md", PAGE.format(n="b", body="back to [[a]]"))
    write(tmp_path / "runbooks/x.md", PAGE.format(n="x", body="body"))
    findings = run(lint_module, monkeypatch)
    orphans = {f["path"] for f in findings if f["type"] == "orphan"}
    assert "runbooks/x.md" not in orphans
    assert not [f for f in findings if f["type"] == "dead_link"]


def test_unlinked_page_is_still_orphan(lint_module, tmp_path, monkeypatch):
    write(tmp_path / "entities/a.md", PAGE.format(n="a", body="nothing"))
    write(tmp_path / "runbooks/x.md", PAGE.format(n="x", body="[[a]]"))
    findings = run(lint_module, monkeypatch)
    orphans = {f["path"] for f in findings if f["type"] == "orphan"}
    assert orphans == {"runbooks/x.md"}


def test_wikilink_syntax_inside_code_is_not_a_link(lint_module, tmp_path, monkeypatch):
    # A page that writes about the syntax quotes it in code. Before the fix the
    # quoted `[[x]]` was a dead link, and the bare `[[` opened a match that ran
    # past `#9` and swallowed the real [[b]], leaving b an orphan.
    body = ("the syntax is `[[x]]`, and ``[[y]]`` too; files that contain `[[` need care (#9); see [[b]]\n"
            "```\n[[fenced]]\n```\n")
    write(tmp_path / "entities/a.md", PAGE.format(n="a", body=body))
    write(tmp_path / "entities/b.md", PAGE.format(n="b", body="back to [[a]]"))
    findings = run(lint_module, monkeypatch)
    assert [f for f in findings if f["type"] in ("dead_link", "orphan")] == []


def test_a_real_link_next_to_code_still_counts(lint_module, tmp_path, monkeypatch):
    write(tmp_path / "entities/a.md", PAGE.format(n="a", body="run `x --y` then read [[missing]]"))
    findings = run(lint_module, monkeypatch)
    assert [f["target"] for f in findings if f["type"] == "dead_link"] == ["missing"]


def test_escaped_table_pipe_and_indented_fence(lint_module, tmp_path, monkeypatch):
    # In a table the alias pipe is written `\|`, and a fence inside a list item
    # is indented: neither may turn into a dead link (or orphan b).
    body = ("| page | note |\n|---|---|\n| [[b\\|the b page]] | x |\n\n"
            "- step one:\n\n  ```bash\n  if [[ -f /tmp/x ]]; then echo y; fi\n  ```\n")
    write(tmp_path / "entities/a.md", PAGE.format(n="a", body=body))
    write(tmp_path / "entities/b.md", PAGE.format(n="b", body="back to [[a]]"))
    findings = run(lint_module, monkeypatch)
    assert [f for f in findings if f["type"] in ("dead_link", "orphan")] == []


def graph_page(n: str, typ: str = "entity", fm: str = "") -> str:
    return f"---\nname: {n}\ndescription: d\ntype: {typ}\n{fm}---\nbody\n"


def relation_findings(mod, monkeypatch) -> list[dict]:
    return [f for f in run(mod, monkeypatch) if f["type"].startswith("relation_")]


def test_missing_inverse_between_entities_is_flagged(lint_module, tmp_path, monkeypatch):
    write(tmp_path / "entities/a.md", graph_page("a", fm='relations:\n  hosted_on: "[[b]]"\n'))
    write(tmp_path / "entities/b.md", graph_page("b", fm="relations:\n  hosts:\n"))
    assert relation_findings(lint_module, monkeypatch) == [{
        "type": "relation_missing_inverse", "path": "entities/b.md", "predicate": "hosts",
        "target": "a", "declared_by": "entities/a.md", "declared": "hosted_on",
    }]


@pytest.mark.parametrize("hosts", [
    'hosts: ["[[a]]", "[[c]]"]\n',                      # flow list
    'hosts:\n    - "[[a]]"\n    - "[[c]]"\n',           # block list
    'hosts:\n  - "[[entities/a]]"\n  - "[[c]]"\n',      # path-style, items at key indent
])
def test_declared_inverse_passes(lint_module, tmp_path, monkeypatch, hosts):
    write(tmp_path / "entities/a.md", graph_page("a", fm='relations:\n  hosted_on: "[[b]]"\n'))
    write(tmp_path / "entities/c.md", graph_page("c", fm='relations:\n  hosted_on: "[[entities/b]]"\n'))
    write(tmp_path / "entities/b.md", graph_page("b", fm="relations:\n  " + hosts))
    assert relation_findings(lint_module, monkeypatch) == []


def test_no_inverse_needed_outside_entity_and_source(lint_module, tmp_path, monkeypatch):
    # meta/profile pages carry related:, not relations:, so the edge is one-way.
    write(tmp_path / "entities/a.md", graph_page("a", fm='relations:\n  references: "[[m]]"\n'))
    write(tmp_path / "meta/m.md", graph_page("m", typ="meta", fm='relations:\n  implements: "[[a]]"\n'))
    assert relation_findings(lint_module, monkeypatch) == []


def test_inverse_free_predicates_and_placeholders_are_skipped(lint_module, tmp_path, monkeypatch):
    write(tmp_path / "entities/a.md", graph_page("a", fm=(
        'relations:\n  depends_on: "[[b]]"\n  part_of: "[[b]]"\n  related_to: ["[[b]]"]\n'
        '  consumes: "[[not-written-yet]]"\n')))
    write(tmp_path / "entities/b.md", graph_page("b"))
    findings = run(lint_module, monkeypatch)
    assert not [f for f in findings if f["type"].startswith("relation_") or f["type"] == "dead_link"]


def test_unknown_predicate_is_flagged(lint_module, tmp_path, monkeypatch):
    write(tmp_path / "entities/a.md", graph_page("a", fm='relations:\n  hostedon: "[[b]]"\n'))
    write(tmp_path / "entities/b.md", graph_page("b"))
    assert relation_findings(lint_module, monkeypatch) == [
        {"type": "relation_unknown_predicate", "path": "entities/a.md", "predicate": "hostedon"}]


def test_wikilink_in_a_trailing_comment_is_not_an_edge(lint_module, tmp_path, monkeypatch):
    # A YAML comment is not data: "(was [[c]] until last month)" must not read as consumes c.
    write(tmp_path / "entities/a.md", graph_page("a", fm=(
        'relations:\n  consumes: "[[b]]"   # was [[c]] until last month\n')))
    write(tmp_path / "entities/b.md", graph_page("b", fm='relations:\n  consumed_by: "[[a]]"\n'))
    write(tmp_path / "entities/c.md", graph_page("c", fm="relations:\n  consumed_by:\n"))
    assert relation_findings(lint_module, monkeypatch) == []


def test_section_anchor_link_resolves_to_its_page(lint_module, tmp_path, monkeypatch):
    write(tmp_path / "entities/a.md", graph_page("a", fm='relations:\n  documented_in: "[[b#setup]]"\n'))
    write(tmp_path / "sources/b.md", graph_page("b", typ="source", fm="relations:\n  documents:\n"))
    assert [f["path"] for f in relation_findings(lint_module, monkeypatch)] == ["sources/b.md"]


def test_top_level_replaced_by_counts_as_the_inverse(lint_module, tmp_path, monkeypatch):
    write(tmp_path / "entities/a.md", graph_page("a", fm='relations:\n  replaces: "[[b]]"\n'))
    write(tmp_path / "entities/b.md", graph_page("b", fm='status: archived\nreplaced_by: "[[a]]"\n'))
    assert relation_findings(lint_module, monkeypatch) == []


def brief(mod, monkeypatch) -> list[str]:
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    mod.main(brief=True)
    return buf.getvalue().splitlines()


def test_brief_lists_write_errors_and_skips_age(lint_module, tmp_path, monkeypatch):
    write(tmp_path / "entities/a.md", graph_page("a", fm='updated: 2020-01-01\nrelations:\n  hosted_on: "[[b]]"\n'))
    write(tmp_path / "entities/b.md", graph_page("b", fm="relations:\n  hosts:\n"))
    lines = brief(lint_module, monkeypatch)
    assert any(line.startswith("relation_missing_inverse: entities/b.md lacks `hosts: [[a]]`") for line in lines)
    assert not [line for line in lines if line.startswith("stale")]


def test_brief_only_keeps_findings_about_the_given_pages(lint_module, tmp_path, monkeypatch):
    # A Stop hook asks about the pages a session changed: the missing inverse
    # lives on b but a declared the edge, so it concerns both; the dead link
    # on c concerns neither.
    write(tmp_path / "entities/a.md", graph_page("a", fm='relations:\n  hosted_on: "[[b]]"\n') + "[[b]] [[c]]\n")
    write(tmp_path / "entities/b.md", graph_page("b", fm="relations:\n  hosts:\n") + "[[a]] [[c]]\n")
    write(tmp_path / "entities/c.md", graph_page("c") + "[[a]] [[nowhere]]\n")
    for only in ({"entities/a.md"}, {"entities/b.md"}):
        buf = io.StringIO()
        monkeypatch.setattr(sys, "stdout", buf)
        lint_module.main(brief=True, only=only)
        lines = buf.getvalue().splitlines()
        assert len(lines) == 1 and lines[0].startswith("relation_missing_inverse: entities/b.md"), lines
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    lint_module.main(brief=True, only={"entities/c.md"})
    assert buf.getvalue().splitlines() == ["dead_link: [[nowhere]] in entities/c.md"]


def brief_only(mod, monkeypatch, *only) -> list[str]:
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    mod.main(brief=True, only=set(only))
    return buf.getvalue().splitlines()


def test_brief_only_reports_the_links_a_rename_or_deletion_left_behind(lint_module, tmp_path, monkeypatch):
    # No page to give the finding to: `old` is gone, and the pages that link it
    # were not edited. Its old path, which no longer exists, still finds them.
    write(tmp_path / "entities/ref.md", graph_page("ref") + "[[new]] [[old]]\n")
    write(tmp_path / "entities/ref2.md", graph_page("ref2") + "[[ref]] [[ref2]] [[entities/old]]\n")
    write(tmp_path / "entities/new.md", graph_page("new") + "[[ref]] [[elsewhere]]\n")
    left = ["dead_link: [[entities/old]] in entities/ref2.md", "dead_link: [[old]] in entities/ref.md"]
    assert sorted(brief_only(lint_module, monkeypatch, "entities/old.md")) == left
    assert sorted(brief_only(lint_module, monkeypatch, "entities/new.md", "entities/old.md")) == [
        "dead_link: [[elsewhere]] in entities/new.md", *left]
    # Another page's name is no match: a longer one, or the same one in another directory's path link.
    assert brief_only(lint_module, monkeypatch, "entities/older.md") == []
    assert brief_only(lint_module, monkeypatch, "sources/old.md") == ["dead_link: [[old]] in entities/ref.md"]


def test_the_pages_of_a_finding_come_in_path_order(lint_module, tmp_path, monkeypatch):
    names = ["d", "b", "f", "a", "e", "c"]
    for n in names:
        write(tmp_path / n / "same.md", graph_page(n) + "[[same]] [[nowhere]]\n")
    in_order = [f"{n}/same.md" for n in sorted(names)]
    found = {f["type"]: f for f in run(lint_module, monkeypatch)}
    assert found["dead_link"]["referrers"] == in_order
    assert found["duplicate_title"]["paths"] == in_order


def test_brief_is_empty_on_a_clean_vault(lint_module, tmp_path, monkeypatch):
    write(tmp_path / "entities/a.md", graph_page("a", fm='relations:\n  hosted_on: "[[b]]"\n') + "[[b]]\n")
    write(tmp_path / "entities/b.md", graph_page("b", fm='relations:\n  hosts: "[[a]]"\n') + "[[a]]\n")
    assert brief(lint_module, monkeypatch) == []


def hot_findings(mod, monkeypatch) -> list[dict]:
    return [f for f in run(mod, monkeypatch) if f["type"] == "hot_oversize"]


def test_hot_oversize_counts_bytes_not_lines(lint_module, tmp_path, monkeypatch):
    # The hook limit is in characters: 80 long lines pass it, 160 short ones
    # do not come near it. The old 150-line cap had both backwards.
    write(tmp_path / "hot.md", ("w" * 149 + "\n") * 80)
    assert hot_findings(lint_module, monkeypatch) == [{"type": "hot_oversize", "bytes": 12000, "max": 7168}]
    write(tmp_path / "hot.md", "short line\n" * 160)
    assert hot_findings(lint_module, monkeypatch) == []


def test_duplicate_address_is_a_brief_finding(lint_module, tmp_path, monkeypatch):
    fm = "address: c-000007\n"
    write(tmp_path / "entities/a.md", graph_page("a", fm=fm) + "[[b]] [[c]]\n")
    write(tmp_path / "entities/b.md", graph_page("b", fm=fm) + "[[a]]\n")
    write(tmp_path / "entities/c.md", graph_page("c", fm="address: c-000008\n") + "[[a]]\n")
    assert brief(lint_module, monkeypatch) == [
        "duplicate_address: entities/a.md, entities/b.md"]


@pytest.mark.parametrize("status", ["evergreen", "archived", "closed", "superseded", "decommissioned"])
def test_age_does_not_flag_a_page_declared_ageless_or_not_current(lint_module, tmp_path, monkeypatch, status):
    write(tmp_path / "entities/a.md", graph_page("a", fm=f"status: {status}\nupdated: 2020-01-01\n"))
    assert [f for f in run(lint_module, monkeypatch) if f["type"] == "stale"] == []


def test_age_still_flags_an_active_page(lint_module, tmp_path, monkeypatch):
    write(tmp_path / "entities/a.md", graph_page("a", fm="status: active\nupdated: 2020-01-01\n"))
    assert [f["path"] for f in run(lint_module, monkeypatch) if f["type"] == "stale"] == ["entities/a.md"]


def unknown_statuses(mod, monkeypatch) -> list[dict]:
    found = [f for f in run(mod, monkeypatch) if f["type"] == "frontmatter_unknown_status"]
    return sorted(found, key=lambda f: f["path"])


def test_a_status_no_script_knows_is_reported(lint_module, tmp_path, monkeypatch):
    # A new word for "no longer current" is in no script's stale set: no stale
    # label in the page's chunks, a seed for the dream, a page to consolidate.
    write(tmp_path / "entities/a.md", graph_page("a", fm="status: retired\n") + "[[b]]\n")
    write(tmp_path / "entities/b.md", graph_page("b", fm="status: archived # since spring\n") + "[[a]]\n")
    assert unknown_statuses(lint_module, monkeypatch) == [
        {"type": "frontmatter_unknown_status", "path": f"entities/{n}.md", "value": v}
        for n, v in (("a", "retired"), ("b", "archived # since spring"))]
    # Said where it is written: the hooks' form reports it too.
    assert "frontmatter_unknown_status: entities/a.md (value=retired)" in brief(lint_module, monkeypatch)


@pytest.mark.parametrize("fm", [
    "", "status:\n", 'status: "active"\n', "status: Archived\n",
    *(f"status: {s}\n" for s in ("active", "current", "developing", "evaluated", "evergreen", "live", "mature",
                                 "snapshot", "stable",
                                 "archived", "superseded", "deprecated", "closed", "decommissioned", "erased")),
])
def test_a_known_or_absent_status_is_not_reported(lint_module, tmp_path, monkeypatch, fm):
    write(tmp_path / "entities/a.md", graph_page("a", fm=fm))
    assert unknown_statuses(lint_module, monkeypatch) == []


def test_every_script_has_the_same_stale_statuses(lint_module, tmp_path, monkeypatch):
    # Copied by hand rather than imported: two of the scripts run in hooks and load no sibling.
    monkeypatch.setenv("WIKI_VAULT", str(tmp_path))
    def load(rel):
        path = SCRIPT.parent.parent / rel
        spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    stale = load("scripts/contextual-prefix.py").STALE_STATUSES
    assert load("maintenance/dream.py").DEAD == stale
    assert load("maintenance/consolidation-due.py").STALE == stale
    assert lint_module.NOT_CURRENT_STATUSES == stale
    assert not stale & lint_module.LIVING_STATUSES
    # catalog.py marks a page by its own list of live words: the lint must not report one of them.
    assert load("scripts/catalog.py").LIVE_STATUSES - {""} <= lint_module.LIVING_STATUSES


# --- hub_lag ---------------------------------------------------------------

HUB_TODAY = __import__("datetime").date(2026, 3, 1)


def hub_findings(mod, monkeypatch) -> list[dict]:
    monkeypatch.setattr(mod, "TODAY", HUB_TODAY)
    return [f for f in run(mod, monkeypatch) if f["type"] == "hub_lag"]


def test_hub_lag_flags_a_quiet_entity_a_newer_page_links(lint_module, tmp_path, monkeypatch):
    write(tmp_path / "entities/hub.md", graph_page("hub", fm="updated: 2026-01-10\n"))
    write(tmp_path / "sources/new.md", graph_page("new", "source", fm="updated: 2026-02-01\n") + "[[hub]]\n")
    write(tmp_path / "sources/old.md", graph_page("old", "source", fm="updated: 2026-01-05\n") + "[[hub]]\n")
    assert hub_findings(lint_module, monkeypatch) == [{
        "type": "hub_lag", "path": "entities/hub.md", "last_change": "2026-01-10", "quiet_days": 50,
        "newer_linkers": 1, "read_first": ["sources/new.md"]}]


def test_hub_lag_counts_a_typed_relation_as_a_link(lint_module, tmp_path, monkeypatch):
    write(tmp_path / "entities/hub.md", graph_page("hub", fm="updated: 2026-01-10\n"))
    write(tmp_path / "entities/new.md", graph_page("new", fm='updated: 2026-02-01\nrelations:\n  related_to: "[[hub]]"\n'))
    assert [f["read_first"] for f in hub_findings(lint_module, monkeypatch)] == [["entities/new.md"]]


@pytest.mark.parametrize("hub_fm, hub_dir", [
    ("updated: 2026-02-20\n", "entities"),            # changed 9 days ago: not quiet yet
    ("updated: 2026-01-10\nstatus: superseded\n", "entities"),
    ("updated: 2026-01-10\nstatus: closed\n", "entities"),
    ("updated: 2026-01-10\nindex: false\n", "entities"),
    ("updated: 2026-01-10\n", "sources"),             # only entity pages are hubs
])
def test_hub_lag_skips_pages_that_are_not_quiet_living_entities(lint_module, tmp_path, monkeypatch, hub_fm, hub_dir):
    write(tmp_path / f"{hub_dir}/hub.md", graph_page("hub", fm=hub_fm))
    write(tmp_path / "entities/new.md", graph_page("new", fm="updated: 2026-02-25\n") + "[[hub]]\n")
    assert hub_findings(lint_module, monkeypatch) == []


def test_hub_lag_keeps_an_evergreen_page(lint_module, tmp_path, monkeypatch):
    # The 90-day age check skips evergreen pages; drift does not.
    write(tmp_path / "entities/hub.md", graph_page("hub", fm="updated: 2026-01-10\nstatus: evergreen\n"))
    write(tmp_path / "entities/new.md", graph_page("new", fm="updated: 2026-02-01\n") + "[[hub]]\n")
    assert [f["path"] for f in hub_findings(lint_module, monkeypatch)] == ["entities/hub.md"]


@pytest.mark.parametrize("linker", ["hot.md", "index.md", "overview.md", "folds/fold-1.md", "meta/lint-report.md"])
def test_hub_lag_ignores_pages_that_only_name_hubs(lint_module, tmp_path, monkeypatch, linker):
    write(tmp_path / "entities/hub.md", graph_page("hub", fm="updated: 2026-01-10\n"))
    write(tmp_path / linker, graph_page("nav", "meta", fm="updated: 2026-02-01\n") + "[[hub]]\n")
    assert hub_findings(lint_module, monkeypatch) == []


def test_brief_never_reads_git_and_skips_hub_lag(lint_module, tmp_path, monkeypatch):
    write(tmp_path / "entities/hub.md", graph_page("hub", fm="updated: 2026-01-10\n") + "[[new]]\n")
    write(tmp_path / "entities/new.md", graph_page("new", fm="updated: 2026-02-01\n") + "[[hub]]\n")
    def no_git(*a, **k):
        raise AssertionError("--brief ran a subprocess")
    monkeypatch.setattr(lint_module.subprocess, "run", no_git)
    monkeypatch.setattr(lint_module, "TODAY", HUB_TODAY)
    assert brief(lint_module, monkeypatch) == []


def git(root: Path, *args: str, day: str | None = None):
    import os, subprocess
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    if day:
        env.update(GIT_AUTHOR_DATE=f"{day}T12:00:00", GIT_COMMITTER_DATE=f"{day}T12:00:00")
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false",
                    *args], cwd=root, env=env, check=True, capture_output=True)


def commit(root: Path, path: str, text: str, day: str):
    write(root / path, text)
    git(root, "add", path)
    git(root, "commit", "-q", "-m", f"{path} on {day}", day=day)


def test_hub_lag_dates_a_page_by_git_and_reads_the_naming_page_first(lint_module, tmp_path, monkeypatch):
    # The vault root is its own repository; pages live under wiki/.
    monkeypatch.setattr(lint_module, "VAULT", tmp_path / "wiki")
    git(tmp_path, "init", "-q")
    commit(tmp_path, "wiki/sources/a.md", graph_page("a", "source") + "[[hub]]\n", "2026-01-20")
    # The hub's frontmatter lags its last commit: git wins, so a (01-20) is older.
    commit(tmp_path, "wiki/entities/hub.md", graph_page("hub", fm="updated: 2026-01-01\n"), "2026-01-25")
    commit(tmp_path, "wiki/sources/b.md", graph_page("b", "source") + "[[hub]]\nThe hub moved on.\n", "2026-02-10")
    commit(tmp_path, "wiki/sources/c.md", graph_page("c", "source") + "[[hub]]\n", "2026-02-12")
    commit(tmp_path, "wiki/sources/c.md", graph_page("c", "source") + "[[hub]]\nunrelated\n", "2026-02-14")
    [f] = hub_findings(lint_module, monkeypatch)
    assert (f["last_change"], f["newer_linkers"]) == ("2026-01-25", 2)
    # b's added lines name the hub twice (the link and the sentence), c's once
    # (its link, added on 02-12): b comes first though it is older.
    assert f["read_first"] == ["sources/b.md", "sources/c.md"]
    # An uncommitted edit dates a page today: a joins the newer linking pages.
    write(tmp_path / "wiki/sources/a.md", graph_page("a", "source") + "[[hub]]\nedited\n")
    [f] = hub_findings(lint_module, monkeypatch)
    assert f["newer_linkers"] == 3 and f["read_first"][-1] == "sources/a.md"


def _two_hubs_linking_each_other(lint_module, tmp_path, monkeypatch):
    monkeypatch.setattr(lint_module, "VAULT", tmp_path / "wiki")
    git(tmp_path, "init", "-q")
    for name, other in (("alpha", "beta"), ("beta", "alpha")):
        commit(tmp_path, f"wiki/entities/{name}.md",
               graph_page(name, fm="updated: 2026-01-01\nstatus: active\n") + f"[[{other}]]\n", "2026-01-01")
    assert hub_findings(lint_module, monkeypatch) == []


def test_hub_lag_a_bumped_updated_line_hands_no_hub_to_the_next_run(lint_module, tmp_path, monkeypatch):
    # Alpha reviewed and found current: its `updated:` is bumped, its text is not.
    _two_hubs_linking_each_other(lint_module, tmp_path, monkeypatch)
    bumped = graph_page("alpha", fm="updated: 2026-02-27\nstatus: active\n") + "[[beta]]\n"
    write(tmp_path / "wiki/entities/alpha.md", bumped)          # uncommitted: dated today
    assert hub_findings(lint_module, monkeypatch) == []
    commit(tmp_path, "wiki/entities/alpha.md", bumped, "2026-02-27")
    assert hub_findings(lint_module, monkeypatch) == []


@pytest.mark.parametrize("alpha", [
    graph_page("alpha", fm="updated: 2026-02-27\nstatus: active\n") + "[[beta]]\nBeta moved to the new host.\n",
    graph_page("alpha", fm="updated: 2026-02-27\nstatus: closed\n") + "[[beta]]\n",     # frontmatter, still a fact
])
def test_hub_lag_a_linking_page_with_a_new_fact_still_flags(lint_module, tmp_path, monkeypatch, alpha):
    _two_hubs_linking_each_other(lint_module, tmp_path, monkeypatch)
    commit(tmp_path, "wiki/entities/alpha.md", alpha, "2026-02-27")
    assert [(f["path"], f["read_first"]) for f in hub_findings(lint_module, monkeypatch)] == [
        ("entities/beta.md", ["entities/alpha.md"])]


def test_hub_lag_a_linking_page_new_since_the_hub_counts(lint_module, tmp_path, monkeypatch):
    _two_hubs_linking_each_other(lint_module, tmp_path, monkeypatch)
    commit(tmp_path, "wiki/entities/gamma.md", graph_page("gamma", fm="updated: 2026-02-27\n") + "[[beta]]\n", "2026-02-27")
    assert [f["read_first"] for f in hub_findings(lint_module, monkeypatch)] == [["entities/gamma.md"]]


def test_page_dates_do_not_depend_on_the_letter_case_of_the_path(lint_module, tmp_path):
    # A case-insensitive disk (macOS) opens the vault under either spelling; git answers with the real one.
    root = tmp_path / "Vault"
    root.mkdir()
    other = tmp_path / "vault"
    if not other.exists():
        pytest.skip("case-sensitive disk")
    git(root, "init", "-q")
    commit(root, "wiki/entities/a.md", graph_page("a"), "2026-02-20")
    dates = lint_module.git_page_dates(other, "wiki")
    assert dates is not None and list(dates[0]) == ["entities/a.md"]


def test_hub_lag_treats_a_vault_inside_another_repository_as_without_git(lint_module, tmp_path, monkeypatch):
    # tmp_path is the repository; the vault root (tmp_path/vault) is not its top.
    monkeypatch.setattr(lint_module, "VAULT", tmp_path / "vault" / "wiki")
    git(tmp_path, "init", "-q")
    commit(tmp_path, "vault/wiki/entities/hub.md", graph_page("hub", fm="updated: 2026-01-10\n"), "2026-02-20")
    commit(tmp_path, "vault/wiki/sources/a.md", graph_page("a", "source", fm="updated: 2026-02-01\n") + "[[hub]]\n", "2026-02-21")
    # Frontmatter dates only: the hub (01-10) is quiet and a (02-01) is newer.
    assert [f["last_change"] for f in hub_findings(lint_module, monkeypatch)] == ["2026-01-10"]


def test_commit_addresses_ignore_working_tree_and_block_duplicates(tmp_path):
    import os, subprocess

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path, text=True).strip()

    def check(oid):
        return subprocess.run([sys.executable, str(SCRIPT), "--check-commit", oid],
                              env=dict(os.environ, WIKI_VAULT=str(tmp_path)),
                              text=True, capture_output=True)

    def commit(*files):
        git("add", "--", *files)
        git("-c", "user.name=test", "-c", "user.email=t@example.invalid",
            "-c", "commit.gpgsign=false", "commit", "-qm", "test")
        return git("rev-parse", "HEAD")

    git("init", "-q")
    write(tmp_path / "README.md", "nothing")
    assert check(commit("README.md")).returncode != 0
    page = "---\naddress: c-000001\n---\n"
    write(tmp_path / "wiki/a.md", page)
    good = commit("wiki/a.md")
    write(tmp_path / "wiki/b.md", page)
    result = check(good)
    assert result.returncode == 0 and result.stdout == f"ok {good}\n"
    bad = commit("wiki/b.md")
    write(tmp_path / "wiki/b.md", page.replace("001", "002"))
    result = check(bad)
    assert result.returncode != 0 and "duplicate_address" in result.stderr
    assert check("HEAD").returncode != 0
