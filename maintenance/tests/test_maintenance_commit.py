"""wiki-maintenance.sh commits its autofix by name, and only on pages that were
clean before the run: a page another session is still writing (modified,
staged, renamed or untracked) keeps its fix on disk for that session's commit,
and nothing that session staged goes out under the autofix message."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parent.parent.parent
SCRIPT = ENGINE / "maintenance" / "wiki-maintenance.sh"

pytestmark = pytest.mark.skipif(
    not all(shutil.which(t) for t in ("git", "jq", "uv")),
    reason="wiki-maintenance.sh needs git, jq and uv",
)


def git(vault: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(vault), *args], capture_output=True,
                         text=True, check=True, env=_git_env())
    return out.stdout


def _git_env() -> dict[str, str]:
    return {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}


def page(path: Path, name: str, tags: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = "tags: [x]\n" if tags else ""
    path.write_text(f"---\nname: {name}\ntype: entity\ndescription: page {name}\n{extra}---\n"
                    f"Body of {name}.\n", encoding="utf-8")


def new_vault(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    (vault / "wiki" / "entities").mkdir(parents=True)
    git(vault, "init", "-q", "-b", "main")
    for k, v in (("user.name", "test"), ("user.email", "test@example.invalid"),
                 ("commit.gpgsign", "false")):
        git(vault, "config", k, v)
    (vault / ".gitignore").write_text("wiki/.lint/\n.vault-meta/\n")
    return vault


def commit_all(vault: Path) -> str:
    git(vault, "add", "-A")
    git(vault, "commit", "-qm", "init")
    return git(vault, "rev-parse", "HEAD").strip()


def _uv_dirs() -> dict[str, str]:
    # Under the scratch HOME, uv would start from an empty cache and fetch the
    # scripts' dependencies again on every run: keep the caller's cache and
    # Pythons, so the test needs the network no more than the suite does.
    dirs = {}
    for var, cmd in (("UV_CACHE_DIR", ["uv", "cache", "dir"]),
                     ("UV_PYTHON_INSTALL_DIR", ["uv", "python", "dir"])):
        dirs[var] = subprocess.run(cmd, capture_output=True, text=True,
                                   check=True).stdout.strip()
    return dirs


def run_maintenance(vault: Path) -> subprocess.CompletedProcess:
    env = {**_git_env(), **_uv_dirs(), "WIKI_VAULT": str(vault),
           "XDG_STATE_HOME": str(vault.parent / "state"), "HOME": str(vault.parent / "home")}
    return subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True,
                          text=True, check=False, timeout=120)


def test_only_pages_clean_before_the_run_are_committed(tmp_path):
    vault = new_vault(tmp_path)
    e = vault / "wiki" / "entities"
    for n in ("clean", "dirty", "old"):
        page(e / f"{n}.md", n)
    page(e / "with space é.md", "quoted")
    page(e / "ok.md", "ok", tags=True)
    base = commit_all(vault)
    for p in (e / "dirty.md", e / "with space é.md"):
        p.write_text(p.read_text() + "HALF-WRITTEN\n")
    page(e / "new.md", "new")
    git(vault, "mv", "wiki/entities/old.md", "wiki/entities/renamed.md")

    out = run_maintenance(vault)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "autofix of 4 dirty page(s) left to the session-end commit" in out.stdout

    assert git(vault, "rev-list", "--count", f"{base}..HEAD").strip() == "1"
    touched = git(vault, "-c", "core.quotePath=false", "diff-tree", "--no-commit-id",
                  "--name-only", "-r", "HEAD").split()
    assert touched == ["wiki/entities/clean.md"]
    assert "tags: []" in git(vault, "show", "HEAD:wiki/entities/clean.md")
    msg = git(vault, "log", "-1", "--format=%B")
    assert msg.startswith("wiki-autofix: 1 frontmatter fix(es)")
    assert "entities/clean (tags)" in msg
    for other in ("dirty", "new", "old", "renamed", "with space"):
        assert other not in msg

    # The other pages keep their edits and their fix, uncommitted.
    assert "HALF-WRITTEN" in (e / "dirty.md").read_text()
    assert "tags: []" in (e / "dirty.md").read_text()
    assert "HALF-WRITTEN" in (e / "with space é.md").read_text()
    assert "wiki/entities/new.md" in git(vault, "status", "--porcelain", "--untracked-files=all")
    assert "renamed.md" in git(vault, "diff", "--cached", "--name-only")


def test_no_commit_when_every_fixed_page_was_dirty(tmp_path):
    vault = new_vault(tmp_path)
    e = vault / "wiki" / "entities"
    page(e / "dirty.md", "dirty")
    page(e / "other.md", "other", tags=True)
    base = commit_all(vault)
    (e / "dirty.md").write_text((e / "dirty.md").read_text() + "HALF-WRITTEN\n")
    (e / "other.md").write_text((e / "other.md").read_text() + "STAGED\n")
    git(vault, "add", "wiki/entities/other.md")

    out = run_maintenance(vault)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "autofix_count=1" in out.stdout
    assert "autofix committed" not in out.stdout
    # `git commit --` with no path would have taken the whole index.
    assert git(vault, "rev-parse", "HEAD").strip() == base
    assert git(vault, "diff", "--cached", "--name-only").split() == ["wiki/entities/other.md"]
    assert "HALF-WRITTEN" in (e / "dirty.md").read_text()


@pytest.mark.parametrize("duplicate", [True, False])
def test_push_checks_the_commit(tmp_path, duplicate):
    vault = new_vault(tmp_path)
    remote = tmp_path / "origin.git"
    git(vault, "init", "--bare", "-q", "-b", "main", str(remote))
    git(vault, "remote", "add", "origin", str(remote))
    base = commit_all(vault)
    git(vault, "push", "-u", "origin", "main")
    for name, addr in (("a", "c-000001"), ("b", "c-000001" if duplicate else "c-000002")):
        path = vault / "wiki" / "entities" / f"{name}.md"
        page(path, name, tags=True)
        path.write_text(path.read_text().replace("type: entity", f"type: entity\naddress: {addr}"))
    tip = commit_all(vault)
    result = run_maintenance(vault)
    assert result.returncode == 0, result.stdout + result.stderr
    assert git(remote, "rev-parse", "HEAD").strip() == (base if duplicate else tip)
    assert ("address check failed" in result.stdout) == duplicate
