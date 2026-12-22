"""A mistyped WIKI_VAULT must fail loudly and create nothing: no script may
start a second, empty vault where the real one is not."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ENGINE = Path(__file__).resolve().parent.parent.parent
SCRIPTS = ENGINE / "scripts"
ALLOCATE = ["bash", str(SCRIPTS / "allocate-address.sh")]


def run(cmd, vault):
    # A scratch HOME too: wiki-maintenance.sh logs under $HOME, and a check
    # that failed to stop it must not write into the real one.
    home = vault.parent / "home"
    env = {**os.environ, "WIKI_VAULT": str(vault), "HOME": str(home)}
    return subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)


# (command, exit code, whether its message names WIKI_VAULT)
COMMANDS = {
    "allocate": (ALLOCATE, 4, True),
    "allocate --peek": (ALLOCATE + ["--peek"], 4, True),
    "contextual-prefix --all": ([sys.executable, str(SCRIPTS / "contextual-prefix.py"), "--all"], 5, True),
    "contextual-prefix --peek": ([sys.executable, str(SCRIPTS / "contextual-prefix.py"), "--peek"], 5, True),
    "bm25 build": ([sys.executable, str(SCRIPTS / "bm25-index.py"), "build"], 4, True),
    "retrieve": ([sys.executable, str(SCRIPTS / "retrieve.py"), "anything"], 10, False),
    "wiki-maintenance": (["bash", str(ENGINE / "maintenance" / "wiki-maintenance.sh")], 4, True),
    # These two write under wiki/.lint/ only after their pairs, which need the embed cache.
    "semantic-scan --dry": ([sys.executable, str(ENGINE / "maintenance" / "semantic-scan.py"), "--dry"], 2, False),
    "dream --dry": ([sys.executable, str(ENGINE / "maintenance" / "dream.py"), "--dry"], 2, False),
    "semantic-scan --stamp": ([sys.executable, str(ENGINE / "maintenance" / "semantic-scan.py"), "--stamp"], 4, True),
    # These report: a wrong path must not read as a clean vault.
    "consolidation-due": ([sys.executable, str(ENGINE / "maintenance" / "consolidation-due.py")], 4, True),
    "consolidation-due --write": (
        [sys.executable, str(ENGINE / "maintenance" / "consolidation-due.py"), "--write"], 4, True),
    "wiki-lint": ([sys.executable, str(ENGINE / "maintenance" / "wiki-lint.py")], 4, True),
    "wiki-lint --brief --only": (
        [sys.executable, str(ENGINE / "maintenance" / "wiki-lint.py"), "--brief", "--only", "a.md"], 4, True),
    "fm-validate": ([sys.executable, str(ENGINE / "maintenance" / "fm-validate.py")], 4, True),
}


@pytest.mark.parametrize("where", ["absent", "not-a-vault"])
@pytest.mark.parametrize("name", list(COMMANDS))
def test_a_wrong_vault_path_fails_and_creates_nothing(tmp_path, name, where):
    cmd, code, names_env = COMMANDS[name]
    if name.startswith("allocate") and not shutil.which("flock"):
        pytest.skip("allocate-address.sh needs flock")
    vault = tmp_path / "vault"
    if where == "not-a-vault":
        vault.mkdir()                     # an existing folder with no wiki/ in it
    out = run(cmd, vault)
    assert out.returncode == code, out.stderr
    assert out.stdout == ""
    if names_env:
        assert "WIKI_VAULT" in out.stderr
    if where == "absent":
        assert not vault.exists()
    else:
        assert list(vault.iterdir()) == []
    assert not (tmp_path / "home").exists()


def test_allocation_still_starts_at_one_in_a_new_vault(tmp_path):
    if not shutil.which("flock"):
        pytest.skip("allocate-address.sh needs flock")
    vault = tmp_path / "vault"
    (vault / "wiki").mkdir(parents=True)
    out = run(ALLOCATE, vault)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "c-000001"
    assert (vault / ".vault-meta" / "address-counter.txt").read_text().strip() == "2"


def test_a_lost_counter_resumes_after_the_highest_address_in_use(tmp_path):
    # Starting over at 1 would hand out addresses that pages already carry.
    if not shutil.which("flock"):
        pytest.skip("allocate-address.sh needs flock")
    vault = tmp_path / "vault"
    pages = {"a": "---\naddress: c-000003\n---\nbody\n", "deep/b": "---\nname: b\naddress: c-000041\n---\nbody\n",
             # Neither is a page's address: one is in the body, one in no frontmatter.
             "c": "---\nname: c\n---\naddress: c-000900\n", "d": "address: c-000800\n"}
    for name, text in pages.items():
        path = vault / "wiki" / f"{name}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    first = run(ALLOCATE, vault)
    assert (first.returncode, first.stdout.strip()) == (0, "c-000042"), first.stderr
    assert "recovered from vault scan" in first.stderr
    second = run(ALLOCATE, vault)
    assert (second.returncode, second.stdout.strip(), second.stderr) == (0, "c-000043", "")
