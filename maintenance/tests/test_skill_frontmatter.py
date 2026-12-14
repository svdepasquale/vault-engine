"""Each skill's `description` must reach the harness whole.

A skill is offered to the model by the `description` in its SKILL.md frontmatter.
YAML ends a plain scalar at an unquoted ` #`, so what follows it (the trigger
phrases, typically) is dropped with no error: the skill still runs by name and is
simply never suggested. fm-validate.py does not see these files: its sweep is the
vault's wiki/, and its comparison with the line readers would flag a valid `\\"`
escape here, where no line reader exists. This checks the one thing that matters
for a skill: the description is one string on one line, and nothing on that line
is left outside the value.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

SKILLS = sorted((Path(__file__).resolve().parent.parent.parent / "skills").glob("*/SKILL.md"))
FRONTMATTER = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)


def description_problem(text):
    """What is wrong with the frontmatter's description, or None."""
    m = FRONTMATTER.match(text)
    if not m:
        return "no frontmatter"
    block = m.group(1)
    root = yaml.compose(block)
    if not isinstance(root, yaml.MappingNode):
        return "frontmatter is not a mapping"
    found = [(k, v) for k, v in root.value if k.value == "description"]
    if len(found) != 1:
        return f"{len(found)} description keys"
    key, value = found[0]
    if not isinstance(value, yaml.ScalarNode) or value.tag != "tag:yaml.org,2002:str":
        return "description is not a string"
    if not value.value.strip():
        return "description is empty"
    if not key.start_mark.line == value.start_mark.line == value.end_mark.line:
        return "description is not on one line"
    left = block.split("\n")[value.end_mark.line][value.end_mark.column:].strip()
    return f"YAML drops {left!r}" if left else None


def fm(description_line):
    return f"---\nname: demo\n{description_line}\n---\nbody\n"


def test_the_repo_has_skills_to_check():
    assert SKILLS, "no skills/*/SKILL.md found: the check below would pass on nothing"


@pytest.mark.parametrize("path", SKILLS, ids=lambda p: p.parent.name)
def test_skill_description_is_read_whole(path):
    assert description_problem(path.read_text(encoding="utf-8")) is None


def test_unquoted_hash_cuts_the_description():
    assert description_problem(fm("description: run it, see ticket #12 for the rest")) == \
        "YAML drops '#12 for the rest'"


@pytest.mark.parametrize("line", [
    'description: "run it, see ticket #12 for the rest"',
    "description: 'run it, see ticket #12 for the rest'",
    'description: "say \\"run the round\\" or /demo"',      # escapes are fine: no line reader here
    "description: written in C#, no space before the hash",
])
def test_descriptions_yaml_reads_whole(line):
    assert description_problem(fm(line)) is None


@pytest.mark.parametrize("line, problem", [
    ('description: "quoted" # a comment after it', "YAML drops '# a comment after it'"),
    ("description:\n  on the next line", "description is not on one line"),
    ("description: >\n  folded over\n  two lines", "description is not on one line"),
    ("description: first\ndescription: second", "2 description keys"),
    ("title: no description at all", "0 description keys"),
    ('description: ""', "description is empty"),
    ("description: yes", "description is not a string"),
    ("description: [a, list]", "description is not a string"),
])
def test_other_shapes_are_reported(line, problem):
    assert description_problem(fm(line)) == problem
