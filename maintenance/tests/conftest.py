"""Keep subprocesses in the suite out of the user's Notification Center."""
import os

import pytest


@pytest.fixture(autouse=True)
def notifications(tmp_path, monkeypatch):
    # A scratch HOME isolates the logs, but osascript still reaches the desktop.
    # Record its arguments even on Linux so CI exercises the same alert paths.
    tools = tmp_path / "notification-bin"
    tools.mkdir()
    spy = tools / "osascript"
    spy.write_text('#!/bin/sh\nprintf "%s\\n" "$*" >> "$0.log"\n')
    spy.chmod(0o755)
    monkeypatch.setenv("PATH", str(tools), prepend=os.pathsep)
    return tools / "osascript.log"
