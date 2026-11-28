"""The dexemg bridge's terminal reader and its stale-BLE-link release: no band, no SDK, no torch needed."""

from __future__ import annotations

import os
import subprocess
import threading

import pytest

from dex_teleop.emg import dexemg_bridge as bridge


def test_read_lines_yields_each_line_then_the_rest_at_end_of_file():
    r, w = os.pipe()
    os.write(w, b"\nq\npartial")
    os.close(w)
    try:
        assert list(bridge.read_lines(r, threading.Event())) == ["", "q", "partial"]
    finally:
        os.close(r)


def test_read_lines_returns_at_once_when_stopped():
    r, w = os.pipe()
    stop = threading.Event()
    stop.set()
    try:
        assert list(bridge.read_lines(r, stop)) == []
    finally:
        os.close(r)
        os.close(w)


def test_release_stale_link_leaves_a_band_named_by_name_alone(monkeypatch):
    monkeypatch.setattr(bridge.subprocess, "run", lambda *a, **k: pytest.fail("ran a command"))
    assert bridge.release_stale_link("gForceUltra", ["hci0"]) == []


def test_release_stale_link_needs_dbus_send(monkeypatch):
    monkeypatch.setattr(bridge.shutil, "which", lambda name: None)
    monkeypatch.setattr(bridge.subprocess, "run", lambda *a, **k: pytest.fail("ran a command"))
    assert bridge.release_stale_link("BC:93:2A:3F:80:E7", ["hci0"]) == []


def test_release_stale_link_disconnects_only_where_the_band_is_connected(monkeypatch):
    calls = []

    def run(cmd, **_kwargs):
        calls.append(cmd)
        connected = "/org/bluez/hci0/" in cmd[4]
        return subprocess.CompletedProcess(cmd, 0, stdout=f"variant boolean {'true' if connected else 'false'}", stderr="")

    monkeypatch.setattr(bridge.shutil, "which", lambda name: "/usr/bin/dbus-send")
    monkeypatch.setattr(bridge.subprocess, "run", run)
    assert bridge.release_stale_link("bc:93:2a:3f:80:e7", ["hci0", "hci1"]) == ["hci0"]
    disconnects = [cmd for cmd in calls if cmd[-1] == "org.bluez.Device1.Disconnect"]
    assert disconnects == [["dbus-send", "--system", "--print-reply", "--dest=org.bluez",
                            "/org/bluez/hci0/dev_BC_93_2A_3F_80_E7", "org.bluez.Device1.Disconnect"]]
