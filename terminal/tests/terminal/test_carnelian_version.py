"""Tests for Carnelian CalVer versioning wiring (CARNELIAN_VERSION, CLI, /health, CMake)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

import strata_cli  # noqa: E402
from serve import server  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402


class CarnelianVersioningTests(unittest.TestCase):
    def test_root_version_file_and_cli_helper(self) -> None:
        vfile = REPO / "CARNELIAN_VERSION"
        self.assertTrue(vfile.is_file(), "CARNELIAN_VERSION must exist at repo root")
        ver = vfile.read_text(encoding="utf-8").strip()
        self.assertRegex(ver, r"^\d{4}\.\d{2}\.\d+$")
        self.assertEqual(strata_cli.carnelian_version(), ver)

    def test_cli_version_output_includes_strata_and_carnelian(self) -> None:
        ver = (REPO / "CARNELIAN_VERSION").read_text(encoding="utf-8").strip()
        done = subprocess.run(
            [sys.executable, str(ROOT / "strata.py"), "--version"],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
            env={**os.environ, "STRATA_NO_HANDOVER": "1"},
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(
            done.stdout.startswith(f"strata {strata_cli.PRODUCT_VERSION} (build {strata_cli.version()};"),
            done.stdout,
        )
        self.assertIn(f"carnelian {ver};", done.stdout)

    def test_server_health_reports_carnelian_version(self) -> None:
        ver = (REPO / "CARNELIAN_VERSION").read_text(encoding="utf-8").strip()
        self.assertEqual(server._carnelian_version(), ver)
        tok = ByteTokenizer()
        svc = Service(
            MockEngine(tok, "</think>\n\nok", max_context=4096),
            tok,
            ChatTemplate(ROOT / "serve" / "chat_template.jinja"),
        )
        httpd = serve(svc, port=0)
        try:
            port = httpd.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            self.assertEqual(data["service"], "strata")
            self.assertEqual(data["carnelian_version"], ver)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_cmake_wires_carnelian_version(self) -> None:
        cmake = (REPO / "engine" / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("CARNELIAN_VERSION", cmake)
        self.assertIn('add_compile_definitions(CARNELIAN_VERSION="${CARNELIAN_VERSION}")', cmake)
        self.assertRegex(cmake, r"project\(strata VERSION [0-9.]+ ")


if __name__ == "__main__":
    unittest.main()
