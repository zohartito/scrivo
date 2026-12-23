"""AGENTS.md rules that code can check, enforced as tests."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PURE_CROSS_PLATFORM_MODULES = (
    "pipeline.py",
    "dictionary.py",
    "settings.py",
    "progress.py",
    "voice_commands.py",
    "gestures.py",
    "lifecycle.py",
    "speech_config.py",
)

FORBIDDEN_PURE_IMPORTS = {
    "AppKit",
    "Foundation",
    "Quartz",
    "objc",
    "PyObjCTools",
    "AVFoundation",
    "ctypes",
    "pynput",
    "pystray",
    "winreg",
    "scrivo",
    "scrivo_win",
}


class ScrivoRepoInvariantsTest(unittest.TestCase):
    def test_pure_modules_import_no_platform_or_entrypoint_modules(self) -> None:
        """AGENTS.md rule: shared pure modules stay macOS/Windows-agnostic and never import scrivo."""
        for name in PURE_CROSS_PLATFORM_MODULES:
            path = ROOT / name
            self.assertTrue(path.is_file(), f"missing {name}")
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    modules = [node.module]
                else:
                    continue
                for module in modules:
                    top = module.split(".")[0]
                    # win_*.py are this repo's Windows modules; win32* is pywin32.
                    forbidden = top in FORBIDDEN_PURE_IMPORTS or top.startswith(("win_", "win32"))
                    self.assertFalse(forbidden, f"{name}: forbidden import {module}")

    def test_only_scrivo_paths_defines_macos_sotto_storage_root(self) -> None:
        """AGENTS.md rule: scrivo_paths.py is the single source of truth for storage paths."""
        offenders = []
        for path in sorted(ROOT.glob("*.py")):
            if path.name in {"scrivo_paths.py"}:
                continue
            if "Application Support" in path.read_text(encoding="utf-8"):
                offenders.append(path.name)
        self.assertEqual(offenders, [], f"Hardcoded storage path outside scrivo_paths.py: {offenders}")

    def test_hermetic_guard_sorts_first(self) -> None:
        """AGENTS.md rule: tests/test_00_hermetic.py exists and sorts first among test_*.py."""
        test_files = sorted(p.name for p in (ROOT / "tests").glob("test_*.py"))
        self.assertGreater(len(test_files), 0)
        self.assertEqual(test_files[0], "test_00_hermetic.py")


if __name__ == "__main__":
    unittest.main()
