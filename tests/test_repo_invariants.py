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
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, FORBIDDEN_PURE_IMPORTS, f"{name}: forbidden import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, FORBIDDEN_PURE_IMPORTS, f"{name}: forbidden import from {node.module}")

    def test_hf_telemetry_disabled_at_import(self) -> None:
        """AGENTS.md rule: scrivo.py disables HuggingFace Hub telemetry at module scope."""
        text = (ROOT / "scrivo.py").read_text(encoding="utf-8")
        self.assertIn("HF_HUB_DISABLE_TELEMETRY", text)

    def test_status_item_autosave_is_not_default_item_zero(self) -> None:
        """AGENTS.md rule: STATUS_ITEM_AUTOSAVE must not be macOS default 'Item-0'."""
        tree = ast.parse((ROOT / "ui.py").read_text(encoding="utf-8"), filename="ui.py")
        found = None
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "STATUS_ITEM_AUTOSAVE":
                        if isinstance(node.value, ast.Constant):
                            found = node.value.value
        self.assertIsInstance(found, str, "ui.STATUS_ITEM_AUTOSAVE constant missing")
        self.assertTrue(found.strip(), "ui.STATUS_ITEM_AUTOSAVE must be non-empty")
        self.assertNotEqual(found, "Item-0", "ui.STATUS_ITEM_AUTOSAVE must not be 'Item-0'")

    def test_scrivo_paths_preserves_legacy_sotto_env_fallback(self) -> None:
        """AGENTS.md rule: SCRIVO_* env vars keep SOTTO_* fallback for legacy launchers."""
        text = (ROOT / "scrivo_paths.py").read_text(encoding="utf-8")
        self.assertIn("SOTTO_", text)
        self.assertIn("SCRIVO_", text)

    def test_only_scrivo_paths_defines_macos_sotto_storage_root(self) -> None:
        """AGENTS.md rule: scrivo_paths.py is the single source of truth for storage paths."""
        offenders = []
        for path in sorted(ROOT.glob("*.py")):
            if path.name in {"scrivo_paths.py"}:
                continue
            text = path.read_text(encoding="utf-8")
            if "Library/Application Support/sotto" in text or "Application Support/sotto" in text:
                offenders.append(path.name)
        self.assertEqual(offenders, [], f"Hardcoded storage path outside scrivo_paths.py: {offenders}")

    def test_hermetic_guard_sorts_first(self) -> None:
        """AGENTS.md rule: tests/test_00_hermetic.py exists and sorts first among test_*.py."""
        test_files = sorted(p.name for p in (ROOT / "tests").glob("test_*.py"))
        self.assertGreater(len(test_files), 0)
        self.assertEqual(test_files[0], "test_00_hermetic.py")


if __name__ == "__main__":
    unittest.main()
