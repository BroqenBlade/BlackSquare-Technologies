"""Tests for ui/clipboard.py. The real clipboard is never touched (it would overwrite
whatever the user copied): the system calls are replaced by fakes."""

import subprocess
import sys
import unittest
from unittest import mock

from ui.clipboard import copy_text, paste_text


class TestCopyText(unittest.TestCase):
    def test_sends_the_text_to_clip(self):
        with mock.patch("subprocess.run") as run:
            self.assertTrue(copy_text("4k3/8/8/8/8/8/8/4K3 w - - 0 1"))
        args, kwargs = run.call_args
        self.assertEqual(args[0], ["clip"])
        self.assertEqual(kwargs["input"], b"4k3/8/8/8/8/8/8/4K3 w - - 0 1")

    def test_failure_returns_false(self):
        with mock.patch("subprocess.run", side_effect=FileNotFoundError):
            self.assertFalse(copy_text("x"))
        with mock.patch("subprocess.run", side_effect=subprocess.CalledProcessError(1, "clip")):
            self.assertFalse(copy_text("x"))


class TestPasteText(unittest.TestCase):
    def test_returns_the_clipboard_text(self):
        root = mock.MagicMock()
        root.clipboard_get.return_value = "some fen"
        with mock.patch("tkinter.Tk", return_value=root):
            self.assertEqual(paste_text(), "some fen")
        root.destroy.assert_called_once()

    def test_empty_or_unreadable_clipboard_gives_none(self):
        root = mock.MagicMock()
        root.clipboard_get.side_effect = RuntimeError("CLIPBOARD selection doesn't exist")
        with mock.patch("tkinter.Tk", return_value=root):
            self.assertIsNone(paste_text())
        root.destroy.assert_called_once()


if __name__ == "__main__":
    unittest.main()
