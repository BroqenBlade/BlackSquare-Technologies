"""Copy text to, and read text from, the Windows clipboard (no extra packages).

Copy uses the `clip` program that ships with Windows (the result stays on the clipboard
after our program exits). Reading uses tkinter, which comes with Python: a hidden
window is opened for a moment just to ask the clipboard for its text.
"""

import subprocess


def copy_text(text: str) -> bool:
    """Put text (ASCII, e.g. a FEN) on the clipboard. False if that didn't work."""
    try:
        subprocess.run(["clip"], input=text.encode("ascii"), check=True, timeout=5)
        return True
    except (OSError, subprocess.SubprocessError, UnicodeEncodeError):
        return False


def paste_text() -> str | None:
    """The clipboard's text, or None if it is empty, not text, or can't be read."""
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        try:
            return root.clipboard_get()
        finally:
            root.destroy()
    except Exception:  # tkinter.TclError (nothing/not text), or no tkinter
        return None
