"""Speak short sentences aloud, without freezing the camera view.

Uses pyttsx3, which drives the voices built into the operating system (on Windows:
SAPI5, e.g. "Microsoft David"). It works offline.

Speaking takes a second or two and blocks while it talks, so it runs on background
threads. The Windows speech system expects to be used from the thread that created
the engine, so each engine is created and used on its own thread.

Why one fresh engine per sentence (the voice used to stop for good after a while):
  * A long-lived pyttsx3 engine can go stale (audio device changed or went to sleep,
    SAPI in a bad state). Speech then fails with an exception, or never returns.
  * The old code had one worker thread for everything: an exception killed it, and a
    hang blocked it. Either way every later sentence was silently lost.
Now every sentence gets a brand-new engine on its own thread, and the supervisor waits
for it with a time limit. If it fails or hangs, that engine is abandoned and the
sentence is retried once on another fresh one. Building an engine takes a fraction of a
second, so the next one is built in advance while the program is idle.

Do NOT "warm up" an engine by speaking a blank sentence first: on Windows the next
runAndWait() then returns at once and the real sentence is never spoken (tested).
One engine = exactly one runAndWait().
"""

import queue
import threading


def _make_engine(rate: int, volume: float):
    """A brand-new pyttsx3 engine.

    Not pyttsx3.init(): that returns the engine it created before (a stale or stuck
    one), which is exactly what we want to get rid of.
    """
    from pyttsx3.engine import Engine
    engine = Engine()
    engine.setProperty("rate", rate)      # words per minute (default ~200)
    engine.setProperty("volume", volume)  # 0.0 to 1.0
    return engine


class _Speaker:
    """One engine on one thread, used for one sentence, then thrown away."""

    def __init__(self, rate: int, volume: float):
        self._rate, self._volume = rate, volume
        self._text: queue.Queue[str | None] = queue.Queue(maxsize=1)
        self._done = threading.Event()
        self.error: BaseException | None = None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        try:
            engine = _make_engine(self._rate, self._volume)  # built while idle
            text = self._text.get()                          # then wait for the sentence
            if text is not None:
                engine.say(text)
                engine.runAndWait()
        except BaseException as err:  # any failure ends up in self.error, never kills the app
            self.error = err
        finally:
            self._done.set()

    def speak(self, text: str, timeout: float) -> bool:
        """Speak and wait. False if it failed or took longer than `timeout` seconds."""
        self._text.put(text)
        return self._done.wait(timeout) and self.error is None

    def discard(self) -> None:
        """Let an unused speaker's thread end."""
        try:
            self._text.put_nowait(None)
        except queue.Full:
            pass


class Voice:
    def __init__(self, enabled: bool = True, rate: int = 170, volume: float = 1.0,
                 timeout_base: float = 8.0, timeout_per_word: float = 0.7):
        self.enabled = enabled
        self.available = True
        self._rate, self._volume = rate, volume
        self._timeout_base, self._timeout_per_word = timeout_base, timeout_per_word
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def say(self, text: str) -> None:
        """Speak text (unless muted). Anything not yet spoken is dropped first, so
        the voice never lags behind the game."""
        if not (self.enabled and self.available):
            return
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put(text)

    def toggle(self) -> bool:
        self.enabled = not self.enabled
        return self.enabled

    def close(self, timeout: float = 3) -> None:
        """Stop after the sentence being spoken (and any queued one)."""
        self._queue.put(None)
        self._thread.join(timeout=timeout)

    # ------------------------------------------------------------------ supervisor

    def _new_speaker(self) -> _Speaker:
        return _Speaker(self._rate, self._volume)

    def _run(self) -> None:
        try:
            import pyttsx3  # noqa: F401  (only checking that it is installed)
        except ImportError as err:  # no speech library: keep the program running, silently
            print(f"Voice unavailable ({err}). Moves will only be shown on screen.")
            self.available = False
            return
        speaker = self._new_speaker()  # engine built in advance, ready for the first sentence
        while True:
            text = self._queue.get()
            if text is None:
                speaker.discard()
                break
            timeout = self._timeout_base + self._timeout_per_word * len(text.split())
            for attempt in (1, 2):
                if speaker.speak(text, timeout):
                    speaker = self._new_speaker()  # build the next engine while idle
                    break
                reason = repr(speaker.error) if speaker.error else f"no answer after {timeout:.0f}s"
                print(f"Voice: speech failed ({reason})."
                      + (" Retrying with a fresh engine." if attempt == 1 else " Giving up on this sentence."))
                speaker = self._new_speaker()  # the failed engine is abandoned, never reused
