"""Tests for ui/voice.py with a fake speech engine (no sound, no pyttsx3 needed).

Run from the project root:  python -m unittest -v
"""

import threading
import time
import unittest
from unittest import mock

from ui import voice as voice_module
from ui.voice import Voice


class FakeEngines:
    """Stands in for _make_engine. `plan` lists what each successive engine does with
    its sentence: "ok", "raise" or "hang"; engines after the list are always "ok"."""

    def __init__(self, plan=()):
        self.plan = list(plan)
        self.spoken: list[str] = []
        self.built = 0
        self.lock = threading.Lock()
        self.release = threading.Event()  # lets hung engines finish at the end of a test

    def __call__(self, rate, volume):
        with self.lock:
            behaviour = self.plan[self.built] if self.built < len(self.plan) else "ok"
            self.built += 1
        outer = self

        class Engine:
            runs = 0

            def say(self, text):
                self.text = text

            def runAndWait(self):
                # Real pyttsx3/SAPI5: a second runAndWait() on one engine stays silent.
                if self.runs:
                    return
                self.runs += 1
                if behaviour == "raise":
                    raise RuntimeError("SAPI went away")
                if behaviour == "hang":
                    outer.release.wait(30)
                    return
                outer.spoken.append(self.text)

        return Engine()


class TestVoiceRecovers(unittest.TestCase):
    def run_voice(self, plan, sentences, wait=3.0):
        fake = FakeEngines(plan)
        with mock.patch.object(voice_module, "_make_engine", fake):
            voice = Voice(timeout_base=0.3, timeout_per_word=0.0)
            for sentence in sentences:
                voice.say(sentence)
                deadline = time.time() + wait
                while time.time() < deadline and sentence not in fake.spoken:
                    time.sleep(0.01)
            voice.close(timeout=1)
        fake.release.set()
        return fake

    def test_speaks_every_sentence_on_a_fresh_engine(self):
        fake = self.run_voice([], ["Knight to F3.", "Pawn to E4."])
        self.assertEqual(fake.spoken, ["Knight to F3.", "Pawn to E4."])
        self.assertGreaterEqual(fake.built, 2)  # never reuses an engine

    def test_exception_is_retried_and_later_sentences_still_spoken(self):
        # Used to kill the worker thread: the voice then stayed silent for the whole game.
        fake = self.run_voice(["raise"], ["Knight to F3.", "Pawn to E4."])
        self.assertEqual(fake.spoken, ["Knight to F3.", "Pawn to E4."])

    def test_hanging_engine_is_abandoned_and_retried(self):
        # Used to block the worker thread forever.
        fake = self.run_voice(["hang"], ["Knight to F3.", "Pawn to E4."])
        self.assertEqual(fake.spoken, ["Knight to F3.", "Pawn to E4."])

    def test_two_failures_drop_one_sentence_but_not_the_next(self):
        fake = self.run_voice(["raise", "raise"], ["Lost sentence.", "Next sentence."], wait=1.5)
        self.assertEqual(fake.spoken, ["Next sentence."])

    def test_muted_voice_says_nothing(self):
        fake = FakeEngines()
        with mock.patch.object(voice_module, "_make_engine", fake):
            voice = Voice(enabled=False)
            voice.say("Silent.")
            time.sleep(0.2)
            voice.close(timeout=1)
        self.assertEqual(fake.spoken, [])


if __name__ == "__main__":
    unittest.main()
