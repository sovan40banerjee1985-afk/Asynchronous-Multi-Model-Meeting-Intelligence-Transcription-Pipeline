"""The evaluation CLIs run end to end and gate by exit code, with FAKE models and SYNTHETIC data.

This protects the tooling itself (manifest parsing, trial building, sweeps, the generate path through the real
MinutesWriter, report files, exit codes). It says nothing about real model quality: for that run the scripts on real
recordings (see docs/TESTING_RUNBOOK.md).
"""
import contextlib
import importlib
import io
import json
import struct
import sys
import types
import wave
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from app.domain.entities import Turn

CASES = Path(__file__).resolve().parent.parent / "eval" / "cases"


@contextlib.contextmanager
def fake_models(settings, registry_cls, script):
    """Swap the settings + model registry for fakes while importing/running one script, then restore everything."""
    names = ["app.core.config", "app.infra.ml.registry", f"scripts.{script}"]
    saved = {n: sys.modules.get(n) for n in names}
    cfg = types.ModuleType("app.core.config")
    cfg.get_settings = lambda: settings
    reg = types.ModuleType("app.infra.ml.registry")
    reg.ModelRegistry = registry_cls
    sys.modules["app.core.config"], sys.modules["app.infra.ml.registry"] = cfg, reg
    sys.modules.pop(f"scripts.{script}", None)
    try:
        yield importlib.import_module(f"scripts.{script}")
    finally:
        for n, old in saved.items():
            if old is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = old


def run(module, argv):
    old, buf = sys.argv, io.StringIO()
    sys.argv = ["script", *argv]
    try:
        with contextlib.redirect_stdout(buf):
            try:
                rc = module.main()
            except SystemExit as e:
                rc = e.code
    finally:
        sys.argv = old
    return rc, buf.getvalue()


def make_wav(path: Path, secs: int = 4) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(struct.pack("<h", 0) * 16000 * secs)


# ---------------------------------------------------------------------- speaker calibration
def calibration_dataset(tmp_path, *, clip_noise, confusable_pair):
    rng = np.random.default_rng(7)
    bases = [rng.normal(size=32) for _ in range(8)]
    if confusable_pair:
        bases[1] = 0.8 * bases[0] + 0.2 * bases[1]                         # two people who sound alike
    people = []
    for i in range(8):
        make_wav(tmp_path / f"p{i}_enroll.wav")
        clips = []
        for k in range(3):
            make_wav(tmp_path / f"p{i}_c{k}.wav")
            clips.append(f"p{i}_c{k}.wav")
        people.append({"name": f"person{i}", "enroll": f"p{i}_enroll.wav", "clips": clips})
    (tmp_path / "manifest.json").write_text(json.dumps({"people": people}))

    class Embedder:
        def embed_crop(self, path, start, end):
            stem = Path(path).stem
            noise = 0.1 if "enroll" in stem else clip_noise
            return bases[int(stem[1])] + np.random.default_rng(zlib.crc32(stem.encode())).normal(scale=noise, size=32)

    class Registry:
        def __init__(self, cfg): ...
        def embedder(self): return Embedder()  # noqa: E704

    return Registry


SETTINGS = SimpleNamespace(match_threshold=0.35, match_margin=0.05, embedding_id="FAKE", diarization_id="FAKE")


def test_calibration_separable_speakers_get_a_recommendation_and_exit_0(tmp_path):
    registry = calibration_dataset(tmp_path, clip_noise=0.15, confusable_pair=False)
    with fake_models(SETTINGS, registry, "calibrate_threshold") as cal:
        rc, out = run(cal, [str(tmp_path / "manifest.json"), "--out", str(tmp_path / "r.json"), "--max-harmful-rate", "0.01"])
    report = json.loads((tmp_path / "r.json").read_text())
    assert rc == 0 and "RECOMMENDED: MATCH_THRESHOLD=" in out
    assert report["trials"] == 8 * 3 * 2 and len(report["grid"]) == 10 * 5      # closed-set + open-set, full grid
    rec = report["recommended"]
    assert rec["harmful_rate"] <= 0.01 and rec["correct_rate"] > 0.9


def test_calibration_refuses_when_no_setting_is_safe_and_says_why(tmp_path):
    registry = calibration_dataset(tmp_path, clip_noise=0.9, confusable_pair=True)   # noisy clips + a confusable pair
    with fake_models(SETTINGS, registry, "calibrate_threshold") as cal:
        rc, out = run(cal, [str(tmp_path / "manifest.json"), "--out", str(tmp_path / "r.json"), "--max-harmful-rate", "0.0"])
    report = json.loads((tmp_path / "r.json").read_text())
    assert rc == 2 and "NO SETTING IS SAFE ENOUGH" in out and report["recommended"] is None
    assert "NOT SAFE" in report["verdict"] or "within the harm budget" in report["verdict"]


def test_calibration_needs_at_least_three_people(tmp_path):
    (tmp_path / "m.json").write_text(json.dumps({"people": [{"name": "a", "enroll": "x.wav", "clips": []}] * 2}))
    with fake_models(SETTINGS, lambda cfg: SimpleNamespace(embedder=lambda: None), "calibrate_threshold") as cal:
        rc, _ = run(cal, [str(tmp_path / "m.json")])
    assert rc != 0


# ---------------------------------------------------------------------- diarization
def rttm(turns):
    return "".join(f"SPEAKER m 1 {t.start:.2f} {t.end - t.start:.2f} <NA> <NA> {t.speaker} <NA> <NA>\n" for t in turns)


def test_diarization_report_and_der_gate(tmp_path):
    ref = [Turn(0, 20, "A"), Turn(20, 45, "B"), Turn(45, 60, "A")]
    for n in ("m1", "m2"):
        (tmp_path / f"{n}.rttm").write_text(rttm(ref))
        make_wav(tmp_path / f"{n}.wav")
    (tmp_path / "man.json").write_text(json.dumps([{"audio": "m1.wav", "rttm": "m1.rttm", "num_speakers": 2},
                                                   {"audio": "m2.wav", "rttm": "m2.rttm"}]))

    class Diar:
        def diarize(self, wav, n):
            if wav.name == "m1.wav":
                return [Turn(0.3, 20.2, "S0"), Turn(20.2, 45.1, "S1"), Turn(45.1, 60, "S0")]   # tiny boundary errors
            return [Turn(0, 60, "S0")]                                                          # two speakers collapsed into one

    registry = lambda cfg: SimpleNamespace(diarizer=lambda: Diar())  # noqa: E731
    with fake_models(SETTINGS, registry, "evaluate_diarization") as dia:
        rc_ok, out = run(dia, [str(tmp_path / "man.json"), "--out", str(tmp_path / "der.json"), "--max-der", "0.5"])
        rc_bad, _ = run(dia, [str(tmp_path / "man.json"), "--out", str(tmp_path / "der.json"), "--max-der", "0.05"])
    rep = json.loads((tmp_path / "der.json").read_text())
    assert rc_ok == 0 and rc_bad == 1
    assert rep["files"][0]["der"] < 0.02 and 0.35 < rep["files"][1]["der"] < 0.45          # 25 s of 60 s confused ~ 41.7 %
    assert rep["files"][1]["speakers_ref"] == 2 and rep["files"][1]["speakers_hyp"] == 1
    assert 0.15 < rep["pooled_der"] < 0.25 and "POOLED DER" in out


# ---------------------------------------------------------------------- minutes: generate path through the real MinutesWriter
GOOD1 = {"summary": "Launch planning.", "discussion_points": ["Build"], "decisions": ["Launch the dashboard on Friday the twelfth"],
         "action_items": [{"action": "Send the final screenshots to Chen", "owner": "Ben", "deadline": "Wednesday"},
                          {"action": "Fix the export bugs before launch", "owner": "Ben", "deadline": "before launch"}]}
GOOD2 = {"summary": "Vendor.", "discussion_points": ["Vendors"], "decisions": ["Use Stripe for the payment integration for now and revisit Adyen next year"],
         "action_items": [{"action": "Open the Stripe account and share the credentials with Farid", "owner": "Eli", "deadline": "Monday"},
                          {"action": "Draft the integration plan", "owner": "Farid", "deadline": "end of next week"}]}
GOOD3 = {"summary": "Brainstorm.", "discussion_points": ["Onboarding"], "decisions": [], "action_items": []}
BAD2 = {**GOOD2, "decisions": ["Go with Adyen for the payment integration"]}
BAD3 = {**GOOD3, "action_items": [{"action": "Hugo to analyze the funnel numbers", "owner": "Hugo", "deadline": "Friday"}]}
WRITER = SimpleNamespace(long_transcript_tokens=6000, chunk_tokens=3500, chunk_overlap_tokens=300, context_notes_chars=2400,
                         llm_max_new_tokens=1800, llm_chunk_max_new_tokens=700)
GATES = ["--max-hallucinated-decisions", "0", "--max-invented-deadlines", "0", "--max-hallucinated-actions", "0",
         "--min-decision-f1", "0.8", "--min-action-f1", "0.7"]


def minutes_registry(answers):
    class Llm:
        def count_tokens(self, t): return len(t.split())  # noqa: E704

        def generate(self, messages, *, max_new_tokens, on_token=None):
            text = messages[-1]["content"]
            key = "dashboard" if "dashboard" in text else "Adyen" if "Adyen" in text else "onboarding"
            return json.dumps(answers[key])

    return lambda cfg: SimpleNamespace(llm=lambda: Llm())


def run_minutes(tmp_path, answers, *gates):
    with fake_models(WRITER, minutes_registry(answers), "evaluate_minutes") as em:
        return run(em, ["--cases", str(CASES), "--out", str(tmp_path / "m.json"), *gates])


def test_generate_path_passes_every_gate_when_the_model_is_right(tmp_path):
    rc, out = run_minutes(tmp_path, {"dashboard": GOOD1, "Adyen": GOOD2, "onboarding": GOOD3}, *GATES)
    assert rc == 0 and "ALL GATES PASSED" in out
    assert json.loads((tmp_path / "m.json").read_text())["aggregate"]["clean_cases"] == 3


def test_generate_path_fails_on_a_reversed_decision(tmp_path):
    rc, out = run_minutes(tmp_path, {"dashboard": GOOD1, "Adyen": BAD2, "onboarding": GOOD3}, *GATES)
    assert rc == 1 and "GATE FAILED: hallucinated_decisions" in out and "MISSED decision" in out


def test_generate_path_fails_on_an_invented_action_item_when_nothing_was_agreed(tmp_path):
    """The case-03 failure mode: only the hallucinated-actions gate reliably catches it."""
    rc, out = run_minutes(tmp_path, {"dashboard": GOOD1, "Adyen": GOOD2, "onboarding": BAD3}, *GATES)
    assert rc == 1 and "GATE FAILED: hallucinated_action_items" in out
    only_old_gates = ["--max-hallucinated-decisions", "0", "--max-invented-deadlines", "0", "--min-decision-f1", "0.8",
                      "--min-action-f1", "0.7"]
    rc_old, _ = run_minutes(tmp_path, {"dashboard": GOOD1, "Adyen": GOOD2, "onboarding": BAD3}, *only_old_gates)
    assert rc_old == 0          # documents WHY the extra gate exists: the invented item alone does not move pooled F1 enough
