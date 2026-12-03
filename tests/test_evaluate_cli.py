"""Run the real `scripts.evaluate_minutes` command (prediction mode: no model needed) and check its exit codes."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "eval" / "cases"


def gold_as_prediction(case_json: dict) -> dict:
    return {"minutes": {"summary": "s", "discussion_points": case_json["discussion_points"],
                        "decisions": case_json["decisions"], "action_items": case_json["action_items"],
                        "verification_notes": []},
            "attendees": case_json["attendees"]}


def write_predictions(directory: Path, mutate=None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for f in sorted(CASES.glob("*.json")):
        d = json.loads(f.read_text())
        pred = gold_as_prediction(d)
        if mutate:
            mutate(d["id"], pred)
        (directory / f"{d['id']}.json").write_text(json.dumps(pred))


def run(pred_dir: Path, out: Path, *gates: str):
    return subprocess.run([sys.executable, "-m", "scripts.evaluate_minutes", "--cases", str(CASES), "--predictions",
                           str(pred_dir), "--out", str(out), *gates], cwd=ROOT, capture_output=True, text=True)


def test_perfect_predictions_pass_all_gates(tmp_path):
    write_predictions(tmp_path / "p")
    r = run(tmp_path / "p", tmp_path / "r.json", "--max-hallucinated-decisions", "0", "--max-invented-deadlines", "0",
            "--min-decision-f1", "0.9", "--min-action-f1", "0.9")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ALL GATES PASSED" in r.stdout
    report = json.loads((tmp_path / "r.json").read_text())
    assert report["aggregate"]["clean_cases"] == 3 and report["aggregate"]["hallucinated_decisions"] == 0


def test_hallucinating_model_fails_the_gate_and_the_report_says_why(tmp_path):
    def worse(case_id, pred):
        m = pred["minutes"]
        if case_id == "01_product_launch":
            m["decisions"].append("Offer a thirty day free trial")                        # proposal promoted to a decision
            m["action_items"][1]["deadline"] = "Friday"                                     # wrong deadline
        if case_id == "02_reversed_decision":
            m["decisions"] = ["Go with Adyen for the payment integration"]                  # the reversed decision
        if case_id == "03_nothing_decided":
            m["action_items"].append({"action": "Hugo to analyze the funnel numbers", "owner": "Hugo", "deadline": "Friday"})

    write_predictions(tmp_path / "p", worse)
    r = run(tmp_path / "p", tmp_path / "r.json", "--max-hallucinated-decisions", "0", "--max-invented-deadlines", "0")
    assert r.returncode == 1
    assert "GATE FAILED: hallucinated_decisions" in r.stdout
    assert "restates a non-decision" in r.stdout and "Go with Adyen" in r.stdout
    assert "MISSED decision" in r.stdout                                                    # the real (reversed) decision was lost
    agg = json.loads((tmp_path / "r.json").read_text())["aggregate"]
    assert agg["trap_hits"] >= 2 and agg["hallucinated_action_items"] == 1 and agg["clean_cases"] == 0


def test_without_gates_the_command_only_reports(tmp_path):
    write_predictions(tmp_path / "p", lambda cid, p: p["minutes"]["decisions"].append("Buy a new office"))
    assert run(tmp_path / "p", tmp_path / "r.json").returncode == 0
