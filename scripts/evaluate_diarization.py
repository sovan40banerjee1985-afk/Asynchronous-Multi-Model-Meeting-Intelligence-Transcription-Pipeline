"""Measure diarization error rate (DER) of the configured pyannote pipeline against human-annotated references.

Manifest (JSON): [{"audio": "m1.wav", "rttm": "m1.rttm", "num_speakers": 3}, ...]  (paths relative to the manifest)

  python -m scripts.evaluate_diarization manifest.json --out der_report.json --max-der 0.20

DER = (missed speech + false alarm + speaker confusion) / reference speech, overlap-aware, with optimal speaker mapping.
Reported without a collar and with the conventional 0.25 s collar. Exit status 1 when the pooled DER exceeds --max-der.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.core.config import get_settings
from app.domain.evaluation import diarization_error_rate, parse_rttm
from app.infra.ml.registry import ModelRegistry


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--out", type=Path, default=Path("der_report.json"))
    ap.add_argument("--max-der", type=float, default=None)
    args = ap.parse_args()

    base = args.manifest.parent
    items = json.loads(args.manifest.read_text())
    diar = ModelRegistry(get_settings()).diarizer()
    rows, tot = [], {"missed": 0.0, "false_alarm": 0.0, "confusion": 0.0, "ref": 0.0, "c_err": 0.0, "c_ref": 0.0}
    for it in items:
        ref = parse_rttm((base / it["rttm"]).read_text())
        hyp = diar.diarize(base / it["audio"], it.get("num_speakers"))
        plain = diarization_error_rate(ref, hyp)
        collar = diarization_error_rate(ref, hyp, collar=0.25)
        rows.append({"audio": it["audio"], "der": plain.der, "der_collar_0.25": collar.der, "missed_s": plain.missed,
                     "false_alarm_s": plain.false_alarm, "confusion_s": plain.confusion, "speech_s": plain.reference_speech,
                     "speakers_ref": len({t.speaker for t in ref}), "speakers_hyp": len({t.speaker for t in hyp})})
        for k, v in (("missed", plain.missed), ("false_alarm", plain.false_alarm), ("confusion", plain.confusion), ("ref", plain.reference_speech)):
            tot[k] += v
        tot["c_err"] += collar.der * collar.reference_speech
        tot["c_ref"] += collar.reference_speech
        print(f"{it['audio']:<30} DER {plain.der:6.1%}  (collar 0.25: {collar.der:6.1%})  missed {plain.missed:.0f}s  "
              f"FA {plain.false_alarm:.0f}s  confusion {plain.confusion:.0f}s  speakers {rows[-1]['speakers_ref']}->{rows[-1]['speakers_hyp']}")
    pooled = (tot["missed"] + tot["false_alarm"] + tot["confusion"]) / tot["ref"] if tot["ref"] else 0.0
    pooled_c = tot["c_err"] / tot["c_ref"] if tot["c_ref"] else 0.0
    print(f"\nPOOLED DER {pooled:.1%}   with 0.25 s collar {pooled_c:.1%}   ({len(items)} files, {tot['ref'] / 60:.1f} min of speech)")
    args.out.write_text(json.dumps({"model": get_settings().diarization_id, "pooled_der": round(pooled, 4),
                                    "pooled_der_collar_0.25": round(pooled_c, 4), "files": rows}, indent=2))
    return 1 if args.max_der is not None and pooled > args.max_der else 0


if __name__ == "__main__":
    raise SystemExit(main())
