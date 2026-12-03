import random

from app.domain.calibration import equal_error_rate, far_at, frr_at, suggest_margin, summarize, threshold_for_far


def synth(seed=1, n=400):
    r = random.Random(seed)
    genuine = [r.gauss(0.65, 0.10) for _ in range(n)]
    impostor = [r.gauss(0.10, 0.12) for _ in range(n)]
    return genuine, impostor


def test_threshold_for_far_respects_target():
    g, i = synth()
    for target in (0.05, 0.01, 0.0):
        t = threshold_for_far(i, target)
        assert far_at(i, t) <= target


def test_eer_is_balanced_and_threshold_between_the_distributions():
    g, i = synth()
    op = equal_error_rate(g, i)
    assert abs(op.far - op.frr) < 0.03 and 0.1 < op.threshold < 0.65


def test_default_035_threshold_is_evaluated_not_assumed():
    g, i = synth()
    # With these synthetic distributions 0.35 happens to be fine; with overlapping ones it would not be.
    r = random.Random(2)
    g2 = [r.gauss(0.45, 0.15) for _ in range(500)]
    i2 = [r.gauss(0.25, 0.15) for _ in range(500)]
    assert far_at(i2, 0.35) > 0.1 or frr_at(g2, 0.35) > 0.1    # a weak embedding model: 0.35 is NOT safe


def test_suggest_margin():
    wrong = [0.01, 0.02, 0.03, 0.04, 0.12, 0.2]
    m = suggest_margin([0.3] * 10, wrong, target_wrong_accept=0.0)
    assert m > max(wrong)
    m = suggest_margin([0.3] * 10, wrong, target_wrong_accept=0.2)
    assert 0.12 <= m <= 0.2
    assert suggest_margin([0.3], [], 0.01) == 0.0


def test_summarize_shape():
    g, i = synth()
    s = summarize(g, i)
    assert s["eer"] < 0.05 and "0.01" in s["at_far"] and s["at_far"]["0.001"]["far"] <= 0.001
