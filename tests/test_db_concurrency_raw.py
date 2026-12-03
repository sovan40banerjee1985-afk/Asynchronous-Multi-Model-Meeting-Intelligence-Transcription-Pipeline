"""Executable specification of the database-level concurrency design, using only stdlib sqlite3 and real threads.

These use the same SQL shapes the repository issues (admission-gate UPDATE first, guarded status UPDATEs derived from
the state machine, a unique (owner, idempotency_key) index) together with the real pure decision logic
(`domain.admission.decide`, `domain.state_machine`). The ORM-level versions are in test_concurrency.py (CI).

On PostgreSQL the gate works through the row lock taken by UPDATE (a second UPDATE of the same row blocks until the first
transaction ends); on SQLite through the database write lock. The behaviour asserted here is the same.
"""
import sqlite3
import threading
import time

from app.domain.admission import AdmissionInputs, decide
from app.domain.entities import JobStatus as S
from app.domain.state_machine import legal_sources

MB = 1 << 20
ACTIVE = ("uploading", "queued", "running")


def connect(path):
    # legacy pysqlite transaction handling, exactly like SQLAlchemy's default: BEGIN is emitted before the first
    # INSERT/UPDATE/DELETE, NOT before a SELECT
    # NB: do not run `PRAGMA journal_mode=WAL` here and leave its result row unfetched: that keeps a read snapshot open,
    # and SQLite then refuses to upgrade the connection to a writer ("database is locked") instead of waiting.
    # WAL is persistent in the database file, so it is set once in init().
    return sqlite3.connect(path, timeout=15, check_same_thread=False)


def init(path):
    c = connect(path)
    c.execute("PRAGMA journal_mode=WAL").fetchall()
    c.executescript("""
        CREATE TABLE admission_gate (id INTEGER PRIMARY KEY, counter INTEGER NOT NULL);
        INSERT INTO admission_gate VALUES (1, 0);
        CREATE TABLE jobs (id INTEGER PRIMARY KEY AUTOINCREMENT, owner TEXT, status TEXT, upload_bytes INTEGER DEFAULT 0,
                           idem TEXT, cancel_requested INTEGER DEFAULT 0, attempts INTEGER DEFAULT 0);
        CREATE UNIQUE INDEX uq_owner_idem ON jobs(owner, idem);
    """)
    c.commit()
    c.close()


def run_threads(n, target):
    barrier, results = threading.Barrier(n), [None] * n

    def wrap(i):
        barrier.wait()
        results[i] = target(i)

    ts = [threading.Thread(target=wrap, args=(i,)) for i in range(n)]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    return results


def count(c, sql, *a):
    return c.execute(sql, a).fetchone()[0]


# ------------------------------------------------------------------ the bug being fixed, shown for real
def test_check_then_insert_without_a_gate_exceeds_the_limit(tmp_path):
    path = str(tmp_path / "a.db")
    init(path)
    LIMIT, N = 3, 12
    seen = threading.Barrier(N)

    def naive(i):
        c = connect(path)
        active = count(c, "SELECT count(*) FROM jobs WHERE status IN ('uploading','queued','running')")
        seen.wait()                       # every request has now read the count BEFORE anyone inserted
        if active >= LIMIT:
            return False
        c.execute("INSERT INTO jobs(owner, status) VALUES (?, 'uploading')", (f"u{i}",))
        c.commit()
        return True

    wins = sum(run_threads(N, naive))
    assert wins == N and wins > LIMIT     # all 12 were admitted into a queue of 3: the race the review described


# ------------------------------------------------------------------ the fix
def admit(path, owner, *, requested=1 * MB, max_queue=3, per_user=100, quota=10_000 * MB, key=None, hold=0.01):
    """reserve(): gate FIRST, then read counts, decide, insert, commit. Mirrors JobService.reserve."""
    c = connect(path)
    try:
        assert c.execute("UPDATE admission_gate SET counter = counter + 1 WHERE id = 1").rowcount == 1
        if key and (row := c.execute("SELECT id FROM jobs WHERE owner=? AND idem=?", (owner, key)).fetchone()):
            c.rollback()
            return ("replay", row[0])
        d = decide(AdmissionInputs(
            active_total=count(c, "SELECT count(*) FROM jobs WHERE status IN ('uploading','queued','running')"),
            active_for_owner=count(c, "SELECT count(*) FROM jobs WHERE owner=? AND status IN ('uploading','queued','running')", owner),
            used_bytes_24h=count(c, "SELECT coalesce(sum(upload_bytes),0) FROM jobs WHERE owner=?", owner),
            requested_bytes=requested, max_queue_depth=max_queue, max_active_per_user=per_user, quota_bytes=quota))
        if d is not None:
            c.rollback()
            return ("denied", d.value)
        time.sleep(hold)                  # widen the critical section: without mutual exclusion this WOULD race
        cur = c.execute("INSERT INTO jobs(owner, status, upload_bytes, idem) VALUES (?, 'uploading', ?, ?)", (owner, requested, key))
        c.commit()
        return ("ok", cur.lastrowid)
    finally:
        c.close()


def test_gate_makes_queue_depth_exact_under_concurrency(tmp_path):
    path = str(tmp_path / "b.db")
    init(path)
    out = run_threads(12, lambda i: admit(path, f"user{i}", max_queue=3))
    assert [o[0] for o in out].count("ok") == 3
    assert {o[1] for o in out if o[0] == "denied"} == {"queue_full"}
    assert count(connect(path), "SELECT count(*) FROM jobs") == 3


def test_gate_makes_per_user_limit_exact(tmp_path):
    path = str(tmp_path / "c.db")
    init(path)
    out = run_threads(8, lambda i: admit(path, "same-user", per_user=2, max_queue=100))
    assert [o[0] for o in out].count("ok") == 2 and {o[1] for o in out if o[0] == "denied"} == {"too_many_active"}


def test_gate_makes_quota_exact_including_inflight_reservations(tmp_path):
    path = str(tmp_path / "d.db")
    init(path)
    # quota 10 MB, every request reserves 4 MB: only two fit, even though nothing has finished uploading yet
    out = run_threads(6, lambda i: admit(path, "same-user", requested=4 * MB, quota=10 * MB, max_queue=100))
    assert [o[0] for o in out].count("ok") == 2 and {o[1] for o in out if o[0] == "denied"} == {"quota_exceeded"}


def test_review_scenario_490_of_500_then_200_without_content_length(tmp_path):
    path = str(tmp_path / "e.db")
    init(path)
    c = connect(path)
    c.execute("INSERT INTO jobs(owner, status, upload_bytes) VALUES ('u','done',?)", (490 * MB,))
    c.commit()
    # no Content-Length: the route reserves the WORST CASE (max request size), not zero
    worst_case = 300 * MB
    assert admit(path, "u", requested=worst_case, quota=500 * MB) == ("denied", "quota_exceeded")
    assert admit(path, "u", requested=5 * MB, quota=500 * MB)[0] == "ok"        # an honest small upload still fits


def test_same_idempotency_key_creates_exactly_one_job_under_concurrency(tmp_path):
    path = str(tmp_path / "f.db")
    init(path)
    out = run_threads(10, lambda i: admit(path, "alice", key="7c9e1f2a-aaaa-bbbb", max_queue=100))
    assert [o[0] for o in out].count("ok") == 1 and [o[0] for o in out].count("replay") == 9
    assert len({o[1] for o in out}) == 1                                         # everyone got the SAME job id
    assert count(connect(path), "SELECT count(*) FROM jobs WHERE idem='7c9e1f2a-aaaa-bbbb'") == 1


def test_idempotency_is_per_user_and_null_keys_never_collide(tmp_path):
    path = str(tmp_path / "g.db")
    init(path)
    assert admit(path, "alice", key="shared-key-123", max_queue=100)[0] == "ok"
    assert admit(path, "bob", key="shared-key-123", max_queue=100)[0] == "ok"      # different owner: different job
    assert [admit(path, "alice", key=None, max_queue=100)[0] for _ in range(3)] == ["ok"] * 3   # no header: no uniqueness


def test_unique_index_is_the_backstop_even_without_the_gate(tmp_path):
    path = str(tmp_path / "h.db")
    init(path)

    def bypass_gate(i):
        c = connect(path)
        try:
            c.execute("INSERT INTO jobs(owner, status, idem) VALUES ('alice','uploading','k-123456789')")
            c.commit()
            return True
        except sqlite3.IntegrityError:
            c.rollback()   # a failed statement leaves its transaction OPEN (holding the write lock) until rolled back
            return False
        finally:
            c.close()

    assert sum(run_threads(8, bypass_gate)) == 1


# ------------------------------------------------------------------ guarded transitions: exactly one writer wins
def transition(c, job_id, to, from_=None, extra=""):
    sources = ",".join(f"'{s.value}'" for s in legal_sources(to, from_))
    cur = c.execute(f"UPDATE jobs SET status=? {extra} WHERE id=? AND status IN ({sources})", (to.value, job_id))
    c.commit()
    return cur.rowcount == 1


def new_job(path, status):
    c = connect(path)
    jid = c.execute("INSERT INTO jobs(owner, status) VALUES ('u', ?)", (status,)).lastrowid
    c.commit()
    return jid


def test_completion_cancel_and_error_race_has_exactly_one_winner(tmp_path):
    path = str(tmp_path / "i.db")
    init(path)
    targets = [S.DONE, S.CANCELLED, S.ERROR]
    for _ in range(25):
        jid = new_job(path, "running")

        def attempt(i):
            return targets[i], transition(connect(path), jid, targets[i], from_=[S.RUNNING])

        results = run_threads(3, attempt)
        winners = [t for t, ok in results if ok]
        assert len(winners) == 1, results
        assert count(connect(path), "SELECT status FROM jobs WHERE id=?", jid) == winners[0].value


def test_claim_versus_cancel_of_a_queued_job_has_exactly_one_winner(tmp_path):
    path = str(tmp_path / "j.db")
    init(path)
    for _ in range(25):
        jid = new_job(path, "queued")

        def claim():
            c = connect(path)
            cur = c.execute("UPDATE jobs SET status='running', attempts=attempts+1 WHERE id=? AND status='queued' AND cancel_requested=0", (jid,))
            c.commit()
            return cur.rowcount == 1

        out = run_threads(2, lambda i: ("claim", claim()) if i == 0 else ("cancel", transition(connect(path), jid, S.CANCELLED, from_=[S.QUEUED])))
        assert sum(ok for _, ok in out) == 1, out
        status = count(connect(path), "SELECT status FROM jobs WHERE id=?", jid)
        assert status == ("running" if dict(out)["claim"] else "cancelled")


def test_a_finished_job_can_never_be_cancelled_or_revived(tmp_path):
    path = str(tmp_path / "k.db")
    init(path)
    c = connect(path)
    for status in ("done", "error", "cancelled"):
        jid = new_job(path, status)
        for target in (S.CANCELLED, S.DONE, S.ERROR, S.QUEUED, S.RUNNING):
            try:
                moved = transition(c, jid, target)
            except ValueError:
                moved = False           # asking for a transition that is never legal is rejected even before SQL
            assert not moved
        assert count(c, "SELECT status FROM jobs WHERE id=?", jid) == status


def test_duplicate_delivery_only_one_worker_claims(tmp_path):
    path = str(tmp_path / "l.db")
    init(path)
    jid = new_job(path, "queued")

    def claim(i):
        c = connect(path)
        cur = c.execute("UPDATE jobs SET status='running', attempts=attempts+1 WHERE id=? AND status='queued'", (jid,))
        c.commit()
        return cur.rowcount == 1

    assert sum(run_threads(6, claim)) == 1
    assert count(connect(path), "SELECT attempts FROM jobs WHERE id=?", jid) == 1
