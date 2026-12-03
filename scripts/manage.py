"""Operational commands.

  python -m scripts.manage create-admin --tenant "Acme" --email admin@acme.com
  python -m scripts.manage rotate-keys          # re-encrypt stored content under the newest key
  python -m scripts.manage purge-now            # run the retention sweep immediately
"""
from __future__ import annotations

import argparse
import getpass
import sys
from datetime import UTC, datetime

from app.core.config import get_settings
from app.core.crypto import FieldCipher
from app.core.security import hash_password, validate_password_strength
from app.db.base import make_engine, make_session_factory, session_scope
from app.db.models import Job, Tenant, User
from app.services.audit import AuditService
from app.services.retention import purge_expired
from app.services.storage import JobStorage


def create_admin(args: argparse.Namespace) -> int:
    cfg = get_settings()
    try:  # same validation the login endpoint applies, so we never create an admin who cannot sign in
        from email_validator import EmailNotValidError, validate_email
        args.email = validate_email(args.email, check_deliverability=False).normalized
    except ImportError:
        pass
    except EmailNotValidError as e:
        print(f"Invalid email: {e}", file=sys.stderr)
        return 1
    pw = getpass.getpass("Password: ")
    if (problem := validate_password_strength(pw)) or pw != getpass.getpass("Repeat: "):
        print(problem or "Passwords do not match", file=sys.stderr)
        return 1
    sf = make_session_factory(make_engine(cfg.database_url))
    with session_scope(sf) as s:
        now = datetime.now(UTC)
        t = Tenant(name=args.tenant, retention_hours=cfg.default_retention_hours, created_at=now)
        s.add(t)
        s.flush()
        u = User(tenant_id=t.id, email=args.email.lower(), role="admin", created_at=now,
                 password_hash=hash_password(pw, cfg.bcrypt_rounds))
        s.add(u)
        s.flush()
        AuditService(s).log("admin.cli_create_admin", user=u)
    print(f"Created tenant '{args.tenant}' with administrator {args.email}")
    return 0


def rotate_keys(_: argparse.Namespace) -> int:
    cfg = get_settings()
    cipher = FieldCipher(cfg.encryption_key_list)  # first key = new, the rest = old
    sf = make_session_factory(make_engine(cfg.database_url))
    n = 0
    with session_scope(sf) as s:
        for job in s.query(Job).filter(Job.purged_at.is_(None)).yield_per(100):
            for col in ("transcript_enc", "minutes_enc", "speaker_map_enc"):
                if (tok := getattr(job, col)):
                    setattr(job, col, cipher.rotate(tok))
            n += 1
    print(f"Re-encrypted {n} jobs. Once verified, remove the old key(s) from DATA_ENCRYPTION_KEYS.")
    return 0


def purge_now(_: argparse.Namespace) -> int:
    cfg = get_settings()
    sf = make_session_factory(make_engine(cfg.database_url))
    print(f"Purged {purge_expired(sf, JobStorage(cfg.jobs_dir, cfg.secure_delete_passes))} expired jobs")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("create-admin")
    a.add_argument("--tenant", required=True)
    a.add_argument("--email", required=True)
    a.set_defaults(fn=create_admin)
    sub.add_parser("rotate-keys").set_defaults(fn=rotate_keys)
    sub.add_parser("purge-now").set_defaults(fn=purge_now)
    args = p.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
