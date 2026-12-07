
"""Persistent speaker profile API."""
from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Request,
    UploadFile,
    status,
)

from app.api.deps import (
    current_user,
    get_db,
    get_settings,
    rate_limit_user,
)
from app.core.config import Settings
from app.core.crypto import secure_delete
from app.db.models import User
from app.infra import media
from app.schemas.speakers import SpeakerProfileOut
from app.services.speakers import delete_profile, list_profiles


router = APIRouter(
    prefix="/api/speakers",
    tags=["speakers"],
    dependencies=[
        Depends(
            rate_limit_user(
                "speaker_profiles",
                limit_attr="rl_api_per_min",
                window_s=60,
            )
        )
    ],
)


@router.get("", response_model=list[SpeakerProfileOut])
def get_speaker_profiles(
    request: Request,
    user: User = Depends(current_user),
    db=Depends(get_db),
) -> list[dict]:
    return list_profiles(db, user, request.app.state.cipher)


@router.post("", status_code=status.HTTP_202_ACCEPTED)
async def register_speaker_profile(
    request: Request,
    name: str = Form(..., min_length=1, max_length=60),
    consent: bool = Form(False),
    sample: UploadFile = File(...),
    user: User = Depends(current_user),
    settings: Settings = Depends(get_settings),
):
    if not consent:
        raise HTTPException(
            status_code=400,
            detail="Explicit consent is required",
        )

    cleaned = " ".join(name.split())
    if not cleaned:
        raise HTTPException(
            status_code=422,
            detail="Speaker name cannot be empty",
        )

    suffix = Path(sample.filename or "").suffix.lower()
    if suffix not in media.allowed_extensions():
        raise HTTPException(
            status_code=415,
            detail="Unsupported voice sample file type",
        )

    workdir = settings.data_dir / "speaker-profile-tmp"
    workdir.mkdir(parents=True, exist_ok=True, mode=0o700)

    raw = workdir / f"{uuid.uuid4().hex}{suffix}"

    try:
        total = 0

        with raw.open("xb") as target:
            while chunk := await sample.read(1024 * 1024):
                total += len(chunk)

                if total > settings.max_sample_mb * (1 << 20):
                    raise HTTPException(
                        status_code=413,
                        detail="Voice sample is too large",
                    )

                target.write(chunk)

        request.app.state.dispatcher.dispatch_speaker_profile(
            sample_path=str(raw),
            user_id=user.id,
            tenant_id=user.tenant_id,
            name=cleaned,
        )

        return {
            "status": "queued",
            "message": "Speaker registration queued",
            "name": cleaned,
        }

    except Exception:
        secure_delete(raw, settings.secure_delete_passes)
        raise

    finally:
        await sample.close()


@router.delete(
    "/{profile_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def remove_speaker_profile(
    profile_id: str,
    user: User = Depends(current_user),
    db=Depends(get_db),
) -> None:
    if not delete_profile(db, user, profile_id):
        raise HTTPException(
            status_code=404,
            detail="Speaker profile not found",
        )

    db.commit()
