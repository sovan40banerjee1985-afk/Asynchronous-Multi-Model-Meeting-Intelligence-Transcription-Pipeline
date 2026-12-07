"""Schemas for persistent speaker profiles."""
from __future__ import annotations

from datetime import datetime
from pydantic import BaseModel


class SpeakerProfileOut(BaseModel):
    id: str
    name: str
    sample_seconds: float
    model_fingerprint: str
    created_at: datetime
    updated_at: datetime
