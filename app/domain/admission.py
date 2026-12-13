"""Admission control as a pure decision. The *atomicity* comes from the database (admission gate lock);
this function only decides, given numbers that were read while the lock was held."""
from __future__ import annotations

"""
Admission control as a pure decision.

The database admission gate lock provides atomicity.
This module only decides whether a job should be accepted,
using input values that were read while that lock was held.
"""

# this module implements Admission Control our MOM project

# its responsibility is to decide whether a new meeting-processing job should be accepted or jejected based on:
# 1. Global queue capacity
# 2. Maximum active jobs per user
# 3. User's upload quota

# Allows forward references in type annotations.

# dataclass automatically generates methods such as __init__.
from dataclasses import dataclass

# StrEnum creates enum values that also behave like strings.
from enum import StrEnum


# Represents the possible reasons why a job admission is rejected.
class Denial(StrEnum):

    # The entire system has reached its maximum queue capacity.
    QUEUE_FULL = "queue_full"

    # This user already has too many active jobs.
    TOO_MANY_ACTIVE = "too_many_active"

    # The user's upload quota would be exceeded.
    QUOTA_EXCEEDED = "quota_exceeded"


# Stores all the information required to make an admission decision.
# Collecting the decision data
# This class stores all the numbers required to decide whether a new job should be accepted
# this one is the package containing all the information needed for the decision
@dataclass(frozen=True)
class AdmissionInputs:

    # Total active jobs across the entire system.
    # Includes queued, running, and uploading jobs.
    active_total: int

    # Number of active jobs belonging to this particular user.
    active_for_owner: int

    # Total bytes used by this user during the last 24 hours.
    # Includes bytes reserved by uploads still in progress.
    used_bytes_24h: int

    # Size of the new upload being requested.
    requested_bytes: int

    # Maximum number of active jobs allowed across the system.
    max_queue_depth: int

    # Maximum number of active jobs allowed for one user.
    max_active_per_user: int

    # Maximum upload bytes allowed during the quota period.
    quota_bytes: int


# Decide whether a new meeting-processing job can be accepted.
# Returns a Denial reason when rejected, or None when accepted.

# this is the main function of the module
# its checks three things:
# 1. is global queue full ?
# 2. Has user reached active-job limit ?
# 3. Would upload exceed quota
def decide(i: AdmissionInputs) -> Denial | None:

    # Check the system-wide queue capacity first.
    if i.active_total >= i.max_queue_depth:
        return Denial.QUEUE_FULL

    # Check whether this user has reached their active-job limit.
    if i.active_for_owner >= i.max_active_per_user:
        return Denial.TOO_MANY_ACTIVE

    # Check whether the new upload would exceed the user's quota.
    if i.used_bytes_24h + i.requested_bytes > i.quota_bytes:
        return Denial.QUOTA_EXCEEDED

    # All admission checks passed.
    # None means the job may be accepted.
    return None


# Perform the final upload quota check once the actual upload size is known.
# This is useful when the original request did not include Content-Length.

# just for checking if user used all of it's daily quota
def decide_actual_upload(
    used_bytes_others_24h: int, # Previous 24-hours uploading usage, excluding the current job
    actual_bytes: int, # Actual size of the current uploading recording and samples
    quota_bytes: int, # Maximum permitted upload size within 24 hours
) -> Denial | None:

    # Reject if the actual upload size would exceed the quota.
    if used_bytes_others_24h + actual_bytes > quota_bytes:
        return Denial.QUOTA_EXCEEDED

    # The actual upload size is within the allowed quota.
    return None
