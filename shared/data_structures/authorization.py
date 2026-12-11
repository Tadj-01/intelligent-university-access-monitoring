from dataclasses import dataclass
from typing import Optional


@dataclass
class AuthorizationResult:
    subject_id: str
    subject_type: str
    authorized: bool
    timestamp: str
    reason: Optional[str] = None
