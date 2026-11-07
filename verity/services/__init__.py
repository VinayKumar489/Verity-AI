"""
verity/services
~~~~~~~~~~~~~~~
Service layer coordinating pipeline stages for Verity AI.
"""
from __future__ import annotations

from verity.services.verification_service import VerificationService, get_verification_service

__all__ = ["VerificationService", "get_verification_service"]

