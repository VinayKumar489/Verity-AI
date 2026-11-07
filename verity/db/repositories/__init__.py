"""
verity/db/repositories
~~~~~~~~~~~~~~~~~~~~~~
Repository and CRUD layer for Verity AI database entities.
"""
from verity.db.repositories.base import BaseRepository
from verity.db.repositories.claim_repository import ClaimRepository
from verity.db.repositories.evidence_repository import EvidenceRepository
from verity.db.repositories.external_search_repository import ExternalSearchRepository
from verity.db.repositories.provenance_repository import ProvenanceRepository
from verity.db.repositories.signal_repository import VerificationSignalRepository
from verity.db.repositories.verification_repository import VerificationRepository

__all__ = [
    "BaseRepository",
    "VerificationRepository",
    "ClaimRepository",
    "EvidenceRepository",
    "VerificationSignalRepository",
    "ExternalSearchRepository",
    "ProvenanceRepository",
]
