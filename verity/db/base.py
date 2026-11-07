"""
verity/db/base.py
~~~~~~~~~~~~~~~~~
SQLAlchemy 2.x declarative base for Verity AI models.
"""
from __future__ import annotations

from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """
    Base class for all SQLAlchemy 2.x declarative models in Verity AI.
    All future ORM entities (e.g. VerificationRecord, ClaimEntity, SourceProvenance)
    will inherit from this base class.
    """
    pass
