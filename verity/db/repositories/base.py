"""
verity/db/repositories/base.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Generic base repository for Verity AI database entities.

Provides common CRUD operations, parameterized queries, and session management
without enforcing transaction boundaries (caller/service layer controls commit/rollback).
"""
from __future__ import annotations

import uuid
from typing import Generic, Optional, Sequence, TypeVar

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from verity.db.base import Base

ModelT = TypeVar("ModelT", bound=Base)


class BaseRepository(Generic[ModelT]):
    """
    Abstract generic repository pattern for SQLAlchemy 2.x ORM entities.

    Receives an externally managed SQLAlchemy Session via constructor injection.
    Operations flush changes to the database to evaluate constraints and trigger
    default column generators, but do NOT independently commit transactions.
    """

    def __init__(self, session: Session, model: type[ModelT]) -> None:
        """
        Initialize the repository.

        Parameters
        ----------
        session : Active SQLAlchemy Session.
        model   : SQLAlchemy declarative model class managed by this repository.
        """
        self.session = session
        self.model = model

    @staticmethod
    def _ensure_uuid(val: uuid.UUID | str) -> uuid.UUID:
        """Coerce string or UUID to uuid.UUID object."""
        if isinstance(val, uuid.UUID):
            return val
        return uuid.UUID(str(val))

    def get_by_id(self, entity_id: uuid.UUID | str) -> Optional[ModelT]:
        """
        Retrieve a single entity by its primary key UUID.

        Parameters
        ----------
        entity_id : UUID or string UUID.

        Returns
        -------
        Optional[ModelT] : Found model instance or None.
        """
        uid = self._ensure_uuid(entity_id)
        stmt = select(self.model).where(self.model.id == uid)  # type: ignore[attr-defined]
        return self.session.scalars(stmt).first()

    def add(self, entity: ModelT) -> ModelT:
        """
        Add a new entity instance to the session and flush.

        Parameters
        ----------
        entity : Model instance to persist.

        Returns
        -------
        ModelT : Flushed model instance with generated defaults and IDs.
        """
        self.session.add(entity)
        self.session.flush()
        return entity

    def add_all(self, entities: Sequence[ModelT]) -> list[ModelT]:
        """
        Add multiple entity instances to the session and flush.

        Parameters
        ----------
        entities : Sequence of model instances.

        Returns
        -------
        list[ModelT] : Flushed model instances.
        """
        entity_list = list(entities)
        if not entity_list:
            return []
        self.session.add_all(entity_list)
        self.session.flush()
        return entity_list

    def delete(self, entity: ModelT) -> None:
        """
        Mark an entity instance for deletion and flush.

        Parameters
        ----------
        entity : Model instance to delete.
        """
        self.session.delete(entity)
        self.session.flush()

    def delete_by_id(self, entity_id: uuid.UUID | str) -> bool:
        """
        Delete an entity by its primary key UUID.

        Parameters
        ----------
        entity_id : UUID or string UUID.

        Returns
        -------
        bool : True if an entity was deleted; False if not found.
        """
        entity = self.get_by_id(entity_id)
        if entity is None:
            return False
        self.delete(entity)
        return True

    def count(self) -> int:
        """
        Count total records in the entity table.

        Returns
        -------
        int : Record count.
        """
        stmt = select(func.count()).select_from(self.model)
        count_val = self.session.scalar(stmt)
        return int(count_val or 0)

    def flush(self) -> None:
        """Explicitly flush pending session changes without committing."""
        self.session.flush()
