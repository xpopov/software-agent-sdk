"""Sidecar storage helper for mutable display_parent_conversation_id.

Stores ``display_parent_conversation_id`` (and an optional ``updated_at``
timestamp when changed via PATCH) in
``<conversations_dir>/<id.hex>/display_parent.json`` so host/standalone display
grouping never races with container ``meta.json`` writes.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import UUID


logger = logging.getLogger(__name__)

DISPLAY_PARENT_FILENAME = "display_parent.json"
MAX_DISPLAY_PARENT_BYTES = 4096


@dataclass(frozen=True)
class DisplayParentSidecar:
    """Persisted sidecar state for a conversation directory."""

    present: bool = False
    display_parent_conversation_id: UUID | None = None
    updated_at: datetime | None = None


def display_parent_path(conversation_dir: Path) -> Path:
    return conversation_dir / DISPLAY_PARENT_FILENAME


def read_display_parent_sidecar(conversation_dir: Path) -> DisplayParentSidecar:
    """Read ``display_parent.json`` safely without following symlinks.

    Because Docker mode bind-mounts ``<conversations_dir>/<id.hex>`` read-write
    into the container, reads refuse symlinks (``O_NOFOLLOW``) and cap read size
    at :data:`MAX_DISPLAY_PARENT_BYTES`. Corrupt or symlinked sidecars log a
    warning and fall back to absent so ``meta.json`` / ``base_state.json`` never
    break catalog reads.
    """
    try:
        if conversation_dir.is_symlink():
            logger.warning(
                "Refusing symlinked conversation dir when reading %s: %s",
                DISPLAY_PARENT_FILENAME,
                conversation_dir,
            )
            return DisplayParentSidecar()
    except OSError as exc:
        logger.warning(
            "Could not inspect conversation dir %s: %s", conversation_dir, exc
        )
        return DisplayParentSidecar()

    path = display_parent_path(conversation_dir)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return DisplayParentSidecar()
    except OSError as exc:
        logger.warning(
            "Refusing unreadable or symlinked %s at %s: %s",
            DISPLAY_PARENT_FILENAME,
            path,
            exc,
        )
        return DisplayParentSidecar()

    try:
        with os.fdopen(fd, "rb") as fh:
            raw = fh.read(MAX_DISPLAY_PARENT_BYTES + 1)
    except OSError as exc:
        logger.warning("Failed reading %s: %s", path, exc)
        return DisplayParentSidecar()

    if len(raw) > MAX_DISPLAY_PARENT_BYTES:
        logger.warning(
            "Ignoring oversized %s (%d bytes): %s",
            DISPLAY_PARENT_FILENAME,
            len(raw),
            path,
        )
        return DisplayParentSidecar()

    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning(
            "Ignoring malformed %s at %s: %s", DISPLAY_PARENT_FILENAME, path, exc
        )
        return DisplayParentSidecar()

    if not isinstance(payload, dict) or "display_parent_conversation_id" not in payload:
        logger.warning(
            "Ignoring invalid %s schema at %s", DISPLAY_PARENT_FILENAME, path
        )
        return DisplayParentSidecar()

    raw_parent = payload.get("display_parent_conversation_id")
    if raw_parent is None:
        parent_id: UUID | None = None
    elif isinstance(raw_parent, str):
        try:
            parent_id = UUID(raw_parent)
        except ValueError:
            logger.warning(
                "Ignoring invalid UUID in %s at %s", DISPLAY_PARENT_FILENAME, path
            )
            return DisplayParentSidecar()
    else:
        logger.warning(
            "Ignoring invalid display_parent type in %s at %s",
            DISPLAY_PARENT_FILENAME,
            path,
        )
        return DisplayParentSidecar()

    raw_updated = payload.get("updated_at")
    updated_at: datetime | None = None
    if raw_updated is not None:
        if not isinstance(raw_updated, str):
            logger.warning(
                "Ignoring invalid updated_at in %s at %s",
                DISPLAY_PARENT_FILENAME,
                path,
            )
            return DisplayParentSidecar()
        try:
            updated_at = datetime.fromisoformat(raw_updated)
        except ValueError:
            logger.warning(
                "Ignoring unparseable updated_at in %s at %s",
                DISPLAY_PARENT_FILENAME,
                path,
            )
            return DisplayParentSidecar()

    return DisplayParentSidecar(
        present=True,
        display_parent_conversation_id=parent_id,
        updated_at=updated_at,
    )


def write_display_parent_sidecar(
    conversation_dir: Path,
    display_parent_conversation_id: UUID | None,
    *,
    updated_at: datetime | None = None,
) -> bool:
    """Atomically write ``display_parent.json`` if *conversation_dir* is valid.

    Returns ``False`` if *conversation_dir* is missing or a symlink.
    """
    try:
        if conversation_dir.is_symlink() or not conversation_dir.is_dir():
            return False
    except OSError:
        return False

    payload: dict[str, str | None] = {
        "display_parent_conversation_id": (
            str(display_parent_conversation_id)
            if display_parent_conversation_id is not None
            else None
        )
    }
    if updated_at is not None:
        payload["updated_at"] = updated_at.isoformat()
    target = display_parent_path(conversation_dir)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".display_parent_", suffix=".tmp", dir=conversation_dir
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return True
