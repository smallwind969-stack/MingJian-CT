"""Case-scoped, atomic snapshots of server-generated AI evidence."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .doctor_review import case_context_dir, lock_review_versions


def _write_atomic(path: Path, value: dict) -> None:
    fd, temporary = tempfile.mkstemp(prefix='.ai-results-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def without_supplementary(snapshot: dict) -> dict:
    """Strip historical review-only rows without changing findings or physician decisions."""
    clean = {k: v for k, v in snapshot.items() if k not in ('screen_archive', 'retained_candidates')}
    screen = clean.get('lesion_screen') or {}
    if 'decisions' in screen:
        clean['lesion_screen'] = {**screen, 'decisions': {
            k: v for k, v in screen['decisions'].items() if v.get('decision') != 'excluded'
        }}
    return clean


def load_ai_snapshot(base_dir: str, patient_id: str) -> dict:
    path = case_context_dir(base_dir, patient_id) / 'ai_results.json'
    if not path.is_file():
        return {'detection_revision': None, 'findings': [], 'cleared': False}
    with path.open('r', encoding='utf-8') as handle:
        value = json.load(handle)
    if not isinstance(value, dict) or not isinstance(value.get('findings'), list):
        raise ValueError('invalid AI snapshot')
    return without_supplementary(value)


def save_ai_snapshot(base_dir: str, patient_id: str, revision: str, findings: list[dict],
                     *, lesion_screen=None) -> dict:
    if not revision or not isinstance(findings, list):
        raise ValueError('AI snapshot requires a detection revision and findings')
    value = {'detection_revision': str(revision), 'findings': findings, 'cleared': False}
    if lesion_screen is not None:
        value['lesion_screen'] = lesion_screen
        value = without_supplementary(value)
    path = case_context_dir(base_dir, patient_id, create=True) / 'ai_results.json'
    with lock_review_versions(base_dir, [patient_id]):
        _write_atomic(path, value)
    return value


def clear_ai_snapshot(base_dir: str, patient_id: str) -> dict:
    case_dir = case_context_dir(base_dir, patient_id, create=True)
    path = case_dir / 'ai_results.json'
    value = {'detection_revision': None, 'findings': [], 'cleared': True}
    with lock_review_versions(base_dir, [patient_id]):
        if path.is_file():
            archive_dir = case_dir / 'ai_archive'
            archive_dir.mkdir(exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
            _write_atomic(archive_dir / f'{stamp}-{uuid.uuid4().hex}.json', load_ai_snapshot(base_dir, patient_id))
        _write_atomic(path, value)
    return value
