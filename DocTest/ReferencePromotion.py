"""Promotion of candidate documents to references during reference runs.

Used by ``VisualTest`` and ``PdfTest`` when ``reference_run`` is active:
instead of failing on a missing or differing reference, the candidate file
is saved as the new reference.
"""

import os
import shutil
from typing import Optional


def promote_candidate_to_reference(
    reference_path: str, candidate_path: str, page_count: Optional[int] = None
) -> str:
    """Copy ``candidate_path`` over ``reference_path`` and return the target path.

    Creates missing parent directories of the reference. The candidate must
    exist as a local file. ``page_count`` is the candidate's page count when
    the caller loaded it; a candidate without pages is never promoted.
    """
    reference_path = os.fspath(reference_path)
    candidate_path = os.fspath(candidate_path)
    if not os.path.isfile(candidate_path):
        raise FileNotFoundError(
            f"Cannot save candidate as reference: '{candidate_path}' does not exist"
        )
    if page_count == 0:
        raise AssertionError(
            f"Cannot save candidate as reference: '{candidate_path}' has no pages"
        )
    if os.path.abspath(reference_path) == os.path.abspath(candidate_path):
        return reference_path
    parent = os.path.dirname(os.path.abspath(reference_path))
    os.makedirs(parent, exist_ok=True)
    shutil.copyfile(candidate_path, reference_path)
    return reference_path


def candidate_page_count(candidate_path: str, **options) -> int:
    """Page count of a candidate that is about to become the reference.

    ``options`` are the comparison's ``DocumentRepresentation`` options, so a
    print job renders as it would be compared. An unreadable candidate raises
    ``AssertionError``.
    """
    from DocTest.DocumentRepresentation import DocumentRepresentation

    try:
        document = DocumentRepresentation(candidate_path, **options)
    except AssertionError:
        raise
    except Exception as error:
        raise AssertionError(
            f"Cannot save candidate '{candidate_path}' as reference: {error}"
        ) from error
    try:
        return document.page_count
    finally:
        document.close()
