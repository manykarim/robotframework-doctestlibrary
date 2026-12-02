import json
import logging
import os

logger = logging.getLogger(__name__)

SHORTHAND_LOCATIONS = ('top', 'bottom', 'left', 'right')


class IgnoreAreaManager:
    """Read masks from a mask file and an inline mask.

    Masks are only parsed here; ``DocTest.MaskValidation`` checks them before
    a comparison, so the dashboard can still load a broken file for repair.
    """

    def __init__(self, ignore_area_file=None, mask=None):
        self.ignore_area_file = ignore_area_file
        self.mask = mask
        self.ignore_areas = []

    def read_ignore_areas(self):
        """Masks of the mask file followed by those of the inline mask."""
        ignore_areas = []
        if self.ignore_area_file:
            ignore_areas.extend(self._as_list(self._load_ignore_area_file()))
        if self.mask:
            ignore_areas.extend(self._as_list(self._parse_mask()))
        return ignore_areas

    @staticmethod
    def _as_list(masks):
        if not masks:
            return []
        return masks if isinstance(masks, list) else [masks]

    def _load_ignore_area_file(self, path=None):
        """Load masks from a JSON file; a missing or invalid file raises."""
        path = os.fspath(path or self.ignore_area_file)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Mask file (placeholder_file) not found: {path}")
        with open(path, 'r', encoding='utf-8') as f:
            try:
                return json.load(f)
            except json.JSONDecodeError as err:
                raise ValueError(f"Mask file {path} is not valid JSON: {err}") from err

    def _parse_mask(self):
        """Parse mask if provided as a string, dict, or list."""
        if isinstance(self.mask, dict) or isinstance(self.mask, list):
            return self.mask
        elif isinstance(self.mask, str):
            try:
                return json.loads(self.mask)
            except json.JSONDecodeError:
                if self.mask.strip().lower().endswith('.json'):
                    return self._load_ignore_area_file(self.mask.strip())
                return self._parse_mask_string(self.mask)
        raise ValueError(f"Unsupported mask {self.mask!r}: expected JSON, a list, a dict, a .json file or 'top:10'")

    def _parse_mask_string(self, mask_str):
        """Parse a mask string that uses a custom format, e.g., 'top:10;bottom:10'."""
        ignore_areas = []
        for mask in mask_str.split(';'):
            mask = mask.strip()
            if not mask:
                continue
            parts = mask.split(':', 1)
            if len(parts) != 2:
                raise ValueError(
                    f"The mask '{mask}' is not valid. Expected format 'location:percent' (e.g., 'top:10')."
                )
            location, percent = (part.strip() for part in parts)
            if location not in SHORTHAND_LOCATIONS:
                raise ValueError(
                    f"The mask '{mask}' has an invalid location '{location}'. "
                    f"Valid locations are: {', '.join(SHORTHAND_LOCATIONS)}."
                )
            try:
                float(percent)
            except ValueError:
                raise ValueError(
                    f"The mask '{mask}' is not valid. The percent value '{percent}' is not a number."
                ) from None
            ignore_areas.append({
                'page': 'all',
                'type': 'area',
                'location': location,
                'percent': percent,
            })
        return ignore_areas
