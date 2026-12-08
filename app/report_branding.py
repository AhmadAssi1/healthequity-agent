"""Load optional report branding from an operator-provided YAML file."""

import base64
import io
import os
from dataclasses import dataclass
from pathlib import Path

import yaml
from PIL import Image

BRANDING_ENV = "HEALTHEQUITY_REPORT_BRANDING"
MAX_LOGO_BYTES = 2 * 1024**2
MAX_LOGO_SIDE = 2048


class BrandingError(ValueError):
    """An actionable error that omits local paths and file contents."""


@dataclass(frozen=True)
class ReportLogo:
    png: bytes
    width: int
    height: int

    def fit(self, max_width, max_height):
        scale = min(max_width / self.width, max_height / self.height)
        return self.width * scale, self.height * scale

    @property
    def data_uri(self):
        return "data:image/png;base64," + base64.b64encode(self.png).decode("ascii")


@dataclass(frozen=True)
class ReportBranding:
    organization_name: str
    logo: ReportLogo | None = None

    @property
    def logo_alt(self):
        return f"{self.organization_name} logo"


def _load_logo(path):
    try:
        with path.open("rb") as source:
            raw = source.read(MAX_LOGO_BYTES + 1)
        if len(raw) > MAX_LOGO_BYTES:
            raise BrandingError("The logo must be at most 2 MiB.")
        with Image.open(io.BytesIO(raw), formats=["PNG", "JPEG"]) as source:
            if max(source.size) > MAX_LOGO_SIDE or getattr(source, "is_animated", False):
                raise BrandingError("Use a static logo at most 2048 pixels on each side.")
            with source.convert("RGBA") as logo, io.BytesIO() as output:
                logo.thumbnail((800, 800))
                logo.info.clear()
                logo.save(output, format="PNG")
                return ReportLogo(output.getvalue(), logo.width, logo.height)
    except (Image.DecompressionBombError, OSError):
        raise BrandingError("Use a readable local PNG or JPEG logo.") from None


def load_report_branding(path=None):
    """Resolve the explicit configuration or the deployment's optional default."""
    location = path if path is not None else os.getenv(BRANDING_ENV)
    if not location:
        return None
    location = Path(location)
    try:
        settings = yaml.safe_load(location.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError, yaml.YAMLError):
        raise BrandingError("Use a readable UTF-8 branding YAML file.") from None
    if not isinstance(settings, dict) or settings.keys() - {"organization_name", "logo"}:
        raise BrandingError("Branding YAML takes organization_name and an optional logo path.")
    name = settings.get("organization_name")
    if not isinstance(name, str) or not name.strip().isprintable() or len(name.strip()) > 120:
        raise BrandingError("Use an organization name of 1 to 120 printable characters.")
    logo_path = settings.get("logo")
    if logo_path is not None and (not isinstance(logo_path, str) or not logo_path.strip().isprintable()):
        raise BrandingError("The logo must be a local PNG or JPEG file path.")
    logo = _load_logo(location.parent / logo_path.strip()) if logo_path is not None else None
    return ReportBranding(name.strip(), logo)
