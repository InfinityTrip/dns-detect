"""Split hostnames into subdomain / registrable label / public suffix."""
import re

try:
    import tldextract
    # suffix_list_urls=() -> use the Public Suffix List bundled with the
    # package; no network call at runtime.
    _EXTRACT = tldextract.TLDExtract(suffix_list_urls=())
except ImportError:  # fallback so the code still runs without tldextract
    _EXTRACT = None

_TWO_LEVEL = {"co.uk", "org.uk", "ac.uk", "gov.uk", "com.au", "net.au", "org.au",
              "co.jp", "co.in", "com.br", "com.cn", "co.kr", "com.mx", "co.nz"}
_VALID = re.compile(r"^[a-z0-9.-]+$")


def clean(name: str) -> str:
    return str(name).strip().lower().rstrip(".")


def split_domain(name: str):
    """Return (subdomain, label, suffix) for a hostname.

    'cdn1.images.example.co.uk' -> ('cdn1.images', 'example', 'co.uk')
    """
    name = clean(name)
    if _EXTRACT is not None:
        ext = _EXTRACT(name)
        return ext.subdomain, ext.domain, ext.suffix
    parts = name.split(".")
    if len(parts) >= 3 and ".".join(parts[-2:]) in _TWO_LEVEL:
        return ".".join(parts[:-3]), parts[-3], ".".join(parts[-2:])
    if len(parts) >= 2:
        return ".".join(parts[:-2]), parts[-2], parts[-1]
    return "", name, ""


def is_valid_hostname(name: str) -> bool:
    name = clean(name)
    return "." in name and bool(_VALID.match(name)) and len(name) <= 253
