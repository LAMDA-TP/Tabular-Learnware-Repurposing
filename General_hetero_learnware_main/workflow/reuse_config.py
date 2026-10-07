"""Minimal reuse-method defaults for the core paper setting."""

DEFAULT_REUSE_METHODS = {
    "average ensemble": {
        "fit_kwargs": {},
        "description": "Average selected learnware predictions.",
    },
}


def get_reuse_methods():
    """Return the supported reuse-method configuration."""
    return DEFAULT_REUSE_METHODS
