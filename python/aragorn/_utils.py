"""Internal helper utilities shared across ARAGORN modules."""

from __future__ import annotations

import jax


def is_concrete(array: jax.Array) -> bool:
    """Return True if ``array`` holds concrete values rather than a JAX tracer.
    """
    return not isinstance(array, jax.core.Tracer)
