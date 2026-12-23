"""
Set some global config
"""

import jax
import jax.numpy as jnp

# Enforce float64 globally before any JAX arrays are created
jax.config.update("jax_enable_x64", True)

if jnp.zeros(1).dtype != jnp.float64:
    raise RuntimeError(
        "ARAGORN requires float64 precision (jax_enable_x64=True), "
        f"but JAX defaulted to {jnp.zeros(1).dtype}."
    )

__version__ = "0.1.0.dev0"
__all__ = ["__version__"]
