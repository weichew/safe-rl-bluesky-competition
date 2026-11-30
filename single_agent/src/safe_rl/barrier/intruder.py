import jax.numpy as jnp


def intruder_clearance(q, P, d_sep):
    """Distance from q to each intruder minus the separation distance, shape (n,)."""
    diff = q - P                                                    # (n, 2) km
    return jnp.sqrt(jnp.sum(diff * diff, axis=-1) + 1e-12) - d_sep