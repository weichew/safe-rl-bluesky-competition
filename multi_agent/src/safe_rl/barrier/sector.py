import jax.numpy as jnp


def sector_clearance(q, S, b_S):
    """Distance from q to the nearest sector edge line; positive inside the sector."""
    n = S[:, :2]                     # outward unit normals, one row per edge
    return jnp.min(b_S - n @ q)      # inward distance to each edge line, then the nearest