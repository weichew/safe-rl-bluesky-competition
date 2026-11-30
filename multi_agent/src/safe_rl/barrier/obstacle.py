import jax.numpy as jnp


def signed_distance(q, N, b, J):
    """Signed distance s_m(q) from q to any simple polygon (convex/non convex), shape (M,)."""
    # 1. split each row (nx, ny, px, py) into the normal and the start corner
    n, P = N[..., :2], N[..., 2:]                       # each (M, J_pad, 2)

    # 2. real edges: slot j of polygon m is real if j < J_m
    j = jnp.arange(N.shape[1])                          # (J_pad,)
    valid = j[None, :] < J[:, None]                     # (M, J_pad)

    # 3. end corner of edge j = start corner of edge j+1; the last real edge wraps to 0
    nxt = jnp.where(j[None, :] + 1 >= J[:, None], 0, j[None, :] + 1)          # (M, J_pad)
    P_end = jnp.take_along_axis(P, nxt[..., None].repeat(2, axis=-1), axis=1)  # (M, J_pad, 2)

    # 4. project q onto every edge segment, t in [0, 1] along the edge
    E = P_end - P                                                   # edge vectors p_j+1 - p_j, (M, J_pad, 2)
    t = jnp.sum((q - P) * E, axis=-1) / jnp.maximum(jnp.sum(E * E, axis=-1), 1e-12)
    t = jnp.clip(t, 0.0, 1.0)                                       # (M, J_pad)
    closest = P + t[..., None] * E                                  # closest point on each edge, (M, J_pad, 2)

    # 5. distance to each edge, then to the nearest real edge
    diff = q - closest
    dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1) + 1e-12)          # (M, J_pad)
    d_out = jnp.min(jnp.where(valid, dist, 1e6), axis=1)            # (M,)

    # 6. inside test: ray from q towards east, count the edges it crosses
    x0, y0 = P[..., 0], P[..., 1]
    x1, y1 = P_end[..., 0], P_end[..., 1]
    straddles = (y0 > q[1]) != (y1 > q[1])                         # edge spans the ray's height
    x_cross = x0 + (q[1] - y0) * (x1 - x0) / jnp.where(straddles, y1 - y0, 1.0)
    crosses = valid & straddles & (x_cross > q[0])                 # (M, J_pad)
    inside = jnp.sum(crosses, axis=1) % 2 == 1                     # (M,) odd count = inside

    # 7. outside: distance to the nearest edge; inside: minus that distance
    return jnp.where(inside, -d_out, d_out)
