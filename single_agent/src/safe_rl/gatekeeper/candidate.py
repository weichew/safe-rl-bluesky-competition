import jax
import jax.numpy as jnp
from safe_rl.barrier.obstacle import signed_distance
from safe_rl.barrier.sector import sector_clearance
from safe_rl.barrier.intruder import intruder_clearance
from safe_rl.gatekeeper.route_follow import limits, tree_paths


def left(a):
    """Unit vector to the left of heading a."""
    return jnp.stack([-jnp.sin(a), jnp.cos(a)], axis=-1)


def intruder_at(P, V1, Tw, V2, t):
    """Intruder positions t seconds from now, (len(t), n, 2): straight to the next route point, then along the next leg."""
    t = t[:, None, None]
    Tw = Tw[None, :, None]
    return P[None] + V1[None] * jnp.minimum(t, Tw) + V2[None] * jnp.maximum(t - Tw, 0.0)


def candidate_margins(xs, N, b, J, S, b_S, P, V1, Tw, V2, d_sep, p, ks=None):
    """Candidates on one nominal path xs (K+1, 4): fly it to second k, then a full-rate circle at that
    speed, left (column 0) or right (column 1), for every k in ks (default: every second). Counted from
    second 1 on, each (R, 2): the static margin (walls and sector), the intruder margin against the ring, 
    the predicted separation loss (km s, 0 or negative). Last: the static and intruder clearance
    now (2,), which no candidate can change."""
    K = xs.shape[0] - 1
    n_h = int(p.T_h / p.dt)                                         # intruders checked up to T_h
    t = jnp.arange(K + 1)                                           # seconds from now
    q, psi, v = xs[:, :2], xs[:, 2], xs[:, 3]
    V_abs = jnp.linalg.norm(V1, axis=1)                             # (n,) intruder speeds

    # 1. clearance at every second of the nominal, then "from second 1 up to k"
    wall = jax.vmap(lambda qk: jnp.min(signed_distance(qk, N, b, J)))(q) - p.r - v * p.dt / 2
    sect = jax.vmap(lambda qk: sector_clearance(qk, S, b_S))(q)
    stat = jnp.minimum(wall, sect)
    P_t = intruder_at(P, V1, Tw, V2, t * p.dt)                      # (K+1, n, 2) along each intruder's route
    intr = jax.vmap(intruder_clearance, in_axes=(0, 0, None))(q, P_t, d_sep)
    intr = intr - (v[:, None] + V_abs[None]) * p.dt / 2             # half the distance flown between samples
    intr = jnp.where(t <= n_h, jnp.min(intr, axis=1), jnp.inf)      # true clearance each second
    now = jnp.stack([stat[0], intr[0]])                             # the present: the same for every candidate
    later = t >= 1
    stat_k = jax.lax.cummin(jnp.where(later, stat, jnp.inf))
    intr_k = jax.lax.cummin(jnp.where(later, intr, jnp.inf))
    loss_k = jnp.cumsum(jnp.where(later, jnp.minimum(intr, 0.0), 0.0)) * p.dt

    # 2. the circle after switching at k; turn first, then move, so the one-second points
    #    lie on a circle of radius rho, centred half a step ahead of the side normal
    every = ks is None                                              # every second is a switch time: row r switches at second r
    ks = t if every else ks                                         # (R,) the switch times checked
    R = ks.shape[0]
    q, psi, v = q[ks], psi[ks], v[ks]
    w = limits(v, p)[0]                                             # (R,) full turn rate
    rho = v * p.dt / (2 * jnp.sin(w * p.dt / 2))
    s = jnp.arange(n_h + 1)                                         # absolute seconds 0..T_h
    P_s = intruder_at(P, V1, Tw, V2, s * p.dt)                      # (n_h+1, n, 2)

    def one_side(sigma):
        c = q + sigma * rho[:, None] * left(psi + sigma * w * p.dt / 2)          # (R, 2) centres
        wall_c = jax.vmap(lambda ck: jnp.min(signed_distance(ck, N, b, J)))(c) - p.r - rho
        sect_c = jax.vmap(lambda ck: sector_clearance(ck, S, b_S))(c) - rho

        def block(r0, r1, s0):
            """The circles of the rows r0..r1-1 against the other aircraft, at the seconds s0..T_h only."""
            j = s[None, s0:] - ks[r0:r1, None]                      # seconds since the switch
            ang = psi[r0:r1, None] + sigma * (j + 0.5) * w[r0:r1, None] * p.dt
            q_c = c[r0:r1, None, :] - sigma * rho[r0:r1, None, None] * left(ang)
            d = jnp.linalg.norm(q_c[:, :, None, :] - P_s[None, s0:], axis=-1) - d_sep
            d = d - (v[r0:r1, None, None] + V_abs[None, None]) * p.dt / 2
            d = jnp.where((j >= 1)[..., None], d, jnp.inf)          # before the switch: the nominal's job
            d = jnp.min(d, axis=2)                                  # closest intruder each second
            grown = jnp.min(d, axis=1)
            return grown, jnp.sum(jnp.minimum(d, 0.0), axis=1) * p.dt

        if every:
            # row r needs the seconds r+1..T_h only, and the rows from T_h on need none: four blocks of rows,
            # each with the seconds after its first row; the rows from T_h on get "no intruder near, no loss"
            top = min(n_h, R)
            edges = [top * i // 4 for i in range(5)]
            parts = [block(r0, r1, r0 + 1) for r0, r1 in zip(edges[:-1], edges[1:])]
            grown = jnp.concatenate([g for g, _ in parts] + [jnp.full(R - top, jnp.inf)])
            lost = jnp.concatenate([l for _, l in parts] + [jnp.zeros(R - top)])
        else:
            grown, lost = block(0, R, 0)                            # a given list of switch times (the escape): as before
        return jnp.minimum(wall_c, sect_c), grown, lost

    sL, iL, lL = one_side(1.0)
    sR, iR, lR = one_side(-1.0)
    ms = jnp.minimum(stat_k[ks][:, None], jnp.stack([sL, sR], axis=1))
    mi = jnp.minimum(intr_k[ks][:, None], jnp.stack([iL, iR], axis=1))
    loss = loss_k[ks][:, None] + jnp.stack([lL, lR], axis=1)
    return ms, mi, loss, now

candidate_fast = jax.jit(candidate_margins, static_argnames="p")

def tree_margins(x, N, b, J, S, b_S, P, V1, Tw, V2, d_sep, brake, p):
    """Escape candidates from the present state x: every sequence of the tree, stopped at the seconds ks and
    ended in a circle. Candidate arrays (M, R, 2), now (2,), inputs (M, n, 2), switch times ks (R,)."""
    es, eu = tree_paths(x, brake, p)                                       # (M, n, 4), (M, n, 2)
    ks = jnp.arange(0, es.shape[1] + 1, int(p.tree_step / p.dt))    # seconds where a sequence may stop

    def one(e):
        return candidate_margins(jnp.vstack([x[None], e]), N, b, J, S, b_S, P, V1, Tw, V2, d_sep, p, ks)

    ms, mi, loss, now = jax.vmap(one)(es)
    return ms, mi, loss, now[0], eu, ks


tree_fast = jax.jit(tree_margins, static_argnames="p")

def candidate_events(xs, P, V1, Tw, V2, d_sep, inside, p, ks=None):
    """The events the environment would count on each candidate of candidate_margins (the same paths, rows and
    columns, (R, 2)): how many times an aircraft is closer than d_sep at a second and was not at the second
    before, from second 1 up to T_h. inside (n,): True for the aircraft the environment holds as inside at the
    present second. The plain distance is used, as in the environment's count: no half-step allowance."""
    K = xs.shape[0] - 1
    n_h = int(p.T_h / p.dt)
    t = jnp.arange(K + 1)                                           # seconds from now
    q, psi, v = xs[:, :2], xs[:, 2], xs[:, 3]

    # 1. the nominal: inside or not at every second (second 0: what the environment holds), events up to second k
    P_t = intruder_at(P, V1, Tw, V2, t * p.dt)                      # (K+1, n, 2)
    near = jax.vmap(intruder_clearance, in_axes=(0, 0, None))(q, P_t, d_sep) < 0    # (K+1, n)
    near = near.at[0].set(inside)
    came = near[1:] & ~near[:-1] & (t[1:] <= n_h)[:, None]          # (K, n): comes inside at this second
    count = jnp.cumsum(jnp.sum(came, axis=1))
    count_k = jnp.concatenate([jnp.zeros(1, dtype=count.dtype), count])     # (K+1,) events up to second k

    # 2. the circle after switching at k: the same points as in candidate_margins
    every = ks is None                                              # every second is a switch time: row r switches at second r
    ks = t if every else ks                                         # (R,) the switch times checked
    R = ks.shape[0]
    q, psi, v = q[ks], psi[ks], v[ks]
    w = limits(v, p)[0]                                             # (R,) full turn rate
    rho = v * p.dt / (2 * jnp.sin(w * p.dt / 2))
    s = jnp.arange(n_h + 1)                                         # absolute seconds 0..T_h
    P_s = intruder_at(P, V1, Tw, V2, s * p.dt)                      # (n_h+1, n, 2)
    near_s = near[jnp.minimum(s, K)]                                # (n_h+1, n): the nominal at those seconds

    def one_side(sigma):
        c = q + sigma * rho[:, None] * left(psi + sigma * w * p.dt / 2)          # (R, 2) centres

        def block(r0, r1, s0):
            """Events on the circles of the rows r0..r1-1 at the seconds s0..T_h (the second before s0 is read too)."""
            lo = max(s0 - 1, 0)
            j = s[None, lo:] - ks[r0:r1, None]                      # seconds since the switch
            ang = psi[r0:r1, None] + sigma * (j + 0.5) * w[r0:r1, None] * p.dt
            q_c = c[r0:r1, None, :] - sigma * rho[r0:r1, None, None] * left(ang)
            d = jnp.linalg.norm(q_c[:, :, None, :] - P_s[None, lo:], axis=-1) - d_sep
            state = jnp.where((j >= 1)[..., None], d < 0, near_s[None, lo:])    # up to the switch: the nominal
            new = state[:, 1:] & ~state[:, :-1] & (j[:, 1:] >= 1)[..., None]
            return jnp.sum(new, axis=(1, 2))

        if every:
            top = min(n_h, R)                                       # the rows from T_h on have no circle seconds left
            edges = [top * i // 4 for i in range(5)]
            parts = [block(r0, r1, r0 + 1) for r0, r1 in zip(edges[:-1], edges[1:])]
            return jnp.concatenate(parts + [jnp.zeros(R - top, dtype=parts[0].dtype)])
        return block(0, R, 0)                                       # a given list of switch times (the escape)

    return count_k[ks][:, None] + jnp.stack([one_side(1.0), one_side(-1.0)], axis=1)


def tree_events(x, P, V1, Tw, V2, d_sep, inside, brake, p):
    """candidate_events for every escape candidate of tree_margins (the same sequences and stop seconds), (M, R, 2)."""
    es, _ = tree_paths(x, brake, p)                                 # (M, n, 4)
    ks = jnp.arange(0, es.shape[1] + 1, int(p.tree_step / p.dt))    # seconds where a sequence may stop

    def one(e):
        return candidate_events(jnp.vstack([x[None], e]), P, V1, Tw, V2, d_sep, inside, p, ks)

    return jax.vmap(one)(es)


candidate_events_fast = jax.jit(candidate_events, static_argnames="p")
tree_events_fast = jax.jit(tree_events, static_argnames="p")