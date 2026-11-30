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


def table_margins(xs, N, b, J, S, b_S, P_s, V_abs, d_sep, p, ks=None, circles=True, goal=None):
    """Candidates on one nominal path xs (K+1, 4): fly it to second k, then a full-rate circle at that
    speed, left (column 0) or right (column 1), for every k in ks (default: every second). The other
    aircraft are a table P_s (T_h+1, n, 2) of their positions at seconds 0..T_h from now, with speeds V_abs (n,).
    Counted from second 1 on, each (R, 2): the static margin (walls and sector), the intruder margin against
    the growing ring, the predicted separation loss (km s, 0 or negative). Last: the static and intruder
    clearance now (2,), which no candidate can change.
    circles=False leaves out the circles' check against the other aircraft, the largest part of the work. The
    answer is then still exact for the rows whose switch time is T_h or later, because their circle starts after
    the look-ahead. With every second as a switch time and T_S_max > T_h the last row is such a row.
    goal (2,), in the frame of xs: the aircraft's goal. The environment takes the aircraft out in the second in
    which it is within p.d_goal of its goal, so nothing after that second is flown. From the first second in
    which the path is inside that disc by half a step the check ends: the later seconds of the path count as
    clear, and a row whose switch time is that second or a later one has no circle. goal=None: the whole path
    and every circle are checked."""
    K = xs.shape[0] - 1
    n_h = int(p.T_h / p.dt)                                         # intruders checked up to T_h
    t = jnp.arange(K + 1)                                           # seconds from now
    q, psi, v = xs[:, :2], xs[:, 2], xs[:, 3]
    if goal is None:
        there = jnp.zeros(K + 1, dtype=bool)                        # the path is never at the goal
    else:
        inside = (jnp.linalg.norm(q - goal, axis=1) < p.d_goal - v * p.dt / 2) & (t >= 1)
        there = jnp.cumsum(inside) > 0                              # True from the first second inside the goal's disc on
    gone = jnp.concatenate([jnp.zeros(1, dtype=bool), there[:-1]])  # True from the second after it on: these seconds are not flown

    # 1. clearance at every second of the nominal, then "from second 1 up to k"
    wall = jax.vmap(lambda qk: jnp.min(signed_distance(qk, N, b, J)))(q) - p.r - v * p.dt / 2
    sect = jax.vmap(lambda qk: sector_clearance(qk, S, b_S))(q) - p.r - v * p.dt / 2      # changed: the same margin as at a wall
    stat = jnp.where(gone, jnp.inf, jnp.minimum(wall, sect))
    P_t = P_s[jnp.minimum(t, n_h)]                                  # (K+1, n, 2); rows after T_h are not used
    intr = jax.vmap(intruder_clearance, in_axes=(0, 0, None))(q, P_t, d_sep)
    intr = intr - (v[:, None] + V_abs[None]) * p.dt / 2             # half the distance flown between samples
    intr = jnp.where((t <= n_h) & ~gone, jnp.min(intr, axis=1), jnp.inf)   # true clearance each second
    now = jnp.stack([stat[0], intr[0]])                             # the present: the same for every candidate
    later = t >= 1
    stat_k = jax.lax.cummin(jnp.where(later, stat, jnp.inf))
    intr_k = jax.lax.cummin(jnp.where(later, intr - p.slack_rate * t * p.dt, jnp.inf))
    loss_k = jnp.cumsum(jnp.where(later, jnp.minimum(intr, 0.0), 0.0)) * p.dt

    # 2. the circle after switching at k; turn first, then move, so the one-second points
    #    lie on a circle of radius rho, centred half a step ahead of the side normal
    every = ks is None                                              # every second is a switch time: row r switches at second r
    ks = t if every else ks                                         # (R,) the switch times checked
    R = ks.shape[0]
    free = there[ks]                                                # (R,) at the goal by the switch time: no circle is flown
    q, psi, v = q[ks], psi[ks], v[ks]
    w = limits(v, p)[0]                                             # (R,) full turn rate
    rho = v * p.dt / (2 * jnp.sin(w * p.dt / 2))
    s = jnp.arange(n_h + 1)                                         # absolute seconds 0..T_h

    def one_side(sigma):
        c = q + sigma * rho[:, None] * left(psi + sigma * w * p.dt / 2)          # (R, 2) centres
        wall_c = jax.vmap(lambda ck: jnp.min(signed_distance(ck, N, b, J)))(c) - p.r - rho
        sect_c = jax.vmap(lambda ck: sector_clearance(ck, S, b_S))(c) - p.r - rho          # changed: the same margin as at a wall

        def block(r0, r1, s0):
            """The circles of the rows r0..r1-1 against the other aircraft, at the seconds s0..T_h only."""
            j = s[None, s0:] - ks[r0:r1, None]                      # seconds since the switch
            ang = psi[r0:r1, None] + sigma * (j + 0.5) * w[r0:r1, None] * p.dt
            q_c = c[r0:r1, None, :] - sigma * rho[r0:r1, None, None] * left(ang)
            d = jnp.linalg.norm(q_c[:, :, None, :] - P_s[None, s0:], axis=-1) - d_sep
            d = d - (v[r0:r1, None, None] + V_abs[None, None]) * p.dt / 2
            d = jnp.where((j >= 1)[..., None], d, jnp.inf)          # before the switch: the nominal's job
            d = jnp.min(d, axis=2)                                  # closest intruder each second
            grown = jnp.min(d - p.slack_rate * s[None, s0:] * p.dt, axis=1)
            return grown, jnp.sum(jnp.minimum(d, 0.0), axis=1) * p.dt

        if not circles:
            grown, lost = jnp.full(R, jnp.inf), jnp.zeros(R)        # not checked: exact only for the rows from T_h on
        elif every:
            # row r needs the seconds r+1..T_h only, and the rows from T_h on need none: four blocks of rows,
            # each with the seconds after its first row; the rows from T_h on get "no intruder near, no loss"
            top = min(n_h, R)
            edges = [top * i // 4 for i in range(5)]
            parts = [block(r0, r1, r0 + 1) for r0, r1 in zip(edges[:-1], edges[1:])]
            grown = jnp.concatenate([g for g, _ in parts] + [jnp.full(R - top, jnp.inf)])
            lost = jnp.concatenate([l for _, l in parts] + [jnp.zeros(R - top)])
        else:
            grown, lost = block(0, R, 0)                            # a given list of switch times: every second, as before
        return (jnp.where(free, jnp.inf, jnp.minimum(wall_c, sect_c)),
                jnp.where(free, jnp.inf, grown), jnp.where(free, 0.0, lost))

    sL, iL, lL = one_side(1.0)
    sR, iR, lR = one_side(-1.0)
    ms = jnp.minimum(stat_k[ks][:, None], jnp.stack([sL, sR], axis=1))
    mi = jnp.minimum(intr_k[ks][:, None], jnp.stack([iL, iR], axis=1))
    loss = loss_k[ks][:, None] + jnp.stack([lL, lR], axis=1)
    return ms, mi, loss, now



def candidate_margins(xs, N, b, J, S, b_S, P, V1, Tw, V2, d_sep, p, ks=None, circles=True):
    """table_margins with every intruder predicted on two straight legs: to its next route point, then along the next leg."""
    s = jnp.arange(int(p.T_h / p.dt) + 1)
    P_s = intruder_at(P, V1, Tw, V2, s * p.dt)                      # (T_h+1, n, 2)
    return table_margins(xs, N, b, J, S, b_S, P_s, jnp.linalg.norm(V1, axis=1), d_sep, p, ks, circles)


candidate_fast = jax.jit(candidate_margins, static_argnames=("p", "circles"))
table_fast = jax.jit(table_margins, static_argnames=("p", "circles"))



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


def tree_table_margins(x, N, b, J, S, b_S, P_s, V_abs, d_sep, brake, p, goal=None):
    """tree_margins with the other aircraft given as the table P_s and speeds V_abs, and with the aircraft's
    goal (see table_margins for both)."""
    es, eu = tree_paths(x, brake, p)                                       # (M, n, 4), (M, n, 2)
    ks = jnp.arange(0, es.shape[1] + 1, int(p.tree_step / p.dt))    # seconds where a sequence may stop

    def one(e):
        return table_margins(jnp.vstack([x[None], e]), N, b, J, S, b_S, P_s, V_abs, d_sep, p, ks, goal=goal)

    ms, mi, loss, now = jax.vmap(one)(es)
    return ms, mi, loss, now[0], eu, ks


tree_table_fast = jax.jit(tree_table_margins, static_argnames="p")