import jax
import jax.numpy as jnp


def limits(v, p):
    """Turn-rate and acceleration limits at speed v"""
    a_lo = jnp.maximum(-p.a_max, -p.gamma_v * (v - p.v_min))
    a_hi = jnp.minimum(p.a_max, p.gamma_v * (p.v_max - v))
    w_max = p.g0 * jnp.tan(jnp.deg2rad(p.phi_max)) / (v + a_hi * p.dt)
    return w_max, a_lo, a_hi


def step(x, omega, a, p):
    """One second: turn first, then move with the new heading and speed (as BlueSky)."""
    psi1 = x[2] + omega * p.dt
    v1 = x[3] + a * p.dt
    q1 = x[:2] + v1 * p.dt * jnp.array([jnp.cos(psi1), jnp.sin(psi1)])
    return jnp.array([q1[0], q1[1], psi1, v1])


def next_point(x, k, points, n, p):
    """Index of the route point to head for: move on when the current one is close or already passed."""
    cur = points[k]
    nxt = points[jnp.minimum(k + 1, n - 1)]
    close = jnp.sum((cur - x[:2]) ** 2) < p.d_pass ** 2
    passed = jnp.dot(x[:2] - cur, nxt - cur) > 0
    return jnp.where((k < n - 1) & (close | passed), k + 1, k)


def route_follow_path(x, u, points, n, slow, t_policy, p):
    """States for T_S_max seconds with the policy's two numbers kept for the whole path.
    u[0]: direction offset, the pilot aims offset_max * u[0] degrees left of the next route point (right if negative).
    u[1]: target speed, 0 = fastest, -1 = slowest (positive values count as 0).
    slow = 1: from second t_policy on the target is the slowest speed (full braking); slow = 0: never.
    On the leg to the goal the target speed has one more limit. The goal is reached anywhere within p.d_goal of
    it. An aircraft that turns at full rate cannot reach a point deep inside its turning circle, so the target
    speed is not higher than the speed whose turning circle still reaches the goal's disc. Without this limit an
    aircraft that passes beside its goal can turn around the disc for ever. The last point of `points` is the
    goal whenever the list is not full (route_points puts the goal last unless it runs out of places); with a
    full list there is no limit."""
    N = int(p.T_S_max / p.dt)
    g_tan = p.g0 * jnp.tan(jnp.deg2rad(p.phi_max))
    v_policy = p.v_max + jnp.clip(u[1], -1.0, 0.0) * (p.v_max - p.v_min)
    D = p.d_goal - p.v_max * p.dt                         # km, the disc the pilot wants to enter: the goal's disc less one step at full speed

    def one_second(carry, t):
        x, k = carry
        k = next_point(x, k, points, n, p)
        d = points[k] - x[:2]
        dist = jnp.linalg.norm(d)
        bearing = jnp.arctan2(d[1], d[0])
        fade = jnp.clip(dist / p.offset_fade, 0.0, 1.0)                    # the offset shrinks to zero at the route point
        aim = bearing + u[0] * jnp.deg2rad(p.offset_max) * fade
        err = aim - x[2]
        err = (err + jnp.pi) % (2 * jnp.pi) - jnp.pi
        w_max, a_lo, a_hi = limits(x[3], p)
        omega = jnp.clip(p.pilot_gain * err / (g_tan / x[3]), -1.0, 1.0) * w_max
        v_target = jnp.where((slow > 0) & (t >= t_policy), p.v_min, v_policy)
        # the leg to the goal: the goal lies `side` km beside the present heading. A turning circle of radius rho
        # reaches the disc of radius D around it only if rho <= (dist^2 - D^2) / (2 (side - D)); no limit if side <= D
        side = dist * jnp.abs(jnp.sin(bearing - x[2]))
        rho = (dist ** 2 - D ** 2) / (2 * jnp.maximum(side - D, 1e-6))
        v_reach = jnp.sqrt(g_tan * jnp.maximum(rho, 0.0))                  # the speed with that turning circle
        limited = (k == n - 1) & (n < points.shape[0]) & (side > D)
        v_target = jnp.where(limited, jnp.maximum(jnp.minimum(v_target, v_reach), p.v_min), v_target)
        a = jnp.clip((v_target - x[3]) / p.dt, -p.a_max, p.a_max)
        a = jnp.clip(a, a_lo, a_hi)
        x1 = step(x, omega, a, p)
        return (x1, k), (x1, jnp.array([omega, a]))

    _, (xs, us) = jax.lax.scan(one_second, (x, jnp.int32(0)), jnp.arange(N))
    return jnp.vstack([x[None], xs]), us



route_follow_fast = jax.jit(route_follow_path, static_argnames="p")

def tree_paths(x, brake, p):
    """Every escape sequence from x: tree_depth blocks of tree_block seconds, each a full-rate left turn,
    straight, or a full-rate right turn. brake = 0 keeps the speed, 1 brakes at full rate from the first
    second. States (M, n, 4) and inputs (M, n, 2)."""
    n_b = int(p.tree_block / p.dt)
    grid = jnp.stack(jnp.meshgrid(*[jnp.array([1.0, 0.0, -1.0])] * p.tree_depth, indexing="ij"), axis=-1)
    signs = jnp.repeat(grid.reshape(-1, p.tree_depth), n_b, axis=1)   # (M, n) turn sign each second

    def one_path(sign):
        def one_second(x, sg):
            w_max, a_lo, _ = limits(x[3], p)
            omega = sg * w_max
            a = jnp.maximum(-brake * p.a_max, a_lo)       # 0: hold; 1: full braking, not below the slowest speed
            x1 = step(x, omega, a, p)
            return x1, (x1, jnp.array([omega, a]))
        _, (xs, us) = jax.lax.scan(one_second, x, sign)
        return xs, us

    return jax.vmap(one_path)(signs)



def replay_path(x, us, n_us, p):
    """States for T_S_max seconds flying the stored inputs us (T_S_max, 2); only the first n_us are used,
    then speed and heading are held (the candidate check only reads rows up to n_us)."""
    N = int(p.T_S_max / p.dt)

    def one_second(x, t):
        u = jnp.where(t < n_us, us[t], jnp.zeros(2))
        x1 = step(x, u[0], u[1], p)
        return x1, x1

    _, xs = jax.lax.scan(one_second, x, jnp.arange(N))
    return jnp.vstack([x[None], xs])


replay_fast = jax.jit(replay_path, static_argnames="p")


def plan_path(x, us, n_us, sigma, p):
    """States for T_S_max seconds flying a stored plan from x: the first n_us stored inputs of us (T_S_max, 2),
    then the full-rate circle on side sigma (1 left, -1 right) at the speed reached."""
    N = int(p.T_S_max / p.dt)

    def one_second(x, t):
        circle = jnp.array([sigma * limits(x[3], p)[0], 0.0])
        u = jnp.where(t < n_us, us[t], circle)
        x1 = step(x, u[0], u[1], p)
        return x1, x1

    _, xs = jax.lax.scan(one_second, x, jnp.arange(N))
    return jnp.vstack([x[None], xs])


plan_path_fast = jax.jit(plan_path, static_argnames="p")