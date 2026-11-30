import numpy as np


def edge_features(loc, n_max=60, scale=50.0):
    """Obstacle and sector edges in the body frame: rows of 10 numbers and a mask, padded to n_max rows."""
    N, J = np.asarray(loc["N"]), np.asarray(loc["J"])
    psi = float(loc["x"][2])
    c, s = np.cos(psi), np.sin(psi)
    rot = np.array([[c, s], [-s, c]])                  # local frame -> body frame

    groups = [(N[m, :J[m]], 0.0) for m in range(len(J))]   # obstacle edges, type 0
    groups.append((np.asarray(loc["S"]), 1.0))             # sector edges, type 1
    rows = []
    for G, kind in groups:
        n = G[:, :2] if kind == 0.0 else -G[:, :2]      # normals into free space: obstacle outward, sector inward
        P0 = G[:, 2:]                                   # start corners
        P1 = np.roll(P0, -1, axis=0)                    # end corners; the last edge ends at the first corner
        E = P1 - P0
        t = np.clip(np.sum(-P0 * E, axis=1) / np.sum(E * E, axis=1), 0.0, 1.0)   # aircraft is at the origin
        C = P0 + t[:, None] * E                         # closest point on each edge
        d = np.linalg.norm(C, axis=1)                   # its distance
        rows.append(np.column_stack([P0 @ rot.T, P1 @ rot.T, C @ rot.T, d, n @ rot.T,
                                     np.full(len(G), kind)]))
    rows = np.concatenate(rows)
    assert len(rows) <= n_max, f"{len(rows)} edges, more than {n_max}"

    rows[:, :7] /= scale                                # lengths in units of scale; normals and type unchanged
    edges = np.zeros((n_max, 10), dtype=np.float32)
    mask = np.zeros(n_max, dtype=np.float32)
    edges[:len(rows)] = rows
    mask[:len(rows)] = 1.0
    return edges, mask

def fine(m, scales):
    """A length m (km, zero at the limit) at fine scales: one column tanh(m / s) per scale s."""
    m = np.atleast_1d(np.asarray(m, dtype=float))
    return np.tanh(m[:, None] / np.asarray(scales, dtype=float)[None, :])     # (len(m), len(scales))

def intruder_features(loc, path=None, d_sep=9.26, fine_scales=(0.5, 2.0), scale=50.0, v_scale=0.3, t_scale=300.0, t_max=900.0):
    """Intruders in the body frame: rows of 12 numbers and a mask (1 = real intruder). Numbers 6-7: the closest
    approach along each intruder's route with our own aircraft flying straight on. Numbers 11-12: the closest
    approach with our own aircraft on `path` (our positions each second along the route at full speed, local frame)."""
    P = np.asarray(loc["P"])                               # positions (km); own aircraft at the origin
    V1, Tw, V2 = np.asarray(loc["V1"]), np.asarray(loc["Tw"]), np.asarray(loc["V2"])
    psi, v = float(loc["x"][2]), float(loc["x"][3])
    c, s = np.cos(psi), np.sin(psi)
    rot = np.array([[c, s], [-s, c]])                      # local frame -> body frame
    own = v * np.array([c, s])

    real = np.linalg.norm(P, axis=1) < 900.0               # padded rows sit at 1000 km
    d = np.linalg.norm(P, axis=1)                          # distance now
    dV1, dV2 = V1 - own, V2 - own                          # velocity relative to us, before and after its turn
    T1 = np.minimum(Tw, t_max)                             # the first leg lasts until the turn
    t1 = np.clip(-np.sum(P * dV1, axis=1) / np.maximum(np.sum(dV1 * dV1, axis=1), 1e-12), 0.0, T1)
    d1 = np.linalg.norm(P + t1[:, None] * dV1, axis=1)     # closest distance before the turn
    Pw = P + T1[:, None] * dV1                             # relative position at the turn
    t2 = np.clip(-np.sum(Pw * dV2, axis=1) / np.maximum(np.sum(dV2 * dV2, axis=1), 1e-12), 0.0, t_max - T1)
    d2 = np.linalg.norm(Pw + t2[:, None] * dV2, axis=1)    # closest distance after the turn
    first = d1 <= d2
    t_cpa = np.where(first, t1, T1 + t2)
    d_cpa = np.where(first, d1, d2)

    t_route, d_route = np.zeros(len(P)), d                 # no path yet: the present distance
    if path is not None:                                   # one row per second, the first row is now
        t = np.arange(len(path), dtype=float)[:, None, None]
        P_t = P[None] + V1[None] * np.minimum(t, Tw[None, :, None]) + V2[None] * np.maximum(t - Tw[None, :, None], 0.0)
        D = np.linalg.norm(P_t - np.asarray(path)[:, None, :], axis=2)   # (seconds, intruders): distance each second
        k = D.argmin(axis=0)
        t_route, d_route = k.astype(float), D[k, np.arange(len(P))]

    rows = np.column_stack([P @ rot.T / scale, dV1 @ rot.T / v_scale, d / scale, t_cpa / t_scale, d_cpa / scale,
                            T1 / t_scale, dV2 @ rot.T / v_scale, t_route / t_scale, d_route / scale,
                            fine(d_cpa - d_sep, fine_scales), fine(d_route - d_sep, fine_scales)]).astype(np.float32)
    rows[~real] = 0.0
    return rows, real.astype(np.float32)


def route_features(points, q, psi, n_max=8, scale=50.0):
    """Route points in the body frame: rows (forward, left, distance along the route) and a mask, padded to n_max rows."""
    c, s = np.cos(psi), np.sin(psi)
    rot = np.array([[c, s], [-s, c]])                      # centre frame -> body frame (same axes as the local frame)
    P = np.asarray(points, dtype=float) - np.asarray(q)    # points relative to the aircraft
    legs = np.linalg.norm(np.diff(np.vstack([np.zeros(2), P]), axis=0), axis=1)
    along = np.cumsum(legs)                                # distance along the route to each point
    rows = np.column_stack([P @ rot.T, along]) / scale
    route = np.zeros((n_max, 3), dtype=np.float32)
    mask = np.zeros(n_max, dtype=np.float32)
    route[:len(rows)] = rows[:n_max]
    mask[:len(rows)] = 1.0
    return route, mask

