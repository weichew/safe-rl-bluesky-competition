"""Shortest flyable route to the goal around the static obstacles (visibility graph)."""
import heapq
import numpy as np
from shapely.geometry import Polygon, LineString, Point
from shapely.ops import nearest_points
from safe_rl.geometry import latlon_to_xy

def grown_shapes(scenario, r):
    """Obstacles grown outward by r and the sector shrunk inward by r, in km around the scenario centre."""
    lat0, lon0 = scenario.center

    def to_km(vertices):
        v = np.array(vertices)                                  # (corners, 2) lat, lon
        x, y = latlon_to_xy(v[:, 0], v[:, 1], lat0, lon0)
        return Polygon(np.column_stack([x, y]))

    obstacles = [to_km(o.vertices).buffer(r, quad_segs=2) for o in scenario.obstacles]
    sector = to_km(scenario.sector).buffer(-r, join_style="mitre")
    return obstacles, sector

def visible(a, b, obstacles, sector):
    """True if the straight line from a to b stays in the sector and never enters an obstacle's inside."""
    line = LineString([a, b])
    if not sector.covers(line):
        return False
    return not any(line.relate_pattern(o, "T********") for o in obstacles)


def corner_distances(obstacles, sector, goal):
    """Usable corners, each one's shortest-path length to the goal, and the next point on that path.

    nxt[i] is the index of the corner to fly to after corner i, or -1 for straight to the goal.
    """
    corners = [c for o in obstacles for c in list(o.exterior.coords)[:-1]
               if sector.covers(Point(c)) and not any(o2.contains(Point(c)) for o2 in obstacles)]
    nodes = corners + [tuple(goal)]                       # the goal is the last node
    n = len(nodes)
    dist = np.full(n, np.inf)
    nxt = np.full(n, -1)
    dist[n - 1] = 0.0
    done = np.zeros(n, dtype=bool)
    heap = [(0.0, n - 1)]
    while heap:
        d, i = heapq.heappop(heap)
        if done[i]:
            continue
        done[i] = True                                    # dist[i] is now final
        for j in range(n):
            if done[j] or not visible(nodes[i], nodes[j], obstacles, sector):
                continue
            dj = d + np.hypot(nodes[i][0] - nodes[j][0], nodes[i][1] - nodes[j][1])
            if dj < dist[j]:
                dist[j] = dj
                nxt[j] = i if i < n - 1 else -1
                heapq.heappush(heap, (dj, j))
    return np.array(corners), dist[:n - 1], nxt[:n - 1]

def route_query(q, obstacles, sector, goal, corners, dist):
    """Shortest-path length from point q to the goal, and the point to head for first; infinite if there is no route."""
    p = Point(q)
    extra = 0.0
    if not sector.covers(p):                              # within the margin of the sector edge: start from the nearest inside point
        p = nearest_points(sector, p)[0]
        extra = np.hypot(q[0] - p.x, q[1] - p.y)
    for o in obstacles:                                   # within the margin of an obstacle: start from the nearest point on its grown edge
        if o.contains(p):
            p0 = p
            p = nearest_points(o.exterior, p0)[0]
            extra += p0.distance(p)
    q0 = (p.x, p.y)
    if visible(q0, goal, obstacles, sector):
        return extra + np.hypot(goal[0] - q0[0], goal[1] - q0[1]), tuple(goal)
    best, target = np.inf, tuple(goal)
    for c, d in zip(corners, dist):
        if np.isfinite(d) and visible(q0, c, obstacles, sector):
            length = np.hypot(c[0] - q0[0], c[1] - q0[1]) + d
            if length < best:
                best, target = length, tuple(c)
    if not np.isfinite(best):                              # no route found
        return np.inf, tuple(goal)
    return extra + best, target


def route_points(target, goal, corners, nxt, k=8):
    """The next k points of the route (centre frame, km): the point the pilot heads for, the corners after it, then the goal."""
    points = [tuple(target)]
    if points[0] != tuple(goal):
        i = next(j for j, c in enumerate(corners) if tuple(c) == points[0])   # the target is one of the corners
        while nxt[i] >= 0 and len(points) < k:
            i = nxt[i]
            points.append(tuple(corners[i]))
        if len(points) < k:
            points.append(tuple(goal))
    return points


def narrowest_width(points, obstacles, sector, step=0.5):
    """Smallest free width along the route through `points` (km). At a point every `step` km: the distance to the
    nearest obstacle plus the distance to the next limit (the second-nearest obstacle or the sector edge).
    `obstacles` and `sector` are the true shapes, not grown ones."""
    width = np.inf
    for a, b in zip(points[:-1], points[1:]):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        seg = float(np.hypot(*(b - a)))
        for s in np.arange(0.0, seg, step):
            z = Point(a + (b - a) * s / seg)
            d = sorted(o.distance(z) for o in obstacles) + [np.inf, np.inf]   # also right with one obstacle or none
            width = min(width, d[0] + min(d[1], sector.exterior.distance(z)))
    return width

def width_profile(points, obstacles, sector, step=0.5):
    """Free width along the route through `points`, at a point every `step` km. Two arrays: the km of route left
    from each point to the end of the route, and the free width there, measured as in narrowest_width (whose
    answer is the smallest of these widths). `obstacles` and `sector` are the true shapes, not grown ones."""
    pts = [np.asarray(z, dtype=float) for z in points]
    segs = [float(np.hypot(*(b - a))) for a, b in zip(pts[:-1], pts[1:])]
    total, done = sum(segs), 0.0                             # route length, and the part before the present leg
    left, width = [], []
    for a, b, seg in zip(pts[:-1], pts[1:], segs):
        for s in np.arange(0.0, seg, step):
            z = Point(a + (b - a) * s / seg)
            d = sorted(o.distance(z) for o in obstacles) + [np.inf, np.inf]   # also right with one obstacle or none
            left.append(total - done - s)
            width.append(d[0] + min(d[1], sector.exterior.distance(z)))
        done += seg
    return np.array(left), np.array(width)