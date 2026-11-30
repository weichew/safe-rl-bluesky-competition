from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    # --- Time ---
    dt: float = 1.0              # s, simulator step and filter step (Delta t)

    # --- Aircraft ---
    phi_max: float = 25.0        # deg, BlueSky's bank angle in turns
    g0: float = 9.80665e-3       # km/s^2, gravity in km

    # --- Obstacles ---
    r: float = 0.15       # km, safety margin around each polygon (r).
    route_margins: tuple = (5.0, 2.5, 1.165, 0.34, 0.15)   # km, planner margins at obstacles and sector edge, widest first


    # --- Reward ---
    d_scale: float = 10.0     # km; progress is divided by this
    r_goal: float = 8.0       # bonus for reaching the waypoint
    c_step: float = 0.01     # cost per second
    route_stretch: float = 1.25   # widest margin whose route is at most this times the shortest one
    r_timeout: float = 10.0   # penalty when the time limit runs out (training only)
    pair_offsets: tuple = (-1.0, 0.0, 1.0)   # the fixed pairs shown to the policy: first number (direction offset)
    pair_speeds: tuple = (0.0, -0.5, -1.0)   # and second number (target speed); 3 x 3 = 9 pairs
    margin_min: float = 2.0    # km, a path's margin to the other aircraft below this counts as low
    c_margin: float = 0.01     # cost per second, at full size when that margin is zero or negative

    # --- Intruder check ---
    T_h: float = 220.0       # s, intruders are checked up to this time ahead

    # --- Speed and acceleration (BlueSky A320 at the env altitude) ---
    a_max: float = 0.86e-3     # km/s^2, largest acceleration and deceleration
    v_min: float = 68.1e-3     # km/s, slowest true airspeed
    v_max: float = 165.6e-3    # km/s, fastest true airspeed
    gamma_v: float = 0.1       # 1/s, how fast the speed limits close in

    # --- Gatekeeper ---
    pilot_gain: float = 0.1    # pilot turn gain (k_p)
    d_pass: float = 1.0        # km, a route point counts as reached within this distance
    T_S_max: float = 300.0     # s, longest switch time checked
    goal_outside_radius: float = 1.0   # km, a goal inside an obstacle is reached from outside if a circle of this radius fits into the part of its disc outside the obstacles

    tree_block: float = 20.0   # s, one block of an escape: full-rate left turn, straight, or full-rate right turn
    tree_depth: int = 4        # blocks in a sequence: 3 ** 4 = 81 sequences of 80 s
    tree_step: float = 5.0     # s, a sequence may stop and circle every this many seconds
    slack_rate: float = 0   # km/s, the intruder ring grows by this much per second of time ahead


    buffer_size: int = 300_000
    learning_starts: int = 2_000
    train_freq: int = 1
    gradient_steps: int = -1    # updates per step of the 8 processes
    learning_rate: float = 3e-4
    batch_size: int = 256

    c_refuse: float = 0.02     # cost per second in which the gatekeeper did not accept the proposal
    c_block: float = 0.02      # multi-agent: cost per second for each other aircraft whose path was refused because of this aircraft's stored plan
    ent_start: float = 0.1     # SAC's starting weight on acting randomly
    target_entropy: float = -1.0   # how much randomness SAC keeps in the policy; the library's default for two numbers is -2
    offset_max: float = 30.0   # deg, largest direction offset: the policy's first number times this, left of the next route point if positive
    offset_fade: float = 20.0  # km, the offset is full beyond this distance from the next route point and shrinks to zero at the point
    decision: float = 30.0     # s, one policy decision lasts this long

    n_critics: int = 5
    
    fine_scales: tuple = (0.5, 2.0)   # km: margins and closest distances are also given at these scales, measured from the limit
    width_scales: tuple = (0.5, 3.0, 10.0)   # km: the narrowest free width ahead on the route is given at these scales

    d_goal: float = 5.0        # km, the environment takes an aircraft out within this distance of its goal (its distance_margin)