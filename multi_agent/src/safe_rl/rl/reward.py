

def step_reward(d_prev, d_now, reached, t_los, t_in, t_out, p):
    """Reward r_t for one second.

    d_prev, d_now     : distance to the waypoint before and after the second (km)
    reached           : True if the waypoint was reached in this second
    t_los, t_in, t_out: seconds in loss of separation, inside an obstacle, outside the sector
    """
    progress = (d_prev - d_now) / p.d_scale
    return (progress - p.c_step + p.r_goal * float(reached)
            - t_los - t_in - t_out)