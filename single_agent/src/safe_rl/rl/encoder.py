import numpy as np
import torch
import torch.nn as nn
import math
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class RouteEncoder(nn.Module):
    """Ordered route points -> one vector: order encoding, self-attention, cross-attention to the walls, learned-query pooling."""

    def __init__(self, in_dim=3, d=64, heads=4, max_len=8):
        super().__init__()
        self.inp = nn.Linear(in_dim, d)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe = torch.zeros(max_len, d)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)                          # fixed code for 1st, 2nd, ... point (not learned)
        self.norm1 = nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.ELU(), nn.Linear(2 * d, d), nn.ELU())
        self.norm3 = nn.LayerNorm(d)
        self.cross = nn.MultiheadAttention(d, heads, batch_first=True)   # route points look at the walls
        self.query = nn.Parameter(torch.randn(d))              # learned query for the pooling
        self.pool = nn.MultiheadAttention(d, heads, batch_first=True)

    def forward(self, route, mask, walls=None, wall_pad=None):
        pad = (mask < 0.5).clone()                              # True = padding row, ignored
        pad[pad.all(dim=1), 0] = False                          # all rows ignored would give NaN
        x = self.inp(route) + self.pe[:route.shape[1]]          # (batch, points, d)
        h = self.norm1(x)
        x = x + self.self_attn(h, h, h, key_padding_mask=pad, need_weights=False)[0]   # points look at each other
        x = x + self.ffn(self.norm2(x))
        if walls is not None:                                   # each point looks at the walls: gap width beside it
            h = self.norm3(x)
            x = x + self.cross(h, walls, walls, key_padding_mask=wall_pad, need_weights=False)[0]
        q = self.query.expand(route.shape[0], 1, -1)            # (batch, 1, d)
        return self.pool(q, x, x, key_padding_mask=pad, need_weights=False)[0][:, 0]   # (batch, d)


class SetAttention(nn.Module):
    """Set of rows -> one vector: shared MLP per row, one self-attention block, pooling with a query from our own inputs."""

    def __init__(self, in_dim, q_dim, d=64, heads=4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.ReLU(), nn.Linear(d, d))
        self.norm1 = nn.LayerNorm(d)
        self.self_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.ELU(), nn.Linear(2 * d, d))
        self.query = nn.Linear(q_dim, d)                        # query from our own inputs
        self.pool = nn.MultiheadAttention(d, heads, batch_first=True)

    def forward(self, rows, mask, own):
        pad = (mask < 0.5).clone()                              # True = padding row, ignored
        empty = pad.all(dim=1)
        pad[empty, 0] = False                                   # all rows ignored would give NaN
        x = self.inp(rows)                                      # (batch, rows, d)
        h = self.norm1(x)
        x = x + self.self_attn(h, h, h, key_padding_mask=pad, need_weights=False)[0]   # walls look at each other
        x = x + self.ffn(self.norm2(x))
        q = self.query(own).unsqueeze(1)                        # (batch, 1, d)
        out = self.pool(q, x, x, key_padding_mask=pad, need_weights=False)[0][:, 0]    # (batch, d)
        out = torch.where(empty.unsqueeze(-1), torch.zeros_like(out), out)
        return out, x, pad                                      # pooled vector, wall vectors, their padding


class SetExtractor(BaseFeaturesExtractor):
    """Edges (obstacle + sector walls): self-attention, then own-state pooling. Intruders: shared network,
    own-state attention + masked max. Route: RouteEncoder, which also looks at the walls. The other keys flattened and joined."""
    SETS = {"edges": "edge_mask", "intruders": "intruder_mask"}       # set key -> its mask key

    def __init__(self, observation_space, set_dim=64):
        set_keys = [k for k in self.SETS if k in observation_space.spaces]
        self.use_route = "route_mask" in observation_space.spaces           # route as an ordered set of points
        skip = set(set_keys) | {self.SETS[k] for k in set_keys}
        if self.use_route:
            skip |= {"route", "route_mask"}
        other_keys = sorted(k for k in observation_space.spaces if k not in skip)
        n_other = sum(int(np.prod(observation_space.spaces[k].shape)) for k in other_keys)
        super().__init__(observation_space, features_dim=set_dim * len(set_keys) + set_dim
                         + set_dim * self.use_route + n_other)
        self.set_keys, self.other_keys = set_keys, other_keys
        if self.use_route:
            n_pts, in_dim = observation_space.spaces["route"].shape
            self.route_enc = RouteEncoder(in_dim, set_dim, heads=4, max_len=n_pts)
        if "edges" in set_keys:                                        # obstacle + sector walls: self-attention, then own-state pooling
            self.edge_enc = SetAttention(observation_space.spaces["edges"].shape[1], n_other, set_dim)
        self.phi = nn.ModuleDict({                                     # separate weights per set (intruders)
            k: nn.Sequential(nn.Linear(observation_space.spaces[k].shape[1], set_dim), nn.ReLU(),
                             nn.Linear(set_dim, set_dim))
            for k in set_keys if k != "edges"})
        self.query = nn.Linear(n_other, set_dim)                       # query from our own inputs (ego-attention on intruders)
        nn.init.zeros_(self.query.weight)                              # zeros = plain mean at the start, as before
        nn.init.zeros_(self.query.bias)
        self.attn = nn.MultiheadAttention(set_dim, num_heads=4, batch_first=True)

    def forward(self, obs):
        other = torch.cat([obs[k].flatten(start_dim=1) for k in self.other_keys], dim=1)   # goal, speed, sector, ...
        parts = []
        walls = wall_pad = None                                        # wall vectors, passed on to the route
        for k in self.set_keys:
            if k == "edges":                                           # walls look at each other, then own-state pooling
                z, walls, wall_pad = self.edge_enc(obs[k], obs[self.SETS[k]], other)
                parts.append(z)                                        # (batch, set_dim)
                continue
            h = self.phi[k](obs[k])                                    # (batch, rows, set_dim)
            if k == "intruders":                                       # attention on the real vectors, before padding is set to -1e9
                pad = obs[self.SETS[k]] < 0.5                           # True = padding row, ignored
                empty = pad.all(dim=1)
                pad = pad.clone()
                pad[empty, 0] = False                                   # all rows ignored would give NaN
                q = self.query(other).unsqueeze(1)                     # (batch, 1, set_dim): query from our own state
                a, _ = self.attn(q, h, h, key_padding_mask=pad)         # (batch, 1, set_dim)
                a = torch.where(empty.unsqueeze(-1), torch.zeros_like(a[:, 0]), a[:, 0])
                parts.append(a)
            real = obs[self.SETS[k]].unsqueeze(-1) > 0.5               # (batch, rows, 1)
            h = torch.where(real, h, torch.full_like(h, -1e9))         # padding never wins the max
            z = h.max(dim=1).values                                    # (batch, set_dim)
            z = torch.where(real.any(dim=1), z, torch.zeros_like(z))   # empty set (all intruders gone) -> zeros
            parts.append(z)
        if self.use_route:
            parts.append(self.route_enc(obs["route"], obs["route_mask"], walls, wall_pad))   # (batch, set_dim)
        parts.append(other)
        return torch.cat(parts, dim=1)