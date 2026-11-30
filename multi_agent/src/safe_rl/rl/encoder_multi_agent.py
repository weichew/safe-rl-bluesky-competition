"""Network module for the multi-agent observation: walls and route as in the single-agent module; the other aircraft
through attention in which the distance between two aircraft enters the weight."""
import math
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from safe_rl.rl.encoder import RouteEncoder, SetAttention


class DistanceAttention(nn.Module):
    """Attention with the distance between two aircraft inside the weight. For a receiver i and a sender j, per head:
    weight = softmax over j of  key_s(h_j) . (key_r(h_i) + key_e(e_ij)) / sqrt(key width),
    with e_ij the distance between i and j. The result for i is the weighted sum of value(h_j)."""

    def __init__(self, d=64, heads=4, e_dim=1):
        super().__init__()
        self.heads, self.dk = heads, d // heads
        self.key_s = nn.Linear(d, d)                            # key of the sender
        self.key_r = nn.Linear(d, d)                            # key of the receiver
        self.key_e = nn.Sequential(nn.Linear(e_dim, d), nn.ReLU(), nn.Linear(d, d))   # key of the distance between them
        self.value = nn.Linear(d, d)
        self.out = nn.Linear(d, d)

    def forward(self, recv, send, edge, pad):
        """recv (batch, R, d), send (batch, S, d), edge (batch, R, S, e_dim), pad (batch, S) True = sender ignored."""
        B, R, _ = recv.shape
        split = lambda x: x.view(*x.shape[:-1], self.heads, self.dk)      # last axis -> (heads, key width)
        ks = split(self.key_s(send))                            # (batch, S, heads, dk)
        kr = split(self.key_r(recv))                            # (batch, R, heads, dk)
        ke = split(self.key_e(edge))                            # (batch, R, S, heads, dk)
        logit = ((kr[:, :, None] + ke) * ks[:, None]).sum(-1) / math.sqrt(self.dk)    # (batch, R, S, heads)
        logit = logit.masked_fill(pad[:, None, :, None], float("-inf"))
        w = torch.softmax(logit, dim=2)                         # over the senders
        v = split(self.value(send))                             # (batch, S, heads, dk)
        y = torch.einsum("brsh,bshk->brhk", w, v).reshape(B, R, -1)       # weighted sum, heads joined again
        return self.out(y)                                      # (batch, R, d)


class AircraftEncoder(nn.Module):
    """Rows of the other aircraft -> two vectors. Stage 1: the rows look at each other, with the distance between two
    other aircraft in the weight. Stage 2: our own aircraft gathers them, with its own distance to each in the weight.
    Second vector: the largest value of each entry over the rows after stage 1."""

    def __init__(self, in_dim, q_dim, d=64, heads=4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.ReLU(), nn.Linear(d, d))
        self.norm1 = nn.LayerNorm(d)
        self.among = DistanceAttention(d, heads)                # stage 1
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 2 * d), nn.ELU(), nn.Linear(2 * d, d))
        self.query = nn.Linear(q_dim, d)                        # query from our own inputs
        self.gather = DistanceAttention(d, heads)               # stage 2

    def forward(self, rows, mask, pair_distance, own):
        pad = (mask < 0.5).clone()                              # True = this aircraft has left, ignored
        empty = pad.all(dim=1)
        pad[empty, 0] = False                                   # all rows ignored would give NaN
        x = self.inp(rows)                                      # (batch, rows, d)
        h = self.norm1(x)
        x = x + self.among(h, h, pair_distance.unsqueeze(-1), pad)        # the other aircraft look at each other
        x = x + self.ffn(self.norm2(x))
        q = self.query(own).unsqueeze(1)                        # (batch, 1, d)
        e = rows[:, None, :, 4:5]                               # (batch, 1, rows, 1): column 4 = our distance to it / 50 km
        a = self.gather(q, x, e, pad)[:, 0]                     # (batch, d): our own aircraft gathers
        real = mask.unsqueeze(-1) > 0.5                         # (batch, rows, 1)
        z = torch.where(real, x, torch.full_like(x, -1e9)).max(dim=1).values          # an absent row never wins the max
        gone = empty.unsqueeze(-1)                              # all other aircraft have left -> zeros
        return torch.where(gone, torch.zeros_like(a), a), torch.where(gone, torch.zeros_like(z), z)


class AircraftExtractor(BaseFeaturesExtractor):
    """Walls: self-attention, then pooling with a query from our own inputs. Route: RouteEncoder, which also looks at
    the walls. Other aircraft: AircraftEncoder. The remaining keys (own state, nine pairs, the layer's last answer,
    time left) flattened and joined.
    numbers=True (the critics' copy): each other aircraft's row is extended by its two numbers in force and its next
    two numbers (key other_numbers), and, if the observation has the key other_order, by whether that aircraft is
    before or after ours in the order of precedence. The actor's copy is built with numbers=False and never reads
    those keys."""
    SKIP = ("edges", "edge_mask", "route", "route_mask", "intruders", "intruder_mask", "pair_distance", "other_numbers",
            "other_order")

    def __init__(self, observation_space, set_dim=64, numbers=False):
        sp = observation_space.spaces
        other_keys = sorted(k for k in sp if k not in self.SKIP)
        n_other = sum(int(np.prod(sp[k].shape)) for k in other_keys)
        super().__init__(observation_space, features_dim=4 * set_dim + n_other)
        self.other_keys, self.numbers = other_keys, numbers
        self.order = numbers and "other_order" in sp          # a model trained before other_order existed reads without it
        self.edge_enc = SetAttention(sp["edges"].shape[1], n_other, set_dim)
        self.route_enc = RouteEncoder(sp["route"].shape[1], set_dim, heads=4, max_len=sp["route"].shape[0])
        row_dim = sp["intruders"].shape[1] + (sp["other_numbers"].shape[1] if numbers else 0) + (sp["other_order"].shape[1] if self.order else 0)
        self.aircraft_enc = AircraftEncoder(row_dim, n_other, set_dim)

    def forward(self, obs):
        other = torch.cat([obs[k].reshape(obs[k].shape[0], -1) for k in self.other_keys], dim=1)   # own state, pairs, filter, ...
        z_walls, walls, wall_pad = self.edge_enc(obs["edges"], obs["edge_mask"], other)
        rows = obs["intruders"]
        if self.numbers:
            rows = torch.cat([rows, obs["other_numbers"]] + ([obs["other_order"]] if self.order else []), dim=2)
        a, z = self.aircraft_enc(rows, obs["intruder_mask"], obs["pair_distance"], other)
        r = self.route_enc(obs["route"], obs["route_mask"], walls, wall_pad)
        return torch.cat([z_walls, a, z, r, other], dim=1)      # (batch, 4 * set_dim + n_other)