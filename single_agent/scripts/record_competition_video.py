"""Video (a looping GIF) of chosen seed-42 episodes flown by the submitted single-agent method.

The episodes are the ones of the result table: episode N is the N-th scenario of the seed-42 stream. The environment
and the policy are taken from scripts/evaluate_competition.py (its make_env and load_policy), so the flight shown is
the flight that script evaluates. The picture is the environment's own render (as in the organisers'
scripts/record_competition_gifs.py); this script only adds the flown track, a caption and the result of each episode.

    uv run python -m scripts.record_competition_video 0 1 2 3 4
    uv run python -m scripts.record_competition_video 0 1 2 3 4 --out ../media/single_agent.gif --every 10

One frame is taken every --every seconds of flight. Runs without a window."""
import argparse
import csv
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")        # no window: works over ssh too

import gymnasium as gym                                   # noqa: E402
import bluesky as bs                                      # noqa: E402
from gymnasium.utils import seeding                       # noqa: E402
from PIL import Image, ImageDraw, ImageFont               # noqa: E402
import scripts.evaluate_competition as official           # noqa: E402
from scripts.evaluate_leaderboard import scenario_hash    # noqa: E402

TABLE = "submission/leaderboard_sa.csv"
TRACK = (20, 60, 200)                                     # colour of the flown track
FONT = ImageFont.load_default(size=15)


class Film(gym.Wrapper):
    """Takes one picture every `every` seconds of flight and draws the flown track and a caption on it."""

    def __init__(self, env, every):
        super().__init__(env)
        self.every, self.frames, self.title = every, [], ""

    def reset(self, **kwargs):
        out = self.env.reset(**kwargs)
        self.second, self.track = 0, []
        self.picture()
        return out

    def step(self, action):
        out = self.env.step(action)                      # one second of flight
        self.second += 1
        if self.second % self.every == 0 or out[2] or out[3]:
            self.picture()
        return out

    def picture(self, note=None):
        base = self.env.unwrapped
        i = bs.traf.id2idx(base.agent)
        self.track.append(tuple(base.projection.project(bs.traf.lat[i], bs.traf.lon[i])))
        image = Image.fromarray(base.render())
        draw = ImageDraw.Draw(image)
        if len(self.track) > 1:
            draw.line(self.track, fill=TRACK, width=2)
        caption(draw, 6, f"{self.title}   t = {self.second} s")
        if note:
            caption(draw, image.height - 26, note)
        self.frames.append(image)


def caption(draw, y, text):
    """One line of text on a white band."""
    draw.rectangle([0, y - 3, draw.im.size[0], y + 19], fill=(255, 255, 255))
    draw.text((6, y), text, fill=(0, 0, 0), font=FONT)


def save_gif(frames, out_path, duration):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    frames = [f.quantize(colors=32, dither=Image.Dither.NONE) for f in frames]   # few colours: a small file
    frames[0].save(out_path, save_all=True, append_images=frames[1:], loop=0, duration=duration, optimize=True)
    print(f"wrote {out_path}  ({len(frames)} frames, {os.path.getsize(out_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("episodes", type=int, nargs="+", help="episode numbers of the seed-42 table")
    p.add_argument("--out", default="../media/single_agent.gif")
    p.add_argument("--every", type=int, default=10, help="seconds of flight between two frames")
    p.add_argument("--duration", type=int, default=80, help="milliseconds one frame is shown")
    p.add_argument("--hold", type=int, default=25, help="frames the last picture of an episode is held")
    args = p.parse_args()

    hold = official.make_env("sa")                       # ActionHold(SafeCompetitionEnv): the submitted environment
    base = hold.unwrapped
    base.render_mode = "rgb_array"
    film = Film(base, args.every)
    hold.env = film                                      # the pictures are taken between ActionHold and the environment
    act = official.load_policy("sa")
    rng, _ = seeding.np_random(official.SEED)            # the scenarios the first resets draw after reset(seed=42)
    scenarios = [base.scenario_generator.generate(rng) for _ in range(max(args.episodes) + 1)]
    table = {int(r["episode"]): r for r in csv.DictReader(open(TABLE))} if os.path.exists(TABLE) else {}

    for ep in args.episodes:
        base._fixed_scenario = scenarios[ep]             # reset flies this scenario instead of drawing one
        film.title = f"Single agent, seed {official.SEED}, episode {ep}"
        obs, info = hold.reset()
        same = ep in table and table[ep]["scenario_hash"] == scenario_hash(hold)
        terminated = truncated = False
        while not (terminated or truncated):
            obs, _, terminated, truncated, info = hold.step(act(obs))
        result = (f"{'goal reached' if info['waypoint_reached'] else 'goal not reached'} in {info['flight_time']:.0f} s, "
                  f"{info['intrusion_events']} intrusion events, {info['restricted_area_events']} obstacle entries, "
                  f"{info['sector_exit_events']} sector exits")
        film.frames.pop()                                # the last picture again, now with the result
        film.track.pop()
        film.picture(result)
        film.frames += [film.frames[-1]] * args.hold
        print(f"episode {ep}: {result}; scenario {'the same as' if same else 'NOT checked against'} the table's", flush=True)

    save_gif(film.frames, args.out, args.duration)
