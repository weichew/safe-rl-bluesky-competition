"""Video (a looping GIF) of chosen seed-42 episodes flown by the submitted multi-agent method.

The episodes are the ones of the result table: episode N is the N-th scenario of the seed-42 stream. The environment
and the policy are taken from scripts/evaluate_competition.py (its make_env and load_policy, with the critics' order,
the shared policy and the second policy), and the loop is that script's loop, so the flights shown are the flights
that script evaluates. The picture is the environment's own render (as in the organisers'
scripts/record_competition_gifs.py); this script only adds the flown tracks, a caption and the result of each episode.

    uv run python -m scripts.record_competition_video 0 1 2 3 4
    uv run python -m scripts.record_competition_video 0 1 2 3 4 --out ../media/multi_agent.gif --every 10

One frame is taken every --every seconds of flight. Runs without a window."""
import argparse
import csv
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")        # no window: works over ssh too

import bluesky as bs                                      # noqa: E402
from gymnasium.utils import seeding                       # noqa: E402
from PIL import Image, ImageDraw, ImageFont               # noqa: E402
import scripts.evaluate_competition as official           # noqa: E402
from scripts.evaluate_leaderboard import scenario_hash    # noqa: E402

TABLE = "submission/leaderboard_ma.csv"
TRACK = (20, 60, 200)                                     # colour of the flown tracks
FONT = ImageFont.load_default(size=15)


def caption(draw, y, text):
    """One line of text on a white band."""
    draw.rectangle([0, y - 3, draw.im.size[0], y + 19], fill=(255, 255, 255))
    draw.text((6, y), text, fill=(0, 0, 0), font=FONT)


def picture(base, tracks, title, note=None):
    """The environment's picture of this second with the flown tracks and the caption drawn on it."""
    for a in base.agents:
        i = bs.traf.id2idx(a)
        if i >= 0:
            tracks.setdefault(a, []).append(tuple(base.projection.project(bs.traf.lat[i], bs.traf.lon[i])))
    image = Image.fromarray(base.render())
    draw = ImageDraw.Draw(image)
    for track in tracks.values():
        if len(track) > 1:
            draw.line(track, fill=TRACK, width=2)
    caption(draw, 6, f"{title}   t = {int(base.sim_time)} s   {len(base.agents)} aircraft flying")
    if note:
        caption(draw, image.height - 26, note)
    return image


def save_gif(frames, out_path, duration):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    frames = [f.quantize(colors=32, dither=Image.Dither.NONE) for f in frames]   # few colours: a small file
    frames[0].save(out_path, save_all=True, append_images=frames[1:], loop=0, duration=duration, optimize=True)
    print(f"wrote {out_path}  ({len(frames)} frames, {os.path.getsize(out_path) / 1e6:.1f} MB)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("episodes", type=int, nargs="+", help="episode numbers of the seed-42 table")
    p.add_argument("--out", default="../media/multi_agent.gif")
    p.add_argument("--every", type=int, default=10, help="seconds of flight between two frames")
    p.add_argument("--duration", type=int, default=80, help="milliseconds one frame is shown")
    p.add_argument("--hold", type=int, default=25, help="frames the last picture of an episode is held")
    args = p.parse_args()

    env = official.make_env("ma")                        # Submission(SafeCompetitionZooEnv): the submitted environment
    base = env.env
    base.render_mode = "rgb_array"
    act = official.load_policy("ma")
    rng, _ = seeding.np_random(official.SEED)            # the scenarios the first resets draw after reset(seed=42)
    scenarios = [base.scenario_generator.generate(rng) for _ in range(max(args.episodes) + 1)]
    table = {}
    if os.path.exists(TABLE):
        table = {int(r["episode"]): r["scenario_hash"] for r in csv.DictReader(open(TABLE))}

    frames = []
    for ep in args.episodes:
        base._fixed_scenario = scenarios[ep]             # reset flies this scenario instead of drawing one
        title = f"Multi agent, seed {official.SEED}, episode {ep}"
        observations, infos = env.reset()
        same = table.get(ep) == scenario_hash(base)
        tracks, records = {}, []
        frames.append(picture(base, tracks, title))
        while env.agents:                                # the loop of run_multi_agent in scripts/evaluate_competition.py
            actions = {a: act(observations[a]) for a in env.agents}
            observations, _, terminations, truncations, infos = env.step(actions)
            for a in infos:
                if terminations[a] or truncations[a]:
                    records.append(dict(infos[a]))
            if int(base.sim_time) % args.every == 0 and env.agents:
                frames.append(picture(base, tracks, title))
        result = (f"{sum(r['waypoint_reached'] for r in records)} of {len(records)} goals reached, "
                  f"{sum(r['intrusion_events'] for r in records)} intrusion events, "
                  f"{sum(r['restricted_area_events'] for r in records)} obstacle entries, "
                  f"{sum(r['sector_exit_events'] for r in records)} sector exits")
        frames += [picture(base, tracks, title, result)] * (args.hold + 1)
        print(f"episode {ep}: {result}, last arrival at {max(r['flight_time'] for r in records):.0f} s; "
              f"scenario {'the same as' if same else 'NOT checked against'} the table's", flush=True)

    save_gif(frames, args.out, args.duration)
