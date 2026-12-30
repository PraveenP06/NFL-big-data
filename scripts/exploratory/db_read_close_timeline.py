"""Export pre-release and in-flight gap profiles for rookie corners and safeties."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from db_read_close import CONTACT_RADIUS, KEY, MAX_START_GAP, checked_positions, pair_metadata, tracking_for_pairs

OFFSETS_MS = {
    "before_10": -1000,
    "before_05": -500,
    "release": 0,
    "after_05": 500,
    "after_10": 1000,
    "after_15": 1500,
    "after_20": 2000,
}

CLOSURE_WINDOWS = {
    "early_close_10_to_05_yd": ("before_10", "before_05"),
    "early_close_05_to_release_yd": ("before_05", "release"),
    "early_close_10_to_release_yd": ("before_10", "release"),
    "close_after_05_yd": ("release", "after_05"),
    "close_after_10_yd": ("release", "after_10"),
    "close_after_15_yd": ("release", "after_15"),
    "close_after_20_yd": ("release", "after_20"),
    "close_at_endpoint_yd": ("release", "endpoint"),
}


def event_times(events: pd.DataFrame, *names: str) -> np.ndarray:
    return events.loc[events.event.isin(names), "ms"].unique()


def endpoint_for(events: pd.DataFrame, result: str) -> tuple[int, str] | None:
    if result == "C":
        catches = event_times(events, "pass_outcome_caught", "pass_outcome_touchdown")
        if len(catches) == 1:
            return int(catches[0]), "receiver_at_tagged_catch"
    arrival = event_times(events, "pass_arrived")
    if len(arrival) == 1:
        source = "receiver_at_arrival_catch_tag_unavailable" if result == "C" else "receiver_at_arrival_incomplete"
        return int(arrival[0]), source
    return None


def gap_profile(
    defender: pd.DataFrame, receiver: pd.DataFrame, result: str,
) -> dict[str, object]:
    events = pd.concat([defender[["ms", "event"]], receiver[["ms", "event"]]], ignore_index=True)
    releases = event_times(events, "pass_forward")
    if len(releases) != 1:
        return {"status": "missing or ambiguous release"}
    release = int(releases[0])
    endpoint = endpoint_for(events, result)
    if endpoint is None:
        return {"status": "missing or ambiguous endpoint"}
    finish, source = endpoint
    flight = finish - release
    if flight <= 0 or flight > 3000 or flight % 100:
        return {"status": "invalid flight", "endpoint_source": source}

    target_xy = checked_positions(receiver, np.array([finish]))
    at_release = checked_positions(defender, np.array([release]))
    if target_xy is None or at_release is None:
        return {"status": "missing or invalid endpoint or release frame", "endpoint_source": source}
    start_gap = float(np.linalg.norm(at_release[0] - target_xy[0]))
    if not CONTACT_RADIUS < start_gap <= MAX_START_GAP:
        return {"status": "outside 2–15 yd release window", "endpoint_source": source, "gap_release_yd": start_gap}

    snaps = event_times(events, "ball_snap")
    snap = int(snaps[0]) if len(snaps) == 1 else None
    offsets = {**OFFSETS_MS, "endpoint": flight}
    gaps = {}
    for label, offset in offsets.items():
        instant = release + offset
        if offset > flight or (offset < 0 and (snap is None or instant < snap)):
            gaps[label] = np.nan
            continue
        times = np.arange(min(instant, release), max(instant, release) + 1, 100)
        xy = checked_positions(defender, times)
        index = 0 if offset < 0 else -1
        gaps[label] = np.nan if xy is None else float(np.linalg.norm(xy[index] - target_xy[0]))

    return {
        "status": "scored",
        "endpoint_source": source,
        "endpoint_s_after_release": flight / 1000,
        "release_utc": pd.Timestamp(release, unit="ms", tz="UTC").isoformat(),
        "endpoint_utc": pd.Timestamp(finish, unit="ms", tz="UTC").isoformat(),
        "destination_x_yd": target_xy[0, 0],
        "destination_y_yd": target_xy[0, 1],
        **{f"gap_{label}_yd": value for label, value in gaps.items()},
        **{label: gaps[start] - gaps[end] for label, (start, end) in CLOSURE_WINDOWS.items()},
    }


def score_profiles(pairs: pd.DataFrame, tracking: pd.DataFrame) -> pd.DataFrame:
    tracks = {key: frame for key, frame in tracking.groupby(KEY, sort=False)}
    scores = []
    for row in pairs.itertuples(index=False):
        play = row.game_id, row.play_id
        defender = tracks.get((*play, row.nfl_id))
        target = tracks.get((*play, row.target_id))
        if defender is None or target is None:
            profile = {"status": "paired tracking unavailable"}
        else:
            profile = gap_profile(defender, target, row.pass_result)
        scores.append({**row._asdict(), **profile})
    return pd.DataFrame(scores)


def write_profiles(profiles: pd.DataFrame, output: Path) -> None:
    print(profiles.groupby(["status", "group"]).size().unstack(fill_value=0).to_string())
    valid = profiles[profiles.status.eq("scored")]
    print(valid.groupby(["endpoint_source", "group"]).size().unstack(fill_value=0).to_string())
    if valid.empty:
        raise ValueError("No scored profiles")
    gap_columns = [f"gap_{label}_yd" for label in [*OFFSETS_MS, "endpoint"]]
    metrics = [*gap_columns, *CLOSURE_WINDOWS]
    summary = valid.melt(
        id_vars=["group", "nfl_id", "game_id", "play_id"], value_vars=metrics,
        var_name="metric", value_name="yards",
    ).dropna(subset=["yards"])
    by_metric = summary.groupby(["group", "metric"]).agg(
        reps=("yards", "size"), players=("nfl_id", "nunique"), median_yards=("yards", "median"),
    ).reset_index()
    print(by_metric.to_string(index=False))
    output.mkdir(parents=True, exist_ok=True)
    profiles.to_csv(output / "reps.csv", index=False, float_format="%.4f")
    by_metric.to_csv(output / "window_summary.csv", index=False, float_format="%.4f")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pairs = pair_metadata(args.data, [2023, 2024, 2025])
    results = []
    for season, rows in pairs.groupby("season"):
        print(f"Reading {season}: {len(rows)} candidate reps", flush=True)
        results.append(score_profiles(rows, tracking_for_pairs(args.data, rows, int(season))))
    profiles = pd.concat(results, ignore_index=True)
    assert len(profiles) == len(pairs) and not profiles.duplicated(KEY).any()
    write_profiles(profiles, args.output)


if __name__ == "__main__":
    main()
