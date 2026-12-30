"""Measure how quickly rookie corners and safeties converge after pass release."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PLAY = ["game_id", "play_id"]
KEY = [*PLAY, "nfl_id"]
RELEASE_WINDOW = 5  # frames at 10 Hz
CONTACT_RADIUS = 2.0  # yards; an approach landmark, not a contest grade
MAX_START_GAP = 15.0  # yards


def pair_metadata(data: Path, seasons: list[int]) -> pd.DataFrame:
    games = pd.read_csv(data / "games.csv", usecols=["game_id", "season", "season_type"])
    games = games[games.season_type.eq("REG") & games.season.isin(seasons)]
    players = pd.read_csv(data / "players.csv", usecols=["nfl_id", "draft_year", "nfl_position", "display_name"])
    plays = pd.read_csv(data / "player_play.csv", usecols=[
        *KEY, "team_abbr", "possession_team", "target", "pass_result", "pass_length", "play_description",
        "play_nullified_by_penalty", "coverage_assignment_at_snap", "team_coverage_man_zone", "lined_up_position",
    ])
    plays = plays[plays.pass_result.isin(["C", "I"]) & plays.play_nullified_by_penalty.eq("N")]
    plays = plays.assign(play_description=plays.play_description.str.replace(r"\s+", " ", regex=True).str.strip())
    plays = plays.merge(games[["game_id", "season"]], on="game_id", validate="many_to_one")
    targets = plays.loc[plays.target.eq(True) & plays.team_abbr.eq(plays.possession_team), KEY]
    targets = targets.loc[~targets.duplicated(PLAY, keep=False)].rename(columns={"nfl_id": "target_id"})
    defense = plays.loc[plays.team_abbr.ne(plays.possession_team)]
    defense = defense.loc[defense.coverage_assignment_at_snap.notna()
                          & defense.coverage_assignment_at_snap.ne("NO_ASSIGNMENT")]
    defense = defense.merge(players, on="nfl_id", validate="many_to_one")
    defense = defense[defense.draft_year.eq(defense.season) & defense.nfl_position.isin(["CB", "FS", "SS"])]
    defense["group"] = np.where(defense.nfl_position.eq("CB"), "CB", "Safety")
    print("Coverage candidates before matching a named target")
    print(defense.groupby(["season", "group"]).size().to_string())
    return defense.merge(targets, on=PLAY, validate="many_to_one")


def tracking_for_pairs(data: Path, pairs: pd.DataFrame, season: int) -> pd.DataFrame:
    defenders = pairs[KEY]
    receivers = pairs[[*PLAY, "target_id"]].rename(columns={"target_id": "nfl_id"})
    keys = pd.concat([defenders, receivers], ignore_index=True).drop_duplicates()
    parts = []
    for chunk in pd.read_csv(
        data / f"game_tracking_{season}.csv", usecols=[*KEY, "time", "x", "y", "event"],
        chunksize=500_000,
    ):
        matched = chunk.merge(keys, on=KEY, validate="many_to_one")
        if len(matched):
            parts.append(matched)
    if not parts:
        return pd.DataFrame(columns=[*KEY, "time", "x", "y", "event", "ms"])
    tracking = pd.concat(parts, ignore_index=True)
    clock = pd.to_datetime(tracking.time, format="ISO8601").astype("datetime64[ms]").astype("int64")
    tracking["ms"] = clock
    return tracking


def checked_positions(frames: pd.DataFrame, times: np.ndarray) -> np.ndarray | None:
    window = frames.loc[frames.ms.between(times[0], times[-1])].sort_values("ms")
    if not np.array_equal(window.ms.to_numpy(), times):
        return None
    xy = window[["x", "y"]].to_numpy()
    if not np.isfinite(xy).all() or (np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1.5).any():
        return None
    return xy


def score_pair(defender: pd.DataFrame, receiver: pd.DataFrame, release: int, arrival: int) -> dict:
    flight = arrival - release
    if flight <= 0 or flight > 3000 or flight % 100:
        return {"status": "invalid flight timing"}
    if flight < RELEASE_WINDOW * 100:
        return {"status": "flight under 0.5 s"}
    times = np.arange(release - 300, arrival + 1, 100)
    db_xy = checked_positions(defender, times)
    wr_xy = checked_positions(receiver, times)
    if db_xy is None or wr_xy is None:
        return {"status": "incomplete or invalid tracking window"}
    gap = np.linalg.norm(db_xy - wr_xy[-1], axis=1)
    start = 3  # pass release follows three pre-release intervals
    start_gap = gap[start]
    if start_gap > MAX_START_GAP:
        return {"status": "beyond 15 yd at release"}
    travel_needed = max(0.0, start_gap - CONTACT_RADIUS)
    travel = np.linalg.norm(np.diff(db_xy[start:start + RELEASE_WINDOW + 1], axis=0), axis=1).sum()
    movement = {
        "flight_s": flight / 1000,
        "release_time_utc": pd.Timestamp(release, unit="ms", tz="UTC").isoformat(),
        "arrival_time_utc": pd.Timestamp(arrival, unit="ms", tz="UTC").isoformat(),
        "destination_x_yd": wr_xy[-1, 0],
        "destination_y_yd": wr_xy[-1, 1],
        "release_gap_yd": start_gap,
        "target_gap_at_release_yd": np.linalg.norm(db_xy[start] - wr_xy[start]),
        "gap_after_05_yd": gap[start + RELEASE_WINDOW],
        "travel_05_yd": travel,
        "travel_needed_yd": travel_needed,
        "travel_05_ratio": travel / travel_needed if travel_needed else np.nan,
        "arrival_gap_yd": gap[-1],
        "within_2yd_at_arrival": bool(gap[-1] <= CONTACT_RADIUS),
    }
    if not travel_needed:
        return {
            **movement,
            "status": "already within 2 yd at release",
            "within_2yd_by_arrival": True,
            "time_to_2yd_s": 0.0,
        }

    # Require two successive intervals of progress toward the same destination.
    radial_speed = (gap[:-1] - gap[1:]) * 10
    moving = radial_speed >= 1.5
    after = moving[start:start + RELEASE_WINDOW]
    moves = np.flatnonzero(after[:-1] & after[1:])
    already_closing = bool(moving[start - 2:start].all())
    response = "already closing" if already_closing else "post-release close" if len(moves) else "no sustained close"
    first = int(moves[0]) if response == "post-release close" else None
    end = None if first is None else start + first + 3
    reached = np.flatnonzero(gap[start:] <= CONTACT_RADIUS)
    return {
        **movement,
        "status": "scored",
        "pre_release_radial_yd_s": radial_speed[:start].mean(),
        "read_close_05_yd": start_gap - gap[start + RELEASE_WINDOW],
        "response_state": response,
        "release_to_close_s": np.nan if first is None else first / 10,
        "post_onset_03_yd": np.nan if end is None or end >= len(gap) else gap[start + first] - gap[end],
        "within_2yd_by_arrival": bool(len(reached)),
        "time_to_2yd_s": np.nan if not len(reached) else reached[0] / 10,
    }


def score_plays(pairs: pd.DataFrame, tracking: pd.DataFrame) -> pd.DataFrame:
    tracks = {key: frame for key, frame in tracking.groupby(KEY, sort=False)}
    rows = []
    for row in pairs.itertuples(index=False):
        key = row.game_id, row.play_id
        defender = tracks.get((*key, row.nfl_id))
        receiver = tracks.get((*key, row.target_id))
        outcome = "incomplete"
        if row.pass_result == "C":
            touchdown = receiver is not None and receiver.event.eq("pass_outcome_touchdown").any()
            outcome = "touchdown" if touchdown else "catch"
        if defender is None or receiver is None:
            score = {"status": "paired tracking unavailable"}
        else:
            events = pd.concat([defender[["ms", "event"]], receiver[["ms", "event"]]])
            release = events.loc[events.event.eq("pass_forward"), "ms"].unique()
            arrival = events.loc[events.event.eq("pass_arrived"), "ms"].unique()
            if len(release) != 1 or len(arrival) != 1:
                score = {"status": "missing or ambiguous pass tags"}
            else:
                score = score_pair(defender, receiver, int(release[0]), int(arrival[0]))
        rows.append({**row._asdict(), "pass_outcome": outcome, **score})
    return pd.DataFrame(rows)


def fit_context(scored: pd.DataFrame) -> np.ndarray:
    # Context adjustment is diagnostic. Raw yards remain the actual metric.
    return np.linalg.lstsq(context_matrix(scored), scored.read_close_05_yd.to_numpy(), rcond=None)[0]


def context_matrix(rows: pd.DataFrame) -> np.ndarray:
    gap = rows.release_gap_yd.to_numpy()
    return np.column_stack([
        np.ones(len(rows)), gap, gap ** 2, rows.pre_release_radial_yd_s.to_numpy(),
        rows.team_coverage_man_zone.eq("MAN_COVERAGE").to_numpy(),
        rows.coverage_assignment_at_snap.str.startswith(("DEEP", "QUARTERS"), na=False).to_numpy(),
    ])


def split_half(scored: pd.DataFrame, metric: str, minimum: int) -> tuple[int, float, float, float]:
    group = scored.copy()
    group["half"] = group.groupby("nfl_id").game_id.rank(method="dense").mod(2)
    values = group.groupby(["nfl_id", "half"])[metric].agg(["median", "count"]).unstack()
    values = values.reindex(columns=pd.MultiIndex.from_product([["median", "count"], [0, 1]]))
    medians = values.loc[values["count"].ge(minimum).all(axis=1), "median"].to_numpy()
    if len(medians) < 5:
        return len(medians), np.nan, np.nan, np.nan
    r = float(np.corrcoef(medians.T)[0, 1])
    rng = np.random.default_rng(2027)
    draws = rng.integers(0, len(medians), (2500, len(medians)))
    by_half = medians[draws]
    centered = by_half - by_half.mean(axis=1, keepdims=True)
    denominator = np.sqrt((centered ** 2).sum(axis=1).prod(axis=1))
    valid = denominator > 0
    if not valid.any():
        return len(medians), r, np.nan, np.nan
    lower, upper = np.quantile((centered[:, :, 0] * centered[:, :, 1]).sum(axis=1)[valid] / denominator[valid],
                               [0.025, 0.975])
    return len(medians), r, float(lower), float(upper)


def report(scores: pd.DataFrame, output: Path) -> None:
    print("\nPair selection and exclusions")
    print(scores.groupby(["status", "season", "group"]).size().unstack(["season", "group"], fill_value=0).to_string())
    scored = scores[scores.status.eq("scored")].copy()
    summaries = []
    for role, role_rows in scored.groupby("group"):
        training = role_rows[role_rows.season.lt(2025)]
        if training.empty:
            continue
        coefficients = fit_context(training)
        for cohort, rows in [("development", training), ("2025", role_rows[role_rows.season.eq(2025)])]:
            if rows.empty:
                continue
            rows = rows.copy()
            rows["context_residual_yd"] = rows.read_close_05_yd - context_matrix(rows) @ coefficients
            print(f"\n{role} {cohort}: {len(rows)} scored reps, {rows.nfl_id.nunique()} players, "
                  f"{rows[PLAY].drop_duplicates().shape[0]} distinct plays")
            print(f"Median at release {rows.release_gap_yd.median():.2f} yd; "
                  f"raw score {rows.read_close_05_yd.median():+.2f} yd; "
                  f"arrival gap {rows.arrival_gap_yd.median():.2f} yd; "
                  f"within 2 yd by arrival {rows.within_2yd_by_arrival.mean():.1%}")
            print(rows.response_state.value_counts().to_string())
            print(f"Among detected new closes: median onset {rows.release_to_close_s.median():.1f} s, "
                  f"median 0.3 s progress {rows.post_onset_03_yd.median():.2f} yd")
            for minimum in [5, 3]:
                for metric in ["read_close_05_yd", "context_residual_yd"]:
                    n, r, lo, hi = split_half(rows, metric, minimum=minimum)
                    print(f"Alternating games ({minimum}+ reps/half), {metric}: "
                          f"n={n}, r={r:+.2f}, 95% CI [{lo:+.2f}, {hi:+.2f}]")
            summary = rows.groupby(["nfl_id", "display_name", "season", "group"]).agg(
                reps=("read_close_05_yd", "size"),
                games=("game_id", "nunique"),
                median_read_close_05_yd=("read_close_05_yd", "median"),
                median_context_residual_yd=("context_residual_yd", "median"),
                median_release_gap_yd=("release_gap_yd", "median"),
                within_2yd_by_arrival_rate=("within_2yd_by_arrival", "mean"),
                within_2yd_at_arrival_rate=("within_2yd_at_arrival", "mean"),
                new_close_reps=("release_to_close_s", "count"),
                median_release_to_close_s=("release_to_close_s", "median"),
                median_post_onset_03_yd=("post_onset_03_yd", "median"),
            ).reset_index()
            summaries.append(summary)
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / "reps.csv", index=False, float_format="%.4f")
    if summaries:
        pd.concat(summaries, ignore_index=True).to_csv(output / "players.csv", index=False, float_format="%.4f")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--include-2025", action="store_true")
    args = parser.parse_args()
    seasons = [2023, 2024, 2025] if args.include_2025 else [2023, 2024]
    pairs = pair_metadata(args.data, seasons)
    results = []
    for season, season_pairs in pairs.groupby("season"):
        print(f"Reading {season}: {len(season_pairs)} potential pairs", flush=True)
        tracking = tracking_for_pairs(args.data, season_pairs, int(season))
        results.append(score_plays(season_pairs, tracking))
    all_scores = pd.concat(results, ignore_index=True)
    assert len(all_scores) == len(pairs) and not all_scores.duplicated(KEY).any()
    report(all_scores, args.output)


if __name__ == "__main__":
    main()
