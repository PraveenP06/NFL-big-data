# Defensive Tracking Lab

Open `index.html` in Chrome or Edge. Film Lab runs offline with a local video file. Build `data.js` for the Gap Race and Distance Close views. Use **Present** for fullscreen, **1** for Gap Race, **2** for Distance Close, **3** for The Prompt, and **4** for Film Lab.

On Windows, double-click `Open Film Lab.cmd` in File Explorer. From a PowerShell terminal at the repository root, run `Start-Process '.\presentation-app\index.html'`, then select **Film Lab** in the browser.

## Track end-zone or broadcast film

1. In **Gap Race**, choose **Analyze your film** and load a short, continuous MP4 or WebM clip. Select **End zone** or **Broadcast**. The clip stays in the browser.
2. Pause where the jersey is clear and click its center. The first tag also sets the start of the track. Add another linebacker if you want to follow multiple targets. The default window is up to four seconds. For a longer play, seek to the desired endpoint and select **Set end here**.
3. Select **Track forward**. The clip stays paused while the app reads a position every 0.05 seconds, compensates for camera movement when field detail supports it, and searches for the same player when a match is unclear. Missing positions stay blank. A detected camera cut pauses the run so you can re-tag visible players in the new shot or export the first shot.
4. For gap assignments, start at the snap and enable **Add offensive line for gap tracking**. Tag LT, LG, C, RG and RT from the offense’s perspective. Each linebacker gets the closest interior A/B gap by lateral alignment. The assignment stays fixed and the overlay follows the bordering blockers while they are located.
5. Replay the tracks, use **Next missing frame** to review a gap in coverage, or export the timestamped positions and statuses as CSV. The display interpolates between adjacent observed points in the same shot. The CSV retains sampled positions. For manual corrections, select the player and click their position. Continue tracking to rebuild later samples. Arrow keys nudge the selected marker when the video surface is focused, and Shift makes the nudge smaller.

Tracking follows the appearance of a tagged jersey and nearby motion. Player names and jersey numbers are labels you can enter. Similar uniforms, pileups, fast pans, large zoom changes and replays can leave unobserved samples or produce identity switches. Check the annotated playback before using the results. Gap assignment is a snap-alignment proxy and gap offsets are in image-space blocker spacings. Export before replacing or closing the clip.

## Three-minute demo

1. **The Prompt.** Ask whether Combine sensor movement predicts regular-season performance. Introduce two game measures that time a defender’s movement toward a destination.
2. **Gap Race.** Play Dee Ford’s fit and jump to runner crossing. He holds the inferred gap 0.4 seconds ahead of the runner. Switch to a miss or an unscored example to show why the app preserves those categories. The pilot contains 55 observations across 43 plays, with 17 scorable races and two fits.
3. **Distance Close.** In **Inside a rep**, choose a 10 Hz replay and use **Release** and **+0.5 s** to see the travel window. Use **Position → Cornerbacks** to compare man and zone by defender assignment. Read **Traveled %** alongside distance needed, the gap to the receiver at release, and proximity at arrival.
4. **The Prompt.** Show the 2025 holdout for yards closed in the first half-second. The baseline error was 0.670 yards and adding tracked W-drill speed brought it to 0.662 across 13 players. The paired interval crosses zero. Explain that a larger sample, repeatability across games, and credible gap assignment labels are the next evidence needed.

## Data and reproduction

The app is a local presentation using the 2017 NFL public tracking sample and the 2027 Kaggle competition data. The generated `data.js` includes derived per-play records and selected tracked positions. It is kept out of Git.

Download `players.csv`, `plays.csv`, and `tracking_gameId_2017090700.csv` from the [public 2017 NFL tracking sample](https://github.com/nfl-football-ops/Big-Data-Bowl/tree/master/Data) into `data/gap-fill/2017-sample`. Keep your Kaggle competition files in the folder passed to the analysis scripts. Run the following from the repository root with Node.js and the Python dependencies from `pyproject.toml`.

```powershell
node scripts/exploratory/linebacker_gap_fill.mjs data/gap-fill/2017-sample data/gap-fill/gap-fill.json
python scripts/exploratory/db_read_close.py ../nfl-big-data-bowl-2027/nfl-big-data-bowl-2027 reports/db_read_close --include-2025
python scripts/exploratory/db_read_close_timeline.py ../nfl-big-data-bowl-2027/nfl-big-data-bowl-2027 reports/db_read_close_timeline
node presentation-app/prepare-data.mjs --bowl-dir ../nfl-big-data-bowl-2027/nfl-big-data-bowl-2027
```

The builder reads `data/gap-fill/gap-fill.json`, `reports/db_read_close/{reps,players}.csv`, and `reports/db_read_close_timeline/{reps,window_summary}.csv`. The `--bowl-dir` path supplies the Combine join, holdout test, six coverage replays, and `player_career_successes.csv`. With the argument omitted, the app builds from the analysis exports and displays score checkpoints.

**Median distance traveled** adds up movement in any direction during the first 0.5 seconds after release on each selected rep, then takes the median. The travel sample covers non-nullified completions and incompletions with a unique target, at least 0.5 seconds of tagged flight, complete tracking, and a release distance within 15 yards of the destination.

**Traveled %** divides those yards by the straight-line distance needed at release to get within two yards of the destination. Reps already within two yards have no percentage and still contribute travel and proximity. **Distance Close** measures the change in the straight-line gap during the first half-second.

The cohort chart shows median distance to the destination at each checkpoint. Its sample counts show how many reps have tracking at each time.

In **Distance Close**, choose **Player & NFL stats** to see separate **Cornerbacks** and **Safeties** tables. Each table sorts independently and opens by position coverage grade. Each player has one row, with man and zone rep counts for the selected coverage filters. Games active, starts, snaps, and honors come from the competition’s career file. The app flags a starter benchmark of at least eight starts and a start rate of at least 50% of active games. An AP first- or second-team All-Pro selection or an original-ballot Pro Bowl selection takes priority in the outcome column.

Use **Coverage reps** above the tables to switch between man, zone, or both. The shared filters update counts and medians. The grades and coverage scores use each player's full rookie sample.

**Year-two defensive snaps** totals the player's regular-season defensive snaps for all teams in the season after their rookie year, using the same nflverse snap release. The export runs through 2025, so 2025 rookies have a blank year-two value. A zero means no defensive snaps in the complete second season. The comparison below the tables uses players with enough proximity reps and measured year-two outcomes to show how rookie snap share and the two tracking scores relate to later playing time.

**Inside a rep** shows the pass result and the competition play-by-play. A touchdown catch uses the tracking event tag. An incomplete pass may have a defender named in the text. The competition files do not provide a structured pass-breakup credit for these reps.

**Coverage production score** combines game volume and proximity using the full rookie sample. Each rep averages proximity at release and arrival. Each gap gets full credit within two yards and loses credit linearly over the next 15 yards. The release gap uses the targeted receiver in man and the destination in zone. The model averages rep credit within each game, sums the game averages, and scales the total as `100 × log(1 + total) / log(18)`, capped at 100. The **per-rep proximity score** weights release one-third and arrival two-thirds before averaging eligible reps.

**Position coverage grade** is a 0–100 percentile within the app's rookie position group, with half credit for ties. Cornerback rep scores weight proximity one-third at release and two-thirds at arrival. Safety rep scores give equal weight to proximity at arrival and the share of the starting gap to the two-yard radius that closed. A safety inside the radius at both endpoints earns full closing credit.

The production score's release weight was selected from 0, one-third, and one-half using correlation with rookie snap share in the original 2023–24 half-second sample. In the original 22-player 2025 cohort, the correlations were −0.02 for per-rep proximity, 0.80 for coverage production, and 0.87 for the count of tracked games alone. This comparison shows how strongly tracking exposure influences the production score.

**Rookie defensive snap %** shows the player's snap share and exact snap totals during the same regular season. The denominator covers all defensive snaps by their team that season, including games they missed. For Alex Austin, the only player with snap records for two teams in his rookie season, the denominator covers his active-roster stints in Houston and New England.

The rookie and year-two snap columns use [Pro Football Reference snap counts via nflverse](https://nflreadr.nflverse.com/reference/load_snap_counts.html). To rebuild `rookie-snaps.js`, save `players.csv` from the [players release](https://github.com/nflverse/nflverse-data/releases/tag/players) and the 2023–25 `snap_counts_YYYY.csv.gz` from the [snap counts release](https://github.com/nflverse/nflverse-data/releases/tag/snap_counts) in `data/raw` with an `nflverse_` prefix. Run `python presentation-app/prepare-rookie-snaps.py` from the repository root. It derives team-game denominators from the published player snap counts and rounded percentages.

## Gap Race methodology

The pilot follows the two blockers bordering an interior A or B gap from the snap. A linebacker registers a fit when his tracked center stays in the fit window for two consecutive frames. The runner’s first crossing of the snap line after the handoff sets the deadline. The linebacker must hold the gap through that frame and the previous frame. If the required tracking is missing, the target gap closes, or the runner never reaches the line in the observable window, the race is unscored.

The sample uses the nearest interior gap by lateral snap alignment. To supply independent assignments, add `--chart FILE.csv` to the gap-fill command. Use `gameId,playId,nflId,gap` and the optional `runConcept` column. The supported labels are `L-A`, `L-B`, `R-A`, and `R-B` from the offense’s perspective.

- [Distance Close scorer](../scripts/exploratory/db_read_close.py)
- [Catch or arrival timeline scorer](../scripts/exploratory/db_read_close_timeline.py)
- [Official competition brief](https://www.kaggle.com/competitions/nfl-big-data-bowl-2027/overview/submission-requirements)
