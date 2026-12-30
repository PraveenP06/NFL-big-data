import { createReadStream } from 'node:fs';
import { readFile, writeFile } from 'node:fs/promises';
import { resolve, sep } from 'node:path';
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { buildCombineStudy } from './combine-study.mjs';

const app = new URL('./', import.meta.url);
const repo = new URL('../', app);
const careerColumns = [
  'career_defensive_snaps', 'career_special_teams_snaps', 'career_games_active', 'career_games_started',
  'ap_all_pro_1st_team', 'ap_all_pro_2nd_team', 'pro_bowl_original_ballot',
];
const numericColumns = new Set(['season', 'draft_year', 'reps', 'games', 'players', ...careerColumns]);
const booleanColumns = new Set(['target', 'within_2yd_by_arrival', 'within_2yd_at_arrival']);

function csvFields(row) {
  const fields = /,(?:"((?:[^"]|"")*)"|([^,"]*))/g;
  return [...(`,${row}`).matchAll(fields)].map(([, quoted, bare]) => (
    quoted?.replaceAll('""', '"') ?? bare
  ));
}

function parseCsv(source) {
  const [header, ...rows] = source.replace(/^\uFEFF/, '').trimEnd().split(/\r?\n/);
  const columns = csvFields(header);
  return rows.map((row, index) => {
    const cells = csvFields(row);
    if (columns.length !== cells.length) throw new Error(`Invalid CSV row ${index + 2}`);
    return Object.fromEntries(columns.map((column, cellIndex) => {
      const value = cells[cellIndex];
      if (value === '') return [column, null];
      if (booleanColumns.has(column)) {
        if (value === 'True' || value === 'False') return [column, value === 'True'];
        throw new Error(`Invalid boolean in ${column} on CSV row ${index + 2}`);
      }
      if (numericColumns.has(column) || /(_yd|_yd_s|_s|_rate|_ratio|_reps|_yards|_length)$/.test(column)) {
        const number = Number(value);
        if (!Number.isFinite(number)) throw new Error(`Invalid number in ${column} on CSV row ${index + 2}`);
        return [column, number];
      }
      return [column, value];
    }));
  });
}

async function careerOutcomes(bowl, distance) {
  const source = await readFile(new URL('player_career_successes.csv', bowl), 'utf8').catch(error => {
    if (error.code === 'ENOENT') return null;
    throw error;
  });
  if (source === null) return undefined;
  const defenders = new Set(distance.map(row => row.nfl_id));
  return Object.fromEntries(parseCsv(source).filter(row => defenders.has(row.nfl_id)).map(row => [
    row.nfl_id, Object.fromEntries(careerColumns.map(column => [column, row[column]])),
  ]));
}

async function combineCoverage(bowl, players) {
  const scoreIds = new Set(players.map(player => `${player.season}/${player.nfl_id}`));
  const official = new Map();
  const results = await readFile(new URL('combine_results.csv', bowl), 'utf8');
  const [resultHeader, ...resultRows] = results.trimEnd().split(/\r?\n/);
  const columns = csvFields(resultHeader);
  const yearIndex = columns.indexOf('draft_year');
  const playerIndex = columns.indexOf('nfl_id');
  for (const row of resultRows) {
    const values = csvFields(row);
    const key = `${values[yearIndex]}/${values[playerIndex]}`;
    if (scoreIds.has(key)) official.set(key, values);
  }

  const tracking = createInterface({
    input: createReadStream(new URL('combine_tracking.csv', bowl)),
    crlfDelay: Infinity,
  });
  const drills = new Map();
  const dbSkillIds = new Set();
  const dbTrackedIds = new Set();
  const skillTypes = new Set();
  const linebackerSkills = new Map();
  const wDrillAttempts = new Map();
  for await (const row of tracking) {
    const [season, eventId, id, entity, timestamp, type, drill, attempt, x, y] = row.split(',', 10);
    if (entity !== 'PLAYER' || !x || !y || !Number.isFinite(Number(x)) || !Number.isFinite(Number(y))) continue;
    if (type.startsWith('SKILL_DRILLS_')) skillTypes.add(type);
    const key = `${season}/${id}`;
    if (type === 'SKILL_DRILLS_LB') {
      if (!linebackerSkills.has(drill)) linebackerSkills.set(drill, new Set());
      linebackerSkills.get(drill).add(key);
    }
    if (!scoreIds.has(key)) continue;
    dbTrackedIds.add(key);
    if (type !== 'SKILL_DRILLS_DB') continue;
    dbSkillIds.add(key);
    if (!drills.has(drill)) drills.set(drill, new Set());
    drills.get(drill).add(key);
    if (drill !== 'W_DRILL' || !eventId || !attempt || attempt === 'NA') continue;
    const time = Date.parse(`${timestamp}Z`);
    if (!Number.isFinite(time)) continue;
    if (!wDrillAttempts.has(key)) wDrillAttempts.set(key, new Map());
    const playerAttempts = wDrillAttempts.get(key);
    const attemptKey = `${eventId}/${attempt}`;
    if (!playerAttempts.has(attemptKey)) playerAttempts.set(attemptKey, []);
    playerAttempts.get(attemptKey).push({ time, x: Number(x), y: Number(y) });
  }

  const fortyIndex = columns.indexOf('forty');
  const splitIndex = columns.indexOf('ten_yd_split');
  const validNumber = value => value != null && value !== '' && Number.isFinite(Number(value));
  const summarize = cohort => {
    const keys = cohort.map(player => `${player.season}/${player.nfl_id}`);
    const count = lookup => keys.filter(key => lookup.has(key)).length;
    return {
      scoredPlayers: keys.length,
      officialResults: count(official),
      fortyYardResults: keys.filter(key => validNumber(official.get(key)?.[fortyIndex])).length,
      tenYardSplits: keys.filter(key => validNumber(official.get(key)?.[splitIndex])).length,
      anyCombineTracking: count(dbTrackedIds),
      dbSkillTracking: count(dbSkillIds),
    };
  };
  const combine = {
    ...summarize(players),
    byGroup: Object.fromEntries(['CB', 'Safety'].map(group => [
      group, summarize(players.filter(player => player.group === group)),
    ])),
    drills: [...drills].sort(([left], [right]) => left.localeCompare(right)).map(([name, ids]) => ({
      name,
      players: ids.size,
    })),
    skillTrackingTypes: [...skillTypes].sort(),
    linebackerSkillTracking: {
      players: new Set([...linebackerSkills.values()].flatMap(ids => [...ids])).size,
      drills: [...linebackerSkills].map(([name, ids]) => ({ name, players: ids.size })),
    },
  };
  const officialSplits = new Map([...official].filter(([, values]) => validNumber(values[splitIndex]))
    .map(([key, values]) => [key, Number(values[splitIndex])]));
  return { combine, study: buildCombineStudy(players, officialSplits, wDrillAttempts) };
}

const { values: options } = parseArgs({ options: { 'bowl-dir': { type: 'string' } } });
const sources = {
  gap: 'data/gap-fill/gap-fill.json',
  distance: 'reports/db_read_close/reps.csv',
  profiles: 'reports/db_read_close_timeline/reps.csv',
  windows: 'reports/db_read_close_timeline/window_summary.csv',
  players: 'reports/db_read_close/players.csv',
};

const data = Object.fromEntries(await Promise.all(Object.entries(sources).map(async ([key, path]) => {
  const source = await readFile(new URL(path, repo), 'utf8');
  return [key, key === 'gap' ? JSON.parse(source) : parseCsv(source)];
})));

const pairKey = row => `${row.game_id}/${row.play_id}/${row.nfl_id}`;
const distanceKeys = new Set(data.distance.map(pairKey));
const profileKeys = new Set(data.profiles.map(pairKey));
if (distanceKeys.size !== data.distance.length || profileKeys.size !== data.profiles.length) {
  throw new Error('Distance exports contain duplicate defender/play pairs');
}
if (distanceKeys.size !== profileKeys.size || [...distanceKeys].some(key => !profileKeys.has(key))) {
  throw new Error('Distance exports cover different defender/play pairs');
}

async function exampleTraces(bowl, distance) {
  const examples = new Map();
  const earlyReps = distance
    .filter(row => row.season === 2023 && row.status === 'scored' && row.flight_s >= 0.8
      && Number.isFinite(row.release_gap_yd)
      && ['post-release close', 'already closing', 'no sustained close'].includes(row.response_state))
    .sort((left, right) => left.game_id.localeCompare(right.game_id) || left.play_id - right.play_id);
  for (const row of earlyReps) {
    const category = `${row.group}/${row.response_state}`;
    if (!examples.has(category)) examples.set(category, []);
    if (examples.get(category).length < 12) examples.get(category).push(row);
  }

  const positions = new Map();
  const requested = new Set();
  const tracks = [...examples.values()].flat().map(row => {
    const play = `${row.game_id}/${row.play_id}`;
    const release = Date.parse(row.release_time_utc);
    const arrival = Date.parse(row.arrival_time_utc);
    const times = Array.from({ length: (arrival - release) / 100 + 4 }, (_, index) => (
      release + (index - 3) * 100
    ));
    for (const id of [row.nfl_id, row.target_id]) {
      for (const time of times) requested.add(`${play}/${id}/${time}`);
    }
    return { row, play, release, times };
  });
  if (!requested.size) return {};
  const games = new Set(tracks.map(({ row }) => row.game_id));
  const tracking = createInterface({
    input: createReadStream(new URL('game_tracking_2023.csv', bowl)),
    crlfDelay: Infinity,
  });
  for await (const line of tracking) {
    if (!games.has(line.slice(0, 10))) continue;
    const [game, play, id, time, x, y] = line.split(',', 6);
    const stamp = Date.parse(`${time.slice(1, -1)}Z`);
    const key = `${game}/${play}/${id}/${stamp}`;
    if (!requested.delete(key)) continue;
    positions.set(key, [Number(x), Number(y)]);
    if (!requested.size) break;
  }
  const round = (value, places = 4) => Number(value.toFixed(places));
  const replays = {};
  const categories = new Set();
  for (const { row, play, release, times } of tracks) {
    const category = `${row.group}/${row.response_state}`;
    if (categories.has(category) || times.some(time => [row.nfl_id, row.target_id].some(id => !positions.has(`${play}/${id}/${time}`)))) continue;
    const target = positions.get(`${play}/${row.target_id}/${times.at(-1)}`);
    const relative = position => ({
      x: round(position[0] - target[0]),
      y: round(position[1] - target[1]),
    });
    const frames = times.map(time => {
      const db = relative(positions.get(`${play}/${row.nfl_id}/${time}`));
      const receiver = relative(positions.get(`${play}/${row.target_id}/${time}`));
      return { t: (time - release) / 1000, db, receiver, gap: round(Math.hypot(db.x, db.y)) };
    });
    if (frames[3].gap !== row.release_gap_yd || frames[8].gap !== row.gap_after_05_yd
        || frames.at(-1).gap !== row.arrival_gap_yd) {
      throw new Error(`Example coordinates disagree with distance export for ${pairKey(row)}`);
    }
    const { game_id, play_id, nfl_id, target_id, display_name, group, response_state, flight_s } = row;
    replays[pairKey(row)] = { game_id, play_id, nfl_id, target_id, display_name, group, response_state, flight_s, frames };
    categories.add(category);
  }
  return replays;
}

if (options['bowl-dir']) {
  const bowl = pathToFileURL(`${resolve(options['bowl-dir'])}${sep}`);
  const [combine, traces, careers] = await Promise.all([
    combineCoverage(bowl, data.players),
    exampleTraces(bowl, data.distance),
    careerOutcomes(bowl, data.distance),
  ]);
  Object.assign(data, combine, { traces, careers });
  console.log(`Linked ${data.combine.dbSkillTracking} of ${data.combine.scoredPlayers} scored players to tracked DB skill drills.`);
  console.log(`Reproduced ${Object.keys(data.traces).length} examples from 10 Hz game tracking.`);
  if (careers) console.log(`Linked ${Object.keys(careers).length} defenders to competition career totals.`);
}

await writeFile(new URL('data.js', app),
  `// Generated by prepare-data.mjs.\nwindow.BOWL_DATA = ${JSON.stringify(data)};\n`);
console.log(`Wrote data.js with ${data.gap.results.length} gap observations, ${data.distance.length} distance pairs and ${data.players.length} Combine-study player summaries.`);
