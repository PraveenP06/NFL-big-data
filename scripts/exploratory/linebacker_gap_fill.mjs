import { createReadStream, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { parseArgs } from 'node:util';

const HZ = 10;
const MAX_FRAMES = 40;
const GAP_MARGIN = 0.30;
const DEFENDER_DEPTH = [-0.5, 1.5];
const DEAD_BALL = new Set(['tackle', 'out_of_bounds', 'touchdown', 'qb_slide', 'fumble']);
const LINEBACKER = new Set(['LB', 'ILB', 'MLB', 'OLB']);
const GAPS = [
  ['L-B', 0, 1], ['L-A', 1, 2], ['R-A', 2, 3], ['R-B', 3, 4],
];

async function* csv(path) {
  let fields;
  const lines = createInterface({ input: createReadStream(path), crlfDelay: Infinity });
  for await (const line of lines) {
    if (!line.length) continue;
    const values = [...(`,${line}`).matchAll(/,(?:"((?:[^"]|"")*)"|([^,"]*))/g)]
      .map(([, quoted, bare]) => quoted?.replaceAll('""', '"') ?? bare);
    if (!fields) {
      fields = values;
      continue;
    }
    if (fields.length !== values.length) throw new Error(`Invalid CSV row in ${path}`);
    yield Object.fromEntries(fields.map((field, index) => [field, values[index]]));
  }
}

function gapWindow(left, right) {
  if (!left || !right) return { reason: 'tracking missing' };
  if (Math.max(Math.abs(left.depth), Math.abs(right.depth)) > 2.5) {
    return { reason: 'reference blocker left the line' };
  }
  const low = left.side + GAP_MARGIN;
  const high = right.side - GAP_MARGIN;
  return low < high ? { bounds: [low, high] } : { reason: 'lane closed' };
}

function insideFit(liner, gap) {
  return liner && gap && liner.side >= gap[0] && liner.side <= gap[1]
    && liner.depth >= DEFENDER_DEPTH[0] && liner.depth <= DEFENDER_DEPTH[1];
}

function measureRace(samples, handoff) {
  // Crossing the snap line sets the deadline whatever lane the back takes.
  // A back who is stopped short supplies no crossing deadline.
  let deadline = null;
  for (let frame = handoff; frame < samples.length; frame++) {
    const runner = samples[frame].rb;
    if (!runner) return { status: 'runner tracking missing' };
    if (runner.depth >= 0) {
      deadline = frame;
      break;
    }
  }
  if (deadline === null) return { status: 'runner did not cross by cutoff' };

  const { lb, bounds, reason } = samples[deadline];
  if (!lb || !bounds) {
    return { deadline, status: lb ? reason : 'linebacker tracking missing' };
  }

  let fitStart = deadline;
  while (fitStart > 0 && insideFit(samples[fitStart - 1].lb, samples[fitStart - 1].bounds)) {
    fitStart--;
  }
  if (insideFit(lb, bounds) && fitStart < deadline) {
    const lead = deadline - fitStart;
    return { deadline, fitStart, lead, status: 'fit at runner arrival', score: 1 + lead / deadline };
  }

  const lateralMiss = lb.side - Math.max(bounds[0], Math.min(lb.side, bounds[1]));
  const depthMiss = lb.depth - Math.max(DEFENDER_DEPTH[0], Math.min(lb.depth, DEFENDER_DEPTH[1]));
  const distance = Math.hypot(lateralMiss, depthMiss);
  const hadFit = samples.slice(1, deadline).some((sample, i) =>
    insideFit(sample.lb, sample.bounds) && insideFit(samples[i].lb, samples[i].bounds));
  return {
    deadline, score: 0, distance, lateralMiss, depthMiss,
    status: distance === 0 ? 'entry not yet sustained'
      : hadFit ? 'entered and left before runner arrival'
      : lateralMiss && depthMiss ? 'outside gap and off depth'
      : lateralMiss ? 'outside fit lane'
      : lb.depth > DEFENDER_DEPTH[1] ? 'short of fit depth' : 'past fit depth',
  };
}

function findRunner(offenders, description) {
  return offenders.find(player => {
    const [first, ...rest] = player.name.split(' ');
    const last = rest.join(' ').replace(/ (Jr\.|Sr\.|II|III|IV)$/, '');
    return (player.position === 'RB' || player.position === 'FB' || player.position === 'WR')
      && description.includes(`${first[0]}.${last} `);
  });
}

function scorePlay(play, frames, players, labels, home, away) {
  const offense = { [home]: 'home', [away]: 'away' }[play.possessionTeam];
  const ordered = [...frames.values()].sort((a, b) => a.number - b.number);
  const snaps = ordered.filter(frame => frame.events.has('ball_snap'));
  if (snaps.length !== 1 || !offense) return [];
  const snap = snaps[0];
  const ball = snap.entities.get('football');
  if (!ball) return [];
  const offenders = [...snap.entities.values()].filter(player => player.team === offense);
  const center = offenders.find(player => player.position === 'C');
  const quarterback = offenders.find(player => player.position === 'QB');
  if (!center || !quarterback) return [];
  const direction = Math.sign(center.x - quarterback.x);
  if (!direction || Math.abs(center.x - ball.x) > 1.5) return [];
  const normalize = p => p && ({
    side: -direction * (p.y - center.y), depth: direction * (p.x - ball.x),
  });
  const blockers = offenders.filter(p => ['T', 'G', 'C'].includes(p.position))
    .sort((a, b) => normalize(a).side - normalize(b).side);
  if (blockers.map(p => p.position).join('') !== 'TGCGT') return [];
  const runner = findRunner(offenders, play.playDescription);
  if (!runner) return [];
  const afterSnap = ordered.filter(f => f.number >= snap.number);
  const handoff = afterSnap.find(frame => frame.events.has('handoff'));
  if (!handoff) return [];
  const end = afterSnap.find(frame => [...frame.events].some(event => DEAD_BALL.has(event)));
  const cutoff = Math.min(snap.number + MAX_FRAMES, end?.number ?? Infinity);
  if (handoff.number > cutoff) return [];
  const window = afterSnap.filter(frame => frame.number <= cutoff);
  if (window.length !== cutoff - snap.number + 1
      || window.some((frame, i) => frame.number !== snap.number + i)) return [];

  const results = [];
  const playKey = `${play.gameId}/${play.playId}`;
  for (const player of snap.entities.values()) {
    if (player.team === offense || !LINEBACKER.has(player.position)) continue;
    const alignment = normalize(player);
    const charted = labels?.get(`${playKey}/${player.id}`);
    if (labels && !charted) continue;
    const assigned = charted?.gap;
    if (!labels && (alignment.depth < 2 || alignment.depth > 7)) continue;
    const candidates = GAPS.map(([name, left, right]) => {
      const { bounds } = gapWindow(normalize(blockers[left]), normalize(blockers[right]));
      return { name, left, right, bounds };
    }).filter(gap => gap.bounds);
    const gap = assigned
      ? candidates.find(item => item.name === assigned)
      : candidates.sort((a, b) =>
        Math.abs((a.bounds[0] + a.bounds[1]) / 2 - alignment.side)
        - Math.abs((b.bounds[0] + b.bounds[1]) / 2 - alignment.side))[0];
    if (!gap || (!assigned && (alignment.side < normalize(blockers[0]).side
      || alignment.side > normalize(blockers[4]).side))) continue;
    let arrival = null;
    let stop = null;
    let previousInside = false;
    let stopReason = null;
    const samples = [];
    for (const frame of window) {
      const lb = normalize(frame.entities.get(player.id));
      const rb = normalize(frame.entities.get(runner.id));
      const line = blockers.map(blocker => normalize(frame.entities.get(blocker.id)));
      const { bounds, reason } = gapWindow(line[gap.left], line[gap.right]);
      const elapsed = frame.number - snap.number;
      if (!stopReason && !arrival) {
        if (!lb || !bounds) {
          stopReason = lb ? reason : 'tracking missing';
          stop = elapsed;
        } else {
          const inside = insideFit(lb, bounds);
          if (inside && previousInside) arrival = { frame: elapsed - 1, confirmed: elapsed };
          previousInside = inside;
        }
      }
      samples.push({ lb, rb, line, bounds, reason });
    }
    const status = arrival ? 'arrived' : (stopReason ?? 'no arrival by cutoff');
    results.push({
      game: play.gameId, play: play.playId, offense: play.possessionTeam, down: Number(play.down),
      toGo: Number(play.yardsToGo), gain: Number(play.PlayResult), yards: play.yardlineNumber,
      side: play.yardlineSide, linebacker: player.name, nflId: player.id, runner: runner.name,
      gap: gap.name, assignment: assigned ? 'charted' : 'alignment proxy', status,
      arrival: arrival?.frame ?? null, confirmed: arrival?.confirmed ?? null,
      cutoff: cutoff - snap.number, stop, handoff: handoff.number - snap.number, samples,
      race: measureRace(samples, handoff.number - snap.number),
      rushingLane: / (left|right) end /.test(play.playDescription) ? 'end' : 'middle/guard/tackle',
      runConcept: charted?.runConcept ?? null,
    });
  }
  return results;
}

async function main() {
  const { positionals: [folder, output], values } = parseArgs({
    allowPositionals: true,
    options: {
      chart: { type: 'string' },
      game: { type: 'string', default: '2017090700' },
      home: { type: 'string', default: 'NE' },
      away: { type: 'string', default: 'KC' },
    },
  });
  if (!folder || !output) {
    throw new Error('Usage: node linebacker_gap_fill.mjs DATA_DIR OUTPUT.json [--chart FILE.csv]');
  }
  let labels;
  if (values.chart) {
    labels = new Map();
    for await (const row of csv(values.chart)) {
      const key = `${row.gameId}/${row.playId}/${row.nflId}`;
      if (!/^\d+\/\d+\/\d+$/.test(key) || labels.has(key)
          || !GAPS.some(([name]) => name === row.gap)) {
        throw new Error(`Invalid or duplicate assignment: ${key} (${row.gap})`);
      }
      labels.set(key, { gap: row.gap, runConcept: row.runConcept?.trim() || null });
    }
  }

  const players = new Map();
  for await (const p of csv(join(folder, 'players.csv'))) players.set(p.nflId, p.PositionAbbr);
  const plays = new Map();
  for await (const p of csv(join(folder, 'plays.csv'))) {
    if (p.gameId === values.game && p.PassResult === 'NA' && p.isSTPlay === 'FALSE'
        && p.isPenalty === 'FALSE' && / (up the middle|left (guard|tackle|end)|right (guard|tackle|end)) /.test(p.playDescription)
        && !/Direct snap|reverse|FUMBLES/i.test(p.playDescription)) {
      plays.set(p.playId, { play: p, frames: new Map() });
    }
  }
  for await (const p of csv(join(folder, `tracking_gameId_${values.game}.csv`))) {
    const target = plays.get(p.playId);
    if (p.gameId !== values.game || !target) continue;
    const number = Number(p['frame.id']);
    if (!target.frames.has(number)) {
      target.frames.set(number, { number, events: new Set(), entities: new Map() });
    }
    const frame = target.frames.get(number);
    if (p.event !== 'NA') frame.events.add(p.event);
    const id = p.team === 'ball' ? 'football' : p.nflId;
    if (!p.x || !p.y || !Number.isFinite(Number(p.x)) || !Number.isFinite(Number(p.y))) continue;
    frame.entities.set(id, {
      id, position: players.get(id), name: p.displayName, team: p.team, x: +p.x, y: +p.y,
    });
  }
  const results = [...plays.values()].flatMap(({ play, frames }) =>
    scorePlay(play, frames, players, labels, values.home, values.away));
  const counts = {};
  const raceCounts = {};
  for (const result of results) {
    counts[result.status] = (counts[result.status] ?? 0) + 1;
    const status = result.race.status;
    raceCounts[status] = (raceCounts[status] ?? 0) + 1;
  }
  const scoredPlays = new Set(results.map(result => result.play)).size;
  writeFileSync(output, JSON.stringify({
    hz: HZ, fitDepth: DEFENDER_DEPTH, maxFrames: MAX_FRAMES,
    candidates: plays.size, scoredPlays, counts, raceCounts, results,
  }));
  console.log(JSON.stringify({ candidates: plays.size, scoredPlays, counts, raceCounts }));
}

await main();
