const MIN_REPS = 5;
const HOLDOUT = 2025;

const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;

function median(values) {
  const ordered = [...values].sort((left, right) => left - right);
  const middle = Math.floor(ordered.length / 2);
  return ordered.length % 2 ? ordered[middle] : mean(ordered.slice(middle - 1, middle + 1));
}

function peakSpeed(attempt) {
  const points = [...attempt].sort((left, right) => left.time - right.time);
  let peak = null;
  let contiguous = [];
  for (let index = 1; index < points.length; index++) {
    const previous = points[index - 1];
    const current = points[index];
    const step = Math.hypot(current.x - previous.x, current.y - previous.y);
    if (current.time - previous.time !== 100 || step > 1.5) {
      contiguous = [];
      continue;
    }
    contiguous.push(step);
    if (contiguous.length === 3) {
      peak = Math.max(peak ?? 0, (contiguous[0] + contiguous[1] + contiguous[2]) / 0.3);
      contiguous.shift();
    }
  }
  return peak;
}

function fitByRole(training, addSensor) {
  // Center within each position to fit a separate CB/Safety intercept in OLS.
  const averages = new Map(['CB', 'Safety'].map(role => {
    const rows = training.filter(row => row.role === role);
    return [role, {
      outcome: mean(rows.map(row => row.outcome)),
      split: mean(rows.map(row => row.split)),
      speed: mean(rows.map(row => row.speed)),
    }];
  }));
  const centered = training.map(row => {
    const average = averages.get(row.role);
    return { outcome: row.outcome - average.outcome, split: row.split - average.split, speed: row.speed - average.speed };
  });
  const cross = (left, right) => centered.reduce((sum, row) => sum + row[left] * row[right], 0);
  const splitVariance = cross('split', 'split');
  if (splitVariance <= 1e-12) return null;
  const splitOutcome = cross('split', 'outcome');
  let splitCoefficient = splitOutcome / splitVariance;
  let speedCoefficient = 0;
  if (addSensor) {
    const speedVariance = cross('speed', 'speed');
    const splitSpeed = cross('split', 'speed');
    const speedOutcome = cross('speed', 'outcome');
    const determinant = splitVariance * speedVariance - splitSpeed ** 2;
    if (determinant <= 1e-12) return null;
    splitCoefficient = (speedVariance * splitOutcome - splitSpeed * speedOutcome) / determinant;
    speedCoefficient = (splitVariance * speedOutcome - splitSpeed * splitOutcome) / determinant;
  }
  return row => {
    const average = averages.get(row.role);
    return average.outcome + (row.split - average.split) * splitCoefficient + (row.speed - average.speed) * speedCoefficient;
  };
}

function bootstrapInterval(differences) {
  const draws = [];
  let seed = 2027;
  const n = differences.length;
  for (let draw = 0; draw < 4000; draw++) {
    let total = 0;
    for (let index = 0; index < n; index++) {
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
      total += differences[Math.floor((seed / 2 ** 32) * n)];
    }
    draws.push(total / n);
  }
  draws.sort((left, right) => left - right);
  return [draws[100], draws[3899]];
}

export function buildCombineStudy(players, officialSplits, attempts) {
  const eligible = players.filter(player => player.reps >= MIN_REPS);
  const complete = [];
  for (const player of eligible) {
    const key = `${player.season}/${player.nfl_id}`;
    const split = officialSplits.get(key);
    if (!Number.isFinite(split)) continue;
    const speeds = [...(attempts.get(key)?.values() ?? [])].map(peakSpeed).filter(Number.isFinite);
    if (!speeds.length) continue;
    complete.push({
      season: player.season,
      role: player.group,
      outcome: player.median_read_close_05_yd,
      split,
      speed: median(speeds),
    });
  }
  const training = complete.filter(row => row.season < HOLDOUT);
  const holdout = complete.filter(row => row.season === HOLDOUT);
  const metadata = {
    minimumReps: MIN_REPS,
    trainingSeasons: [2023, 2024],
    holdoutSeason: HOLDOUT,
    trainingEligible: eligible.filter(row => row.season < HOLDOUT).length,
    holdoutEligible: eligible.filter(row => row.season === HOLDOUT).length,
    trainingN: training.length,
    holdoutN: holdout.length,
  };
  if (training.length < 10 || holdout.length < 8
      || ['CB', 'Safety'].some(role => training.filter(row => row.role === role).length < 2)) {
    return { ...metadata, status: 'insufficient complete cases' };
  }

  const outcomeMean = mean(training.map(row => row.outcome));
  const errors = predict => holdout.map(row => Math.abs(row.outcome - predict(row)));
  const baseline = fitByRole(training, false);
  const sensor = fitByRole(training, true);
  if (!baseline || !sensor) return { ...metadata, status: 'model could not be estimated' };
  const baselineErrors = errors(baseline);
  const sensorErrors = errors(sensor);
  const differences = sensorErrors.map((error, index) => error - baselineErrors[index]);
  return {
    ...metadata,
    status: 'scored',
    trainingMeanYards: outcomeMean,
    meanOnlyMaeYards: mean(errors(() => outcomeMean)),
    baselineMaeYards: mean(baselineErrors),
    sensorMaeYards: mean(sensorErrors),
    deltaMaeYards: mean(differences),
    deltaBootstrap95Yards: bootstrapInterval(differences),
  };
}
