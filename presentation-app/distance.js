(() => {
  const fmt = new Intl.NumberFormat('en-US');
  const count = number => fmt.format(number);
  const valid = Number.isFinite;
  const yards = (number, digits = 2) => valid(number) ? `${number.toFixed(digits)} yd` : '—';
  const seconds = number => valid(number) ? `${number.toFixed(1)} s` : '—';
  const percent = (part, whole = 1) => valid(part) && whole ? `${count(Math.round(100 * part / whole))}%` : '—';
  const snapPercent = rate => valid(rate) ? `${(100 * rate).toFixed(1)}%` : '—';
  const median = values => {
    const sorted = values.filter(valid).sort((a, b) => a - b);
    const mid = Math.floor(sorted.length / 2);
    return sorted.length ? (sorted[mid] + sorted[Math.floor((sorted.length - 1) / 2)]) / 2 : null;
  };
  const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
  const escape = value => String(value).replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[char]);
  const key = row => `${row.game_id}/${row.play_id}/${row.nfl_id}`;
  const teamCoverage = { MAN_COVERAGE: 'Man', ZONE_COVERAGE: 'Zone' };
  const assignments = { Man: '#68edba', Zone: '#f7bd68', Other: '#a7c6fe' };
  const assignmentGroup = ({ coverage_assignment_at_snap: assignment }) => {
    if (assignment === 'MAN') return 'Man';
    if (/^(DEEP_|QUARTERS_|CURL_FLAT_|FLAT_|HOOK_CURL_|HOLE$|PREVENT$)/.test(assignment)) return 'Zone';
    return 'Other';
  };
  const roles = { CB: '#68edba', Safety: '#f7bd68' };
  const roleNames = { CB: 'Cornerbacks', Safety: 'Safeties' };
  const closeRadius = 2;
  const alreadyClose = row => row.status === 'already within 2 yd at release';
  const traveledOn = row => row.travel_05_yd;
  const travelRatio = row => row.travel_05_ratio;
  const fractionClosed = (needed, end) => Math.max(0, 1 - Math.max(0, end - closeRadius) / needed);
  const travelScore = row => alreadyClose(row) ? 'Already within 2 yd' : percent(travelRatio(row));
  const passOutcomes = { catch: 'Catch', touchdown: 'Touchdown catch', incomplete: 'Incomplete pass', interception: 'Interception' };
  const defaultOutcomes = { C: 'catch', I: 'incomplete' };
  const passOutcomeLabel = row => passOutcomes[row.pass_outcome || defaultOutcomes[row.pass_result]] || 'Result unavailable';
  const responseLabels = {
    'post-release close': 'New close after release',
    'already closing': 'Already closing at release',
    'no sustained close': 'No sustained close',
    'already within 2 yd at release': 'Already within 2 yd at release',
  };
  const filters = [
    ['Season', 'season', [['', 'All seasons'], ['2023', '2023'], ['2024', '2024'], ['2025', '2025']]],
    ['Position', 'group', [['', 'All positions'], ['CB', 'Cornerbacks'], ['Safety', 'Safeties']]],
    ['Defender assignment', 'assignment', [['', 'All assignments'], ['Man', 'Man'], ['Zone', 'Zone'], ['Other', 'Other / unknown']]],
    ['Team call', 'team_coverage_man_zone', [['', 'All calls'], ...Object.entries(teamCoverage)]],
    ['Pass result', 'pass_result', [['', 'All results'], ['C', 'Complete'], ['I', 'Incomplete']]]
  ];
  const filterMarkup = ([label, id, values]) => `<label>${label}<select data-filter="${id}">${values.map(([value, name]) => `<option value="${value}">${name}</option>`).join('')}</select></label>`;

  const header = (title, description) => `<div class="panel-heading"><div><h2>${title}</h2><p>${description}</p></div></div>`;
  const card = (label, value, detail, accent = false) => `<article class="kpi${accent ? ' kpi-accent' : ''}"><span>${label}</span><strong>${value}</strong><span>${detail}</span></article>`;
  const legend = entries => `<div class="chart-legend">${entries.map(([label, color]) => `<span><i aria-hidden="true" style="--dot:${color}"></i>${label}</span>`).join('')}</div>`;
  const sortableHeading = (id, label, selected, descending) => `<th scope="col"${id === selected ? ` aria-sort="${descending ? 'descending' : 'ascending'}"` : ''}><button type="button" data-sort="${id}">${label}${id === selected ? (descending ? ' ↓' : ' ↑') : ''}</button></th>`;

  function compareRows(a, b, sort, descending) {
    const left = a[sort], right = b[sort];
    if ((left == null) !== (right == null)) return left == null ? 1 : -1;
    const order = typeof left === 'string' ? left.localeCompare(right) : left - right;
    return order * (descending ? -1 : 1) || a.name.localeCompare(b.name);
  }
  const options = {
    'gap_before_10_yd': -1, 'gap_before_05_yd': -.5, 'gap_release_yd': 0,
    'gap_after_05_yd': .5, 'gap_after_10_yd': 1, 'gap_after_15_yd': 1.5, 'gap_after_20_yd': 2
  };
  const axes = (width, height, config) => {
    const { minX, maxX, minY, maxY, xTicks, yTicks, xLabel, yLabel } = config;
    const l = 53, r = width - 20, t = 27, b = height - 47;
    const x = value => l + (r - l) * ((value - minX) / (maxX - minX));
    const y = value => b - (b - t) * ((value - minY) / (maxY - minY));
    const horizontal = yTicks.map(value => `<path d="M${l} ${y(value)}H${r}" stroke="${value === 0 ? '#648980' : '#324e45'}"${value === 0 ? ' stroke-dasharray="4 4"' : ''}/><text x="${l - 10}" y="${y(value) + 4}" text-anchor="end">${value}</text>`).join('');
    const vertical = xTicks.map(value => `<path d="M${x(value)} ${t}V${b}" stroke="${value === 0 ? '#648980' : '#324e45'}"${value === 0 ? ' stroke-dasharray="4 4"' : ''}/><text x="${x(value)}" y="${b + 17}" text-anchor="middle">${value}</text>`).join('');
    const labels = `<text x="${l}" y="15" font-weight="700">${yLabel}</text><text x="${(l + r) / 2}" y="${height - 10}" text-anchor="middle" font-weight="700">${xLabel}</text>`;
    return { x, y, markup: `<g fill="#c4d9ce" font-size="11.5">${horizontal}${vertical}${labels}</g>` };
  };
  const svg = (width, height, label, markup) => `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${escape(label)}" xmlns="http://www.w3.org/2000/svg">${markup}</svg>`;

  function scatter(rows, chosen) {
    const points = rows.map((row, index) => ({ row, index }))
      .filter(({ row }) => valid(row.travel_needed_yd) && valid(traveledOn(row)));
    if (!points.length) return '<p class="empty">No reps have both tracked travel and a destination for these filters.</p>';
    const width = 760, height = 300;
    const ticks = field => {
      const max = Math.max(...points.map(({ row }) => field(row)));
      const step = Math.max(2, Math.ceil(max / 10) * 2);
      return Array.from({ length: 6 }, (_, index) => step * index);
    };
    const xTicks = ticks(row => row.travel_needed_yd), yTicks = ticks(traveledOn);
    const maxX = xTicks.at(-1), maxY = yTicks.at(-1);
    const axis = axes(width, height, { minX: 0, maxX, minY: 0, maxY, xTicks, yTicks, xLabel: 'Distance needed at release (yd)', yLabel: 'Distance traveled in first 0.5 s (yd)' });
    const position = row => `cx="${axis.x(row.travel_needed_yd).toFixed(2)}" cy="${axis.y(traveledOn(row)).toFixed(2)}"`;
    const dots = points.map(({ row, index }) => {
      const assignment = assignmentGroup(row);
      return `<circle data-point="${index}" ${position(row)} r="3.5" fill="${assignments[assignment]}" opacity=".68"><title>${escape(row.display_name)} · ${assignment} · ${passOutcomeLabel(row)} · ${travelScore(row)} · ${yards(traveledOn(row))} traveled / ${yards(row.travel_needed_yd)} needed</title></circle>`;
    }).join('');
    const selected = chosen && points.some(({ row }) => row === chosen) ? `<circle ${position(chosen)} r="7" fill="none" stroke="white" stroke-width="1.7" pointer-events="none"/>` : '';
    const end = Math.min(maxX, maxY);
    const guide = `<path d="M${axis.x(0)} ${axis.y(0)}L${axis.x(end)} ${axis.y(end)}" stroke="#edf8f3" stroke-dasharray="3 5" opacity=".8"/>`;
    return svg(width, height, 'Scatterplot of distance needed and distance traveled. The dashed line marks equal distances. Use the rep picker for keyboard selection.', axis.markup + guide + dots + selected);
  }

  function summarize(reps) {
    const near = reps.filter(alreadyClose).length;
    const percentages = reps.map(travelRatio).filter(valid);
    return {
      reps: reps.length,
      ratio: median(percentages),
      ratioReps: percentages.length,
      traveled: median(reps.map(traveledOn)),
      needed: median(reps.map(row => row.travel_needed_yd)),
      target: median(reps.map(row => row.target_gap_at_release_yd)),
      near,
      nearRate: reps.length ? near / reps.length : null,
      arrival: reps.length ? reps.filter(row => row.within_2yd_at_arrival).length / reps.length : null,
    };
  }

  const metrics = [
    ['ratio', 'Median traveled % (reps)', (value, row) => percentWithReps(value, row.ratioReps)],
    ['needed', 'Median needed', yards],
    ['traveled', 'Median traveled', yards],
    ['target', 'Median gap to receiver at release', yards],
    ['arrival', 'Within 2 yd at arrival', percent],
  ];
  const honorsFields = [
    ['ap_all_pro_1st_team', 'AP first-team All-Pro'],
    ['ap_all_pro_2nd_team', 'AP second-team All-Pro'],
    ['pro_bowl_original_ballot', 'Original-ballot Pro Bowl'],
  ];
  const careerStatuses = {
    honors: 'NFL honors',
    starter: 'Starter benchmark met',
    below: 'Below starter benchmark',
    unknown: 'Data unavailable',
  };
  const formatCount = value => valid(value) ? count(value) : '—';
  const percentWithReps = (ratio, reps) => `${percent(ratio)}${reps ? ` <span class="muted">(${count(reps)})</span>` : ''}`;

  function careerSignals(record) {
    const honors = honorsFields.flatMap(([field, label]) => record[field] > 0 ? [`${label} ×${record[field]}`] : []);
    const active = record.career_games_active;
    const starts = record.career_games_started;
    const hasStarts = valid(starts) && valid(active);
    const startRate = hasStarts && active > 0 ? starts / active : null;
    let status = 'unknown';
    if (honors.length) status = 'honors';
    else if (starts >= 8 && startRate >= .5) status = 'starter';
    else if (hasStarts && honorsFields.every(([field]) => valid(record[field]))) status = 'below';
    return { honors, status, startRate };
  }

  function coverageSummary(rows) {
    const groups = Object.keys(roles).flatMap(role => Object.keys(assignments).map(assignment => {
      const reps = rows.filter(row => row.group === role && assignmentGroup(row) === assignment);
      return { role, assignment, ...summarize(reps) };
    })).filter(row => row.reps);
    const body = groups.map(row => `<tr><th scope="row">${row.role === 'CB' ? 'Cornerback' : 'Safety'} · ${row.assignment}</th><td>${count(row.reps)}</td>${metrics.map(([id,, format]) => `<td>${format(row[id], id === 'ratio' ? row : undefined)}</td>`).join('')}<td>${count(row.near)} · ${percent(row.nearRate)}</td></tr>`).join('');
    return `<table><caption class="sr-only">Travel and proximity by position and defender assignment</caption><thead><tr><th scope="col">Position and assignment</th><th scope="col">Reps</th>${metrics.map(([, label]) => `<th scope="col">${label}</th>`).join('')}<th scope="col">Within 2 yd at release</th></tr></thead><tbody>${body || `<tr><td colspan="${3 + metrics.length}">No observed reps match these filters.</td></tr>`}</tbody></table>`;
  }

  function rookieCoverageScores(distance) {
    const scoresByPlayer = new Map();
    const proximity = gap => Math.max(0, 1 - Math.max(0, gap - 2) / 15);
    for (const row of distance) {
      const assignment = assignmentGroup(row);
      const start = assignment === 'Man' ? row.target_gap_at_release_yd : row.release_gap_yd;
      if (assignment === 'Other' || !valid(start) || !valid(row.arrival_gap_yd)) continue;
      if (!scoresByPlayer.has(row.nfl_id)) {
        scoresByPlayer.set(row.nfl_id, { season: row.season, role: row.group, perRep: [], safetyReps: [], games: new Map() });
      }
      const player = scoresByPlayer.get(row.nfl_id);
      const release = proximity(start);
      const arrival = proximity(row.arrival_gap_yd);
      player.perRep.push(100 * (release + 2 * arrival) / 3);
      if (row.group === 'Safety' && valid(row.release_gap_yd)) {
        const needed = Math.max(0, row.release_gap_yd - closeRadius);
        const closed = needed > 0 ? fractionClosed(needed, row.arrival_gap_yd) : Number(row.arrival_gap_yd <= closeRadius);
        player.safetyReps.push(100 * (arrival + closed) / 2);
      }
      if (!player.games.has(row.game_id)) player.games.set(row.game_id, []);
      player.games.get(row.game_id).push((release + arrival) / 2);
    }
    const scores = new Map([...scoresByPlayer].map(([id, player]) => {
      const scoreInputs = player.role === 'Safety' ? player.safetyReps : player.perRep;
      const credit = [...player.games.values()].reduce((sum, reps) => sum + mean(reps), 0);
      const rookieScore = mean(player.perRep);
      return [id, {
        season: player.season, role: player.role, rookieScore,
        productionScore: Math.min(100, 100 * Math.log1p(credit) / Math.log1p(17)),
        positionScore: mean(scoreInputs),
      }];
    }));
    for (const role of Object.keys(roles)) {
      const peers = [...scores.values()].filter(score => score.role === role && valid(score.positionScore));
      if (peers.length < 2) continue;
      for (const score of peers) {
        let rank = 0;
        for (const peer of peers) {
          if (peer.positionScore < score.positionScore) rank += 1;
          else if (peer !== score && peer.positionScore === score.positionScore) rank += .5;
        }
        score.positionRank = 100 * rank / (peers.length - 1);
      }
    }
    return scores;
  }

  const scoreLabels = { positionRank: 'Position coverage grade', productionScore: 'Coverage production score', rookieScore: 'Per-rep proximity score' };
  const displayScore = value => valid(value) ? value.toFixed(1) : '—';

  function correlation(points, xKey, yKey) {
    if (points.length < 3) return null;
    const avgX = mean(points.map(row => row[xKey]));
    const avgY = mean(points.map(row => row[yKey]));
    let covariance = 0, xSpread = 0, ySpread = 0;
    for (const row of points) {
      const x = row[xKey] - avgX;
      const y = row[yKey] - avgY;
      covariance += x * y;
      xSpread += x ** 2;
      ySpread += y ** 2;
    }
    return xSpread && ySpread ? covariance / Math.sqrt(xSpread * ySpread) : null;
  }

  function yearTwoSummary(scores, snaps) {
    const players = [];
    for (const [id, score] of scores) {
      const row = snaps?.[id];
      if (!valid(score.rookieScore) || !row?.available || !valid(row.yearTwoDefensive)) continue;
      players.push({
        ...score, rookieSnapRate: row.defensive / row.available, yearTwoDefensive: row.yearTwoDefensive,
      });
    }
    const atLeastHalf = players.filter(row => row.rookieSnapRate >= .5);
    const belowHalf = players.filter(row => row.rookieSnapRate < .5);
    const comparisons = [
      ['Rookie defensive snap share', 'rookieSnapRate'],
      [scoreLabels.productionScore, 'productionScore'],
      [scoreLabels.rookieScore, 'rookieScore'],
    ].map(([label, key]) => [label, correlation(players, key, 'yearTwoDefensive')]);
    if (!atLeastHalf.length || !belowHalf.length || comparisons.some(([, r]) => !valid(r))) return '';
    const medianSnaps = rows => count(Math.round(median(rows.map(row => row.yearTwoDefensive))));
    const years = [...new Set(players.map(row => row.season))].sort().join(' and ');
    return `<div class="details-copy career-note year-two-summary">
      <h3>Year-two playing time</h3>
      <p>In the full sample of ${count(players.length)} rookies from ${years} with a completed second season in the data, players who took at least half their team’s defensive snaps as rookies played a median of <strong>${medianSnaps(atLeastHalf)} snaps</strong> in year two (${count(atLeastHalf.length)} players). Those below half played a median of <strong>${medianSnaps(belowHalf)} snaps</strong> (${count(belowHalf.length)} players).</p>
      <p>Correlation with year-two snaps (Pearson r) · ${comparisons.map(([label, r]) => `${label} ${r.toFixed(2)}`).join(' · ')}. This measures playing time in this sample.</p>
      <p>Year-two defensive snaps count the player’s regular-season defensive snaps across all teams. A dash means the loaded data ends before that player’s second season.</p>
    </div>`;
  }

  function bars(items, denominator, colors = []) {
    return items.map(([label, n], index) => `<div class="metric-bar"><span>${escape(label)}</span><strong>${count(n)} · ${percent(n, denominator)}</strong><div class="bar-track" aria-hidden="true"><div class="bar-fill" style="width:${denominator ? n / denominator * 100 : 0}%;--bar:${colors[index] || '#659586'}"></div></div></div>`).join('');
  }

  function seriesChart(points, flight, cursor) {
    const width = 690, height = 245;
    const lowerX = points.some(point => point.t < 0) ? -.3 : 0;
    const top = Math.max(4, Math.ceil(Math.max(...points.map(point => point.gap)) / 4) * 4);
    const xTicks = [-.3, 0, .5, 1, 1.5, 2, 2.5, 3].filter(value => value >= lowerX && (value <= 0 || value < flight - .1));
    xTicks.push(flight);
    const yTicks = Array.from({ length: top / 4 + 1 }, (_, index) => index * 4);
    const a = axes(width, height, { minX: lowerX, maxX: flight, minY: 0, maxY: top, xTicks, yTicks, xLabel: 'Seconds from pass release', yLabel: 'Distance to destination (yd)' });
    const line = points.map(point => `${a.x(point.t)},${a.y(point.gap)}`).join(' ');
    const dots = points.filter(point => point.t === 0 || point.t === .5 || point.t === flight).map(point => `<circle cx="${a.x(point.t)}" cy="${a.y(point.gap)}" r="4" fill="#7df4bc"><title>${point.t.toFixed(1)} s · ${yards(point.gap)}</title></circle>`).join('');
    const mark = cursor ? `<path d="M${a.x(cursor.t)} 27V${height - 47}" stroke="#fff" stroke-width="1.3" opacity=".75"/><circle cx="${a.x(cursor.t)}" cy="${a.y(cursor.gap)}" r="5.5" fill="#fff"/>` : '';
    const distanceGuide = `<path d="M53 ${a.y(2)}H670" stroke="#f9c36c" stroke-dasharray="5 5" opacity=".8"/><text x="663" y="${a.y(2) - 5}" text-anchor="end" fill="#ffd48b" font-size="11">2 yd radius</text>`;
    return svg(width, height, 'Selected coverage rep distance to the fixed destination. Markers show release, pass end, and the half-second checkpoint when available.', a.markup + distanceGuide + `<polyline points="${line}" stroke="#69eeb4" stroke-width="2.5" stroke-linejoin="round" fill="none"/>` + dots + mark);
  }

  function traceField(trace, frameIndex) {
    const width = 286, height = 245;
    const all = trace.frames;
    const frame = all[frameIndex];
    const extent = Math.max(...all.flatMap(({ db, receiver }) => [Math.abs(db.x), Math.abs(db.y), Math.abs(receiver.x), Math.abs(receiver.y)]), 8) + 1;
    const unit = 99 / extent;
    const x = number => width / 2 + number * unit;
    const y = number => 121 - number * unit;
    const grid = [-15, -10, -5, 0, 5, 10, 15].filter(i => Math.abs(i) <= extent).map(i => `<path d="M${x(i)} 23V220 M43 ${y(i)}H243" stroke="#355047" stroke-dasharray="3 4"/>`).join('');
    const path = player => all.slice(0, frameIndex + 1).map(point => `${x(point[player].x)},${y(point[player].y)}`).join(' ');
    const mark = (point, fill, label) => `<circle cx="${x(point.x)}" cy="${y(point.y)}" r="5.5" fill="${fill}"/><text x="${x(point.x) + 8}" y="${y(point.y) - 5}" fill="${fill}" font-size="10" font-weight="700">${label}</text>`;
    return svg(width, height, 'Tracked defender and targeted receiver relative to the target’s position at pass end. Dashed ring is the two-yard radius.', `<text x="12" y="15" fill="#c4d9ce" font-size="11.5" font-weight="700">10 Hz position replay</text>${grid}<circle cx="${x(0)}" cy="${y(0)}" r="${2 * unit}" fill="none" stroke="#f7bd68" stroke-dasharray="3 3"/><path d="M${x(0) - 4} ${y(0)}h8m-4 -4v8" stroke="#f7bd68" stroke-width="1.5"/><path d="M${x(frame.db.x)} ${y(frame.db.y)}L${x(0)} ${y(0)}" stroke="#c6e6d9" stroke-dasharray="4 4"/><polyline points="${path('db')}" fill="none" stroke="#6fefb8" stroke-width="2"/><polyline points="${path('receiver')}" fill="none" stroke="#a7c6fe" stroke-width="2"/>${mark(frame.db, '#6fefb8', 'DB')}${mark(frame.receiver, '#a7c6fe', 'Target')}<text x="12" y="233" fill="#c4d9ce" font-size="10">Target’s pass-end spot at center · ${yards(frame.gap)} away</text>`);
  }

  function cohortChart(rows) {
    const width = 760, height = 255;
    const groups = Object.keys(roles).map(group => {
      const sample = rows.filter(row => row.group === group);
      return [group, Object.entries(options).map(([column, t]) => {
        const values = sample.map(row => row[column]).filter(valid);
        return { t, n: values.length, gap: median(values) };
      })];
    });
    const ys = groups.flatMap(([, series]) => series.map(point => point.gap)).filter(valid);
    if (!ys.length) return '<p class="empty">No observed timeline checkpoints for these filters.</p>';
    const top = Math.max(4, Math.ceil(Math.max(...ys) / 4) * 4);
    const a = axes(width, height, { minX: -1, maxX: 2, minY: 0, maxY: top, xTicks: [-1, -.5, 0, .5, 1, 1.5, 2], yTicks: Array.from({ length: top / 4 + 1 }, (_, i) => i * 4), xLabel: 'Seconds from pass release', yLabel: 'Median distance to destination (yd)' });
    let content = a.markup;
    for (const [group, points] of groups) {
      const color = roles[group];
      const path = points.map((point, i) => point.n ? `${i && points[i - 1].n ? 'L' : 'M'}${a.x(point.t)} ${a.y(point.gap)}` : '').join(' ');
      content += `<path d="${path}" stroke="${color}" stroke-width="2" fill="none"/>`;
      content += points.filter(point => point.n).map(point => `<circle cx="${a.x(point.t)}" cy="${a.y(point.gap)}" r="3.5" fill="${color}"><title>${group} · ${point.t} s · ${yards(point.gap)} · ${count(point.n)} reps</title></circle>`).join('');
    }
    const table = `<div class="data-table"><table><caption class="sr-only">Cohort timeline coverage at each checkpoint</caption><thead><tr><th scope="col">Reps by checkpoint</th>${Object.values(options).map(t => `<th scope="col">${t.toFixed(1)} s</th>`).join('')}</tr></thead><tbody>${groups.map(([group, points]) => `<tr><th scope="row">${group}</th>${points.map(point => `<td>${count(point.n)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
    return `<div class="chart-wrap">${svg(width, height, 'Median distance by position at seven pre-release and post-release windows. A table below gives the sample size at each window.', content)}</div>${legend([['Cornerback', roles.CB], ['Safety', roles.Safety]])}${table}`;
  }

  window.initDistance = () => {
    const host = document.querySelector('#distance-content');
    const { distance, profiles, traces = {}, careers } = window.BOWL_DATA;
    const rookieSnaps = window.ROOKIE_SNAPS;
    const hasYearTwo = Object.values(rookieSnaps ?? {}).some(row => valid(row.yearTwoDefensive));
    const rookieScores = rookieCoverageScores(distance);
    const yearTwo = yearTwoSummary(rookieScores, rookieSnaps);
    let observed = [], playerCandidates = [], chosen, cursor = 0, timer;
    const playerSorts = new Map(Object.keys(roleNames).map(role => [role, { key: 'positionRank', descending: true }]));

    host.innerHTML = `
      <div class="panel distance-tools" aria-label="Filter coverage observations">${filters.map(filterMarkup).join('')}<button type="button" class="button" id="distance-reset">Reset</button><a class="button" id="jump-careers" href="#distance-careers">Player & NFL stats ↓</a><span class="distance-caption" id="distance-caption" aria-live="polite"></span></div>
      <div class="kpi-grid distance-kpis" id="distance-kpis"></div>
      <section class="panel distance-comparison" aria-label="Coverage comparison">
        ${header('Man and zone by position', 'Compare defender assignments at the snap. The team call is a separate filter.')}
        <div class="data-table" id="distance-comparison" tabindex="0" role="region" aria-label="Travel and proximity by assignment"></div>
      </section>
      <div class="workbench">
        <section class="panel" aria-label="Distribution of distance traveled and needed">
          ${header('Distance needed vs. distance traveled', 'Each dot has a tracked target position. Select a point to inspect the rep.')}
          <div class="chart-wrap interactive-chart" id="distance-scatter"></div>
          ${legend([['Man', assignments.Man], ['Zone', assignments.Zone], ['Other / unknown', assignments.Other], ['100% guide', '#536561']])}
          <p class="chart-note">Points above the guide traveled farther than the straight-line distance needed. <a href="#distance-example" id="jump-rep">Inspect selected rep ↓</a></p>
        </section>
        <section class="panel" aria-label="Scoring coverage and response">
          ${header('What the sample contains', 'The filters update included reps and exclusions.')}
          <div class="distance-bars" id="distance-bars"></div>
        </section>
      </div>
      <section class="panel distance-demo" id="distance-example" aria-label="Selected coverage rep">
        <div class="panel-heading"><div><h2>Inside a rep</h2><p id="rep-title"></p></div><select id="rep-choice" aria-label="Select coverage rep"></select></div>
        <div class="rep-result" id="rep-result" hidden><span class="status" id="rep-outcome"></span><p id="rep-description"></p></div>
        <dl id="rep-facts" class="rep-facts"></dl>
        <div class="chart-wrap distance-replay" id="rep-chart"></div>
        <div id="rep-controls" class="rep-controls" hidden><button type="button" class="button" id="rep-play">Play</button><button type="button" class="button" id="rep-release">Release</button><button type="button" class="button" id="rep-half">+0.5 s</button><label class="sr-only" for="rep-slider">Tracking frame</label><input id="rep-slider" type="range" min="0" step="1" value="0"><output id="rep-clock" for="rep-slider"></output></div>
        <p class="rep-context" id="rep-note"></p>
      </section>
      <section class="panel detail-section" aria-label="Time-window cohort profile">
        ${header('Distance before and after release', 'A separate timeline uses the receiver at tagged catch when available, or tagged arrival otherwise.')}
        <div id="distance-cohort"></div>
        <p class="details-copy timeline-copy">Each checkpoint uses reps with an observed frame and continuous tracking back to release. Later checkpoints represent fewer, longer plays. Read the sample counts alongside the curve.</p>
      </section>
      <section class="panel detail-section" id="distance-careers" aria-label="Player summaries and NFL career stats">
        ${header('Player summaries and NFL career stats', 'Use the shared filters for both tables. Select a column heading to sort players at that position.')}
        <div class="table-tools"><label>Find a defender<input type="search" id="defender-search" placeholder="Player name"></label><label>Coverage reps<select id="defender-coverage"><option value="">Man and zone</option><option value="Man">Man only</option><option value="Zone">Zone only</option><option value="Other">Other / unknown</option></select></label><label>Minimum observed reps<select id="defender-min"><option value="1">1+</option><option value="5" selected>5+</option><option value="10">10+</option><option value="20">20+</option></select></label>${careers ? `<label>Career outcome<select id="career-status"><option value="">All outcomes</option>${Object.entries(careerStatuses).map(([id, label]) => `<option value="${id}">${label}</option>`).join('')}</select></label>` : ''}<p id="player-count" aria-live="polite"></p></div>
        <div id="player-tables">${Object.entries(roleNames).map(([role, label]) => `<section class="player-position" data-player-role="${role}" id="player-position-${role}">
          <h3 id="player-heading-${role}">${label}</h3>
          <div class="data-table career-table" id="player-table-${role}" tabindex="0" role="region" aria-labelledby="player-heading-${role}"></div>
        </section>`).join('')}</div>
        ${yearTwo}
        <div class="details-copy career-note">
          <p><strong>${scoreLabels.positionRank}</strong> shows the share of graded rookies at the same position a player outranked. Tied peers count for half. Cornerbacks get one-third of their rep credit from proximity at release and two-thirds from proximity at arrival. Safeties get half from proximity at arrival and half from the share of their starting gap to the two-yard radius they closed by arrival. A safety who starts inside the radius earns full closing credit by remaining inside at arrival. Each grade averages eligible reps across the full rookie sample.</p>
          <p><strong>${scoreLabels.productionScore}</strong> measures how close a player was over the games captured in the rookie tracking sample. It weights release and arrival gaps equally. The release gap uses the targeted receiver in man and the pass destination in zone. The score adds per-game averages and maps 17 games of full credit to 100. The <strong>${scoreLabels.rookieScore.toLowerCase()}</strong> averages reps across the season, with twice the weight at arrival. Snap share appears alongside these scores for comparison.</p>
          <p>For example, a defender five yards away at both checkpoints earns 0.8 out of 1 on that rep. Averaging that credit over 10 tracked games produces a score of about 76 out of 100.</p>
        </div>
        ${rookieSnaps ? '<p class="details-copy career-note">Rookie snap share uses the player’s defensive snaps divided by the team’s defensive snaps during their rookie regular-season stint, including games the player missed. <a href="https://nflreadr.nflverse.com/reference/load_snap_counts.html" target="_blank" rel="noopener">Snap data from Pro Football Reference via nflverse</a>.</p>' : ''}
        ${careers ? '<p class="details-copy career-note">Coverage medians and rep counts use the selected reps. NFL career totals come from the competition files. <strong>NFL honors</strong> means AP first- or second-team All-Pro or an original-ballot Pro Bowl selection. Honors take priority over the <strong>starter benchmark</strong> of at least eight starts and starts in at least half of active games. Earlier rookie classes had more time to accumulate career totals.</p>' : '<p class="details-copy career-note">Career totals are unavailable in this export. Rebuild app data with the competition’s player_career_successes.csv.</p>'}
      </section>
      <section class="panel detail-section" aria-label="Distance Close definition">
        ${header('How travel percentage is measured', 'The destination is the targeted receiver’s position at tagged pass arrival.')}
        <div class="details-copy">
          <p><strong>Traveled %</strong> divides the tracked path length in the first 0.5 seconds after release by the straight-line distance needed at release to get within two yards of the destination, then multiplies by 100. Reps that start within two yards contribute distance traveled and proximity, with no percentage.</p>
          <p>Movement in any direction adds to path length. Distance Close measures how much the gap to the destination shrank during the half-second window.</p>
          <p>The sample covers non-nullified completions and incompletions with a unique target, at least 0.5 seconds of tagged flight, complete tracking, and a release distance within 15 yards of the destination.</p>
        </div>
      </section>`;

    const at = id => host.querySelector(`#${id}`);
    const selectors = [...host.querySelectorAll('[data-filter]')];
    const pageAssignment = selectors.find(input => input.dataset.filter === 'assignment');
    const positionFilter = selectors.find(input => input.dataset.filter === 'group');
    const contextSelectors = selectors.filter(input => input !== pageAssignment);
    const tableAssignment = at('defender-coverage');

    function stop() {
      if (timer) window.clearInterval(timer);
      timer = null;
      at('rep-play').textContent = 'Play';
    }

    function drawFrame() {
      const trace = traces[key(chosen)];
      const frame = trace.frames[cursor];
      at('rep-slider').value = cursor;
      at('rep-slider').setAttribute('aria-valuetext', `${frame.t.toFixed(1)} seconds, ${yards(frame.gap)} from destination`);
      at('rep-clock').textContent = `${frame.t > 0 ? '+' : ''}${frame.t.toFixed(1)} s`;
      at('rep-chart').innerHTML = `<div class="rep-plot-grid">${seriesChart(trace.frames, chosen.flight_s, frame)}${traceField(trace, cursor)}</div>`;
    }

    function renderRepOptions() {
      const featured = [], other = [];
      for (const row of observed) (traces[key(row)] ? featured : other).push(row);
      const repOptions = rows => rows.map(row => `<option value="${key(row)}">${escape(row.display_name)} · ${assignmentGroup(row)} · ${passOutcomeLabel(row)} · ${travelScore(row)} · ${row.season} play ${row.play_id}</option>`).join('');
      at('rep-choice').innerHTML = observed.length
        ? `${featured.length ? `<optgroup label="10 Hz replays">${repOptions(featured)}</optgroup>` : ''}${other.length ? `<optgroup label="Rep scores">${repOptions(other)}</optgroup>` : ''}`
        : '<option>No matches</option>';
    }

    function renderRep() {
      stop();
      at('rep-controls').hidden = true;
      at('rep-result').hidden = !chosen;
      at('rep-choice').disabled = !chosen;
      if (!chosen) {
        at('rep-title').textContent = 'No observed reps match these filters.';
        at('rep-facts').innerHTML = '';
        at('rep-chart').innerHTML = '';
        at('rep-note').textContent = '';
        return;
      }
      at('rep-choice').value = key(chosen);
      at('rep-title').textContent = `${chosen.display_name} · ${chosen.team_abbr} · ${chosen.season} · ${assignmentGroup(chosen)} assignment`;
      at('rep-outcome').textContent = passOutcomeLabel(chosen);
      at('rep-description').textContent = chosen.play_description || '';
      at('rep-description').hidden = !chosen.play_description;
      const trace = traces[key(chosen)];
      const facts = [
        ['Traveled %', travelScore(chosen)], ['Distance traveled', yards(traveledOn(chosen))], ['Distance needed', yards(chosen.travel_needed_yd)],
        ['Gap to receiver at release', yards(chosen.target_gap_at_release_yd)], ['Gap to destination at release', yards(chosen.release_gap_yd)], ['Gap to destination at +0.5 s', yards(chosen.gap_after_05_yd)],
        ['Gap at arrival', yards(chosen.arrival_gap_yd)], ['Flight time', seconds(chosen.flight_s)], ['New close onset', seconds(chosen.release_to_close_s)],
      ];
      at('rep-facts').innerHTML = facts.map(([label, value]) => `<div><dt>${label}</dt><dd>${value}</dd></div>`).join('');
      if (trace) {
        cursor = trace.frames.findIndex(frame => frame.t === 0);
        at('rep-slider').max = trace.frames.length - 1;
        at('rep-controls').hidden = false;
        drawFrame();
      } else if (valid(chosen.release_gap_yd) && valid(chosen.arrival_gap_yd)) {
        const points = [{ t: 0, gap: chosen.release_gap_yd }];
        if (chosen.flight_s > .5 && valid(chosen.gap_after_05_yd)) points.push({ t: .5, gap: chosen.gap_after_05_yd });
        points.push({ t: chosen.flight_s, gap: chosen.arrival_gap_yd });
        at('rep-chart').innerHTML = seriesChart(points, chosen.flight_s);
      } else {
        at('rep-chart').innerHTML = '<p class="empty">Defender travel is available. This rep has no tracked pass destination for a gap chart.</p>';
      }
      const assignment = chosen.coverage_assignment_at_snap?.toLowerCase().replaceAll('_', ' ') || 'assignment unavailable';
      const preview = trace ? 'Position replay uses the original 10 Hz tracking frames.'
        : valid(chosen.release_gap_yd) ? 'Lines connect only the recorded score checkpoints.' : '';
      at('rep-note').textContent = `Team call ${teamCoverage[chosen.team_coverage_man_zone]?.toLowerCase() || 'unknown'} · Defender tag ${assignment} · ${responseLabels[chosen.response_state || chosen.status] || 'Response unavailable'} · Game ${chosen.game_id}, play ${chosen.play_id}. The pass result applies to the whole play. ${preview}`;
    }

    function choose(row) {
      chosen = row;
      at('distance-scatter').innerHTML = scatter(observed, chosen);
      renderRep();
    }

    function renderPlayers() {
      const groups = new Map();
      const selectedCoverage = tableAssignment.value;
      for (const row of playerCandidates) {
        const assignment = assignmentGroup(row);
        if (selectedCoverage ? assignment !== selectedCoverage : assignment === 'Other') continue;
        if (!groups.has(row.nfl_id)) groups.set(row.nfl_id, []);
        groups.get(row.nfl_id).push(row);
      }
      const search = at('defender-search').value.trim().toLowerCase();
      const minimum = Number(at('defender-min').value);
      const statusFilter = at('career-status')?.value;
      const rows = [];
      for (const reps of groups.values()) {
        const { display_name: name, season, group: role, nfl_id: id } = reps[0];
        if (reps.length < minimum || !name.toLowerCase().includes(search)) continue;
        const record = careers?.[id] || {};
        const { honors, status, startRate } = careerSignals(record);
        if (statusFilter && status !== statusFilter) continue;
        const assignmentReps = { Man: 0, Zone: 0, Other: 0 };
        for (const rep of reps) assignmentReps[assignmentGroup(rep)] += 1;
        const snaps = rookieSnaps?.[id];
        const score = rookieScores.get(id);
        const summary = summarize(reps);
        rows.push({
          ...record, ...summary,
          name, season, role, manReps: assignmentReps.Man, zoneReps: assignmentReps.Zone,
          positionRank: score?.positionRank ?? null,
          rookieScore: score?.rookieScore ?? null, productionScore: score?.productionScore ?? null,
          snaps, rookieSnapRate: snaps ? snaps.defensive / snaps.available : null,
          yearTwoDefensive: snaps?.yearTwoDefensive ?? null,
          games: new Set(reps.map(row => row.game_id)).size,
          careerOutcome: careerStatuses[status], startRate,
          honors: honors.join(' · ') || (honorsFields.every(([field]) => valid(record[field])) ? 'None recorded' : '—'),
        });
      }
      const columns = [
        ['name', 'Player', (value, row) => `${escape(value)}<small>${row.season} rookie</small>`],
        ['positionRank', scoreLabels.positionRank, displayScore],
        ['productionScore', scoreLabels.productionScore, displayScore],
        ['rookieScore', scoreLabels.rookieScore, displayScore],
        ...(rookieSnaps ? [['rookieSnapRate', 'Rookie defensive snap %', (value, row) => valid(value)
          ? `${snapPercent(value)}<small>${count(row.snaps.defensive)} of ${count(row.snaps.available)}</small>` : '—']] : []),
        ...(hasYearTwo ? [['yearTwoDefensive', 'Year-two defensive snaps', formatCount]] : []),
        ['reps', 'Reps', count],
        ['manReps', 'Man reps', count], ['zoneReps', 'Zone reps', count], ['games', 'Tracked games', count],
        ...metrics,
        ['nearRate', 'Within 2 yd at release', percent],
      ];
      if (careers) columns.push(
        ['careerOutcome', 'Career outcome', escape],
        ['career_games_active', 'NFL games active', formatCount], ['career_games_started', 'NFL starts', formatCount],
        ['startRate', 'NFL start rate', percent], ['career_defensive_snaps', 'Defensive snaps', formatCount],
        ['career_special_teams_snaps', 'Special-teams snaps', formatCount], ['honors', 'NFL honors', escape],
      );
      at('player-count').textContent = `${count(rows.length)} player${rows.length === 1 ? '' : 's'} shown`;
      for (const [role, label] of Object.entries(roleNames)) {
        at(`player-position-${role}`).hidden = Boolean(positionFilter.value && positionFilter.value !== role);
        const { key: sort, descending } = playerSorts.get(role);
        const players = rows.filter(row => row.role === role).sort((a, b) => compareRows(a, b, sort, descending));
        const body = players.map(row => `<tr>${columns.map(([id,, format]) => id === 'name'
          ? `<th scope="row">${format(row[id], row)}</th>`
          : `<td>${format(row[id], ['ratio', 'rookieSnapRate'].includes(id) ? row : undefined)}</td>`).join('')}</tr>`).join('');
        at(`player-table-${role}`).innerHTML = `<table><caption class="sr-only">${label} coverage summaries and NFL career outcomes</caption><thead><tr>${columns.map(([id, title]) => sortableHeading(id, title, sort, descending)).join('')}</tr></thead><tbody>${body || `<tr><td colspan="${columns.length}">No ${label.toLowerCase()} meet these filters.</td></tr>`}</tbody></table>`;
      }
    }

    function update() {
      const matchesContext = row => contextSelectors.every(({ dataset, value }) => !value || String(row[dataset.filter]) === value);
      const matchesAssignment = row => !pageAssignment.value || assignmentGroup(row) === pageAssignment.value;
      const isObserved = row => row.status === 'scored' || (alreadyClose(row) && valid(row.release_gap_yd));
      const contextRows = distance.filter(matchesContext);
      const candidates = contextRows.filter(matchesAssignment);
      observed = candidates.filter(isObserved);
      playerCandidates = contextRows.filter(isObserved);
      const players = new Set(observed.map(row => row.nfl_id)).size;
      const games = new Set(observed.map(row => row.game_id)).size;
      const summary = summarize(observed);
      const statusCounts = new Map();
      const included = new Set(observed);
      for (const row of candidates) {
        if (!included.has(row)) statusCounts.set(row.status, (statusCounts.get(row.status) || 0) + 1);
      }
      const exclusions = [...statusCounts].sort((a, b) => b[1] - a[1]);
      at('distance-caption').textContent = `${count(candidates.length)} candidate pairs · ${count(summary.reps)} observed`;
      at('distance-kpis').innerHTML = [
        card('Observed reps', count(summary.reps), `${count(players)} players · ${count(games)} games`),
        card('Median traveled %', percent(summary.ratio), `${count(summary.ratioReps)} reps with a percentage`, true),
        card('Median distance traveled', yards(summary.traveled), 'First 0.5 seconds after release'),
        card('Within 2 yd at arrival', percent(summary.arrival), 'Observed reps')
      ].join('');
      at('distance-comparison').innerHTML = coverageSummary(observed);
      at('distance-bars').innerHTML = `<div class="bar-group"><h3>Response among observed reps</h3>${bars(Object.entries(responseLabels).map(([id, label]) => [label, observed.filter(row => (row.response_state || row.status) === id).length]), summary.reps, ['#137858', '#3c8e81', '#66867d', '#ac782c'])}</div><div class="bar-group"><h3>Top exclusions among all candidates</h3>${exclusions.length ? bars(exclusions.slice(0, 4), candidates.length) : '<p class="muted">No excluded reps.</p>'}</div>`;
      const prior = included.has(chosen) ? chosen : undefined;
      const preferred = observed.find(row => traces[key(row)] && row.response_state === 'post-release close');
      renderRepOptions();
      choose(prior || preferred || observed[0]);
      at('distance-cohort').innerHTML = cohortChart(profiles.filter(row => row.status === 'scored' && matchesContext(row) && matchesAssignment(row)));
      renderPlayers();
    }

    for (const select of selectors) select.addEventListener('change', () => {
      if (select === pageAssignment) tableAssignment.value = select.value;
      update();
    });
    at('distance-reset').addEventListener('click', () => {
      for (const select of selectors) select.value = '';
      tableAssignment.value = '';
      chosen = null;
      update();
    });
    at('distance-scatter').addEventListener('click', event => {
      const index = event.target.closest('[data-point]')?.dataset.point;
      if (index !== undefined) choose(observed[Number(index)]);
    });
    at('jump-rep').addEventListener('click', event => {
      event.preventDefault();
      at('distance-example').scrollIntoView({ block: 'start' });
      at('rep-choice').focus({ preventScroll: true });
    });
    at('jump-careers').addEventListener('click', event => {
      event.preventDefault();
      at('distance-careers').scrollIntoView({ block: 'start' });
      at('defender-search').focus({ preventScroll: true });
    });
    at('rep-choice').addEventListener('change', event => choose(observed.find(row => key(row) === event.target.value)));
    at('rep-slider').addEventListener('input', event => {
      stop();
      cursor = Number(event.target.value);
      drawFrame();
    });
    const jump = t => {
      stop();
      cursor = traces[key(chosen)].frames.findIndex(frame => frame.t === t);
      drawFrame();
    };
    at('rep-release').addEventListener('click', () => jump(0));
    at('rep-half').addEventListener('click', () => jump(.5));
    at('rep-play').addEventListener('click', () => {
      if (timer) return stop();
      const last = traces[key(chosen)].frames.length - 1;
      if (cursor === last) cursor = 0;
      at('rep-play').textContent = 'Pause';
      drawFrame();
      timer = window.setInterval(() => {
        cursor += 1;
        drawFrame();
        if (cursor >= last) stop();
      }, 170);
    });
    window.addEventListener('hashchange', () => {
      if (location.hash !== '#distance') stop();
    });
    at('defender-search').addEventListener('input', renderPlayers);
    tableAssignment.addEventListener('change', renderPlayers);
    at('defender-min').addEventListener('change', renderPlayers);
    at('career-status')?.addEventListener('change', renderPlayers);
    at('player-tables').addEventListener('click', event => {
      const button = event.target.closest('[data-sort]');
      if (!button) return;
      const { playerRole } = button.closest('[data-player-role]').dataset;
      const sort = playerSorts.get(playerRole);
      const next = button.dataset.sort;
      sort.descending = sort.key === next ? !sort.descending : !['name', 'careerOutcome', 'honors'].includes(next);
      sort.key = next;
      renderPlayers();
      const table = at(`player-table-${playerRole}`);
      const heading = table.querySelector(`[data-sort="${next}"]`);
      if (next === 'ratio') {
        const player = table.querySelector('thead th');
        table.scrollLeft += heading.closest('th').getBoundingClientRect().left - player.getBoundingClientRect().right;
      }
      heading.focus({ preventScroll: true });
    });
    update();
  };
})();
