(function () {
  'use strict';

  const colors = {
    field: '#142c2b', line: '#a5c8bb', labels: '#c7dfd7',
    defender: '#b3ffce', runner: '#ffd27a', gap: '#81c8ff', blocker: '#c5d5da',
  };
  const outcomeLabel = { fit: 'Fit', miss: 'Miss', unscored: 'Unscored' };
  const blockerNames = ['LT', 'LG', 'C', 'RG', 'RT'];
  const gapEdges = { 'L-B': [0, 1], 'L-A': [1, 2], 'R-A': [2, 3], 'R-B': [3, 4] };
  const fieldBounds = { left: 42, right: 758, top: 31, bottom: 375, centerX: 400, centerY: 208 };
  const escape = value => String(value ?? '').replace(/[&<>"']/g, character => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  })[character]);

  function outcome(observation) {
    if (observation.race.score > 0) return 'fit';
    return observation.race.score === 0 ? 'miss' : 'unscored';
  }

  function coordinateSystem(samples) {
    let lateral = 10;
    let depth = 8;
    for (const sample of samples) {
      for (const point of [sample.lb, sample.rb, ...sample.line]) {
        if (!point) continue;
        lateral = Math.max(lateral, Math.abs(point.side) + 1.1);
        depth = Math.max(depth, Math.abs(point.depth) + 0.75);
      }
    }
    const scale = Math.min(32, 343 / lateral, 148 / depth);
    return {
      x: side => fieldBounds.centerX + side * scale,
      y: distance => fieldBounds.centerY - distance * scale,
      scale,
    };
  }

  function fieldGrid({ x, y, scale }) {
    const { left, right, top, bottom } = fieldBounds;
    const yardLines = [];
    for (let yards = -30; yards <= 30; yards += 5) {
      const row = y(yards);
      if (row < top + 10 || row > bottom - 9) continue;
      const style = yards === 0 ? 'stroke-opacity=".86" stroke-width="1.6"' : 'stroke-opacity=".29"';
      const label = yards === 0 ? 'LOS' : `${yards > 0 ? '+' : '−'}${Math.abs(yards)}`;
      yardLines.push(`<path d="M${left},${row}H${right}" stroke="${colors.line}" ${style}/>
        <text x="${left + 8}" y="${row - 7}" fill="${colors.labels}" font-size="11" text-anchor="start">${label}</text>`);
    }
    const hashes = [];
    for (let yard = -30; yard <= 30; yard++) {
      const row = y(yard);
      if (row < top + 8 || row > bottom - 7 || yard % 5 === 0) continue;
      for (const offset of [-3.1, 3.1]) {
        const column = x(offset);
        const half = Math.min(scale * 0.14, 4);
        hashes.push(`M${column - half},${row}h${half * 2}`);
      }
    }
    return `<defs><pattern id="gap-grass" width="16" height="16" patternUnits="userSpaceOnUse">
        <path d="M0,0V16" stroke="#edfafa" stroke-opacity=".035"/></pattern>
        <clipPath id="gap-field-clip"><rect x="${left}" y="${top}" width="${right - left}" height="${bottom - top}" rx="9"/></clipPath></defs>
      <rect x="${left}" y="${top}" width="${right - left}" height="${bottom - top}" rx="9" fill="${colors.field}" stroke="#578078" stroke-opacity=".46"/>
      <rect x="${left}" y="${top}" width="${right - left}" height="${bottom - top}" rx="9" fill="url(#gap-grass)"/>
      <path d="${hashes.join(' ')}" stroke="${colors.line}" stroke-opacity=".42"/>
      ${yardLines.join('')}
      <text x="${left}" y="19" fill="${colors.labels}" font-size="11" letter-spacing="1.4">SNAP-RELATIVE YARDS</text>
      <path d="m${right - 140},20v-9m-3.5,3.5 3.5,-3.5 3.5,3.5" fill="none" stroke="${colors.labels}" stroke-width="1.2"/>
      <text x="${right}" y="19" fill="${colors.labels}" font-size="11" letter-spacing="1.2" text-anchor="end">OFFENSE DIRECTION</text>`;
  }

  function trace(samples, frame, member, coordinates, color) {
    const segments = [];
    let segment = [];
    for (let step = 0; step <= frame; step++) {
      const point = samples[step][member];
      if (point) {
        segment.push(`${coordinates.x(point.side)},${coordinates.y(point.depth)}`);
      } else if (segment.length) {
        segments.push(segment);
        segment = [];
      }
    }
    if (segment.length) segments.push(segment);
    return segments.map(points => `<polyline points="${points.join(' ')}" fill="none" stroke="${color}" stroke-opacity=".62" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round"/>`).join('');
  }

  function marker(point, label, color, coordinates, variant) {
    if (!point) return '';
    const selected = variant === 'selected';
    const active = variant === 'active';
    const radius = active ? 12 : 10;
    return `<g transform="translate(${coordinates.x(point.side)} ${coordinates.y(point.depth)})">
      ${active ? `<circle r="${radius + 4}" fill="${color}" opacity=".17"/>` : ''}
      <circle r="${radius}" fill="${active ? color : '#203636'}" stroke="${selected ? colors.gap : color}" stroke-opacity="${active || selected ? 1 : 0.65}" stroke-width="1.6"/>
      <text y=".8" text-anchor="middle" dominant-baseline="middle" fill="${active ? '#10231e' : colors.labels}" font-size="${active ? 9.8 : 8.1}" font-weight="750">${label}</text>
    </g>`;
  }

  function fieldFrame(observation, frame, coordinates, fitDepth) {
    const { samples, race, gap } = observation;
    const { x, y } = coordinates;
    const sample = samples[frame];
    const deadlineRunner = samples[race.deadline]?.rb;
    const [nearEdge, farEdge] = gapEdges[gap] || [];
    const fitColor = race.score > 0 && frame === race.deadline ? colors.defender : colors.gap;
    const window = sample.bounds ? `<rect x="${x(sample.bounds[0])}" y="${y(fitDepth[1])}" width="${x(sample.bounds[1]) - x(sample.bounds[0])}" height="${y(fitDepth[0]) - y(fitDepth[1])}" rx="3" fill="${fitColor}" fill-opacity=".30" stroke="${fitColor}" stroke-width="1.5"/>` : '';
    const crossingMark = deadlineRunner && frame >= race.deadline ? `<circle cx="${x(deadlineRunner.side)}" cy="${y(0)}" r="18" stroke="${colors.runner}" stroke-dasharray="3 3" fill="none" stroke-width="1.4"/>` : '';
    const miss = sample.lb && frame === race.deadline && race.distance > 0 ? `<path d="M${x(sample.lb.side)},${y(sample.lb.depth)} ${x(sample.lb.side - race.lateralMiss)},${y(sample.lb.depth - race.depthMiss)}" fill="none" stroke="${colors.runner}" stroke-width="2.2" stroke-dasharray="4 3"/>` : '';
    const blockers = sample.line.map((blocker, index) => marker(blocker, blockerNames[index], colors.blocker, coordinates, index === nearEdge || index === farEdge ? 'selected' : 'blocker')).join('');
    return `<g clip-path="url(#gap-field-clip)">${window}
      ${trace(samples, frame, 'lb', coordinates, colors.defender)}
      ${trace(samples, frame, 'rb', coordinates, colors.runner)}
      ${crossingMark}${miss}${blockers}
      ${marker(sample.rb, 'RUN', colors.runner, coordinates, 'active')}
      ${marker(sample.lb, 'LB', colors.defender, coordinates, 'active')}
      </g>`;
  }

  function raceExplanation(observation) {
    const { race } = observation;
    if (outcome(observation) === 'fit') return 'The linebacker held the candidate window through the runner’s first frame across the line.';
    if (race.status === 'runner did not cross by cutoff') return 'No crossing deadline was observed by the end of tracking for this rep.';
    if (race.status === 'reference blocker left the line') return 'A bordering blocker had moved beyond the reference depth at the runner’s crossing.';
    if (race.status === 'lane closed') return 'The bordering blockers left no measurable window at the runner’s crossing.';
    if (race.status === 'entered and left before runner arrival') return 'The linebacker entered for two frames earlier and had left the window by the crossing.';
    if (outcome(observation) === 'miss') return 'The linebacker did not hold the window for two consecutive frames through the runner’s crossing.';
    return 'Required tracking was unavailable for a race result.';
  }

  function ordinal(number) {
    return ['0', '1st', '2nd', '3rd', '4th'][number] || String(number);
  }

  function gapSummary(observations, hz) {
    const counts = { fit: 0, miss: 0, unscored: 0 };
    const reasons = new Map();
    const leads = [];
    for (const observation of observations) {
      const result = outcome(observation);
      counts[result]++;
      if (result === 'fit') leads.push(observation.race.lead / hz);
      if (result === 'unscored') reasons.set(observation.race.status, (reasons.get(observation.race.status) || 0) + 1);
    }
    const scored = counts.fit + counts.miss;
    const sortLeads = leads.sort((left, right) => left - right);
    const middle = Math.floor(sortLeads.length / 2);
    const medianLead = leads.length ? sortLeads.length % 2 ? sortLeads[middle] : (sortLeads[middle - 1] + sortLeads[middle]) / 2 : null;
    return { counts, scored, medianLead, reasons: [...reasons].sort((left, right) => right[1] - left[1]) };
  }

  function styles() {
    if (document.getElementById('gap-module-styles')) return;
    const style = document.createElement('style');
    style.id = 'gap-module-styles';
    style.textContent = `
      .gap-module .gap-panel-body { padding: 0 18px 16px; }
      .gap-module .gap-figure { margin: 0; }
      .gap-module .gap-field { display: block; width: 100%; height: auto; margin: 0 auto; border-radius: 10px; background: #132322; }
      .gap-module .gap-field text { font-family: system-ui, sans-serif; }
      .gap-module .gap-field-key { display: flex; flex-wrap: wrap; align-items: center; gap: .45rem 1rem; padding: .65rem .1rem .25rem; font-size: .78rem; }
      .gap-module .gap-field-key span, .gap-module .gap-outcome-key span { display: inline-flex; align-items: center; gap: .4rem; }
      .gap-module .gap-dot { display: inline-block; width: .64rem; height: .64rem; border: 1px solid #50646a; border-radius: 50%; background: var(--gap-color); flex: none; }
      .gap-module .gap-frame-note { margin: .55rem 0; min-height: 1.45em; font-size: .82rem; }
      .gap-module .gap-playback { display: flex; gap: .55rem; align-items: center; }
      .gap-module .gap-playback input { accent-color: #55cb9d; flex: 1; min-width: 45px; cursor: pointer; }
      .gap-module .gap-playback button { flex: none; }
      .gap-module #gap-time { text-align: right; min-width: 3em; font-size: .82rem; font-variant-numeric: tabular-nums; }
      .gap-module .gap-milestones { display: flex; flex-wrap: wrap; gap: .4rem; padding-top: .65rem; }
      .gap-module .gap-milestones button { font-size: .74rem; padding: .35rem .55rem; }
      .gap-module .gap-milestones .active { border-color: #57c59b; }
      .gap-module .gap-explorer-head { display: flex; justify-content: space-between; align-items: center; gap: .5rem; margin: .9rem 0 .45rem; }
      .gap-module .gap-explorer-head label { font-size: .8rem; }
      .gap-module .gap-explorer-head select { max-width: 63%; min-height: 2rem; border: 1px solid #cbdad4; border-radius: 7px; background: var(--paper, white); color: inherit; padding: .25rem .35rem; font-size: .8rem; }
      .gap-module .gap-selection { display: grid; gap: .4rem; max-height: 13.25rem; overflow-y: auto; padding: 2px .25rem 2px 2px; }
      .gap-module .gap-selection button { width: 100%; background: transparent; border: 1px solid currentColor; border-color: color-mix(in srgb, currentColor 20%, transparent); color: inherit; display: flex; justify-content: space-between; gap: .5rem; align-items: center; border-radius: .58rem; padding: .55rem .6rem; text-align: left; cursor: pointer; }
      .gap-module .gap-selection button:hover, .gap-module .gap-selection button.active { background: color-mix(in srgb, #55cb9d 12%, transparent); border-color: #55cb9d; }
      .gap-module .gap-selection small { display: block; font-size: .68rem; margin-top: .15rem; }
      .gap-module .gap-selection strong { font-size: .79rem; }
      .gap-module .gap-badge { color: var(--gap-text); background: color-mix(in srgb, var(--gap-color) 17%, transparent); border: 1px solid color-mix(in srgb, var(--gap-text) 35%, transparent); padding: .19rem .4rem; border-radius: 4px; font-size: .69rem; font-weight: 700; white-space: nowrap; }
      .gap-module .gap-fit { --gap-color: #4db68d; --gap-text: #14624a; }
      .gap-module .gap-miss { --gap-color: #dc9b44; --gap-text: #86501a; }
      .gap-module .gap-unscored { --gap-color: #9aafba; --gap-text: #465e68; }
      .gap-module .gap-selected-head { display: flex; align-items: center; justify-content: space-between; gap: .5rem; }
      .gap-module .gap-selected-head h3 { margin: .5rem 0 .15rem; }
      .gap-module .gap-context, .gap-module .gap-explanation { font-size: .8rem; margin: .35rem 0 .55rem; line-height: 1.48; }
      .gap-module .gap-rep-data { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .35rem .55rem; margin: .65rem 0; }
      .gap-module .gap-rep-data > div { padding: .3rem .2rem .42rem; border-bottom: 1px solid color-mix(in srgb, currentColor 17%, transparent); }
      .gap-module .gap-rep-data dt { font-size: .7rem; }
      .gap-module .gap-rep-data dd { margin: .18rem 0 0; font-size: .9rem; font-weight: 750; }
      .gap-module .gap-evidence { margin-top: 1rem; }
      .gap-module .gap-evidence h3 { margin-top: .1rem; }
      .gap-module .gap-evidence p, .gap-module .gap-evidence li { font-size: .86rem; }
      .gap-module .gap-outcomes { display: flex; height: .9rem; gap: 2px; overflow: hidden; border-radius: 5px; margin: .8rem 0; }
      .gap-module .gap-outcomes span { background: var(--gap-color); }
      .gap-module .gap-outcome-key { display: flex; flex-wrap: wrap; gap: .35rem 1rem; font-size: .8rem; }
      .gap-module .gap-censors { display: flex; flex-wrap: wrap; gap: .3rem 1.15rem; list-style: none; padding: 0; margin: .65rem 0 .45rem; }
      .gap-module .gap-censors strong { font-variant-numeric: tabular-nums; margin-right: .25rem; }
      @media (max-width: 580px) { .gap-module .gap-panel-body { padding: 0 13px 13px; } .gap-module .gap-playback { gap: .35rem; } .gap-module .gap-playback button { padding-inline: .4rem; } .gap-module .gap-field-key { column-gap: .65rem; } }
    `;
    document.head.append(style);
  }

  function initGap() {
    const host = document.getElementById('gap-content');
    const data = window.BOWL_DATA?.gap;
    if (!host || !data?.results?.length || host.dataset.initialized) return;
    host.dataset.initialized = 'true';
    host.classList.add('gap-module');
    styles();

    const { results, hz, fitDepth } = data;
    const { counts, scored, medianLead, reasons } = gapSummary(results, hz);
    const seconds = frame => Number.isFinite(frame) ? `${(frame / hz).toFixed(1)} s` : '—';
    const yards = (value, signed = false) => Number.isFinite(value) ? `${signed && value > 0 ? '+' : ''}${value.toFixed(2)} yd` : '—';
    const playCount = new Set(results.map(rep => `${rep.game}/${rep.play}`)).size;
    const fitRate = scored ? `${(100 * counts.fit / scored).toFixed(1)}%` : '—';
    const coverage = `${(100 * scored / results.length).toFixed(1)}%`;
    host.innerHTML = `
      <div class="kpi-grid" aria-label="Gap Race pilot totals">
        <div class="kpi"><span>Linebacker observations</span><strong>${results.length}</strong><small class="muted">Across ${playCount} run plays</small></div>
        <div class="kpi"><span>Scorable races</span><strong>${scored}</strong><small class="muted">${coverage} of all observations</small></div>
        <div class="kpi kpi-accent"><span>Fits at the deadline</span><strong>${counts.fit}</strong><small class="muted">${fitRate} of scorable races</small></div>
      </div>
      <div class="workbench">
        <section class="panel" aria-labelledby="gap-replay-title">
          <div class="panel-heading"><div><h3 id="gap-replay-title">Tracking replay</h3><p id="gap-replay-subtitle" class="muted"></p></div></div>
          <div class="gap-panel-body">
          <figure class="gap-figure">
            <svg id="gap-field" class="gap-field" viewBox="0 0 800 400" role="img" aria-labelledby="gap-field-title gap-field-desc">
              <title id="gap-field-title">Gap Race tracking replay</title>
              <desc id="gap-field-desc">Offense runs upward through the snap line. The blue fit window follows the bordering blockers. Use the controls outside the chart to inspect individual frames.</desc>
              <g id="gap-field-static"></g><g id="gap-field-motion"></g>
            </svg>
            <figcaption class="gap-field-key muted">
              <span><i class="gap-dot" style="--gap-color:${colors.defender}" aria-hidden="true"></i> Linebacker · LB</span>
              <span><i class="gap-dot" style="--gap-color:${colors.runner}" aria-hidden="true"></i> Runner · RUN</span>
              <span><i class="gap-dot" style="--gap-color:${colors.gap}" aria-hidden="true"></i> Fit window</span>
              <span><i class="gap-dot" style="--gap-color:${colors.blocker}" aria-hidden="true"></i> Blockers · LT to RT</span>
            </figcaption>
          </figure>
          <p id="gap-frame-note" class="gap-frame-note muted"></p>
          <div class="gap-playback" aria-label="Gap Race replay controls">
            <button type="button" id="gap-play" class="button">Play</button>
            <button type="button" id="gap-back" class="button" aria-label="Previous frame">−1</button>
            <button type="button" id="gap-ahead" class="button" aria-label="Next frame">+1</button>
            <input id="gap-slider" type="range" min="0" max="40" value="0" step="1" aria-label="Replay time">
            <output id="gap-time" for="gap-slider" aria-live="off">0.0 s</output>
          </div>
          <div id="gap-milestones" class="gap-milestones" aria-label="Jump to a play event"></div>
          </div>
        </section>
        <section class="panel" aria-labelledby="gap-observation-title">
          <div class="panel-heading"><div><h3 id="gap-observation-title">Observation explorer</h3><p class="muted">2017 · Kansas City at New England</p></div></div>
          <div class="gap-panel-body">
          <div id="gap-selected-summary"></div>
          <div class="gap-explorer-head"><label for="gap-filter">Race result</label><select id="gap-filter">
            <option value="all">All observations (${results.length})</option><option value="fit">Fits (${counts.fit})</option>
            <option value="miss">Misses (${counts.miss})</option><option value="unscored">Unscored (${counts.unscored})</option>
          </select></div>
          <div id="gap-selection" class="selection-list gap-selection" role="group" aria-label="Available observations"></div>
          </div>
        </section>
      </div>
      <section class="panel gap-evidence" aria-labelledby="gap-evidence-title">
        <div class="panel-heading"><div><h3 id="gap-evidence-title">What the pilot could score</h3><p class="muted">The runner’s first crossing sets the deadline. A fit requires two consecutive frames inside the moving window through that crossing.</p></div></div>
        <div class="gap-panel-body">
        <div class="gap-outcomes" aria-hidden="true">${Object.entries(counts).map(([result, count]) => `<span class="gap-${result}" style="flex:${count}"></span>`).join('')}</div>
        <div class="gap-outcome-key">${Object.entries(counts).map(([result, count]) => `<span class="gap-${result}"><i class="gap-dot" aria-hidden="true"></i><strong>${count}</strong> ${result === 'miss' ? 'missed' : result === 'fit' ? 'fit' : 'unscored'}</span>`).join('')}</div>
        <ul class="gap-censors" aria-label="Unscored reasons">${reasons.map(([reason, count]) => `<li><strong>${count}</strong> ${escape(reason)}</li>`).join('')}</ul>
        ${medianLead === null ? '' : `<p><strong>${medianLead.toFixed(2)} s</strong> median lead among the ${counts.fit} fits.</p>`}
        <p class="muted">A fit scores 1 plus sustained lead divided by the runner’s snap-to-line time. An observable miss scores 0.</p>
        <p class="muted">Gap assignments are inferred from snap alignment. The sample gives one game’s coverage and failure modes. A validated player grade requires independently charted responsibilities and run concepts.</p>
        </div>
      </section>`;

    const node = id => document.getElementById(id);
    const slider = node('gap-slider');
    const list = node('gap-selection');
    const filter = node('gap-filter');
    const play = node('gap-play');
    const milestones = node('gap-milestones');
    let selected = -1;
    let observation;
    let coordinates;
    let frame = 0;
    let interval = 0;
    let untouched = true;

    function stop() {
      window.clearInterval(interval);
      interval = 0;
      play.textContent = 'Play';
      play.removeAttribute('aria-pressed');
    }

    function displayFrame(next) {
      frame = Math.min(observation.samples.length - 1, Math.max(0, next));
      const sample = observation.samples[frame];
      const { race, handoff, cutoff } = observation;
      slider.value = frame;
      slider.setAttribute('aria-valuetext', seconds(frame));
      node('gap-time').value = seconds(frame);
      node('gap-back').disabled = frame === 0;
      node('gap-ahead').disabled = frame >= cutoff;
      node('gap-field-motion').innerHTML = fieldFrame(observation, frame, coordinates, fitDepth);
      const event = frame === 0 ? 'Snap' : frame === race.deadline ? 'Runner crosses the snap line' : frame === race.fitStart ? 'Sustained fit starts' : frame === handoff ? 'Handoff' : frame === cutoff ? 'Tracking ends' : '';
      const windowStatus = sample.bounds ? `${observation.gap} window open` : `${observation.gap} window unavailable${sample.reason ? ` (${sample.reason})` : ''}`;
      node('gap-frame-note').textContent = [event, windowStatus].filter(Boolean).join(' · ');
      for (const button of milestones.querySelectorAll('button')) {
        const active = Number(button.dataset.frame) === frame;
        button.classList.toggle('active', active);
        if (active) button.setAttribute('aria-current', 'step');
        else button.removeAttribute('aria-current');
      }
    }

    function selectionState() {
      for (const button of list.querySelectorAll('button')) {
        const active = Number(button.dataset.observation) === selected;
        button.classList.toggle('active', active);
        button.setAttribute('aria-pressed', String(active));
      }
    }

    function selectionList() {
      const order = results.map((result, index) => ({ result, index }));
      order.sort((left, right) => ['fit', 'miss', 'unscored'].indexOf(outcome(left.result)) - ['fit', 'miss', 'unscored'].indexOf(outcome(right.result)));
      list.innerHTML = order.filter(({ result }) => filter.value === 'all' || filter.value === outcome(result)).map(({ result, index }) => `<button type="button" data-observation="${index}" aria-label="${escape(result.linebacker)}, play ${escape(result.play)}, ${escape(result.gap)} gap, ${outcomeLabel[outcome(result)]}">
        <span><strong>${escape(result.linebacker)}</strong><small class="muted">Play ${escape(result.play)} · ${escape(result.gap)} gap</small></span>
        <span class="gap-badge gap-${outcome(result)}">${outcomeLabel[outcome(result)]}</span></button>`).join('');
      selectionState();
    }

    function select(index) {
      stop();
      selected = index;
      observation = results[index];
      coordinates = coordinateSystem(observation.samples);
      untouched = true;
      slider.max = observation.samples.length - 1;
      const { race, linebacker, runner, gap, handoff, cutoff } = observation;
      const result = outcome(observation);
      const metadata = `${observation.offense} · ${ordinal(observation.down)} & ${observation.toGo} · ${observation.side} ${observation.yards} · ${observation.gain > 0 ? '+' : ''}${observation.gain} yd on play`;
      const summary = [['Handoff', seconds(handoff)], ['Runner crossing', seconds(race.deadline)]];
      if (result === 'fit') {
        summary.push(['Sustained fit lead', seconds(race.lead)], ['Race score', race.score.toFixed(2)]);
      } else if (result === 'miss') {
        summary.push(['Miss distance', yards(race.distance)], ['Race score', '0.00'], ['Lateral miss', yards(race.lateralMiss, true)], ['Depth miss', yards(race.depthMiss, true)]);
      } else {
        summary.push(['Race score', '—'], ['Observed through', seconds(cutoff)]);
      }
      node('gap-replay-subtitle').textContent = `Play ${observation.play} · ${gap} gap · ${observation.assignment} · ${hz} Hz`;
      node('gap-field-desc').textContent = `Tracked positions of ${linebacker}, runner ${runner}, and the five starting blockers. Positive depth is the direction of offense. The inset ${gap} window moves with the blockers. The result is ${outcomeLabel[result].toLowerCase()}.`;
      node('gap-field-static').innerHTML = fieldGrid(coordinates);
      node('gap-selected-summary').innerHTML = `<div class="gap-selected-head"><h3>${escape(linebacker)}</h3><span class="gap-badge gap-${result}">${outcomeLabel[result]}</span></div>
        <p class="gap-context muted">${escape(metadata)}<br>Runner ${escape(runner)}</p>
        <dl class="gap-rep-data">${summary.map(([name, value]) => `<div><dt class="muted">${escape(name)}</dt><dd>${escape(value)}</dd></div>`).join('')}</dl>
        <p class="gap-explanation"><strong>${escape(race.status[0].toUpperCase() + race.status.slice(1))}.</strong> ${escape(raceExplanation(observation))}</p>`;
      const events = [['Snap', 0], ['Handoff', handoff], ['Fit starts', race.fitStart], ['Runner crossing', race.deadline], ['End tracking', cutoff]];
      milestones.innerHTML = events.filter(([, step]) => Number.isFinite(step)).map(([name, step]) => `<button type="button" class="button" data-frame="${step}">${name} · ${seconds(step)}</button>`).join('');
      displayFrame(race.deadline ?? handoff ?? 0);
      selectionState();
    }

    function seek(next) {
      stop();
      untouched = false;
      displayFrame(next);
    }

    list.addEventListener('click', event => {
      const target = event.target.closest('button[data-observation]');
      if (target) select(Number(target.dataset.observation));
    });
    filter.addEventListener('change', () => {
      selectionList();
      if (filter.value !== 'all' && outcome(observation) !== filter.value) {
        const first = list.querySelector('button[data-observation]');
        if (first) select(Number(first.dataset.observation));
      }
    });
    play.addEventListener('click', () => {
      if (interval) {
        stop();
        return;
      }
      if (untouched || frame >= Number(slider.max)) displayFrame(0);
      untouched = false;
      play.textContent = 'Pause';
      play.setAttribute('aria-pressed', 'true');
      interval = window.setInterval(() => {
        displayFrame(frame + 1);
        if (frame >= Number(slider.max)) stop();
      }, 1000 / hz);
    });
    slider.addEventListener('input', () => seek(Number(slider.value)));
    node('gap-back').addEventListener('click', () => seek(frame - 1));
    node('gap-ahead').addEventListener('click', () => seek(frame + 1));
    milestones.addEventListener('click', event => {
      const target = event.target.closest('button[data-frame]');
      if (target) seek(Number(target.dataset.frame));
    });
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) stop();
    });
    window.addEventListener('hashchange', () => {
      if (host.closest('[hidden]')) stop();
    });

    selectionList();
    select(Math.max(0, results.findIndex(rep => outcome(rep) === 'fit')));
  }

  window.initGap = initGap;
}());
