(() => {
  const views = ['gap', 'distance', 'prompt', 'film'];
  const initialized = new Set();
  const nav = [...document.querySelectorAll('[data-view]')];
  const present = document.querySelector('#present');
  let active;

  function navigate() {
    const hash = location.hash.slice(1);
    if (hash === 'main') return;
    const next = views.includes(hash) ? hash : 'gap';
    for (const key of views) {
      const section = document.querySelector(`#${key}-view`);
      if (section) section.hidden = key !== next;
    }
    for (const link of nav) {
      if (link.dataset.view === next) link.setAttribute('aria-current', 'page');
      else link.removeAttribute('aria-current');
    }
    if (!initialized.has(next)) {
      const start = { gap: window.initGap, distance: window.initDistance, prompt: initPrompt, film: window.initFilm }[next];
      if (start && (next === 'film' || window.BOWL_DATA)) {
        start();
        initialized.add(next);
      } else {
        const content = document.querySelector(`#${next}-content`);
        if (content) content.textContent = 'Run the data preparation script or open the complete presentation folder.';
      }
    }
    if (active !== next) window.scrollTo(0, 0);
    active = next;
  }

  function initPrompt() {
    const evidence = document.querySelector('#combine-evidence');
    const gap = document.querySelector('#gap-evidence');
    const data = window.BOWL_DATA;
    if (!evidence || !data.combine) return;
    const { dbSkillTracking, scoredPlayers, fortyYardResults, linebackerSkillTracking } = data.combine;
    evidence.textContent = `${dbSkillTracking} of ${scoredPlayers} scored defensive backs link to Combine results and tracked defensive-back drills by player ID and draft year. ${fortyYardResults} have a recorded 40-yard result.`;
    if (gap && linebackerSkillTracking) {
      gap.textContent = `The competition export has ${linebackerSkillTracking.players} athletes with linebacker drill tracking. The separate 2017 pilot illustrates the outcome. A modern test requires charted assignments and full runner and blocker tracking.`;
    }
    if (data.study?.status === 'scored') renderStudy(data.study);
  }

  function renderStudy(study) {
    const panel = document.querySelector('#combine-study');
    const { trainingN, holdoutN, trainingEligible, holdoutEligible, minimumReps, baselineMaeYards, sensorMaeYards, meanOnlyMaeYards, deltaMaeYards, deltaBootstrap95Yards } = study;
    const [lower, upper] = deltaBootstrap95Yards;
    const num = value => value.toFixed(3);
    const sign = value => `${value >= 0 ? '+' : '−'}${num(Math.abs(value))}`;
    const extent = Math.max(.01, Math.ceil(Math.max(Math.abs(lower), Math.abs(upper), Math.abs(deltaMaeYards)) / .01) * .01);
    const x = value => 220 + 179 * value / extent;
    const summary = lower <= 0 && upper >= 0 ? 'No clear improvement from adding W-drill speed' : 'Estimated change after adding W-drill speed';
    panel.hidden = false;
    panel.innerHTML = `
      <div class="panel-heading"><div><h2>Does the sensor improve prediction?</h2><p>Train on 2023–24. Test on the 2025 rookie class.</p></div><span class="status">Exploratory holdout</span></div>
      <div class="study-grid">
        <div class="study-table data-table"><table><caption class="sr-only">Held-out mean absolute prediction error, smaller is better</caption><thead><tr><th scope="col">2025 prediction model</th><th scope="col">Mean absolute error</th></tr></thead><tbody>
          <tr><th scope="row">Training mean only</th><td>${num(meanOnlyMaeYards)} yd</td></tr>
          <tr><th scope="row">Position + official 10-yard split</th><td>${num(baselineMaeYards)} yd</td></tr>
          <tr><th scope="row">Baseline + tracked W-drill speed</th><td>${num(sensorMaeYards)} yd</td></tr>
        </tbody></table></div>
        <div class="study-interval">
          <h3>${summary}</h3>
          <svg viewBox="0 0 440 82" role="img" aria-label="Change in prediction error ${sign(deltaMaeYards)} yards. Paired bootstrap interval ${sign(lower)} to ${sign(upper)} yards.">
            <path d="M41 41H399" stroke="#9bb3a9"/><path d="M220 12V57" stroke="#657871" stroke-dasharray="3 4"/>
            <path d="M${x(lower)} 25V41m0-8H${x(upper)}m0-8v16" stroke="#187a62" stroke-width="2.4" fill="none"/>
            <circle cx="${x(deltaMaeYards)}" cy="33" r="5" fill="#11634e"/>
            <g fill="#405550" font-size="12"><text x="41" y="63" text-anchor="start">${sign(-extent)}</text><text x="220" y="63" text-anchor="middle">0</text><text x="399" y="63" text-anchor="end">${sign(extent)}</text><text x="220" y="79" text-anchor="middle">Change in error (yd) · lower is better</text></g>
          </svg>
          <p><strong>${sign(deltaMaeYards)} yd</strong> change · 95% paired bootstrap interval ${sign(lower)} to ${sign(upper)} yd</p>
        </div>
      </div>
      <div class="details-copy study-copy"><p><strong>${trainingN} players trained, ${holdoutN} tested.</strong> This test uses median yards closed in the first half-second after release, with at least ${minimumReps} scored reps per player. ${trainingEligible} training and ${holdoutEligible} holdout players met the rep minimum. The models use the same players with complete inputs.</p><p><strong>Sensor feature.</strong> For each W-drill attempt, find the fastest valid 0.3-second tracking window, then take the median across attempts. The interval resamples the ${holdoutN} holdout players with models held fixed.</p></div>`;
  }

  function setPresent(on) {
    document.body.classList.toggle('is-presenting', on);
    present.setAttribute('aria-pressed', String(on));
    present.querySelector('span').textContent = on ? 'Exit presentation' : 'Present';
  }

  present.addEventListener('click', async () => {
    const on = present.getAttribute('aria-pressed') === 'false';
    setPresent(on);
    if (on && document.documentElement.requestFullscreen) {
      try { await document.documentElement.requestFullscreen(); } catch { /* Presentation layout works inside the window. */ }
    } else if (!on && document.fullscreenElement) {
      await document.exitFullscreen();
    }
  });
  document.addEventListener('fullscreenchange', () => setPresent(Boolean(document.fullscreenElement)));
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && document.body.classList.contains('is-presenting') && !document.fullscreenElement) setPresent(false);
    if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    if (event.target instanceof Element && event.target.closest('input, select, textarea, [contenteditable]')) return;
    const index = ['1', '2', '3', '4'].indexOf(event.key);
    if (index !== -1) location.hash = views[index];
  });
  window.addEventListener('hashchange', navigate);
  navigate();
})();
