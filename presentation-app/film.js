(() => {
  const STEP = .05;
  const DEFAULT_WINDOW = 4;
  const MIN_CONFIDENCE = .5;
  const LINE = ['LT', 'LG', 'C', 'RG', 'RT'];
  const COLORS = ['#72f2bc', '#ffd27e', '#c8a9ff', '#fda4bc', '#89ddfb', '#f4f47d'];
  const clamp = (n, min, max) => Math.max(min, Math.min(max, n));
  const seconds = n => `${n.toFixed(2)} s`;
  const visible = point => point && Number.isFinite(point.x) && Number.isFinite(point.y);
  const safe = value => String(value).replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[char]);
  const manual = point => ({ ...point, source: 'manual', confidence: null });
  const missing = (source, confidence = null) => ({ x: null, y: null, confidence, source });
  const lineFrom = points => Object.fromEntries(LINE.filter(id => visible(points[id])).map(id => [id, points[id]]));

  window.initFilm = () => {
    const host = document.querySelector('#film-content');
    const { FilmGeometry: geometry, FilmTracker: tracker, FilmReport: report, FilmCamera: cameraTracker, FilmMotion: motion } = window;
    if (!geometry || !tracker || !report || !cameraTracker || !motion) {
      host.innerHTML = '<p class="panel loading">Reload the full presentation folder to open Film Lab.</p>';
      return;
    }

    host.innerHTML = `
      <div class="workbench film-bench">
        <section class="panel film-video-panel" aria-labelledby="film-clip-title">
          <div class="panel-heading"><div><h2 id="film-clip-title">Play clip</h2><p id="film-file-name">Video and annotations stay in this browser session.</p></div><div class="film-actions film-clip-actions"><button class="button film-primary" id="film-track" type="button" hidden disabled>Track forward</button><button class="button" id="film-stop" type="button" hidden>Stop tracking</button><label class="button film-file-button" for="film-file"><span id="film-file-action">Choose clip</span><input class="sr-only" id="film-file" type="file" accept="video/*,.mp4,.webm,.mov,.m4v"></label></div></div>
          <div class="film-drop" id="film-drop">
            <svg class="film-drop-icon" viewBox="0 0 64 64" fill="none" aria-hidden="true"><rect x="8" y="14" width="48" height="36" rx="5" stroke="currentColor" stroke-width="2"/><path d="M20 14v36m24-36v36M8 32h12m24 0h12" stroke="currentColor" stroke-width="1.5" opacity=".5"/><path d="m29 25 11 7-11 7V25Z" fill="currentColor"/></svg>
            <strong>Drop an end-zone or broadcast clip here</strong><p>Use a continuous shot in MP4 or WebM. Pause when you have a clear view of the jersey you want to mark.</p>
          </div>
          <div id="film-media" hidden>
            <div id="film-stage" class="film-stage" tabindex="0" role="group" aria-label="Film annotation surface" aria-describedby="film-instruction">
              <video id="film-video" muted playsinline preload="auto" aria-label="Uploaded football film"></video>
              <svg id="film-overlay" aria-hidden="true"></svg>
            </div>
          </div>
          <div id="film-transport" class="film-transport" hidden>
            <button class="button" id="film-play" type="button">Play</button>
            <button class="button" id="film-prev" type="button" aria-label="Back 0.05 seconds">−0.05 s</button>
            <button class="button" id="film-next" type="button" aria-label="Forward 0.05 seconds">+0.05 s</button>
            <label for="film-scrub" class="sr-only">Clip time</label>
            <input id="film-scrub" type="range" min="0" max="1" step="0.01" value="0">
            <output id="film-clock" for="film-scrub">0.00 s</output>
          </div>
          <div id="film-event-bar" class="film-events" hidden>
            <button class="button" id="film-go-snap" type="button">Go to start</button>
            <button class="button" id="film-go-latest" type="button">Last tracked frame</button>
            <button class="button" id="film-next-lost" type="button" hidden>Next missing frame</button>
            <label class="film-check"><input id="film-trails" type="checkbox" checked> Show player trails</label>
          </div>
          <p id="film-message" class="film-message" role="status" hidden></p>
        </section>

        <section class="panel film-controls" aria-labelledby="film-controls-title">
          <div class="panel-heading"><div><h2 id="film-controls-title">Set up tracking</h2><p id="film-step-status">Load a clip to start.</p></div></div>
          <div class="film-controls-body">
            <div class="film-step">
              <h3>Choose camera view</h3>
              <fieldset class="film-modes" id="film-modes"><legend class="sr-only">Camera view</legend>
                <label><input type="radio" name="film-mode" value="endzone" checked><span>End zone</span></label>
                <label><input type="radio" name="film-mode" value="broadcast"><span>Broadcast</span></label>
              </fieldset>
              <p id="film-mode-note"></p>
            </div>
            <div class="film-step">
              <h3>Tag each player once</h3>
              <p>Pause on the frame you want to start from and click the jersey center. For gap tracking, start at the snap.</p>
              <div class="film-actions"><button class="button" id="film-snap" type="button" disabled>Set start here</button><button class="button" id="film-end" type="button" disabled>Set end here</button></div>
              <p id="film-window" class="film-window">Default window is up to 4 seconds.</p>
              <div class="film-actors" id="film-lbs" role="group" aria-label="Linebacker tags"></div>
              <div class="film-actions"><button class="button" id="film-add" type="button" disabled>Add linebacker</button><button class="button" id="film-remove" type="button" hidden>Remove selected</button><button type="button" class="button" id="film-hidden" hidden>Mark selected out of view</button></div>
              <label class="film-label" id="film-label-wrap" hidden>Player label<input type="text" maxlength="18" id="film-label" autocomplete="off"></label>
              <label class="film-check"><input id="film-gap-refs" type="checkbox"> Add offensive line for gap tracking</label>
              <p id="film-gap-note" hidden>Tag LT, LG, C, RG and RT from the offense’s perspective. Gap alignment is available when the references are visible.</p>
              <div class="film-actors" id="film-line" role="group" aria-label="Offensive line tags" hidden></div>
              <p id="film-instruction" class="film-instruction">Open a clip to tag the first player.</p>
            </div>
            <div class="film-step">
              <h3>Follow the play</h3>
              <p>Tracking continues through uncertain frames, leaves those positions blank, and looks for the player again.</p>
              <div class="film-actions"><button class="button" id="film-export" type="button" disabled>Export CSV</button></div>
              <progress id="film-progress" hidden max="1" value="0" aria-label="Film tracking progress"></progress>
            </div>
          </div>
        </section>
      </div>
      <section class="panel film-results" aria-labelledby="film-results-title">
        <div class="panel-heading"><div><h2 id="film-results-title">Player tracks</h2><p id="film-results-note">Image-space movement and tracking coverage.</p></div></div>
        <div id="film-report"></div>
      </section>`;

    const get = id => host.querySelector(`#film-${id}`);
    const video = get('video');
    const analysisVideo = document.createElement('video');
    analysisVideo.preload = 'auto';
    analysisVideo.muted = true;
    const stage = get('stage');
    const overlay = get('overlay');
    const fileInput = get('file');
    const scrub = get('scrub');
    const makeBacker = number => ({ id: `LB${number}`, label: `LB ${number}`, kind: 'lb', color: COLORS[(number - 1) % COLORS.length] });
    let source;
    let fileName = '';
    let loaded = false;
    let snap = null;
    let end = null;
    let frames = [];
    let assignments = {};
    let backers = [makeBacker(1)];
    let nextBacker = 2;
    let active = null;
    let run = null;
    let paint = 0;
    let overlayTime;
    let viewFrames = [];
    let loadDeadline;
    let mode = 'endzone';
    let gapRefs = false;
    const blockers = LINE.map(id => ({ id, label: id, color: '#deebef', kind: 'line' }));
    const actors = () => gapRefs ? [...backers, ...blockers] : backers;
    const taggedActors = () => actors().filter(({ id }) => visible(frames[0]?.points[id]));
    const isUnobserved = point => point && !visible(point);
    const lostAt = frame => backers.find(({ id }) => isUnobserved(frame?.points[id]));
    const dimensions = () => ({ width: video.videoWidth, height: video.videoHeight });
    const last = () => frames.at(-1);
    const endLimit = () => Math.min(end, video.duration - .003);
    const editing = () => loaded && !run && !video.seeking && video.paused;
    const ready = () => loaded && !run && !video.seeking;

    function message(text = '', type = '') {
      const field = get('message');
      field.textContent = text;
      field.hidden = !text;
      field.dataset.type = type;
    }

    function currentIndex() {
      if (snap === null || video.seeking || video.currentTime < snap - .001) return -1;
      const index = Math.round((video.currentTime - snap) / STEP);
      const frame = frames[index];
      return frame && Math.abs(frame.time - video.currentTime) <= STEP * .5001 ? index : -1;
    }

    const onSample = index => index >= 0 && Math.abs(frames[index].time - video.currentTime) < .012;

    function validateLine() {
      if (!gapRefs || !frames.length) return null;
      const line = LINE.map(id => frames[0].points[id]);
      if (line.some(point => !visible(point))) return null;
      const { width, height } = dimensions();
      const dx = (line.at(-1).x - line[0].x) * width;
      const dy = (line.at(-1).y - line[0].y) * height;
      const projected = line.map(point => (point.x * width * dx + point.y * height * dy) / Math.max(1, Math.hypot(dx, dy)));
      return projected.slice(1).every((value, index) => value - projected[index] > 1);
    }

    function assign() {
      if (!frames.length || validateLine() !== true) {
        assignments = {};
        return;
      }
      const { points } = frames[0];
      const defenders = Object.fromEntries(backers.filter(({ id }) => visible(points[id])).map(({ id }) => [id, points[id]]));
      assignments = geometry.assign(lineFrom(points), defenders, dimensions());
    }

    function redrawReport() {
      const hasGaps = Object.keys(assignments).length > 0;
      get('results-title').textContent = hasGaps ? 'Player tracks and gap alignment' : 'Player tracks';
      get('results-note').textContent = hasGaps ? 'Gap offset uses the visible spacing of its two bordering blockers.' : 'Image-space movement and tracking coverage.';
      get('report').innerHTML = report.report({ frames, actors: taggedActors(), assignments, active, dimensions: dimensions(), snap, mode });
    }

    function frameForDisplay(index) {
      if (run) return frames[index];
      return viewFrames[index] ??= motion.smoothFrame(frames, index, dimensions());
    }

    function trailHistory(frame, index) {
      if (!get('trails').checked) return [];
      const history = [];
      const size = dimensions();
      for (let i = Math.max(0, index - Math.ceil(3 / STEP)); i <= index; i++) {
        const sample = frameForDisplay(i);
        if (sample.view.span === frame.view.span) history.push(motion.inView(sample, frame, size));
      }
      return history;
    }

    function paintOverlay(force = false, mediaTime = video.currentTime) {
      if (video.seeking) return;
      const inRange = frames.length && mediaTime >= snap - .0005 && mediaTime <= last().time + STEP * .4;
      const time = inRange ? clamp(mediaTime, snap, last().time) : null;
      if (!force && (overlayTime === time || (overlayTime != null && time != null && Math.abs(overlayTime - time) < .001))) return;
      overlayTime = time;
      if (time === null) {
        overlay.innerHTML = '';
        return;
      }
      const at = Math.round((time - snap) / STEP);
      const sample = frames[at];
      const timeIsSample = Math.abs(sample.time - time) < .0005;
      const index = timeIsSample ? at : Math.floor((time - snap) / STEP);
      const before = frameForDisplay(index);
      const frame = timeIsSample
        ? (video.paused && active ? sample : before)
        : motion.between(before, frameForDisplay(index + 1), time, dimensions());
      overlay.innerHTML = frame ? report.overlay({ frame, history: trailHistory(frame, index), actors: taggedActors(), assignments, active, dimensions: dimensions(), mode }) : '';
    }

    function paintTime(force = false, mediaTime) {
      if (!loaded) return;
      const time = video.currentTime;
      scrub.value = time;
      const relative = snap === null ? '' : ` · ${time >= snap ? '+' : '−'}${seconds(Math.abs(time - snap))} from ${gapRefs ? 'snap' : 'start'}`;
      get('clock').textContent = `${seconds(time)}${relative}`;
      scrub.setAttribute('aria-valuetext', `${seconds(time)}${relative}`);
      paintOverlay(force, mediaTime);
    }

    function controls() {
      const index = currentIndex();
      const frame = frames[index];
      const player = backers.find(({ id }) => id === active);
      const lineReady = validateLine();
      const setup = editing() && (snap === null || (index === 0 && onSample(index) && frames.length === 1));
      const hasPlayer = taggedActors().some(({ kind }) => kind === 'lb');
      const hasCut = last()?.cut && !backers.some(({ id }) => last().points[id]?.source === 'manual');
      const complete = last() && last().time + STEP > endLimit() + 1e-6;
      const canTrack = ready() && hasPlayer && !complete && !hasCut;
      get('file').disabled = Boolean(run);
      get('modes').disabled = Boolean(run);
      get('gap-refs').disabled = Boolean(run);
      get('gap-note').hidden = get('line').hidden = !gapRefs;
      get('mode-note').textContent = mode === 'broadcast' ? 'Follows players through a panning sideline shot.' : 'Follows players from behind the offense or defense.';
      get('file-action').textContent = loaded ? 'Replace clip' : 'Choose clip';
      get('play').disabled = !ready();
      get('play').textContent = video.paused ? 'Play' : 'Pause';
      for (const id of ['prev', 'next', 'snap']) get(id).disabled = !ready();
      get('scrub').disabled = !loaded || Boolean(run);
      get('end').disabled = !ready() || snap === null;
      get('go-snap').disabled = !ready() || snap === null;
      get('go-snap').textContent = gapRefs ? 'Go to snap' : 'Go to start';
      get('go-latest').disabled = !ready() || frames.length < 2;
      get('next-lost').hidden = !frames.some(lostAt);
      get('next-lost').disabled = !ready();
      get('snap').textContent = `${snap === null ? 'Set' : 'Reset'} ${gapRefs ? 'snap' : 'start'} here`;
      get('add').disabled = !setup;
      get('remove').hidden = !player || !setup || backers.length <= 1;
      get('label-wrap').hidden = !player || !editing() || index < 0;
      if (player && document.activeElement !== get('label')) get('label').value = player.label;
      get('track').disabled = !canTrack;
      get('track').hidden = !loaded || Boolean(run);
      get('track').textContent = complete ? 'Tracking complete' : frames.length > 1 ? 'Continue tracking' : 'Track forward';
      get('stop').hidden = !run;
      get('export').disabled = !hasPlayer || Boolean(run);
      get('event-bar').hidden = !loaded;
      get('progress').hidden = !run;
      get('hidden').hidden = !editing() || index <= 0 || !onSample(index) || !active || !visible(frame?.points[active]);
      get('window').textContent = snap === null ? 'Default window is up to 4 seconds.' : `${gapRefs ? 'Snap' : 'Start'} ${seconds(snap)} · End ${seconds(end)}`;
      get('step-status').textContent = run ? `Analyzing ${seconds(last().time - snap)} of film…` : frames.length > 1 ? `${frames.length} sampled frames · ${(last().time - snap).toFixed(1)} s analyzed` : hasPlayer ? 'Ready to track forward.' : loaded ? 'Click the first player to get started.' : 'Load a clip to start.';
      stage.classList.toggle('film-annotating', editing() && (snap === null || Boolean(active && onSample(index))));
      const tags = list => list.map(({ id, label, color }) => {
        const point = frame?.points[id];
        const assigned = assignments[id];
        const hasPoint = visible(point);
        const unobserved = isUnobserved(point);
        return `<button type="button" class="film-tag${hasPoint ? ' film-tagged' : ''}${unobserved ? ' film-tag-review' : ''}" data-film-actor="${id}" style="--tag-color:${color}" aria-pressed="${id === active}"${!loaded || run ? ' disabled' : ''}><span class="film-tag-mark" aria-hidden="true">${unobserved ? '–' : hasPoint ? '✓' : '•'}</span><span><span class="film-tag-label">${safe(label)}</span>${assigned ? ` <small>${assigned.gapId}</small>` : ''}${unobserved ? '<span class="sr-only"> out of view or uncertain</span>' : ''}</span></button>`;
      }).join('');
      const focusActor = document.activeElement?.dataset.filmActor;
      get('line').innerHTML = tags(blockers);
      get('lbs').innerHTML = tags(backers);
      if (focusActor) host.querySelector(`[data-film-actor="${focusActor}"]`)?.focus({ preventScroll: true });
      const current = actors().find(({ id }) => id === active);
      get('instruction').textContent = !loaded ? 'Open a clip to tag the first player.'
        : snap === null ? `Pause and click the jersey center for ${current?.label ?? backers[0].label}.`
        : lineReady === false ? 'Check the blocker order for gap assignments. Player tracking can still run.'
        : index < 0 ? 'Go to the start or a tracked frame to tag players.'
        : !onSample(index) ? 'Select a player tag to jump to the nearest tracked frame.'
        : current ? `Click the jersey center for ${current.label}.${index > 0 && index < frames.length - 1 ? ' Continue tracking to rebuild later frames after a correction.' : ''}`
        : hasPlayer ? 'Start tracking or select another player to tag.'
        : 'Select a player, then click their jersey center.';
    }

    function refresh() {
      viewFrames = [];
      controls();
      paintTime(true);
      redrawReport();
    }

    function load(file) {
      if (!file || run) return;
      if (!file.type.startsWith('video/') && !/\.(mp4|webm|mov|m4v|ogv|mkv|avi)$/i.test(file.name)) {
        message('Choose a video clip to start.', 'error');
        return;
      }
      video.pause();
      if (source) {
        analysisVideo.removeAttribute('src');
        analysisVideo.load();
        URL.revokeObjectURL(source);
      }
      clearTimeout(loadDeadline);
      source = URL.createObjectURL(file);
      fileName = file.name;
      loaded = false;
      snap = end = active = null;
      frames = [];
      assignments = {};
      backers = [makeBacker(1)];
      nextBacker = 2;
      get('media').hidden = get('transport').hidden = true;
      get('drop').hidden = false;
      get('file-name').textContent = fileName;
      message('Reading the clip…');
      refresh();
      video.src = source;
      loadDeadline = setTimeout(() => {
        if (!loaded) message('The clip duration or video frames could not be read. An MP4 with H.264 video or a WebM with a saved duration usually works.', 'error');
      }, 8000);
    }

    function afterLoad() {
      if (loaded || !source || video.readyState < 2 || !video.videoWidth || !Number.isFinite(video.duration) || video.duration <= 0) return;
      loaded = true;
      clearTimeout(loadDeadline);
      const { width, height } = dimensions();
      stage.style.aspectRatio = `${width} / ${height}`;
      stage.style.setProperty('--film-aspect', width / height);
      overlay.setAttribute('viewBox', `0 0 ${width} ${height}`);
      get('drop').hidden = true;
      get('media').hidden = get('transport').hidden = false;
      scrub.max = video.duration;
      get('file-name').textContent = `${fileName} · ${seconds(video.duration)}`;
      message();
      refresh();
    }

    function jumpTime(time) {
      if (!loaded || run) return;
      video.pause();
      video.currentTime = clamp(time, 0, Math.max(0, video.duration - .003));
      paintTime();
    }

    function stepFrame(direction) {
      const index = currentIndex();
      const time = index >= 0 ? frames[index].time : video.currentTime;
      jumpTime(time + direction * STEP);
    }

    function setStart() {
      if (!ready()) return false;
      video.pause();
      if (video.currentTime + STEP > video.duration - .003) {
        message('Choose an earlier frame so the clip has room for at least one tracking step.', 'error');
        return false;
      }
      if (frames.length && Object.keys(frames[0].points).length && !window.confirm('Reset the start and clear the current player tags and tracking?')) return false;
      snap = video.currentTime;
      end = Math.min(video.duration, snap + DEFAULT_WINDOW);
      frames = [{ time: snap, points: {}, view: motion.initialView() }];
      assignments = {};
      active ??= backers[0].id;
      message();
      refresh();
      return true;
    }

    function updateSetup(text) {
      if (snap !== null) {
        frames.length = 1;
        delete frames[0].models;
        assign();
        jumpTime(snap);
      }
      message(text);
      refresh();
    }

    function setEnd() {
      if (!ready() || !last()) return;
      video.pause();
      const time = video.currentTime;
      if (time < snap + STEP - 1e-6 || time < last().time - 1e-6) {
        message('Set the end at least 0.05 s after the start and at or after the latest tracked frame.', 'error');
        return;
      }
      end = time;
      message(`Analysis end set to ${seconds(end)}.`);
      controls();
    }

    function setPoint(point, advance = true) {
      const index = currentIndex();
      if (!editing() || !onSample(index) || !active) return;
      const frame = frames[index];
      if (index !== 0 && !frames[0].points[active]) return;
      const replacedLater = index < frames.length - 1;
      if (replacedLater) frames.length = index + 1;
      frame.points[active] = manual(point);
      (frame.edited ??= new Set()).add(active);
      if (index === 0) {
        assign();
        if (advance) active = actors().find(({ id }) => !frame.points[id])?.id ?? null;
      }
      message(replacedLater ? 'Correction saved. Continue tracking to rebuild later frames.' : index === 0 ? '' : 'Updated the player’s position.');
      refresh();
    }

    function markOutOfView() {
      if (!editing()) return;
      const index = currentIndex();
      if (index <= 0 || !onSample(index) || !active) return;
      const frame = frames[index];
      if (!visible(frame.points[active])) return;
      frame.points[active] = missing('hidden');
      (frame.edited ??= new Set()).add(active);
      frames.length = index + 1;
      message('Position left blank. Tracking will look for the player in later frames.');
      refresh();
    }

    function seekDecoded(time, signal) {
      signal.throwIfAborted();
      const media = analysisVideo;
      const ready = tolerance => !media.seeking && media.readyState >= 2
        && (time === null || Math.abs(media.currentTime - time) < tolerance);
      if (ready(.001)) return Promise.resolve();
      return new Promise((resolve, reject) => {
        const events = ['seeked', 'loadeddata', 'canplay'];
        const done = error => {
          clearTimeout(timer);
          for (const event of events) media.removeEventListener(event, decoded);
          media.removeEventListener('error', failed);
          signal.removeEventListener('abort', abort);
          if (error) reject(error);
          else resolve();
        };
        const decoded = () => {
          if (ready(.015)) done();
        };
        const abort = () => done(signal.reason);
        const failed = () => done(new Error('The next video frame could not be decoded. Try a shorter MP4 or WebM clip.'));
        const timer = setTimeout(failed, 8000);
        signal.addEventListener('abort', abort, { once: true });
        for (const event of events) media.addEventListener(event, decoded);
        media.addEventListener('error', failed, { once: true });
        if (time !== null) media.currentTime = time;
        decoded();
      });
    }

    function ambiguousMatches(matches) {
      const { width, height } = dimensions();
      const collisionRadius = Math.max(2, height * .018);
      const swapMargin = height * .012;
      const distance = (a, b) => Math.hypot((a.x - b.x) * width, (a.y - b.y) * height);
      const tracked = [...matches].filter(([, match]) => match.matched);
      const ambiguous = new Set();
      for (let i = 0; i < tracked.length; i++) {
        for (let j = i + 1; j < tracked.length; j++) {
          const [idA, a] = tracked[i];
          const [idB, b] = tracked[j];
          const exchanged = a.prediction && b.prediction
            && distance(a.prediction, b.prediction) > collisionRadius
            && distance(a, b.prediction) + swapMargin < distance(a, a.prediction)
            && distance(b, a.prediction) + swapMargin < distance(b, b.prediction);
          if (distance(a, b) < collisionRadius || exchanged) {
            ambiguous.add(idA);
            ambiguous.add(idB);
          }
        }
      }
      return ambiguous;
    }

    function initialModels(frame, pixels, roster) {
      const models = new Map(frame.models);
      const previous = frames.at(-2);
      const { width, height } = dimensions();
      for (const { id, kind } of roster) {
        const point = frame.points[id];
        if (point?.source === 'hidden' && frame.edited?.has(id)) {
          const before = previous?.models?.get(id);
          if (before && !frame.cut) models.set(id, tracker.miss(before, pixels, { camera: frame.camera }).tracker);
          else models.delete(id);
        } else if (visible(point) && (!models.has(id) || frame.edited?.has(id))) {
          const options = kind === 'line' && mode === 'endzone' ? { mode, radiusX: .018 * height / width, radiusY: .031 } : { mode };
          models.set(id, models.has(id) ? tracker.correct(models.get(id), pixels, point) : tracker.seed(pixels, point, options));
        }
      }
      frame.models = models;
      frame.edited?.clear();
      return models;
    }

    function advanceTracks(previousPixels, pixels, models, roster, time) {
      const prior = last();
      const exclude = Object.values(prior.points).filter(visible);
      const measuredCamera = cameraTracker.estimate(previousPixels, pixels, { mode, exclude });
      const smallEndZoneShift = mode === 'endzone' && !measuredCamera.cut
        && Math.hypot(measuredCamera.dx * pixels.width, measuredCamera.dy * pixels.height) < 3 * pixels.width / 640
        && Math.abs((measuredCamera.scale ?? 1) - 1) < .012 && Math.abs(measuredCamera.rotation ?? 0) < .006;
      // Small field-match fluctuations can disrupt identity searches from the steadier end-zone angle.
      const camera = smallEndZoneShift ? { ...measuredCamera, dx: 0, dy: 0, scale: 1, rotation: 0 } : measuredCamera;
      const view = motion.advanceView(prior.view, camera, dimensions());
      if (camera.cut) return {
        time, camera, view, cut: true, models: new Map(),
        points: Object.fromEntries(roster.map(({ id }) => [id, missing('cut')])),
      };
      const matches = new Map([...models].map(([id, model]) => [id, tracker.track(model, pixels, { camera })]));
      const ambiguous = ambiguousMatches(matches);
      const updated = new Map();
      const points = Object.fromEntries(roster.map(({ id }) => {
        const match = matches.get(id);
        if (!match) return [id, missing('lost')];
        if (ambiguous.has(id)) {
          // A contested detection should never become part of either player's appearance model.
          updated.set(id, tracker.miss(models.get(id), pixels, { camera }).tracker);
          return [id, missing('lost', match.confidence)];
        }
        updated.set(id, match.tracker);
        const { x, y, confidence, matched, reacquired } = match;
        if (!matched || confidence < MIN_CONFIDENCE) return [id, missing('lost', confidence)];
        return [id, { x, y, confidence, source: reacquired ? 'reacquired' : 'auto' }];
      }));
      return { time, camera, view, models: updated, points };
    }

    async function follow() {
      if (get('track').disabled || !last()) return;
      video.pause();
      run = new AbortController();
      const { signal } = run;
      const roster = taggedActors();
      const finalIndex = Math.floor((endLimit() - snap + 1e-6) / STEP);
      const progress = get('progress');
      progress.max = Math.max(1, finalIndex);
      progress.value = frames.length - 1;
      let cutTime;
      controls();
      message();
      try {
        if (analysisVideo.src !== source) {
          analysisVideo.src = source;
          await seekDecoded(null, signal);
        }
        await seekDecoded(last().time, signal);
        let previousPixels = tracker.createFrame(analysisVideo);
        let models = initialModels(last(), previousPixels, roster);

        for (let index = frames.length; index <= finalIndex; index++) {
          const time = snap + index * STEP;
          await seekDecoded(time, signal);
          const pixels = tracker.createFrame(analysisVideo);
          const frame = advanceTracks(previousPixels, pixels, models, roster, time);
          frames.push(frame);
          previousPixels = pixels;
          models = frame.models;
          progress.value = index;
          get('step-status').textContent = `Analyzing ${seconds(time - snap)} of film…`;
          if (frame.cut) {
            active = roster.find(({ kind }) => kind === 'lb')?.id;
            cutTime = time;
            message(`Possible camera cut at ${seconds(time)}. To continue across the cut, tag the players you can see in the new shot.`, 'review');
            return;
          }
        }
        const missingFrames = frames.filter(lostAt).length;
        const recovered = frames.reduce((total, frame) => total + backers.filter(({ id }) => frame.points[id]?.source === 'reacquired').length, 0);
        const missingSummary = missingFrames === 1 ? 'One frame has a missing player position.' : `${missingFrames} frames have missing player positions.`;
        const recoverySummary = recovered === 1 ? '1 automatic recovery.' : `${recovered} automatic recoveries.`;
        const summary = missingFrames ? ` ${missingSummary} ${recoverySummary}` : ' Play the clip to review the motion.';
        message(`Tracking finished.${summary}`);
      } catch (error) {
        message(signal.aborted ? 'Tracking stopped. Completed frames are available.' : error.message, signal.aborted ? '' : 'error');
      } finally {
        run = null;
        if (cutTime !== undefined && !host.closest('[hidden]')) jumpTime(cutTime);
        refresh();
      }
    }

    function saveCsv() {
      const csv = report.csv({ frames, actors: taggedActors(), assignments, dimensions: dimensions(), snap, fromSnap: gapRefs, mode });
      const link = document.createElement('a');
      link.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
      link.download = `${fileName.replace(/\.[^.]+$/, '').replace(/[^a-z0-9_-]+/gi, '-').slice(0, 72) || 'film'}-tracking.csv`;
      host.append(link);
      link.click();
      link.remove();
      setTimeout(() => URL.revokeObjectURL(link.href), 15000);
    }

    fileInput.addEventListener('change', () => {
      load(fileInput.files[0]);
      fileInput.value = '';
    });
    const panel = host.querySelector('.film-video-panel');
    panel.addEventListener('dragover', event => {
      if (!event.dataTransfer.types.includes('Files')) return;
      event.preventDefault();
      panel.classList.toggle('film-dragging', !run);
    });
    panel.addEventListener('dragleave', event => {
      if (!event.relatedTarget || !panel.contains(event.relatedTarget)) panel.classList.remove('film-dragging');
    });
    panel.addEventListener('drop', event => {
      if (!event.dataTransfer.files.length) return;
      event.preventDefault();
      panel.classList.remove('film-dragging');
      load(event.dataTransfer.files[0]);
    });
    for (const event of ['loadeddata', 'durationchange', 'canplay']) video.addEventListener(event, afterLoad);
    video.addEventListener('error', () => {
      clearTimeout(loadDeadline);
      message('This browser could not read the clip. Try MP4 with H.264 video or a WebM file.', 'error');
      if (run) run.abort();
    });
    video.addEventListener('seeking', () => { if (!run) controls(); });
    video.addEventListener('seeked', () => { if (!run) refresh(); });
    video.addEventListener('ended', controls);
    const frameCallbacks = typeof video.requestVideoFrameCallback === 'function';
    function drawPlayback(_, metadata) {
      if (video.paused) return;
      paintTime(false, metadata?.mediaTime);
      paint = frameCallbacks ? video.requestVideoFrameCallback(drawPlayback) : requestAnimationFrame(drawPlayback);
    }
    video.addEventListener('play', () => { controls(); drawPlayback(); });
    video.addEventListener('pause', () => {
      if (frameCallbacks) video.cancelVideoFrameCallback(paint);
      else cancelAnimationFrame(paint);
      controls();
      paintTime(true);
    });
    get('play').addEventListener('click', () => video.paused ? video.play().catch(() => message('Playback could not start.', 'error')) : video.pause());
    scrub.addEventListener('input', () => jumpTime(Number(scrub.value)));
    get('prev').addEventListener('click', () => stepFrame(-1));
    get('next').addEventListener('click', () => stepFrame(1));
    get('snap').addEventListener('click', setStart);
    get('end').addEventListener('click', setEnd);
    get('go-snap').addEventListener('click', () => jumpTime(snap));
    get('go-latest').addEventListener('click', () => jumpTime(last().time));
    get('next-lost').addEventListener('click', () => {
      const index = currentIndex();
      const next = frames.find((frame, at) => at > index && lostAt(frame)) ?? frames.find(lostAt);
      if (next) {
        active = lostAt(next).id;
        jumpTime(next.time);
        controls();
      }
    });
    get('trails').addEventListener('change', () => paintOverlay(true));
    get('track').addEventListener('click', follow);
    get('stop').addEventListener('click', () => run?.abort());
    get('hidden').addEventListener('click', markOutOfView);
    get('export').addEventListener('click', saveCsv);
    get('modes').addEventListener('change', event => {
      if (run || mode === event.target.value) return;
      mode = event.target.value;
      updateSetup(frames.length > 1 ? 'Camera mode changed. Run tracking again using your start tags.' : '');
    });
    get('gap-refs').addEventListener('change', event => {
      gapRefs = event.target.checked;
      if (!gapRefs && LINE.includes(active)) active = null;
      if (gapRefs && frames[0]) active = actors().find(({ id }) => !frames[0].points[id])?.id ?? active;
      updateSetup(frames.length > 1 ? 'Gap setup changed. Run tracking again using your start tags.' : '');
    });
    for (const id of ['line', 'lbs']) get(id).addEventListener('click', event => {
      const button = event.target.closest('[data-film-actor]');
      if (!button) return;
      if (!video.paused) video.pause();
      active = button.dataset.filmActor;
      const index = currentIndex();
      if (index >= 0 && !onSample(index)) jumpTime(frames[index].time);
      refresh();
    });
    get('add').addEventListener('click', () => {
      const player = makeBacker(nextBacker++);
      backers.push(player);
      active = player.id;
      refresh();
    });
    get('remove').addEventListener('click', () => {
      backers = backers.filter(({ id }) => id !== active);
      if (frames[0]) delete frames[0].points[active];
      active = backers.at(-1)?.id ?? null;
      assign();
      refresh();
    });
    get('label').addEventListener('change', event => {
      const player = backers.find(({ id }) => id === active);
      if (!player) return;
      player.label = event.target.value.trim() || `LB ${player.id.slice(2)}`;
      host.querySelector(`[data-film-actor="${player.id}"] .film-tag-label`).textContent = player.label;
      paintOverlay(true);
      redrawReport();
    });
    stage.addEventListener('click', event => {
      if (!editing() || (snap === null && !setStart()) || !active) return;
      const box = stage.getBoundingClientRect();
      const x = clamp((event.clientX - box.left) / box.width, 0, 1);
      const y = clamp((event.clientY - box.top) / box.height, 0, 1);
      setPoint({ x, y });
    });
    stage.addEventListener('keydown', event => {
      const dirs = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
      const direction = dirs[event.key];
      const point = frames[currentIndex()]?.points[active];
      if (!direction || !editing() || !visible(point)) return;
      event.preventDefault();
      const amount = event.shiftKey ? .002 : .01;
      setPoint({ x: clamp(point.x + amount * direction[0], 0, 1), y: clamp(point.y + amount * direction[1], 0, 1) }, false);
    });
    window.addEventListener('hashchange', () => {
      if (host.closest('[hidden]')) {
        video.pause();
        run?.abort();
      }
    });
    refresh();
  };
})();
