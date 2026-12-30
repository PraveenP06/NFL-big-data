(() => {
  'use strict';

  const lineIds = ['LT', 'LG', 'C', 'RG', 'RT'];
  const defaultColors = ['#7df4b7', '#ffce75', '#96d2ff', '#ff9ba8', '#c3acf9'];
  const isNumber = Number.isFinite;
  const escape = value => String(value ?? '').replace(/[&<>"']/g, character => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  })[character]);
  const positive = value => value > 0 ? '+' : '';
  const signed = value => isNumber(value) ? `${positive(value)}${value.toFixed(2)}` : '—';
  const labelOf = actor => actor.label || actor.id;
  const unavailable = new Set(['hidden', 'lost', 'cut']);
  const sourceLabels = {
    hidden: 'Hidden', lost: 'Not located', cut: 'Camera cut', reacquired: 'Reacquired',
    manual: 'Manually tagged', auto: 'Tracked', accepted: 'Accepted', review: 'Review suggested',
  };
  const provenance = point => sourceLabels[point?.source] ?? (visible(point) ? 'Observed' : 'Missing');

  function colorOf(actor, index) {
    if (/^#[a-f\d]{3}([a-f\d]{3})?$/i.test(actor.color)) return actor.color;
    return actor.kind === 'line' ? '#e1e8ef' : defaultColors[index % defaultColors.length];
  }

  function visible(point) {
    return point && !unavailable.has(point.source) && isNumber(point.x) && isNumber(point.y)
      && point.x >= 0 && point.y >= 0 && point.x <= 1 && point.y <= 1;
  }

  function lineAt(frame) {
    return Object.fromEntries(lineIds.filter(id => visible(frame.points?.[id])).map(id => [id, frame.points[id]]));
  }

  function gapAt(frame, actor, assignments, dimensions) {
    const { gapId } = assignments[actor.id] || {};
    if (!gapId || actor.kind !== 'lb') return {};
    const line = lineAt(frame);
    const point = frame.points?.[actor.id];
    const window = globalThis.FilmGeometry.gapWindow(line, gapId, dimensions);
    const offset = visible(point) && window ? globalThis.FilmGeometry.gapOffset(line, gapId, point, dimensions) : null;
    const windowNeedsReview = window?.blockers.some(id => line[id]?.source === 'review');
    const referenceIds = lineIds.filter(id => line[id]);
    const axisNeedsReview = [referenceIds[0], referenceIds.at(-1)].some(id => line[id]?.source === 'review');
    const needsReview = Boolean(point?.source === 'review' || windowNeedsReview || axisNeedsReview);
    return { gapId, window, offset, needsReview, windowNeedsReview };
  }

  function startsNewShot(previous, frame) {
    const oldSegment = previous.view?.segment;
    const segment = frame.view?.segment;
    return frame.cut === true || (isNumber(oldSegment) && isNumber(segment) && oldSegment !== segment);
  }

  function trailSegments(history, actorId, x, y) {
    const segments = [];
    for (let index = 1; index < history.length; index += 1) {
      const previous = history[index - 1];
      const frame = history[index];
      if (startsNewShot(previous, frame)) continue;
      const from = previous.points?.[actorId];
      const to = frame.points?.[actorId];
      if (!visible(from) || !visible(to)) continue;
      const uncertain = from.source === 'review' || to.source === 'review';
      segments.push({ uncertain, path: `M${x(from)} ${y(from)}L${x(to)} ${y(to)}` });
    }
    return segments;
  }

  function overlay({ frame, history = [], actors = [], assignments = {}, active, dimensions }) {
    const { width, height } = dimensions || {};
    if (!frame || !(width > 0 && height > 0)) return '';
    const scale = Math.min(width, height) / 360;
    const radius = 5.5 * scale;
    const x = point => (point.x * width).toFixed(2);
    const y = point => (point.y * height).toFixed(2);
    const label = (text, px, py, color = 'white') => `<text x="${px}" y="${py}" font-family="system-ui,sans-serif" font-size="${11 * scale}" font-weight="700" fill="${color}" stroke="#11221e" stroke-width="${2.7 * scale}" paint-order="stroke" stroke-linejoin="round">${escape(text)}</text>`;
    const past = history.filter(sample => sample.time >= frame.time - 3 && sample.time < frame.time - .0001);
    const trail = [...past, frame].sort((a, b) => a.time - b.time);
    const drawnGaps = new Set();
    const windows = [], paths = [], points = [], summary = [];
    const trackingGaps = Object.values(assignments).some(assignment => assignment?.gapId);
    const evaluated = actors.map((actor, index) => ({ actor, index, gap: gapAt(frame, actor, assignments, dimensions) }));
    // Show the active actor's window color when several linebackers share it.
    const activeFirst = evaluated.findIndex(({ actor }) => actor.id === active);
    const ordered = activeFirst > 0 ? [evaluated[activeFirst], ...evaluated.filter((_, index) => index !== activeFirst)] : evaluated;

    for (const { actor, index, gap } of ordered) {
      const color = colorOf(actor, index);
      const focused = active === actor.id;
      const point = frame.points?.[actor.id];
      if (gap.window && !drawnGaps.has(gap.gapId)) {
        drawnGaps.add(gap.gapId);
        const polygon = gap.window.polygon.map(vertex => `${x(vertex)},${y(vertex)}`).join(' ');
        const { center } = gap.window;
        windows.push(`<polygon points="${polygon}" fill="${color}" fill-opacity=".16" stroke="${color}" stroke-width="${1.75 * scale}"${gap.windowNeedsReview ? ` stroke-dasharray="${4 * scale} ${3 * scale}"` : ''}><title>${escape(gap.gapId)} gap between ${escape(gap.window.blockers.join(' and '))}${gap.windowNeedsReview ? ', review suggested' : ''}</title></polygon>${label(gap.gapId, x(center), Number(y(center)) - 13 * scale, color)}`);
      }
      if (actor.kind !== 'line' || !trackingGaps) {
        for (const { uncertain, path } of trailSegments(trail, actor.id, x, y)) {
          paths.push(`<path d="${path}" stroke="${color}" stroke-width="${(focused ? 2.8 : 2) * scale}" stroke-opacity="${uncertain ? '.55' : '.82'}"${uncertain ? ` stroke-dasharray="${4 * scale} ${3 * scale}"` : ''} fill="none" stroke-linecap="round"/>`);
        }
      }
      if (!visible(point)) {
        if (point && unavailable.has(point.source)) {
          const status = `${labelOf(actor)} · ${provenance(point)}`;
          summary.push(status);
          if (focused) points.push(label(status, 11 * scale, 17 * scale, '#ffd18a'));
        }
        continue;
      }
      const review = point.source === 'review';
      const px = Number(x(point));
      const py = Number(y(point));
      const rightEdge = px > width - 70 * scale;
      const title = `${labelOf(actor)}${gap.gapId ? `, inferred ${gap.gapId} gap` : ''}, ${provenance(point).toLowerCase()}`;
      summary.push(title);
      const outline = review ? '#ffd18a' : focused || point.source === 'reacquired' ? 'white' : color;
      const textX = px + (rightEdge ? -1 : 1) * (radius + 4 * scale);
      points.push(`<g${rightEdge ? ' text-anchor="end"' : ''}><title>${escape(title)}</title><circle cx="${px}" cy="${py}" r="${(actor.kind === 'lb' ? 1 : .76) * radius}" fill="#142c27" fill-opacity=".92" stroke="${outline}" stroke-width="${(focused ? 2.3 : 1.6) * scale}"${review ? ` stroke-dasharray="${3 * scale} ${2 * scale}"` : ''}/>${label(`${labelOf(actor)}${review ? ' ?' : ''}`, textX, Math.max(12 * scale, py - radius - 2 * scale), color)}</g>`);
    }
    return `<desc>${escape(summary.join('. '))}</desc><g pointer-events="none">${windows.join('')}${paths.join('')}${points.join('')}</g>`;
  }

  function installStyles() {
    if (typeof document === 'undefined' || document.getElementById('film-report-styles')) return;
    const style = document.createElement('style');
    style.id = 'film-report-styles';
    style.textContent = `
      .film-report-content { display: grid; gap: 12px; padding: 0 18px 16px; }
      .film-report-figure { margin: 0; }
      .film-report-chart { display: block; width: 100%; height: auto; overflow: hidden; border-radius: 9px; }
      .film-report-legend { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 14px; margin: 8px 0 0; }
      .film-report-key { display: inline-flex; align-items: center; gap: 5px; }
      .film-report-key-dot { border: 1px solid #254137; width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
      .film-report-caption { color: var(--muted, #536561); font-size: 12px; line-height: 1.4; margin: 0; }
      .film-report-split-heading { font-size: 15px; margin: 0; }
      .film-report-table { overflow-x: auto; border: 1px solid var(--line, #dce6e2); border-radius: 9px; }
      .film-report-table table { border-collapse: collapse; width: 100%; text-align: left; white-space: nowrap; }
      .film-report-table th, .film-report-table td { padding: 8px 9px; border-bottom: 1px solid var(--line, #dce6e2); font-size: 12px; font-variant-numeric: tabular-nums; }
      .film-report-table thead th { background: #eaf3ef; color: #36574b; }
      .film-report-table tbody tr:last-child :is(th, td) { border-bottom: 0; }
      .film-report-table tbody tr[data-active] { background: #eff8f3; }
      @media (max-width: 600px) { .film-report-content { padding-inline: 12px; } .film-report-chart text { font-size: 19px; } }
    `;
    document.head.append(style);
  }

  function sortedFrames(frames) {
    return frames.filter(frame => isNumber(frame.time)).slice().sort((a, b) => a.time - b.time);
  }

  function motionReport(samples, targets, actors, active, dimensions, partial) {
    const width = 710, height = 285;
    const aspect = dimensions?.width > 0 && dimensions?.height > 0 ? dimensions.width / dimensions.height : 16 / 9;
    const plotWidth = Math.min(624, 218 * aspect);
    const plotHeight = Math.min(218, 624 / aspect);
    const left = (width - plotWidth) / 2;
    const top = 31 + (218 - plotHeight) / 2;
    const x = point => (left + point.x * plotWidth).toFixed(2);
    const y = point => (top + point.y * plotHeight).toFixed(2);
    const bottom = top + plotHeight;
    const ticks = [0, .5, 1];
    const grid = ticks.map(value => `<path d="M${x({ x: value })} ${top}V${bottom}M${left} ${y({ y: value })}H${left + plotWidth}" stroke="#597e72" stroke-opacity=".55"/><text x="${x({ x: value })}" y="${bottom + 18}" text-anchor="${value === 0 ? 'start' : value === 1 ? 'end' : 'middle'}">${value * 100}%</text><text x="${left - 8}" y="${Number(y({ y: value })) + 4}" text-anchor="end">${value * 100}%</text>`).join('');
    const points = targets.map(actor => {
      const color = colorOf(actor, actors.indexOf(actor));
      const observed = samples.map(frame => frame.points?.[actor.id]).filter(visible);
      const last = samples.at(-1)?.points?.[actor.id];
      return { actor, color, observed, last, reacquired: observed.filter(point => point.source === 'reacquired').length };
    });
    const curves = points.map(({ actor, color, observed }) => {
      const focused = active === actor.id;
      const path = trailSegments(samples, actor.id, x, y).map(segment => `<path d="${segment.path}" fill="none" stroke="${color}" stroke-width="${focused ? 3.3 : 2.3}" stroke-linecap="round"${segment.uncertain ? ' stroke-dasharray="4 3" opacity=".68"' : ''}/>`).join('');
      const endpoints = [observed[0], observed.at(-1)].filter((point, index, all) => point && (index === 0 || point !== all[0]));
      return `${path}${endpoints.map((point, index) => `<circle cx="${x(point)}" cy="${y(point)}" r="${index === 0 ? 3.5 : 4.3}" fill="${index === 0 ? '#142c27' : color}" stroke="${color}" stroke-width="1.6"><title>${escape(labelOf(actor))} · ${index === 0 ? 'First recorded position' : 'Last recorded position'}</title></circle>`).join('')}`;
    }).join('');
    const legend = points.map(({ actor, color }) => `<span class="film-report-key"><i class="film-report-key-dot" style="background:${color}" aria-hidden="true"></i>${escape(labelOf(actor))}</span>`).join('');
    const rows = points.map(({ actor, observed, last, reacquired }) => {
      const status = provenance(last);
      const lastObserved = observed.at(-1);
      const position = lastObserved ? `${(lastObserved.x * 100).toFixed(1)}%, ${(lastObserved.y * 100).toFixed(1)}%` : '—';
      return `<tr${actor.id === active ? ' data-active' : ''}><th scope="row">${escape(labelOf(actor))}</th><td>${observed.length}/${samples.length}</td><td>${samples.length - observed.length}</td><td>${reacquired}</td><td>${position}</td><td>${escape(status)}</td></tr>`;
    }).join('');
    return `<div class="film-report-content">${partial ? '<h3 class="film-report-split-heading">Players without an assigned gap</h3>' : ''}
      <figure class="film-report-figure">
        <svg class="film-report-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="Visible player paths in normalized video coordinates. Paths break at missing observations."><rect width="${width}" height="${height}" fill="#142c27"/><g fill="#d1e4dd" font-family="system-ui,sans-serif" font-size="12"><text x="18" y="19" font-weight="700">Movement in the video frame</text><rect x="${left}" y="${top}" width="${plotWidth}" height="${plotHeight}" fill="#1b392f" stroke="#597e72"/>${grid}</g>${curves}</svg>
        <figcaption class="film-report-caption film-report-legend">${legend}<span>Open dot marks the first observed position</span></figcaption>
      </figure>
      <p class="film-report-caption">Coordinates are percentages of the frame from the top left. Camera movement is included. Trails break at missing positions and camera cuts.</p>
      <div class="film-report-table"><table aria-label="Observed and missing player positions"><thead><tr><th scope="col">Player</th><th scope="col">Observed frames</th><th scope="col">Missing</th><th scope="col">Reacquired</th><th scope="col">Last observed x, y</th><th scope="col">Latest sample</th></tr></thead><tbody>${rows}</tbody></table></div>
    </div>`;
  }

  function gapReport(samples, linebackers, actors, assignments, active, dimensions, snap) {
    const series = linebackers.map(actor => ({
      actor,
      color: colorOf(actor, actors.indexOf(actor)),
      data: samples.map((frame, index) => {
        const gap = gapAt(frame, actor, assignments, dimensions);
        return { time: frame.time, offset: gap.offset?.offset, review: gap.needsReview, breakBefore: index > 0 && startsNewShot(samples[index - 1], frame) };
      }),
    }));
    const measured = series.flatMap(({ data }) => data.filter(sample => isNumber(sample.offset)));
    if (!measured.length) return '<p class="film-report-caption">The linebacker and both bordering blockers must be visible in the same frame to measure lateral offset.</p>';

    const width = 710, height = 248, left = 52, right = 686, top = 33, bottom = 201;
    const start = isNumber(snap) ? snap : samples[0].time;
    const elapsed = samples.at(-1).time - start;
    const duration = Math.max(.1, elapsed);
    const extent = Math.max(.5, Math.ceil(Math.max(...measured.map(sample => Math.abs(sample.offset))) * 2) / 2);
    const x = time => left + (right - left) * (time - start) / duration;
    const y = offset => bottom - (bottom - top) * (offset + extent) / (2 * extent);
    const detail = `Signed lateral offset from each linebacker’s assigned gap center. Positive indicates the offense’s right. Dashed marks need review.`;
    const grid = [-extent, 0, extent].map(value => `<path d="M${left} ${y(value)}H${right}" stroke="${value ? '#35584c' : '#a4cbbd'}"${value ? '' : ' stroke-dasharray="4 4"'}/><text x="${left - 6}" y="${y(value) + 4}" text-anchor="end">${value ? `${positive(value)}${value}` : '0'}</text>`).join('');
    const ticks = (elapsed > 0 ? [0, elapsed / 2, elapsed] : [0]).map(value => `<path d="M${x(start + value)} ${top}V${bottom}" stroke="#35584c"/><text x="${x(start + value)}" y="${bottom + 18}" text-anchor="middle">${value.toFixed(2)}</text>`).join('');
    const curves = series.map(({ actor, color, data }) => {
      const stroke = active === actor.id ? 3.4 : 2.3;
      const pieces = [];
      for (const [index, sample] of data.entries()) {
        if (!isNumber(sample.offset)) continue;
        const previous = data[index - 1];
        if (!sample.breakBefore && isNumber(previous?.offset)) {
          const review = previous.review || sample.review;
          pieces.push(`<path d="M${x(previous.time)} ${y(previous.offset)}L${x(sample.time)} ${y(sample.offset)}" fill="none" stroke="${color}" stroke-width="${stroke}" stroke-linecap="round"${review ? ' stroke-dasharray="5 4" opacity=".75"' : ''}/>`);
        }
        pieces.push(`<circle cx="${x(sample.time)}" cy="${y(sample.offset)}" r="${sample.review ? 3.4 : 2.3}" fill="${sample.review ? '#142c27' : color}" stroke="${color}"><title>${escape(labelOf(actor))} · ${(sample.time - start).toFixed(2)} s · ${signed(sample.offset)} gap widths${sample.review ? ' · Review' : ''}</title></circle>`);
      }
      return pieces.join('');
    }).join('');
    const legend = series.map(({ actor, color }) => `<span class="film-report-key"><i class="film-report-key-dot" style="background:${color}" aria-hidden="true"></i>${escape(labelOf(actor))} · ${escape(assignments[actor.id].gapId)}</span>`).join('');
    const rows = series.map(({ actor, data }) => {
      const usable = data.filter(sample => isNumber(sample.offset) && !sample.review);
      const nReview = data.filter(sample => isNumber(sample.offset) && sample.review).length;
      const first = data[0]?.review ? null : data[0]?.offset;
      const recent = usable.at(-1)?.offset;
      const closest = usable.reduce((best, sample) => best === null || Math.abs(sample.offset) < Math.abs(best) ? sample.offset : best, null);
      return `<tr${actor.id === active ? ' data-active' : ''}><th scope="row">${escape(labelOf(actor))}</th><td>${escape(assignments[actor.id].gapId)}</td><td>${signed(first)}</td><td>${signed(recent)}</td><td>${signed(closest)}</td><td>${usable.length}/${data.length}</td><td>${nReview}</td></tr>`;
    }).join('');
    return `<div class="film-report-content">
      <figure class="film-report-figure">
        <svg class="film-report-chart" viewBox="0 0 ${width} ${height}" role="img" aria-label="${escape(detail)}"><rect width="${width}" height="${height}" fill="#142c27"/><g fill="#d1e4dd" font-family="system-ui,sans-serif" font-size="12"><text x="${left}" y="19" font-weight="700">Lateral offset (gap widths)</text>${grid}${ticks}<text x="${(left + right) / 2}" y="239" text-anchor="middle">Seconds from snap</text></g>${curves}</svg>
        <figcaption class="film-report-caption film-report-legend">${legend}<span>Dashed segments need review</span></figcaption>
      </figure>
      <p class="film-report-caption">Offset uses the visible spacing between the two gap blockers. Positive is toward the offense’s right. Zero aligns with the gap center laterally.</p>
      <div class="film-report-table"><table aria-label="Linebacker gap offsets in projected gap widths"><thead><tr><th scope="col">Linebacker</th><th scope="col">Inferred gap</th><th scope="col">At snap</th><th scope="col">Last usable</th><th scope="col">Closest laterally</th><th scope="col">Usable frames</th><th scope="col">Review</th></tr></thead><tbody>${rows}</tbody></table></div>
    </div>`;
  }

  function report({ frames = [], actors = [], assignments = {}, active, dimensions, snap }) {
    installStyles();
    const samples = sortedFrames(frames);
    const marked = actors.filter(actor => samples.some(frame => visible(frame.points?.[actor.id])));
    if (!marked.length) return '<p class="film-report-caption">Mark a player in the video to see their tracked movement.</p>';
    const linebackers = marked.filter(actor => actor.kind === 'lb' && assignments[actor.id]?.gapId);
    const otherTargets = marked.filter(actor => !linebackers.includes(actor) && (!linebackers.length || actor.kind !== 'line'));
    const gap = linebackers.length ? gapReport(samples, linebackers, actors, assignments, active, dimensions, snap) : '';
    const motion = otherTargets.length ? motionReport(samples, otherTargets, actors, active, dimensions, Boolean(gap)) : '';
    return gap + motion;
  }

  function csvCell(value) {
    if (isNumber(value)) return String(value);
    if (value == null) return '';
    let text = String(value);
    if (/^\s*[=+\-@]|^[\t\r\n]/.test(text)) text = `'${text}`;
    return /[",\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
  }

  function round(value, digits = 4) {
    return isNumber(value) ? Number(value.toFixed(digits)) : null;
  }

  function csv({ frames = [], actors = [], assignments = {}, dimensions = {}, snap, fromSnap = true }) {
    const samples = sortedFrames(frames);
    const start = isNumber(snap) ? snap : samples[0]?.time;
    const rows = [['video_time_s', 'seconds_from_snap', 'actor_id', 'actor_label', 'role', 'source', 'confidence', 'x_norm', 'y_norm', 'x_px', 'y_px', 'inferred_gap', 'left_blocker', 'right_blocker', 'gap_center_x_px', 'gap_center_y_px', 'lateral_offset_gap_widths', 'absolute_lateral_offset_px', 'gap_sample_status', 'seconds_from_start']];
    for (const frame of samples) {
      for (const actor of actors) {
        const point = frame.points?.[actor.id];
        const marked = visible(point);
        const gap = gapAt(frame, actor, assignments, dimensions);
        const { window, offset } = gap;
        const x = marked ? point.x : null;
        const y = marked ? point.y : null;
        const elapsed = round(frame.time - start);
        rows.push([
          round(frame.time), fromSnap ? elapsed : null, actor.id, labelOf(actor), actor.kind,
          point?.source ?? 'missing', round(point?.confidence),
          round(x, 6), round(y, 6), marked ? round(x * dimensions.width, 2) : null,
          marked ? round(y * dimensions.height, 2) : null,
          gap.gapId, window?.blockers[0], window?.blockers[1],
          window ? round(window.center.x * dimensions.width, 2) : null,
          window ? round(window.center.y * dimensions.height, 2) : null,
          round(offset?.offset), offset?.unit === 'px' ? round(offset.distance, 2) : null,
          actor.kind === 'lb' && gap.gapId ? (offset ? (gap.needsReview ? 'review' : 'usable') : 'unavailable') : null, elapsed,
        ]);
      }
    }
    return rows.map(row => row.map(csvCell).join(',')).join('\r\n') + '\r\n';
  }

  globalThis.FilmReport = { overlay, report, csv };
})();
