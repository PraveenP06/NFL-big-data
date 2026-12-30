(() => {
  'use strict';

  const mix = (a, b, fraction) => a + (b - a) * fraction;
  const visible = point => point && Number.isFinite(point.x) && Number.isFinite(point.y);
  const trusted = point => visible(point) && point.source !== 'review';
  const aspect = ({ width, height }) => Math.max(1, width - 1) / Math.max(1, height - 1);
  const blank = source => ({ x: null, y: null, source, confidence: null });

  function initialView(segment = 0, span = 0) {
    return { x: 0, y: 0, scale: 1, rotation: 0, segment, span, registered: null };
  }

  function fromWorld(point, view, dimensions) {
    const ratio = aspect(dimensions);
    const x = (point.x - .5) * ratio;
    const y = point.y - .5;
    const cos = Math.cos(view.rotation) * view.scale;
    const sin = Math.sin(view.rotation) * view.scale;
    return { ...point, x: .5 + (cos * x - sin * y) / ratio + view.x, y: .5 + sin * x + cos * y + view.y };
  }

  function toWorld(point, view, dimensions) {
    return fromWorld({ ...point, x: point.x - view.x, y: point.y - view.y }, {
      x: 0, y: 0, scale: 1 / view.scale, rotation: -view.rotation,
    }, dimensions);
  }

  function reproject(point, from, to, dimensions) {
    return fromWorld(toWorld(point, from, dimensions), to, dimensions);
  }

  function advanceView(previous, camera, dimensions) {
    if (camera.cut) return initialView(previous.segment + 1, previous.span + 1);
    const registered = camera.confidence >= .55;
    if (!registered || previous.registered === false) {
      const base = initialView(previous.segment, previous.span + Number(previous.registered !== registered));
      if (!registered) return { ...base, registered };
      previous = base;
    }
    const step = { x: camera.dx, y: camera.dy, scale: camera.scale ?? 1, rotation: camera.rotation ?? 0 };
    const moved = fromWorld({ x: .5 + previous.x, y: .5 + previous.y }, step, dimensions);
    return {
      ...previous, x: moved.x - .5, y: moved.y - .5, scale: previous.scale * step.scale,
      rotation: previous.rotation + step.rotation, registered,
    };
  }

  function inView(frame, target, dimensions) {
    if (frame === target || frame.view === target.view) return frame;
    const points = Object.fromEntries(Object.entries(frame.points).map(([id, point]) => [
      id, visible(point) ? reproject(point, frame.view, target.view, dimensions) : point,
    ]));
    return { ...frame, points };
  }

  function smoothFrame(frames, index, dimensions) {
    const frame = frames[index];
    const older = frames[index - 1];
    const newer = frames[index + 1];
    if (!older || !newer || older.view.span !== frame.view.span || newer.view.span !== frame.view.span) return frame;
    const before = inView(older, frame, dimensions);
    const after = inView(newer, frame, dimensions);
    const fraction = (frame.time - before.time) / (after.time - before.time);
    const { width, height } = dimensions;
    const points = Object.fromEntries(Object.entries(frame.points).map(([id, point]) => {
      const a = before.points[id];
      const b = after.points[id];
      if (point.source !== 'auto' || !trusted(a) || !trusted(b) || b.source === 'reacquired') return [id, point];
      const dx = mix(a.x, b.x, fraction) - point.x;
      const dy = mix(a.y, b.y, fraction) - point.y;
      const error = Math.hypot(dx * width, dy * height);
      const limit = height * .006;
      // Dampen small shake without rounding off a real cut or moving a manual tag.
      if (error > limit * 2) return [id, point];
      const weight = .55 * (1 - error / (2 * limit));
      return [id, { ...point, x: point.x + weight * dx, y: point.y + weight * dy }];
    }));
    return { ...frame, points };
  }

  function between(before, after, time, dimensions) {
    if (time === before.time) return before;
    if (time === after.time) return after;
    if (before.view.segment !== after.view.segment || after.cut) return { ...before, time, points: {} };
    const fraction = (time - before.time) / (after.time - before.time);
    const cameraAligned = before.view.span === after.view.span;
    const view = cameraAligned ? {
      ...before.view,
      x: mix(before.view.x, after.view.x, fraction), y: mix(before.view.y, after.view.y, fraction),
      scale: mix(before.view.scale, after.view.scale, fraction), rotation: mix(before.view.rotation, after.view.rotation, fraction),
    } : after.view;
    const points = Object.fromEntries(Object.keys(before.points).map(id => {
      const a = before.points[id];
      const b = after.points[id];
      if (!trusted(a) || !trusted(b) || b.source === 'reacquired') {
        return [id, blank((!visible(a) ? a : b)?.source === 'hidden' ? 'hidden' : 'lost')];
      }
      const pa = cameraAligned ? toWorld(a, before.view, dimensions) : a;
      const pb = cameraAligned ? toWorld(b, after.view, dimensions) : b;
      const point = { ...a, source: 'auto', x: mix(pa.x, pb.x, fraction), y: mix(pa.y, pb.y, fraction) };
      return [id, cameraAligned ? fromWorld(point, view, dimensions) : point];
    }));
    return { ...before, time, view, points };
  }

  window.FilmMotion = { initialView, advanceView, inView, smoothFrame, between };
})();
