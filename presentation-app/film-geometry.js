(() => {
  'use strict';

  const lineOrder = ['LT', 'LG', 'C', 'RG', 'RT'];
  const gaps = {
    'L-B': ['LT', 'LG'],
    'L-A': ['LG', 'C'],
    'R-A': ['C', 'RG'],
    'R-B': ['RG', 'RT'],
  };

  // The film annotations use normalized source-video coordinates. Calculating in
  // source pixels preserves the correct angle when the source is not square.
  function plane(dimensions) {
    const { width, height } = dimensions || {};
    const sized = Number.isFinite(width) && width > 0 && Number.isFinite(height) && height > 0;
    return {
      width: sized ? width : 1,
      height: sized ? height : 1,
      unit: sized ? 'px' : 'frame',
      minimum: sized ? 1 : 1e-6,
    };
  }

  function validPoint(point) {
    return point && Number.isFinite(point.x) && Number.isFinite(point.y);
  }

  function onImage(point, space) {
    return { x: point.x * space.width, y: point.y * space.height };
  }

  function onVideo(point, space) {
    return { x: point.x / space.width, y: point.y / space.height };
  }

  function lineAxis(line, space) {
    const ordered = lineOrder.map(key => line[key]).filter(validPoint);
    if (ordered.length < 2) return null;
    const start = onImage(ordered[0], space);
    const end = onImage(ordered.at(-1), space);
    const dx = end.x - start.x;
    const dy = end.y - start.y;
    const across = Math.hypot(dx, dy);
    return across <= space.minimum ? null : { x: dx / across, y: dy / across };
  }

  function pair(line, id, space) {
    if (!Object.hasOwn(gaps, id)) return null;
    const blockers = gaps[id];
    const [left, right] = blockers.map(key => line[key]);
    if (!validPoint(left) || !validPoint(right)) return null;
    const start = onImage(left, space);
    const end = onImage(right, space);
    const dx = end.x - start.x;
    const dy = end.y - start.y;
    const separation = Math.hypot(dx, dy);
    if (separation <= space.minimum) return null;
    const center = { x: (start.x + end.x) / 2, y: (start.y + end.y) / 2 };
    return { blockers, start, end, center, dx, dy, separation };
  }

  function lateral(point, center, axis) {
    return (point.x - center.x) * axis.x + (point.y - center.y) * axis.y;
  }

  function assign(line, linebackers, dimensions) {
    const space = plane(dimensions);
    const axis = lineAxis(line, space);
    if (!axis) return {};

    const candidates = Object.keys(gaps).flatMap(id => {
      const window = pair(line, id, space);
      return window ? [{ id, center: window.center }] : [];
    });
    if (!candidates.length) return {};

    const assignments = [];
    for (const [id, point] of Object.entries(linebackers)) {
      if (!validPoint(point)) continue;
      const location = onImage(point, space);
      let closest;
      for (const gap of candidates) {
        const distance = Math.abs(lateral(location, gap.center, axis));
        if (!closest || distance < closest.distance) {
          closest = { gapId: gap.id, point: onVideo(gap.center, space), distance, unit: space.unit };
        }
      }
      assignments.push([id, closest]);
    }
    return Object.fromEntries(assignments);
  }

  function gapWindow(line, gapId, dimensions) {
    const space = plane(dimensions);
    const window = pair(line, gapId, space);
    if (!window) return null;
    const { blockers, start, end, center, dx, dy, separation } = window;
    // A proportional band makes the moving marker segment visible in the overlay.
    // Its thickness has no football or field-distance meaning.
    const dxBand = -dy * .16;
    const dyBand = dx * .16;
    const corners = [
      { x: start.x + dxBand, y: start.y + dyBand },
      { x: end.x + dxBand, y: end.y + dyBand },
      { x: end.x - dxBand, y: end.y - dyBand },
      { x: start.x - dxBand, y: start.y - dyBand },
    ];
    return {
      id: gapId,
      blockers: [...blockers],
      left: onVideo(start, space),
      right: onVideo(end, space),
      center: onVideo(center, space),
      separation,
      unit: space.unit,
      polygon: corners.map(point => onVideo(point, space)),
    };
  }

  function gapOffset(line, gapId, point, dimensions) {
    if (!validPoint(point)) return null;
    const space = plane(dimensions);
    const axis = lineAxis(line, space);
    const window = pair(line, gapId, space);
    if (!axis || !window) return null;
    const width = Math.abs(lateral(window.end, window.start, axis));
    if (width <= space.minimum) return null;
    const displacement = lateral(onImage(point, space), window.center, axis);
    return { offset: displacement / width, distance: Math.abs(displacement), unit: space.unit };
  }

  window.FilmGeometry = { assign, gapWindow, gapOffset };
})();
