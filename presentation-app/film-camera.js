(() => {
  'use strict';

  const thumbnailCache = new WeakMap();
  const thumbnailSize = 256;
  const patch = [];
  for (let y = -4; y <= 4; y += 2) {
    for (let x = -4; x <= 4; x += 2) patch.push([x, y]);
  }

  const uncertain = cut => ({ dx: 0, dy: 0, confidence: 0, cut });
  const clamp = (number, low, high) => Math.min(high, Math.max(low, number));

  function thumbnail(frame) {
    if (thumbnailCache.has(frame)) return thumbnailCache.get(frame);
    const ratio = Math.min(1, thumbnailSize / Math.max(frame.width, frame.height));
    const width = Math.round(frame.width * ratio);
    const height = Math.round(frame.height * ratio);
    const result = {
      width, height,
      light: new Uint8Array(width * height),
      red: new Int16Array(width * height),
      blue: new Int16Array(width * height),
    };
    const bins = (count, sourceCount) => Array.from({ length: count }, (_, i) => {
      const start = i * sourceCount / count;
      const end = (i + 1) * sourceCount / count;
      return Array.from({ length: Math.ceil(end) - Math.floor(start) }, (_, k) => {
        const position = Math.floor(start) + k;
        return { position, weight: (Math.min(end, position + 1) - Math.max(start, position)) / (end - start) };
      });
    });
    const columns = bins(width, frame.width);
    const rows = bins(height, frame.height);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        let light = 0, red = 0, blue = 0;
        for (const row of rows[y]) {
          for (const column of columns[x]) {
            const index = row.position * frame.width + column.position;
            const weight = row.weight * column.weight;
            light += frame.light[index] * weight;
            red += frame.red[index] * weight;
            blue += frame.blue[index] * weight;
          }
        }
        const index = y * width + x;
        result.light[index] = Math.round(light);
        result.red[index] = Math.round(red);
        result.blue[index] = Math.round(blue);
      }
    }
    thumbnailCache.set(frame, result);
    return result;
  }

  function keypointScore(frame, x, y) {
    const { width, light, red, blue } = frame;
    let xx = 0, yy = 0, xy = 0, green = 0;
    for (let row = -2; row <= 2; row += 2) {
      for (let column = -2; column <= 2; column += 2) {
        const center = (y + row) * width + x + column;
        const dx = light[center + 1] - light[center - 1];
        const dy = light[center + width] - light[center - width];
        xx += dx * dx;
        yy += dy * dy;
        xy += dx * dy;
        if (red[center] < -9 && blue[center] < -9) green++;
      }
    }
    // Prefer a pattern that changes in both directions, with some turf around it.
    return (xx * yy - xy * xy) / (1 + xx + yy) * (.52 + green * .095);
  }

  function landmarks(frame, exclude) {
    const { width, height } = frame;
    const points = [];
    const horizontal = Math.max(5, Math.round(width * .05));
    const vertical = Math.max(5, Math.round(height * .1));
    const columns = 6;
    const rows = 4;
    const cellWidth = (width - 2 * horizontal) / columns;
    const cellHeight = (height - 2 * vertical) / rows;
    const actorRadius = Math.max(4, height * .047);
    const actors = exclude.filter(point => Number.isFinite(point?.x) && Number.isFinite(point?.y))
      .map(point => ({ x: point.x * width, y: point.y * height }));
    for (let row = 0; row < rows; row++) {
      const top = Math.round(vertical + row * cellHeight);
      const bottom = Math.round(top + cellHeight);
      for (let column = 0; column < columns; column++) {
        const left = Math.round(horizontal + column * cellWidth);
        const right = Math.round(left + cellWidth);
        let best = null;
        for (let y = top; y < bottom; y += 2) {
          for (let x = left; x < right; x += 2) {
            if (actors.some(actor => Math.abs(actor.x - x) < actorRadius && Math.abs(actor.y - y) < actorRadius * 1.45)) continue;
            const score = keypointScore(frame, x, y);
            if (score > (best?.score ?? 80)) best = { x, y, score, id: points.length };
          }
        }
        if (best) points.push(best);
      }
    }
    return points;
  }

  function lightingChange(before, after) {
    const samples = [];
    for (let y = 9; y < before.height - 9; y += 11) {
      for (let x = 9; x < before.width - 9; x += 13) {
        const i = y * before.width + x;
        if (before.red[i] < -12 && after.red[i] < -12 && before.blue[i] < -12 && after.blue[i] < -12) {
          samples.push(after.light[i] - before.light[i]);
        }
      }
    }
    if (samples.length < 24) return 0;
    samples.sort((a, b) => a - b);
    const middle = samples[Math.floor(samples.length / 2)];
    return Math.abs(middle) >= 4 ? clamp(middle, -23, 23) : 0;
  }

  function findMatches(point, before, after, limitX, limitY, lightShift, stride) {
    const { width, height } = before;
    const samples = patch.map(([x, y]) => {
      const offset = y * width + x;
      const index = point.y * width + point.x + offset;
      return { offset, light: before.light[index], red: before.red[index], blue: before.blue[index] };
    });
    const left = Math.max(4, point.x - limitX);
    const right = Math.min(width - 5, point.x + limitX);
    const top = Math.max(4, point.y - limitY);
    const bottom = Math.min(height - 5, point.y + limitY);

    function cost(x, y) {
      const center = y * width + x;
      let error = 0;
      for (const sample of samples) {
        const next = center + sample.offset;
        error += Math.abs(after.light[next] - sample.light - lightShift) + .28 * (
          Math.abs(after.red[next] - sample.red) + Math.abs(after.blue[next] - sample.blue)
        );
      }
      return error / samples.length;
    }

    const coarse = [{ x: point.x, y: point.y, error: cost(point.x, point.y) }];
    for (let y = top; y <= bottom; y += stride) {
      for (let x = left; x <= right; x += stride) {
        const error = cost(x, y);
        if (error <= 27) coarse.push({ x, y, error });
      }
    }
    coarse.sort((a, b) => a.error - b.error);
    const centers = [];
    for (const candidate of coarse) {
      if (centers.length === 4) break;
      if (centers.every(center => Math.max(Math.abs(center.x - candidate.x), Math.abs(center.y - candidate.y)) >= 5)) {
        centers.push(candidate);
      }
    }
    const refined = centers.map(center => {
      let best = center;
      for (let y = Math.max(top, center.y - 2); y <= Math.min(bottom, center.y + 2); y++) {
        for (let x = Math.max(left, center.x - 2); x <= Math.min(right, center.x + 2); x++) {
          const error = cost(x, y);
          if (error < best.error) best = { x, y, error };
        }
      }
      return best;
    }).sort((a, b) => a.error - b.error);
    const best = refined[0].error;
    const subpixel = (leftCost, centerCost, rightCost) => {
      const curvature = leftCost + rightCost - 2 * centerCost;
      return curvature > 1e-6 ? clamp((leftCost - rightCost) / (2 * curvature), -.47, .47) : 0;
    };
    return refined.filter(candidate => candidate.error <= 17 && candidate.error <= best + 4.5)
      .map(({ x, y, error }) => ({
        id: point.id, x: point.x, y: point.y,
        dx: x - point.x + (x > left && x < right ? subpixel(cost(x - 1, y), error, cost(x + 1, y)) : 0),
        dy: y - point.y + (y > top && y < bottom ? subpixel(cost(x, y - 1), error, cost(x, y + 1)) : 0),
        weight: Math.max(.18, 1 - error / 21) * (best + 5) / (error + 5),
      }));
  }

  function modelsFor(matches, width, height, mode) {
    const models = [];
    const seen = new Set();
    const add = (anchor, a, b) => {
      const x = anchor.dx - a * anchor.x + b * anchor.y;
      const y = anchor.dy - b * anchor.x - a * anchor.y;
      const key = `${Math.round(x * 2)}:${Math.round(y * 2)}:${Math.round(a * 300)}:${Math.round(b * 300)}`;
      if (seen.has(key)) return;
      seen.add(key);
      models.push({ a, b, x, y });
    };
    for (const point of matches) add(point, 0, 0);
    const spread = (.24 * Math.max(width, height)) ** 2;
    for (let i = 0; i < matches.length; i++) {
      const left = matches[i];
      for (let j = i + 1; j < matches.length; j++) {
        const right = matches[j];
        if (left.id === right.id) continue;
        const x = right.x - left.x;
        const y = right.y - left.y;
        const squared = x * x + y * y;
        if (squared < spread) continue;
        const dx = right.dx - left.dx;
        const dy = right.dy - left.dy;
        const a = (x * dx + y * dy) / squared;
        const b = (x * dy - y * dx) / squared;
        if (Math.abs(a) > (mode === 'broadcast' ? .12 : .055) || Math.abs(b) > .058 || Math.abs(a) + Math.abs(b) < .008) continue;
        add(left, a, b);
      }
    }
    return models;
  }

  function consensus(matches, landmarkCount, model, scores, picked) {
    scores.fill(0);
    picked.fill(-1);
    const { x, y, a, b } = model;
    for (let i = 0; i < matches.length; i++) {
      const point = matches[i];
      const dx = point.dx - x - a * point.x + b * point.y;
      const dy = point.dy - y - b * point.x - a * point.y;
      const error = dx * dx + dy * dy;
      if (error > 5.4) continue;
      const merit = point.weight / (1 + .24 * error);
      if (merit > scores[point.id]) {
        scores[point.id] = merit;
        picked[point.id] = i;
      }
    }
    let score = 0, count = 0, left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity;
    for (let i = 0; i < landmarkCount; i++) {
      if (picked[i] < 0) continue;
      const point = matches[picked[i]];
      score += scores[i];
      count++;
      left = Math.min(left, point.x);
      right = Math.max(right, point.x);
      top = Math.min(top, point.y);
      bottom = Math.max(bottom, point.y);
    }
    return { score, count, width: right - left, height: bottom - top };
  }

  function refine(matches, picked, scores, similarity) {
    const inliers = [];
    let total = 0, x = 0, y = 0, dx = 0, dy = 0;
    for (let i = 0; i < picked.length; i++) {
      if (picked[i] < 0) continue;
      const point = matches[picked[i]];
      const weight = scores[i];
      total += weight;
      x += point.x * weight;
      y += point.y * weight;
      dx += point.dx * weight;
      dy += point.dy * weight;
      inliers.push({ ...point, weight });
    }
    x /= total;
    y /= total;
    dx /= total;
    dy /= total;
    let a = 0, b = 0, spread = 0;
    if (similarity) {
      for (const point of inliers) {
        const left = point.x - x;
        const top = point.y - y;
        a += point.weight * (left * (point.dx - dx) + top * (point.dy - dy));
        b += point.weight * (left * (point.dy - dy) - top * (point.dx - dx));
        spread += point.weight * (left ** 2 + top ** 2);
      }
      a /= spread;
      b /= spread;
    }
    return { a, b, x: dx - a * x + b * y, y: dy - b * x - a * y };
  }

  function vote(rawMatches, points, before, mode) {
    const { width, height } = before;
    const centerX = (width - 1) / 2;
    const centerY = (height - 1) / 2;
    const matches = rawMatches.map(point => ({ ...point, x: point.x - centerX, y: point.y - centerY }));
    const picked = new Int16Array(points.length);
    const scores = new Float32Array(points.length);
    const accepted = [];
    for (const model of modelsFor(matches, width, height, mode)) {
      const fit = consensus(matches, points.length, model, scores, picked);
      const similarity = Boolean(model.a || model.b);
      if (fit.count < Math.max(similarity ? 6 : 4, points.length * (similarity ? .34 : .3)) || fit.score < 2.4) continue;
      if (fit.width < width * (similarity ? .4 : .2) || fit.height < height * (similarity ? .3 : .18)) continue;
      const priority = similarity ? (fit.score - .32) / 1.1 : fit.score;
      accepted.push({ ...model, priority, similarity });
    }
    accepted.sort((a, b) => b.priority - a.priority);
    const primary = accepted[0];
    if (!primary) return [];
    const rivals = [
      accepted.find(candidate => Math.hypot(candidate.x - primary.x, candidate.y - primary.y) > 4.5),
      accepted.find(candidate => candidate.similarity !== primary.similarity),
    ].filter(candidate => candidate && candidate.priority >= primary.priority * .7);
    return [...new Set([primary, ...rivals])].flatMap(model => {
      consensus(matches, points.length, model, scores, picked);
      const fitted = refine(matches, picked, scores, model.similarity);
      if (Math.abs(fitted.a) > .13 || Math.abs(fitted.b) > .062) return [];
      const fit = consensus(matches, points.length, fitted, scores, picked);
      if (fit.count < 4) return [];
      let squared = 0, weight = 0;
      for (let i = 0; i < picked.length; i++) {
        if (picked[i] < 0) continue;
        const point = matches[picked[i]];
        const dx = point.dx - fitted.x - fitted.a * point.x + fitted.b * point.y;
        const dy = point.dy - fitted.y - fitted.b * point.x - fitted.a * point.y;
        squared += scores[i] * (dx ** 2 + dy ** 2);
        weight += scores[i];
      }
      const stationary = !model.similarity && Math.hypot(fitted.x, fitted.y) < .48;
      return [{
        dx: stationary ? 0 : fitted.x / (width - 1),
        dy: stationary ? 0 : fitted.y / (height - 1),
        confidence: Math.min(1, .33 + .45 * (fit.count / points.length) + .22 * (fit.score / fit.count)),
        scale: Math.hypot(1 + fitted.a, fitted.b), rotation: Math.atan2(fitted.b, 1 + fitted.a),
        residual: Math.sqrt(squared / weight), cut: false, priority: model.priority,
      }];
    });
  }

  function looksLikeCut(before, after, matchCount, pointCount) {
    const { width, height } = before;
    let differences = 0, samples = 0;
    for (let y = 7; y < height - 7; y += 7) {
      for (let x = 7; x < width - 7; x += 7) {
        const i = y * width + x;
        if (Math.abs(after.light[i] - before.light[i]) + .55 * (
          Math.abs(after.red[i] - before.red[i]) + Math.abs(after.blue[i] - before.blue[i])
        ) > 45) differences++;
        samples++;
      }
    }
    // Broad color and brightness change is stronger evidence of a cut than an
    // empty field, repeated yard markings, or a player-dominated frame alone.
    return samples > 0 && (differences / samples > .65 || (
      differences / samples > .34 && pointCount >= 8 && matchCount < pointCount * .22
    ));
  }

  function project(point, motion, dimensions) {
    const aspect = Math.max(1, dimensions.width - 1) / Math.max(1, dimensions.height - 1);
    const x = (point.x - .5) * aspect;
    const y = point.y - .5;
    const scale = motion.scale ?? 1;
    const a = scale * Math.cos(motion.rotation ?? 0);
    const b = scale * Math.sin(motion.rotation ?? 0);
    return { ...point, x: .5 + (a * x - b * y) / aspect + motion.dx, y: .5 + b * x + a * y + motion.dy };
  }

  function alignmentGain(before, after, motion, lightShift) {
    if (!motion.dx && !motion.dy && motion.scale === 1 && !motion.rotation) return 0;
    // Check the model away from its fitted landmark patches before moving a trail.
    const { width, height } = before;
    const a = motion.scale * Math.cos(motion.rotation);
    const b = motion.scale * Math.sin(motion.rotation);
    const cx = (width - 1) / 2;
    const cy = (height - 1) / 2;
    const tx = cx + motion.dx * (width - 1);
    const ty = cy + motion.dy * (height - 1);
    let change = 0, samples = 0;
    const cost = (i, light, red, blue) => Math.min(55, Math.abs(light - before.light[i] - lightShift) + .28 * (
      Math.abs(red - before.red[i]) + Math.abs(blue - before.blue[i])
    ));
    for (let y = Math.round(height * .14); y < height * .88; y += 5) {
      for (let x = Math.round(width * .09); x < width * .91; x += 5) {
        const xx = tx + a * (x - cx) - b * (y - cy);
        const yy = ty + b * (x - cx) + a * (y - cy);
        if (xx < 0 || xx >= width - 1 || yy < 0 || yy >= height - 1) continue;
        const j = Math.floor(yy) * width + Math.floor(xx);
        const h = xx - Math.floor(xx);
        const v = yy - Math.floor(yy);
        const bilinear = channel => (channel[j] * (1 - h) + channel[j + 1] * h) * (1 - v)
          + (channel[j + width] * (1 - h) + channel[j + width + 1] * h) * v;
        const i = y * width + x;
        change += cost(i, after.light[i], after.red[i], after.blue[i])
          - cost(i, bilinear(after.light), bilinear(after.red), bilinear(after.blue));
        samples++;
      }
    }
    return samples >= 20 ? change / samples : -Infinity;
  }

  function selectMotion(motions, before, after, lightShift) {
    const candidates = motions.map(motion => ({ motion, gain: alignmentGain(before, after, motion, lightShift) }));
    const primary = candidates[0];
    if (!primary) return null;
    const rival = candidates.slice(1).sort((a, b) => b.gain - a.gain)[0];
    const disagreement = rival && Math.hypot(
      (primary.motion.dx - rival.motion.dx) * (before.width - 1),
      (primary.motion.dy - rival.motion.dy) * (before.height - 1),
    ) > 4.5;
    if (disagreement && rival.motion.priority >= primary.motion.priority * .81 && Math.abs(rival.gain - primary.gain) < .5) return null;
    const choice = rival?.gain > primary.gain + .2 ? rival : primary;
    return choice.gain >= -.26 ? choice.motion : null;
  }

  function estimate(previousFrame, nextFrame, { mode = 'broadcast', exclude = [] } = {}) {
    if (!previousFrame || !nextFrame) return uncertain(false);
    if (previousFrame.width !== nextFrame.width || previousFrame.height !== nextFrame.height) return uncertain(true);
    const before = thumbnail(previousFrame);
    const after = thumbnail(nextFrame);
    if (before.width < 40 || before.height < 28) return uncertain(false);
    const points = landmarks(before, exclude);
    const fraction = mode === 'broadcast' ? .16 : .11;
    const limitX = Math.max(5, Math.round(before.width * fraction));
    const limitY = Math.max(5, Math.round(before.height * fraction));
    const lightShift = lightingChange(before, after);
    const match = stride => points.flatMap(point => findMatches(point, before, after, limitX, limitY, lightShift, stride));
    let matches = match(3);
    let motion = selectMotion(vote(matches, points, before, mode), before, after, lightShift);
    if (!motion && points.length >= 8) {
      matches = match(2);
      motion = selectMotion(vote(matches, points, before, mode), before, after, lightShift);
    }
    if (motion) {
      const { priority, residual, ...estimate } = motion;
      return { ...estimate, residual: residual * (previousFrame.width - 1) / (before.width - 1) };
    }
    const matchCount = new Set(matches.map(match => match.id)).size;
    return uncertain(looksLikeCut(before, after, matchCount, points.length));
  }

  window.FilmCamera = { estimate, project };
})();
