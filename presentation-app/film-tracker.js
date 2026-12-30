(() => {
  'use strict';

  const maxResolution = 640;
  const MATCH_CONFIDENCE = .5;
  const CAMERA_CONFIDENCE = .55;
  const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
  const grid = [];
  for (let row = -5; row <= 5; row += 1) {
    for (let column = -4; column <= 4; column += 1) {
      const x = column / 4;
      const y = row / 5;
      const distance = Math.hypot(x, y);
      if (distance > 1.16) continue;
      const weight = .45 + Math.max(0, 1 - distance) ** 2 * 4;
      grid.push({ x, y, weight, distance });
    }
  }
  const dense = grid.map((_, index) => index);
  const probes = dense.filter(index => (
    (grid[index].distance <= .85 && index % 3 === 0) || index % 7 === 0 || grid[index].distance === 0
  ));
  const jerseyCore = dense.filter(index => grid[index].distance < .5);

  let canvas;
  let context;

  function soften(channel, width, height) {
    const softened = channel.slice();
    for (let y = 1; y < height - 1; y += 1) {
      for (let x = 1; x < width - 1; x += 1) {
        const center = y * width + x;
        softened[center] = (4 * channel[center] + channel[center - 1] + channel[center + 1]
          + channel[center - width] + channel[center + width]) / 8;
      }
    }
    return softened;
  }

  function createFrame(source) {
    const rawWidth = source.videoWidth || source.naturalWidth || source.width;
    const rawHeight = source.videoHeight || source.naturalHeight || source.height;
    if (!rawWidth || !rawHeight) throw new Error('Wait for the film frame to load before tracking.');
    const scale = Math.min(1, maxResolution / Math.max(rawWidth, rawHeight));
    const width = Math.max(1, Math.round(rawWidth * scale));
    const height = Math.max(1, Math.round(rawHeight * scale));
    if (!canvas) {
      canvas = document.createElement('canvas');
      context = canvas.getContext('2d', { willReadFrequently: true });
    }
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    context.drawImage(source, 0, 0, width, height);
    const pixels = context.getImageData(0, 0, width, height).data;
    const size = width * height;
    const light = new Uint8Array(size);
    const red = new Int16Array(size);
    const blue = new Int16Array(size);
    for (let index = 0; index < size; index += 1) {
      const offset = index * 4;
      const r = pixels[offset];
      const g = pixels[offset + 1];
      const b = pixels[offset + 2];
      light[index] = (77 * r + 150 * g + 29 * b) >> 8;
      red[index] = r - g;
      blue[index] = b - g;
    }
    // A small spatial average stabilizes the appearance of subpixel jersey
    // edges and chroma-subsampled footage. Camera registration still uses the raw planes.
    const features = [light, red, blue].map(channel => soften(channel, width, height));
    return { width, height, light, red, blue, features, time: Number.isFinite(source.currentTime) ? source.currentTime : null };
  }

  function offsets(radiusX, radiusY, scale) {
    return grid.map(({ x, y }) => [Math.round(x * radiusX * scale), Math.round(y * radiusY * scale)]);
  }

  function pixelAt(frame, x, y) {
    return clamp(y, 0, frame.height - 1) * frame.width + clamp(x, 0, frame.width - 1);
  }

  function appearance(frame, x, y, samples) {
    const colors = new Float32Array(samples.length * 3);
    const [light, red, blue] = frame.features ?? [frame.light, frame.red, frame.blue];
    for (let index = 0; index < samples.length; index += 1) {
      const pixel = pixelAt(frame, x + samples[index][0], y + samples[index][1]);
      colors[index * 3] = light[pixel];
      colors[index * 3 + 1] = red[pixel];
      colors[index * 3 + 2] = blue[pixel];
    }
    return colors;
  }

  function appearanceSignal(template) {
    const means = [0, 0, 0];
    for (let index = 0; index < template.length; index += 3) {
      for (let channel = 0; channel < 3; channel += 1) means[channel] += template[index + channel];
    }
    for (let channel = 0; channel < 3; channel += 1) means[channel] /= grid.length;
    let energy = 0;
    for (let index = 0; index < template.length; index += 3) {
      energy += Math.abs(template[index] - means[0]) + .36 * (
        Math.abs(template[index + 1] - means[1]) + Math.abs(template[index + 2] - means[2])
      );
    }
    return clamp((energy / grid.length - 2) / 17, 0, 1);
  }

  function sampleWeights(template) {
    const surround = [0, 0, 0];
    let population = 0;
    for (const [index, sample] of grid.entries()) {
      if (sample.distance < .83) continue;
      for (let channel = 0; channel < 3; channel += 1) surround[channel] += template[index * 3 + channel];
      population += 1;
    }
    for (let channel = 0; channel < 3; channel += 1) surround[channel] /= population;
    const weights = grid.map((sample, index) => {
      const t = index * 3;
      const contrast = Math.abs(template[t] - surround[0]) + .45 * (
        Math.abs(template[t + 1] - surround[1]) + Math.abs(template[t + 2] - surround[2])
      );
      return sample.weight * (1 + Math.max(0, 1 - sample.distance) * clamp(contrast / 25, 0, 1.5));
    });
    return {
      weights,
      denseWeight: weights.reduce((total, weight) => total + weight, 0),
      probeWeight: probes.reduce((total, index) => total + weights[index], 0),
    };
  }

  function seed(frame, point, options = {}) {
    const x = clamp(point.x, 0, 1);
    const y = clamp(point.y, 0, 1);
    const radiusX = clamp((options.radiusX ?? frame.height * .024 / frame.width) * frame.width, 3, 42);
    const radiusY = clamp((options.radiusY ?? .036) * frame.height, 4, 49);
    const samples = offsets(radiusX, radiusY, 1);
    const anchor = appearance(frame, Math.round(x * (frame.width - 1)), Math.round(y * (frame.height - 1)), samples);
    return {
      x, y, vx: 0, vy: 0, anchor, template: anchor, recentReference: null, scale: 1, radiusX, radiusY,
      signal: appearanceSignal(anchor), ...sampleWeights(anchor), mode: options.mode,
      width: frame.width, height: frame.height, time: frame.time, misses: 0,
      lastTrusted: { x, y, time: frame.time }, pending: null, stable: 0,
    };
  }

  function colorError(frame, x, y, samples, tracker, coarse = false) {
    let recent = 0;
    let original = 0;
    let older = 0;
    const { anchor, template, recentReference, weights } = tracker;
    const { width, height } = frame;
    const [light, red, blue] = frame.features ?? [frame.light, frame.red, frame.blue];
    const interior = x >= tracker.radiusX * 2 && x < width - tracker.radiusX * 2
      && y >= tracker.radiusY * 2 && y < height - tracker.radiusY * 2;
    for (const index of coarse ? probes : dense) {
      const px = x + samples[index][0];
      const py = y + samples[index][1];
      const pixel = interior ? py * width + px : pixelAt(frame, px, py);
      const t = index * 3;
      const luminosity = light[pixel];
      const chromaRed = red[pixel];
      const chromaBlue = blue[pixel];
      const weight = weights[index];
      recent += weight * (.84 * Math.abs(luminosity - template[t]) + .48 * (
        Math.abs(chromaRed - template[t + 1]) + Math.abs(chromaBlue - template[t + 2])
      ));
      original += weight * (.84 * Math.abs(luminosity - anchor[t]) + .48 * (
        Math.abs(chromaRed - anchor[t + 1]) + Math.abs(chromaBlue - anchor[t + 2])
      ));
      if (recentReference) older += weight * (.84 * Math.abs(luminosity - recentReference[t]) + .48 * (
        Math.abs(chromaRed - recentReference[t + 1]) + Math.abs(chromaBlue - recentReference[t + 2])
      ));
    }
    const normalizer = coarse ? tracker.probeWeight : tracker.denseWeight;
    const strongest = Math.min(recent, original, recentReference ? older + normalizer : Infinity);
    // Match the best view of the target while retaining an appearance anchor against drift.
    return (.87 * strongest + .13 * Math.min(original, recentReference ? older : original)) / normalizer;
  }

  function jerseyColor(template) {
    let red = 0;
    let blue = 0;
    for (const index of jerseyCore) {
      red += template[index * 3 + 1];
      blue += template[index * 3 + 2];
    }
    return [red / jerseyCore.length, blue / jerseyCore.length];
  }

  function jerseyMismatch(template, tracker) {
    const [red, blue] = jerseyColor(template);
    return [tracker.anchor, tracker.template, tracker.recentReference].filter(Boolean).every(reference => {
      const [referenceRed, referenceBlue] = jerseyColor(reference);
      return Math.hypot(red - referenceRed, blue - referenceBlue) > 47;
    });
  }

  function transform(point, camera, dimensions) {
    if (!point || !camera || camera.cut || !(camera.confidence >= CAMERA_CONFIDENCE)) return point;
    if (typeof window.FilmCamera?.project === 'function') return window.FilmCamera.project(point, camera, dimensions);
    const scale = Number.isFinite(camera.scale) ? clamp(camera.scale, .8, 1.25) : 1;
    return { ...point, x: .5 + (point.x - .5) * scale + (camera.dx || 0), y: .5 + (point.y - .5) * scale + (camera.dy || 0) };
  }

  function predictedScale(tracker, camera) {
    const broadcast = tracker.mode === 'broadcast';
    const plausibleCamera = camera && !camera.cut && camera.confidence >= CAMERA_CONFIDENCE;
    const scale = plausibleCamera && Number.isFinite(camera.scale) ? clamp(camera.scale, .8, 1.25) : 1;
    return clamp(tracker.scale * scale, broadcast ? .55 : .66, broadcast ? 1.85 : 1.56);
  }

  function movement(tracker, frame, camera) {
    const trusted = transform(tracker.lastTrusted, camera, frame);
    const pending = transform(tracker.pending, camera, frame);
    const velocityTip = transform({ x: tracker.lastTrusted.x + tracker.vx, y: tracker.lastTrusted.y + tracker.vy }, camera, frame);
    const vx = velocityTip.x - trusted.x;
    const vy = velocityTip.y - trusted.y;
    const elapsed = tracker.time !== null && frame.time !== null ? Math.abs(frame.time - tracker.time) : .1;
    const dt = clamp(elapsed || .1, .025, .4);
    const timeSinceMatch = trusted.time !== null && frame.time !== null ? Math.abs(frame.time - trusted.time) : (tracker.misses + 1) * dt;
    // Progressively damp extrapolation while the player is hidden.
    const extrapolation = clamp(timeSinceMatch, dt, .35) + .35 * Math.max(0, Math.min(timeSinceMatch, .8) - .35);
    return {
      trusted, pending, vx, vy, dt, scale: predictedScale(tracker, camera),
      x: clamp(trusted.x + vx * extrapolation, 0, 1),
      y: clamp(trusted.y + vy * extrapolation, 0, 1),
    };
  }

  function missing(tracker, frame, motion, candidate = null, confidence = 0) {
    return {
      x: motion.x, y: motion.y, confidence: Math.min(confidence, .49), matched: false, reacquired: false,
      tracker: {
        ...tracker, x: motion.x, y: motion.y, vx: motion.vx, vy: motion.vy, time: frame.time,
        lastTrusted: motion.trusted, scale: motion.scale,
        misses: Math.min(tracker.misses + 1, 80), pending: candidate, stable: 0,
      },
    };
  }

  function bestSubpixel(peak, score, minX, maxX, minY, maxY) {
    function offset(minus, plus) {
      const curvature = minus + plus - 2 * peak.cost;
      return curvature > .001 ? clamp(.5 * (minus - plus) / curvature, -.45, .45) : 0;
    }
    const dx = peak.x > minX && peak.x < maxX ? offset(score(peak.x - 1, peak.y), score(peak.x + 1, peak.y)) : 0;
    const dy = peak.y > minY && peak.y < maxY ? offset(score(peak.x, peak.y - 1), score(peak.x, peak.y + 1)) : 0;
    return { x: peak.x + dx, y: peak.y + dy };
  }

  function miss(tracker, frame, { camera } = {}) {
    return missing(tracker, frame, movement(tracker, frame, camera));
  }

  function correct(tracker, frame, point) {
    if (tracker.width !== frame.width || tracker.height !== frame.height) {
      return seed(frame, point, {
        mode: tracker.mode, radiusX: tracker.radiusX / tracker.width, radiusY: tracker.radiusY / tracker.height,
      });
    }
    const x = clamp(point.x, 0, 1);
    const y = clamp(point.y, 0, 1);
    const samples = offsets(tracker.radiusX, tracker.radiusY, tracker.scale);
    const latest = appearance(frame, Math.round(x * (frame.width - 1)), Math.round(y * (frame.height - 1)), samples);
    return {
      ...tracker, x, y, vx: 0, vy: 0, template: latest, recentReference: latest,
      time: frame.time, lastTrusted: { x, y, time: frame.time },
      misses: 0, pending: null, stable: 0,
    };
  }

  function track(tracker, frame, { camera } = {}) {
    const { width, height } = frame;
    const motion = movement(tracker, frame, camera);
    if (width !== tracker.width || height !== tracker.height || camera?.cut) return missing(tracker, frame, motion);
    const broadcast = tracker.mode === 'broadcast';
    const predX = Math.round(motion.x * (width - 1));
    const predY = Math.round(motion.y * (height - 1));
    const uncertainPan = broadcast && camera && camera.confidence < CAMERA_CONFIDENCE;
    const base = Math.round(height * (broadcast ? .055 + .42 * motion.dt : .03 + .35 * motion.dt));
    const radius = clamp(base + (uncertainPan ? height * .06 : 0) + tracker.misses * (broadcast ? 13 : 9), 12, Math.min(broadcast ? 234 : 170, Math.max(width, height) * .42));
    const minX = Math.max(0, predX - Math.ceil(radius));
    const maxX = Math.min(width - 1, predX + Math.ceil(radius));
    const minY = Math.max(0, predY - Math.ceil(radius));
    const maxY = Math.min(height - 1, predY + Math.ceil(radius));
    const pendingX = motion.pending?.x * (width - 1);
    const pendingY = motion.pending?.y * (height - 1);
    const stride = radius > 120 ? 8 : radius > 68 ? 6 : radius > 33 ? 4 : 3;
    const minimumScale = broadcast ? .55 : .66;
    const maximumScale = broadcast ? 1.85 : 1.56;
    const expectedScale = motion.scale;
    const nominal = offsets(tracker.radiusX, tracker.radiusY, expectedScale);
    const stepX = motion.vx * (width - 1) * motion.dt;
    const stepY = motion.vy * (height - 1) * motion.dt;
    const stepSpeed = Math.hypot(stepX, stepY);
    const trustedX = motion.trusted.x * (width - 1);
    const trustedY = motion.trusted.y * (height - 1);
    const anchorSpread = Math.max(3, height * (.012 + .05 * motion.dt)) + .27 * stepSpeed;
    const trackSpread = anchorSpread + height * Math.min(tracker.misses, 7) * .006;
    const distanceCost = (x, y, centerX, centerY) => {
      const deviations = Math.hypot(x - centerX, y - centerY) / trackSpread;
      return Math.min(16, deviations < 1 ? 1.8 * deviations ** 2 : 1.8 + 2.8 * (deviations - 1));
    };
    const rank = (x, y, scale, samples, coarse) => {
      const error = colorError(frame, x, y, samples, tracker, coarse);
      const fromPrediction = distanceCost(x, y, predX, predY);
      const behind = stepSpeed > 1.7 && tracker.misses < 5 ? -((x - trustedX) * stepX + (y - trustedY) * stepY) / stepSpeed : 0;
      // A lookalike moving in the opposite direction should need stronger appearance evidence.
      const forward = fromPrediction + clamp((behind - 1) * .7, 0, 6);
      const prior = motion.pending ? Math.min(forward, 4 + distanceCost(x, y, pendingX, pendingY)) : forward;
      return { x, y, scale, error, cost: error + prior + 5 * Math.abs(scale - expectedScale) };
    };

    const coarse = [rank(predX, predY, expectedScale, nominal, true)];
    for (let y = minY; y <= maxY; y += stride) {
      for (let x = minX; x <= maxX; x += stride) coarse.push(rank(x, y, expectedScale, nominal, true));
    }
    coarse.sort((a, b) => a.cost - b.cost);
    const separation = Math.max(5, 1.05 * Math.min(tracker.radiusX, tracker.radiusY) * tracker.scale);
    const distinct = (a, b) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2 >= separation ** 2;
    const centers = [];
    for (const candidate of coarse) {
      if (centers.length >= (tracker.misses ? 8 : 5) || candidate.cost > coarse[0].cost + 23) break;
      if (centers.every(center => distinct(candidate, center))) centers.push(candidate);
    }

    const factor = tracker.misses ? .79 : .93;
    const scaleOptions = [expectedScale, expectedScale * factor, expectedScale / factor];
    if (tracker.misses >= 3) scaleOptions.push(1);
    const scales = [...new Set(scaleOptions.map(scale => clamp(scale, minimumScale, maximumScale)))];
    const stencils = scales.map(scale => [scale, offsets(tracker.radiusX, tracker.radiusY, scale)]);
    const localRank = (center, step, reach, candidates) => {
      let winner = center;
      for (let dy = -reach; dy <= reach; dy += step) {
        for (let dx = -reach; dx <= reach; dx += step) {
          const x = clamp(center.x + dx, minX, maxX);
          const y = clamp(center.y + dy, minY, maxY);
          for (const [scale, samples] of candidates) {
            const candidate = rank(x, y, scale, samples, false);
            if (candidate.cost < winner.cost) winner = candidate;
          }
        }
      }
      return winner;
    };
    const candidates = centers.map(center => {
      const start = rank(center.x, center.y, expectedScale, nominal, false);
      const broad = localRank(start, stride >= 6 ? 3 : 2, Math.min(stride - 1, 6), stencils);
      return localRank(broad, 1, 1, stencils);
    }).sort((a, b) => a.cost - b.cost);

    const best = candidates[0];
    const displacement = candidate => Math.hypot(candidate.x - predX, candidate.y - predY);
    const movementUncertainty = broadcast && camera && camera.confidence < CAMERA_CONFIDENCE ? .14 : .075;
    const identityCost = candidate => candidate.error + Math.min(7, movementUncertainty * displacement(candidate));
    const competitor = candidates.filter(candidate => distinct(candidate, best)).sort((a, b) => identityCost(a) - identityCost(b))[0];
    const visualGap = competitor ? clamp((identityCost(competitor) - identityCost(best)) / (8 + best.error * .19), 0, 1) : .72;
    const continuation = tracker.misses <= 2 && displacement(best) <= Math.max(4, .021 * height)
      && (!competitor || competitor.error - best.error > 4 || Math.hypot(competitor.x - best.x, competitor.y - best.y) > .033 * height);
    const match = continuation ? clamp((55 - best.error) / 44, 0, 1) : clamp((46 - best.error) / 38, 0, 1);
    const margin = continuation ? Math.max(visualGap, .61) : visualGap;
    const confidence = match * (.47 + .53 * margin) * (.38 + .62 * tracker.signal);
    if (confidence < MATCH_CONFIDENCE) return missing(tracker, frame, motion, null, confidence);

    const matchedStencil = offsets(tracker.radiusX, tracker.radiusY, best.scale);
    const fresh = appearance(frame, best.x, best.y, matchedStencil);
    if (jerseyMismatch(fresh, tracker)) return missing(tracker, frame, motion);
    const center = bestSubpixel(best, (x, y) => rank(x, y, best.scale, matchedStencil, false).cost, minX, maxX, minY, maxY);
    const x = center.x / (width - 1 || 1);
    const y = center.y / (height - 1 || 1);

    const jump = displacement(best) > Math.max(.038 * height, 2.4 * anchorSpread);
    const distinctAppearance = confidence >= .83 && best.error < 12 && visualGap >= .65;
    if (!tracker.misses && jump && !distinctAppearance) return missing(tracker, frame, motion, { x, y }, confidence);

    if (tracker.misses) {
      const recoveryRadius = height * (.038 + .006 * Math.min(tracker.misses, 8));
      const closeToPrediction = displacement(best) < recoveryRadius;
      const shortGap = tracker.misses <= 2 && confidence >= .72 && closeToPrediction;
      const confirmed = motion.pending && confidence >= .52 && Math.hypot(best.x - pendingX, best.y - pendingY) < .075 * height;
      const clearAppearance = distinctAppearance && displacement(best) < .17 * height;
      if (!shortGap && (!confirmed || (!closeToPrediction && !clearAppearance))) {
        return missing(tracker, frame, motion, { x, y }, confidence);
      }
    }

    const stable = tracker.stable + 1;
    const updateThreshold = continuation && tracker.misses === 0 ? .55 : .67;
    const update = tracker.misses === 0 && !jump && confidence >= updateThreshold && (stable >= 2 || confidence >= .83);
    let template = tracker.template;
    let recentReference = tracker.recentReference;
    if (update) {
      const updateWeight = visualGap >= .65 || confidence >= .79 ? .16 : .09;
      template = tracker.template.map((value, index) => (1 - updateWeight) * value + updateWeight * fresh[index]);
      if (stable % 8 === 0 && confidence >= .81 && visualGap >= .55) recentReference = fresh;
    }
    // Keep the measured position for the timeline and a separate filtered state for the next search.
    const residualX = x - motion.x;
    const residualY = y - motion.y;
    const positionGain = tracker.misses ? 1 : .7 + .24 * confidence;
    const motionGain = tracker.misses ? 0 : .13 + .15 * confidence;
    const velocity = (residual, old) => tracker.misses ? old * .65 : clamp(old + motionGain * residual / motion.dt, -.95, .95);
    return {
      x, y, confidence, matched: true, reacquired: tracker.misses > 0,
      prediction: { x: motion.x, y: motion.y },
      tracker: {
        ...tracker, x, y, vx: velocity(residualX, motion.vx), vy: velocity(residualY, motion.vy),
        template, recentReference, scale: .6 * expectedScale + .4 * best.scale, time: frame.time, misses: 0,
        lastTrusted: { x: motion.x + positionGain * residualX, y: motion.y + positionGain * residualY, time: frame.time },
        pending: null, stable,
      },
    };
  }

  window.FilmTracker = { createFrame, seed, track, miss, correct };
})();
