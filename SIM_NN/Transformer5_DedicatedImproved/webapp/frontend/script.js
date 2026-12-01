/* Frontend for the SIM Pilot Robustness Explorer.
   Talks to the Flask backend API (app.py) over fetch() -- no data is
   embedded in this file, everything comes from /api/combinations and
   /api/curve. */

const API = {
  combinations: () => fetch('/api/combinations').then(r => r.json()),
  curve: (K, L, bits) => fetch(`/api/curve?K=${K}&L=${L}&bits=${bits}`).then(r => r.json()),
};

let COMBOS = [];
let state = { K: 4, L: 5, bits: 2 };
let lastSumrate = null;
let lastPayload = null;

function hasCombo(K, L, bits) {
  return COMBOS.some(c => c.K === K && c.L === L && c.bits === bits);
}

function availableFor(K, bits) {
  return COMBOS.filter(c => c.K === K && c.bits === bits).map(c => c.L).sort((a, b) => a - b);
}

function availableBitsFor(K, L) {
  return COMBOS.filter(c => c.K === K && c.L === L).map(c => c.bits).sort((a, b) => a - b);
}

function buildSeg(containerId, values, current, labelFn, onPick, disabledFn) {
  const el = document.getElementById(containerId);
  el.innerHTML = '';
  values.forEach(v => {
    const btn = document.createElement('button');
    btn.textContent = labelFn(v);
    const dis = disabledFn ? disabledFn(v) : false;
    if (dis) btn.disabled = true;
    if (v === current) btn.classList.add('active');
    btn.addEventListener('click', () => { if (!dis) onPick(v); });
    el.appendChild(btn);
  });
}

async function render() {
  if (!hasCombo(state.K, state.L, state.bits)) {
    const availL = availableFor(state.K, state.bits);
    if (availL.length) {
      state.L = availL.includes(5) ? 5 : availL[availL.length - 1];
    } else {
      const availB = availableBitsFor(state.K, state.L);
      state.bits = availB.includes(2) ? 2 : availB[0];
    }
  }

  buildSeg('seg-k', [1, 4], state.K, v => v === 1 ? 'K=1' : 'K=4', v => { state.K = v; render(); });
  buildSeg('seg-l', [1, 2, 3, 4, 5], state.L, v => 'L=' + v, v => { state.L = v; render(); },
    v => !hasCombo(state.K, v, state.bits));
  buildSeg('seg-b', [1, 2, 3], state.bits, v => v + '-bit', v => { state.bits = v; render(); },
    v => !hasCombo(state.K, state.L, v));

  drawSchematic(state.K, state.L);

  let payload;
  try {
    payload = await API.curve(state.K, state.L, state.bits);
  } catch (e) {
    document.querySelector('.chart-panel').innerHTML = '<p class="error">Could not reach the backend API. Is app.py running?</p>';
    return;
  }
  if (payload.error) {
    document.querySelector('.chart-panel').innerHTML = `<p class="error">${payload.error}</p>`;
    return;
  }

  lastPayload = payload;
  const { snr_db, sumrate, perfect_csi_sumrate } = payload;
  const ceiling = sumrate[sumrate.length - 1];
  const floor = sumrate[0];

  document.getElementById('stat-ceiling').innerHTML = ceiling.toFixed(2) + ' <small>bit/s/Hz</small>';
  document.getElementById('stat-floor').innerHTML = floor.toFixed(2) + ' <small>bit/s/Hz</small>';

  const perfectEl = document.getElementById('stat-perfect');
  const deltaEl = document.getElementById('stat-delta');
  const footnote = document.getElementById('footnote');
  if (perfect_csi_sumrate !== null && perfect_csi_sumrate !== undefined) {
    const pct = ceiling / perfect_csi_sumrate * 100;
    perfectEl.innerHTML = perfect_csi_sumrate.toFixed(2) + ' <small>bit/s/Hz</small>';
    const diff = ceiling - perfect_csi_sumrate;
    deltaEl.textContent = (diff >= 0 ? '+' : '') + diff.toFixed(2) + ' (' + pct.toFixed(1) + '% of ceiling)';
    deltaEl.className = 'stat-delta ' + (diff >= -0.05 ? 'pos' : 'neg');
    footnote.textContent = '';
  } else {
    perfectEl.innerHTML = 'not available';
    deltaEl.textContent = 'no perfect-CSI reference model was saved for this exact combination';
    deltaEl.className = 'stat-delta';
    footnote.textContent = 'No perfect-channel-knowledge reference model exists for this exact combination; the dashed reference line is omitted.';
  }

  document.getElementById('insight').textContent = buildInsight(ceiling, floor, perfect_csi_sumrate);

  drawChart(snr_db, sumrate, perfect_csi_sumrate);
  fillTable(snr_db, sumrate, ceiling);
}

function buildInsight(ceiling, floor, perfect) {
  const drop = (1 - floor / ceiling) * 100;
  const parts = [];
  if (perfect !== null && perfect !== undefined) {
    const pct = ceiling / perfect * 100;
    if (pct >= 99.5) {
      parts.push(`At high pilot SNR, this model matches the perfect-channel-knowledge ceiling (${pct.toFixed(1)}%).`);
    } else if (pct >= 95) {
      parts.push(`At high pilot SNR, this model recovers ${pct.toFixed(1)}% of the perfect-channel-knowledge ceiling.`);
    } else {
      parts.push(`At high pilot SNR, this model falls ${(perfect - ceiling).toFixed(2)} bit/s/Hz short of the perfect-channel-knowledge ceiling (${pct.toFixed(1)}%).`);
    }
  }
  parts.push(`Sum rate degrades by ${drop.toFixed(0)}% going from 30dB down to -10dB pilot SNR.`);
  return parts.join(' ');
}

function drawSchematic(K, L) {
  const svg = document.getElementById('schematic');
  const W = 760, H = 150;
  const bsX = 20, bsW = 54, boxH = 46, midY = 70;
  const layerGap = 92, layerW = 54;
  const layersStartX = bsX + bsW + 40;

  let content = '';
  const linkY = midY + boxH / 2;

  content += `<rect class="sch-box sch-bs" x="${bsX}" y="${midY}" width="${bsW}" height="${boxH}" rx="6"/>`;
  content += `<text class="sch-label sch-bs-label" x="${bsX + bsW / 2}" y="${midY + boxH / 2 + 4}">BS</text>`;

  let prevRightX = bsX + bsW;
  const layerCenters = [];
  for (let i = 0; i < L; i++) {
    const x = layersStartX + i * layerGap;
    layerCenters.push(x + layerW / 2);
    content += `<path class="sch-link" d="M${prevRightX},${linkY} L${x},${linkY}"/>`;
    content += `<rect class="sch-box" x="${x}" y="${midY}" width="${layerW}" height="${boxH}" rx="6"/>`;
    content += `<text class="sch-label" x="${x + layerW / 2}" y="${midY + boxH / 2 - 2}">SIM</text>`;
    content += `<text class="sch-label" x="${x + layerW / 2}" y="${midY + boxH / 2 + 12}">${i + 1}</text>`;
    prevRightX = x + layerW;
  }

  const userX = prevRightX + 44;
  const userW = 58, userH = 26;
  const userGap = 36;
  const totalUserH = K * userGap;
  const firstUserY = midY + boxH / 2 - totalUserH / 2 + (userGap - userH) / 2;

  for (let i = 0; i < K; i++) {
    const y = firstUserY + i * userGap;
    const midUserY = y + userH / 2;
    content += `<path class="sch-link" d="M${prevRightX},${linkY} C${prevRightX + 22},${linkY} ${userX - 22},${midUserY} ${userX},${midUserY}"/>`;
    content += `<rect class="sch-box sch-user" x="${userX}" y="${y}" width="${userW}" height="${userH}" rx="5"/>`;
    content += `<text class="sch-label" x="${userX + userW / 2}" y="${midUserY + 3.5}">User ${i + 1}</text>`;
  }

  svg.setAttribute('viewBox', `0 0 ${Math.max(W, userX + userW + 20)} ${H}`);
  svg.innerHTML = content;
}

function drawChart(xs, sumrate, perfect) {
  const svg = document.getElementById('chart');
  const W = 820, H = 360, padL = 56, padR = 20, padT = 16, padB = 36;
  const plotW = W - padL - padR, plotH = H - padT - padB;

  const allVals = sumrate.concat(perfect != null ? [perfect] : []);
  const maxY = Math.max(...allVals) * 1.12;
  const minY = Math.min(0, Math.min(...allVals) * 0.9);

  const xScale = i => padL + (i / (xs.length - 1)) * plotW;
  const yScale = v => padT + plotH - ((v - minY) / (maxY - minY)) * plotH;

  const targetPoints = sumrate.map((v, i) => [xScale(i), yScale(v)]);
  const prevPoints = lastSumrate && lastSumrate.length === sumrate.length
    ? lastSumrate.map((v, i) => [xScale(i), yScale(v)])
    : targetPoints;

  let svgContent = '';
  const nTicks = 5;
  for (let t = 0; t <= nTicks; t++) {
    const v = minY + (maxY - minY) * t / nTicks;
    const y = yScale(v);
    svgContent += `<line class="gridline" x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}"/>`;
    svgContent += `<text class="axis-label" x="${padL - 8}" y="${y + 3}" text-anchor="end">${v.toFixed(1)}</text>`;
  }
  xs.forEach((snr, i) => {
    svgContent += `<text class="axis-label" x="${xScale(i)}" y="${H - padB + 18}" text-anchor="middle">${snr}dB</text>`;
  });

  if (perfect != null) {
    const y = yScale(perfect);
    svgContent += `<line class="ref-line" x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}" stroke="var(--accent)"/>`;
  }

  const pathD = pts => pts.map((p, i) => (i === 0 ? 'M' : 'L') + p[0].toFixed(1) + ',' + p[1].toFixed(1)).join(' ');

  svgContent += `<path id="curve-path" class="curve-line" d="${pathD(prevPoints)}" stroke="var(--accent)"/>`;
  targetPoints.forEach((p, i) => {
    svgContent += `<circle class="curve-dot" id="dot-${i}" cx="${prevPoints[i][0]}" cy="${prevPoints[i][1]}" r="4" fill="var(--accent)"/>`;
  });
  svg.innerHTML = svgContent;

  const duration = 380;
  const start = performance.now();
  function step(now) {
    const t = Math.min(1, (now - start) / duration);
    const ease = 1 - Math.pow(1 - t, 2);
    const curPts = targetPoints.map((p, i) => [
      prevPoints[i][0] + (p[0] - prevPoints[i][0]) * ease,
      prevPoints[i][1] + (p[1] - prevPoints[i][1]) * ease,
    ]);
    document.getElementById('curve-path').setAttribute('d', pathD(curPts));
    curPts.forEach((p, i) => {
      const dot = document.getElementById('dot-' + i);
      if (dot) { dot.setAttribute('cx', p[0]); dot.setAttribute('cy', p[1]); }
    });
    if (t < 1) requestAnimationFrame(step);
  }
  requestAnimationFrame(step);

  lastSumrate = sumrate.slice();
}

function fillTable(xs, sumrate, ceiling) {
  const tbody = document.getElementById('table-body');
  tbody.innerHTML = xs.map((snr, i) => {
    const v = sumrate[i];
    const pct = (v / ceiling * 100).toFixed(0);
    return `<tr><td>${snr} dB</td><td>${v.toFixed(3)}</td><td>${pct}%</td></tr>`;
  }).join('');
}

function exportCsv() {
  if (!lastPayload) return;
  const { K, L, bits, snr_db, sumrate, perfect_csi_sumrate } = lastPayload;
  const rows = [['pilot_snr_db', 'sumrate_bit_s_hz', 'perfect_csi_sumrate_bit_s_hz']];
  snr_db.forEach((snr, i) => {
    rows.push([snr, sumrate[i].toFixed(4), perfect_csi_sumrate != null ? perfect_csi_sumrate.toFixed(4) : '']);
  });
  const csv = rows.map(r => r.join(',')).join('\n');
  const blob = new Blob([csv], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `sim_K${K}_L${L}_bit${bits}.csv`;
  a.click();
  URL.revokeObjectURL(url);
}

function initMethodologyToggle() {
  const btn = document.getElementById('method-toggle');
  const body = document.getElementById('method-body');
  btn.addEventListener('click', () => {
    const expanded = btn.getAttribute('aria-expanded') === 'true';
    btn.setAttribute('aria-expanded', String(!expanded));
    body.hidden = expanded;
  });
}

async function init() {
  initMethodologyToggle();
  document.getElementById('export-btn').addEventListener('click', exportCsv);
  COMBOS = await API.combinations();
  render();
}

init();
