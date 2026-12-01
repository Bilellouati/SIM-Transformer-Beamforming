/* Results page: fetches every trained combination from the backend and
   derives two summary charts plus a full comparison table. No numbers are
   hard-coded here -- everything comes from /api/combinations + /api/curve. */

const PALETTE = ['#2b6cb0', '#c0392b', '#1e8a4a', '#b3541e'];

async function loadAll() {
  const combos = await fetch('/api/combinations').then(r => r.json());
  const entries = await Promise.all(
    combos.map(c => fetch(`/api/curve?K=${c.K}&L=${c.L}&bits=${c.bits}`).then(r => r.json()))
  );
  const map = {};
  entries.forEach(e => { map[`K${e.K}_L${e.L}_bit${e.bits}`] = e; });
  return map;
}

function ceilingOf(map, K, L, bits) {
  const e = map[`K${K}_L${L}_bit${bits}`];
  return e ? e.sumrate[e.sumrate.length - 1] : null;
}

function drawLineChart(svgId, legendId, xValues, xLabelFn, series) {
  const svg = document.getElementById(svgId);
  const W = 820, H = 340, padL = 56, padR = 20, padT = 20, padB = 36;
  const plotW = W - padL - padR, plotH = H - padT - padB;

  const allVals = series.flatMap(s => s.values.filter(v => v !== null));
  const maxY = Math.max(...allVals) * 1.1;
  const minY = Math.min(0, Math.min(...allVals) * 0.9);

  const xScale = i => padL + (i / (xValues.length - 1)) * plotW;
  const yScale = v => padT + plotH - ((v - minY) / (maxY - minY)) * plotH;

  let content = '';
  const nTicks = 5;
  for (let t = 0; t <= nTicks; t++) {
    const v = minY + (maxY - minY) * t / nTicks;
    const y = yScale(v);
    content += `<line class="gridline" x1="${padL}" y1="${y}" x2="${W - padR}" y2="${y}"/>`;
    content += `<text class="axis-label" x="${padL - 8}" y="${y + 3}" text-anchor="end">${v.toFixed(1)}</text>`;
  }
  xValues.forEach((x, i) => {
    content += `<text class="axis-label" x="${xScale(i)}" y="${H - padB + 18}" text-anchor="middle">${xLabelFn(x)}</text>`;
  });

  series.forEach((s, si) => {
    const color = PALETTE[si % PALETTE.length];
    const pts = s.values.map((v, i) => v === null ? null : [xScale(i), yScale(v)]).filter(p => p);
    if (!pts.length) return;
    const d = pts.map((p, i) => (i === 0 ? 'M' : 'L') + p[0].toFixed(1) + ',' + p[1].toFixed(1)).join(' ');
    content += `<path class="curve-line" d="${d}" stroke="${color}"/>`;
    pts.forEach(p => { content += `<circle r="4" cx="${p[0]}" cy="${p[1]}" fill="${color}"/>`; });
  });
  svg.innerHTML = content;

  document.getElementById(legendId).innerHTML = series.map((s, si) =>
    `<span><span class="sw" style="background:${PALETTE[si % PALETTE.length]}"></span>${s.label}</span>`
  ).join('');
}

async function render() {
  const map = await loadAll();

  const Ls = [1, 2, 3, 4, 5];
  const layerSeries = [];
  [[1, 1], [1, 2], [4, 1], [4, 2]].forEach(([K, bits]) => {
    layerSeries.push({
      label: `K=${K}, ${bits}-bit`,
      values: Ls.map(L => ceilingOf(map, K, L, bits)),
    });
  });
  drawLineChart('chart-layers', 'legend-layers', Ls, L => 'L=' + L, layerSeries);

  const bitsList = [1, 2, 3];
  const bitsSeries = [1, 4].map(K => ({
    label: `K=${K}`,
    values: bitsList.map(b => ceilingOf(map, K, 5, b)),
  }));
  drawLineChart('chart-bits', 'legend-bits', bitsList, b => b + '-bit', bitsSeries);

  const rows = Object.values(map).sort((a, b) => a.K - b.K || a.bits - b.bits || a.L - b.L);
  let missingNote = false;
  document.getElementById('summary-body').innerHTML = rows.map(r => {
    const ceiling = r.sumrate[r.sumrate.length - 1];
    const perfect = r.perfect_csi_sumrate;
    let deltaCell;
    if (perfect === null || perfect === undefined) {
      missingNote = true;
      deltaCell = '<span class="stat-delta">N/A</span>';
    } else {
      const diff = ceiling - perfect;
      deltaCell = `<span class="stat-delta ${diff >= -0.05 ? 'pos' : 'neg'}">${(diff >= 0 ? '+' : '') + diff.toFixed(2)}</span>`;
    }
    return `<tr><td>${r.K}</td><td>${r.L}</td><td>${r.bits}</td><td>${ceiling.toFixed(3)}</td>` +
      `<td>${perfect !== null && perfect !== undefined ? perfect.toFixed(3) : '&mdash;'}</td><td>${deltaCell}</td></tr>`;
  }).join('');
  document.getElementById('summary-note').textContent = missingNote
    ? 'N/A rows have no perfect-channel-knowledge reference model saved for that exact (K, L, bits) combination.'
    : '';
}

render();
