const byId = id => document.getElementById(id);
const countrySelect = byId('country');
const yearSelect = byId('year');
const stockSelect = byId('stock');
const scopeSelect = byId('scope');
const editionSelect = byId('edition');
const format = new Intl.NumberFormat('de-DE', { maximumFractionDigits: 2 });
const regionNames = new Intl.DisplayNames(['de'], { type: 'region' });
const colors = { volume: '#26815f', density: '#43804b', area: '#627e32', crf: '#255a83', model: '#ab591b' };

function svg(tag, attributes = {}, content = '') {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  node.textContent = content;
  return node;
}

function options(select, rows, preferred) {
  select.replaceChildren(...rows.map(([value, label]) => new Option(label, value)));
  if (rows.some(([value]) => String(value) === String(preferred))) select.value = preferred;
}

function ticks(min, max, count) {
  const roughStep = (max - min) / count;
  const magnitude = 10 ** Math.floor(Math.log10(roughStep));
  const step = ([1, 2, 2.5, 5, 10].find(factor => factor * magnitude >= roughStep) ?? 10) * magnitude;
  const first = Math.floor(min / step);
  const last = Math.ceil(max / step);
  return Array.from({ length: last - first + 1 }, (_, index) => (first + index) * step);
}

function chart(container, { xValues, series, unit, xLabel, xFormat, bars = false }) {
  if (!xValues.length) {
    container.textContent = 'Für diese Auswahl sind keine Daten verfügbar.';
    return;
  }
  const width = Math.max(250, container.clientWidth);
  const height = bars ? 215 : 305;
  const left = 55, right = width - 13, top = 16, bottom = height - 46;
  const values = series.flatMap(({ values }) => [...values.values()]);
  const marks = ticks(Math.min(0, ...values), Math.max(.01, ...values), bars ? 4 : 5);
  const y = value => bottom - (value - marks[0]) / (marks.at(-1) - marks[0]) * (bottom - top);
  const start = xValues[0], end = xValues.at(-1);
  const barStep = (right - left) / xValues.length;
  const x = (value, index) => bars ? left + barStep * (index + .5)
    : left + ((end === start ? .5 : (value - start) / (end - start)) * (right - left));
  const plot = svg('svg', { viewBox: `0 0 ${width} ${height}`, role: 'group', 'aria-label': `${xLabel}, ${unit}` });
  for (const mark of marks) {
    plot.append(svg('line', { x1: left, y1: y(mark), x2: right, y2: y(mark), class: mark === 0 ? 'zero' : 'grid' }));
    plot.append(svg('text', { x: left - 7, y: y(mark) + 4, 'text-anchor': 'end' }, format.format(mark)));
  }
  const labelEvery = Math.ceil(xValues.length / Math.max(2, Math.floor((right - left) / (bars ? 50 : 64))));
  xValues.forEach((value, index) => {
    if (index % labelEvery === 0) {
      const labelX = Math.min(right - 5, Math.max(left + 6, x(value, index)));
      plot.append(svg('text', { x: labelX, y: bottom + 18, 'text-anchor': 'middle' }, xFormat(value)));
    }
  });
  plot.append(svg('text', { x: (left + right) / 2, y: height - 6, 'text-anchor': 'middle', class: 'caption' }, xLabel));
  for (const item of series) {
    if (bars) {
      xValues.forEach((value, index) => {
        const mark = item.values.get(value);
        if (mark === undefined) return;
        const barWidth = Math.min(22, barStep * .7);
        plot.append(svg('rect', { x: x(value, index) - barWidth / 2, y: y(mark), width: barWidth, height: y(0) - y(mark), rx: 2, fill: item.color }));
      });
    } else {
      let drawn = false;
      let path = '';
      xValues.forEach((value, index) => {
        const mark = item.values.get(value);
        if (mark === undefined) { drawn = false; return; }
        path += `${drawn ? 'L' : 'M'}${x(value, index)} ${y(mark)} `;
        if (!item.values.has(value - 1) && !item.values.has(value + 1)) {
          plot.append(svg('circle', { cx: x(value, index), cy: y(mark), r: 3, fill: item.color }));
        }
        drawn = true;
      });
      plot.append(svg('path', { d: path, fill: 'none', stroke: item.color, 'stroke-width': 2.5, 'stroke-dasharray': item.dashed ? '7 4' : '' }));
    }
  }

  const info = document.createElement('p');
  info.className = 'plot-value';
  info.setAttribute('aria-live', 'polite');
  const cursor = svg('line', { y1: top, y2: bottom, stroke: '#718779', 'stroke-dasharray': '3 3', visibility: 'hidden' });
  const reader = svg('rect', { x: left, y: top, width: right - left, height: bottom - top, class: 'reader', tabindex: 0,
    'aria-label': 'Diagrammwerte mit linker und rechter Pfeiltaste ablesen' });
  let active = 0;
  function show(index) {
    active = Math.max(0, Math.min(xValues.length - 1, index));
    const value = xValues[active];
    const details = series.flatMap(item => item.values.has(value) ? [`${item.label}: ${format.format(item.values.get(value))} ${unit}`] : []);
    info.textContent = `${xFormat(value)} · ${details.join(' · ') || 'Keine Werte'}`;
    cursor.setAttribute('x1', x(value, active));
    cursor.setAttribute('x2', x(value, active));
    cursor.setAttribute('visibility', 'visible');
  }
  const idleLabel = 'Werte mit Maus oder Pfeiltasten ablesen.';
  function hide() { info.textContent = idleLabel; cursor.setAttribute('visibility', 'hidden'); }
  reader.addEventListener('focus', () => show(active));
  reader.addEventListener('blur', hide);
  reader.addEventListener('pointerleave', () => { if (document.activeElement !== reader) hide(); });
  reader.addEventListener('pointermove', event => {
    const bounds = plot.getBoundingClientRect();
    const svgX = (event.clientX - bounds.left) * width / bounds.width;
    const fraction = (svgX - left) / (right - left);
    show(bars ? Math.floor(fraction * xValues.length) : Math.round(fraction * (xValues.length - 1)));
  });
  reader.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
    event.preventDefault();
    show(active + (event.key === 'ArrowRight' ? 1 : -1));
  });
  plot.append(cursor, reader);
  info.textContent = idleLabel;
  container.replaceChildren(plot, info);
}

function ageYears(rows, countries) {
  const coverage = new Map();
  for (const [code, year] of rows) {
    if (!countries.includes(code)) continue;
    const seen = coverage.get(year) ?? new Set();
    seen.add(code);
    coverage.set(year, seen);
  }
  return [...coverage].filter(([, seen]) => seen.size === countries.length).map(([year]) => year).sort((a, b) => a - b);
}

function annualSeries(rows, countries) {
  const byYear = new Map();
  for (const [code, year, value] of rows) {
    if (!countries.includes(code)) continue;
    const members = byYear.get(year) ?? new Map();
    members.set(code, value);
    byYear.set(year, members);
  }
  return new Map([...byYear].filter(([, members]) => members.size === countries.length)
    .map(([year, members]) => [year, [...members.values()].reduce((a, b) => a + b, 0)]));
}

function mount(data) {
  const codes = Object.keys(data.countries);
  const selectedCountries = () => countrySelect.value === 'EU25' ? codes : [countrySelect.value];
  options(countrySelect, [['EU25', 'Alle 25 Modellländer'], ...codes.map(code => [code, regionNames.of(code)])], 'EU25');
  options(editionSelect, data.inventories.map(({ id, label }) => [id, label]), data.inventories.at(-1).id);
  byId('reference-link').href = data.referenceRepository.replace(/\.git$/, '');
  for (const { id, url } of data.editions) {
    const link = document.createElement('a');
    link.href = url;
    link.textContent = id;
    const row = document.createElement('li');
    row.append(link);
    byId('source-list').append(row);
  }

  function renderAge() {
    const countries = selectedCountries();
    const biomass = stockSelect.value === 'biomass';
    const year = Number(yearSelect.value);
    const groups = new Map();
    for (const [code, rowYear, start, area, volume, carbon] of data.age) {
      if (rowYear !== year || !countries.includes(code)) continue;
      const totals = groups.get(start) ?? { area: 0, stock: 0 };
      totals.area += area;
      totals.stock += biomass ? carbon : volume;
      groups.set(start, totals);
    }
    const xValues = [...groups.keys()].sort((a, b) => a - b);
    const stockUnit = biomass ? 'Mio. t C' : 'Mio. m³';
    const densityUnit = biomass ? 't C/ha' : 'm³/ha';
    byId('stock-unit').textContent = stockUnit;
    byId('density-unit').textContent = densityUnit;
    const plots = [
      ['stock-plot', 'Stock', stockUnit, colors.volume, ({ stock }) => stock / 1e6],
      ['density-plot', 'Stock / ha', densityUnit, colors.density, ({ stock, area }) => area > 0 ? stock / area : undefined],
      ['area-plot', 'Area', 'Mio. ha', colors.area, ({ area }) => area / 1e6],
    ];
    for (const [id, label, unit, color, value] of plots) {
      const values = new Map([...groups].map(([age, group]) => [age, value(group)]).filter(([, mark]) => mark !== undefined));
      chart(byId(id), { xValues, unit, xLabel: 'Alter (Jahre)', xFormat: age => `${age}–${age + 9}`, bars: true, series: [{ label, color, values }] });
    }
  }

  function renderSink() {
    const countries = selectedCountries();
    const scope = scopeSelect.value;
    const biomass = scope === 'biomass';
    const inventory = data.inventories.find(({ id }) => id === editionSelect.value);
    const native = data.model[scope].length > 0;
    byId('edition-field').hidden = biomass;
    const reported = annualSeries(biomass ? data.biomassCrf : inventory.rows, countries);
    const modeled = annualSeries(native ? data.model[scope] : biomass ? data.biomassProxy : [], countries);
    const series = [
      { label: biomass ? 'CRF · lebende Biomasse' : `${inventory.label} · CRF 4.A`, color: colors.crf, values: reported },
      { label: native ? 'EU-CBM-HAT · Referenzlauf' : 'EU-CBM-HAT · Biomasse-Näherung', color: colors.model, dashed: true, values: modeled },
    ].filter(({ values }) => values.size);
    const years = series.flatMap(({ values }) => [...values.keys()]);
    const first = Math.min(...years), last = Math.max(...years);
    const xValues = years.length ? Array.from({ length: last - first + 1 }, (_, index) => first + index) : [];
    byId('legend').replaceChildren(...series.map(({ label, color, dashed }) => {
      const item = document.createElement('li');
      const swatch = document.createElement('span');
      swatch.className = dashed ? 'swatch dashed' : 'swatch';
      swatch.style.setProperty('--series', color);
      item.append(swatch, label);
      return item;
    }));
    const coverage = countries.length > 1 ? ' Die Summe umfasst nur Jahre mit Daten für alle 25 Länder der jeweiligen Reihe.' : '';
    const basis = biomass ? 'CRF-Kategorien 4.A.1 und 4.A.2, Kohlenstoffänderung in lebender Biomasse.' : 'Offizielles Inventar: Netto-CO₂ für Waldland (4.A).';
    const caveat = native ? '' : biomass
      ? ' Die Modelllinie schätzt die Bilanz aus der jährlichen Bestandsänderung. Landnutzungswechsel können Abweichungen zur bilanzierten CRF-Größe verursachen.'
      : ' Für den Referenzlauf fehlt noch der Export der vollständigen Waldlandbilanz.';
    byId('sink-note').textContent = basis + caveat + coverage;
    chart(byId('sink-plot'), { xValues, series, unit: 'Mt CO₂/Jahr', xLabel: 'Jahr', xFormat: year => String(year) });
  }

  function updateYears() {
    const years = ageYears(data.age, selectedCountries());
    const previous = yearSelect.value || '2020';
    const preferred = years.includes(Number(previous)) ? previous : years.at(-1);
    options(yearSelect, years.map(year => [year, String(year)]), preferred);
  }

  countrySelect.addEventListener('change', () => { updateYears(); renderAge(); renderSink(); });
  stockSelect.addEventListener('change', renderAge);
  yearSelect.addEventListener('change', renderAge);
  editionSelect.addEventListener('change', renderSink);
  scopeSelect.addEventListener('change', renderSink);
  let resize;
  window.addEventListener('resize', () => {
    window.clearTimeout(resize);
    resize = window.setTimeout(() => { renderAge(); renderSink(); }, 100);
  });
  byId('dashboard').hidden = false;
  updateYears();
  renderAge();
  renderSink();
  byId('load-status').hidden = true;
}

try {
  const response = await fetch('./dashboard-data.json');
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  mount(await response.json());
} catch (error) {
  byId('dashboard').hidden = true;
  byId('load-status').textContent = 'Daten konnten nicht geladen werden. Führe zuerst prepare-data.mjs aus und starte das Dashboard über serve.mjs.';
  console.error(error);
}
