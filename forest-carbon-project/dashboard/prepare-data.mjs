import { createReadStream, existsSync, readFileSync, renameSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { createInterface } from 'node:readline';
import { dashboardEditions, editions, eeaFolder, eeaWebdav, referenceRepository } from './sources.mjs';

const project = join(import.meta.dirname, '..');
const data = join(project, 'data');
const reference = join(data, 'reference-output', 'data');
const common = join(project, 'eu_cbm_data_open', 'common');

async function* csv(path) {
  let headers;
  for await (const line of createInterface({ input: createReadStream(path), crlfDelay: Infinity })) {
    if (!line.trim()) continue;
    const fields = Array.from(line.matchAll(/(?:^|,)(?:"((?:[^"]|"")*)"|([^,]*))/g),
      ([, quoted, plain]) => quoted === undefined ? plain : quoted.replaceAll('""', '"'));
    if (!headers) {
      headers = fields.map(field => field.replace(/^\uFEFF/, ''));
      continue;
    }
    if (fields.length !== headers.length) throw new Error(`Ungültige CSV-Zeile in ${path}`);
    yield index => fields[headers.indexOf(index)];
  }
}

function number(value) {
  if (value === undefined || value.trim() === '') return null;
  const result = Number(value);
  return Number.isFinite(result) ? result : null;
}

const countries = {};
for await (const row of csv(join(common, 'country_codes.csv'))) {
  countries[row('iso2_code')] = row('country');
}

// Age output columns: country, year, age class start, area, merchantable volume, living biomass.
const age = new Map();
for await (const row of csv(join(reference, 'age_class_reference.csv'))) {
  if (row('combo_name') !== 'reference') continue;
  const country = row('iso2_code');
  const values = ['year', 'age_class_start', 'area', 'merch_vol_ob_m3', 'living_biomass_c_t'].map(field => number(row(field)));
  if (!countries[country] || values.some(value => value === null || value < 0)) {
    throw new Error(`Ungültiger Altersklassen-Datensatz: ${country} ${values.join(', ')}`);
  }
  const [year, start, area, volume, biomass] = values;
  const key = `${country}/${year}/${start}`;
  const bucket = age.get(key) ?? [country, year, start, 0, 0, 0];
  bucket[3] += area;
  bucket[4] += volume;
  bucket[5] += biomass;
  age.set(key, bucket);
}
const ageRows = [...age.values()];
const cohort = [...new Set(ageRows.map(([country]) => country))].sort();
if (cohort.length !== 25) throw new Error(`25 Modellländer erwartet, gefunden: ${cohort.length}`);

const crf = new Map();
for await (const row of csv(join(common, 'crf_data.csv'))) {
  const country = row('member_state');
  const indicator = row('indicator');
  if (!cohort.includes(country) || !/^4\.A\.[12]\. .* CSC LBM-Net Change \(kt C\)$/.test(indicator)) continue;
  const category = indicator.slice(0, 5);
  for (let year = 1990; row(String(year)) !== undefined; year++) {
    const value = number(row(String(year)));
    if (value === null) continue;
    const key = `${country}/${year}`;
    const components = crf.get(key) ?? new Map();
    if (components.has(category)) throw new Error(`Doppelte CRF-Zeile: ${key}/${category}`);
    components.set(category, value);
    crf.set(key, components);
  }
}
const biomassCrf = [...crf].flatMap(([key, components]) => {
  if (components.size !== 2) return [];
  const [country, year] = key.split('/');
  return [[country, Number(year), [...components.values()].reduce((a, b) => a + b, 0) * (-44 / 12) / 1000]];
});

const stock = new Map();
for (const [country, year, , , , biomass] of ageRows) {
  const key = `${country}/${year}`;
  stock.set(key, (stock.get(key) ?? 0) + biomass);
}
const biomassProxy = [...stock].flatMap(([key, current]) => {
  const [country, yearText] = key.split('/');
  const year = Number(yearText);
  const previous = stock.get(`${country}/${year - 1}`);
  return previous === undefined ? [] : [[country, year, (current - previous) * (-44 / 12) / 1e6]];
});

const modelFile = join(reference, 'total_sink_by_year_reference.csv');
const model = { total: [], biomass: [] };
if (existsSync(modelFile)) {
  for await (const row of csv(modelFile)) {
    const country = row('iso2_code');
    if (!cohort.includes(country) || row('combo_name') !== 'reference') continue;
    const year = number(row('year'));
    for (const [key, column] of [['total', 'total_sink'], ['biomass', 'living_biomass_sink']]) {
      const value = number(row(column));
      if (year !== null && value !== null) model[key].push([country, year, value / 1e6]);
    }
  }
  if (!model.total.length || !model.biomass.length) throw new Error(`Keine gültigen Sink-Werte in ${modelFile}`);
}

const inventories = [];
for (const { id, label, file } of dashboardEditions) {
  const rows = new Map();
  for await (const row of csv(join(data, 'eea', id, file))) {
    if (row('Sector_code') !== '4.A' || row('Pollutant_name') !== 'CO2' || row('Unit') !== 'Gg'
      || row('Format_name') !== 'IPCC Common Reporting Format') continue;
    const code = row('Country_code');
    const country = code === 'EL' ? 'GR' : code;
    if (!cohort.includes(country)) continue;
    const year = number(row('Year'));
    const value = number(row('emissions'));
    if (year === null || value === null) continue;
    const key = `${country}/${year}`;
    if (rows.has(key)) throw new Error(`Doppelte EEA-Zeile: ${id}/${key}`);
    rows.set(key, [country, year, value / 1000]);
  }
  if (!rows.size) throw new Error(`Keine CO₂-Werte für Waldland gefunden: ${id}`);
  inventories.push({ id, label, rows: [...rows.values()] });
}

const provenance = readFileSync(join(reference, 'age_class_reference_provenance.txt'), 'utf8');
const output = join(import.meta.dirname, 'dashboard-data.json');
writeFileSync(`${output}.tmp`, JSON.stringify({
  countries: Object.fromEntries(cohort.map(code => [code, countries[code]])),
  age: ageRows, biomassCrf, biomassProxy, model, inventories, provenance, referenceRepository,
  editions: editions.map(id => ({ id, url: `${eeaWebdav}${eeaFolder}${id}` })),
}));
renameSync(`${output}.tmp`, output);
console.log(`${cohort.length} Länder, ${ageRows.length} Altersklassen-Gruppen, ${biomassCrf.length} CRF-Biomassewerte, ${biomassProxy.length} Modell-Näherungswerte, ${inventories.length} EEA-Fassungen, ${model.total.length} native Modell-Sink-Werte`);
