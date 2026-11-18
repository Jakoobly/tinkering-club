# Forest Carbon Project

Das lokale Dashboard zeigt EU-CBM-HAT-Bestände nach Altersklasse und vergleicht die modellierte Wald-CO₂-Bilanz mit gemeldeten Inventardaten. Standardmäßig sind alle 25 Modellländer und für die Altersklassen das Modelljahr 2020 ausgewählt.

## Dashboard starten

Benötigt werden Node.js 22+, Git, curl und tar mit ZIP-Unterstützung. Führe die Befehle aus dem Stamm von `tinkering-club` aus:

```sh
git submodule update --init --recursive
node forest-carbon-project/dashboard/fetch-data.mjs
node forest-carbon-project/dashboard/prepare-data.mjs
node forest-carbon-project/dashboard/serve.mjs
```

Öffne [Forest Carbon Explorer](http://127.0.0.1:8787/). Nach einem Austausch der CSV-Dateien reicht es, `prepare-data.mjs` erneut auszuführen und die Seite neu zu laden. Downloads und generierte Daten liegen lokal und sind per `.gitignore` ausgeschlossen.

## Diagramme und Vergleichsgrundlage

- **Stock, Stock/ha und Area** verwenden die aggregierten Ausgaben des `reference`-Szenarios. Der Standard für Stock ist das nutzbare Stammholzvolumen mit Rinde in m³. Alternativ lässt sich der Kohlenstoffbestand der lebenden Biomasse anzeigen. Stock/ha wird je Altersklasse als Gesamtbestand geteilt durch Gesamtfläche berechnet. [Referenzausgabe der Universität Hohenheim](https://aidaho-edu.uni-hohenheim.de/gitlab/modellierung/eu_cbm_data_reference_output)
- **Sink für lebende Biomasse** verwendet historisch die Kohlenstoffänderung in 4.A.1 und 4.A.2 aus [`crf_data.csv`](eu_cbm_data_open/common/crf_data.csv). Solange die native Sink-Ausgabe fehlt, nutzt die Modellkurve die jährliche Differenz des lebenden Biomassebestands, umgerechnet mit `−44/12`. Landnutzungswechsel und Modellkorrekturen können den Vergleich beeinflussen.
- **Sink für Waldland gesamt** zeigt das gemeldete Netto-CO₂ für CRF-Sektor `4.A` aus der gewählten EEA-Fassung. Sobald die Datei `data/reference-output/data/total_sink_by_year_reference.csv` verfügbar ist, liest `prepare-data.mjs` daraus die Modellwerte `total_sink` und `living_biomass_sink` in t CO₂ ein. Das Format steht in der [Dokumentation der Referenzausgabe](https://aidaho-edu.uni-hohenheim.de/gitlab/modellierung/eu_cbm_data_reference_output).
- **Vorzeichen und Abdeckung.** Negative Werte bedeuten Nettoaufnahme. Die Dashboard-Einheit ist Mt CO₂/Jahr. Für die gemeinsame Ansicht wird eine Jahressumme erst angezeigt, wenn alle 25 Modellländer zur jeweiligen Reihe beitragen.

## EEA-Inventare

| Fassung | Lokaler Download | Datenquelle |
| --- | --- | --- |
| `2023_v01_r00` | `data/eea/2023_v01_r00/UNFCCC_v26.csv` | [April 2023](https://sdi.eea.europa.eu/webdav/datastore/public/eea_t_national-emissions-reported_p_2023_v01_r00) |
| `2023_v01_r01` | `data/eea/2023_v01_r01/UNFCCC_v26.csv` | [Oktober 2023](https://sdi.eea.europa.eu/webdav/datastore/public/eea_t_national-emissions-reported_p_2023_v01_r01) |
| `2026_v03_r00` | `data/eea/2026_v03_r00/UNFCCC_33_csv/UNFCCC_v33.csv` | [Download-Ordner](https://sdi.eea.europa.eu/webdav/datastore/public/eea_t_national-emissions-reported_p_2026_v03_r00) · [EEA-Katalog v2.1](https://sdi.eea.europa.eu/catalogue/datahub/api/records/f6a252a6-1bde-43a8-9e6a-f58146fd691e) |

Der EEA-Ordner `2026_v03_r00` lieferte beim Abruf dasselbe CSV-Archiv wie `2026_v02_r01`. Das Dashboard bezeichnet den Inhalt gemäß Katalog als Version 2.1. Weitere verfügbare Fassungsordner sind in [`sources.mjs`](dashboard/sources.mjs) erfasst und im Dashboard verlinkt.
