# Wettbewerbsplan für Lost in the Snow

## Ziel und Prioritäten

Wir wollen möglichst weit oben landen. Die Rangliste vergibt bis zu **90 Punkte für die Prognose**, **10 Punkte für die Reproduzierbarkeit** und **10 Bonuspunkte für die beste Grafik**. Unterhalb eines Brier-Scores von 0,75 bringt eine Verbesserung um 0,01 genau 1,2 Prognosepunkte. Die größten Chancen liegen in gut kalibrierten Wahrscheinlichkeiten, einem früh getesteten Abgabeprozess und einer Karte, die Bewegung und Unsicherheit verständlich zeigt. [Offizielle Aufgabenbeschreibung](../../aidaho_xmas26/README.md)

Für jeden der 6.000 Schlitten schätzen wir vier Wahrscheinlichkeiten. Das Ereignis ist der **erste Kontakt** mit Candlewick, Firhaven oder Starfall im geschlossenen Zeitfenster von Minute 0 bis 30. `none` bedeutet, dass es in diesem Fenster keinen Kontakt gibt. Die 5.520 Schlitten ohne veröffentlichtes Label bestimmen den Prognosescore. [Offizielle Aufgabenbeschreibung](../../aidaho_xmas26/README.md)

| Reihenfolge | Ergebnis | Wann wir weitergehen |
| --- | --- | --- |
| 1 | Fester Validierungssplit und getesteter Abgabeprozess | Die Holdout-IDs sind gespeichert und der Starter ist im offiziellen Runner reproduzierbar. |
| 2 | Geradeaus-Modell mit Radarkalibrierung | Punktprognose, Wahrscheinlichkeiten und Geometrie sind auf Entwicklungsdaten geprüft. |
| 3 | Räumliches Modell und optionales Ensemble | Der Vergleich auf identischen Entwicklungsfalten zeigt, welcher Ansatz zuverlässig gewinnt. |
| 4 | Finales Modell und Grafik | Die Modellwahl steht fest, der Holdout wurde ausgewertet und die drei Fälle sind erklärt. |
| 5 | Verifiziertes ZIP und Abgabe | Das exakte ZIP besteht den Offline-Check. Der Upload ist erfolgt und der Beleg liegt vor. |

## 1. Validierung und Abgabe zuerst einrichten

- [x] Frist samt Zeitzone im Portal geprüft. Abgabe bis **31. Dezember 2026, 23:59:59 Uhr MEZ**. `xmas-entry/` ist unser Arbeitsordner. Die öffentlichen Eingangsdaten und Prüftools liegen in `aidaho_xmas26/`. [Abgabeportal](https://aidaho-tinkering-club.uni-hohenheim.de/xmas-2026/submission/)
- [ ] Vor der finalen Abgabe Zeit für den Upload und die Validierungswarteschlange reservieren.
- [x] Die 480 Kalibrierungsfälle mit Seed `20261210` nach den vier Zielklassen stratifiziert in **360 Entwicklungsfälle und 120 Holdout-Fälle** teilen. IDs und Zuordnung für spätere Läufe speichern. Die Holdout-Labels bis Schritt 4 aus Training, Kalibrierung, Schwellenwahl und Fehleranalyse heraushalten. Die Radarpositionen aller 6.000 Schlitten dürfen wir für die unüberwachte Analyse der Verkehrsstruktur verwenden.
- [x] Die Entwicklungsfälle für Modellauswahl und Abstimmung auf dieselben fünf stratifizierten Falten aufteilen. Enge Modellvergleiche mit einem zweiten festen Split prüfen. Skalierung, Klassenprioren und lernende Verarbeitungsschritte jeweils auf den Trainingsdaten der Falte fitten. Jede Entwicklungsprognose muss aus einem Fit stammen, der das zugehörige Label beim Training ausgelassen hat.
- [x] Die Starterabgabe einmal mit dem offiziellen Docker-Image generieren, packen und prüfen. Das liefert früh eine funktionierende Referenz für ZIP-Format, Dateipfade und Reproduzierbarkeit. Wenn der Runner lokal vorübergehend fehlt, die Modellarbeit parallel fortsetzen und den offiziellen Check nachholen. [Offizieller Runner und ZIP-Werkzeug](../../aidaho_xmas26/README.md#prepare-and-test-your-entry)

Die festen Zuordnungen stehen in [validation_split.csv](../data/validation_split.csv). Docker Desktop identifiziert das geladene Image über den OCI-Manifest-Digest. Der Digest wurde über das Archiv mit der veröffentlichten Konfigurations-ID abgeglichen. Der lokale Aufruf nutzt eine unveränderte Kopie von `submission.py` mit dem verifizierten Manifest-Digest in `.venv/xmas-runner/docker-desktop/runner-2026.id`.

**Messung.** Primär zählen der mittlere multiklassige Brier-Score und die pro Schlitten gepaarte Differenz zum bisherigen Modell. Bei engen Ergebnissen zusätzlich ein Bootstrap-Intervall für diese gepaarte Differenz berechnen. Klassenweise Verluste, Kalibrierung in groben Wahrscheinlichkeitsgruppen sowie typische Fehler bei `none`, Beinahe-Treffern und schwachen Echos helfen zu verstehen, welche Änderung trägt.

## 2. Starke Geradeaus-Referenz bauen

- [x] Für die 24 geraden Testflüge `d = helle Position − Echo` bestimmen. Zuerst beide Achsen gemeinsam mit `d ≈ τ · v` fitten. `τ` hat die Einheit Minuten. Ein erster Fit durch den Ursprung ergibt rund **1,33 min** und einen medianen zweidimensionalen Restfehler von **0,54 km**. Das sind Startwerte aus den öffentlichen Testflügen. Den Achsenversatz und eine robuste Schätzung nur übernehmen, wenn sie bei Leave-one-flight-out die Geschwindigkeit oder Richtung wiederholt besser rekonstruieren. Beide Komponenten desselben Testflugs dabei gemeinsam zurückhalten. [Öffentliche Testflüge](../../aidaho_xmas26/data/test_flights.csv)
- [x] Aus `d` eine Geschwindigkeit rekonstruieren und die Strecke von `p` bis `p + 30 · v` mit den drei Kreisen schneiden. Die früheste Eintrittszeit bestimmt das Ergebnis. Start im Kreis, Tangenten, Kontakt genau bei Minute 30, Stillstand, mehrere mögliche Treffer und `none` separat prüfen. Die offizielle Geometrie als Referenz für die im ZIP enthaltene Implementierung verwenden. [Referenz für den ersten Zonenkontakt](../../aidaho_xmas26/zones.py)
- [x] Die Geradeaus-Prognose probabilistisch machen. Aus den Radarresiduen plausible Geschwindigkeiten ziehen und die Anteile der vier Ausgänge berechnen. Mit einem festen Seed und blockweiser, vektorisierter Auswertung starten. Unsicherheitsskalen sparsam anhand der Entwicklungsfalten vergleichen. Kleine Echoabstände können hauptsächlich Rauschen sein. Besonders große Abstände liegen teilweise außerhalb des Bereichs der 24 Testflüge. Beide Gruppen getrennt auswerten, bevor wir eine Korrektur übernehmen.
- [x] Gleichverteilung, Klassenprior aus der jeweiligen Trainingsfalte, stationären Starter, harte Geradeaus-Prognose und probabilistische Geradeaus-Prognose vergleichen. Das Radar-Teilmodell liefert die Bewegungsdiagnostik für alle weiteren Kandidaten.

Ergebnisse und Reproduktion stehen in der [README](../README.md). Das probabilistische Modell erzielt auf den Entwicklungsfalten einen Brier-Score von 0,98316. Die aus der Trainingsfalte geschätzten Klassenhäufigkeiten erreichen 0,72774. Die hohe Überschätzung von `none` ist der wichtigste Befund für das räumliche Modell.

## 3. Räumliches Modell aufbauen und verbessern

### A. Geometrie mit gelernter Korrektur

- [x] Als ersten räumlichen Kandidaten ein regularisiertes multinomiales Modell mit NumPy und SciPy fitten. Die Merkmale klein halten. Für jede Zone sind Entfernung zum Kreisrand, nächster Abstand des Geradeaus-Pfads, Zeit bis zur größten Annäherung, Bewegungsanteile zur Zone und seitlich daran vorbei sowie probabilistische Trefferanteile besonders relevant. Position, Geschwindigkeit und Echoabstand ergänzen diese Geometrie. IDs dienen zum Zuordnen der Zeilen.
- [x] Mit den Entwicklungsprognosen prüfen, ob das Modell insbesondere überoptimistische `none`-Vorhersagen und zu sichere Beinahe-Treffer verbessert. Je einen Lauf mit Position allein, Bewegung allein und allen Merkmalen vergleichen, um den Beitrag der Bewegungsdaten zu messen. Für die 115 Schlitten, die bereits in einer Zone liegen, die beobachtete Sofortankunft in allen Modellen direkt setzen.

### B. Wiederkehrende Routen aus dem gesamten Radar ableiten

- [x] Die 6.000 Positionen und geschätzten Bewegungsvektoren als Karte und geglättetes lokales Richtungsfeld untersuchen. Nach Einflugkorridoren, gegensätzlichen Bewegungen am selben Ort und tangentialem Verkehr um einzelne Zonen suchen. Benachbarte Schlitten per Position **und** Bewegungsrichtung vergleichen, damit sich kreuzende Ströme nicht zu einer Durchschnittsrichtung vermischen.
- [x] Einen einfachen lokalen Kandidaten gegen A antreten lassen. Aus ähnlich positionierten und bewegten Entwicklungs-Schlitten gewichtete Zielhäufigkeiten schätzen, dünne Nachbarschaften zur Prognose von A hin glätten und nur wenige Einstellungen für räumliche Reichweite und Richtungsähnlichkeit vergleichen.
- [x] Wenn das Richtungsfeld klare Kurven oder Warteschleifen zeigt und A oder B in diesen Bereichen systematisch irrt, ein gezieltes Routenmodell testen. Einen kleinen Satz plausibler Varianten aus Geradeausflug, Eindrehen zum Ziel und tangentialem Weiterflug über 30 Minuten simulieren. Für Kurven den ersten Zonenkontakt über aufeinanderfolgende Segmente prüfen. Varianten über vorhandene Richtungs- und Geometriemerkmale gewichten. Der beobachtete Bewegungsstrom und wiederholbare Verbesserungen im Entwicklungsvergleich entscheiden, ob dieses Modell zusätzliche Komplexität rechtfertigt.

### C. Wahrscheinlichkeiten und Modellwahl

- [x] Eine kleine Auswahl konvexer Mischungen aus Geradeaus-Prognose und räumlichen Kandidaten vergleichen. Falls nötig eine einzige globale Kalibrierung testen, etwa Schrumpfung in Richtung Klassenprior. Mischung und Kalibrierung nur aus Entwicklungsprognosen außerhalb der jeweiligen Trainingsfalte lernen. Den Zusatznutzen bei engen Entscheidungen in einer weiteren Aufteilung mit getrenntem Fit der Mischung prüfen.
- [x] Bevorzugt den Kandidaten wählen, der auf mehreren Falten und bei plausiblen Änderungen der Einstellungen gewinnt. Bei einem knappen Unterschied innerhalb der Stichprobenunsicherheit das einfachere oder stabilere Modell wählen. Das Routenmodell bleibt optional. Sobald sein Mehrwert unklar ist oder die verbleibende Zeit für Grafik und Runner-Check knapp wird, mit dem besten reproduzierbaren Kandidaten abschließen.

Der aktuelle Kandidat kombiniert den lokalen Vergleich nach Position, Richtung und simulierter Kurvenroute mit einem regularisierten multinomialen Modell. In den verschachtelten Entwicklungsvergleichen erreicht diese Modellfamilie 0,23995 und 0,24223. Mit den gewählten festen Einstellungen erreicht sie 0,23849 und 0,23760. Die zusätzliche Gewichtung nach simulierter Reisezeit und Mischungen mit der Geradeaus-Prognose wurden geprüft. Der offizielle Runner reproduziert die CSV bytegenau. Die 120 Holdout-Fälle sind für Schritt 4 reserviert. [Modellbeschreibung](../README.md)

Ein zusätzlicher Vergleich mit regularisierter Kernel-Logistik ergab in beiden Aufteilungen höhere Verluste. Die Mischung mit dem lokalen Modell erreichte 0,24434 und 0,24499. Der bisherige Kandidat bleibt damit die Arbeitsversion.

Die nächste Runde verglich Graph-Propagation, Boosting und eine stochastische Flugsimulation. Die Flugsimulation erreichte in der verschachtelten Validierung 0,23542 und 0,23597. Der Abstand zur Arbeitsversion ist klein und das gepaarte 95-%-Bootstrap-Intervall schließt null ein. Die bisherigen Vorhersagen bleiben die Standardausgabe. [Kandidaten und Befehle](MODELS.md#additional-candidates)

## 4. Ergebnis einfrieren und Bonusgrafik gestalten

Für die erste Abgabe ist das bisherige räumliche Modell als Kandidat festgelegt. Es kombiniert sieben Kurvenvarianten, eine multinomiale Regression mit Regularisierung 0,05 und Nachbargewichte mit Skalen von 2 km, 0,45 für Richtung und 0,65 für die simulierten Zielanteile. Das Modell gibt dem Prior das Gewicht von drei vollständig passenden Nachbarn. Die stochastische Flugsimulation erzielte nur einen kleinen Entwicklungsvorsprung. Der Holdout dient zum einmaligen Vergleich mit der Geradeaus-Referenz und zur Berichterstattung.

- [x] Modellfamilie, Merkmale, Einstellungen, Kalibrierung, Mischgewichte und Seed festschreiben. Danach den Holdout einmal öffnen und Geradeaus-Modell und räumliches Modell auf denselben 120 IDs mit `score.py --truth` auswerten. `score.py` erwartet weiterhin Vorhersagen für alle 6.000 Radar-IDs. Den gepaarten Unterschied und auffällige Fälle in der Abgabe-README erklären. Anschließend das festgelegte Verfahren mit allen 480 Labels neu fitten. [Offizielles Scoring](../../aidaho_xmas26/score.py)
- [x] Eine eigenständige Radarkarte erstellen. Die drei Lieferkreise und ihre Namen müssen beim ersten Blick erkennbar sein. Verwende eine farbfehlsichttaugliche Farbskala für die vier Ziele, sparsam platzierte Pfeile für die rekonstruierte Bewegung und eine klar benannte Helligkeitsskala oder Kontur für die Unsicherheit, etwa `1 − max(p)`. Achsen in km und gleiche Maßstäbe für beide Achsen.
- [x] Genau drei gut lesbare Fälle markieren. **Klarer Fall:** hohe Wahrscheinlichkeit und Bewegungsrichtung zum Ziel. **Knapp:** zwei plausible Ausgänge mit ähnlichen Wahrscheinlichkeiten. **Geradeaus-Modell verfehlt vermutlich das Ziel:** räumliches Modell und lineare Extrapolation widersprechen sich an einer Stelle mit nachvollziehbarer Verkehrsstruktur. Die Beschriftung beschreibt jeweils die Evidenz und die Prognose. Das Layout bei normaler Slideshow-Größe prüfen und als `forecast.png` oder einseitiges `forecast.pdf` exportieren. [Offizielle Anforderungen an die Grafik](../../aidaho_xmas26/README.md#explain-and-illustrate-the-forecast)

## 5. Finale Abgabe prüfen

- [x] `predict.py` liest die vier offiziellen CSV-Dateien relativ aus `data/` und schreibt `predictions.csv`. Die Modellberechnung verwendet Python, NumPy und SciPy in der Offline-Umgebung. Hilfsquellcode liegt bei Bedarf in `src/`. Seeds, feste Sortierung und blockweise Auswertung ermöglichen reproduzierbare Ergebnisse auf **einer CPU, mit 1 GiB RAM und fünf Minuten Laufzeit**.
- [x] Mit dem offiziellen Runner neu generieren. Die CSV hat exakt eine Zeile pro Radar-ID, die vier offiziellen Wahrscheinlichkeitsspalten und endliche Werte zwischen 0 und 1. Jede Zeile summiert sich innerhalb von `0,000001` auf 1. Das ZIP enthält auf oberster Ebene `predict.py`, `predictions.csv`, `README.md` und genau eine Grafik, dazu optional `src/`. Maximale ZIP-Größe ist **5.000.000 Bytes**.
- [ ] Nach Einrichtung des offiziellen Images im Repo-Stamm diese PowerShell-Befehle ausführen. Jeden Befehl erst nach erfolgreichem Abschluss des vorherigen ausführen. Nach Änderungen an Code, CSV, Grafik oder README das ZIP erneut packen und genau diese Datei prüfen.

```powershell
$submissionZip = Join-Path (Get-Location) 'xmas26-submission.zip'
python -B aidaho_xmas26/submission.py predict xmas-entry
python -B aidaho_xmas26/submission.py pack xmas-entry $submissionZip
python -B aidaho_xmas26/submission.py check $submissionZip
Get-FileHash -LiteralPath $submissionZip -Algorithm SHA256
```

- [x] Geprüften ZIP-Pfad, Prüfsumme, beide Holdout-Scores und Runner-Ergebnis festhalten.
- [ ] Jakob lädt das ZIP rechtzeitig hoch und kontrolliert den Beleg sowie das Validierungs- und Rerun-Feedback. Der letzte gültige, fristgerechte Upload zählt. [Abgabeportal](https://aidaho-tinkering-club.uni-hohenheim.de/xmas-2026/submission/)

Die erste Abgabe erfolgt manuell. Für eine mögliche spätere Automatisierung können HTTP-Methode, URL, Name des Upload-Felds und Aufbau des Upload-Belegs bei dieser ersten Abgabe erfasst werden.

### Geprüfte Abgabe

Die Datei [xmas26-submission.zip](../submissions/xmas26-submission.zip) ist 974.109 Bytes groß. Der offizielle Offline-Checker meldete, dass der Rerun mit der eingereichten Prognose übereinstimmt.

Auf denselben 120 Holdout-Fällen lag der Brier-Score bei 0,99785506 für die Geradeaus-Referenz und 0,22344928 für das räumliche Modell. Die Abgabe enthält den anschließenden Refit mit den 480 veröffentlichten Labels.

SHA-256 `74c2f0f8b4f8107190ae29fa2ce8076467a4c769fa76844484db431746c2ba2a`
