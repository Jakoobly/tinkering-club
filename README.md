# Tinkering Club

Hier sammle ich meine Projekte und Experimente aus dem AIDAHO Tinkering Club der Universität Hohenheim. Der Club wird von Studierenden organisiert und bietet Raum für gemeinsame Projekte rund um Data Science, KI und wissenschaftliches Rechnen. Mehr zum Club und seinen Treffen findest du auf der [Club-Website](https://aidaho-tinkering-club.uni-hohenheim.de/).

## Projekte

| Projekt | Thema |
| --- | --- |
| [Forest Carbon Project](forest-carbon-project/) | Modellierung der Kohlenstoffbilanz europäischer Wälder mit `eu_cbm_hat` und öffentlich verfügbaren Eingabedaten. |

## Repository klonen

Die externen Git-Repositories sind als Submodule eingebunden. Mit `--recurse-submodules` lädt Git beim Klonen auch die im Hauptrepo festgehaltenen Versionen der Submodule.

```sh
git clone --recurse-submodules https://github.com/Jakoobly/tinkering-club.git
cd tinkering-club
```

Falls du das Repository bereits ohne Submodule geklont hast, führe im Repo-Stamm diesen Befehl aus:

```sh
git submodule update --init --recursive
```

## Ein neues Projekt hinzufügen

Lege einen eigenen Ordner im Repo-Stamm an und ergänze die Projektübersicht oben. Halte Ziel, Einrichtung und Startbefehl in einer README im jeweiligen Projektordner fest. Versionsdateien für Abhängigkeiten gehören ebenfalls dorthin.

Speichere Zugangsdaten lokal. Lege große oder vertrauliche Datensätze außerhalb des Repos ab und dokumentiere bei Bedarf im Projekt, woher die Daten kommen und wie sie eingebunden werden.
