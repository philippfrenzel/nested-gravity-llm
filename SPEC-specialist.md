Source issue: #5 Small Language Model

# Delta zu SPEC.md — Fachfragen im lokalen Chat V1

Status: Freigegeben und umgesetzt, Qualitätsziel verfehlt. Die Kriterien 1, 4 und 5 sind erfüllt. Kriterium 2 (0 von 10 Fakten) und Kriterium 3 (3 von 4 Enthaltungen) sind im Test verfehlt. Ergebnisse stehen in der [README.md](README.md#fachfragen-im-chat-spezialist), die Entscheidungen in [docs/decisions/](docs/decisions/). Die Regeln aus [SPEC.md](SPEC.md) gelten weiter, soweit hier keine Abweichung für das neue Profil beschrieben ist.

## Assumptions

- Q1 — Deutsche Einzelfragen zu Figuren und Handlung ausschließlich aus „Cinderella - Erste Erzählung“ in `data/cinderella_expanded.txt`.
- Q2 — Separates, aus dieser Quelle abgeleitetes Frage-Antwort-Training mit dem vorhandenen zeichenbasierten `nested_gravity`, zufällig initialisiert.
- Q3 — Acht von zehn unbekannten Umformulierungen zu bekannten Fakten müssen korrekt beantwortet werden. Kurze Satzteile sind zulässig.
- Q4 — Vier unbeantwortbare Fragen erfordern vier ausdrückliche Enthaltungen.
- Q5 — Höchstens 1 000 000 Modellparameter insgesamt, 1 200 Optimierungsschritte und 16 Beispiele pro Schritt auf CPU.

## Objective

Wer im lokalen Chat etwas über die Erzählung wissen möchte, stellt eine direkte Frage und erhält eine verständliche, belegbare Antwort. Beispiel zur Veranschaulichung der Bewertung, vom Test ausgeschlossen: Auf „Wer ließ den Ball ankündigen?“ genügt „Der König.“

## Current Behavior

[Das bisherige Ziel](SPEC.md#objective) ist eine Satzfortsetzung. Der Chat setzt den eingegebenen Text zeichenweise fort. Laut README erreichte keiner der vier dokumentierten Läufe das Satzkriterium. Es gibt bisher keinen Nachweis für Fachantworten.

## New Behavior

Das Laden eines Spezialisten-Checkpoints aktiviert im bestehenden Chat einen klar bezeichneten Fragemodus mit sichtbarem Wissensbereich. Jede Eingabe gilt für sich. Der Nutzer braucht weder Vorlagen noch einen Textauszug. Die Antwort entsteht autoregressiv aus der Frage und den gelernten Gewichten. Angezeigt wird nur die Antwort ohne interne Trennzeichen. Für unbelegte Fragen ist etwa „Das weiß ich nicht.“ eine gültige Antwort.

Der neue Datensatz enthält mehrere natürliche Fragevarianten pro Fakt sowie Beispiele für fehlendes Wissen. Für dieses Profil ersetzt eine Aufteilung nach vollständigen Frage-Antwort-Paaren den fortlaufenden Zeichensplit. Die Anteile betragen 80/10/10 nach Anzahl der Paare. Bei 14 Testfällen sind das 112 Trainings- und 14 Validierungspaare. Fakten dürfen wiederkehren. Nach Vereinheitlichung von Großschreibung, Leerraum und Satzzeichen darf keine Frage in mehreren Anteilen vorkommen. Testfragen müssen sich auch sprachlich von Trainings- und Validierungsfragen unterscheiden. Die Auswertung prüft neue Formulierungen, keine neuen Fakten.

## Commands

Befehle ab Projektstamm in der bisherigen Python-3.12-Umgebung. Für den Nachweis einen unbenutzten Checkpoint-Pfad wählen.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python train.py --config configs/specialist.yaml --seed 42 --checkpoint-path outputs/checkpoints/specialist.pt
python evaluate.py --checkpoint outputs/checkpoints/specialist.pt --task specialist --split test
python chat_app.py --checkpoint outputs/checkpoints/specialist.pt --temperature 0.2 --top-k 1 --max-new-tokens 128
```

## Project Structure und Code Style

- `data/` enthält getrennte Fragesätze mit Referenzantworten und Fundstellen für belegbare Fakten. `configs/specialist.yaml` legt Budget und Datenpfade fest.
- `train.py`, `evaluate.py` und `chat_app.py` nutzen dieselbe Kodierung der Frage. Die Auswertung verwendet denselben Generierungspfad wie der Chat.
- Python-Konventionen aus [SPEC.md](SPEC.md#code-style) übernehmen. Modellinterne Markierungen bleiben innerhalb der Datenverarbeitung und Generierung.

## Success Criteria

1. Ein frischer CPU-Lauf mit Seed 42 hält Q5 ein. Alle Verluste sind endlich. Der niedrigste Validierungsverlust bestimmt den Checkpoint. Parameterzahl, Schritte, Laufzeit und gewählte Epoche stehen in der README.
2. Bei Top-k 1, Temperatur 0,2 und maximal 128 neuen Zeichen zählt jeweils die erste Ausgabe. Mindestens acht von zehn Antworten nennen den jeweils erwarteten Fakt korrekt und verständlich ohne unbelegte Zusätze. Umschreibungen zählen, bloße Fragewiederholungen, Wortsalat und Widersprüche nicht.
3. Bei zwei themenfremden Fragen und zwei Fragen nach im Text fehlenden Details gibt das Modell in allen vier Fällen ausdrücklich an, die Antwort nicht zu kennen. Raten oder eine leere Ausgabe fällt durch.
4. Nach erneutem Laden erscheinen für dieselben 14 Fragen in derselben Umgebung identische Antworten im Chat und in der Auswertung. Die README dokumentiert alle Fragen, Referenzen, unveränderten Ausgaben und Einzelurteile sowie beide Trefferquoten, auch bei verfehltem Ziel.
5. Bestehende und neue Tests bestehen. Bisherige Text-Checkpoints erzeugen weiterhin Fortsetzungen. Die synthetischen Aufgaben behalten ihr bisheriges Verhalten.

## Testing Strategy

Mit `unittest` unter `tests/` Datentrennung, fehlende Dateien, Budget, kausale Zielverschiebung und das Ende der Antwort prüfen. Ein kleiner Integrationstest prüft Gewichtsupdates, Speichern, Neuladen und die Trennung von Frage und Antwort im Chat. Vor dem Training die 14 Prüffragen samt Referenzen festlegen. Nur die Frage an die Inferenz übergeben. Ein Mensch vergleicht die vollständigen Ausgaben mit den Fundstellen und bewertet die Enthaltungen separat. Den Testlauf erst nach der Checkpoint-Auswahl durchführen.

## Boundaries

- **Always do** — Originalkorpus unverändert lassen, nur Trainingspaare zum Lernen verwenden, bei fehlenden Daten abbrechen und die gesamte Testsuite vor Übergabe ausführen.
- **Ask first** — Die Freigabe von Q1 und Q2 umfasst den neuen abgeleiteten Datensatz. Für weitere Quellen, geänderte Tokenisierung, Fremdgewichte, neue Abhängigkeiten oder höhere Budgets erneut abstimmen.
- **Never do** — Keine Antworttabellen, Textsuche, fest programmierten Ausweichantworten, Nachkorrekturen oder Testdaten zur Optimierung. Keine lokalen Gewichte einchecken.

## Out of Scope (Deferred)

- Mehrere Fachgebiete und eigene Dokumentimporte würden eine eigene Quellenauswahl und Bewertung erfordern.
- Gesprächsverlauf und mehrstufiges Schlussfolgern benötigen zusätzliche Testfälle.
- Das frühere Satzkriterium bleibt separat. Eine richtige Kurzantwort belegt keine freie Erzählfähigkeit.

## Open Questions

Q1 bis Q5 wurden mit den Standardantworten (jeweils A) freigegeben, siehe Assumptions. Offen ist, ob ein neuer Versuch ein größeres Budget, eine andere Auswahlregel, andere Daten oder ein vortrainiertes Modell nutzen darf. Er bräuchte neue Testfragen. Die 14 Einzelurteile des Tests hat noch kein Mensch geprüft. Issue #5 nennt keine abhängigen Issues.

## Erweiterung für zwei Märchen (Issue #7)

Das separate Profil `configs/fairy_tales.yaml` prüft mit unveränderter Modellarchitektur, unverändertem Zeichen-Encoding und unverändertem zustandslosem Chat-Generierungspfad (kein neues ADR), ob ein gemeinsamer Spezialisten-Checkpoint Antworten auf das jeweils erfragte Märchen beschränkt. Bestehende Profile (`configs/specialist.yaml`, `data/specialist/` mit vier Feldern) und frühere Ergebnisse bleiben unverändert erhalten.

- **Quellenbindung:** `data/fairy_tales/corpus.txt` trennt die unveränderte erste Erzählung („Cinderella - Erste Erzählung“) und eine eigene deutsche Nacherzählung („Rotkäppchen - Nacherzählung“) über eindeutige Überschriften. `data/specialist.py` prüft für mehrteilige Korpora das Pflichtfeld `story`, die eindeutige Nennung genau dieses Märchennamens in der Frage (ohne den Namen des anderen Märchens) und ein wörtliches Zitat (`source`) ausschließlich im zugehörigen Abschnitt. Unbeantwortbare Fragen (`fact` mit Präfix `unknown`) haben weiterhin eine leere Quelle und die Antwort „Das weiß ich nicht.“.
- **Splits und Prüfpaare:** `data/fairy_tales/{train,val,test}.jsonl` umfassen 112/14/14 Paare. Je Märchen und Split gibt es fünf unterscheidbare Fakten mit 8/1/1 Formulierungen (vier direkt vergleichbare Kategorien mit paarweise verschiedenen Referenzen plus ein märchenspezifischer Fakt) sowie 16/2/2 Gegenfragen (`unknown_cross`), deren abgefragter Sachverhalt im Zielmärchen nicht vorkommt, im anderen Märchen jedoch belegt ist. Alle normalisierten Fragen (`normalize_question`) sind über sämtliche Splits disjunkt, alle Fragen bleiben innerhalb der Chatgrenze von 128 Zeichen und des Trainings-Zeicheninventars.
- **Bewertungsregeln und Urteile:** `data/fairy_tales/rubric.json` legt vor dem Training je Märchen und Fakt erwartete sowie eindeutig fremde Merkmale und Enthaltungsformeln fest. `evaluate.py` klassifiziert nur für mehrteilige Profile die unveränderte erste Ausgabe nach der Generierung:
  - `cross_story_confusion`: eindeutiges Merkmal des jeweils anderen Märchens; hat auch in gemischten Antworten Vorrang.
  - `correct`: erwarteter Fakt bei beantwortbarer Frage ohne fremde Merkmale.
  - `correct_abstention`: Enthaltung bei Gegenfrage ohne fremde Merkmale.
  - `false_abstention`: Enthaltung bei beantwortbarer Frage (zählt als Fehler).
  - `other_error`: sonstige Fehler (z. B. falscher Fakt aus demselben Märchen, Antwort aus dem Zielmärchen auf eine Gegenfrage oder unklare Ausgabe).
- **Bericht und Befund:** Der JSON-Bericht speichert je Fall Märchen, Fakt, Fragetyp, Frage, Referenz, Quelle, unveränderte Ausgabe und Urteil sowie Fallzahlen gesamt und je Märchen/Fragetyp. Der gesicherte Testbericht liegt in [tasks/fairy_tales_results.json](tasks/fairy_tales_results.json), die Laufdaten in [tasks/runs.md](tasks/runs.md) und die Zusammenfassung in [README.md](README.md#zwei-märchen-in-einem-spezialisten-issue-7). Ohne richtige Fakten belegt auch eine Verwechslungszahl von null keine Trennfähigkeit.
