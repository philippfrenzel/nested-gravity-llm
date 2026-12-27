Source spec: SPEC.md
Source issue: #3 Improve logic and math and weights until a human readable sentence of the fairy tale is readable

# Implementierungsplan: Lesbarer Cinderella-Satz

## Überblick

`nested_gravity` soll nach höchstens 20 Epochen auf „Es war einmal“ einen verständlichen Cinderella-Satz erzeugen. Zuerst werden Budget und Tests in Ordnung gebracht und der Ausgangszustand gemessen. Danach folgen Verbesserungen in fester Reihenfolge, bis ein Lauf den Satz liefert. Der Plan gilt für die Standardantworten Q1 A, Q2 A und Q3 A.

## Befunde aus der Codebasis

Gemessen am Stand `c5c95f9` in einer temporären Kopie, ohne Training auf dem Korpus.

| Befund | Folge für den Plan |
|---|---|
| 2 von 11 Tests brechen im frischen Checkout ab. `tests/test_chat_app.py` erwartet einen Checkpoint, der nicht im Repository liegt. | Task 1 lässt den Test seinen Checkpoint selbst erzeugen. |
| Dieselbe Eingabezeile ergibt in einem 16er-Batch andere Logits als allein (Abweichung bis 0,28, untrainiert). `_update_centers` mittelt die Zentren über alle Batchzeilen. Trainiert wird mit 16 Zeilen, der Chat rechnet mit einer. | Task 3 führt die Zentren je Sequenz. |
| Nur 58 von 19.200 Trainingsfenstern enthalten den Anfang „Es war einmal“. Nur 2 beginnen genau dort, so wie der Chat es tut. | Task 5 lässt einen Teil der Fenster an Absatzanfängen beginnen. |
| Die lokale Kraft summiert bis zu 16 Nachbarn ohne Normierung. Ihre mittlere Norm liegt untrainiert bei 4,2, die der Zentrenkraft bei 0,3. | Task 6 normiert die lokale Kraft, falls noch nötig. |
| Vorwärts- und Rückwärtslauf dauern 0,63 s je Schritt mit 1 Thread, 0,88 s mit 4 und 27 s mit 8. | Läufe mit `OMP_NUM_THREADS=1`. Ein voller Lauf dauert auf dieser Maschine rund 15 Minuten. |
| `python`, `ensurepip` und `torch` fehlen in der Sandbox. `pip install --target` hat funktioniert. | Task 1 richtet die Umgebung außerhalb des Repositorys ein. |

## Entscheidungen

- **Checkpoint-Format bleibt.** `center_values` behält die Form `(num_centers, hidden_dim)`. Während des Vorwärtslaufs hat jede Sequenz eine eigene Kopie, danach wird der Batch-Mittelwert gespeichert.
- **Absatzanfänge statt Zielsatz.** Task 5 bevorzugt alle 37 nutzbaren Absatzanfänge des Trainingsanteils gleich, nicht gezielt den Prüfsatz. Bei 4 von 16 Zeilen beginnt ein Fenster rund 130-mal statt 2-mal am Märchenanfang. Wer auch das als zu zielgerichtet ansieht, sollte Task 5 am Gate streichen.
- **Höchstens vier volle Läufe, alle mit Seed 42.** R0 misst den Ausgangszustand, R1 bis R3 prüfen je eine vorab festgelegte Änderung. Der erste Lauf, der besteht, beendet die Reihe. Jeder Lauf wird dokumentiert, auch ein erfolgloser.
- **Kein Nachjustieren am Kriterium.** Bewertet wird immer der Checkpoint mit dem niedrigsten Validierungsverlust.

## Abhängigkeiten

```text
Task 1 Budget und Tests
  ├── Task 2 Ausgangslauf R0 ─────────┐
  └── Task 3 Zentren je Sequenz ──────┴── Task 4 Lernrate, Lauf R1
                                            ├── bestanden ──────────────── Task 7 Nachweis
                                            └── nicht bestanden: Task 5 Absatzanfänge, Lauf R2
                                                  ├── bestanden ────────── Task 7
                                                  └── nicht bestanden: Task 6 Kraftnormierung, Lauf R3
                                                        ├── bestanden ──── Task 7
                                                        └── nicht bestanden: Stopp, Rückfrage
```

R0 kann im Hintergrund laufen, während Task 3 entsteht.

## Umgebung

`<lib>` ist ein Verzeichnis außerhalb des Repositorys. Wo `.venv` aus dem Devcontainer vorhanden ist, genügt dieses.

```bash
python3 -m pip install --target <lib> torch numpy --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install --target <lib> matplotlib
export PYTHONPATH=<lib>
```

## Ablauf eines vollen Laufs

1. Codestand committen und in einem eigenen `git worktree` auschecken. `train.py` schreibt Metriken immer unter demselben Namen, so überschreiben sich die Läufe nicht.
2. `test -s data/cinderella_expanded.txt` ausführen, weil der Datenlader sonst still einen Ersatztext nimmt.
3. Trainieren, `<n>` ist die Laufnummer:
   `OMP_NUM_THREADS=1 python3 train.py --config configs/cinderella.yaml --epochs 20 --seed 42 --checkpoint-path outputs/checkpoints/cinderella_r<n>.pt`
4. Den Checkpoint mit `TextGenerator` laden und zu `Es war einmal` mit Top-k 1, Temperatur 0,2 und 128 Zeichen fortsetzen.
5. In `tasks/runs.md` eintragen: Commit, Änderung, Epochen, Schritte, beste Epoche, Verluste, Laufzeit, unveränderte Ausgabe und Urteil nach Kriterium 2 der Spezifikation.

## Tasks

### Phase 1: Grundlage

#### Task 1: Budgetkonformes Profil und lauffähiger Weg vom Training zum Chat

Das Profil begrenzt sich selbst auf 20 Epochen. Ein kurzer Integrationstest trainiert ein kleines Modell, speichert es, lädt es im Chat und erzeugt Text.

**Akzeptanzkriterien:**
- [ ] `configs/cinderella.yaml` ergibt ohne Override höchstens 20 Epochen, 60 Schritte und Batchgröße 16. Ein Test prüft das.
- [ ] Die Chat-Tests erzeugen ihren Checkpoint in einem temporären Verzeichnis. Zweimaliges Laden liefert mit Top-k 1 denselben Text.
- [ ] Alle Tests bestehen in einem frischen Checkout ohne vorhandene Checkpoints.

**Prüfung:** `python3 -m unittest discover -s tests -v`
**Abhängigkeiten:** keine
**Dateien:** `configs/cinderella.yaml`, `tests/test_chat_app.py`, `tests/test_training.py`
**Umfang:** M

#### Task 2: Ausgangslauf R0

Ein voller Lauf mit der bisherigen Rechnung und Lernrate dient als Vergleich für die spätere Aussage zur wirksamen Änderung.

**Akzeptanzkriterien:**
- [ ] R0 läuft mit dem Codestand aus Task 1, Seed 42 und ohne vorgeladene Gewichte.
- [ ] Alle Trainings- und Validierungsverluste sind endlich.
- [ ] `tasks/runs.md` enthält alle Angaben aus Schritt 5 des Laufablaufs.

**Prüfung:** Einträge mit `outputs/metrics/nested_gravity_text_char.json` im Worktree abgleichen
**Abhängigkeiten:** Task 1
**Dateien:** `tasks/runs.md`
**Umfang:** S

### Checkpoint A
- [ ] Alle Tests bestehen.
- [ ] R0 ist dokumentiert und die gemessene Laufzeit passt zur Schätzung. Bei mehr als 45 Minuten zuerst die Ursache klären.

### Phase 2: Verbesserung bis zum lesbaren Satz

#### Task 3: Zentren je Sequenz führen

Jede Sequenz aktualisiert nur ihre eigenen Zentrenwerte. Damit rechnet das Training wie der Chat. Die Brückenvariante muss mit der zusätzlichen Batchdimension umgehen können.

**Akzeptanzkriterien:**
- [ ] Bei gleichem Ausgangszustand liefert eine Zeile im 16er-Batch dieselben Logits wie allein (Toleranz 1e-5), mit und ohne Brücken. Der Test schlägt vor der Änderung fehl.
- [ ] Form und Namen in `state_dict` bleiben gleich. Ein Checkpoint im alten Format lässt sich laden.
- [ ] Kausalitäts- und Formtests bestehen. Gradienten sind endlich und ein Trainingsschritt verändert die Gewichte.

**Prüfung:** `python3 -m unittest tests.test_causality tests.test_shapes tests.test_training -v`
**Abhängigkeiten:** Task 1
**Dateien:** `models/nested_gravity.py`, `tests/test_causality.py`, `tests/test_shapes.py`, `tests/test_training.py`
**Umfang:** M

#### Task 4: Lernrate an das Budget anpassen, Lauf R1

Das Profil steigt von 3e-4 auf 3e-3, damit 1.200 Schritte zum Lernen reichen. Der Wert ist eine Hypothese, die R1 prüft.

**Akzeptanzkriterien:**
- [ ] Nur die Lernrate im Cinderella-Profil ändert sich, die Standardwerte in `config.py` bleiben.
- [ ] R1 ist vollständig in `tasks/runs.md` dokumentiert und mit R0 verglichen.
- [ ] Das Urteil nennt jedes Teilkriterium: Satzende, Substantiv, Grammatik, Bezug zum Märchen, keine Schleife.

**Prüfung:** voller Lauf nach dem Laufablauf
**Abhängigkeiten:** Tasks 2 und 3
**Dateien:** `configs/cinderella.yaml`, `tasks/runs.md`
**Umfang:** S

### Checkpoint B
- [ ] Alle Tests bestehen.
- [ ] R1 bestanden: Tasks 5 und 6 als „entfällt“ abhaken und mit Task 7 fortfahren. Sonst weiter mit Task 5.

### Phase 2b: Nur falls R1 nicht besteht

#### Task 5 (nur falls R1 nicht besteht): Trainingsfenster an Absatzanfängen, Lauf R2

Ein einstellbarer Anteil der Trainingsfenster beginnt an einem Absatzanfang. So übt das Modell den Start ohne Vorgeschichte, den der Chat verlangt.

**Akzeptanzkriterien:**
- [ ] Der neue Parameter `text_anchor_fraction` steht standardmäßig auf 0 und lässt die bisherigen Batches bitgleich. Im Cinderella-Profil steht er auf 0,25.
- [ ] Verankerte Fenster stammen gleichverteilt aus allen Absatzanfängen des Trainingsanteils. Ziele bleiben um ein Zeichen verschoben, Validierung und Test unverändert.
- [ ] R2 ist dokumentiert und beurteilt wie R1.

**Prüfung:** `python3 -m unittest tests.test_training -v`, danach voller Lauf
**Abhängigkeiten:** Task 4
**Dateien:** `data/text_data.py`, `config.py`, `train.py`, `configs/cinderella.yaml`, `tests/test_training.py` (dazu der Eintrag in `tasks/runs.md`)
**Umfang:** M

#### Task 6 (nur falls R2 nicht besteht): Lokale Kraft normieren, Lauf R3

Die lokale Kraft wird durch die Summe der Kernelgewichte geteilt. Ihre Größe hängt dann nicht mehr von der Zahl der Nachbarn ab.

**Akzeptanzkriterien:**
- [ ] Gleiche Nachbarn ergeben unabhängig von ihrer Anzahl dieselbe Kraft. Ein Test mit festen Eingaben belegt das.
- [ ] Die Normierung ist abschaltbar und standardmäßig aus, damit vorhandene Checkpoints gleich rechnen. Kausalität bleibt erhalten.
- [ ] R3 ist dokumentiert und beurteilt wie R1.

**Prüfung:** `python3 -m unittest tests.test_causality tests.test_shapes -v`, danach voller Lauf
**Abhängigkeiten:** Task 5
**Dateien:** `models/nested_gravity.py`, `config.py`, `configs/cinderella.yaml`, `tests/test_shapes.py` (dazu der Eintrag in `tasks/runs.md`)
**Umfang:** M

### Checkpoint C
- [ ] Ein Lauf hat bestanden. Andernfalls anhalten und die vier Ergebnisse mit einem Vorschlag dem Menschen vorlegen. Keinen fünften Lauf starten und die README nicht als Erfolg formulieren.

### Phase 3: Nachweis

#### Task 7: Satz im Chat nachweisen und dokumentieren

Der bestandene Checkpoint wird über die echte Chat-Schnittstelle geprüft. Die README beschreibt Rezept und Ergebnis.

**Akzeptanzkriterien:**
- [ ] Zwei neu gestartete Chat-Prozesse liefern über `/api/generate` denselben ersten Satz. `evaluate.py` läuft mit demselben Checkpoint durch.
- [ ] Die README zeigt Anfang und unveränderte Ausgabe getrennt und nennt Umgebung, Epochen, Schritte, beste Epoche, Validierungsverlust, alle Läufe und die Änderungen gegenüber R0.
- [ ] Die README behauptet nicht mehr, ein Checkpoint sei vorhanden. Sie zeigt den Trainingsbefehl vor dem Chat-Start. Unter `outputs/` ist nichts neu versioniert.

**Prüfung:** gesamte Testsuite, `evaluate.py` und zwei HTTP-Anfragen an `chat_app.py` mit `Es war einmal`
**Abhängigkeiten:** erster bestandener Lauf aus Task 4, 5 oder 6
**Dateien:** `README.md`
**Umfang:** S

### Checkpoint: Abschluss
- [ ] Alle vier Erfolgskriterien der Spezifikation sind belegt.
- [ ] Ein Mensch hat den Satz als lesbar bestätigt.

## Risiken

| Risiko | Auswirkung | Umgang |
|---|---|---|
| Der niedrigste Validierungsverlust tritt früh ein, bevor das Modell ganze Sätze beherrscht. | Hoch | Ab R0 beste Epoche und Verlustverlauf protokollieren. Das Auswahlkriterium nur mit Zustimmung ändern. |
| Keiner der Läufe liefert einen lesbaren Satz. | Hoch | Nach R3 anhalten und berichten. |
| Die höhere Lernrate macht das Training instabil. | Mittel | Gradientenbegrenzung bleibt aktiv, nicht endliche Verluste gelten als nicht bestanden. |
| Der Satz ist wörtlich aus dem Korpus gelernt. | Niedrig | Nach Q2 A erlaubt, die README benennt es. |

## Wenn die Antworten vom Standard abweichen

- **Q1 B:** Alle Läufe teilen sich 20 Epochen. R0 entfällt, und die Änderungen gehen gemeinsam in einen einzigen Lauf.
- **Q1 C:** Mit 20 einzelnen Schritten ist ein lesbarer Satz nicht realistisch. Zurück zur Spezifikation.
- **Q1 D:** Das Profil bleibt bei 40 Epochen, Budgettest und Obergrenze der Läufe werden angepasst.
- **Q2 B:** Task 7 vergleicht zusätzlich exakt mit dem vorgegebenen Satz.
- **Q2 C:** Jeder Lauf prüft zusätzlich, dass der Satz nicht im Korpus steht. Task 5 fördert eher wörtliche Wiedergabe und müsste ersetzt werden.
- **Q3 B:** Ein weiterer Task versioniert den Checkpoint und ergänzt die Ausnahme in `.gitignore`.
