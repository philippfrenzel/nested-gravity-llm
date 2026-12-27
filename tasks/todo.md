# Aufgabenliste: Lesbarer Cinderella-Satz

Details, Dateien und Laufablauf stehen in `tasks/plan.md`. Einen Task erst abhaken, wenn alle Akzeptanzkriterien und die Prüfung erfüllt sind.

## Phase 1: Grundlage

- [x] **Task 1: Budgetkonformes Profil und lauffähiger Weg vom Training zum Chat**
  - `configs/cinderella.yaml` ergibt ohne Override höchstens 20 Epochen, 60 Schritte und Batchgröße 16. Ein Test prüft das.
  - Die Chat-Tests erzeugen ihren Checkpoint in einem temporären Verzeichnis. Zweimaliges Laden liefert mit Top-k 1 denselben Text.
  - Alle Tests bestehen in einem frischen Checkout ohne vorhandene Checkpoints.
  - Prüfung: `python3 -m unittest discover -s tests -v`
  - Abhängigkeiten: keine
- [x] **Task 2: Ausgangslauf R0**
  - R0 läuft mit dem Codestand aus Task 1, Seed 42 und ohne vorgeladene Gewichte.
  - Alle Trainings- und Validierungsverluste sind endlich.
  - `tasks/runs.md` enthält alle Angaben aus Schritt 5 des Laufablaufs.
  - Prüfung: Einträge mit `outputs/metrics/nested_gravity_text_char.json` im Worktree abgleichen
  - Abhängigkeiten: Task 1

## Checkpoint A

- [x] Alle Tests bestehen.
- [x] R0 ist dokumentiert und die gemessene Laufzeit passt zur Schätzung. Bei mehr als 45 Minuten zuerst die Ursache klären.

## Phase 2: Verbesserung bis zum lesbaren Satz

- [x] **Task 3: Zentren je Sequenz führen**
  - Bei gleichem Ausgangszustand liefert eine Zeile im 16er-Batch dieselben Logits wie allein (Toleranz 1e-5), mit und ohne Brücken. Der Test schlägt vor der Änderung fehl.
  - Form und Namen in `state_dict` bleiben gleich. Ein Checkpoint im alten Format lässt sich laden.
  - Kausalitäts- und Formtests bestehen. Gradienten sind endlich und ein Trainingsschritt verändert die Gewichte.
  - Prüfung: `python3 -m unittest tests.test_causality tests.test_shapes tests.test_training -v`
  - Abhängigkeiten: Task 1
- [x] **Task 4: Lernrate an das Budget anpassen, Lauf R1**
  - Nur die Lernrate im Cinderella-Profil ändert sich, die Standardwerte in `config.py` bleiben.
  - R1 ist vollständig in `tasks/runs.md` dokumentiert und mit R0 verglichen.
  - Das Urteil nennt jedes Teilkriterium: Satzende, Substantiv, Grammatik, Bezug zum Märchen, keine Schleife.
  - Prüfung: voller Lauf nach dem Laufablauf
  - Abhängigkeiten: Tasks 2 und 3

## Checkpoint B

- [x] Alle Tests bestehen.
- [x] R1 bestanden: Tasks 5 und 6 als „entfällt“ abhaken und mit Task 7 fortfahren. Sonst weiter mit Task 5. (R1 nicht bestanden, weiter mit Task 5.)

## Phase 2b: Nur falls R1 nicht besteht

- [x] **Task 5 (nur falls R1 nicht besteht): Trainingsfenster an Absatzanfängen, Lauf R2**
  - Der neue Parameter `text_anchor_fraction` steht standardmäßig auf 0 und lässt die bisherigen Batches bitgleich. Im Cinderella-Profil steht er auf 0,25.
  - Verankerte Fenster stammen gleichverteilt aus allen Absatzanfängen des Trainingsanteils. Ziele bleiben um ein Zeichen verschoben, Validierung und Test unverändert.
  - R2 ist dokumentiert und beurteilt wie R1.
  - Prüfung: `python3 -m unittest tests.test_training -v`, danach voller Lauf
  - Abhängigkeiten: Task 4
- [x] **Task 6 (nur falls R2 nicht besteht): Lokale Kraft normieren, Lauf R3**
  - Gleiche Nachbarn ergeben unabhängig von ihrer Anzahl dieselbe Kraft. Ein Test mit festen Eingaben belegt das.
  - Die Normierung ist abschaltbar und standardmäßig aus, damit vorhandene Checkpoints gleich rechnen. Kausalität bleibt erhalten.
  - R3 ist dokumentiert und beurteilt wie R1.
  - Prüfung: `python3 -m unittest tests.test_causality tests.test_shapes -v`, danach voller Lauf
  - Abhängigkeiten: Task 5

## Checkpoint C

- [ ] Ein Lauf hat bestanden. Andernfalls anhalten und die vier Ergebnisse mit einem Vorschlag dem Menschen vorlegen. Keinen fünften Lauf starten und die README nicht als Erfolg formulieren.

## Phase 3: Nachweis

- [ ] **Task 7: Satz im Chat nachweisen und dokumentieren**
  - Zwei neu gestartete Chat-Prozesse liefern über `/api/generate` denselben ersten Satz. `evaluate.py` läuft mit demselben Checkpoint durch.
  - Die README zeigt Anfang und unveränderte Ausgabe getrennt und nennt Umgebung, Epochen, Schritte, beste Epoche, Validierungsverlust, alle Läufe und die Änderungen gegenüber R0.
  - Die README behauptet nicht mehr, ein Checkpoint sei vorhanden. Sie zeigt den Trainingsbefehl vor dem Chat-Start. Unter `outputs/` ist nichts neu versioniert.
  - Prüfung: gesamte Testsuite, `evaluate.py` und zwei HTTP-Anfragen an `chat_app.py` mit `Es war einmal`
  - Abhängigkeiten: erster bestandener Lauf aus Task 4, 5 oder 6

## Checkpoint: Abschluss

- [ ] Alle vier Erfolgskriterien der Spezifikation sind belegt.
- [ ] Ein Mensch hat den Satz als lesbar bestätigt.
