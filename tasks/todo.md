# Aufgabenliste: Fachfragen im lokalen Chat V1

Dateien, Entscheidungen und Laufregeln stehen in `tasks/plan.md`. Einen Task erst abhaken, wenn alle Akzeptanzkriterien und die Prüfung erfüllt sind.

## Phase 1: Vom Datensatz zum Checkpoint

- [x] **Task 1: Fragesätze und Kodierung**
  - Die Dateien enthalten 112, 14 und 14 Paare in der festgelegten Verteilung. Die vier unbeantwortbaren Testfragen sind zwei themenfremde und zwei nach fehlenden Details. Das Beispiel „Wer ließ den Ball ankündigen?“ und bloße Umstellungen davon kommen im Test nicht vor.
  - Tests belegen: Keine normalisierte Frage steht in zwei Anteilen, jedes Zitat steht wörtlich in der ersten Erzählung, jedes Test- und Validierungszeichen ist im Inventar.
  - Fehlende oder fehlerhafte Dateien führen zum Abbruch. Ziele sind um ein Zeichen verschoben, die Maske umfasst genau Antwort und Endmarke.
  - Prüfung: `python3 -m unittest tests.test_specialist_data -v`, dazu alle 14 Testfragen gegen Training und Validierung lesen: Sie müssen sich sprachlich deutlich unterscheiden.
  - Abhängigkeiten: keine
- [x] **Task 2: Spezialist trainieren und speichern**
  - Ein Test hält das Profil bei höchstens 1.000.000 Parametern, 1.200 Schritten und 16 Beispielen je Schritt.
  - Ein kurzer Lauf verändert die Gewichte, hat endliche Verluste und speichert den Stand mit dem niedrigsten Validierungsverlust. Die Validierung nutzt immer alle 14 Paare. Die Testdatei wird nicht geöffnet.
  - Die Metrikdatei nennt Parameterzahl, Schritte und beste Epoche. Batches der bisherigen Aufgaben bleiben bitgleich.
  - Prüfung: `python3 -m unittest tests.test_specialist_training tests.test_training -v`
  - Abhängigkeiten: Task 1

## Checkpoint A

- [x] Alle Tests bestehen.
- [x] Der Commit mit den Testfragen liegt vor dem ersten Lauf.
- [x] S1 läuft im Hintergrund auf dem Stand von Task 2.

## Phase 2: Fragen und auswerten

- [x] **Task 3: Fragemodus im Chat**
  - Mit einem Spezialisten-Checkpoint zeigt die Seite Fragemodus und Wissensbereich, sonst die bisherige Oberfläche.
  - Die Generierung endet an der Endmarke oder nach der Höchstzahl neuer Zeichen. Die Antwort enthält weder Frage noch Marken, und jede Frage wird unabhängig von früheren beantwortet.
  - Unbekannte Zeichen und zu lange Fragen ergeben eine verständliche Fehlermeldung. Es gibt keine Ersatzantwort. Bisherige Text-Checkpoints liefern dieselbe Fortsetzung wie zuvor.
  - Prüfung: `python3 -m unittest tests.test_chat_app tests.test_specialist_chat -v`, dazu die Seite mit einem kurz trainierten Checkpoint im Browser ansehen
  - Abhängigkeiten: Task 2
- [x] **Task 4: Auswertung mit Antworten**
  - Ausgabe und JSON-Datei enthalten je Frage Referenz, Fundstelle und unveränderte Antwort sowie den Verlust. Die Einstellungen sind Top-k 1, Temperatur 0,2 und 128 Zeichen.
  - Ein Test belegt, dass Chat und Auswertung nach erneutem Laden dieselben Antworten geben und nur die Frage in die Generierung geht.
  - `visualize.py` und `report.py` verarbeiten einen Spezialisten-Lauf ohne Fehler.
  - Prüfung: `python3 -m unittest tests.test_specialist_evaluation -v`, dann `evaluate.py --split val`, `visualize.py` und `report.py` mit einem kurz trainierten Checkpoint
  - Abhängigkeiten: Task 3

## Checkpoint B

- [x] Alle Tests bestehen.
- [x] Training, Chat und Auswertung funktionieren zusammen mit einem kurz trainierten Checkpoint.
- [x] Die Testfragen wurden noch keinem voll trainierten Modell gestellt.

## Phase 3: Läufe und Nachweis

- [x] **Task 5: Lauf S1 beurteilen**
  - S1 lief vollständig im Budget, mit Seed 42, ohne vorgeladene Gewichte und mit endlichen Verlusten.
  - `tasks/runs.md` nennt Commit, Einstellung, Parameterzahl, Schritte, Laufzeit, beste Epoche und Verluste.
  - Alle 14 Validierungsantworten stehen dort unverändert mit Einzelurteil.
  - Prüfung: Einträge mit der Metrikdatei und der Ausgabe von `evaluate.py --split val` abgleichen
  - Abhängigkeiten: Task 4
- [x] **Task 6 (nur falls S1 die Validierung nicht besteht): Läufe S2 und S3**
  - Beide Läufe weichen nur in der festgelegten Einstellung von S1 ab und sind dokumentiert wie S1.
  - Der Lauf für den Test ist nach der Regel in `tasks/plan.md` gewählt. `configs/specialist.yaml` enthält dessen Einstellung.
  - Es gibt keinen vierten Lauf und keine Änderung an Daten oder Auswahlregel.
  - Prüfung: wie Task 5, für beide Läufe
  - Abhängigkeiten: Task 5
- [x] **Task 7: Einmaliger Test und README**
  - `evaluate.py --split test` läuft einmal mit dem gewählten Checkpoint. Danach liefert ein neu gestarteter Chat über `/api/generate` für alle 14 Fragen dieselben Antworten.
  - Die README nennt Befehle, Umgebung, Parameterzahl, Schritte, Laufzeit, gewählte Epoche und alle Läufe. Sie zeigt alle 14 Fragen mit Referenz, unveränderter Ausgabe und Einzelurteil sowie beide Trefferquoten.
  - Ein verfehltes Ziel ist klar als verfehlt benannt. Unter `outputs/` ist nichts neu versioniert.
  - Prüfung: gesamte Testsuite, Abgleich der Auswertung mit 14 HTTP-Antworten
  - Abhängigkeiten: Task 5 oder Task 6

## Checkpoint: Abschluss

- [x] Jedes der fünf Erfolgskriterien ist belegt oder als verfehlt dokumentiert.
- [ ] Ein Mensch hat die 14 Einzelurteile geprüft.
