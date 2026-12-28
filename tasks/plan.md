Source spec: SPEC-specialist.md
Source issue: #5 Small Language Model

# Implementierungsplan: Fachfragen im lokalen Chat V1

## Überblick

Das vorhandene zeichenbasierte `nested_gravity` lernt aus 112 Frage-Antwort-Paaren zur ersten Cinderella-Erzählung und beantwortet im Chat einzelne Fragen. Zuerst entstehen Daten, Training, Chat und Auswertung, danach folgen höchstens drei volle Läufe. Der Plan gilt für die Standardantworten Q1 bis Q5 (jeweils A).

## Befunde aus der Codebasis

Gemessen am Stand `25ef1fe`, ohne Training und ohne Codeänderung.

| Befund | Folge für den Plan |
|---|---|
| Alle 28 bestehenden Tests bestehen in rund 4 s. | Das ist die Ausgangsbasis für jeden Task. |
| Das Zeicheninventar stammt aus dem Korpus (57 Zeichen). `?`, `Ä`, `Ö`, `!`, `q`, `x`, `y` und Ziffern fehlen. Der Chat lehnt heute jede Eingabe mit Fragezeichen ab. | Task 1 bildet das Inventar aus Korpus und Trainingspaaren. |
| Fehlt der Text, nimmt `CharacterTextDataset` still einen Ersatztext. | Der neue Datenlader bricht stattdessen ab. |
| `evaluate.py` berechnet nur Verluste und erzeugt keine Antworten. | Task 4 ergänzt Antworten über den Generierungspfad des Chats. |
| In R1 bis R3 lag der niedrigste Validierungsverlust schon in Epoche 2 oder 3, die Ausgaben waren unlesbar. | Das ist das Hauptrisiko, weil die Spezifikation dieselbe Auswahlregel vorschreibt. |
| Mit `hidden_dim` 192 hat das Modell rund 596.000 Parameter und braucht 0,85 s je Schritt (16 Zeilen, 96 Zeichen, 1 Thread). Mit 256 sind es 1.092.557 Parameter. | Das Profil nutzt 192. Ein Lauf dauert rund 15 bis 20 Minuten. |

## Entscheidungen

- **Datensatz mit zehn Fakten.** Training: 8 Fragen je Fakt und 32 unbeantwortbare (112). Validierung und Test: je eine neue Frage pro Fakt und 4 unbeantwortbare (je 14). Alle Paare eines Fakts haben dieselbe kurze Antwort, alle unbeantwortbaren „Das weiß ich nicht.“. Mehr Fakten hieße weniger Varianten je Fakt.
- **Drei JSONL-Dateien** unter `data/specialist/` mit `question`, `answer`, `fact` und `source` (wörtliches Zitat aus der ersten Erzählung, leer bei unbeantwortbaren Fragen). Das Training öffnet die Testdatei nie.
- **Kodierung `Frage <Trenner> Antwort <Ende>`.** Beide Marken sind Token-Nummern außerhalb des Zeicheninventars und lassen sich daher nicht eintippen. Die Tokenisierung bleibt zeichenweise.
- **Verlust nur auf Antwort und Endmarke.** Kürzere Zeilen werden rechts aufgefüllt und maskiert. Das Modell selbst bleibt unverändert.
- **Neue Aufgabe `specialist`** neben `text`. Alte Checkpoints und der Fortsetzungsmodus ändern sich nicht.
- **Der Test läuft genau einmal.** Zwischen den Läufen entscheidet nur die Validierung, sonst würden die Testfragen zur Optimierung dienen.
- **Höchstens drei Läufe, alle mit Seed 42.** Ich lese Q5 als Obergrenze je Lauf. Alle Läufe werden dokumentiert. Gilt das Budget für alle zusammen, entfällt Task 6.

## Läufe

| Lauf | Einstellung | Wann |
|---|---|---|
| S1 | `hidden_dim` 192, Lernrate 0,003, Dropout 0,1 | immer |
| S2 | wie S1, Lernrate 0,001 | nur falls S1 die Validierung nicht besteht |
| S3 | wie S1, Dropout 0,3 | gleichzeitig mit S2 |

Jeder Lauf hat 20 Epochen zu 60 Schritten mit Batchgröße 16. **Validierung bestanden** heißt: mindestens 8 von 10 Fakten richtig und 4 von 4 Enthaltungen, beurteilt nach den Kriterien 2 und 3 der Spezifikation.

Bestehen S2 und S3, zählt der Lauf mit dem niedrigeren Validierungsverlust. Besteht keiner, geht der Lauf mit dem niedrigsten Validierungsverlust aus S1 bis S3 in den Test, und das Ergebnis wird als verfehlt dokumentiert.

## Abhängigkeiten

```text
Task 1 Daten und Kodierung
  └── Task 2 Training ──── S1 kann hier im Hintergrund starten
        └── Task 3 Fragemodus im Chat
              └── Task 4 Auswertung mit Antworten
                    └── Task 5 Lauf S1 beurteilen
                          ├── bestanden ─────────────────────── Task 7 Test und Nachweis
                          └── nicht bestanden: Task 6 (S2, S3) ── Task 7
```

## Umgebung

`torch` fehlt im System-Python. Auf dieser Maschine liegt PyTorch 2.16.0 (CPU) unter `/tmp/ng-lib`. Fehlt das Verzeichnis, die Pakete mit `pip install --target <lib>` außerhalb des Repositorys installieren.

```bash
export PYTHONPATH=/tmp/ng-lib OMP_NUM_THREADS=1
python3 -m unittest discover -s tests -v
```

Jeden Lauf aus einem committeten Stand in einem eigenen `git worktree` starten, weil Läufe sonst ihre Metriken gegenseitig überschreiben. S2 und S3 laufen parallel mit je einem Thread.

## Tasks

### Phase 1: Vom Datensatz zum Checkpoint

#### Task 1: Fragesätze und Kodierung

Die 140 Paare entstehen und werden vor jedem Training committet. Ein Datenlader prüft und kodiert sie.

**Akzeptanzkriterien:**
- [ ] Die Dateien enthalten 112, 14 und 14 Paare in der festgelegten Verteilung. Die vier unbeantwortbaren Testfragen sind zwei themenfremde und zwei nach fehlenden Details. Das Beispiel „Wer ließ den Ball ankündigen?“ und bloße Umstellungen davon kommen im Test nicht vor.
- [ ] Tests belegen: Keine normalisierte Frage steht in zwei Anteilen, jedes Zitat steht wörtlich in der ersten Erzählung, jedes Test- und Validierungszeichen ist im Inventar.
- [ ] Fehlende oder fehlerhafte Dateien führen zum Abbruch. Ziele sind um ein Zeichen verschoben, die Maske umfasst genau Antwort und Endmarke.

**Prüfung:** `python3 -m unittest tests.test_specialist_data -v`, dazu alle 14 Testfragen gegen Training und Validierung lesen: Sie müssen sich sprachlich deutlich unterscheiden.
**Abhängigkeiten:** keine
**Dateien:** `data/specialist/{train,val,test}.jsonl`, `data/specialist.py`, `tests/test_specialist_data.py`
**Umfang:** M

#### Task 2: Spezialist trainieren und speichern

`train.py` trainiert die Aufgabe `specialist` mit dem neuen Profil. Das Laden der Daten wandert in eine gemeinsame Funktion für alle Skripte.

**Akzeptanzkriterien:**
- [ ] Ein Test hält das Profil bei höchstens 1.000.000 Parametern, 1.200 Schritten und 16 Beispielen je Schritt.
- [ ] Ein kurzer Lauf verändert die Gewichte, hat endliche Verluste und speichert den Stand mit dem niedrigsten Validierungsverlust. Die Validierung nutzt immer alle 14 Paare. Die Testdatei wird nicht geöffnet.
- [ ] Die Metrikdatei nennt Parameterzahl, Schritte und beste Epoche. Batches der bisherigen Aufgaben bleiben bitgleich.

**Prüfung:** `python3 -m unittest tests.test_specialist_training tests.test_training -v`
**Abhängigkeiten:** Task 1
**Dateien:** `train.py`, `config.py`, `configs/specialist.yaml`, `tests/test_specialist_training.py`
**Umfang:** M

### Checkpoint A
- [ ] Alle Tests bestehen.
- [ ] Der Commit mit den Testfragen liegt vor dem ersten Lauf.
- [ ] S1 läuft im Hintergrund auf dem Stand von Task 2.

### Phase 2: Fragen und auswerten

#### Task 3: Fragemodus im Chat

Der Chat erkennt am Checkpoint, ob er Fragen beantwortet oder Text fortsetzt.

**Akzeptanzkriterien:**
- [ ] Mit einem Spezialisten-Checkpoint zeigt die Seite Fragemodus und Wissensbereich, sonst die bisherige Oberfläche.
- [ ] Die Generierung endet an der Endmarke oder nach der Höchstzahl neuer Zeichen. Die Antwort enthält weder Frage noch Marken, und jede Frage wird unabhängig von früheren beantwortet.
- [ ] Unbekannte Zeichen und zu lange Fragen ergeben eine verständliche Fehlermeldung. Es gibt keine Ersatzantwort. Bisherige Text-Checkpoints liefern dieselbe Fortsetzung wie zuvor.

**Prüfung:** `python3 -m unittest tests.test_chat_app tests.test_specialist_chat -v`, dazu die Seite mit einem kurz trainierten Checkpoint im Browser ansehen
**Abhängigkeiten:** Task 2
**Dateien:** `chat_app.py`, `tests/test_specialist_chat.py`
**Umfang:** S

#### Task 4: Auswertung mit Antworten

`evaluate.py --task specialist` erzeugt zu jeder Frage die Antwort über den Generierungspfad des Chats.

**Akzeptanzkriterien:**
- [ ] Ausgabe und JSON-Datei enthalten je Frage Referenz, Fundstelle und unveränderte Antwort sowie den Verlust. Die Einstellungen sind Top-k 1, Temperatur 0,2 und 128 Zeichen.
- [ ] Ein Test belegt, dass Chat und Auswertung nach erneutem Laden dieselben Antworten geben und nur die Frage in die Generierung geht.
- [ ] `visualize.py` und `report.py` verarbeiten einen Spezialisten-Lauf ohne Fehler.

**Prüfung:** `python3 -m unittest tests.test_specialist_evaluation -v`, dann `evaluate.py --split val`, `visualize.py` und `report.py` mit einem kurz trainierten Checkpoint
**Abhängigkeiten:** Task 3
**Dateien:** `evaluate.py`, `visualize.py`, `report.py`, `tests/test_specialist_evaluation.py`
**Umfang:** M

### Checkpoint B
- [ ] Alle Tests bestehen.
- [ ] Training, Chat und Auswertung funktionieren zusammen mit einem kurz trainierten Checkpoint.
- [ ] Die Testfragen wurden noch keinem voll trainierten Modell gestellt.

### Phase 3: Läufe und Nachweis

#### Task 5: Lauf S1 beurteilen

**Akzeptanzkriterien:**
- [ ] S1 lief vollständig im Budget, mit Seed 42, ohne vorgeladene Gewichte und mit endlichen Verlusten.
- [ ] `tasks/runs.md` nennt Commit, Einstellung, Parameterzahl, Schritte, Laufzeit, beste Epoche und Verluste.
- [ ] Alle 14 Validierungsantworten stehen dort unverändert mit Einzelurteil.

**Prüfung:** Einträge mit der Metrikdatei und der Ausgabe von `evaluate.py --split val` abgleichen
**Abhängigkeiten:** Task 4
**Dateien:** `tasks/runs.md`
**Umfang:** S

#### Task 6 (nur falls S1 die Validierung nicht besteht): Läufe S2 und S3

**Akzeptanzkriterien:**
- [ ] Beide Läufe weichen nur in der festgelegten Einstellung von S1 ab und sind dokumentiert wie S1.
- [ ] Der Lauf für den Test ist nach der Regel oben gewählt. `configs/specialist.yaml` enthält dessen Einstellung.
- [ ] Es gibt keinen vierten Lauf und keine Änderung an Daten oder Auswahlregel.

**Prüfung:** wie Task 5, für beide Läufe
**Abhängigkeiten:** Task 5
**Dateien:** `configs/specialist.yaml`, `tasks/runs.md`
**Umfang:** S

#### Task 7: Einmaliger Test und README

**Akzeptanzkriterien:**
- [ ] `evaluate.py --split test` läuft einmal mit dem gewählten Checkpoint. Danach liefert ein neu gestarteter Chat über `/api/generate` für alle 14 Fragen dieselben Antworten.
- [ ] Die README nennt Befehle, Umgebung, Parameterzahl, Schritte, Laufzeit, gewählte Epoche und alle Läufe. Sie zeigt alle 14 Fragen mit Referenz, unveränderter Ausgabe und Einzelurteil sowie beide Trefferquoten.
- [ ] Ein verfehltes Ziel ist klar als verfehlt benannt. Unter `outputs/` ist nichts neu versioniert.

**Prüfung:** gesamte Testsuite, Abgleich der Auswertung mit 14 HTTP-Antworten
**Abhängigkeiten:** Task 5 oder Task 6
**Dateien:** `README.md`, `tasks/runs.md`
**Umfang:** S

### Checkpoint: Abschluss
- [ ] Jedes der fünf Erfolgskriterien ist belegt oder als verfehlt dokumentiert.
- [ ] Ein Mensch hat die 14 Einzelurteile geprüft.

## Risiken

| Risiko | Auswirkung | Umgang |
|---|---|---|
| Der niedrigste Validierungsverlust liegt zu früh, bevor die Antworten lesbar sind. | Hoch | Eine feste Antwort je Fakt, Dropout, S2 und S3. Die Auswahlregel nur mit Zustimmung ändern. |
| Das Modell erkennt neue Formulierungen oder unbeantwortbare Fragen nicht. Vier von vier Enthaltungen lassen keinen Fehler zu. | Hoch | Acht unterschiedliche Fragen je Fakt und 32 unbeantwortbare, darunter solche mit Wörtern aus der Erzählung. Ein verfehltes Ziel ehrlich berichten. |
| Testfragen ähneln Trainingsfragen zu stark. | Mittel | Automatischer Dublettentest und vollständiges Lesen in Task 1. |
| 14 Fragen und ein Seed sagen wenig über andere Fragen aus. | Mittel | Die README benennt diese Grenze. |

## Wenn die Antworten vom Standard abweichen

- **Q1 B oder C:** Task 1 nutzt die andere Quelle. Bei C beginnt die Umsetzung erst, wenn der Text vorliegt.
- **Q2 B oder C:** Tasks 2 bis 6 passen nicht mehr. Spezifikation und Plan neu erstellen.
- **Q3 B:** Die Schwelle steigt für Validierung und Test auf 10 von 10.
- **Q3 C:** Der Test enthält drei Fragen, die je zwei Fakten verknüpfen. Datensatz und Beurteilung in Task 1 und 5 ändern sich.
- **Q4 B:** Unbeantwortbare Fragen und die Schwelle dafür entfallen. Die Anteile werden neu berechnet.
- **Q5 B:** Größe und Schrittzahl steigen. Vor S1 die Zeit je Schritt messen und das Profil danach festlegen.
