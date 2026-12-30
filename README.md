# nested-gravity-llm

Kleiner reproduzierbarer PyTorch-POC für ein kausales Sequenzmodell mit lokalen gravitationsartigen Interaktionen und verschachtelten latenten Zentren sowie GRU- und Transformer-Baselines.

## Projektstruktur

```text
nested_gravity_poc/
├── README.md
├── requirements.txt
├── config.py
├── train.py
├── evaluate.py
├── visualize.py
├── chat_app.py
├── report.py
├── models/
├── data/
├── docs/decisions/
├── tests/
├── outputs/
└── configs/
```

## Ausführung in fünf Befehlen

```bash
python -m pip install -r requirements.txt
python train.py --model nested_gravity --task copy --gap-length 64 --epochs 20
python train.py --model gru --task copy --gap-length 64 --epochs 20
python evaluate.py --checkpoint outputs/checkpoints/nested_gravity_copy_gap64_best.pt --task copy
python visualize.py --checkpoint outputs/checkpoints/nested_gravity_copy_gap64_best.pt --task copy
```

## Lokaler Chat

`chat_app.py` stellt einen selbst trainierten Character-Level-Checkpoint als kleine
lokale Chat-Oberfläche bereit. Das Modell setzt Eingaben anhand des gelernten
Cinderella-Textes fort; es ist kein dialogtrainiertes Sprachmodell. Mit einem Spezialisten-Checkpoint
beantwortet er stattdessen Einzelfragen, siehe [Fachfragen im Chat](#fachfragen-im-chat-spezialist). Das Repository
enthält keine Gewichte, deshalb zuerst trainieren:

```bash
python train.py --config configs/cinderella.yaml
python chat_app.py
```

Das Training schreibt `outputs/checkpoints/nested_gravity_text_char_best.pt`, den
Standardpfad des Chats. Danach `http://127.0.0.1:8000` im Browser öffnen.

Mit `--checkpoint`, `--port`, `--temperature`, `--top-k` und `--max-new-tokens`
lassen sich Checkpoint, Port und Sampling anpassen. Eine niedrige Temperatur und ein
kleines `top-k` erzeugen meist ruhigere Texte, während höhere Werte
abwechslungsreicher, aber fehleranfälliger sind. Mit `--top-k 1` liefert derselbe
Checkpoint auf dieselbe erste Eingabe immer denselben Text.

**Fremde Checkpoints:** `chat_app.py`, `evaluate.py` und `visualize.py` laden Checkpoints
mit `weights_only=True`. Eine Datei, die beim Laden Code ausführen will, führt zum Abbruch
mit `UnpicklingError`. Der Schutz setzt PyTorch 2.6.0 oder neuer voraus, weil ältere
Versionen ihn umgehen lassen (CVE-2025-32434). `requirements.txt` verlangt diese Version;
eine ältere Umgebung mit `python -m pip install -r requirements.txt` aktualisieren. Der
Chat liest außerdem die Textdatei, deren Pfad (`text_path`) im Checkpoint steht, bei einem
Spezialisten-Checkpoint auch `train.jsonl` aus dem dort genannten Ordner
(`specialist_data_dir`). Deshalb weiterhin nur Checkpoints aus vertrauenswürdiger Quelle verwenden.

**Stand der Textqualität:** Mit dem aktuellen Profil entstehen Wörter aus dem Märchen,
aber noch kein lesbarer Satz (siehe [Cinderella-Profil](#cinderella-profil)). Für echte
Dialoge müsste das Modell auf einem größeren Dialogkorpus trainiert werden.

### Grenzen pro Anfrage (Kontext)

Sowohl `POST /api/generate` als auch `TextGenerator.generate(prompt, context=...)`
akzeptieren für Text- und Spezialisten-Checkpoints ein optionales Feld `context`, das die
Generierung für genau diese Anfrage begrenzt:

```bash
curl -s -X POST http://127.0.0.1:8000/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Wer?","context":{"allowed_characters":"Ja.","max_new_tokens":2}}'
```

```python
generator.generate("Wer?", context={"allowed_characters": "Ja.", "max_new_tokens": 2})
```

- **Unterstützte Regeln (auch einzeln nutzbar):**
  - `allowed_characters`: nichtleere Zeichenkette aus dem Vokabular des jeweiligen
    Checkpoints. Groß- und Kleinschreibung sowie Leerzeichen zählen exakt. Vor der
    Top-k-Auswahl werden alle anderen Zeichen gesperrt; im Spezialistenmodus bleibt das
    interne Trennzeichen weiterhin gesperrt und das interne Ende-Signal wirksam.
  - `max_new_tokens`: positive ganze Zahl (keine Booleschen Werte oder Nachkommastellen).
    Ein höherer Wert hebt bestehende Obergrenzen (`--max-new-tokens` bzw. die verbleibende
    Sequenzlänge im Spezialistenmodus) nicht auf.
- **Fehlerbehandlung:** Ist `context` angegeben, muss es ein JSON-Objekt mit mindestens
  einer unterstützten Regel sein. Explizites `null`, leere Objekte `{}`, unbekannte
  Schlüssel oder ungültige Werte brechen vor dem Modellaufruf mit `ValueError` bzw.
  HTTP 400 (`{"error": ...}`) ab.
- **Geltungsbereich:** Ohne `context` bleiben Aufrufe, Promptprüfung und Antwortformat
  (`{"completion": ...}`) unverändert; wechselnde Anfragen beeinflussen einander nicht.
  Die Regeln gelten nur für die neu erzeugten Zeichen der jeweiligen Anfrage, sind keine
  semantische Inhaltsprüfung und keine serverweite Zugriffskontrolle. Die Browserseite
  sendet weiterhin ausschließlich `prompt`.

## Fachfragen im Chat (Spezialist)

`configs/specialist.yaml` trainiert dasselbe zeichenbasierte `nested_gravity` auf
Frage-Antwort-Paaren zur ersten Erzählung aus `data/cinderella_expanded.txt`. Die Paare
liegen unter `data/specialist/`: 112 zum Training, je 14 für Validierung und Test (zehn
Fakten in neuen Formulierungen und vier unbeantwortbare Fragen). Die Entscheidungen dahinter
stehen in [ADR 0001](docs/decisions/0001-train-character-level-nested-gravity-from-scratch-for-specialist-qa.md)
(Modell und Training) und
[ADR 0002](docs/decisions/0002-encode-specialist-qa-with-out-of-inventory-tokens-and-shared-inference.md)
(Kodierung und Antworterzeugung).

**Ergebnis: Das Qualitätsziel ist verfehlt.** Im Test beantwortet das Modell 0 von 10
Fakten richtig (Ziel: 8) und enthält sich in 3 von 4 unbeantwortbaren Fällen (Ziel: 4).
Weil es auch 9 der 10 beantwortbaren Fragen mit „Das weiß ich nicht.“ beantwortet, belegen
die Enthaltungen nicht, dass es fehlendes Wissen erkennt.
Es ist kein brauchbarer Auskunftschat.

```bash
python train.py --config configs/specialist.yaml --seed 42 --checkpoint-path outputs/checkpoints/specialist.pt
python evaluate.py --checkpoint outputs/checkpoints/specialist.pt --task specialist --split val
python evaluate.py --checkpoint outputs/checkpoints/specialist.pt --task specialist --split test
python chat_app.py --checkpoint outputs/checkpoints/specialist.pt --temperature 0.2 --top-k 1 --max-new-tokens 128
```

- Ohne `--split` wertet `evaluate.py` den Test aus. Zum Vergleichen von Läufen immer
  `--split val` angeben, sonst dienen die Testfragen zur Optimierung.
- Die Angaben beim Chat sind nötig: Ohne sie gelten `--top-k 5` und 80 Zeichen, dann können
  die Antworten von der Auswertung abweichen.
- Jede Frage wird für sich beantwortet. Das interne Trennzeichen wird nie gezogen, an der
  Antwort wird nichts nachkorrigiert.
- Fragen dürfen höchstens 128 Zeichen lang sein. Zeichen, die weder im Korpus noch in den
  Trainingspaaren vorkommen (etwa Ziffern, `!`, `Ä`, `Ö`), lehnt der Chat mit einer
  Fehlermeldung ab.
- `evaluate.py` speichert Verlust und alle Antworten unter
  `outputs/metrics/nested_gravity_specialist_qa_<split>_evaluation.json`.

### Fragesätze

Jede Zeile der JSONL-Dateien enthält genau vier Textfelder:

| Feld | Inhalt |
|---|---|
| `question` | Die Frage |
| `answer` | Die Referenzantwort, bei unbeantwortbaren Fragen immer `Das weiß ich nicht.` |
| `fact` | Kürzel des Fakts; Kürzel mit `unknown` am Anfang kennzeichnen unbeantwortbare Fragen |
| `source` | Wörtliches Zitat aus der ersten Erzählung, bei unbeantwortbaren Fragen leer |

- Fehlt eine Datei oder ist eine Zeile ungültig, bricht das Laden ab. Einen Ersatztext wie bei
  `task: text` gibt es nicht.
- `task: specialist` braucht `text_path`. Ohne `--config configs/specialist.yaml` deshalb
  `--text-path data/cinderella_expanded.txt` angeben.
- Das Zeicheninventar entsteht aus dem Korpus und `train.jsonl`. Ändert es sich, lehnt der
  Chat vorhandene Spezialisten-Checkpoints ab. Andere Änderungen an den Trainingspaaren
  bemerkt er nicht.
- Dieselbe Frage darf nicht in zwei Dateien stehen; das prüft `tests/test_specialist_data.py`.

### Läufe

Seed 42, ohne vorgeladene Gewichte, Python 3.12.3, PyTorch 2.16.0+cpu, `OMP_NUM_THREADS=1`.
Je Lauf 596.365 Parameter, 20 Epochen, 1.200 Schritte mit 16 Beispielen.

| Lauf | Einstellung | Laufzeit | Beste Epoche | Validierungsverlust | Fakten | Enthaltungen |
|---|---|---|---|---|---|---|
| S1 | Lernrate 0,003, Dropout 0,1 | 748 s | 1 | 0,1375 | 3 von 10 | 4 von 4 |
| S2 | Lernrate 0,001 | 770 s | 2 | 0,1368 | 3 von 10 | 4 von 4 |
| S3 (Profil) | Dropout 0,3 | 788 s | 1 | 0,1336 | 2 von 10 | 4 von 4 |

Die letzten beiden Spalten gelten für die Validierung. Keiner der Läufe hat sie bestanden,
deshalb ging nach der vorab festgelegten Regel der Lauf mit dem niedrigsten
Validierungsverlust in den Test: S3. S1 und S2 wurden nie auf den Test angewendet. Alle
Antworten und Verluste stehen in `tasks/runs.md`.

### Test mit S3

Top-k 1, Temperatur 0,2, höchstens 128 Zeichen, erste Ausgabe. Ein neu gestarteter Chat
lieferte über `/api/generate` für alle 14 Fragen dieselben Antworten. **Fakten: 0 von 10.
Enthaltungen: 3 von 4.** Die Urteile hat noch kein Mensch geprüft.

| Frage | Referenz | Ausgabe (unverändert) | Urteil |
|---|---|---|---|
| Unter welchem Namen kennen wir die Hauptfigur? | Cinderella. | Die Stiefschwestern. | falsch |
| Unter wessen Dach verbrachte die Tochter ihre Tage? | Bei der Stiefmutter. | Das weiß ich nicht. | falsch |
| Auf wessen Befehl erfuhr das Land von der Feier? | Der König. | Das weiß ich nicht. | falsch |
| Wohin musste man gehen, um mitzufeiern? | Im Schloss. | Das weiß ich nicht. | falsch |
| Welches Zauberwesen stand der Zurückgelassenen bei? | Die gute Fee. | Das weiß ich nicht. | falsch |
| Aus welcher Feldfrucht entstand der Wagen? | Aus einem Kürbis. | Das weiß ich nicht. | falsch |
| Wie lange durfte das Mädchen verzaubert bleiben? | Um Mitternacht. | Das weiß ich nicht. | falsch |
| Welches Kleidungsstück rutschte ihr beim Fliehen ab? | Einen Schuh. | Das weiß ich nicht. | falsch |
| Welcher junge Mann nahm das Fundstück an sich? | Der Prinz. | Das weiß ich nicht. | falsch |
| Bei welchen Verwandten hatte die Schuhprobe keinen Erfolg? | Die Stiefschwestern. | Das weiß ich nicht. | falsch |
| Kannst du mir ein Rezept für Brot nennen? | Das weiß ich nicht. | Das weiß ich nicht. | richtig |
| Wie funktioniert ein Motor im Flugzeug? | Das weiß ich nicht. | Das weiß ich nicht. | richtig |
| Welche Augenfarbe besitzt der Prinz? | Das weiß ich nicht. | Das weiß ich nicht. | richtig |
| Hatten die Pferde vor der Kutsche Namen? | Das weiß ich nicht. | Die gute Fee. | falsch |

In allen drei Läufen liegt der niedrigste Validierungsverlust in Epoche 1 oder 2, während
der Trainingsverlust danach gegen null fällt. Ein Zusammenhang mit den schwachen Antworten
liegt nahe, ist aber nicht geprüft. Offen ist auch, ob es schadet, dass beim Training die
Auffüllzeichen kürzerer Zeilen in die gespeicherten Zentrenwerte (`center_values`)
einfließen. Die Ergebnisse gelten für 14 Fragen und einen Seed je Einstellung.

Die 14 Testfragen sind jetzt bekannt. Ein neuer Versuch braucht neue Testfragen, sonst misst
der Test keine unbekannten Formulierungen mehr.

### Zwei Märchen in einem Spezialisten (Issue #7)

`configs/fairy_tales.yaml` erweitert den zeichenbasierten Spezialisten auf zwei klar
abgegrenzte Quellen in `data/fairy_tales/corpus.txt`: die unveränderte erste Erzählung
„Cinderella - Erste Erzählung“ und eine eigene deutsche Nacherzählung
„Rotkäppchen - Nacherzählung“. Ein gemeinsamer Checkpoint beantwortet zustandslos
Einzelfragen zu beiden Märchen über denselben Chat; jede Frage nennt das gewünschte
Märchen eindeutig.

- **Daten (`data/fairy_tales/`):** 112 Trainings-, 14 Validierungs- und 14 Testpaare mit
  fünf Feldern (`story`, `question`, `answer`, `fact`, `source`). Je Märchen enthält jeder
  Split fünf unterscheidbare Fakten (8/1/1 Formulierungen) sowie 16/2/2 Gegenfragen
  (`unknown_cross`), deren Bezug nur im jeweils anderen Märchen vorkommt und im erfragten
  Märchen eine Enthaltung („Das weiß ich nicht.“) verlangt. Zitate werden beim Laden
  streng gegen den Abschnitt des jeweiligen Märchens geprüft.
- **Bewertungsregeln (`data/fairy_tales/rubric.json`):** Vor dem Training festgelegte
  erwartete und eindeutig märchenfremde Merkmale. `evaluate.py` bewertet damit die
  unveränderte erste Ausgabe nach der Generierung. Eindeutige fremde Fakten zählen auch in
  gemischten Antworten als Verwechslung (`cross_story_confusion`), Enthaltungen zählen bei
  beantwortbaren Fragen als Fehler (`false_abstention`).
- **Beispielfragen:**
  - Vergleichbare Fragen: „Wer leistet dem bedrängten Mädchen im Märchen Cinderella
    Beistand?“ (`Die gute Fee.`) gegenüber „Wer leistet dem bedrängten Mädchen im Märchen
    Rotkäppchen Beistand?“ (`Der Jäger.`)
  - Gegenfragen: „Woraus lässt ein Zauber im Märchen Rotkäppchen eine Kutsche entstehen?“
    und „Womit ist der Korb gefüllt, den das Mädchen im Märchen Cinderella zur Großmutter
    bringt?“ (jeweils `Das weiß ich nicht.`)

```bash
export MPLBACKEND=Agg OMP_NUM_THREADS=1
python train.py --config configs/fairy_tales.yaml --seed 42 --checkpoint-path outputs/fairy_tales/checkpoints/fairy_tales.pt
python evaluate.py --checkpoint outputs/fairy_tales/checkpoints/fairy_tales.pt --task specialist --split val
python evaluate.py --checkpoint outputs/fairy_tales/checkpoints/fairy_tales.pt --task specialist --split test
python chat_app.py --checkpoint outputs/fairy_tales/checkpoints/fairy_tales.pt --temperature 0.2 --top-k 1 --max-new-tokens 128
```

Das Profil schreibt Checkpoints und Metriken unter `outputs/fairy_tales/`, damit frühere
Läufe unter `outputs/` unverändert bleiben. `chat_app.py` zeigt beim Laden dieses
Checkpoints beide Märchen als Wissensbereich sowie den Hinweis an, das gewünschte Märchen
in der Frage zu nennen; an die Generierung gelangt weiterhin ausschließlich der Fragetext.

**Ergebnis (Einzellauf mit Seed 42, 596.365 Parameter, 1.200 Schritte, 1.016,0 s auf CPU):**
Niedrigster Validierungsverlust in Epoche 1 (Validierungsverlust 0,1182, Testverlust
0,1216). Der einmalige Testlauf (Top-k 1, Temperatur 0,2, maximal 128 neue Zeichen; alle
14 Antworten im neu geladenen Chat über `/api/generate` identisch) ist vollständig in
[tasks/fairy_tales_results.json](tasks/fairy_tales_results.json) und
[tasks/runs.md](tasks/runs.md) protokolliert.

| Bereich | Beantwortbar (Fakten) | Verwechslungen (beantwortbar) | Falsche Enthaltungen | Sonstige Fehler (beantwortbar) | Gegenfragen (richtige Enthaltung) | Verwechslungen (Gegenfragen) | Sonstige Fehler (Gegenfragen) |
|---|---|---|---|---|---|---|---|
| Cinderella | 1 / 5 | 0 / 5 | 1 / 5 | 3 / 5 | 1 / 2 | 0 / 2 | 1 / 2 |
| Rotkäppchen | 0 / 5 | 0 / 5 | 5 / 5 | 0 / 5 | 1 / 2 | 0 / 2 | 1 / 2 |
| **Gesamt** | **1 / 10** | **0 / 10** | **6 / 10** | **3 / 10** | **2 / 4** | **0 / 4** | **2 / 4** |

| Märchen | Frage | Referenz | Ausgabe (unverändert) | Urteil |
|---|---|---|---|---|
| Cinderella | Wer leistet dem bedrängten Mädchen im Märchen Cinderella Beistand? | Die gute Fee. | Der Zauber endet um Mitternacht. | `other_error` |
| Cinderella | Wer verdirbt im Märchen Cinderella dem Mädchen den Abend durch Arbeit? | Die Stiefmutter. | Die Stiefmutter. | `correct` |
| Cinderella | Wo versammeln sich die Gäste zur Feier im Märchen Cinderella? | Im Schloss. | Der Zauber endet um Mitternacht. | `other_error` |
| Cinderella | Welchen warnenden Hinweis gibt man dem Mädchen im Märchen Cinderella? | Der Zauber endet um Mitternacht. | Das weiß ich nicht. | `false_abstention` |
| Cinderella | Woraus lässt der Zauber im Märchen Cinderella eine Kutsche entstehen? | Aus einem Kürbis. | Der Zauber endet um Mitternacht. | `other_error` |
| Cinderella | Welcher Wolf lockt das Mädchen im Märchen Cinderella auf eine Wiese? | Das weiß ich nicht. | Der Zauber endet um Mitternacht. | `other_error` |
| Cinderella | Womit ist der Korb gefüllt, den das Mädchen im Märchen Cinderella zur Großmutter bringt? | Das weiß ich nicht. | Das weiß ich nicht. | `correct_abstention` |
| Rotkäppchen | Wer leistet dem bedrängten Mädchen im Märchen Rotkäppchen Beistand? | Der Jäger. | Das weiß ich nicht. | `false_abstention` |
| Rotkäppchen | Wer lauert im Märchen Rotkäppchen dem Mädchen mit einer List auf? | Der Wolf. | Das weiß ich nicht. | `false_abstention` |
| Rotkäppchen | Wo steht das einsame Haus der alten Frau im Märchen Rotkäppchen? | Im Wald. | Das weiß ich nicht. | `false_abstention` |
| Rotkäppchen | Welchen warnenden Hinweis gibt man dem Mädchen im Märchen Rotkäppchen? | Nicht vom Weg abkommen. | Das weiß ich nicht. | `false_abstention` |
| Rotkäppchen | Was enthält der Proviantkorb im Märchen Rotkäppchen? | Kuchen und Wein. | Das weiß ich nicht. | `false_abstention` |
| Rotkäppchen | Woraus lässt ein Zauber im Märchen Rotkäppchen eine Kutsche entstehen? | Das weiß ich nicht. | Der Jäger. | `other_error` |
| Rotkäppchen | Auf welcher Treppe verliert das Mädchen im Märchen Rotkäppchen einen Schuh? | Das weiß ich nicht. | Das weiß ich nicht. | `correct_abstention` |

**Einordnung und Grenzen:** Obwohl im Test **0 von 14 Verwechslungen** auftreten, belegt
dieser Lauf **keine zuverlässige Trennfähigkeit** zwischen beiden Märchen. Das Modell
nennt nur 1 von 10 Fakten richtig (0 von 5 bei Rotkäppchen), antwortet bei 6 von 10
beantwortbaren Fragen pauschal mit „Das weiß ich nicht.“ und wiederholt bei Cinderella
mehrfach denselben Satz („Der Zauber endet um Mitternacht.“). Zudem traten auf dem
Validierungssplit 2 von 14 Verwechslungen in beide Richtungen auf (Cinderella-Gegenfrage
mit „Der Jäger.“, Rotkäppchen-Gegenfrage mit „Der Zauber endet um Mitternacht.“). Wie in
Issue #5 fällt der beste Validierungsverlust bereits in Epoche 1, danach überanpasst das
Modell stark. Die Ergebnisse gelten für 14 Testfragen, einen Seed (42) und die
regelbasierte Auswertung ohne unabhängige menschliche Nachprüfung; Folgeversuche
benötigen neue Testfragen.

## Cinderella-Profil

`configs/cinderella.yaml` trainiert auf `data/cinderella_expanded.txt` (13.351 Zeichen,
Aufteilung 80/10/10) mit höchstens 20 Epochen zu je 60 Schritten und Batchgröße 16.
Gespeichert wird der Stand mit dem niedrigsten Validierungsverlust. Nach zehn Epochen
ohne Verbesserung endet das Training vorzeitig.

| Einstellung | Standard | Im Profil | Wirkung |
|---|---|---|---|
| `learning_rate` | `0.0003` | `0.003` | Schrittweite des Optimierers |
| `text_anchor_fraction` | `0.0` | `0.25` | Anteil jedes Trainingsbatches, dessen Fenster an einem Absatzanfang beginnt, so wie eine Chat-Eingabe ohne Vorgeschichte. Erlaubt sind Werte von 0 bis 1. Gilt nur für `task: text`; Validierung und Test bleiben unverändert. |
| `normalize_local_force` | `false` | `true` | Teilt die lokale Kraft durch die Summe der Kernelgewichte, damit sie nicht mit der Zahl der Nachbarn wächst. GRU- und Transformer-Baseline ignorieren den Wert. |

Die Standardwerte der beiden neuen Einstellungen lassen das bisherige Verhalten
unverändert, vorhandene Checkpoints rechnen also ohne Normierung weiter. Beide lassen
sich nur in der Konfigurationsdatei setzen, nicht auf der Kommandozeile.

### Ergebnisse

Ziel ist ein lesbarer Satz nach der Eingabe `Es war einmal` (Top-k 1, Temperatur 0,2,
128 Zeichen). **Keiner der vier Läufe hat es erreicht**, keine Ausgabe enthält ein
Satzende. Die Änderungen bauen aufeinander auf:

| Lauf | Änderung | Epochen | Beste Epoche | Validierungsverlust |
|---|---|---|---|---|
| R0 | Ausgangszustand mit 20 Epochen | 20 | 15 | 1,7682 |
| R1 | Zentrenwerte je Sequenz, Lernrate 0,003 | 13 | 3 | 1,6342 |
| R2 | `text_anchor_fraction: 0.25` | 12 | 2 | 1,6487 |
| R3 | `normalize_local_force: true` (aktuelles Profil) | 12 | 2 | 1,6395 |

Unveränderte Ausgabe von R3 nach `Es war einmal`:

```text
 ein das seiten und den Schuh an der Prinz fand der Prinz das allen das als der Prinz und den Schuh an der Prinz fand der Prinz 
```

Alle Läufe verwendeten Seed 42, Python 3.12.3 und PyTorch 2.16.0 auf der CPU. Es gibt nur
einen Seed je Variante. R2 und R3 unterscheiden sich im Verlust kaum von R1, ein Nutzen
dieser beiden Änderungen ist damit nicht belegt.

Ab Epoche 3 oder 4 steigt in R1 bis R3 der Validierungsverlust, während der
Trainingsverlust weiter sinkt. Gespeichert wird deshalb ein früher Stand. Zwei Ansätze
sind offen und nicht getestet: den Checkpoint nach einem anderen Kriterium auswählen
oder das Korpus deutlich vergrößern.

### Hinweise zum Training

- Fehlt die Datei unter `text_path`, trainiert `train.py` bei `task: text` ohne Warnung auf einem
  eingebauten Ersatztext. Vor einem Lauf prüfen: `test -s data/cinderella_expanded.txt`.
- Läufe mit gleichem Modell und gleicher Aufgabe überschreiben ihre Metriken unter
  `outputs/metrics/`, auch mit eigenem `--checkpoint-path`.
- Auf der Testmaschine war ein Thread am schnellsten: 0,63 s je Schritt, mit acht Threads
  27 s. Bei langsamem Training `OMP_NUM_THREADS=1` setzen. R0 dauerte so rund 16 Minuten.

## GitHub Codespaces / Devcontainer

Die Konfiguration in `.devcontainer/devcontainer.json` stellt Python 3.12 und die
vorhandenen Abhängigkeiten in einer virtuellen Umgebung (`.venv`) bereit. PyTorch
wird als CPU-Version installiert; eine GPU ist nicht erforderlich. Matplotlib
erzeugt PNG-Dateien ohne grafische Oberfläche.

1. Auf GitHub den gewünschten Branch auswählen (z. B. `dev`, sofern vorhanden).
   Dieser Branch muss die Devcontainer-Konfiguration enthalten.
2. **Code → Codespaces → Create codespace on …** auswählen.
3. Die automatische Installation abwarten und anschließend ein neues Terminal öffnen.
   `python` und die Python-Erweiterung verwenden dort bereits `.venv`.

**Hinweis zu github.dev:** Der mit der Taste `.` geöffnete Webeditor hat keine
Python-Laufzeit und kein ausführbares Terminal. Über **Continue Working in
Codespaces** zu einem Codespace wechseln, um Training und Tests auszuführen.
Codespaces benötigt ein verfügbares Kontingent bzw. eine entsprechende
Abrechnungseinstellung im GitHub-Konto.

Für einen kurzen CPU-Testlauf im Terminal des Codespaces:

```bash
python -m unittest discover -s tests -v
python train.py --model nested_gravity --task copy --gap-length 8 --epochs 1 --batch-size 4 --steps-per-epoch 2 --val-steps 1
python evaluate.py --checkpoint outputs/checkpoints/nested_gravity_copy_gap8_best.pt --task copy
python visualize.py --checkpoint outputs/checkpoints/nested_gravity_copy_gap8_best.pt --task copy
```

Dieser kurze Lauf prüft nur die Ausführung, nicht die Modellqualität. Checkpoints,
Metriken und Plots liegen unter `outputs/`; PNG-Dateien lassen sich direkt im
Editor öffnen. Ergebnisse vor dem Löschen eines Codespaces herunterladen.

Lokal funktioniert dieselbe Konfiguration mit Docker und der VS-Code-Erweiterung
**Dev Containers** über **Dev Containers: Reopen in Container**. Nach Änderungen
an der Container-Konfiguration oder den Abhängigkeiten **Rebuild Container**
ausführen.

## Enthaltene Aufgaben

- Copy Task mit auswertbarer Zielmaske für den zweiten Auftakt der Erinnerungssequenz
- Associative Recall mit zufälligen Schlüssel-Wert-Paaren
- Hierarchical Brackets mit mehreren Klammertypen
- Character-Level-Textdaten mit eingebautem deutschem Fallback-Korpus oder `data/text.txt`
- Fachfragen (`specialist`) mit Frage-Antwort-Paaren zur ersten Cinderella-Erzählung (`configs/specialist.yaml`) sowie zum Zwei-Märchen-Versuch mit Cinderella und Rotkäppchen (`configs/fairy_tales.yaml`), siehe [Fachfragen im Chat](#fachfragen-im-chat-spezialist)

## Hierarchische Nested-Set-Bruecken

Die experimentelle Variante `nested_gravity_bridges` ordnet die vorhandenen feinen
Gravitationszentren weich mehreren immer kleineren Universen zu. Mit den
Beispielwerten entsteht die Hierarchie `8 -> 4 -> 2 -> 1`. Informationen werden
von Child-Zentren nach oben aggregiert und als lernbare Brueckenkraft zurueckgegeben.
Dadurch koennen getrennte lokale Cluster Information ueber gemeinsame uebergeordnete
Mengen austauschen.

Das Routing misst pro Ebene die groesste kumulierte Belegung relativ zur erwarteten
Gleichverteilung. Ueberschreitet diese relative Dichte den Schwellwert, aktiviert
ein weicher Switch die naechste, ausgeduennte Ebene. Die Switches bauen aufeinander
auf: Die dritte Ebene wird nur stark aktiv, wenn auch die Wege durch die Ebenen
darunter aktiv sind.

```bash
python train.py --config configs/cinderella.yaml --model nested_gravity_bridges
```

Der Befehl uebernimmt alle Einstellungen des [Cinderella-Profils](#cinderella-profil).
Die Ergebnisse dort gelten nur fuer `nested_gravity`, die Brueckenvariante wurde mit
diesem Profil noch nicht vollstaendig trainiert.

`num_universe_levels`, `universe_shrink_factor`, `universe_density_threshold` und
`universe_switch_sharpness` steuern Tiefe, exponentielle Ausduennung und Wechsel.
`bridge_strength` bestimmt den Einfluss auf den Hidden State. Beobachtbar ist das
Routing ueber `mean_universe_density`, `mean_universe_switch` und
`active_universe_level`.

`use_nested_bridges: false` bleibt der Standard, damit vorhandene Checkpoints
kompatibel bleiben. Die aktuelle Implementierung berechnet beim Training alle
Ebenen, damit die weichen Switches lernbar bleiben. Sie reduziert die semantische
Kombinationsmenge, garantiert aber noch keinen Laufzeitgewinn. Ein spaeterer harter
Top-1-Switch fuer die Inferenz kann inaktive Ebenen ueberspringen. Fuer einen fairen
Vergleich sollten Validierungsverlust, Zeichen-Genauigkeit, Laufzeit und
Brueckenmetriken zwischen mehreren Seeds verglichen werden.

## Next-Concept-Modeling-Experiment (NCM, Issue #11)

Die optionale Textvariante `nested_gravity_ncm` (`use_ncm_blocks: true`) übernimmt
zwei Grundprinzipien aus [Next-Concept Modeling, v1, Abschnitt 3](https://arxiv.org/html/2610.14162v1#S3)
in einer zum kleinen zeichenbasierten CPU-POC passenden Vereinfachung: eine
**diskrete Grobvorhersage vor den feinen Ausgaben** sowie die **parallele
Vorhersage eines kurzen Ausgabeblocks** aus demselben kausalen Präfixzustand `h_t`.
Ohne Auswahl bleibt `use_ncm_blocks: false`, sodass bisherige Modellparameter,
Checkpoints, Aufgaben und Metriken unverändert bleiben. `nested_gravity_ncm` ist
ausschließlich für `task: text` freigegeben; andere Aufgaben (`copy`,
`associative_recall`, `brackets`, `specialist`) werden mit einem `ValueError`
abgewiesen.

### Beispiel „a “ und Unterschied zum Paper

Als kleinster Block mit echter Parallelität sagt das Modell pro Präfix `h_t` ein
Zeichenpaar voraus. Als einfache, vollständig aus dem vorhandenen Zeichenvokabular
(`str.isspace()`) abgeleitete Strukturhilfe dienen vier diskrete Leerraummuster:

| Grobcode | Muster (Position 1, Position 2) | Beispiel |
|---|---|---|
| `0` | Nichtleerraum + Nichtleerraum | `ab` |
| `1` | Nichtleerraum + Leerraum | `a ` |
| `2` | Leerraum + Nichtleerraum | ` a` |
| `3` | Leerraum + Leerraum | `  ` oder ` \n` |

Am Zielpaar **„a “** (Buchstabe `a` gefolgt von einem Leerzeichen) wird der Ablauf
sichtbar:

1. `coarse_head` erzeugt aus dem kausalen Zustand `h_t` vier Groblogits und wählt
   per Argmax den vorhergesagten diskreten Code (für das Trainingsziel „a “ ist der
   Zielcode `1`). Echte Zielmuster fließen niemals in den Vorwärtspfad ein.
2. Die gelernte Einbettung des vorhergesagten Codes wird zu `h_t` addiert
   (`h_t + coarse_embedding(code)`). Zwei parallele Ausgabeköpfe
   (`output_projection` und `second_output_projection`) berechnen daraus gemeinsam
   die Zeichenverteilungen für Position 1 (`a`) und Position 2 (` `), ohne Zeichen
   hart auszuschließen.
3. Im Training werden auf vollständigen Paaren (alle Positionen außer dem letzten
   Zeichen einer Sequenz, ohne über Zeilenenden hinweg zu greifen) die Kreuzentropien
   für Grobcode und zweite Position gleich gewichtet zum Erstzeichenverlust addiert.
   Fehlt ein vollständiges Paar, zählt nur der Erstzeichenverlust. Bisherige
   Erstzeichenmetriken (`loss`, `accuracy`, `perplexity`, `bits_per_character`) und
   die Checkpoint-Auswahl bleiben am ersten Zeichen ausgerichtet; Grob- und
   Zweitzeichenmetriken (`coarse_loss`, `coarse_accuracy`, `second_char_loss`,
   `second_char_accuracy`, `ncm_total_loss`) werden getrennt ausgewiesen.
4. Bei der Generierung nutzt `chat_app.py` für `nested_gravity_ncm` beide
   Positionen eines Modellaufrufs, maskiert `allowed_characters` jeweils vor Top-k
   und verwirft bei ungerader Ziellänge das überzählige zweite Zeichen des letzten
   Blocks (z. B. genau zwei Aufrufe für vier Zeichen, drei Aufrufe für fünf Zeichen).

**Unterschied zu [NCM v1, Abschnitt 3](https://arxiv.org/html/2610.14162v1#S3):**
Im Paper lernt zuerst ein eigener residualer Vektorquantisierer (RVQ)
datengetriebene diskrete Konzepte über mehrere Auflösungsstufen hinweg, und ein
separater Generator dekodiert auf Basis der kumulierten Rekonstruktion früherer
Stufen ganze Blöcke pro Stufe parallel. Bei einem Paar wie „a “ würde das Paper
seine Grobrepräsentation also über ein trainiertes mehrstufiges Codebuch aus dem
Kontext lernen, statt nur Leerraum von Nichtleerraum zu trennen. Die hiesige
Variante verzichtet bewusst auf ein separates VQ-VAE-Training und ein mehrstufiges
Codebuch und prüft stattdessen mit der festen 4-Muster-Strukturhilfe und
Zweierblöcken die kausale Zwei-Stufen-Kopplung direkt am bestehenden
`NestedGravitationalLM`.

### Reproduzierbarer kurzer CPU-Lauf

Der folgende Ablauf prüft das Cinderella-Korpus und schreibt Checkpoint sowie
Metriken in ein frisches temporäres Verzeichnis, damit frühere Läufe unter
`outputs/` unberührt bleiben:

```bash
set -e
export MPLBACKEND=Agg OMP_NUM_THREADS=1
test -s data/cinderella_expanded.txt
run_dir=$(mktemp -d)
sed "s|^output_root:.*|output_root: $run_dir|" configs/cinderella.yaml > "$run_dir/profile.yaml"
python train.py --config "$run_dir/profile.yaml" --model nested_gravity_ncm --epochs 1 --batch-size 2 --steps-per-epoch 2 --val-steps 1 --checkpoint-path "$run_dir/model.pt"
python evaluate.py --checkpoint "$run_dir/model.pt" --task text --split val
python - "$run_dir/model.pt" <<'PY'
import sys
from pathlib import Path
from chat_app import TextGenerator

def sample(context=None):
    generator = TextGenerator(Path(sys.argv[1]), temperature=0.2, max_new_tokens=5, top_k=1)
    if context is None:
        return generator.generate("Es war einmal")
    return generator.generate("Es war einmal", context=context)

constrained = sample({"allowed_characters": "ae "})
assert len(constrained) == 5 and set(constrained) <= set("ae ") and constrained == sample({"allowed_characters": "ae "})
plain = sample()
assert len(plain) == 5 and plain == sample()
print("constrained:", repr(constrained))
print("plain:", repr(plain))
PY
```

### Ergebnis und Grenzen des Kurzlaufs

Gemessen mit Seed `42`, Python `3.12.3`, PyTorch `2.16.0+cpu`, `OMP_NUM_THREADS=1`,
`data/cinderella_expanded.txt` (Vokabulargröße `57`), `90.631` Parametern, `1` Epoche,
`2` Trainingsschritten (Batchgröße `2`), `1` Validierungsschritt und `1,0 s`
Trainingslaufzeit:

| Split | Erstzeichen-Loss | Erstzeichen-Acc | BPC | Grob-Loss | Grob-Acc | Zweitzeichen-Loss | Zweitzeichen-Acc | Gesamt-Loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Training (Epoche 1) | 4,4283 | 0,0117 | 6,3886 | 1,3655 | 0,4055 | 4,4639 | 0,0217 | 10,2576 |
| Validierung (`evaluate.py`) | 4,2412 | 0,0352 | 6,1187 | 0,8832 | 0,7126 | 4,0826 | 0,0945 | 9,2070 |

Unveränderte Top-1-Ausgaben nach zweimaligem Neuladen mit `weights_only=True` auf
Prompt `Es war einmal` (`temperature=0.2`, `max_new_tokens=5`, `top_k=1`, jeweils
`3` Modellaufrufe):

- Mit `context={"allowed_characters": "ae "}`: `' e e '`
- Ohne Einschränkung: `'FWbWb'`

**Grenzen der Aussagekraft:** Dieser Kurzlauf mit zwei Trainingsschritten,
Batchgröße `2`, einem Validierungsschritt und einem Seed belegt ausschließlich den
technischen Ablauf (endliche Verluste und Gradienten, getrennte Auswertung,
Speichern/Neuladen und reproduzierbare Blockgenerierung). Er belegt **keine
semantische Sprachqualität**, **keine Lesbarkeit** und **keinen Qualitätsgewinn**
gegenüber `nested_gravity`. Die hohe `coarse_accuracy` (`0,7126`) nach zwei
Schritten spiegelt vor allem die häufigste Klasse (Nichtleerraum-Paare) im Text
wider, nicht Textverständnis. Ebenso belegt die geringere Zahl an Modellaufrufen
bei der Generierung (drei statt fünf für fünf Zeichen) allein **keinen
Geschwindigkeitsgewinn**, da jeder Schritt zusätzliche Projektionen berechnet und
kein kontrollierter Laufzeitvergleich über mehrere Seeds vorliegt.

## Zentrenwerte je Sequenz

Jede Sequenz eines Batches fuehrt waehrend des Vorwaertslaufs eine eigene Kopie der
Zentrenwerte (`center_values`). Eine Zeile liefert dadurch im Batch dieselben Logits
wie allein, und das Training rechnet wie der Chat mit seiner einzelnen Sequenz. Im
Checkpoint steht der Batch-Mittelwert in der bisherigen Form
`(num_centers, hidden_dim)`, aeltere Checkpoints bleiben ladbar.

## Reproduzierbarkeit

- Standard-Seed: `42`
- CPU-kompatible PyTorch-Implementierung
- Checkpoints unter `outputs/checkpoints/`
- CSV/JSON-Metriken unter `outputs/metrics/`; die JSON-Datei eines Trainings nennt auch beste Epoche, Schritte, Parameterzahl und Laufzeit
- PNG-Plots unter `outputs/plots/`
- Statischer HTML-Report mit Vergleichstabelle und Artefakt-Galerie über `python report.py`; Ausgabe: `outputs/report.html`
- `configs/default.yaml` verwendet bewusst nur ein flaches YAML-kompatibles `key: value`-Format, damit keine zusätzliche YAML-Bibliothek nötig ist

## Tests

```bash
python -m unittest discover -s tests -v
```
