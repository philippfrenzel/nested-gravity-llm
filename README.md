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
Cinderella-Textes fort; es ist kein dialogtrainiertes Sprachmodell. Das Repository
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
Chat liest außerdem die Textdatei, deren Pfad (`text_path`) im Checkpoint steht. Deshalb
weiterhin nur Checkpoints aus vertrauenswürdiger Quelle verwenden.

**Stand der Textqualität:** Mit dem aktuellen Profil entstehen Wörter aus dem Märchen,
aber noch kein lesbarer Satz (siehe [Cinderella-Profil](#cinderella-profil)). Für echte
Dialoge müsste das Modell auf einem größeren Dialogkorpus trainiert werden.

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

- Fehlt die Datei unter `text_path`, trainiert `train.py` ohne Warnung auf einem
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
- CSV/JSON-Metriken unter `outputs/metrics/`
- PNG-Plots unter `outputs/plots/`
- Statischer HTML-Report mit Vergleichstabelle und Artefakt-Galerie über `python report.py`; Ausgabe: `outputs/report.html`
- `configs/default.yaml` verwendet bewusst nur ein flaches YAML-kompatibles `key: value`-Format, damit keine zusätzliche YAML-Bibliothek nötig ist

## Tests

```bash
python -m unittest discover -s tests -v
```
