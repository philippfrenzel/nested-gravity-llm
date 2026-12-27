Commit: 2929dda4044ac657ee027c933a4d3446d7a3eb07

# Verifikation nach Fix-Runde 1: Lesbarer Cinderella-Satz (Issue #3, Route `feature`)

**Ergebnis: Blocked.** Code und Tests sind in Ordnung, die Fix-Runde ändert das Trainingsverhalten nicht. Das Ziel des Issues bleibt unerreicht: Der Chat erzeugt keinen lesbaren Satz.

Umgebung: Python 3.12.3, PyTorch 2.16.0+cpu aus `/tmp/ng-lib`. Vor allen Befehlen: `export PYTHONPATH=/tmp/ng-lib OMP_NUM_THREADS=1`. Alles lief in einem frischen Export von HEAD (`git archive HEAD | tar -x -C /tmp/vf3`).

## Befehle und Ergebnisse

| Prüfung | Befehl | Ergebnis |
|---|---|---|
| Testsuite | `python3 -m unittest discover -s tests -v` (Befehl aus der Spezifikation) | 27 von 27 bestanden in 3,9 s, keine übersprungen (vorher 23; neu sind die 4 Tests der Fix-Runde) |
| Build | keiner definiert; ersatzweise alle `.py` mit `ast.parse` gelesen | ohne Syntaxfehler |
| Linter | im Projekt nicht konfiguriert; `ruff check --no-cache .` mit den Regeln dieses Hosts, nur zur Information | 66 Meldungen wie im letzten Bericht, keine neuen durch die Fix-Runde |
| Typprüfung | im Projekt nicht konfiguriert | nicht ausgeführt |
| Training | `python3 train.py --config configs/cinderella.yaml --epochs 3 --seed 42 --checkpoint-path outputs/checkpoints/rerun.pt` | 125 s, Exit 0; gespeicherte Gewichte per `torch.equal` identisch mit `cinderella_r3.pt` (Validierung im Konstruktor und neue Leerprüfung ändern die Batches nicht) |
| Auswertung | `python3 evaluate.py --checkpoint outputs/checkpoints/rerun.pt --task text --split val` | Exit 0, Perplexität 5,153, 2,365 Bit pro Zeichen |
| Chat | `python3 chat_app.py --checkpoint outputs/checkpoints/rerun.pt --port 8731 --temperature 0.2 --top-k 1 --max-new-tokens 128`, dann POST `/api/generate` mit `{"prompt":"Es war einmal"}` | HTTP 200, Ausgabe wortgleich mit R3, **kein Satzende** |

Ausgabe nach `Es war einmal`, unverändert:

```text
 ein das seiten und den Schuh an der Prinz fand der Prinz das allen das als der Prinz und den Schuh an der Prinz fand der Prinz 
```

## Erfolgskriterien der Spezifikation

| Kriterium | Stand | Beleg |
|---|---|---|
| 1 Budget, Seed, endliche Verluste, beste Epoche 1 bis 20 | erfüllt | `test_cinderella_profile_stays_within_training_budget`; Checkpoints R0 bis R3 (siehe `tasks/runs.md`) |
| 2 Lesbarer Satz mit Satzende | **nicht erfüllt** | Chat-Ausgabe oben |
| 3 Reproduzierbar und in der README belegt | teilweise | Neutraining ergibt bitgleiche Gewichte und dieselbe Ausgabe; README-Nachweis fehlt |
| 4 Testsuite, Kausalität, Formen, übrige Aufgaben | erfüllt | 27 von 27 Tests |

## Prüfung der Prüfungen

`git diff main...HEAD -- tests configs`: kein Test gelöscht, übersprungen oder gelockert. Die entfernten Zeilen in `tests/test_chat_app.py` ersetzen den vorher vorausgesetzten Checkpoint durch einen im Test erzeugten; die Zusicherungen blieben gleich. `configs/cinderella.yaml` ändert nur das Profil (Lernrate, Anker, Normierung), wie im Plan vorgesehen. Die Fix-Runde (6437164, 417cb1f) fügt nur Tests und eine Eingabeprüfung hinzu. CI- und Lint-Konfiguration gibt es nicht. Kein Test fiel als instabil auf; die Suite lief einmal.

## Fixable

Keine.

## Blocked

- **Kriterium 2, lesbarer Satz:** Die vier im Plan erlaubten Läufe sind verbraucht (`tasks/runs.md`), Checkpoint C verlangt Stopp und Rückfrage. Der erneute Lauf auf diesem Commit bestätigt die Ausgabe ohne Satzende. Weitere Wege (Checkpoint-Wahl ändern, Korpus vergrößern, weitere Läufe erlauben) brauchen eine menschliche Entscheidung.
- **Kriterium 3 und Task 7, Nachweis in der README:** Setzt laut Plan einen bestandenen Lauf voraus. `README.md` (Abschnitt „Lokaler Chat") nennt weiterhin einen enthaltenen Checkpoint, der nicht im Repository liegt; das stand schon auf `main`.
- **Menschliche Bestätigung des Satzes:** Nicht möglich, solange kein Satz vorliegt.
