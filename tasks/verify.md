Commit: 06c144b7a03dd0b5625aad87133f9c7657cdc7ac

# Verifikation nach dem Beheben des Ship-Blockers: Lesbarer Cinderella-Satz (Issue #3, Route `feature`)

**Ergebnis: Blocked.** Der Ship-Blocker (unsicheres `torch.load` im Chat) ist behoben und nachgewiesen. Alle Tests bestehen. Das Ziel des Issues bleibt unerreicht: Der Chat erzeugt keinen lesbaren Satz.

Umgebung: Python 3.12.3, PyTorch 2.16.0+cpu aus `/tmp/ng-lib`. Vor allen Befehlen: `export PYTHONPATH=/tmp/ng-lib OMP_NUM_THREADS=1`. Alles lief in einem frischen Export von HEAD (`git archive HEAD | tar -x -C /tmp/vf4`).

## Befehle und Ergebnisse

| Prüfung | Befehl | Ergebnis |
|---|---|---|
| Testsuite | `python3 -m unittest discover -s tests -v` | 28 von 28 bestanden in 4,3 s, keine übersprungen (neu: `test_loading_a_tampered_checkpoint_does_not_run_its_code`) |
| Gegenprobe zum neuen Test | in einer Kopie `chat_app.py:94` auf `weights_only=False` gesetzt, dann `python3 -m unittest tests.test_chat_app` | der neue Test schlägt wie erwartet fehl („loading the checkpoint executed code from the file“), die 3 anderen bestehen |
| Build | keiner definiert; ersatzweise alle 18 `.py` mit `ast.parse` gelesen | ohne Syntaxfehler |
| Linter | im Projekt nicht konfiguriert; `ruff check --no-cache .` mit den Regeln dieses Hosts, nur zur Information | 66 Meldungen, gleiche Anzahl wie im letzten Bericht |
| Typprüfung | im Projekt nicht konfiguriert | nicht ausgeführt |
| Training | `python3 train.py --config configs/cinderella.yaml --epochs 3 --seed 42 --checkpoint-path outputs/checkpoints/rerun.pt` | 123 s, Exit 0; Gewichte per `torch.equal` identisch mit `cinderella_r3.pt`. Bewusst 3 statt 20 Epochen: R3 hatte sein Optimum in Epoche 2 |
| Auswertung | `python3 evaluate.py --checkpoint outputs/checkpoints/rerun.pt --task text --split val` | Exit 0, Verlust 1,6395, Perplexität 5,153, 2,365 Bit pro Zeichen |
| Chat | `python3 chat_app.py --checkpoint outputs/checkpoints/rerun.pt --port 8741 --temperature 0.2 --top-k 1 --max-new-tokens 128`, dann POST `/api/generate` mit `{"prompt":"Es war einmal"}` | in zwei neu gestarteten Prozessen je HTTP 200 mit derselben Ausgabe, wortgleich mit R3, **kein Satzende** |
| Manipulierter Checkpoint | `python3 chat_app.py --checkpoint tampered.pt --port 8742` (Datei legt beim Entpacken eine Markierungsdatei an) | Abbruch mit `UnpicklingError`, Markierungsdatei nicht angelegt |

Ausgabe nach `Es war einmal`, unverändert:

```text
 ein das seiten und den Schuh an der Prinz fand der Prinz das allen das als der Prinz und den Schuh an der Prinz fand der Prinz 
```

## Erfolgskriterien der Spezifikation

| Kriterium | Stand | Beleg |
|---|---|---|
| 1 Budget, Seed, endliche Verluste, beste Epoche 1 bis 20 | erfüllt | `test_cinderella_profile_stays_within_training_budget`; Läufe R0 bis R3 in `tasks/runs.md` |
| 2 Lesbarer Satz mit Satzende | **nicht erfüllt** | Chat-Ausgabe oben |
| 3 Reproduzierbar und in der README belegt | teilweise | Ausgabe reproduzierbar; die README dokumentiert Läufe und Fehlschlag ehrlich, ein Nachweis eines lesbaren Satzes ist ohne bestandenen Lauf nicht möglich |
| 4 Testsuite, Kausalität, Formen, übrige Aufgaben | erfüllt | 28 von 28 Tests |

## Prüfung der Prüfungen

`git diff main...HEAD -- tests configs`: kein Test gelöscht, übersprungen oder gelockert. Seit dem letzten Bericht kamen in `tests/` nur der Test zum manipulierten Checkpoint und `weights_only=True` in `tests/test_training.py:284` hinzu. Alle `torch.load`-Aufrufe im Repository nutzen jetzt `weights_only=True`. `requirements.txt` verlangt `torch>=2.6.0`; die Untergrenze selbst wurde nicht getestet, nur 2.16.0. CI- und Lint-Konfiguration gibt es nicht. Kein Test fiel als instabil auf; die Suite lief einmal.

## Fixable

Keine.

## Blocked

- **Kriterium 2, lesbarer Satz:** Die vier im Plan erlaubten Läufe sind verbraucht (`tasks/runs.md`), Checkpoint C verlangt Stopp und Rückfrage. Die Chat-Ausgabe auf diesem Commit hat weiterhin kein Satzende. Weitere Wege (Checkpoint-Auswahl ändern, Korpus vergrößern, weitere Läufe erlauben) brauchen eine menschliche Entscheidung.
- **Kriterium 3 und Task 7, Nachweis in der README:** Setzt laut Plan einen bestandenen Lauf voraus.
- **Menschliche Bestätigung des Satzes:** Nicht möglich, solange kein Satz vorliegt.
