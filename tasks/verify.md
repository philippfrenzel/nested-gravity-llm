Commit: a024a3e497079b025cb1739010b2aa5604739fbb

# Verifikation: Lesbarer Cinderella-Satz (Issue #3, Route `feature`)

**Ergebnis: Blocked.** Code und Tests sind in Ordnung, aber das Ziel des Issues ist nicht erreicht: Keiner der vier Läufe erzeugt einen lesbaren Satz.

Umgebung: Python 3.12.3, PyTorch 2.16.0+cpu aus `/tmp/ng-lib`. Vor allen Befehlen: `export PYTHONPATH=/tmp/ng-lib OMP_NUM_THREADS=1`. Alles lief in einem frischen Export von HEAD (`git archive HEAD`) unter `/tmp`.

## Befehle und Ergebnisse

| Prüfung | Befehl | Ergebnis |
|---|---|---|
| Testsuite, ohne vorhandene Checkpoints | `python3 -m unittest tests.<modul> -v`, je ein Prozess für `test_causality`, `test_chat_app`, `test_shapes`, `test_training` (alle Module unter `tests/`; nicht als ein `discover`-Aufruf) | 23 von 23 bestanden (3 + 3 + 6 + 11), keine übersprungen |
| Build | keiner definiert; ersatzweise alle `.py` mit `ast.parse` gelesen | ohne Syntaxfehler |
| Linter | im Projekt nicht konfiguriert; `ruff check --no-cache .` mit den Regeln dieses Hosts, nur zur Information | 66 Meldungen, auf `main` 65. Neu: C408 (`dict()`-Aufruf) in `tests/test_shapes.py`. Kein Projektstandard, daher kein Befund |
| Typprüfung | im Projekt nicht konfiguriert | nicht ausgeführt |
| Regressionstest gegen alten Code | `tests/test_causality.py` von HEAD auf dem Code von `main` | `test_batch_rows_do_not_influence_each_other` schlägt dort wie erwartet fehl (0,028 ohne, 0,053 mit Brücken; Grenze 1e-5) |
| Training | `python3 train.py --config configs/cinderella.yaml --epochs 3 --seed 42 --checkpoint-path outputs/checkpoints/rerun.pt` | 135 s; Verluste der Epochen 1 und 2 und die gespeicherten Gewichte (Epoche 2) sind identisch mit R3 |
| Auswertung | `python3 evaluate.py --checkpoint outputs/checkpoints/cinderella_r<n>.pt --task text --split val` für R1 bis R3 | Exit 0; Verluste 1,6342, 1,6487 und 1,6395 wie in `tasks/runs.md` |
| Chat | `python3 chat_app.py --checkpoint … --port … --temperature 0.2 --top-k 1 --max-new-tokens 128`, dann POST `/api/generate` mit `Es war einmal`, je zwei neue Prozesse für R0 bis R3 | HTTP 200, je Checkpoint zweimal dieselbe Ausgabe, wortgleich mit `tasks/runs.md`, **nirgends ein Satzende** |

Ausgabe von R3 (aktuelles Profil) nach `Es war einmal`, unverändert:

```text
 ein das seiten und den Schuh an der Prinz fand der Prinz das allen das als der Prinz und den Schuh an der Prinz fand der Prinz 
```

## Erfolgskriterien der Spezifikation

| Kriterium | Stand | Beleg |
|---|---|---|
| 1 Budget, Seed, endliche Verluste, beste Epoche 1 bis 20 | erfüllt | Budgettest; Checkpoints nennen Seed 42, `epochs: 20` und beste Epoche 15, 3, 2, 2. Verluste bis zur besten Epoche in den Checkpoints endlich, spätere nur laut `tasks/runs.md` |
| 2 Lesbarer Satz mit Satzende | **nicht erfüllt** | Chat-Ausgaben von R0 bis R3 |
| 3 Reproduzierbar und in der README belegt | teilweise | Ausgabe nach Neuladen identisch; README unverändert, der Nachweis fehlt |
| 4 Testsuite, Kausalität, Formen, übrige Aufgaben | erfüllt | 23 von 23 Tests |

## Prüfung der Prüfungen

`git diff main...HEAD -- tests`: kein Test gelöscht, übersprungen oder gelockert. `tests/test_chat_app.py` erzeugt seinen Checkpoint jetzt selbst, die Zusicherungen blieben gleich. CI- und Lint-Konfiguration gibt es nicht. Kein Test fiel als instabil auf; jeder lief auf HEAD einmal.

## Fixable

Keine.

## Blocked

- **Kriterium 2, lesbarer Satz:** Die vier im Plan erlaubten Läufe sind verbraucht (`tasks/runs.md`), Checkpoint C verlangt Stopp und Rückfrage. Weitere Wege brauchen eine Entscheidung: Checkpoint nicht mehr nach niedrigstem Validierungsverlust wählen (ändert Kriterium 1), das Korpus vergrößern oder weitere Läufe erlauben. Ob einer davon zum Satz führt, ist nicht getestet.
- **Kriterium 3 und Task 7, Nachweis in der README:** Setzt laut Plan einen bestandenen Lauf voraus. Unabhängig davon nennt `README.md` weiterhin einen „vorhandenen“ und einen „enthaltenen“ Checkpoint (Abschnitt „Lokaler Chat“), der nicht im Repository liegt. Das stand schon auf `main` und lässt sich auch ohne bestandenen Lauf korrigieren, falls gewünscht.
- **Menschliche Bestätigung des Satzes:** Nicht möglich, solange kein Satz vorliegt.
