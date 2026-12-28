Commit: d62d0b8bf504b5e6d7a72077795abefd670f8a98

# Verify: Issue #5, Fachfragen im lokalen Chat V1

Route: feature. Kriterien: SPEC-specialist.md. Basis: `main` (f52d312). Umgebung: `export PYTHONPATH=/tmp/ng-lib OMP_NUM_THREADS=1`, Python 3.12, PyTorch 2.16.0+cpu.

## Befehle und Ergebnisse

| Prüfung | Ergebnis |
|---|---|
| `python3 -m unittest discover -s tests -v` | 58 Tests, OK, 18 s. Eine ResourceWarning (visualize.py:58, nicht geschlossene CSV, Zeile stammt aus `main`) |
| `python3 -W error -m compileall -q -f *.py data models tests` | OK. Einen Build-Schritt hat das Projekt nicht. |
| Linter, Typprüfung | Im Projekt nicht eingerichtet. `ruff check --select F,E9`: nur F401 in data/synthetic.py:3, schon in `main`. Mit den ruff-Regeln dieser Maschine 84 Meldungen (`main`: 66), überwiegend Stil (UP006, UP035, I001); kein Projektmaßstab. |
| `train.py` mit configs/specialist.yaml, Seed 42, `--epochs 2`, eigener output_root | 77 s. Verluste beider Epochen wie in tasks/runs.md (S3), gespeicherte Gewichte bitgleich mit specialist_s3.pt. Der volle Lauf mit 20 Epochen wurde nicht wiederholt. |
| `evaluate.py --split val` für S1, S2, S3 | Verluste 0,1375 / 0,1368 / 0,1336; je 14 von 14 Zeilen wie in tasks/runs.md |
| `evaluate.py --task specialist --split test` (nachtrainierter S3-Stand) | Verlust 0,1779; 14 von 14 Zeilen wie in der README. Nur Nachprüfung, nichts wurde danach ausgewählt oder geändert. |
| Neu gestarteter `chat_app.py`, 14 Testfragen über `/api/generate` | 14 von 14 Antworten gleich der Auswertung. Leere Frage, unbekannte Zeichen und zu lange Frage: HTTP 400 mit deutscher Meldung. |
| Seite im Browser (Chromium) | Fragemodus und Wissensbereich sichtbar, Antwort und Fehlermeldung erscheinen. Konsole: 404 für favicon.ico und der erwartete 400. Enter macht einen Zeilenumbruch, gesendet wird mit dem Knopf (wie in `main`). |
| Kurztraining und Auswertung für text, copy, associative_recall, brackets auf `main` und HEAD | Gewichte und Auswertung in allen vier Aufgaben identisch, Textfortsetzung im Chat mit gleichem Seed identisch |

**Prüfung der Tests:** Kein bestehender Test, keine Testkonfiguration und keine CI-Datei wurde geändert, übersprungen oder gelockert. Kein flackernder Test beobachtet (ein Durchlauf).

## Erfolgskriterien

1. **Erfüllt.** 596.365 Parameter, 1.200 Schritte, Batch 16, Seed 42, endliche Verluste, Auswahl nach niedrigstem Validierungsverlust, Angaben in der README. Belegt durch Profiltest, Checkpoints und den 2-Epochen-Nachlauf; die Epochen 3 bis 20 von S3 nur durch die Aufzeichnung.
2. **Verfehlt.** 0 von 10 Fakten richtig, Ziel 8.
3. **Verfehlt.** 3 von 4 Enthaltungen, Ziel 4. „Hatten die Pferde vor der Kutsche Namen?“ ergibt „Die gute Fee.“
4. **Erfüllt.** Chat und Auswertung stimmen überein, die README zeigt alle 14 Fälle und beide Quoten.
5. **Erfüllt.** Siehe Tests und Vergleich mit `main`.

## Fixable

Keine.

## Blocked

- Kriterium 2 verfehlt: 0 von 10 Fakten (`evaluate.py --checkpoint outputs/checkpoints/specialist_s3.pt --task specialist --split test`). Die drei erlaubten Läufe sind verbraucht. Der Plan verbietet einen vierten Lauf und Änderungen an Daten oder Auswahlregel ohne Zustimmung. Ein Mensch muss entscheiden: Ergebnis so annehmen oder Budget, Auswahlregel, Daten oder Modellansatz (Q2, Q5) neu freigeben. Die 14 Testfragen sind nun bekannt; ein neuer Versuch braucht neue Testfragen.
- Kriterium 3 verfehlt: 3 von 4 Enthaltungen. Gleiche Ursache und Entscheidung. Weil S3 auch 9 von 10 beantwortbaren Fragen mit „Das weiß ich nicht.“ beantwortet, belegen die drei Treffer kein Erkennen fehlenden Wissens.
- Die 14 Einzelurteile hat noch kein Mensch geprüft (Spezifikation, Testing Strategy; offener Punkt in tasks/todo.md).
- Vorbestehend: `train.py --config configs/default.yaml --task associative_recall` bricht auf `main` und HEAD gleich ab (`IndexError: index out of range in self`, vocab_size 32, die Aufgabe braucht mindestens 64). Der Vergleich oben lief mit vocab_size 64.
