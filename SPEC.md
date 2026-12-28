Source issue: #3 Improve logic and math and weights until a human readable sentence of the fairy tale is readable

# Spezifikation für einen lesbaren Cinderella-Satz — V1

Status: Freigegeben und umgesetzt, Ziel nicht erreicht. Kriterium 2 (lesbarer Satz) ist nach vier Läufen nicht erfüllt, der Nachweis in Kriterium 3 fehlt daher. Ergebnisse stehen in der `README.md` unter „Cinderella-Profil“.

## Assumptions

- Q1 — Eine Iteration ist eine Epoche im Sinne von `train.py`. Pro Lauf gelten höchstens 20 Epochen mit je 60 Schritten und Batchgröße 16. Ein früherer Abbruch ist zulässig.
- Q2 — Die erste Satzergänzung zu „Es war einmal“ darf dem Trainingsmaterial entsprechen. Lesbarkeit und Märchenbezug beurteilt ein Mensch.
- Q3 — Nutzer erzeugen die Gewichte lokal. Ins Repository kommen das reproduzierbare Rezept und die tatsächliche Ausgabe.

## Objective

Wer den lokalen Chat startet, soll mit dem zeichenbasierten Modell `nested_gravity` einen deutschen Satz aus der Welt von Cinderella erzeugen können. Dafür dürfen Modellrechnung, Lernverfahren und Gewichtung angepasst werden. Der Nachweis erfolgt mit frisch trainierten Gewichten aus dem vorhandenen Cinderella-Korpus. Das bisherige Profil sieht 40 Epochen vor und enthält keinen überprüfbaren Satznachweis.

## Success Criteria

1. Das Cinderella-Profil hält das Budget auch ohne Epochen-Override ein. Der protokollierte CPU-Lauf startet mit Seed 42 ohne vorgeladene Gewichte. Alle Trainings- und Validierungsverluste sind endlich. Der nach niedrigstem Validierungsverlust gespeicherte Checkpoint stammt aus Epoche 1 bis 20.
2. Der Chat lädt diesen Checkpoint. Bei der ersten Anfrage mit exakt `Es war einmal` erzeugt das Modell mit Top-k 1 und Temperatur 0,2 innerhalb von 128 neuen Zeichen ein Satzende (`.`, `!` oder `?`). Die erste Ergänzung liefert mindestens ein Substantiv und vervollständigt den Anfang zu einem grammatisch vollständigen, verständlichen Satz mit eindeutigem Bezug zu Cinderella, ihren Figuren oder der Handlung. Wortsalat und Wiederholungsschleifen fallen durch.
3. Ein erneutes Laden desselben Checkpoints in derselben Umgebung ergibt denselben ersten Satz. Die README zeigt Anfang und unveränderte Ergänzung getrennt, nennt Laufumgebung, tatsächlich absolvierte Epochen, Schritte, beste Epoche und Validierungsverlust und erläutert die wirksame Änderung. Ein niedrigerer Loss allein genügt nicht.
4. Die bestehende Testsuite und die gezielten Regressionstests bestehen. Kausalität, Tensorformen und die übrigen Aufgaben bleiben funktionsfähig.

## Commands

Im Projektstamm mit Python 3.12 und CPU-PyTorch ausführen. Für den Nachweis einen frischen Ausgabepfad verwenden.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python train.py --config configs/cinderella.yaml --epochs 20 --seed 42 --checkpoint-path outputs/checkpoints/cinderella_issue3.pt
python evaluate.py --checkpoint outputs/checkpoints/cinderella_issue3.pt --task text --split val
python chat_app.py --checkpoint outputs/checkpoints/cinderella_issue3.pt --temperature 0.2 --top-k 1 --max-new-tokens 128
```

Unter `http://127.0.0.1:8000` den festgelegten Anfang eingeben. Nur den Text bis einschließlich des ersten Satzendzeichens bewerten.

## Project Structure

- `configs/cinderella.yaml` enthält das Trainingsprofil. `config.py` liest die Parameter.
- `data/text_data.py` und `data/tokenizer.py` verarbeiten `data/cinderella_expanded.txt` zeichenweise.
- `models/nested_gravity.py` enthält die Modellrechnung. `train.py` optimiert die Gewichte und wählt den Checkpoint.
- `evaluate.py` prüft die Metriken. `chat_app.py` erzeugt die Fortsetzung.
- `tests/` enthält die automatisierten Prüfungen, `README.md` den Nachweis und `outputs/` lokale Laufartefakte.

## Code Style

Python mit vier Leerzeichen, Typannotationen, snake_case für Funktionen und PascalCase für Klassen. Bestehende Tensorverträge explizit halten. Beispiel aus `train.py` in `align_for_loss`:

```python
if targets_are_aligned:
    return logits, targets, target_mask
return logits[:, :-1], targets[:, 1:], target_mask[:, 1:]
```

## Testing Strategy

- Mit `unittest` unter `tests/` das Profilbudget und die geänderte Mathematik anhand kleiner deterministischer Eingaben prüfen. Bei Änderungen des Trainingspfads auch Zielverschiebung, endliche Gradienten und tatsächliche Gewichtsupdates prüfen.
- In einem kurzen Integrationstest Speichern, erneutes Laden und reproduzierbare Top-1-Generierung prüfen. Für den Qualitätsnachweis separat den vollständigen Lauf und die menschliche Satzprüfung durchführen. Laufzeit auf CPU und Schrittzahl dokumentieren.
- Bei fehlendem Korpus ist der Nachweis ungültig. Vor dem Lauf die Datei prüfen, da der Datenlader sonst einen Ersatztext verwendet.

## Boundaries

- **Always do** — Den bestehenden 80/10/10-Split respektieren, ausschließlich auf dem Trainingsanteil optimieren, die Validierung zur Checkpoint-Auswahl verwenden und vor Übergabe die Tests ausführen.
- **Ask first** — Änderungen am Korpus, Wechsel der Modellfamilie oder Tokenisierung, neue Abhängigkeiten, inkompatible Checkpoint-Formate oder versionierte Gewichte vorab abstimmen.
- **Never do** — Keine fest eingebauten Antworten, Textsuche oder nachträgliche Korrektur der Ausgabe. Keine zukünftigen Zeichen als Eingabe, keine verdeckten zusätzlichen Trainingsschritte und keine Auswahl aus wiederholten Zufallsversuchen.

## Out of Scope (Deferred)

- Freier Dialog und Qualität bei beliebigen Eingaben erfordern eigene Bewertungskriterien.
- Ein Vergleich mit GRU, Transformer oder der Brückenvariante ist für den Nachweis eines einzelnen Satzes entbehrlich.

## Open Questions

Q1 Trainingsbudget, Q2 Satzbewertung und Q3 Bereitstellung der Gewichte wurden mit den Standardantworten (jeweils A) freigegeben, siehe Assumptions. Offen ist, ob die Checkpoint-Auswahl geändert oder das Korpus vergrößert werden soll. Das Issue nennt keine abhängigen Issues.
