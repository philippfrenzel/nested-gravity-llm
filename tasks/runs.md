# Trainingsläufe

Alle Läufe: Seed 42, ohne vorgeladene Gewichte, CPU mit `OMP_NUM_THREADS=1`, Python 3.12.3, PyTorch 2.16.0+cpu. R0 und R1 liefen gleichzeitig auf derselben Maschine, die Laufzeiten sind daher nur Richtwerte.

## R0 — Ausgangslauf

- Commit: `ab7e6db`
- Änderung: keine (Lernrate 3e-4, Zentren über den Batch gemittelt); nur das Budget auf 20 Epochen begrenzt.
- Epochen: 20 von höchstens 20; Schritte: 1200
- Beste Epoche: 15 (Trainingsverlust 1.3184, Validierungsverlust 1.7682)
- Alle Verluste endlich: ja
- Laufzeit: 935 s

Ausgabe nach `Es war einmal` (Top-k 1, Temperatur 0,2, 128 Zeichen), unverändert:

```text
t der Stiefmutter die Schuhen die Schuhe die Schuhe sie erschlied den und sticht in der Schuh zu der Schuh und sich einen die St
```

Urteil: **nicht bestanden.** Satzende: nein. Substantiv: ja („Stiefmutter“, „Schuhe“). Grammatik: nein, kein vollständiger Satz. Bezug zum Märchen: ja, nur über einzelne Wörter. Keine Schleife: nein („die Schuhen die Schuhe die Schuhe“).

<details><summary>Verluste je Epoche</summary>

| Epoche | Training | Validierung |
|---|---|---|
| 1 | 3.4594 | 2.9665 |
| 2 | 2.6923 | 2.4482 |
| 3 | 2.2759 | 2.1545 |
| 4 | 2.0209 | 1.9954 |
| 5 | 1.8645 | 1.9069 |
| 6 | 1.7397 | 1.8618 |
| 7 | 1.6566 | 1.8327 |
| 8 | 1.5926 | 1.8153 |
| 9 | 1.5458 | 1.7939 |
| 10 | 1.4903 | 1.7835 |
| 11 | 1.4463 | 1.7840 |
| 12 | 1.4040 | 1.7784 |
| 13 | 1.3714 | 1.7690 |
| 14 | 1.3435 | 1.7726 |
| 15 | 1.3184 | 1.7682 |
| 16 | 1.2866 | 1.7753 |
| 17 | 1.2615 | 1.7719 |
| 18 | 1.2297 | 1.7839 |
| 19 | 1.2122 | 1.7717 |
| 20 | 1.1797 | 1.7744 |

</details>
