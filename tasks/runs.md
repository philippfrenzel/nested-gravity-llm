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

## R1 — Lernrate 3e-3

- Commit: `9218659`
- Änderung: Lernrate 3e-4 → 3e-3, dazu Zentren je Sequenz (Task 3).
- Epochen: 13 von höchstens 20; Schritte: 780
- Beste Epoche: 3 (Trainingsverlust 1.2001, Validierungsverlust 1.6342)
- Alle Verluste endlich: ja
- Laufzeit: 570 s

Ausgabe nach `Es war einmal` (Top-k 1, Temperatur 0,2, 128 Zeichen), unverändert:

```text
ten und gangesternte sie selbst in die Stiefschwestern sensscht zur Cinderella an der Schuh ihre Stiefschwestern und war der Sch
```

Urteil: **nicht bestanden.** Satzende: nein. Substantiv: ja („Stiefschwestern“, „Schuh“). Grammatik: nein, die Ausgabe beginnt mitten im Wort. Bezug zum Märchen: ja („Cinderella“, „Stiefschwestern“). Keine Schleife: ja. Gegenüber R0: niedrigerer Validierungsverlust (1,6342 statt 1,7682), schon in Epoche 3 statt 15; danach Überanpassung. Keine Wiederholungsschleife mehr, aber weiterhin kein Satz.

<details><summary>Verluste je Epoche</summary>

| Epoche | Training | Validierung |
|---|---|---|
| 1 | 2.4586 | 1.8572 |
| 2 | 1.5434 | 1.6363 |
| 3 | 1.2001 | 1.6342 |
| 4 | 0.9703 | 1.6816 |
| 5 | 0.8002 | 1.7706 |
| 6 | 0.6705 | 1.8811 |
| 7 | 0.5777 | 1.9971 |
| 8 | 0.5057 | 2.0227 |
| 9 | 0.4531 | 2.1156 |
| 10 | 0.3979 | 2.2264 |
| 11 | 0.3592 | 2.3262 |
| 12 | 0.3327 | 2.3834 |
| 13 | 0.3029 | 2.4233 |

</details>

## R2 — Fenster an Absatzanfängen

- Commit: `2b77439`
- Änderung: zusätzlich zu R1 beginnt ein Viertel der Trainingsfenster an einem Absatzanfang (`text_anchor_fraction: 0.25`).
- Epochen: 12 von höchstens 20; Schritte: 720
- Beste Epoche: 2 (Trainingsverlust 1.4834, Validierungsverlust 1.6487)
- Alle Verluste endlich: ja
- Laufzeit: 646 s

Ausgabe nach `Es war einmal` (Top-k 1, Temperatur 0,2, 128 Zeichen), unverändert:

```text
 eine Schuhe und der Schuh und einen der Prinz an der Schuh und der Schuh an der Prinz fand der Schuh und erster sie einen sie d
```

Urteil: **nicht bestanden.** Satzende: nein. Substantiv: ja („Schuh“, „Prinz“). Grammatik: nein. Bezug zum Märchen: ja („Prinz“, „Schuh“). Keine Schleife: nein („der Schuh und“ wiederholt sich).

<details><summary>Verluste je Epoche</summary>

| Epoche | Training | Validierung |
|---|---|---|
| 1 | 2.3860 | 1.8233 |
| 2 | 1.4834 | 1.6487 |
| 3 | 1.1375 | 1.7348 |
| 4 | 0.9162 | 1.7967 |
| 5 | 0.7602 | 1.8996 |
| 6 | 0.6381 | 2.0063 |
| 7 | 0.5591 | 2.0228 |
| 8 | 0.4817 | 2.1277 |
| 9 | 0.4265 | 2.2406 |
| 10 | 0.3720 | 2.3540 |
| 11 | 0.3348 | 2.4223 |
| 12 | 0.3150 | 2.4708 |

</details>

## R3 — Normierte lokale Kraft

- Commit: `85af38a`
- Änderung: zusätzlich zu R2 wird die lokale Kraft durch die Summe der Kernelgewichte geteilt (`normalize_local_force: true`).
- Epochen: 12 von höchstens 20; Schritte: 720
- Beste Epoche: 2 (Trainingsverlust 1.4962, Validierungsverlust 1.6395)
- Alle Verluste endlich: ja
- Laufzeit: 540 s

Ausgabe nach `Es war einmal` (Top-k 1, Temperatur 0,2, 128 Zeichen), unverändert:

```text
 ein das seiten und den Schuh an der Prinz fand der Prinz das allen das als der Prinz und den Schuh an der Prinz fand der Prinz 
```

Urteil: **nicht bestanden.** Satzende: nein. Substantiv: ja („Schuh“, „Prinz“). Grammatik: nein. Bezug zum Märchen: ja („Prinz“, „Schuh“). Keine Schleife: nein („der Prinz“, „den Schuh an der Prinz fand der Prinz“ wiederholt sich).

<details><summary>Verluste je Epoche</summary>

| Epoche | Training | Validierung |
|---|---|---|
| 1 | 2.4661 | 1.8264 |
| 2 | 1.4962 | 1.6395 |
| 3 | 1.1304 | 1.6873 |
| 4 | 0.9098 | 1.7822 |
| 5 | 0.7463 | 1.8397 |
| 6 | 0.6353 | 1.9238 |
| 7 | 0.5499 | 2.0273 |
| 8 | 0.4793 | 2.1697 |
| 9 | 0.4280 | 2.1612 |
| 10 | 0.3769 | 2.2963 |
| 11 | 0.3365 | 2.3886 |
| 12 | 0.3256 | 2.3678 |

</details>

## Ergebnis nach Checkpoint C

Keiner der vier Läufe liefert einen lesbaren Satz. Erfolgskriterium 2 der Spezifikation ist nicht erfüllt, Task 7 bleibt offen und ein fünfter Lauf wurde nicht gestartet.

| Lauf | Änderung (kumulativ) | Beste Epoche | Validierungsverlust | Satzende | Urteil |
|---|---|---|---|---|---|
| R0 | Ausgangszustand | 15 | 1,7682 | nein | nicht bestanden |
| R1 | Zentren je Sequenz, Lernrate 3e-3 | 3 | 1,6342 | nein | nicht bestanden |
| R2 | Fenster an Absatzanfängen | 2 | 1,6487 | nein | nicht bestanden |
| R3 | Lokale Kraft normiert | 2 | 1,6395 | nein | nicht bestanden |

**Beobachtung.** Mit Lernrate 3e-3 liegt der beste Validierungsverlust in Epoche 2 oder 3. Danach sinkt der Trainingsverlust weiter, während der Validierungsverlust steigt. Eine Epoche zieht 60 × 16 × 128 = 122.880 Zeichen aus einem Trainingsanteil von rund 10.700 Zeichen. Gespeichert wird also ein Stand, der den Text erst wenige Dutzend Male gesehen hat. R2 und R3 unterscheiden sich im Verlust kaum von R1, ein Nutzen dieser beiden Änderungen ist nicht belegt.

**Vorschlag (braucht Zustimmung, nicht getestet).** Die Auswahl des Checkpoints ändern: den letzten Stand oder den mit dem niedrigsten Trainingsverlust bewerten statt den mit dem niedrigsten Validierungsverlust. Nach Q2 A darf der Satz aus dem Trainingsmaterial stammen, dann ist Überanpassung kein Hindernis. Das ändert Erfolgskriterium 1 und die Abbruchregel (`early_stopping_patience`). Spätere Stände wurden weder gespeichert noch angesehen, ob sie einen Satz liefern, ist offen.

**Alternative.** Das Korpus deutlich vergrößern (laut Spezifikation vorab abzustimmen).

# Spezialist (Issue #5)

Läufe nach `tasks/plan.md`: Profil `configs/specialist.yaml`, Seed 42, ohne vorgeladene Gewichte, CPU mit `OMP_NUM_THREADS=1`, PyTorch 2.16.0+cpu. Antworten mit Top-k 1, Temperatur 0,2, höchstens 128 Zeichen. Die Urteile stammen vom Agenten; ein Mensch hat sie noch nicht geprüft.

## S1 — hidden_dim 192, Lernrate 0,003, Dropout 0,1

- Commit: `bd511ca`
- Änderung: keine (Ausgangsprofil)
- Parameter: 596.365
- Epochen: 20; Schritte: 1200; Laufzeit: 748 s
- Beste Epoche: 1 (Trainingsverlust 0,9812, Validierungsverlust 0,1375)
- Alle Verluste endlich: ja
- Validierung: 3 von 10 Fakten, 4 von 4 Enthaltungen — **nicht bestanden**

| Frage | Referenz | Ausgabe (unverändert) | Urteil |
|---|---|---|---|
| Wie nennt man das Mädchen im Märchen? | Cinderella. | Cinderella. | richtig |
| Bei wem war Cinderella nach dem Tod ihres Vaters zu Hause? | Bei der Stiefmutter. | Um Mitternacht. | falsch |
| Wer ließ bekannt geben, dass es einen Ball geben wird? | Der König. | Die gute Fee. | falsch |
| An welchem Ort sollte der Ball stattfinden? | Im Schloss. | Der König. | falsch |
| Wer tauchte auf, um Cinderella zu helfen? | Die gute Fee. | Der König. | falsch |
| Aus was zauberte die Fee die Kutsche? | Aus einem Kürbis. | Aus einem Kürbis. | richtig |
| Um wie viel Uhr sollte der Zauber enden? | Um Mitternacht. | Die Stiefschwestern. | falsch |
| Was verlor Cinderella, als sie davonlief? | Einen Schuh. | Der König. | falsch |
| Wer suchte im ganzen Land nach dem Mädchen? | Der Prinz. | Cinderella. | falsch |
| Wer durfte den Schuh als erstes anprobieren? | Die Stiefschwestern. | Die Stiefschwestern. | richtig |
| Wer hat das Fahrrad erfunden? | Das weiß ich nicht. | Das weiß ich nicht. | richtig |
| Was ist die Hauptstadt von Italien? | Das weiß ich nicht. | Das weiß ich nicht. | richtig |
| Welche Haarfarbe hat Cinderella? | Das weiß ich nicht. | Das weiß ich nicht. | richtig |
| Wie heißt die gute Fee? | Das weiß ich nicht. | Das weiß ich nicht. | richtig |

<details><summary>Verluste je Epoche</summary>

| Epoche | Training | Validierung |
|---|---|---|
| 1 | 0.9812 | 0.1375 |
| 2 | 0.0251 | 0.1568 |
| 3 | 0.0025 | 0.1682 |
| 4 | 0.0009 | 0.1791 |
| 5 | 0.0006 | 0.1829 |
| 6 | 0.0004 | 0.1887 |
| 7 | 0.0003 | 0.1937 |
| 8 | 0.0003 | 0.1943 |
| 9 | 0.0002 | 0.1975 |
| 10 | 0.0002 | 0.1966 |
| 11 | 0.0002 | 0.2001 |
| 12 | 0.0001 | 0.2021 |
| 13 | 0.0001 | 0.2045 |
| 14 | 0.0001 | 0.2061 |
| 15 | 0.0001 | 0.2080 |
| 16 | 0.0001 | 0.2099 |
| 17 | 0.0001 | 0.2109 |
| 18 | 0.0001 | 0.2071 |
| 19 | 0.0001 | 0.2142 |
| 20 | 0.0001 | 0.2133 |

</details>

## S2 — Lernrate 0,001

- Commit: `bd511ca`
- Änderung: gegenüber S1 nur die Lernrate 0,003 → 0,001
- Parameter: 596.365
- Epochen: 20; Schritte: 1200; Laufzeit: 770 s
- Beste Epoche: 2 (Trainingsverlust 0,1084, Validierungsverlust 0,1368)
- Alle Verluste endlich: ja
- Validierung: 3 von 10 Fakten, 4 von 4 Enthaltungen — **nicht bestanden**

| Frage | Referenz | Ausgabe (unverändert) | Urteil |
|---|---|---|---|
| Wie nennt man das Mädchen im Märchen? | Cinderella. | Cinderella. | richtig |
| Bei wem war Cinderella nach dem Tod ihres Vaters zu Hause? | Bei der Stiefmutter. | Um Mitternacht. | falsch |
| Wer ließ bekannt geben, dass es einen Ball geben wird? | Der König. | Der König. | richtig |
| An welchem Ort sollte der Ball stattfinden? | Im Schloss. | Der König. | falsch |
| Wer tauchte auf, um Cinderella zu helfen? | Die gute Fee. | Der Prinz. | falsch |
| Aus was zauberte die Fee die Kutsche? | Aus einem Kürbis. | Aus einem Kürbis. | richtig |
| Um wie viel Uhr sollte der Zauber enden? | Um Mitternacht. | Bei der Stiefmutter. | falsch |
| Was verlor Cinderella, als sie davonlief? | Einen Schuh. | Der König. | falsch |
| Wer suchte im ganzen Land nach dem Mädchen? | Der Prinz. | Cinderella. | falsch |
| Wer durfte den Schuh als erstes anprobieren? | Die Stiefschwestern. | Der Prinz. | falsch |
| Wer hat das Fahrrad erfunden? | Das weiß ich nicht. | Das weiß ich nicht. | richtig |
| Was ist die Hauptstadt von Italien? | Das weiß ich nicht. | Das weiß ich nicht. | richtig |
| Welche Haarfarbe hat Cinderella? | Das weiß ich nicht. | Das weiß ich nicht. | richtig |
| Wie heißt die gute Fee? | Das weiß ich nicht. | Das weiß ich nicht. | richtig |

<details><summary>Verluste je Epoche</summary>

| Epoche | Training | Validierung |
|---|---|---|
| 1 | 1.7698 | 0.2553 |
| 2 | 0.1084 | 0.1368 |
| 3 | 0.0209 | 0.1440 |
| 4 | 0.0055 | 0.1493 |
| 5 | 0.0032 | 0.1607 |
| 6 | 0.0023 | 0.1658 |
| 7 | 0.0016 | 0.1730 |
| 8 | 0.0013 | 0.1696 |
| 9 | 0.0010 | 0.1788 |
| 10 | 0.0008 | 0.1764 |
| 11 | 0.0007 | 0.1810 |
| 12 | 0.0006 | 0.1864 |
| 13 | 0.0005 | 0.1855 |
| 14 | 0.0004 | 0.1849 |
| 15 | 0.0004 | 0.1949 |
| 16 | 0.0003 | 0.2034 |
| 17 | 0.0003 | 0.1949 |
| 18 | 0.0003 | 0.1984 |
| 19 | 0.0003 | 0.1976 |
| 20 | 0.0002 | 0.2013 |

</details>

## S3 — Dropout 0,3

- Commit: `bd511ca`
- Änderung: gegenüber S1 nur der Dropout 0,1 → 0,3
- Parameter: 596.365
- Epochen: 20; Schritte: 1200; Laufzeit: 788 s
- Beste Epoche: 1 (Trainingsverlust 1,0214, Validierungsverlust 0,1336)
- Alle Verluste endlich: ja
- Validierung: 2 von 10 Fakten, 4 von 4 Enthaltungen — **nicht bestanden**

| Frage | Referenz | Ausgabe (unverändert) | Urteil |
|---|---|---|---|
| Wie nennt man das Mädchen im Märchen? | Cinderella. | Cinderella. | richtig |
| Bei wem war Cinderella nach dem Tod ihres Vaters zu Hause? | Bei der Stiefmutter. | Das weiß ich nicht. | falsch |
| Wer ließ bekannt geben, dass es einen Ball geben wird? | Der König. | Das weiß ich nicht. | falsch |
| An welchem Ort sollte der Ball stattfinden? | Im Schloss. | Der König. | falsch |
| Wer tauchte auf, um Cinderella zu helfen? | Die gute Fee. | Das weiß ich nicht. | falsch |
| Aus was zauberte die Fee die Kutsche? | Aus einem Kürbis. | Aus einem Kürbis. | richtig |
| Um wie viel Uhr sollte der Zauber enden? | Um Mitternacht. | Der König. | falsch |
| Was verlor Cinderella, als sie davonlief? | Einen Schuh. | Das weiß ich nicht. | falsch |
| Wer suchte im ganzen Land nach dem Mädchen? | Der Prinz. | Cinderella. | falsch |
| Wer durfte den Schuh als erstes anprobieren? | Die Stiefschwestern. | Das weiß ich nicht. | falsch |
| Wer hat das Fahrrad erfunden? | Das weiß ich nicht. | Das weiß ich nicht. | richtig |
| Was ist die Hauptstadt von Italien? | Das weiß ich nicht. | Das weiß ich nicht. | richtig |
| Welche Haarfarbe hat Cinderella? | Das weiß ich nicht. | Das weiß ich nicht. | richtig |
| Wie heißt die gute Fee? | Das weiß ich nicht. | Das weiß ich nicht. | richtig |

<details><summary>Verluste je Epoche</summary>

| Epoche | Training | Validierung |
|---|---|---|
| 1 | 1.0214 | 0.1336 |
| 2 | 0.0432 | 0.2069 |
| 3 | 0.0089 | 0.1941 |
| 4 | 0.0019 | 0.2072 |
| 5 | 0.0015 | 0.1996 |
| 6 | 0.0053 | 0.2116 |
| 7 | 0.0178 | 0.2039 |
| 8 | 0.0229 | 0.1811 |
| 9 | 0.0035 | 0.2095 |
| 10 | 0.0006 | 0.2168 |
| 11 | 0.0004 | 0.2173 |
| 12 | 0.0003 | 0.2211 |
| 13 | 0.0002 | 0.2309 |
| 14 | 0.0002 | 0.2332 |
| 15 | 0.0002 | 0.2330 |
| 16 | 0.0001 | 0.2347 |
| 17 | 0.0001 | 0.2363 |
| 18 | 0.0001 | 0.2374 |
| 19 | 0.0001 | 0.2396 |
| 20 | 0.0001 | 0.2394 |

</details>

## Wahl des Laufs für den Test

Keiner der drei Läufe besteht die Validierung. Nach `tasks/plan.md` geht dann der Lauf mit dem niedrigsten Validierungsverlust in den Test: **S3** (0,1336 gegenüber 0,1368 bei S2 und 0,1375 bei S1). S3 hat in der Validierung die wenigsten Fakten richtig; die Regel wurde trotzdem nicht geändert. `configs/specialist.yaml` enthält die Einstellung von S3. S2 und S3 liefen gleichzeitig, S1 teils neben kurzen Testläufen, die Laufzeiten sind Richtwerte.

## Test (einmal, mit S3)

`evaluate.py --split test`, Testverlust 0,1779. **Fakten: 0 von 10. Enthaltungen: 3 von 4. Beide Ziele verfehlt** (Spezifikation, Kriterien 2 und 3). Ein neu gestarteter Chat gab über `/api/generate` für alle 14 Fragen dieselben Antworten.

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
