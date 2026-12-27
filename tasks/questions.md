### Q1 — Trainingsbudget
Question: Was zählt für die Grenze von 20 Iterationen auf dem Cinderella-Trainingssatz?
Why it matters: Die Zählweise bestimmt, wie viele Gewichtsupdates und Vergleichsläufe möglich sind.
Options:
- A) Bis zu 20 Epochen pro Trainingslauf mit jeweils 60 Mini-Batches wie im bisherigen Profil.
- B) Insgesamt bis zu 20 Epochen über alle neuen Cinderella-Läufe zusammen.
- C) Insgesamt bis zu 20 einzelne Optimierungsschritte auf Mini-Batches.
- D) Bis zu 20 Verbesserungsrunden mit je einem Trainingslauf von bis zu 40 Epochen wie bisher.
Default: A — Der Nachweislauf umfasst maximal 1.200 Optimierungsschritte.

### Q2 — Lesbarer Märchensatz
Question: Welche Ausgabe soll nach dem festen Anfang „Es war einmal“ als Erfolg gelten?
Why it matters: Ein exakter Textvergleich prüft Wiedergabe, eine menschliche Bewertung lässt auch sinnvolle Varianten zu.
Options:
- A) Der erste vervollständigte Satz ist verständliches, grammatisch korrektes Deutsch mit erkennbarem Cinderella-Bezug. Wörtliche Wiedergabe ist erlaubt.
- B) Der erste Satz entspricht exakt „Es war einmal ein junges Mädchen namens Cinderella.“
- C) Der erste Satz ist verständlich, grammatisch korrekt und passt zu Cinderella, kommt aber so nicht im Korpus vor.
Default: A — Ein Mensch beurteilt den ersten vervollständigten Satz einschließlich des vorgegebenen Anfangs.

### Q3 — Trainierte Gewichte
Question: Wie sollen die trainierten Cinderella-Gewichte bereitgestellt werden?
Why it matters: Ohne mitgelieferten Checkpoint ist vor der ersten Nutzung lokales Training erforderlich.
Options:
- A) Trainingsrezept und Beispielausgabe im Repository dokumentieren, Gewichte lokal erzeugen.
- B) Den geprüften Checkpoint zusätzlich im Repository versionieren und für den Chat verfügbar machen.
Default: A — Die bestehende Git-Ausnahme für Checkpoints bleibt erhalten.
