### Q1 — Wissensbereich
Question: Welchen Wissensbereich soll das Modell in V1 abdecken?
Why it matters: Die Quelle bestimmt die erlaubten Fakten, die Trainingsbeispiele und die richtigen Antworten.
Options:
- A) Figuren und Handlung der ersten Erzählung aus data/cinderella_expanded.txt auf Deutsch.
- B) Bedienung dieses Projekts anhand der deutschen README zum Stand der Freigabe.
- C) Ein eigenes Fachgebiet mit einem vor Trainingsbeginn bereitzustellenden Referenztext.
Default: A — Die erste Erzählung liefert eine klar abgegrenzte Quelle ohne Widersprüche zwischen Varianten.

### Q2 — Modell und Spezialisierung
Question: Wie soll das kleine Sprachmodell seine Spezialisierung erwerben?
Why it matters: Eigenes Training prüft die Projektarchitektur, während ein vortrainiertes Modell zusätzliche Gewichte, Lizenzprüfung und möglicherweise neue Bibliotheken erfordert.
Options:
- A) Das vorhandene zeichenbasierte nested_gravity mit neu erstellten Frage-Antwort-Beispielen lokal von Grund auf trainieren.
- B) Ein kleines vortrainiertes Sprachmodell mit Frage-Antwort-Beispielen lokal feinabstimmen.
- C) Ein kleines vortrainiertes Sprachmodell lokal mit dem Referenztext im Eingabekontext verwenden, ohne Training.
Default: A — Das Projektmodell lernt aus einem separaten, aus der Quelle abgeleiteten Datensatz.

### Q3 — Qualitätsziel
Question: Welcher Nachweis genügt für fachlich richtige Antworten auf zehn bisher ungesehene deutsche Fragen?
Why it matters: Das Wiedererkennen bekannter Fakten in neuen Formulierungen ist einfacher als das Verknüpfen mehrerer Fakten.
Options:
- A) Mindestens acht richtige Kurzantworten auf Umformulierungen zu zehn trainierten Fakten.
- B) Zehn richtige Kurzantworten auf Umformulierungen zu zehn trainierten Fakten.
- C) Mindestens acht richtige Antworten, darunter alle drei Fragen, die je zwei Fakten neu verknüpfen.
Default: A — Eine eindeutige kurze Antwort genügt auch ohne vollständigen Satz.

### Q4 — Wissensgrenze
Question: Wie soll der Chat mit Fragen umgehen, die die Quelle nicht beantwortet?
Why it matters: Eine verpflichtende Enthaltung erfordert eigene Trainingsbeispiele und eine zusätzliche Prüfung auf erfundene Angaben.
Options:
- A) Bei fehlender Grundlage ausdrücklich Unwissen angeben und dies an vier Grenzfällen nachweisen.
- B) Den Geltungsbereich im Chat anzeigen und nur belegbare Fragen bewerten, ohne eine Enthaltung zu garantieren.
Default: A — Alle vier Grenzfälle müssen ohne erfundene Sachangabe beantwortet werden.

### Q5 — Größe und Rechenbudget
Question: Welche Ressourcen soll der reproduzierbare Trainingsnachweis für das kleine Modell höchstens nutzen?
Why it matters: Das bisherige Cinderella-Profil lieferte noch keinen lesbaren Satz. Das Budget begrenzt Modellkapazität und Lernzeit.
Options:
- A) Bis zu einer Million Modellparameter und 1200 Optimierungsschritte auf CPU bei maximal 16 Beispielen pro Schritt.
- B) Bis zu zehn Millionen Modellparameter und 10000 Optimierungsschritte auf CPU bei maximal 16 Beispielen pro Schritt.
Default: A — Der erste Nachweis orientiert sich am bisherigen Umfang von 20 mal 60 Trainingsschritten.
