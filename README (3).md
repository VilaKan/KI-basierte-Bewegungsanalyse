# Smart Radar – KI-basierte Bewegungsanalyse

**Projektarbeit · Hochschule Kempten · Sommersemester 2026**  
In Kooperation mit dem AAL-Living Lab.

Kontaktlose Erfassung und KI-gestützte Klassifikation menschlicher Bewegungen mittels FMCW-Radar zur Unterstützung der Pflege und Dekubitusprävention.

## Projektübersicht

Smart Radar ist ein Prototyp eines sensorbasierten Assistenzsystems für das Pflegebett. Ziel des Projekts war es, menschliche Bewegungen ohne Kamerabilder im laufenden Radar-Monitoring zu erkennen und zu bewerten, ob diese im Sinne der Projektdefinition für die Dekubitusprävention relevant sind.

Das System verbindet Radarhardware, digitale Signalverarbeitung, Machine Learning und eine webbasierte Benutzeroberfläche. Pflegekräfte sollen dadurch zusätzliche Informationen über die Eigenbewegung pflegebedürftiger Personen erhalten. Das System ersetzt keine pflegerische Beurteilung.

## Funktionsumfang des Gesamtprojekts

- Live-Erfassung von FMCW-Radardaten über das Infineon Radar SDK.
- Wiedergabe aufgezeichneter Radardaten im NumPy-Format mit zeitgesteuerter Frame-Ausgabe.
- Verarbeitung von Radar-Rohdaten zu Range-Doppler-Maps und Unterdrückung statischer Signalanteile.
- Automatische Erkennung und Segmentierung von Bewegungen anhand definierter Schwellenwerte.
- Klassifikation von Bewegungssegmenten mit Random Forest und zwei CNN-Modellvarianten.
- Vergleich der Modellvorhersagen und Auswahl des Modells für die Klassifikationsergebnisse.
- Nebenläufige Verarbeitung von Radarframes und ML-Inferenz über Threads und eine Queue.
- Bereitstellung der Klassifikationsergebnisse über eine HTTP-API.
- Webbasierter Bewegungsmonitor mit Zeitstempeln, Bewegungsverlauf und Klassifikationswerten.
- Optionale Desktop-Visualisierung von Doppler-Maps, Bewegungssignalen und Modellvorhersagen.
- Begleitende Werkzeuge zur Datenerfassung, Annotation und Radarvisualisierung sowie CAD-Dateien eines Radargehäuses.

## Technische Umsetzung

### Radarhardware und Signalverarbeitung

Die Radaranbindung erfolgt über das Infineon FMCW Radar SDK. Die im Backend konfigurierte Messsequenz verwendet einen Frequenzbereich von 58 bis 63,5 GHz. Ein Radarframe enthält Daten von drei Empfangsantennen mit jeweils 64 Chirps und 256 Samples pro Chirp (`3 × 64 × 256`).

Zur Erzeugung der Range-Doppler-Maps wird ein auf Infineon-Beispielcode basierender Algorithmus verwendet. Dieser umfasst Mittelwertentfernung, Moving Target Indication (MTI), Blackman-Harris-Fensterung und FFTs für die Distanz- und Geschwindigkeitsdimensionen.

Die Bewegungserkennung nutzt Hoyer-Sparsity nach Ausschluss der Doppler-Bins um die Nullgeschwindigkeit, exponentielle gleitende Mittelwerte (EMA) und getrennte Start- und Stoppschwellen. Erkannte Bewegungen werden als `MotionSegment` aus mehreren zeitgestempelten `RadarFrame`-Objekten repräsentiert.

### Machine Learning

Im untersuchten Entwicklungsstand sind drei Modellinstanzen konfiguriert: ein Doppler-basierter Random Forest sowie die CNN-Varianten `CNN4` und `CNN8`.

**Random Forest:** Aus den Range-Doppler-Maps werden pro Bewegungssegment vier statistische Merkmale abgeleitet: Mittelwert, Standardabweichung, Maximum und Minimum der berechneten Bewegungsenergie. Der Klassifikator basiert auf scikit-learn und unterstützt das Laden eines gespeicherten Joblib-Modells bzw. einen Trainingspfad.

**CNN:** Die mit PyTorch implementierten Modelle verwenden aufbereitete Range-Doppler-Heatmaps als Eingabe. Sie bestehen aus Faltungsschichten, ReLU-Aktivierungen, Pooling und einer abschließenden Klassifikationsschicht.

Alle Modelle implementieren die gemeinsame abstrakte Schnittstelle `MLModel`. Diese definiert die Vorhersage für ein Bewegungssegment sowie eine Klassifikationsschwelle. Die Pipeline berechnet die Vorhersagen aller konfigurierten Modelle; das ausgewählte Modell bestimmt die gespeicherte binäre Klassifikation.

### Softwarearchitektur und API

Die Verarbeitungspipeline trennt die Datenquelle (`RadarDatasource`), Bewegungserkennung (`MotionTrigger`), ML-Modelle (`MLModel`) und Ergebnisverwaltung (`MovementClassificationRepository`) durch separate Schnittstellen. Dadurch lassen sich beispielsweise Live-Sensor und Replay-Datenquelle austauschen.

Die Sensorverarbeitung und Modellinferenz sind über eine begrenzte Queue und separate Threads entkoppelt. Locks schützen gemeinsam genutzte Zustände.

Das Backend stellt mit FastAPI den Endpoint `GET /movements` bereit. Die Klassifikationsergebnisse enthalten Start- und Endzeit, Bewegungsdauer, Relevanz und den Modellwert (`confidence`). Sie werden im Arbeitsspeicher mit einer konfigurierten Aufbewahrungsdauer von einer Stunde verwaltet.

Das Frontend ist mit HTML, CSS und JavaScript umgesetzt und fragt die API regelmäßig ab. Für die technische Analyse steht zusätzlich eine Desktop-Visualisierung zur Verfügung.

## Datengrundlage

Im AAL-Living Lab wurden definierte Bewegungsmuster im Pflegebett erfasst. Radar- und Videoaufnahmen dienten der Erstellung und Annotation von Trainingsdaten. Der für meine Modellentwicklung betrachtete Datensatz umfasste 20 Bewegungsmuster von acht Versuchspersonen (160 Aufnahmen). Weitere nicht annotierte Aufnahmen waren im Projekt ebenfalls vorhanden.

Die Klassifikation unterscheidet zwischen relevanten und nicht relevanten Bewegungen, etwa bestimmten Lagewechseln gegenüber Bewegungen ohne entsprechenden Lagewechsel.

## Mein persönlicher Beitrag

Mein Arbeitsschwerpunkt innerhalb des Teams lag auf der Entwicklung und Untersuchung eines Random-Forest-Ansatzes zur Bewegungsklassifikation anhand mehrdimensionaler Radar-Rohdaten.

- Analyse und Aufbereitung der Radaraufnahmen mit Python und NumPy.
- Entwicklung eines zusätzlichen rohdatennahen Feature-Engineering-Ansatzes mit 24 zeitlichen, statistischen, spektralen und antennenbezogenen Merkmalen.
- Training und experimentelle Evaluation eines Random-Forest-Klassifikators mit scikit-learn.
- Untersuchung verschiedener Hyperparameter mittels Grid Search und Cross-Validation.
- Berücksichtigung der ungleichen Klassenverteilung und Untersuchung der Klassifikationsschwelle.
- Vorbereitung der Einbindung des eigenen Ansatzes über die gemeinsame ML-Modellschnittstelle.

Dieser persönliche Entwicklungsansatz ist vom vier Merkmale umfassenden Doppler-Random-Forest des hier dokumentierten `dev`-Stands zu unterscheiden. Die 24-Merkmals-Variante ist in diesem Quellcodeauszug nicht enthalten.

## Technologien

| Bereich | Technologien und Methoden |
| --- | --- |
| Programmiersprache | Python 3.14 |
| Radar und Sensorintegration | FMCW, Infineon Radar SDK |
| Datenverarbeitung | NumPy, SciPy, pandas |
| Signalverarbeitung | FFT, MTI, Range-Doppler-Maps, Hoyer-Sparsity, EMA |
| Machine Learning | scikit-learn, Random Forest, Joblib |
| Deep Learning | PyTorch, CNN |
| Backend und Datenmodelle | FastAPI, Uvicorn, Pydantic |
| Frontend | HTML, CSS, JavaScript |
| Desktop-Visualisierung | PySide6, PyQtGraph, OpenCV |
| Softwarearchitektur | Abstrakte Schnittstellen, Repository-Abstraktion, Multithreading, Queue |
| Entwicklungswerkzeuge | Git, GitLab, PDM |

## Projektstruktur

| Verzeichnis | Inhalt im ursprünglichen Hochschulprojekt |
| --- | --- |
| `backend/` | Radar-Anbindung, Pipeline, ML-Inferenz, API und Ergebnisverwaltung |
| `frontend/` | Webbasierter Bewegungsmonitor |
| `ml/` | Modelltraining, Modellartefakte und Datensätze |
| `radar_sdk/` | Plattformabhängige Radar-SDK-Pakete |
| `tools/` | Datenerfassung, Annotation und Visualisierung |
| `res/radar-case/` | CAD-Dateien für das Radargehäuse |

## Projektstatus und Ausblick

Das Projekt wurde als Hochschulprototyp entwickelt. Mögliche Weiterentwicklungen sind eine personenunabhängige Evaluation mit zusätzlichen Testdaten, die Optimierung für ressourcenbeschränkte Edge-Plattformen und eine weitergehende Validierung im Pflegekontext. Eine klinische Wirksamkeit oder ein produktives Embedded-Deployment wird nicht vorausgesetzt.

## Hinweise zur Veröffentlichung

Diese Beschreibung dient der Dokumentation des Hochschulprojekts und meines persönlichen Beitrags. Der vollständige Quellcode, Mess- und Videoaufnahmen, Modellartefakte sowie externe SDK-Komponenten sind nicht Bestandteil dieser Projektbeschreibung. Eine Veröffentlichung solcher Bestandteile setzt die entsprechenden Freigaben und die Beachtung der jeweiligen Lizenzbedingungen voraus.
