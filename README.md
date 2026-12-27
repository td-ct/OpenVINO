# OpenVINO Workbench

Native Windows-Anwendung zum Vergleichen von OpenVINO-Bildmodellen auf CPU, GPU und NPU.

## Ziel

Die Anwendung soll als Benchmark und als Enabler dienen: Sie prüft die vorhandene OpenVINO-Umgebung, lädt fehlende Komponenten aus offiziellen Intel- oder Microsoft-Quellen nach und führt eigene Inferenz-Benchmarks mit Standard- oder benutzereigenen Bildern aus.

## Geplante Architektur

- C++20 mit Win32 und Windows Imaging Component (WIC)
- OpenVINO C++ API ohne Python-Laufzeit
- Versionsgepinnte, app-lokale Runtime und Modelle
- Assistierte Installation systemweiter Treiber nur nach Benutzerzustimmung
- Getrennte Auswertung von Einzelgeräten, HETERO-Kombinationen und echter paralleler Ausführung

## Status

Das Repository wird zunächst mit dieser README und einer `.gitignore` initialisiert. Die Implementierung erfolgt anschließend auf einem separaten `vibe/`-Branch.
