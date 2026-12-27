# OpenVINO Workbench

Native C++20-Anwendung für OpenVINO-Bildbenchmarks auf CPU, GPU und NPU. Die App ist gleichzeitig Benchmark und Enabler für die benötigte Runtime, Modelle und Treiberquellen. Sie benötigt zur Ausführung kein Python.

## Funktionen

- Systemcheck für OpenVINO, Geräte, Runtime, Modelle und Systemvoraussetzungen
- Versionsgepinnte OpenVINO-Runtime als portables Intel-Archiv oder alternative WinGet-Installation
- Offizielle Intel-/Microsoft-Quellen für Bibliotheken, Assistenten für NPU- und Grafiktreiber
- SHA-256-Prüfung für Archive und Modelle, Authenticode-/Herausgeberprüfung für Installer
- Frei wählbares Datenverzeichnis; Voreinstellung ist `%LOCALAPPDATA%\OpenVINOWorkbench`
- Drei statische ONNX-Klassifikationsmodelle: SqueezeNet 1.1, MobileNetV2 und ResNet-101
- Mitgeliefertes Standardbild oder lokales eigener Bild über den Windows-Dateidialog
- ImageNet-Vorverarbeitung und Top-5-Ausgabe
- Einzelgeräte, alle geordneten HETERO-Permutationen und ein eigener paralleler Scheduler
- NPU-Hintergrundmodus mit niedriger Prozesspriorität, Efficiency-/Latency-Einstellung, deaktiviertem Turbo und optionaler Pause
- Ergebnisanzeige sowie JSON- und CSV-Export
- Peak-TOPS pro Gerät im Systemcheck (aus `DEVICE_GOPS`) und erreichte TOPS im Benchmark über `--flops` bzw. `gflops` in `config/models.json`
- Synthetischer INT8-Peak-Test (`--synthetic`, Menü `9`): standardmäßig Größen-Sweep über 512–4096 mit BEST-Zeile pro Gerät, dichte Matmul gegen den Geräte-Peak, mit automatischer Graph-Anpassung pro Plugin
- NPU-Turbo-Steuerung (`--turbo on|off`) und Windows-Energieschema-Anzeige/-Wechsel (`--power-scheme`, Menü `P`) sowie temporärer Power-Boost mit automatischem Restore (`--boost-power`, Menü `T`) für Maximalleistungs-Messungen

## Wichtiger Status

Der plattformunabhängige Kern ist mit 22 Tests abgedeckt. Alle drei Modelle wurden zusätzlich mit der echten OpenVINO-2026.3.1-Runtime auf CPU, GPU und NPU kompiliert und ausgeführt; die Windows-Executable wird mit MSVC gebaut und auf dem Zielnotebook validiert. Die aktuelle Oberfläche ist eine native Win32-Konsole, keine grafische Direct2D-Oberfläche. Eine echte Leistungsmessung in Watt ist nicht enthalten.

## Schnellstart nach dem Windows-Build

```bat
OpenVINOWorkbench.exe --check
OpenVINOWorkbench.exe --download-runtime
OpenVINOWorkbench.exe --download-models --model all
OpenVINOWorkbench.exe --benchmark --model all --matrix recommended --iterations 20 --warmup 3
```

Ohne Kommandozeilenargumente startet das interaktive Menü. Dort startet `B` den Benchmark, `3` wählt das Standardbild oder ein eigenes Bild und `8` schaltet den NPU-Hintergrundmodus um.

Ein eigener Bildlauf auf ausschließlich der NPU:

```bat
OpenVINOWorkbench.exe --benchmark --model mobilenetv2 --matrix single --background --background-delay-ms 20 --iterations 100 --image "C:\Pictures\test.jpg"
```

## Dokumentation

- [Windows-Build](docs/BUILD-WINDOWS.md)
- [Bedienung und Kommandozeile](docs/USAGE.md)
- [Architektur](docs/ARCHITECTURE.md)
- [Benchmark-Methodik](docs/BENCHMARKING.md)
- [Quellen und Sicherheit](docs/SOURCES-AND-SECURITY.md)
- [Verifikation und offene Zielplattform-Tests](docs/VERIFICATION.md)
- [Herkunft der mitgelieferten Assets](assets/PROVENANCE.md)
