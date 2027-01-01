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
- Getrennte Einstiege: Bild-Benchmark über `--image-benchmark`/Menü `B`, synthetischer Benchmark über `--synthetic-benchmark`/Menü `S` (alte CLI-Aliase `--benchmark` und `--synthetic` bleiben gültig); Menü `9`/`L` konfiguriert nur noch Synthetic-Optionen
- Synthetischer INT8-Peak-Test mit optionalem MatMul-Turm (`--layers`), asynchronen Requests (`--requests auto|N`), Performance-Hints/NPU-Tiles und Standard- oder Full-Sweep; Plain-i8, FQ und profilierte INT8-Ausführung werden ausdrücklich unterschieden
- Synthetic-Profile `manual`/`peak`/`decode`/`auto` (`--profile`, Menü `L`), AC-/Power-Preflight und Speicherlimit (`--memory-limit-mb`, Standard 4096 MiB, `0` = unbegrenzt) sowie vollständige Ausgabe der effektiven Parameter vor und nach dem Lauf
- Automodus `A`/`--auto-tune`: sequenzielle Kandidatensuche mit Drei-Wiederholungs-Medianen, finaler Validierung und gerätespezifischen JSON-Profilen; anschließendes `S` mit Profil `auto` verwendet die optimierten Parameter
- Optionaler CPU-Ausführungsnachweis (`--cpu-evidence`): trennt AMX-INT8, VNNI-INT8, andere INT8-, gemischte/ambiguous und Floating-`exec_type`-Pfade; Profiling ist standardmäßig aus und der Nachweis ist keine physische ISA-Zusicherung
- GPU-Speicherstatistik über `GPU_MEMORY_STATISTICS` sowie ehrliche Telemetrie-Grenzen; optionale Erkennung externer Werkzeuge (`--external-tools`) und externer `benchdnn`-Abgleich (`--benchdnn`) ohne automatische Installation
- Import eines statischen NNCF-quantisierten OpenVINO-IR (`--synthetic-ir`, `--ir-shape MxKxN`) für echte NPU-Precision-Messungen, mit Task-Profil-Nachweis der DPU-Eingangsprecision und ohne Python zur Laufzeit
- NPU-Turbo-Steuerung (`--turbo on|off`) und Windows-Energieschema-Anzeige/-Wechsel (`--power-scheme`, Menü `P`) sowie temporärer Power-Boost mit automatischem Restore (`--boost-power`, Menü `P`) für Maximalleistungs-Messungen

## Wichtiger Status

Der plattformunabhängige Kern ist mit 24 Tests abgedeckt. Alle drei Modelle wurden zusätzlich mit der echten OpenVINO-2026.3.1-Runtime auf CPU, GPU und NPU kompiliert und ausgeführt; die Windows-Executable wird mit MSVC gebaut und auf dem Zielnotebook validiert. Die aktuelle Oberfläche ist eine native Win32-Konsole, keine grafische Direct2D-Oberfläche. Eine echte Leistungsmessung in Watt ist nicht enthalten; Live-GPU-EU-/Takt-/Power-Telemetrie wird nicht geschätzt. Der optionale CPU-`exec_type`-Nachweis ist keine physische ISA-Zusicherung und auf AMX-loser Hardware kein AMX-Nachweis. Der synthetische NPU-FQ-Graph allein ist kein Nachweis für native INT8-Ausführung. Für eine echte INT8-Messung kann ein NNCF-quantisiertes Referenz-IR importiert werden; ein solches Modell ist nicht mitgeliefert. Das Task-Profil kann INT8-/UINT8-DPU-Eingänge nachweisen; ohne diesen Nachweis bleibt der INT8-Peak nur eine Referenz. Ein erreichter Peak oder ein stabiles Plateau ist davon getrennt zu messen.

## SKU-Einordnung: Referenzplattformen vs. gemessener Core Ultra 7 355

Die Intel-Marketingfigur „50 + 120 + 10 = 180 TOPS" (NPU + GPU + CPU) gilt für die
X-Serie (Core Ultra X9 388H) — nicht für den hier getesteten Core Ultra 7 355 und
auch nicht für die gelegentlich als Referenz genannte Core Ultra 9 386H:

| Merkmal | X9 388H (180-TOPS-Referenz) | Ultra 9 386H | Ultra 7 355 (getestet) |
|---|---|---|---|
| Kerne | 16 | 16 (4P+8E+4LP-E) | 8 (4P+4LP-E, gemessen) |
| NPU | 50 TOPS | 50 TOPS | 49 TOPS |
| GPU | 120 TOPS, 12 Xe (Arc B390) | 40 TOPS, 4 Xe | 40 TOPS, 4 Xe, 32 EUs (gemessen) |
| CPU-KI | ~10 TOPS (AMX) | nicht verifiziert | ~2 TOPS Roofline (VNNI, kein AMX — pro Kern gemessen) |

Für den 355 gilt davon nur der NPU-Anteil (~50 TOPS, gleicher NPU 5 wie die 388H).
Die 120 GPU-TOPS und 10 CPU-TOPS sind Referenzwerte anderen Siliziums; der 355 ist
eine ~90-TOPS-Plattform (49 + 40 + ~2). Gegen die 386H ist der 355 bei der
CPU-Kernzahl schwächer (8 statt 16), die GPU ist identisch (beide 4 Xe, 40 TOPS).

Gemessene Bestwerte des synthetischen Benchmarks auf dem 355 (OpenVINO 2026.3.1):
NPU 23,93 TOPS (48 % von 49,15), GPU 30,35 TOPS (Suche) / 27,83 TOPS (Evidenz,
~68–74 % von 40,96), CPU 1,85 TOPS (praktisch an der VNNI-Roofline).

**Messstatus:** Alle TOPS-/FPS-/Latenzwerte, CPUID-/XCR0-Befunde (pro Kern
angepinnt), die Core-Topologie, die GPU-EU-Anzahl und die oneDNN-Kernel werden auf
dem Testsystem gemessen. Die Peak-Referenzen (49,15/40,96 TOPS) stammen aus der
Treiber-Property `DEVICE_GOPS` und sind nicht hartkodiert. Die angezeigten TOPS
sind abgeleitete Messgrößen: gemessene Inferenzen/s (Wall-Clock-Zeit, gezählte
Inferenzen) multipliziert mit der nominalen FLOP-Zahl des Graphen
(2·M·N·K·Layer); es werden keine Hardware-Counter (PMU) ausgelesen, die tatsächliche
MAC-Operationen zählen. Jede Zeile stammt aus einem real ausgeführten Lauf —
Timeouts und übersprungene Kandidaten werden als solche markiert, es gibt keine
Extrapolation. Padding-Mehrarbeit bei nicht ausgerichteten Größen (z. B. 1000) ist
in der nominalen FLOP-Zahl nicht enthalten; die Checksummen verifizieren die
Ausgabewerte. Die 386H-/388H-Werte in der Tabelle sind Herstellerangaben
(Intel ARK, Fachpresse) und wurden nicht auf eigener Hardware gemessen; die
CPU-Roofline (~2 TOPS) ist eine überschlägige Rechnung. Live-GPU-EU-/Takt-/Power-Telemetrie exponiert OpenVINO nicht und wird
nicht geschätzt.

## Schnellstart nach dem Windows-Build

```bat
OpenVINOWorkbench.exe --check
OpenVINOWorkbench.exe --download-runtime
OpenVINOWorkbench.exe --download-models --model all
OpenVINOWorkbench.exe --image-benchmark --model all --matrix recommended --iterations 20 --warmup 3
```

Ohne Kommandozeilenargumente startet das interaktive Menü. Dort startet `B` den Bild-Benchmark und `S` den synthetischen Benchmark; `A` optimiert zuerst die Synthetic-Parameter und `S` verwendet sie danach im Profil `auto`. `9` und `L` verändern nur die Synthetic-Optionen. `3` wählt das Standardbild oder ein eigenes Bild; `P` öffnet das Performance-Submenü (Power-Scheme, Power-Boost, NPU-Turbo, NPU-Hintergrundmodus, CPU-Affinität, oneDNN-ISA-Cap und -Verbose).

Ein eigener Bildlauf auf ausschließlich der NPU:

```bat
OpenVINOWorkbench.exe --image-benchmark --model mobilenetv2 --matrix single --background --background-delay-ms 20 --iterations 100 --image "C:\Pictures\test.jpg"
```

Ein statisches NNCF-IR wird pro Lauf importiert; Shape und Layer-Zahl müssen zum Modell passen. Das Beispiel misst ohne Profiling-Overhead; für den Precision-Nachweis `--no-precision-check` weglassen oder `--check-precision` setzen:

```bat
OpenVINOWorkbench.exe --synthetic-benchmark --device NPU --synthetic-ir "C:\models\tower_m256.xml" --ir-shape 256x2048x2048 --layers 16 --iterations 50 --no-precision-check
```

## Dokumentation

- [Windows-Build](docs/BUILD-WINDOWS.md)
- [Bedienung und Kommandozeile](docs/USAGE.md)
- [Architektur](docs/ARCHITECTURE.md)
- [Benchmark-Methodik](docs/BENCHMARKING.md)
- [Quellen und Sicherheit](docs/SOURCES-AND-SECURITY.md)
- [Verifikation und offene Zielplattform-Tests](docs/VERIFICATION.md)
- [Herkunft der mitgelieferten Assets](assets/PROVENANCE.md)
