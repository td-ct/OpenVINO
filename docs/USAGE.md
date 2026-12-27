# Bedienung

## Interaktives Menü

Ohne Argumente startet die native Konsole ein Menü:

| Taste | Funktion |
|---|---|
| `1` | System-, Geräte-, Runtime- und Modellcheck |
| `2` | Runtime und ausgewählte Modelle herunterladen |
| `3` | Standardbild oder eigenes Bild über den Windows-Dialog auswählen |
| `4` | `all`, `simple`, `medium`, `heavy` oder eine Modell-ID auswählen |
| `5` | `recommended`, `all`, `single`, `hetero` oder `parallel` auswählen |
| `6` | Iterationen und Warmup setzen |
| `7` | Dependency installieren oder offizielle Treiberseite öffnen |
| `8` | NPU-Hintergrundmodus und Pause zwischen Inferenzen einstellen |
| `9` | Synthetischer INT8-Peak-Test: Größen-Sweep (Standard) oder Einzelgröße, danach NPU-Turbo on/off |
| `P` | Energieschema anzeigen und systemweit wechseln (mit Bestätigung) |
| `T` | Temporären Power-Boost für Benchmark-Läufe umschalten (an/aus) |
| `B` | Benchmark mit den aktuellen Einstellungen starten |
| `U` | Windows Update öffnen |
| `Q` | Beenden |

Eigene Bilder bleiben lokal. Die App lädt sie nicht auf einen Server hoch.

## Kommandozeile

```text
--check
--download-runtime
--download-models [--model all|simple|medium|heavy|id]
--install <dependency-id>
--benchmark [Optionen]
--synthetic [--sweep] [--size 4096] [--device all|CPU|GPU|NPU] [--iterations 20] [--warmup 3] [--turbo on|off]
--power-scheme <high-performance|balanced|power-saver>
--open-update
--help
```

Allgemeine Optionen:

```text
--resource-root <verzeichnis>
--data-root <verzeichnis>
--image <bilddatei>
--model <auswahl>
--matrix <recommended|all|single|hetero|parallel>
--iterations <anzahl>
--warmup <anzahl>
--background
--background-delay-ms <millisekunden>
--output <dateipraefix>
--flops <gflops>
--size <matrixgroesse>
--sweep
--turbo <on|off>
--boost-power
--device <all|CPU|GPU|NPU>
```

`--flops` überschreibt die GFLOPs-Angabe aus `config/models.json` und ergänzt erreichte TOPS (GFLOPs × FPS / 1000) in jeder Benchmark-Zeile sowie als Spalte `achievedTops` in CSV/JSON. `--synthetic` startet den synthetischen Peak-Test (siehe [Benchmark-Methodik](BENCHMARKING.md)): Standard ist ein Größen-Sweep (512, 1000, 1024, 2048, 4096; 1000 dient als nicht-aligned Referenz) mit BEST-Zeile pro Gerät, `--size N` misst stattdessen eine einzelne Matrixgröße, `--sweep` erzwingt die Leiter explizit. `--device` beschränkt den Lauf auf ein Gerät. `--turbo on|off` schaltet die NPU-Turbo-Property für die synthetischen Kompilate (Standard: on, nur auf die NPU angewandt, mit automatischem Retry ohne den Schlüssel bei Ablehnung). `--power-scheme` zeigt das aktive Windows-Energieschema und wechselt es nach Bestätigung systemweit; der Systemcheck (`--check`, Menü `1`) zeigt das Schema mit Warnung, wenn es nicht „High performance" ist. `--boost-power` (Menü `T`) schaltet für die Dauer eines Benchmark-/Synthetic-Laufs temporär auf „High performance" und stellt danach den vorherigen Zustand GUID-exakt wieder her — auch bei Fehlern und über einen Ctrl+C-Handler. Achtung: Während des Laufs gilt das Schema systemweit für alle Programme.

## Dependency-IDs

- `openvino-runtime-archive`: empfohlenes portables Intel-Archiv 2026.3.1
- `openvino-runtime-winget`: WinGet-Alternative 2026.3.0
- `vc-redist-x64`: gepinntes Microsoft Visual C++ Redistributable
- `intel-npu-driver`: offizielle Intel-NPU-Treiberseite
- `intel-graphics-driver`: offizielle Intel-Grafiktreiberseite

Installer und WinGet erfordern eine zusätzliche Bestätigung. Treiber können Administratorrechte und einen Neustart erfordern.

## Matrizen

Bei CPU, GPU und NPU enthält `all` pro Modell 19 Konfigurationen:

- 3 Einzelgeräteläufe
- 12 geordnete HETERO-Kombinationen aus Paaren und Tripeln
- 4 parallele Kombinationen aus Paaren und dem Tripel

`recommended` enthält bei allen drei Geräten fünf Läufe: NPU allein sowie NPU+GPU und NPU+GPU+CPU jeweils als HETERO und parallel.

## Modelle und Speicherbedarf

| ID | Stufe | Dateigröße |
|---|---|---:|
| `squeezenet1.1` | einfach | 4.956.208 Bytes |
| `mobilenetv2` | mittel | 13.964.571 Bytes |
| `resnet101` | schwer | 178.914.043 Bytes |

Alle drei zusammen sind etwa 198 MB. Das OpenVINO-Archiv ist etwa 208 MB groß. Vor dem Heavy-Lauf sollten ausreichend Speicher und Festplattenplatz vorhanden sein.

## Ergebnisse

Standardmäßig schreibt die App:

```text
%LOCALAPPDATA%\OpenVINOWorkbench\results\last-benchmark.json
%LOCALAPPDATA%\OpenVINOWorkbench\results\last-benchmark.csv
```

JSON enthält alle Top-5-Vorhersagen und vollständigen Zeitwerte. CSV eignet sich für Tabellenkalkulationen. `--output "D:\results\lauf1"` ändert das Dateipräfix.
