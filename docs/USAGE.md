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
| `9` | Nur synthetische Sweep-/Größen-/Turbo-Optionen einstellen; startet keinen Lauf |
| `L` | Nur synthetische Turm-/Request-Optionen: Layer, Requests, Performance-Hint und NPU-Tiles |
| `P` | Energieschema anzeigen und systemweit wechseln (mit Bestätigung) |
| `T` | Temporären Power-Boost für Benchmark-Läufe umschalten (an/aus) |
| `B` | **Bild-Benchmark** mit den aktuellen Bildeinstellungen starten |
| `S` | **Synthetischen Benchmark** mit den aktuellen Synthetic-Einstellungen starten |
| `U` | Windows Update öffnen |
| `Q` | Beenden |

Eigene Bilder bleiben lokal. Die App lädt sie nicht auf einen Server hoch.

## Kommandozeile

```text
--check
--download-runtime
--download-models [--model all|simple|medium|heavy|id]
--install <dependency-id>
# Bild-Benchmark (Menü B); --benchmark ist der kompatible Alias
--image-benchmark [--model all] [--matrix recommended|all|single|hetero|parallel]
                  [--image path] [--iterations 20] [--warmup 3]
                  [--flops <gflops>] [--background] [--background-delay-ms 10]
                  [--output prefix] [--boost-power]

# Synthetischer Benchmark (Menü S); --synthetic ist der kompatible Alias
--synthetic-benchmark [--sweep|--full-sweep] [--size 4096] [--device all|CPU|GPU|NPU]
                      [--iterations 20] [--warmup 3] [--turbo on|off] [--boost-power]
                      [--layers 1] [--requests 1|auto] [--hint throughput|latency] [--tiles N]
--power-scheme <high-performance|balanced|power-saver>
--open-update
--help
```

Gemeinsame Optionen:

```text
--resource-root <verzeichnis>
--data-root <verzeichnis>
--runtime-root <verzeichnis>
--iterations <anzahl>
--warmup <anzahl>
--boost-power
```

Nur Bild-Benchmark (sowie `--model` beim Modell-Download):

```text
--image <bilddatei>
--model <auswahl>
--matrix <recommended|all|single|hetero|parallel>
--background
--background-delay-ms <millisekunden>
--output <dateipraefix>
--flops <gflops>
```

Nur synthetischer Benchmark:

```text
--size <matrixgroesse>
--sweep
--full-sweep
--layers <1..64>
--requests <1..64|auto>
--hint <throughput|latency>
--tiles <positive NPU tile count>
--turbo <on|off>
--device <all|CPU|GPU|NPU>
```

`--image-benchmark` (Alias `--benchmark`) startet ausschließlich den Bild-Benchmark; die Menütaste `B` entspricht diesem Kommando. `--flops` überschreibt die GFLOPs-Angabe aus `config/models.json` und ergänzt erreichte TOPS (GFLOPs × FPS / 1000) in jeder Benchmark-Zeile sowie als Spalte `achievedTops` in CSV/JSON. `--synthetic-benchmark` (Alias `--synthetic`) startet den synthetischen Peak-Test; die Menütaste `S` entspricht diesem Kommando (siehe [Benchmark-Methodik](BENCHMARKING.md)): Standard ist der bisherige Größen-Sweep (512, 1000, 1024, 2048, 4096; 1000 dient als nicht-aligned Referenz) mit BEST-Zeile pro Gerät. `--full-sweep` erweitert die Leiter um 1, 16, 64, 128, 256, 768, 1536 und 3072; `--size N` misst stattdessen eine einzelne Matrixgröße, `--sweep` wählt die Standardleiter. `--layers N` verkettet N statische MatMuls (1–64, Standard 1), die FLOP-Formel lautet `2·M·N·K·L`. `--requests N|auto` misst N asynchrone Requests; `auto` verwendet `OPTIMAL_NUMBER_OF_INFER_REQUESTS` des kompilierten Modells. `--hint throughput|latency` wählt den Performance-Hint, `--tiles N` setzt `NPU_TILES` ausschließlich für die NPU. `--device` beschränkt den Lauf auf ein Gerät; für isolierte Protokoll-Messungen sind separate Aufrufe pro Gerät zu verwenden. `--turbo on|off` schaltet die NPU-Turbo-Property für die synthetischen Kompilate (Standard: on, nur auf die NPU angewandt, mit automatischem Retry ohne den Schlüssel bei Ablehnung). `--power-scheme` zeigt das aktive Windows-Energieschema und wechselt es nach Bestätigung systemweit; der Systemcheck (`--check`, Menü `1`) zeigt das Schema mit Warnung, wenn es nicht „High performance" ist. `--boost-power` (Menü `T`) schaltet für die Dauer eines Benchmark-/Synthetic-Laufs temporär auf „High performance" und stellt danach den vorherigen Zustand GUID-exakt wieder her — auch bei Fehlern und über einen Ctrl+C-Handler. Achtung: Während des Laufs gilt das Schema systemweit für alle Programme.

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
