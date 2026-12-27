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
| `N` | NPU-Hintergrundmodus/Pause und Turbo einstellen; zeigt den aktuellen Turbo-Zustand `on`/`off` |
| `9` | Nur synthetische Sweep-/Größen-Optionen einstellen; startet keinen Lauf |
| `L` | Synthetisches Profil (`manual`/`peak`/`decode`/`auto`) sowie Turm-/Request-/IR-Optionen: Layer, Requests, Hint, NPU-Tiles, NNCF-IR, Shape, Precision-Profiling und CPU-`exec_type`-Nachweis |
| `P` | Energieschema anzeigen und systemweit wechseln (mit Bestätigung) |
| `T` | Temporären Power-Boost für Benchmark-Läufe umschalten (an/aus) |
| `A` | Synthetic-Parameter automatisiert optimieren und gerätespezifisch speichern; danach `S` verwenden |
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
                      [--profile manual|peak|decode|auto] [--memory-limit-mb 4096]
                      [--iterations 20] [--warmup 3] [--turbo on|off] [--boost-power]
                      [--layers 1] [--requests 1|auto] [--hint throughput|latency] [--tiles N]
                      [--synthetic-ir model.xml --ir-shape MxKxN]
                      [--check-precision|--no-precision-check]
                      [--cpu-evidence|--no-cpu-evidence]

# Auto-Tuning (Menü A); anschließend S bzw. --profile auto verwenden
--auto-tune [--device all|CPU|GPU|NPU] [--memory-limit-mb 4096]
            [--iterations 20] [--warmup 3] [--synthetic-ir model.xml --ir-shape MxKxN]

# Optionale externe Werkzeuge (keine automatische Installation)
--external-tools
--benchdnn [--size 1024] [--boost-power]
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
--profile <manual|peak|decode|auto>
--memory-limit-mb <0..n> (0 = unbegrenzt)
--auto-tune
--layers <1..64>
--requests <1..64|auto>
--hint <throughput|latency>
--tiles <positive NPU tile count>
--turbo <on|off>
--device <all|CPU|GPU|NPU>
--synthetic-ir <static quantized OpenVINO IR XML>
--ir-shape <MxKxN>
--check-precision
--no-precision-check
--cpu-evidence
--no-cpu-evidence
```

Externe Werkzeuge (eigene Kommandos, keine automatische Installation):

```text
--external-tools
--benchdnn [--size N]
```

`--image-benchmark` (Alias `--benchmark`) startet ausschließlich den Bild-Benchmark; die Menütaste `B` entspricht diesem Kommando. `--flops` überschreibt die GFLOPs-Angabe aus `config/models.json` und ergänzt erreichte TOPS (GFLOPs × FPS / 1000) in jeder Benchmark-Zeile sowie als Spalte `achievedTops` in CSV/JSON. `--synthetic-benchmark` (Alias `--synthetic`) startet den synthetischen Peak-Test; die Menütaste `S` entspricht diesem Kommando (siehe [Benchmark-Methodik](BENCHMARKING.md)): Standard ist der bisherige Größen-Sweep (512, 1000, 1024, 2048, 4096; 1000 dient als nicht-aligned Referenz) mit BEST-Zeile pro Gerät. `--full-sweep` erweitert die Leiter um 1, 16, 64, 128, 256, 768, 1536 und 3072; `--size N` misst stattdessen eine einzelne Matrixgröße, `--sweep` wählt die Standardleiter. `--layers N` verkettet N statische MatMuls (1–64, Standard 1), die FLOP-Formel lautet `2·M·N·K·L`. `--synthetic-ir <xml>` importiert stattdessen genau ein statisches quantisiertes OpenVINO-IR inklusive passender BIN-Datei. `--ir-shape MxKxN` muss zu Input `[M,K]` und Output `[M,N]` passen; `--layers` muss der Zahl der MatMul-Knoten entsprechen. Ein expliziter `--sweep`/`--full-sweep` wird mit IR abgelehnt; für eine Leiter ist ein Lauf pro statischem IR vorgesehen. `--check-precision` ist für importierte NPU-IRs standardmäßig aktiv, aktiviert `PERF_COUNT` und wertet nach der Zeitmessung ein temporäres NPU-Task-Profil aus. Angezeigt werden die DPU-Eingangs-Tensortypen der MatMul-Tasks; die Umgebungsvariablen werden danach wiederhergestellt und die temporäre Datei gelöscht. `--no-precision-check` schaltet Profiling und seinen möglichen Overhead für einen separaten Maximallauf ab. Eine prozentuale INT8-Peak-Anzeige erfolgt nur bei Plain-i8, durchgehend INT8-meldenden CPU-MatMul-`exec_type`-Einträgen oder wenn alle profilierten MatMul-DPU-Tasks ausschließlich INT8-/UINT8-Eingänge haben; FQ allein oder `exec_type=DPU` allein ist kein Nachweis. Ausgaben dürfen durch Dequantisierung weiterhin FP16/FP32 sein. `--requests N|auto` misst N asynchrone Requests; `auto` verwendet `OPTIMAL_NUMBER_OF_INFER_REQUESTS` des kompilierten Modells. `--hint throughput|latency` wählt den Performance-Hint, `--tiles N` setzt `NPU_TILES` ausschließlich für die NPU. `--device` beschränkt den Lauf auf ein Gerät; für isolierte Protokoll-Messungen sind separate Aufrufe pro Gerät zu verwenden. `--turbo on|off` schaltet die NPU-Turbo-Property für die synthetischen Kompilate (Standard: on, nur auf die NPU angewandt, mit Retry ohne den Schlüssel ausschließlich bei einer Turbo-Property-Fehlermeldung). `--power-scheme` zeigt das aktive Windows-Energieschema und wechselt es nach Bestätigung systemweit; der Systemcheck (`--check`, Menü `1`) zeigt das Schema mit Warnung, wenn es nicht „High performance" ist. `--boost-power` (Menü `T`) schaltet für die Dauer eines Benchmark-/Synthetic-Laufs temporär auf „High performance" und stellt danach den vorherigen Zustand GUID-exakt wieder her — auch bei Fehlern und über einen Ctrl+C-Handler. Achtung: Während des Laufs gilt das Schema systemweit für alle Programme.

`--profile peak` setzt für generierte Türme `throughput`, automatische Requests, 50 Iterationen, 10 Warmup-Runden und vier Layer; `decode` wählt Größe 1, einen Layer/Request, `latency` und 100 Iterationen. Explizite CLI-Optionen haben Vorrang, und importierte IRs behalten Shape und Layer-Zahl. Vor jedem Synthetic-Lauf zeigt die App Netzteil-/Batteriestatus, aktives Energieschema und eine konservative Graph-Speicherabschätzung. `--memory-limit-mb` (Standard 4096, `0` = unbegrenzt) bricht bei überschrittener Schätzung vor dem Kompilieren ab; Plugin-/Runtime-Speicher kommt zusätzlich hinzu. Die vollständigen effektiven Parameter werden vor und nach dem Lauf ausgegeben. Menü `N` zeigt und verändert den NPU-Turbo-Zustand. `A`/`--auto-tune` durchsucht nacheinander Geometrie (Size/Layer), Execution (Requests/Hint) und bei der NPU Tiles/Turbo. Jeder Kandidat wird dreimal kurz gemessen und über den Median bewertet; der Gewinner erhält drei abschließende Validierungsläufe mit den eingestellten vollen Iterationen. Die Profile liegen gerätespezifisch unter `%LOCALAPPDATA%\OpenVINOWorkbench\config\synthetic-tuned-<device>.json` (bei eigenem `--data-root` entsprechend dort). `S` mit Profil `auto` verwendet diese Werte pro Gerät; `manual`, `peak` oder `decode` verlässt den Automodus.

`--cpu-evidence` aktiviert zusätzliche CPU-`PERF_COUNT`-Profilierung (Standard: aus) und klassifiziert MatMul-`exec_type`-Werte in AMX-INT8, VNNI-INT8, andere INT8-, gemischte/ambiguous und Floating-Pfade. Gemischte Marker wie `u8s8f32` werden konservativ als ambiguous gezählt und öffnen das INT8-Peak-Gate nicht; auch `s8` wird erkannt. Die Ausgabe enthält Beispiele und Zähler; `exec_type` kann falsche Implementierungsnamen melden und ist daher kein physischer ISA-Beweis. Zur Gegenprüfung eignen sich `ONEDNN_VERBOSE=1` oder ein `ONEDNN_MAX_CPU_ISA`-A/B-Lauf. Auf Hardware ohne AMX ist ein VNNI-/anderer INT8-Nachweis das erwartete maximale Ergebnis, kein AMX-Nachweis. GPU-Läufe zeigen `GPU_MEMORY_STATISTICS`, sofern der Treiber die Property liefert. Live-EU-Auslastung, Takt, Leistung und Temperatur stellt OpenVINO GPU nicht bereit. `--external-tools` erkennt vorhandene Werkzeuge nur; `--benchdnn` führt einen separaten oneDNN-Lauf aus, wenn `benchdnn.exe` bereits vorhanden ist (ohne `--size` Standard 1024); der Prozess läuft bis zu seinem Ende oder Ctrl+C, ein separater Timeout ist nicht implementiert. PresentMon/Intel Telemetry werden nicht automatisch gestartet, und `intel_gpu_top` ist kein Windows-Backend.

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
