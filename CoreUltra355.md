# Core Ultra 7 355: CPU, GPU, NPU und TOPS/PTOPS

**Stand der Quellenrecherche:** 2026-12-27

**Betrachtete Plattform:** Intel Core Ultra 7 Processor 355 (Panther Lake), Windows, OpenVINO 2026.3.1

**Zweck:** Grundlage für den synthetischen MatMul-Benchmark der OpenVINO Workbench und für die Interpretation der gemessenen TOPS.

Dieses Dokument sammelt die für dieses Benchmark relevanten offiziellen Intel-/OpenVINO-Aussagen und die lokal durchgeführten Messungen. Es ist keine vollständige Kopie sämtlicher Intel-Dokumente. Vor allem wird zwischen vier Dingen streng getrennt:

1. was Intel veröffentlicht,
2. was OpenVINO aus einem Graphen macht,
3. was lokal tatsächlich gemessen wurde,
4. was weiterhin nicht bewiesen ist.

## 1. Zuerst: Was bedeutet PTOPS?

**P steht für `Peak`, nicht für `Predicted`.** Intel expandiert die Abkürzung im Quick Reference Guide als **Peak Tera Operations Per Second**.

Der Wert ist zwar eine Berechnung beziehungsweise eine Prognose unter Annahmen, aber das Akronym bedeutet nicht „Predicted TOPS“. Die Intel-Fußnote definiert NPU- und GPU-PTOPS als **calculated values** unter anderem für maximale Frequenz, Datentyp sowie Design- und Workload-Parameter.

Wichtig für diesen Benchmark:

- Der **PTOPS-/Peak-TOPS-Wert** ist ein theoretischer oder unter bestimmten Bedingungen ermittelter Hardware-Peak.
- **Achieved TOPS** ist das, was eine bestimmte Anwendung mit einem bestimmten Graphen, Compiler, Treiber und Energieschema tatsächlich erreicht.
- Ein Plateau der eigenen Anwendung beweist daher nicht, dass Intels ursprüngliches Peak-Protokoll reproduziert wurde.
- Die hier verwendete Formel ist `TOPS = 2 · M · N · K · L / t` für `L` MatMuls. Sie zählt Multiplikation und Addition als zwei Operationen. Sie sagt nichts über die Auslastung einzelner Cores, Xe-Einheiten oder NPU-Tiles aus.

## 2. Die relevanten offiziellen Intel-Aussagen

| Quelle | Veröffentlichte Aussage | Bedeutung für den Benchmark |
|---|---|---|
| [Intel ARK: Core Ultra 7 355](https://www.intel.com/content/www/us/en/products/sku/245722/intel-core-ultra-7-processor-355-12m-cache-up-to-4-70-ghz/specifications.html) | 4 P-Cores, 4 Low-Power-Efficient-Cores, 8 Threads, 12 MB Cache; GPU mit 4 Xe-Cores bis 2,5 GHz; **GPU Peak TOPS (INT8): 40**; **NPU Peak TOPS (INT8): 49** | Das sind ganze CPU-/GPU-/NPU-Angaben, keine Werte pro Core, Xe-Core oder NPU-Tile. Für die CPU enthält diese ARK-Seite keinen eigenen Peak-TOPS-Wert. |
| Dieselbe ARK-Seite, GPU-Definition | GPU-Peak-TOPS bezeichnet den Peak für **XMX-Workloads mit INT8 und dichten Modellen** | Ein beliebiger FP32-/FQ-Graph oder ein nicht nachgewiesener XMX-Kernel ist nicht automatisch mit diesem Wert vergleichbar. |
| Dieselbe ARK-Seite, NPU-Definition | Die NPU-Zahl wird als höchste gemessene Rate von INT8-Operationen beschrieben | Intel nennt hier keine öffentliche, vollständige Reproduktionsanleitung mit Modell, Shapes, Compiler-Flags, Treiber und Messdauer. |
| [Intel Core Ultra Series 3 Quick Reference Guide](https://cdrdv2-public.intel.com/871380/Intel%20Core%20Ultra%20Series%203%20Processors%20-%20Quick%20Reference%20Guide%20v1.pdf) | NPU- und GPU-PTOPS sind **calculated values** unter Annahmen; XMX-Systolic-Arrays begünstigen den berechneten Wert. Die 355-Zeile nennt NPU 49 und GPU 40 bei 4 Xe-Cores/2,5 GHz | Die veröffentlichte Zahl ist nicht als garantierte OpenVINO-Anwendungsleistung zu lesen. |
| [Intel Technology Tour 2025 – Panther Lake](https://cdrdv2-public.intel.com/866361/ITT_2025_Panther_Lake_Recap1.pdf) | 3rd-gen-Xe-Core: 8 × 512-bit Vector Engines und 8 × 2048-bit XMX Engines. In der größten gezeigten Plattformkonfiguration: CPU bis 10 TOPS (VNNI & AVX), NPU5 bis 50 TOPS (MAC Arrays), GPU bis 120 TOPS (Xe3 XMX), Platform bis 180 TOPS | Die 10/50/120/180-Werte gelten für die gezeigte Top-Konfiguration, **nicht als Einzelwerte des 355**. Die Xe-Core-Angabe hilft bei der Einordnung von Vector- und Matrix-Einheiten. |
| [Intel Performance Index – ITT 2025](https://edc.intel.com/content/www/us/en/products/performance/benchmarks/intel-technology-tour-itt-2025/) | Verbesserungen einzelner Xe3-/NPU5-Funktionen beruhen auf einer internen Auswahl von Microbenchmarks, clock-normalisiert, auf einer Pre-Release-Engineering-Plattform mit Pre-Release-Software | Das ist eine grobe methodische Beschreibung, aber kein vollständig reproduzierbares Protokoll für die exakten 40/49-TOPS-Werte des 355. |
| [OpenVINO Precision Control](https://docs.openvino.ai/2026/openvino-workflow/running-inference/optimize-inference/precision-control.html) | Unterscheidet **Model storage precision (IR precision)** und **Model inference precision**. Die Inference-Precision hängt nicht allein von der IR-Precision ab. Quantisierte Operatoren können bei fehlender Hardware-Beschleunigung in Floating Point laufen | Ein `i8`-Datentyp im IR oder eine FQ-Annotation allein beweist keine INT8-Ausführung. |
| [OpenVINO CPU Device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/cpu-device.html) | CPU unterstützt unter anderem INT8/UINT8; die Auswahl hängt von IR-Operation, Quantisierungs-Primitiven und Hardware ab. `THROUGHPUT` kann mehrere Streams erzeugen; `LATENCY` ist für geringe Latenz vorgesehen | Performance-Hint, Streams, Threads und Precision sind unterschiedliche Einstellungsebenen. |
| [OpenVINO GPU Device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/gpu-device.html) | `u1/u8/i8` werden nur für quantisierte Operationen verwendet und nicht automatisch für beliebige nicht quantisierte Operationen ausgewählt. Neuere Xe-GPUs können i8/u8 beschleunigen | Auch hier ist die tatsächliche Primitive-/Kernel-Precision zu prüfen. |
| [OpenVINO NPU Device](https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html) | Die allgemeine Seite nennt F32/F16 und quantisierte Modelle, die INT8 oder gemischt FP16/INT8 sein können; sie enthält außerdem den allgemeinen Satz **„Computation precision for the HW is FP16“**. `max_tiles` ist das verfügbare Maximum, der Compiler darf weniger wählen; `tiles` überschreibt die Compiler-Auswahl | Die allgemeine Doku ersetzt kein task- oder kernel-spezifisches Precision-Profiling. Sie ist auch ein Grund, NPU-Tensor-Typen nicht vorschnell mit der internen MAC-Precision gleichzusetzen. |
| [OpenVINO FakeQuantize-1](https://docs.openvino.ai/2026/documentation/openvino-ir-format/operation-sets/operation-specs/quantization/fake-quantize-1.html) | FakeQuantize quantisiert Floating-Point-Werte in diskrete **Floating-Point**-Werte; die Ausgabe hat denselben Floating-Point-Typ wie die Eingabe | FQ ist eine Quantisierungsannotation, nicht automatisch ein Hardware-Kernel mit Integer-Arithmetik. |
| [OpenVINO Performance-Messmethodik](https://docs.openvino.ai/2026/about-openvino/performance-benchmarks/getting-performance-numbers.html) | Misst tatsächliche Inferenzzeit ohne Pre/Postprocessing und berichtet FPS; empfiehlt viele Iterationen, Warmup und Kontrolle von Power/Throttling | Das ist Anwendungs-Benchmarking, nicht Intels Silizium-Peak-Validierung. |
| [NPU Compiler Profiling Guide](https://github.com/openvinotoolkit/npu_compiler/blob/develop/guides/how_to_use_profiling.md) | Task-Profiling ist experimentell und kann je nach NPU-Generation unvollständig sein. Profiling erzeugt zusätzlichen CMX-/DMA-Overhead; Zeitstempel und DMA-/DPU-Überlappungen haben plattformabhängige Grenzen | DPU-/DMA-Zeiten sind hilfreich für Engpassanalysen, aber keine direkte MAC-Auslastungs- oder Precision-Messung. Für Maximalläufe sollte Profiling getrennt betrachtet werden. |

**Ergebnis der Quellenprüfung:** In den geprüften öffentlichen Quellen wurde kein vollständiges, reproduzierbares Intel-Protokoll für die exakten 40/49-TOPS-Werte des Core Ultra 355 gefunden. Öffentlich belegt sind Peak-Definitionen, Annahmen und teilweise hohe Beschreibungen interner Microbenchmarks. Das ist nicht dasselbe wie die Behauptung, Intel habe generell keine Messverfahren.

## 3. CPU: P-Cores, LP-E-Cores, parallele Modi und INT8

### 3.1 Was Intel zur CPU des 355 veröffentlicht

Die ARK-Seite nennt für den Core Ultra 7 355:

- **4 Performance-Cores (P-Cores)**
- **4 Low-Power-Efficient-Cores (LP-E-Cores)**
- **8 Threads insgesamt**
- **12 MB Intel Smart Cache**
- bis zu **4,7 GHz**

Die ARK-Seite veröffentlicht für diesen SKU **keinen separaten CPU-Peak-TOPS-Wert**. Die in der Intel-Technology-Tour genannte CPU-Größe von bis zu 10 TOPS mit „VNNI & AVX“ gehört zur größten gezeigten Plattformkonfiguration und darf nicht als gemessener 355-CPU-Wert ausgegeben werden.

### 3.2 Unterschied zwischen P-Core und LP-E-Core

Die allgemeine Idee der hybriden Intel-Architektur ist:

| Eigenschaft | P-Core | LP-E-Core |
|---|---|---|
| Primäres Ziel | hohe Einzelthread-/Latenzleistung und hohe IPC | bessere Energieeffizienz bei geringerer Fläche und niedrigerem Peak |
| Typische Verwendung | rechenintensive Vordergrundarbeit, schwere Einzelthreads | Hintergrundarbeit, effizientere parallele Arbeit, energiebewusste Last |
| Lokale CPUID-Zuordnung | logische CPUs **0–3**, Core Type `0x40` (`Core`) | logische CPUs **4–7**, Core Type `0x20` (`Atom`) |
| Lokale Windows-Efficiency-Class | Class **1** | Class **0** |
| Lokale Cache-Topologie | 48 KiB L1D pro Core, jeweils 3 MiB L2, gemeinsam genutzter 12-MiB-L3-Bereich | 32 KiB L1D pro Core, gemeinsam genutzter 4-MiB-L2-Bereich |

Die Cache-Zeilen und die CPUID-Zuordnung sind **lokale Systemmessungen**, keine zusätzlichen ARK-Spezifikationen. Sie erklären, warum „8 logische CPUs“ nicht „8 gleiche Rechenwerke“ bedeutet.

Intel Thread Director und der Windows-Scheduler können Threads ohne manuelle Affinity auf passende Cores verteilen. Das ist eine dynamische Planung, keine Garantie, dass ein OpenVINO-MatMul immer nur P-Cores oder immer alle acht Cores benutzt. Für eine Aussage über die tatsächlich benutzten Cores sind Affinity-Setzung und/oder Thread-/CPU-Telemetrie erforderlich.

### 3.3 Welche parallelen „Modi“ es gibt — und welche nicht

Diese Begriffe werden häufig vermischt:

| Ebene | Was sie steuert | Was sie nicht beweist |
|---|---|---|
| Windows / Intel Thread Director | Welcher logische Core einen Thread ausführen darf/soll | Keine bestimmte ISA oder Precision |
| OpenVINO `NUM_STREAMS` | Zahl der parallelen Inferenz-Streams; bei CPU hat jeder Stream einen Host-Thread | Nicht automatisch acht physikalische Cores |
| OpenVINO `INFERENCE_NUM_THREADS` | Worker-Threads innerhalb der CPU-Ausführung | Keine Aussage über P- versus LP-E-Core ohne Affinity/Telemetrie |
| App-`--requests N` | Zahl gleichzeitig gestarteter `InferRequest`-Objekte | Nicht dasselbe wie CPU-Threads oder NPU-Tiles |
| `--hint throughput` / `latency` | Durchsatz- beziehungsweise Latenzorientierung des Plugins | **Kein INT8-, FP16-, AVX2- oder AMX-Modus** |
| IR-/Quantisierungs-Graph und Plugin | Welche Precision und welcher Kernel ausgewählt werden | Nicht allein aus dem Performance-Hint ableitbar |

Intel veröffentlicht für diesen synthetischen Benchmark keine feste Zuordnung wie „P-Cores = Modus A, LP-E-Cores = Modus B“. Die Kernel- und Thread-Auswahl ist das Ergebnis von OpenVINO/oneDNN, Hardware-Erkennung, Graph und Affinity. Lokal wählten beide Cluster denselben AVX2-VNNI-Kernel; ihre unterschiedlichen TOPS-Werte entstehen nicht durch unterschiedliche Precision-Modi.

Lokal zeigte der Standardlauf mit einem Request `onednn_verbose ... nthr:2`. `OMP_NUM_THREADS=4` änderte diesen OpenVINO-Threadpool nicht. Die explizite Property `INFERENCE_NUM_THREADS=1` beziehungsweise `4` erzeugte dagegen nachweislich `nthr:1` beziehungsweise `nthr:4`.

Ohne gesetzte Affinity kann aus einer Whole-CPU-TOPS-Zahl **nicht** abgeleitet werden, ob P-Cores, LP-E-Cores oder beide Cluster parallel arbeiteten. Die folgenden Messungen verwenden deshalb Prozess-Affinity und Readback der tatsächlichen Maske.

### 3.4 Lokale CPU-Messungen: ganze Cluster versus Einzelcore

Bedingungen: 1024×1024-INT8-MatMul, ein Layer, 50 Iterationen/10 Warmup, Netzteil, temporär „High performance“, drei Wiederholungen. Die Werte sind Mediane und beziehen sich auf diesen einen Workload.

| Affinity / Threads | Median | Interpretation |
|---|---:|---|
| ein P-Core, `nthr=1` | **0,3675 TOPS** | Einzelcore-Referenz, nicht Intels Pro-Core-Peak |
| ein LP-E-Core, `nthr=1` | **0,2365 TOPS** | Einzelcore-Referenz, nicht Intels Pro-Core-Peak |
| vier P-Cores, `nthr=4` | **0,6355 TOPS** | ganzer P-Cluster/Prozess |
| vier LP-E-Cores, `nthr=4` | **0,5049 TOPS** | ganzer LP-E-Cluster/Prozess |

Die Skalierung ist nicht linear. Cache-, Speicherbandbreiten-, Synchronisations-, Takt- und Workload-Effekte können die Vier-Core-Werte begrenzen. Aus diesen Werten darf kein allgemeines Leistungsverhältnis aller P- und LP-E-Cores abgeleitet werden.

Die frühere automatische Gesamt-CPU-Messung lag bei ungefähr **2,0 TOPS** mit anderer Request-/Thread-Konfiguration. Sie ist ein Whole-CPU-Ergebnis und nicht direkt mit den isolierten Zeilen oben vergleichbar.

### 3.5 INT8, AVX2, VNNI und AMX auf diesem System

- **AVX2** ist eine Vektor-Instruktionserweiterung.
- **VNNI** (Vector Neural Network Instructions) beschleunigt insbesondere integer Dot-Product-/MAC-Operationen. Intels Marketingname im oneDNN-Umfeld ist hier **Intel DL Boost**.
- **AMX** (Advanced Matrix Extensions) ist eine separate Matrix-/Tile-Erweiterung und nicht mit AVX2-VNNI gleichzusetzen.

Lokaler Nachweis mit `ONEDNN_VERBOSE=1`:

```text
cpu,isa:Intel AVX2 with Intel DL Boost, float16 and bfloat16 support
inner_product,brgemm:avx2_vnni_2,...,src:s8 ...,wei:s8 ...,dst:s8 ...
```

Sowohl der gepinnte P-Core-Lauf als auch der gepinnte LP-E-Core-Lauf wählten diesen `brgemm:avx2_vnni_2`-Pfad. Die OpenVINO-Kurzangabe `brgemm_avx2_i8` ist weniger aussagekräftig; die oneDNN-Verbose-Ausgabe zeigt die tatsächlich gewählte Implementierung genauer.

CPUID enumerierte auf diesem System AVX-VNNI, aber keine AMX-Fähigkeit: Die relevanten AMX-Bits waren nicht gesetzt und CPUID Leaf `1E` lieferte null; oneDNN wählte ebenfalls keinen AMX-Kernel. Damit ist das ehrliche lokale Ergebnis **INT8 über AVX2/VNNI/DL Boost, nicht AMX**. Ein fehlender AMX-Pfad erklärt auch, warum man nicht einfach AMX-Peakwerte anderer Intel-CPUs auf den 355 übertragen darf.

## 4. GPU: Xe-Cores, Vector Engines, XMX und INT8

### 4.1 Intel-Angaben und lokale Gerätewerte

Für den 355 veröffentlicht ARK **40 TOPS INT8**, vier Xe-Cores und maximal 2,5 GHz. Die lokale OpenVINO-Property `DEVICE_GOPS` meldete **40,96 TOPS INT8** und **20,5 TOPS FP16**; lokal wurden 32 EUs gemeldet.

Die Intel-Technology-Tour beschreibt einen 3rd-gen-Xe-Core mit **8 Vector Engines und 8 XMX Engines**. Vector Engines und XMX/Matrix Engines sind verschiedene Recheneinheiten. Eine EU-Zahl allein sagt daher nicht, wie viele XMX-Einheiten ein Kernel benutzt.

Reine Arithmetik aus dem ganzen GPU-Peak:

| Größe | Rechnung | Wert | Aussagekraft |
|---|---|---:|---|
| ganzer GPU-Peak | lokal `DEVICE_GOPS` | **40,96 TOPS** | Geräteweiter Referenzpeak |
| pro Xe-Core | 40,96 / 4 | **10,24 TOPS** | nur Division, keine gemessene Einzel-Xe-Leistung |
| pro XMX-Engine | 40,96 / (4 × 8) | **1,28 TOPS** | nur Division unter der Annahme gleicher Verteilung |
| INT8-Operationen pro Zyklus/Xe-Core | 40,96e12 / (4 × 2,5e9) | **4096 Ops/Zyklus** | arithmetische Herleitung, kein Auslastungsnachweis |

Eine Division durch 32 EUs wäre ebenfalls nur Arithmetik und kein eigenständiges INT8-XMX-Rating pro EU.

### 4.2 Lokaler Precision- und Leistungsstand

Der bisher beste Whole-GPU-Median lag bei ungefähr **27,2 TOPS** (Bestätigungslauf etwa 26,8 TOPS), also rund **66 %** des lokalen 40,96-TOPS-Referenzpeaks. Das ist ein Anwendungs- und Workload-Ergebnis, kein Beweis für Intels Peak-Protokoll.

Für den genauen 4096er-Graphen mit vier Layern zeigte das Profiling:

```text
jit:gemm:any__i8
oneDNN: src:s8, wei:s8, dst:s8
```

Alle vier MatMul-Knoten meldeten den i8-Pfad; das FP32-Vergleichsmodell lief dagegen als `jit:gemm:any__f16`. Das ist starke Evidenz für einen INT8-Kernel-/Datenpfad. **Es beweist noch nicht, dass der Kernel die XMX-Matrixengines benutzt.** Der generische Name `jit:gemm:any` enthält diese Information nicht.

Eine Messung pro Xe-Core wurde nicht durchgeführt. `GPU_EXECUTION_UNITS_COUNT` ist eine read-only Eigenschaft; OpenVINO stellt hier keine ausreichende Live-Telemetrie für EU-/XMX-Auslastung, Takt, Leistung und Temperatur bereit.

### 4.3 Wie die GPU näher an ihren Peak kommen könnte

1. Zuerst den tatsächlich ausgewählten Kernel und seine XMX-Nutzung über Kernel-Quellen/ISA oder geeignete Intel-Telemetrie nachweisen.
2. Dichte INT8-Operationen mit guter Datenwiederverwendung und passendem Layout verwenden; unnötige Konvertierungen, Transponierungen und DDR-/Shared-Memory-Transfers vermeiden.
3. M/N/K und Batch getrennt variieren, statt nur eine quadratische Größe und viele Layer zu vergrößern. Ein längerer Turm kann Speicher- und Compile-Overhead erhöhen, ohne die Rechenwerke besser auszulasten.
4. Throughput-/Latency-Hints, Requests/Streams und Batching getrennt testen; FP16- und INT8-Varianten als Kontrolle fahren.
5. Netzteil, hohe Leistung, ausreichende Warmup-Phase, Wiederholungen und Thermik kontrollieren. Erst ein stabiler Median über viele Runden ist aussagekräftig.

## 5. NPU: NPU5, Tiles, QDQ und der frühere Hänger

### 5.1 Intel-/OpenVINO-Angaben

ARK nennt für den 355 **49 TOPS INT8** für die gesamte NPU. Lokal meldete OpenVINO **49,15 TOPS INT8**, **24,6 TOPS FP16** und **maximal 3 Tiles**.

Daraus folgt nicht, dass jeder Tile gemessene 16,38 TOPS liefert. `49,15 / 3 = 16,38` ist nur eine arithmetische Division. Die OpenVINO-Doku sagt ausdrücklich, dass der Compiler weniger Tiles als das Maximum wählen darf und `NPU_TILES` die Compiler-Auswahl überschreibt. Es ist kein Live-Auslastungszähler.

Die NPU-Doku beschreibt Turbo als Hinweis, die maximale NPU-Frequenz und Speicherthroughput innerhalb der Plattform-TDP zu halten. Turbo kann zusätzliche Compile-Zeit, zusätzlichen Speicherbedarf und Kompatibilitätsprobleme verursachen und ist für nachhaltige Last nicht unbedingt geeignet.

### 5.2 Lokale QDQ-Messungen und ihre Beweisgrenze

Für die späteren Messungen wurde ein statischer QDQ-ONNX-Graph erzeugt und als OpenVINO-IR importiert (nicht NNCF). Aktivierungen wurden als UINT8, Gewichte als INT8 quantisiert; auch die Ausgaben wurden QDQ-annotiert.

Bei 1024×1024×1024, vier MatMuls, acht Requests, Throughput, Turbo an und drei Tiles wurden gemessen:

- bester Einzelwert: **15,76 TOPS**
- drei Wiederholungen: **15,13 / 14,99 / 14,74 TOPS**, Median **14,99 TOPS**
- identischer FP32-Graph: **9,59 / 9,58 / 9,44 TOPS**, Median **9,58 TOPS**, mit FP16-Task-Eingängen

Das ist ungefähr **30–32 %** des lokalen 49,15-TOPS-Referenzpeaks, abhängig vom gewählten Median/Einzelwert.

**Wichtige Korrektur zu der früheren, zu starken Formulierung:** Das Task-Profil mit `ui8`-Ein-/Ausgaben und der A/B-Lauf sind starke Evidenz für einen quantisierten DPU-Pfad und einen anderen Ausführungspfad als beim FP32-Graphen. Sie beweisen aber **nicht allein die interne MAC-Precision** in der DPU. Das Profil enthält Tensor-Typen an Task-Grenzen, aber kein Feld, das die interne MAC-Operation oder deren Auslastung direkt ausweist. Die allgemeine OpenVINO-NPU-Seite nennt außerdem „Computation precision for the HW is FP16“. Deshalb darf die frühere Aussage „harter Beweis für native INT8-MACs“ nicht ungeprüft stehen bleiben.

Für einen vollständigeren Nachweis sind eine hardwarenahe DPU-/MPE-Dokumentation oder geeignete Intel-Telemetrie sowie ein Experiment erforderlich, das INT8- und FP16-MAC-Ausführung unabhängig von Q/DQ- und Speicher-Overhead unterscheidet.

### 5.3 Gemessene Tile-Konfigurationen

Gleicher QDQ-Graph, acht Requests, Throughput, Turbo an, 50 Iterationen/10 Warmup; vier Läufe pro Einstellung. Alle Werte sind **Whole-NPU-TOPS**, nicht TOPS pro Tile.

| `NPU_TILES` | Median | Bereich |
|---:|---:|---:|
| 1 | **14,75 TOPS** | 14,25–15,12 |
| 2 | **12,53 TOPS** | 12,35–12,60 |
| 3 | **15,06 TOPS** | 14,74–15,76 |

Es gibt keine lineare Tile-Skalierung; zwei Tiles waren in diesem Graphen sogar langsamer als einer. Compiler-Tiling, Datenlayout, DMA/CMX-Verhalten und Workload-Form können wichtiger sein als die eingestellte Tile-Zahl.

Ein zusätzlich gespeichertes Rohprofil zeigte zahlreiche DMA-Tasks neben DPU-Tasks. Der NPU-Profiling-Guide weist darauf hin, dass Profiling selbst CMX-Zuweisungen und zusätzliche DMA-Operationen einfügt und dass Zeitstempel/Überlappungen plattformabhängig begrenzt aussagekräftig sind. Die Profile sind daher vor allem für Engpasshypothesen zu verwenden, nicht als direkte MAC-Auslastungsmessung.

### 5.4 Warum die ersten NPU-Läufe Fehler meldeten

Der ursprüngliche Graph benutzte rohe `i8`-Parameter und -Gewichte direkt in `MatMul`. VPUX meldete beispielsweise:

```text
'IE.MatMul' op operand #0 must be ranked tensor of ... or quantized type values,
but got 'tensor<512x512xsi8>'
```

Das bedeutet: Der NPU-Compiler akzeptiert diesen rohen signless-i8-Operanden für diesen MatMul-Pfad nicht. Ein quantisierter Typ benötigt die entsprechenden Quantisierungsinformationen; ein bloßes `i8`-Speicherformat reicht nicht.

Der damalige Fallback erzeugte einen FP32-Graphen mit FakeQuantize. Dessen Kompilierung kann gelingen, ohne dass damit die tatsächliche Hardware-Precision bewiesen ist. Die wiederholten Fehler waren also kein Beweis für fehlende INT8-Hardware, sondern ein **Graph-/Typensystemproblem**.

### 5.5 Warum der spätere NPU-Lauf scheinbar hing

Es gab zwei verschiedene Vorgänge:

1. **Sofortige `xsi8`-Compilerfehler:** roher i8-Graph wurde abgelehnt.
2. **Sehr langer Compile bei großen FQ-Türmen:** Der Auto-Tuning-Kandidat `4096 × 4 Layer` dauerte nach dem Sitzungsprotokoll über **38 Minuten** und wurde gestoppt.

Beim zweiten Vorgang war die NPU-Inferenz nicht nachweislich das Problem. Prozessinspektionen während des Laufs zeigten einen **aktiven, CPU-lastigen Prozess** mit zeitweise etwa **5 GB Working Set**. Es liegt kein vollständiger VPUX-Stacktrace vor, der einen einzelnen Compiler-Pass als Ursache beweist. Die belastbare Beschreibung ist daher **pathologisch langer, synchroner VPUX-Compile mit hohem Speicherbedarf**, nicht „die NPU hing bei der Inferenz“.

Die Codepfade erklären, warum die Anwendung dabei nicht reagierte:

- `apps/win32/openvino_engine.cpp` ruft `core.compile_model(...)` synchron auf; ein Compile-Timeout oder Abbruch ist dort nicht implementiert.
- `apps/win32/app.cpp` lässt das Auto-Tuning Kandidaten und drei Wiederholungen nacheinander ausführen.
- `core/src/tuner.cpp` enthält unter anderem `4096` und Layer `4` als Kandidaten. Der Basis-Kandidat kann ebenfalls `4096/L4` sein.
- Das Graph-Speicherlimit schätzt nur die Graph-/Gewichtsgröße. Bei `4096/L4` sind das `4 · 4096² = 67.108.864` Gewichte: etwa **64 MiB als i8** beziehungsweise **256 MiB als FP32**, zusätzlich zu Plugin-/Compiler-Kopien und Zwischendaten. Das Standardlimit von 4096 MiB berücksichtigt weder die Compile-Zeit noch den tatsächlichen gesamten Speicherbedarf und lässt diesen Kandidaten daher zu.

Nach dem Abbruch wurde die Suche mit `--memory-limit-mb 128` und einem kleineren Startgraphen wiederholt; dadurch wurde der `4096/L4`-Kandidat übersprungen. Das machte die Suche praktisch, beweist aber nicht, dass 4096/L4 grundsätzlich unmöglich oder dass das gefundene NPU-Ergebnis ein absolutes Maximum ist.

## 6. Wie man näher an die Intel-PTOPS-Werte kommen kann

Die folgenden Faktoren beschreiben nur den Abstand zu den lokalen Referenzwerten, nicht zu einem reproduzierten Intel-Protokoll:

| Engine | Dokumentierter Whole-Device-Wert | Referenz | Abstand |
|---|---:|---:|---:|
| CPU | etwa 2,0 TOPS im früheren Auto-Lauf | kein SKU-355-CPU-Peak auf ARK | kein belastbarer prozentualer Vergleich |
| GPU | etwa 27,2 TOPS | 40,96 TOPS | etwa 66 %; Faktor **1,51** bis zum Referenzwert |
| NPU | Median 14,99 TOPS; bester Einzelwert 15,76 TOPS | 49,15 TOPS | etwa 30–32 %; Faktor **3,28** beziehungsweise **3,12** |

### 6.1 Zuerst die Messbarkeit verbessern

- **Kein stiller FQ-Fallback für INT8-Aussagen.** Ein Fallback darf als eigener Graphentyp gemessen werden, aber nicht automatisch in dieselbe INT8-Wertung eingehen.
- **Precision vor Performance:** Erst Graph-/Kernel-/Task-Nachweis, dann Peak-Prozente und Auto-Tuning-Bewertung.
- **NPU-Begriffe präzisieren:** „quantisierte DPU-Task-Grenzen nachgewiesen“ ist nicht dasselbe wie „interne INT8-MACs und volle MAC-Auslastung nachgewiesen“.
- **Compile-Timeout und Abbruch** für synchrone NPU-Kompilate ergänzen; Kandidaten nach geschätzten Compile-Kosten statt nur nach Gewichtsbytes filtern.
- **Profiling und Maximallauf trennen:** Das NPU-Profiling kann selbst DMA/CMX-Overhead erzeugen.

### 6.2 NPU-spezifische Experimente mit der höchsten Priorität

1. **Passenden Graphen statt immer längerer Türme:** statisches NNCF-/QDQ-IR mit einem oder wenigen dichten MatMul-/Convolution-Operationen testen. Lange Türme vervielfachen Gewichte, Q/DQ-Operationen und Compiler-Tiling.
2. **Arithmetische Intensität erhöhen:** M, N, K und Batch getrennt staffeln; alignierte Shapes und gute Datenwiederverwendung verwenden. M=1 ist eher ein bandbreitenlimitierter Decode-Fall und kein Peak-Nachweis.
3. **Speicher- und Layout-Engpässe untersuchen:** DPU-, DMA-, CMX-, Spill- und Konvertierungs-Tasks im Profil vergleichen. Ziel ist, die MAC-Arrays länger mit Daten zu versorgen und DDR-/CMX-Transfers zu reduzieren.
4. **Compiler-Mapping variieren:** `NPU_TILES=auto/1/2/3`, Turbo an/aus, Throughput/Latency und Requests getrennt testen. Die dokumentierte `compilation_mode_params`-/Optimization-Level-Option nur nach Prüfung der installierten Runtime verwenden.
5. **Precision unabhängig bestätigen:** Neben QDQ-Task-Typen eine hardwarenahe Precision-/Kernel-Aussage oder ein geeignetes Intel-Werkzeug suchen; FP16- und INT8-Varianten mit möglichst vergleichbarem übrigem Overhead vergleichen.
6. **Stabiles Plateau messen:** Netzteil, High performance, Turbo nach Eignung, eine kühle und anderweitig unbelastete Maschine, separate Prozesse, Warmup und viele Iterationen; Median mehrerer Läufe statt erstem Turbo-Burst.

Die bisherigen etwa 15 TOPS zeigen, dass allein mehr Requests oder das Erzwingen von drei Tiles nicht ausreichen. Wenn verschiedene sinnvolle Shapes bei ähnlich etwa 15 TOPS ein Plateau bilden, ist ein Graph-/Compiler-/Speicher-Limit wahrscheinlicher als ein fehlender einzelner CLI-Schalter. Ob 49 TOPS mit OpenVINO und diesem MatMul überhaupt erreichbar sind, ist ohne Intels genaues Peak-Workload-Protokoll offen.

### 6.3 CPU- und GPU-spezifische Konsequenzen

- **CPU:** Nicht auf AMX-Zahlen hoffen, solange der lokale Kernel AVX2-VNNI verwendet und AMX nicht enumeriert wird. P- und LP-E-Cluster getrennt mit Affinity und expliziter Thread-Zahl messen; Whole-CPU-Werte nicht als Pro-Core-Werte ausgeben. Die offizielle 355-ARK-Seite liefert keinen eigenen CPU-PTOPS-Vergleichswert.
- **GPU:** Zuerst XMX-Nutzung des INT8-Kernels nachweisen. Danach Layout, Batching, Speichertransfers und Takt/Optimierung verbessern. Die bisherigen etwa 27 TOPS sind schon näher am Referenzpeak als die NPU, aber noch keine XMX-Peak-Bestätigung.

## 7. Reproduktionsrahmen für weitere Messungen

Für jeden Lauf sollten mindestens protokolliert werden:

```text
CPU/GPU/NPU und FULL_DEVICE_NAME
OpenVINO-, Plugin-, Compiler- und Treiberversion
Graph: plain-i8, FQ, QDQ/NNCF oder FP32; Shape M×K×N und Layer L
Requests, Streams/Threads, Performance-Hint, NPU-Tiles und Turbo
Affinity/Thread-Pinning, falls Core-spezifische Aussagen gemacht werden
Netzteil, Windows-Energieschema, Thermik und andere Systemauslastung
Warmup, Iterationen, Wiederholungen, Median und Streuung
Precision-Nachweise und deren Grenzen
Compile-Zeit und Speicherverbrauch, besonders bei großen NPU-Türmen
```

Ein sinnvoller nächster NPU-Lauf verwendet ein kleines, statisches QDQ-/NNCF-IR und nicht den generierten großen FQ-Turm. Für das Auto-Tuning ist ein konservatives Graphlimit und ein Start wie folgt sinnvoll:

```bat
OpenVINOWorkbench.exe --auto-tune --device NPU --profile peak --size 1024 --layers 1 --memory-limit-mb 128 --boost-power
```

Das ist eine Risikoreduktion für den Compile-Hänger, **keine** Garantie für höhere TOPS. Für importierte IRs bleibt die Geometrie fest; dort werden nur Execution-/NPU-Parameter variiert.

## 8. Fazit

- **PTOPS: P = Peak, nicht Predicted.** Intel beschreibt die NPU-/GPU-Werte als berechnete Peaks unter Annahmen.
- **CPU:** Der 355 hat 4 P- und 4 LP-E-Cores. Lokal wurde INT8 mit AVX2/VNNI/DL Boost ausgewählt, nicht AMX. Ohne Affinity/Telemetrie ist die tatsächlich parallele Core-Verteilung nicht aus der TOPS-Zahl ableitbar.
- **GPU:** 40/40,96 TOPS sind ein ganzer GPU-Referenzpeak für dichte INT8-XMX-Workloads. Lokal wurde ein i8-Kernel nachgewiesen, aber nicht seine XMX-Nutzung oder eine Pro-Xe-Skalierung.
- **NPU:** 49/49,15 TOPS sind ein ganzer NPU-Referenzpeak. QDQ/Tasks und A/B-Messungen liefern starke Hinweise auf einen quantisierten Pfad, aber keinen vollständigen Beweis der internen MAC-Precision. Die Tile-Messungen sind nicht linear.
- **Hänger:** Die ersten Fehler waren ungültige rohe i8-Operanden. Die lange Nichtreaktion war ein aktiver, speicherintensiver synchroner VPUX-Compile großer FQ-Türme ohne Timeout, nicht nachweislich eine hängende NPU-Inferenz.
- **Nächster Hebel:** bessere Graphen und Speicher-/Compiler-Auslastung, verlässliche Precision-Nachweise und Compile-Limits — nicht einfach größere Matrizen oder mehr Requests.
