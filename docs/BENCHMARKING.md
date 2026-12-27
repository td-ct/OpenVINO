# Benchmark-Methodik

## Modelle

Alle Modelle stammen aus dem validierten Bildklassifikationsbereich des ONNX Model Zoo und verwenden 1000 ImageNet-Klassen:

- **Einfach:** SqueezeNet 1.1, Opset 7
- **Mittel:** MobileNetV2, Opset 12
- **Schwer:** ResNet-101 v1, Opset 7

Vor dem Kompilieren wird jede Netzwerkeingabe auf statisch `1×3×224×224` gebracht. Das ist erforderlich, weil MobileNetV2 und ResNet-101 in den Ausgangsdokumenten dynamische Formen besitzen und die NPU für diese Benchmark-Ausführung statische Formen benötigt.

Copilot+ ist eine Hardwareplattform-Klasse und keine Zertifizierung dieser Modelle. Die 49-TOPS-NPU erfüllt die NPU-TOPS-Größe, sagt aber nichts über die Operatorunterstützung eines bestimmten Netzwerks aus.

## Vorverarbeitung

Entsprechend der ONNX-Dokumentation:

1. Kürzere Bildseite auf 256 Pixel skalieren, Seitenverhältnis beibehalten
2. Mittig 224×224 zuschneiden
3. RGB-Werte durch 255 teilen
4. Mit Mean `[0.485, 0.456, 0.406]` und Stddev `[0.229, 0.224, 0.225]` normalisieren
5. Als NCHW-Float-Tensor übergeben

Dekodierung und Vorverarbeitung sind nicht Teil der gemessenen Inferenzzeit.

## Zeitwerte

- `compileMs`: Erzeugen der kompilierten Session beziehungsweise aller Sessions bei paralleler Ausführung
- Warmup: vorherige Inferenzen, nicht in Latenz oder FPS enthalten
- `meanMs`, `medianMs`, `p95Ms`, `p99Ms`: Latenz einzelner Inferenzen
- `wallMs`: Wandzeit der gemesseten Iterationen
- `throughputFps`: abgeschlossene Inferenzen geteilt durch `wallMs`

Bei paralleler Ausführung wird `iterations` auf die Geräte verteilt. FPS ist dann ein aggregierter Durchsatz; die Latenzwerte bleiben Einzelinferenzen.

## HETERO und parallel

HETERO ist eine priorisierte Modellaufteilung mit Fallback. Datenübertragungen zwischen Teilgraphen können langsam sein, und nicht alle Geräte müssen aktiv sein.

Der eigene Parallelmodus verteilt unabhängige Inferenzen auf getrennt kompilierte Geräte-Sessions. Er misst einen anderen Sachverhalt und darf nicht als direkt äquivalent zu HETERO interpretiert werden.

## NPU-Hintergrundmodus

Der Modus ist nur für einen einzelnen NPU-Lauf zulässig. Er setzt niedrige Prozess-/Threadpriorität, OpenVINO Latency/Efficiency-Verhalten und `NPU_TURBO=false`. Eine optionale Pause zwischen Inferenzen reduziert die Duty Cycle und geht in die Wandzeit/FPS ein, nicht in die einzelne Inferenzlatenz.

Daraus folgt keine garantierte minimale Leistungsaufnahme. Für Energievergleiche sind zusätzliche Messungen des Gesamtsystems oder Akkuverlaufs erforderlich.

## Vergleichsgrenzen

- Gleiche ONNX-Datei, Batch 1 und statische Form pro Modell
- FP32-Ein- und Ausgabe; die NPU darf intern FP16 verwenden
- Unterschiedliche Treiber, Runtime-Versionen, Energiemodi und Netzteilbetrieb können Ergebnisse verändern
- Top-5 wird aus den Logits per stabilem Softmax berechnet
- Numerische Abweichungen zwischen Geräten sind möglich; die App zertifiziert keine Genauigkeit
- Nicht unterstützte Kompilierung wird als Fehler ausgegeben, nicht als 0 FPS
- Derzeit nur Klassifikation mit einem FP32-Ein-/Ausgangstensor; Objekterkennung und Segmentierung sind nicht Teil dieses MVP
- Die Matrix akzeptiert derzeit die exakten OpenVINO-Namen `CPU`, `GPU` und `NPU`; Gerätenamen wie `GPU.0` müssen vor einer Multi-GPU-Verwendung ausdrücklich auf die gewünschte physische Gerät-ID abgebildet werden

## Synthetischer INT8-Peak-Test

`--synthetic-benchmark` (Alias `--synthetic`, Menü `S`; Optionen über Menü `9` und `L`) misst dichte Matrixmultiplikation entweder mit einem zur Laufzeit generierten Graphen oder mit genau einem importierten statischen IR. Die App baut den generierten Graphen über die OpenVINO-Opset-API, füllt jede Request-Eingabe vor der Messung und schließt Compile- und Warmup-Zeit aus der gemessenen Wandzeit aus.

### Native Messoptionen

| Option | Bedeutung |
|---|---|
| `--layers N` | Verkettet `N` statische MatMuls mit jeweils eigener Gewichtsmatrix (`1..64`, Standard `1`). Die Formel pro Inferenz ist `2·M·N·K·L`; im nativen Turm gilt `M=N=K=size`. |
| `--requests N|auto` | Startet pro Runde `N` InferRequests asynchron und aggregiert deren Durchsatz. `auto` liest `OPTIMAL_NUMBER_OF_INFER_REQUESTS` zunächst am Gerät und nach dem Kompilieren am kompilierten Modell. Standard ist weiterhin `1`. |
| `--hint throughput|latency` | Setzt `PERFORMANCE_HINT`; Standard ist `throughput`. `latency` ist für kleine NPU-/Decode-Größen interessant. |
| `--tiles N` | Setzt `NPU_TILES` nur bei NPU-Kompilaten. `-1`/Default überlässt die Tilung dem Plugin; der Systemcheck zeigt `NPU_MAX_TILES`. |
| `--full-sweep` | Erweitert die Standardleiter `512, 1000, 1024, 2048, 4096` zu `1, 16, 64, 128, 256, 512, 768, 1000, 1024, 1536, 2048, 3072, 4096`. `1000` bleibt die nicht-aligned Referenz neben `1024`. |
| `--size N` | Misst eine einzelne Größe statt einer Leiter; zulässig sind jetzt `1..8192`. |
| `--profile manual|peak|decode|auto` | `peak` wählt für generierte Türme `throughput`, automatische Requests, 50 Iterationen, 10 Warmup-Runden und vier Layer; `decode` wählt Größe 1, einen Layer/Request, `latency` und 100 Iterationen. `auto` verwendet die unter «Auto-Tuning» gespeicherten Geräteprofile. Explizite CLI-Optionen haben Vorrang; importierte IRs behalten Shape und Layer-Zahl. |
| `--memory-limit-mb N` | Bricht vor dem Kompilieren ab, wenn die konservative Graph-Speicherabschätzung das Limit übersteigt. Standard `4096` MiB, `0` = unbegrenzt. Plugin-/Runtime-Speicher ist zusätzlich. |
| `--cpu-evidence` | Aktiviert opt-in CPU-`PERF_COUNT` und klassifiziert MatMul-`exec_type` in AMX-INT8, VNNI-INT8, andere INT8-, gemischte/ambiguous und Floating-Pfade. Standard ist aus, damit Maximalläufe keinen Profiling-Overhead erhalten. |

Der Preflight zeigt Netzteil-/Batteriestatus und das effektive Windows-Energieschema. Bei Batteriebetrieb wird eine Warnung ausgegeben; das Schema wird nicht automatisch geändert. Die vollständigen effektiven Parameter erscheinen vor und nach dem Lauf, die tatsächlich aufgelöste Request-Zahl weiterhin pro Ergebniszeile.

### Auto-Tuning (Menü A)

`A` beziehungsweise `--auto-tune` optimiert die Synthetic-Parameter vor einem späteren `S`-Lauf. Die Suche läuft streng sequenziell und in drei Koordinatenstufen: zuerst Size/Layer, dann Requests/Performance-Hint und bei der NPU anschließend Tiles/Turbo. Das ist eine grobe Koordinatensuche, keine erschöpfende gemeinsame Optimierung aller Kombinationen. Importierte IRs behalten ihre statische Shape und Layer-Zahl; dort werden nur Execution-/NPU-Parameter variiert.

Jeder Kandidat erhält drei kurze Messwiederholungen; ausgewählt wird nach dem Median der erreichten TOPS, nicht nach einem einzelnen Maximum. Kandidaten über dem Speicherlimit werden vor dem Compile übersprungen. Precision-Profiling ist während der Suche aus, damit es die Kandidatenbewertung nicht verfälscht. Der Gewinner wird anschließend dreimal mit den eingestellten vollen Iterations-/Warmup-Werten validiert; dort wird der Precision-Check entsprechend der aktuellen Einstellung wieder aktiviert.

Das Ergebnis wird atomar über eine Temp-Datei pro Gerät unter `dataRoot/config/synthetic-tuned-<device>.json` gespeichert. `S` mit Profil `auto` lädt diese Profile und führt die Geräte mit ihren jeweils eigenen Parametern nacheinander aus. Fehlt ein Profil oder ist es korrupt, bricht der Lauf mit einem klaren Hinweis ab; `A` erzeugt es neu. `manual`, `peak` und `decode` verlassen den Automodus. Da die Messung weiterhin vom Takt-, Thermik- und Systemauslastungszustand abhängt, ist das Tuning-Ergebnis keine Garantie für ein stabiles Plateau.

### Importiertes NNCF-IR

Mit `--synthetic-ir <modell.xml>` wird ein vorhandenes quantisiertes OpenVINO-IR statt des generierten Graphen gemessen; die zugehörige BIN-Datei muss danebenliegen. Die Laufzeit benötigt dafür kein Python. Das IR muss genau einen statischen Input `[M,K]` und einen statischen Output `[M,N]` haben; Input-Typ ist FP32, INT8 oder UINT8. `--ir-shape MxKxN` und `--layers L` werden gegen das Modell validiert, die FLOP-Formel bleibt `2·M·N·K·L`.

Ein IR-Lauf ist immer eine Einzelmodellmessung. Ein explizites `--sweep` oder `--full-sweep` wird abgelehnt; für eine Größenleiter ist pro statischem IR ein eigener Aufruf erforderlich. Das folgende Beispiel ist der Maximallauf ohne Profiling; für den Precision-Nachweis `--no-precision-check` weglassen oder `--check-precision` setzen:

```bat
OpenVINOWorkbench.exe --synthetic-benchmark --device NPU --synthetic-ir "C:\models\tower_m256.xml" --ir-shape 256x2048x2048 --layers 16 --iterations 50 --no-precision-check
```

Für importierte NPU-IRs ist `--check-precision` standardmäßig aktiv. Die App setzt dann `PERF_COUNT` und fragt nach der gemessenen Wandzeit die Profiling-Informationen ab. Dafür erzeugt sie kurzzeitig ein NPU-Task-Profil als JSON (`NPU_PRINT_PROFILING=JSON`, `NPU_PROFILING_VERBOSITY=HIGH`), wertet die DPU-Einträge mit `Input tensors` aus und stellt die vorherigen Umgebungsvariablen anschließend wieder her; die temporäre Datei wird gelöscht. `--no-precision-check` deaktiviert Profiling und seinen möglichen Overhead für einen separaten Maximallauf.

Als INT8-Nachweis zählt nur, dass alle profilierten MatMul-DPU-Tasks ausschließlich `i8`/`ui8`-Eingänge haben. `f16`/`f32`, gemischte Eingänge, fehlende Task-Einträge oder alleinige FQ-Annotationen werden nicht als vollwertiger INT8-Nachweis dargestellt. Die DPU-Ausgabe darf durch die anschließende Dequantisierung FP16/FP32 sein. `exec_type=DPU` aus der normalen Layer-Profiling-API benennt nur die Engine und reicht allein nicht als Precision-Nachweis. Bei kleinen oder vom Profiling-Pass nicht unterstützten Graphen kann VPUX zusätzliche Diagnose-Meldungen ausgeben; für einen sauberen Maximallauf ist `--no-precision-check` vorgesehen.

Die Ausgabe enthält Layer- und Request-Zahl, den gemeldeten Optimalwert, Compile-Zeit, FPS und TOPS. `mean` ist die Wandzeit geteilt durch alle abgeschlossenen Inferenzen. `round-median` und `round-p95` sind die Zeiten der asynchronen Runden, normalisiert durch die Request-Zahl; sie sind bei mehreren Requests **keine einzelnen Request-Latenzen**. Dadurch lassen sich Plateau und Streuung besser beurteilen als anhand eines einzelnen Burst-Werts.

Für `N` Requests werden pro Runde `N` Inferenzen abgeschlossen; FPS und TOPS werden über alle Requests aggregiert. Die Geräte laufen bei `--device all` nacheinander im selben Prozess. Für das Reproduktionsprotokoll sind separate Aufrufe mit `--device CPU`, `--device GPU` und `--device NPU` zu verwenden. Netzteil, `--boost-power` (opt-in) und ausreichend Warmup/Iterationen (zum Beispiel `--warmup 10 --iterations 50`) sind für Maximalmessungen vorgesehen.

**Speicher:** Ein Quadrat-Turm benötigt `L·size²` Gewichte pro Graph. Plain-i8 benötigt ein Byte pro Gewicht, der FQ-Graph vier Bytes pro Gewicht zusätzlich zu den Plugin-Kopien. Die App rechnet für generierte Graphen konservativ mit vier Bytes pro Gewicht und für importierte IRs mit XML-/BIN-Dateigröße; `--memory-limit-mb` verhindert damit grobe Überdimensionierungen vor dem Compile, ersetzt aber keine Betrachtung des gesamten Plugin-Bedarfs. Große Full-Sweep-Stufen mit `L=16` können daher mehrere GB benötigen; zuerst mit `--size 256` oder `--size 1024` und kleinerem `L` testen.

### Graph-Auswahl und Precisionsgrenzen

- CPU und GPU versuchen zuerst einen Turm mit reinen i8-Operanden; bei Ablehnung folgt automatisch ein FakeQuantize-annotierter FP32-Turm. Die NPU/VPUX kompiliert den bekannten ungültigen Plain-i8-Graphen nicht mehr zuerst, sondern startet direkt mit dem FQ-annotierten Graphen. Dadurch verschwinden die wiederholten `xsi8`-Compilerfehler aus der Größenleiter. Die verwendete Variante steht in jeder Zeile unter `graph: ...`.
- Der INT8-Peak aus `DEVICE_GOPS` und die prozentuale Auslastung werden beim Plain-i8-Graphen, bei durchgehend INT8-meldenden CPU-MatMul-`exec_type`-Einträgen oder bei einem importierten IR mit durchgehend INT8-/UINT8-DPU-Eingängen im Task-Profil ausgegeben. Beim FQ-Graphen und bei nicht verifizierter Precision steht der Peak nur als **Referenz**; die App behauptet dann keine native INT8-Ausführung.
- Die Checksumme ist eine Plausibilitätskontrolle, kein Precisionsnachweis. Bei langen Türmen kann sie durch Wertebereich/Overflow ebenfalls wenig aussagekräftig sein.
- **Messunsicherheit:** Taktzustand, Thermik, Systemauslastung und Turbo-Überschwingen verändern Einzelwerte. Ein Plateau sollte über mindestens etwa 20 gemessene Runden stabil sein; der beste Wert darf nicht allein aus dem ersten Burst stammen.

Bisher auf Core Ultra 7 355 mit OpenVINO 2026.3.1 verifiziert:

- CPU und GPU liefern bei den ursprünglichen einzelnen Plain-i8-MatMuls bit-identische Checksummen und rechnen nachweislich integer. Die neuen Turm- und Async-Pfade wurden auf CPU, GPU und NPU mit echten Läufen smoke-getestet; das ist noch keine Plateau-/Peak-Zertifizierung.
- Die NPU akzeptiert den Plain-i8-Graphen nicht; der generierte FQ-Graph allein beweist keine Precision. Frühere Vergleichsmessungen mit `INFERENCE_PRECISION_HINT` f16 gegen i8 ergaben identische Checksummen und Laufzeiten. Das neue Task-Profil unterscheidet jetzt die tatsächlichen DPU-Eingänge: Beim geprüften FQ-IR waren die MatMul-Eingänge `ui8`, die Ausgaben nach Dequantisierung `f16`/`f32`. Das ist ein INT8-Rechenpfad, aber noch kein Plateau- oder 49-TOPS-Nachweis.
- Ohne Effekt auf die NPU-Ausführung blieben: FQ in Quantized- und Real-Domain, 255/256 Levels, per-Tensor- und per-Channel-Gewichtsquantisierung, 4D-Aktivierung (1x1-Conv-Mapping) und der i8-Inference-Precision-Hint. Der Importpfad für ein NNCF-quantisiertes Referenzmodell und der Task-Profil-Nachweis sind implementiert; eine konkrete NNCF-Referenzmessung mit stabilem Plateau steht noch aus.

### CPU-Ausführungsnachweis, GPU-Telemetrie und externe Werkzeuge

`--cpu-evidence` setzt bei CPU-Kompilaten `PERF_COUNT` und wertet nach der Zeitmessung die MatMul-`exec_type`-Einträge des ersten Requests aus. Die Ausgabe trennt AMX-INT8, ausdrücklich als VNNI erkennbare INT8-Pfade, andere INT8-Pfade, gemischte/ambiguous Marker, Floating und unbekannte Implementierungen; bis zu drei Originalnamen werden mit ausgegeben. Auch `s8` wird als INT8-Marker erkannt. Gemischte Marker wie `u8s8f32` werden konservativ als ambiguous gezählt und öffnen das verifizierte INT8-Gate nicht. Die eindeutigen INT8-Klassen zusammen können den CPU-INT8-Nachweis für die Peak-Prozentanzeige stützen, AMX wird nur bei durchgehend AMX-INT8-Einträgen behauptet. Das Profiling ist standardmäßig deaktiviert und wird während der Auto-Tuning-Suche ebenfalls deaktiviert; die finale Validierung übernimmt die aktuelle Einstellung.

`exec_type` ist plugin-spezifisch und kann die tatsächlich ausgeführte Implementierung falsch benennen. Es ist daher ein Ausführungsnachweis auf Profiling-Ebene, kein CPUID-/Hardware-Beweis. Zur Gegenprüfung sind `ONEDNN_VERBOSE=1` oder ein A/B-Lauf mit `ONEDNN_MAX_CPU_ISA` vorgesehen. Auf dem Core Ultra 7 355 ist kein AMX-Ergebnis zu erwarten; ein VNNI-/anderer INT8-Pfad ist dann das ehrliche Maximum und darf nicht als AMX ausgegeben werden.

GPU-Ergebniszeilen und der Systemcheck fragen `GPU_MEMORY_STATISTICS` ab, sofern die Property vom Treiber unterstützt wird. OpenVINO GPU 2026.3.1 stellt keine Live-EU-Auslastung, Taktraten, Leistungsaufnahme oder Temperatur bereit; die App gibt diese Grenze ausdrücklich aus, statt Werte zu schätzen. `--external-tools` prüft PATH und übliche Installationsorte read-only auf `benchdnn`, `benchmark_app`, PresentMon, Intel Unified Telemetry und `intel_gpu_top`. `--benchdnn --size N` führt nur einen bereits vorhandenen `benchdnn.exe`-Abgleich mit `--mode=P --matmul --dt=u8:s8:f32 NxN:NxN` aus; ohne `--size` gilt `1024`. Fehlt das Werkzeug, endet der Befehl mit einem Hinweis und es wird nichts installiert. Der externe Prozess läuft bis zu seinem Ende oder bis Ctrl+C; ein separater Timeout ist nicht implementiert. PresentMon/Intel Telemetry bleiben separate manuelle CSV-/Telemetry-Messungen, und `intel_gpu_top` wird nicht als Windows-Backend verwendet.

### Externe Referenzmessungen

Das native Feature ersetzt nicht alle Werkzeuge aus dem externen Reproduktionsprotokoll: `benchdnn` für ISA-/P-Core-Pinning und BF16, dynamisches Batching sowie separate K-Leitern bleiben externe Messungen. Vorhandenes `benchdnn` kann mit `--benchdnn` als separater Abgleich aufgerufen werden; seine Ausgabe wird nicht in die nativen TOPS-Zusammenfassungen gemischt. Ein NNCF-quantisierter ONNX-/IR-Turm für echte NPU-INT8-Messung wird nicht mitgeliefert; er kann extern erzeugt und über `--synthetic-ir` importiert werden. Die App bleibt zur Laufzeit bewusst ohne Python-Abhängigkeit. Diese Messergebnisse dürfen nicht mit den nativen FQ-Werten vermischt werden.

## Leistungszustand (NPU-Turbo und Energieschema)

Maximale TOPS setzen voraus, dass die Hardware auch im passenden Leistungszustand läuft. Die Hebel sind je Gerätegruppe unterschiedlich:

- **NPU — über OpenVINO steuerbar:** Property `ov::intel_npu::turbo` (`NPU_TURBO`). Der synthetische Test setzt sie standardmäßig auf **on** (`--turbo off` deaktiviert). Die Property wird ausschließlich bei NPU-Kompilaten gesetzt — CPU/GPU-Plugins würden unbekannte Schlüssel ablehnen — und nur bei einer Fehlermeldung, die `NPU_TURBO`/`turbo` nennt, automatisch ohne den Schlüssel wiederholt. Andere Kompilierfehler werden nicht mehr als Turbo-Problem maskiert. Gemessen auf Core Ultra 7 355 bei 4096: Turbo an 6,80 TOPS, aus 5,67 TOPS (Einzelmessungen, Schwankung beachten). Der NPU-Hintergrundmodus (Menü `N`) zeigt den Turbo-Zustand und kann Turbo gezielt auf **off** setzen.
- **Windows-Energieschema — systemweit, nicht über OpenVINO:** Der Systemcheck zeigt das aktive Schema mit Warnung, wenn es nicht „High performance" ist. Gewechselt wird mit Bestätigung über `--power-scheme high-performance|balanced|power-saver` oder Menü `P` (Windows-API `PowerSetActiveScheme`). CPU-Takt/Boost und GPU-Takte folgen diesem Schema; eine direkte Taktsteuerung von CPU oder GPU existiert weder in OpenVINO noch als saubere Windows-API.
- **GPU-Pro-App-Präferenz:** „Hohe Leistung" für die Exe ist zusätzlich in Windows unter Einstellungen → System → Anzeige → Grafik manuell einstellbar (Registry-basiert, kein unterstützter Toggle).
- **Temporärer Power-Boost (opt-in):** `--boost-power` bzw. Menü `T` speichert das aktive Schema GUID-exakt, schaltet für die Dauer des Laufs auf „High performance" und stellt danach automatisch wieder her — per RAII-Guard auch bei Exceptions und über einen Console-Ctrl-Handler bei Strg+C/Fenster-Schließen. Während des Laufs gilt das Schema systemweit (alle Programme, mehr Strom/Wärme). Der Boost ist standardmäßig **aus**.

**Empfehlung für Maximalmessungen:** Netzteil anschließen, Energieschema „High performance" (`--power-scheme high-performance`), NPU-Turbo an (Standard), mehr Iterationen (`--iterations 50`) und Wiederholungsläufe.
