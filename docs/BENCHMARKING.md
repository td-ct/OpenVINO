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

`--synthetic` (Menü `9`) misst dichte Matrixmultiplikation ohne Modelldatei: M=N=K, eine Inferenz entspricht 2·M·N·K FLOP. Die App baut den Graphen zur Laufzeit über die OpenVINO-Opset-API, füllt die Eingabe einmal vor der Messung und misst nur die Inferenzen im Throughput-Modus.

- **Standard ist ein Größen-Sweep** über 512, 1000, 1024, 2048 und 4096 pro Gerät; 1000 ist eine bewusst nicht-aligned Referenz (kein Vielfaches von 32), um Kantenverluste gegen die aligned Größe 1024 sichtbar zu machen. Pro Gerät folgt eine BEST-Zeile mit der größten erreichten TOPS und Auslastung. `--size N` misst stattdessen eine einzelne Größe, `--sweep` erzwingt die Leiter explizit. Zulässig sind 64–8192.
- Erreichte TOPS = 2·M·N·K · FPS / 10¹², daneben der INT8-Peak aus `DEVICE_GOPS` und die Auslastung in Prozent.
- Graph-Auswahl pro Gerät und Größe: zuerst dichte Matmul mit reinen i8-Operanden; lehnt das Plugin diese ab (NPU/VPUX-Compiler), fällt die App automatisch auf einen FakeQuantize-annotierten FP32-Graphen zurück. Die verwendete Variante steht in jeder Ergebniszeile (`graph: ...`).
- Die Checksumme (Summe der Ausgabewerte) ist eine Plausibilitätskontrolle, dass tatsächlich gerechnet wurde.
- **Messunsicherheit:** Einzelwerte schwanken zwischen Läufen deutlich (Taktzustand, Auslastung des Systems). Der Sweep zeigt das Profil über Größen, ersetzt aber keine wiederholten Messungen mit mehr Iterationen.

Verifiziert auf Core Ultra 7 355 mit OpenVINO 2026.3.1:

- CPU und GPU liefern bei reinen i8-Operanden bit-identische Checksummen, rechnen also nachweislich integer (echtes INT8).
- Die NPU akzeptiert nur den FQ-Graphen. Vergleichsmessungen mit `INFERENCE_PRECISION_HINT` f16 gegen i8 ergaben identische Checksummen und Laufzeiten: Die NPU führt diesen Graphen in FP16 aus, der i8-Hint wird nicht honoriert. Der NPU-Wert bildet daher den FP16-Pfad ab, nicht den INT8-Peak.
- Ohne Effekt auf die NPU-Ausführung blieben: FQ in Quantized- und Real-Domain, 255/256 Levels, per-Tensor- und per-Channel-Gewichtsquantisierung, 4D-Aktivierung (1x1-Conv-Mapping) und der i8-Inference-Precision-Hint. Ein echter INT8-Pfad auf der NPU erfordert vermutlich ein NNCF-quantisiertes Referenzmodell und ist offen.

## Leistungszustand (NPU-Turbo und Energieschema)

Maximale TOPS setzen voraus, dass die Hardware auch im passenden Leistungszustand läuft. Die Hebel sind je Gerätegruppe unterschiedlich:

- **NPU — über OpenVINO steuerbar:** Property `ov::intel_npu::turbo` (`NPU_TURBO`). Der synthetische Test setzt sie standardmäßig auf **on** (`--turbo off` deaktiviert). Die Property wird ausschließlich bei NPU-Kompilaten gesetzt — CPU/GPU-Plugins würden unbekannte Schlüssel ablehnen — und bei Ablehnung durch den Treiber automatisch ohne den Schlüssel wiederholt, sodass die Größenleiter auf allen drei Geräten in beiden Turbo-Zuständen durchläuft. Gemessen auf Core Ultra 7 355 bei 4096: Turbo an 6,80 TOPS, aus 5,67 TOPS (Einzelmessungen, Schwankung beachten). Der NPU-Hintergrundmodus (Menü `8`) setzt Turbo weiterhin gezielt auf **off**.
- **Windows-Energieschema — systemweit, nicht über OpenVINO:** Der Systemcheck zeigt das aktive Schema mit Warnung, wenn es nicht „High performance" ist. Gewechselt wird mit Bestätigung über `--power-scheme high-performance|balanced|power-saver` oder Menü `P` (Windows-API `PowerSetActiveScheme`). CPU-Takt/Boost und GPU-Takte folgen diesem Schema; eine direkte Taktsteuerung von CPU oder GPU existiert weder in OpenVINO noch als saubere Windows-API.
- **GPU-Pro-App-Präferenz:** „Hohe Leistung" für die Exe ist zusätzlich in Windows unter Einstellungen → System → Anzeige → Grafik manuell einstellbar (Registry-basiert, kein unterstützter Toggle).
- **Temporärer Power-Boost (opt-in):** `--boost-power` bzw. Menü `T` speichert das aktive Schema GUID-exakt, schaltet für die Dauer des Laufs auf „High performance" und stellt danach automatisch wieder her — per RAII-Guard auch bei Exceptions und über einen Console-Ctrl-Handler bei Strg+C/Fenster-Schließen. Während des Laufs gilt das Schema systemweit (alle Programme, mehr Strom/Wärme). Der Boost ist standardmäßig **aus**.

**Empfehlung für Maximalmessungen:** Netzteil anschließen, Energieschema „High performance" (`--power-scheme high-performance`), NPU-Turbo an (Standard), mehr Iterationen (`--iterations 50`) und Wiederholungsläufe.
