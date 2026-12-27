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
