# Architektur

## Module

```text
Win32-Konsole und Dateidialog
        |
        v
Application-Orchestrierung
        |
        +--> Dependency-Katalog --> WinHTTP / Authenticode / WinGet / tar.exe
        |
        +--> Modell-Katalog ------> verifizierte ONNX-Dateien
        |
        +--> WIC-Bilddecoder ----> portable RGB-Verarbeitung
        |
        +--> Benchmark-Runner ----> OpenVINO-C++-Adapter
        |
        +--> JSON-/CSV-Export
```

## Plattformunabhängiger Kern

`core/` enthält keine Windows- oder OpenVINO-Aufrufe:

- JSON-Parser und Manifestvalidierung
- SHA-256
- offizielle URL-Allowlist
- Modell- und Dependency-Kataloge
- Gerätepermutationen
- RGB-Skalierung, Center Crop und NCHW-Normalisierung
- Softmax und Top-5
- sequenzielle und parallele Benchmark-Ausführung
- Latenzstatistiken und Ergebnis-Exporte

Dadurch können diese Teile mit einer Fake-Inference-Engine unter Linux getestet werden.

## Windows-Adapter

`apps/win32/` enthält:

- WIC für JPEG/PNG/BMP nach RGB24
- `GetOpenFileNameW` für eigene Bilder
- WinHTTP ausschließlich für HTTPS-Downloads aus der Allowlist
- WinVerifyTrust und Crypt32 für Installer
- `tar.exe` für Archive, UAC für Installer und WinGet für die Alternativinstallation
- Microsoft PowerShell ausschließlich zur Ermittlung des WinGet-/Appx-Installationsorts
- DLL-Verzeichnisregistrierung und Delay Load für die app-lokale OpenVINO-Runtime
- `ov::Core`, `compile_model` und `InferRequest` für die tatsächliche Inferenz

## Geräteausführung

`single` und `hetero` verwenden eine kompilierte OpenVINO-Session. Bei `HETERO:NPU,GPU,CPU` bestimmt OpenVINO die Operatoraffinität und Reihenfolge; nicht jedes genannte Gerät muss tatsächlich arbeiten.

`parallel` kompiliert dagegen eine eigene Session pro Gerät. Der Runner verteilt die Iterationen auf Worker-Threads und misst die gemeinsame Wandzeit. HETERO- und Parallelwerte werden deshalb getrennt exportiert.

## Messgrenzen

Kompilierung, Warmup und gemessene Iterationen sind getrennt. Bilddekodierung, Skalierung, Center Crop und Normalisierung erfolgen vor dem Benchmark und sind nicht in der Inferenzlatenz enthalten. Die App misst keine elektrische Leistung.
