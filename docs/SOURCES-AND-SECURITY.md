# Quellen und Sicherheit

## Bibliotheken und Runtime

| Komponente | Quelle | Verfahren |
|---|---|---|
| OpenVINO 2026.3.1 | [Intel-Archivdokumentation](https://docs.openvino.ai/2026/get-started/install-openvino/install-openvino-archive-windows.html) und `storage.openvinetoolkit.org` | Gepinnte URL, Größe und SHA-256; app-lokal |
| OpenVINO-WinGet-Alternative | [Intel-WinGet-Dokumentation](https://docs.openvino.ai/2026/get-started/install-openvino/install-openvino-winget.html) | Paket-ID `Intel.OpenVINOToolkit.2026.3.0`, nur nach Bestätigung |
| Visual C++ Redistributable | [Microsoft Learn](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170) und `download.visualstudio.microsoft.com` | Version 14.44.35211.0 gepinnt, SHA-256 und Authenticode |
| NPU-Treiber | [Intel NPU Driver](https://www.intel.com/content/www/us/en/download/794734/intel-npu-driver-windows.html) | Hardwareabhängige, assistierte Installation |
| Grafiktreiber | [Intel Graphics Driver](https://www.intel.com/content/www/us/en/download/785597/intel-arc-graphics-windows.html) oder Windows Update | Hardware-ID/Systemcheck, assistierte Installation |

Die App enthält keine automatisch aktualisierende „Immer-neueste“-Runtime. Eine andere OpenVINO-Version erfordert einen bewussten Manifest- und gegebenenfalls Build-Abgleich.

## Modellquellen

Die Bildmodelle und ImageNet-Labels stammen aus dem [ONNX Model Zoo](https://github.com/onnx/models/tree/main/validated/vision/classification). Das sind Modellartefakte, keine OpenVINO-Bibliotheken. Ihre URLs, Bytegrößen und SHA-256-Werte stehen in `config/models.json`.

Die Anforderung „Intel oder Microsoft“ wird in dieser Implementierung für Runtime, Redistributables und Treiberquellen umgesetzt. Die ONNX-Modelle verwenden bewusst eine zusätzliche offizielle Projektquelle, weil sie statisch und ohne Python-Konvertierung direkt von OpenVINO gelesen werden können.

## Schutzmechanismen

- Ausschließlich HTTPS
- Prefix-Allowlist für offizielle Intel-, Microsoft-, OpenVINO- und ONNX-Quellen
- Ablehnung von Userinfo, `..` und nicht freigegebenen Hosts
- SHA-256 und Bytegröße vor der Verwendung portabler Dateien
- WinVerifyTrust plus erwarteter Herausgeber bei Installern
- UAC und separate Bestätigung für systemweite Änderungen
- App-lokale Runtime und Modelle statt unkontrollierter systemweiter DLL-Ablage
- Delay Load und explizite Runtime-Registrierung gegen versehentlichen DLL-Mix

## Grenzen des aktuellen Modells

Die Manifeste sind versioniert, aber noch nicht kryptografisch signiert. Wer die lokale Konfigurationsdatei und die App mit ausreichenden Rechten verändern kann, kann auch Allowlist-Einträge und Prüfsummen verändern. Die Allowlist begrenzt die Ziele, ersetzt aber keinen signierten Update-Prozess. Für eine öffentliche Verteilung sollten Manifeste signiert und die App selbst mit einem vertrauenswürdigen Zertifikat signiert werden.

Treiber werden nicht automatisch allein anhand des Prozessornamens installiert. Das Notebook-Herstellerimage kann angepasste Treiber enthalten; Intel-Standardtreiber können diese ersetzen. Im Zweifel ist Windows Update oder die OEM-Version die sicherere Wahl.

## Offline-Betrieb

Nach einer einmaligen verifizierten Bereitstellung können `models/` und `runtime/openvino_2026.3.1/` in das Datenverzeichnis kopiert werden. Die App erkennt vorhandene Dateien und benötigt für den Benchmark keine weiteren Downloads. Eine Signaturprüfung der Manifeste ist für einen späteren Release-Prozess vorgesehen.
