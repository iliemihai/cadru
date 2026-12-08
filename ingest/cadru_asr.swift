// Cadru: transcriere locală cu motorul de vorbire din macOS 26 (SpeechAnalyzer + SpeechTranscriber).
// Rulează pe Neural Engine, fără internet după ce modelul limbii e instalat o dată.
// Folosire: cadru_asr <fișier audio> <limbă, ex. en-US>
// Ieșire: câte un rând JSON pe stdout: {"dur": secunde}, apoi {"t": start, "end": sfârșit, "text": "..."} pe măsură ce vin,
// sau {"error": "...", "code": "unsupported" | "unavailable" | "failed"}.
import AVFoundation
import Foundation
import Speech

func emit(_ obj: [String: Any]) {
    var data = try! JSONSerialization.data(withJSONObject: obj)
    data.append(0x0A)
    FileHandle.standardOutput.write(data)
}

@main
struct CadruASR {
    static func main() async {
        let args = CommandLine.arguments
        guard args.count >= 3 else { emit(["error": "folosire: cadru_asr <audio> <limbă>", "code": "failed"]); exit(2) }
        guard SpeechTranscriber.isAvailable else { emit(["error": "transcrierea Apple nu e disponibilă pe acest Mac", "code": "unavailable"]); exit(3) }
        guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: Locale(identifier: args[2])) else {
            emit(["error": "limba \(args[2]) nu e suportată de transcrierea Apple", "code": "unsupported"]); exit(3)
        }
        do {
            let transcriber = SpeechTranscriber(locale: locale, transcriptionOptions: [], reportingOptions: [], attributeOptions: [])
            if let req = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
                emit(["status": "descarc modelul de vorbire pentru \(locale.identifier) (o singură dată)"])
                try await req.downloadAndInstall()
            }
            let file = try AVAudioFile(forReading: URL(fileURLWithPath: args[1]))
            emit(["dur": Double(file.length) / file.processingFormat.sampleRate])
            let analyzer = SpeechAnalyzer(modules: [transcriber])
            let reader = Task {
                for try await r in transcriber.results {
                    let text = String(r.text.characters).trimmingCharacters(in: .whitespacesAndNewlines)
                    if !text.isEmpty { emit(["t": r.range.start.seconds, "end": r.range.end.seconds, "text": text]) }
                }
            }
            if let last = try await analyzer.analyzeSequence(from: file) {
                try await analyzer.finalizeAndFinish(through: last)
            } else {
                await analyzer.cancelAndFinishNow()
            }
            try await reader.value
        } catch {
            emit(["error": "\(error)", "code": "failed"]); exit(1)
        }
    }
}
